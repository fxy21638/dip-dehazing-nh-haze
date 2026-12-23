# -*- coding: utf-8 -*-
"""PG-Refine（Line B）轻量残差细化网络：训练 / 验证。
用法示例:
  python 11_pg_refine_train.py --fold fold0 --epochs 12 --steps 200 --patch 128 --batch 8
说明:
  - 输入: 有雾图 I + DehazeFormer-MCT 输出 J_df（+ 内部计算的物理/失真先验图），输出受限残差 Δ（±0.06）；
  - 初始 Δ=0，即初始输出精确等于 DF 基线；01–50 训练/验证，不碰 51–55；
  - 损失: Charbonnier + SSIM + 梯度 + 颜色(色度) + 绿偏/过饱和/暗部 hinge + 残差正则。
"""
import argparse
import csv
import os
import time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
VAL_IDS = ["05", "09", "11", "19", "22", "30", "33", "36", "40", "46"]


def load_img(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def to_tensor(u8):
    return torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def sobel_mag(y):
    # y: B,1,H,W
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=y.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    gx = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def luma(a):
    return 0.299 * a[:, 0:1] + 0.587 * a[:, 1:2] + 0.114 * a[:, 2:3]


def saturation(a):
    mx = a.max(dim=1, keepdim=True)[0]
    mn = a.min(dim=1, keepdim=True)[0]
    return (mx - mn) / (mx + 1e-6)


def green_excess(a):
    return a[:, 1:2] - 0.5 * (a[:, 0:1] + a[:, 2:3])


def build_features(I, J):
    # I, J: B,3,H,W in [0,1]
    yI, yJ = luma(I), luma(J)
    dc_rgb = I.min(dim=1, keepdim=True)[0]
    dark = -F.max_pool2d(-F.pad(dc_rgb, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
    dark = F.avg_pool2d(F.pad(dark, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
    t = 1.0 - 0.95 * dark
    mean = F.avg_pool2d(F.pad(yJ, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
    var = F.avg_pool2d(F.pad(yJ * yJ, (7, 7, 7, 7), mode="replicate"), 15, stride=1) - mean * mean
    lc = torch.sqrt(torch.clamp(var, min=1e-6))
    satJ = saturation(J)
    gJ = green_excess(J)
    gI = green_excess(I)
    gradI = sobel_mag(yI)
    gradJ = sobel_mag(yJ)
    diff = torch.abs(I - J).mean(dim=1, keepdim=True)
    return torch.cat([I, J, dark, t, mean, lc, satJ, gJ, gI - gJ, gradI, gradJ, diff], dim=1)  # 16 ch


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        g = 4 if cout % 4 == 0 else 1
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.gn1 = nn.GroupNorm(g, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1)
        self.gn2 = nn.GroupNorm(g, cout)
        self.skip = nn.Conv2d(cin, cout, 1, stride=stride) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class PGRefine(nn.Module):
    def __init__(self, cin=16, base=24):
        super().__init__()
        self.e1 = ConvBlock(cin, base)                 # H
        self.e2 = ConvBlock(base, base * 2, stride=2)  # H/2
        self.e3 = ConvBlock(base * 2, base * 3, stride=2)  # H/4
        self.e4 = ConvBlock(base * 3, base * 4, stride=2)  # H/8
        self.u3 = nn.ConvTranspose2d(base * 4, base * 3, 2, stride=2)
        self.d3 = ConvBlock(base * 6, base * 3)
        self.u2 = nn.ConvTranspose2d(base * 3, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, I, J):
        feat = build_features(I, J)
        x1 = self.e1(feat)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        h = self.d3(torch.cat([self.u3(x4), x3], dim=1))
        h = self.d2(torch.cat([self.u2(h), x2], dim=1))
        h = self.d1(torch.cat([self.u1(h), x1], dim=1))
        delta = torch.tanh(self.head(h)) * 0.06
        return torch.clamp(J + delta, 0.0, 1.0), delta


def ssim_loss(x, y, w=7):
    # x,y: B,3,H,W in [0,1]
    pad = w // 2
    mu_x = F.avg_pool2d(F.pad(x, (pad,) * 4, mode="replicate"), w, 1)
    mu_y = F.avg_pool2d(F.pad(y, (pad,) * 4, mode="replicate"), w, 1)
    sx = F.avg_pool2d(F.pad(x * x, (pad,) * 4, mode="replicate"), w, 1) - mu_x * mu_x
    sy = F.avg_pool2d(F.pad(y * y, (pad,) * 4, mode="replicate"), w, 1) - mu_y * mu_y
    sxy = F.avg_pool2d(F.pad(x * y, (pad,) * 4, mode="replicate"), w, 1) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2 + 1e-8))
    return 1.0 - m.mean()


def total_loss(Jout, delta, I, GT, loss_version="v2"):
    # Charbonnier
    l1 = torch.sqrt((Jout - GT) ** 2 + 1e-6).mean()
    l_ssim = ssim_loss(Jout, GT)
    yO, yG = luma(Jout), luma(GT)
    gO, gG = sobel_mag(yO), sobel_mag(yG)
    l_grad = (gO - gG).abs().mean()
    cO = Jout - yO
    cG = GT - yG
    l_chroma = (cO - cG).abs().mean()
    satO, satG = saturation(Jout), saturation(GT)
    gradG = sobel_mag(yG)
    smooth = ((yG > 0.15) & (gradG < 0.08)).float()
    green_h = (torch.relu(green_excess(Jout) - green_excess(GT) - 0.02) * smooth).mean()
    l_reg = delta.abs().mean() + 0.5 * (delta[:, :, :, 1:] - delta[:, :, :, :-1]).abs().mean() + 0.5 * (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean()
    if loss_version == "v1":
        # 第一轮 original 配方：以 PSNR/SSIM 为主（后续用 guard 修正 OEI/色彩）
        sat_h = torch.relu(satO - satG - 0.05).mean()
        dark_h = torch.relu(0.02 - yO).mean()
        loss = l1 + 0.10 * l_ssim + 0.05 * l_grad + 0.10 * l_chroma + 0.5 * green_h + 0.10 * sat_h + 0.10 * dark_h + 0.05 * l_reg
        parts = dict(l1=l1.item(), ssim=l_ssim.item(), grad=l_grad.item(), chroma=l_chroma.item(), green=green_h.item(),
                     sat=sat_h.item(), dark=dark_h.item(), halo=0.0, reg=l_reg.item())
        return loss, parts
    # v2：对称饱和度 + 绿偏 + 白晕 + 暗部保真（会在高 lr 微调时牺牲像素拟合，仅作对照）
    l_sat = (satO - satG).abs().mean()
    sat_over = torch.relu(satO - satG - 0.05).mean()
    gO2, gG2 = green_excess(Jout), green_excess(GT)
    l_green_abs = ((gO2 - gG2).abs() * smooth).mean()
    thr = torch.quantile(gradG.flatten(1), 0.90, dim=1).view(-1, 1, 1, 1)
    edge = (gradG > thr).float()
    edge = F.max_pool2d(edge, 9, stride=1, padding=4)
    low_sat = torch.clamp(1.0 - satO / 0.25, 0.0, 1.0)
    l_halo = (torch.relu(yO - yG - 0.005) * edge * low_sat).mean()
    dark_mask = (yG < 0.15).float()
    l_dark = ((yO - yG).abs() * dark_mask).mean()
    loss = (l1 + 0.08 * l_ssim + 0.03 * l_grad + 0.05 * l_chroma + 0.10 * l_sat + 0.05 * sat_over
            + 0.5 * l_green_abs + 0.5 * green_h + 2.0 * l_halo + 0.05 * l_dark + 0.05 * l_reg)
    parts = dict(l1=l1.item(), ssim=l_ssim.item(), grad=l_grad.item(), chroma=l_chroma.item(), green=green_h.item(),
                 sat=l_sat.item(), dark=l_dark.item(), halo=l_halo.item(), reg=l_reg.item())
    return loss, parts


def load_dataset(ids):
    arrs = {}
    for sid in ids:
        I = load_img(os.path.join(DATA, f"{sid}_hazy.png"))
        J = load_img(os.path.join(DF_DIR, f"{sid}_dehazeformer.png"))
        G = load_img(os.path.join(DATA, f"{sid}_GT.png"))
        arrs[sid] = (I, J, G)
    return arrs


def random_batch(arrs, ids, batch, patch, rng):
    Is, Js, Gs = [], [], []
    for _ in range(batch):
        sid = ids[rng.integers(len(ids))]
        I, J, G = arrs[sid]
        H, W = G.shape[:2]
        y = rng.integers(0, H - patch + 1)
        x = rng.integers(0, W - patch + 1)
        ip = I[y:y + patch, x:x + patch]
        jp = J[y:y + patch, x:x + patch]
        gp = G[y:y + patch, x:x + patch]
        # augmentation flip/rot90
        if rng.random() < 0.5:
            ip, jp, gp = ip[:, ::-1], jp[:, ::-1], gp[:, ::-1]
        if rng.random() < 0.5:
            ip, jp, gp = ip[::-1], jp[::-1], gp[::-1]
        k = rng.integers(4)
        if k:
            ip, jp, gp = np.rot90(ip, k), np.rot90(jp, k), np.rot90(gp, k)
        Is.append(ip.copy()); Js.append(jp.copy()); Gs.append(gp.copy())
    I_t = torch.from_numpy(np.stack(Is).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    J_t = torch.from_numpy(np.stack(Js).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    G_t = torch.from_numpy(np.stack(Gs).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    return I_t, J_t, G_t


@torch.no_grad()
def evaluate(model, arrs, ids):
    model.eval()
    ps, ss = [], []
    for sid in ids:
        I, J, G = arrs[sid]
        I_t = to_tensor(I); J_t = to_tensor(J); Gf = G.astype(np.float32) / 255.0
        out, _ = model(I_t, J_t)
        out = out[0].permute(1, 2, 0).cpu().numpy()
        ps.append(float(10 * np.log10(1 / np.mean((out - Gf) ** 2))))
        ss.append(float(ssim_fn(Gf, out, data_range=1.0, channel_axis=-1)))
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="fold0")
    ap.add_argument("--val-ids", default=",".join(VAL_IDS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "前期调查", "模型", "PGRefine"))
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-ckpt", default="", help="可选：从已有权重大继续训练（用于第二轮 loss 修正后的微调）")
    ap.add_argument("--loss-version", choices=["v1", "v2"], default="v1")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    val_ids = [s.strip().zfill(2) for s in args.val_ids.split(",") if s.strip()]
    all_ids = [f"{i:02d}" for i in range(1, 51)]
    train_ids = [i for i in all_ids if i not in val_ids]
    print(f"train {len(train_ids)} val {len(val_ids)} ({val_ids})", flush=True)
    t0 = time.time()
    arrs = load_dataset(all_ids)
    print(f"loaded dataset in {time.time()-t0:.1f}s", flush=True)
    model = PGRefine(cin=16, base=args.base)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"PGRefine params = {nparam/1e3:.1f} k", flush=True)
    if args.init_ckpt:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"])
        print(f"initialized from {args.init_ckpt} (epoch {ck0.get('epoch')}, val_psnr {ck0.get('val_psnr')})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    out_dir = os.path.join(args.out_dir, args.fold)
    os.makedirs(out_dir, exist_ok=True)
    if args.bench:
        model.train()
        for i in range(args.bench):
            tb = time.time()
            I, J, G = random_batch(arrs, train_ids, args.batch, args.patch, rng)
            out, delta = model(I, J)
            loss, parts = total_loss(out, delta, I, G, args.loss_version)
            opt.zero_grad(); loss.backward(); opt.step()
            print(f"bench step {i+1}: {time.time()-tb:.2f}s loss {loss.item():.4f}", flush=True)
        return

    log_path = os.path.join(out_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "step", "loss", "l1", "ssim", "grad", "chroma", "green", "sat", "dark", "halo", "reg", "lr"])
    best_psnr = -1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = []
        for step in range(1, args.steps + 1):
            I, J, G = random_batch(arrs, train_ids, args.batch, args.patch, rng)
            out, delta = model(I, J)
            loss, parts = total_loss(out, delta, I, G, args.loss_version)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss.append(loss.item())
            if step % 20 == 0 or step == 1:
                print(f"ep {ep:02d} step {step:03d} loss {np.mean(ep_loss[-20:]):.4f} l1 {parts['l1']:.4f} green {parts['green']:.5f}", flush=True)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([ep, step, loss.item(), parts['l1'], parts['ssim'], parts['grad'], parts['chroma'], parts['green'], parts['sat'], parts['dark'], parts['halo'], parts['reg'], opt.param_groups[0]['lr']])
        sched.step()
        t1 = time.time()
        vpsnr, vssim = evaluate(model, arrs, val_ids)
        print(f"[val] ep {ep:02d} PSNR {vpsnr:.4f} SSIM {vssim:.4f}  ({time.time()-t1:.1f}s)", flush=True)
        ckpt = os.path.join(out_dir, "last.pt")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "val_psnr": vpsnr, "val_ssim": vssim}, ckpt)
        if vpsnr > best_psnr:
            best_psnr = vpsnr
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "val_psnr": vpsnr, "val_ssim": vssim}, os.path.join(out_dir, "best.pt"))
        # baseline validation
        if ep == 1:
            bp, bs = [], []
            for sid in val_ids:
                I, J, G = arrs[sid]
                Gf = G.astype(np.float32) / 255.0; Jf = J.astype(np.float32) / 255.0
                bp.append(float(10 * np.log10(1 / np.mean((Jf - Gf) ** 2))))
                bs.append(float(ssim_fn(Gf, Jf, data_range=1.0, channel_axis=-1)))
            print(f"[val baseline DF] PSNR {np.mean(bp):.4f} SSIM {np.mean(bs):.4f}", flush=True)
    print("done. best val psnr", best_psnr, flush=True)


if __name__ == "__main__":
    main()