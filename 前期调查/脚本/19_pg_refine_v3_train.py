# -*- coding: utf-8 -*-
"""PG-Refine v3（结构细化版）训练 / 验证。

与 v1/v2（141.3k，残差上限 ±0.06，L1 为主）的区别：
  1) 残差上限提高到 ±0.25（诊断：六处难例的 DF 误差 RMSE 约 19/255，旧上限 15/255 从结构上无法修复）；
  2) 输入显式加入“有雾图高频”及其局部对比度归一化版本（浓雾区高频被衰减到 GT 的 6%–12%，但仍与 GT 结构相关）；
  3) 网络增加一条全分辩率的“有雾高频再注入”通路：Δ = 0.25·tanh(·) + a ⊙ HP_norm(I)；
  4) 损失加大梯度(多尺度 Sobel)与 SSIM 权重，弱化 |Δ| 正则，避免 L1 主导的模糊解。
纪律：只用 01–50（40 训练 / 10 验证），51–55 不参与任何训练或选型。
用法:
  python 19_pg_refine_v3_train.py --run run1 --epochs 40 --steps 300 --patch 160 --batch 6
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
CAP = 0.25
GAIN_CAP = 0.08


def load_img(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def to_t(u8):
    return torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def box(x, k=15):
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p,) * 4, mode="replicate"), k, stride=1)


def luma(a):
    return 0.299 * a[:, 0:1] + 0.587 * a[:, 1:2] + 0.114 * a[:, 2:3]


def sobel_mag(y):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=y.device, dtype=y.dtype).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(p, kx); gy = F.conv2d(p, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def green_excess(a):
    return a[:, 1:2] - 0.5 * (a[:, 0:1] + a[:, 2:3])


def features(I, J):
    yI, yJ = luma(I), luma(J)
    mI = box(yI)
    hI = yI - mI                                   # 有雾图高频（原始）
    sI = torch.sqrt(torch.clamp(box(yI * yI) - mI * mI, min=1e-6))
    hIn = torch.clamp(hI / sI, -6.0, 6.0)            # 局部对比度归一化
    hJ = yJ - box(yJ)
    dark = I.min(dim=1, keepdim=True)[0]
    dark = -F.max_pool2d(-F.pad(dark, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
    return torch.cat([I, J, dark, hI, hIn, hJ, sobel_mag(yI), sobel_mag(yJ)], dim=1)  # 12 ch


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        g = 8 if cout % 8 == 0 else 1
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.gn1 = nn.GroupNorm(g, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.gn2 = nn.GroupNorm(g, cout)
        self.skip = nn.Conv2d(cin, cout, 1, stride=stride) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class PGRefineV3(nn.Module):
    def __init__(self, cin=12, base=32, stem=16):
        super().__init__()
        self.s0 = ConvBlock(cin, stem)                 # 全分辨率主干（细线条不经过下采样）
        self.e1 = ConvBlock(cin, base)
        self.e2 = ConvBlock(base, base * 2, stride=2)
        self.e3 = ConvBlock(base * 2, base * 4, stride=2)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base + stem, 6, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, I, J):
        f = features(I, J)
        hIn = f[:, 5:6]
        x1 = self.e1(f)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        h = self.d2(torch.cat([self.u2(x3), x2], dim=1))
        h = self.d1(torch.cat([self.u1(h), x1], dim=1))
        o = self.head(torch.cat([h, self.s0(f)], dim=1))
        delta = CAP * torch.tanh(o[:, 0:3]) + GAIN_CAP * torch.sigmoid(o[:, 3:6]) * hIn
        return torch.clamp(J + delta, 0.0, 1.0), delta


def ssim_loss(x, y, w=7):
    p = w // 2
    mu_x = box_pad(x, w); mu_y = box_pad(y, w)
    sxx = box_pad(x * x, w) - mu_x * mu_x
    syy = box_pad(y * y, w) - mu_y * mu_y
    sxy = box_pad(x * y, w) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2 + 1e-8))
    return 1.0 - m.mean()


def box_pad(x, w):
    p = w // 2
    return F.avg_pool2d(F.pad(x, (p,) * 4, mode="replicate"), w, stride=1)


def grad_loss(yO, yG):
    l = (sobel_mag(yO) - sobel_mag(yG)).abs().mean()
    d = F.avg_pool2d(yO, 2) ; g = F.avg_pool2d(yG, 2)
    l2 = (sobel_mag(d) - sobel_mag(g)).abs().mean()
    d = F.avg_pool2d(d, 2); g = F.avg_pool2d(g, 2)
    l3 = (sobel_mag(d) - sobel_mag(g)).abs().mean()
    return (l + l2 + l3) / 3


def total_loss(out, delta, GT):
    l1 = torch.sqrt((out - GT) ** 2 + 1e-6).mean()
    l_ssim = ssim_loss(out, GT)
    yO, yG = luma(out), luma(GT)
    l_grad = grad_loss(yO, yG)
    l_chroma = ((out - yO) - (GT - yG)).abs().mean()
    gradG = sobel_mag(yG)
    smooth = ((yG > 0.15) & (gradG < 0.08)).float()
    green_h = (torch.relu(green_excess(out) - green_excess(GT) - 0.02) * smooth).mean()
    mx = lambda a: a.max(1, keepdim=True)[0]
    mn = lambda a: a.min(1, keepdim=True)[0]
    sat = lambda a: (mx(a) - mn(a)) / (mx(a) + 1e-6)
    sat_over = torch.relu(sat(out) - sat(GT) - 0.05).mean()
    dark_m = (yG < 0.15).float()
    l_dark = ((yO - yG).abs() * dark_m).mean()
    l_reg = delta.abs().mean()
    loss = l1 + 0.20 * l_ssim + 0.40 * l_grad + 0.05 * l_chroma + 0.30 * green_h + 0.05 * sat_over + 0.03 * l_dark + 0.01 * l_reg
    parts = dict(l1=l1.item(), ssim=l_ssim.item(), grad=l_grad.item(), chroma=l_chroma.item(), green=green_h.item(),
                 sat=sat_over.item(), dark=l_dark.item(), reg=l_reg.item())
    return loss, parts


def load_dataset(ids, df_dir=DF_DIR, data_dir=None, df_pattern="{id}_dehazeformer.png"):
    data_dir = data_dir or DATA
    arrs = {}
    for sid in ids:
        arrs[sid] = (load_img(os.path.join(data_dir, f"{sid}_hazy.png")),
                     load_img(os.path.join(df_dir, df_pattern.format(id=sid))),
                     load_img(os.path.join(data_dir, f"{sid}_GT.png")))
    return arrs


def random_batch(arrs, ids, batch, patch, rng):
    Is, Js, Gs = [], [], []
    for _ in range(batch):
        I, J, G = arrs[ids[rng.integers(len(ids))]]
        H, W = G.shape[:2]
        y = rng.integers(0, H - patch + 1); x = rng.integers(0, W - patch + 1)
        ip, jp, gp = I[y:y + patch, x:x + patch], J[y:y + patch, x:x + patch], G[y:y + patch, x:x + patch]
        if rng.random() < 0.5:
            ip, jp, gp = ip[:, ::-1], jp[:, ::-1], gp[:, ::-1]
        if rng.random() < 0.5:
            ip, jp, gp = ip[::-1], jp[::-1], gp[::-1]
        k = rng.integers(4)
        if k:
            ip, jp, gp = np.rot90(ip, k), np.rot90(jp, k), np.rot90(gp, k)
        Is.append(ip.copy()); Js.append(jp.copy()); Gs.append(gp.copy())
    f = lambda L: torch.from_numpy(np.stack(L).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    return f(Is), f(Js), f(Gs)


@torch.no_grad()
def evaluate(model, arrs, ids, device=torch.device("cpu")):
    model.eval()
    ps, ss, hp = [], [], []
    for sid in ids:
        I, J, G = arrs[sid]
        out, _ = model(to_t(I).to(device), to_t(J).to(device))
        out = out[0].permute(1, 2, 0).cpu().numpy()
        Gf = G.astype(np.float32) / 255.0
        ps.append(float(10 * np.log10(1 / np.mean((out - Gf) ** 2))))
        ss.append(float(ssim_fn(Gf, out, data_range=1.0, channel_axis=-1)))
        a = out.mean(-1) - cv_blur(out.mean(-1)); b = Gf.mean(-1) - cv_blur(Gf.mean(-1))
        hp.append(float(np.sqrt((a ** 2).mean() / ((b ** 2).mean() + 1e-12))))
    model.train()
    return float(np.mean(ps)), float(np.mean(ss)), float(np.mean(hp))


def cv_blur(y):
    import cv2
    return cv2.GaussianBlur(y, (0, 0), 6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default="")
    ap.add_argument("--device", default="cpu", help="cuda 可选；云端 GPU 用")
    ap.add_argument("--df-dir", default=DF_DIR, help="DF 基线输出目录（可指向微调后的 DF 输出）")
    ap.add_argument("--df-pattern", default="{id}_dehazeformer.png")
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--out-root", default=ROOT, help="输出根目录（云端用 /root/autodl-tmp/nh）")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    val_ids = VAL_IDS
    all_ids = [f"{i:02d}" for i in range(1, 51)]
    train_ids = [i for i in all_ids if i not in val_ids]
    print(f"train {len(train_ids)} val {len(val_ids)} {val_ids}", flush=True)
    t0 = time.time()
    arrs = load_dataset(all_ids, args.df_dir, args.data_dir, args.df_pattern)
    print(f"loaded dataset in {time.time()-t0:.1f}s (df_dir={args.df_dir})", flush=True)
    model = PGRefineV3(base=args.base).to(device)
    print(f"PGRefineV3 params = {sum(p.numel() for p in model.parameters())/1e3:.1f} k", flush=True)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
        print(f"init from {args.init}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_dir = os.path.join(args.out_root, "前期调查", "模型", "PGRefineV3", args.run)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.txt"), "w", encoding="utf-8") as f:
        f.write(repr(vars(args)))
    log_path = os.path.join(out_dir, "train_log.csv")
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["epoch", "step", "loss", "l1", "ssim", "grad", "chroma", "green", "sat", "dark", "reg", "lr"])
    with open(os.path.join(out_dir, "val_log.csv"), "a", newline="") as f:
        vw = csv.writer(f)
        if f.tell() == 0:
            vw.writerow(["epoch", "val_psnr", "val_ssim", "val_hp", "sec"])
    best = -1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        t1 = time.time()
        hist = []
        for step in range(1, args.steps + 1):
            I, J, G = random_batch(arrs, train_ids, args.batch, args.patch, rng)
            I, J, G = I.to(device), J.to(device), G.to(device)
            out, delta = model(I, J)
            loss, parts = total_loss(out, delta, G)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            hist.append(loss.item())
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([ep, step, loss.item(), *parts.values(), opt.param_groups[0]["lr"]])
            if step % 50 == 0 or step == 1:
                print(f"ep {ep:02d} step {step:03d} loss {np.mean(hist[-50:]):.4f} l1 {parts['l1']:.4f} grad {parts['grad']:.4f} reg {parts['reg']:.4f}", flush=True)
        sched.step()
        t2 = time.time()
        vp, vs, vh = evaluate(model, arrs, val_ids, device)
        print(f"[val] ep {ep:02d} PSNR {vp:.4f} SSIM {vs:.4f} HP {vh:.3f} (train {time.time()-t1:.0f}s, val {time.time()-t2:.0f}s)", flush=True)
        with open(os.path.join(out_dir, "val_log.csv"), "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{vp:.4f}", f"{vs:.4f}", f"{vh:.3f}", f"{time.time()-t1:.0f}"])
        ck = {"model": model.state_dict(), "args": vars(args), "epoch": ep, "val_psnr": vp, "val_ssim": vs, "val_hp": vh}
        torch.save(ck, os.path.join(out_dir, f"ep{ep:02d}.pt"))
        if vp > best:
            best = vp
            torch.save(ck, os.path.join(out_dir, "best.pt"))
    print(f"done. best val psnr {best}", flush=True)


if __name__ == "__main__":
    main()
