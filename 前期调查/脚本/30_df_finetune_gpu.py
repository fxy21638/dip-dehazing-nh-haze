# -*- coding: utf-8 -*-
"""DehazeFormer-MCT（逐像素颜色曲线模型）结构感知微调 —— GPU 版。

要点:
  - MCT 结构 = 256×256 低分辩率预测逐像素 3D 颜色曲线 + 全分辩率 grid_sample 映射；
    输出是输入像素值的逐点函数，所以“细节丢失”本质是局部曲线斜率偏保守（L1 最优解）。
  - 微调把损失从纯 L1 改为 Charbonnier + SSIM + 多尺度 Sobel，促使曲线在浓雾区给出更大的局部对比增益；
  - 训练只使用 01–50（40 训练 / 10 验证），51–55 不参与；按验证集 PSNR 选模型。
用法:
  python 30_df_finetune_gpu.py --iters 3000 --batch 2 --lr 1e-4 --eval-every 200 --tag ft1
"""
import argparse
import csv
import importlib.util
import os
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn

ROOT = "/root/autodl-tmp/nh"
DATA = os.path.join(ROOT, "data")
DF_DIR = os.path.join(ROOT, "df")
VAL_IDS = ["05", "09", "11", "19", "22", "30", "33", "36", "40", "46"]


def load_model():
    spec = importlib.util.spec_from_file_location("dhf", os.path.join(DF_DIR, "dehazeformer.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    net = m.MCT()
    net.load_state_dict(torch.load(os.path.join(DF_DIR, "dehazeformer.pth"), map_location="cpu", weights_only=False)["state_dict"])
    # 官方实现的坐标网格建在 CPU 上，GPU 推理会报设备不一致；这里改成跟随输入设备
    import types

    def get_coord(self, x):
        B, _, H, W = x.size()
        coordh, coordw = torch.meshgrid([torch.linspace(-1, 1, H, device=x.device), torch.linspace(-1, 1, W, device=x.device)], indexing="ij")
        coordh = coordh.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1)
        coordw = coordw.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1)
        return coordw.detach(), coordh.detach()
    net.get_coord = types.MethodType(get_coord, net)
    return net


def load_img(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)


def sobel_mag(y):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=y.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(p, kx); gy = F.conv2d(p, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def box(x, k=7):
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p,) * 4, mode="replicate"), k, stride=1)


def ssim_loss(x, y):
    mu_x, mu_y = box(x), box(y)
    sxx = box(x * x) - mu_x * mu_x; syy = box(y * y) - mu_y * mu_y; sxy = box(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2 + 1e-8))
    return 1.0 - m.mean()


def grad_loss(yO, yG):
    l = (sobel_mag(yO) - sobel_mag(yG)).abs().mean()
    d, g = F.avg_pool2d(yO, 2), F.avg_pool2d(yG, 2)
    l2 = (sobel_mag(d) - sobel_mag(g)).abs().mean()
    d, g = F.avg_pool2d(d, 2), F.avg_pool2d(g, 2)
    return (l + l2 + (sobel_mag(d) - sobel_mag(g)).abs().mean()) / 3


def total_loss(out, GT, w_ssim=0.2, w_grad=0.4):
    l1 = torch.sqrt((out - GT) ** 2 + 1e-6).mean()
    yO = out.mean(1, keepdim=True); yG = GT.mean(1, keepdim=True)
    lg = grad_loss(yO, yG)
    ls = ssim_loss(out, GT)
    return l1 + w_ssim * ls + w_grad * lg, dict(l1=l1.item(), ssim=ls.item(), grad=lg.item())


def augment(a, rng):
    if rng.random() < 0.5: a = a[:, ::-1]
    if rng.random() < 0.5: a = a[::-1]
    k = rng.integers(4)
    if k: a = np.rot90(a, k)
    return np.ascontiguousarray(a)


@torch.no_grad()
def evaluate(net, arrs, ids, device):
    net.eval()
    ps, ss, hp = [], [], []
    for sid in ids:
        I, G = arrs[sid]
        out = net(to_t(I).to(device) * 2 - 1).clamp_(-1, 1)[0] * 0.5 + 0.5
        out = out.permute(1, 2, 0).cpu().numpy()
        Gf = G
        ps.append(float(10 * np.log10(1 / np.mean((out - Gf) ** 2))))
        ss.append(float(ssim_fn(Gf, out, data_range=1.0, channel_axis=-1)))
        yO = torch.from_numpy(out.mean(-1))[None, None]; yG = torch.from_numpy(Gf.mean(-1))[None, None]
        ho = yO - box(yO); hg = yG - box(yG)
        hp.append(float(torch.sqrt((ho ** 2).mean() / ((hg ** 2).mean() + 1e-12))))
    net.train()
    return float(np.mean(ps)), float(np.mean(ss)), float(np.mean(hp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--w-ssim", type=float, default=0.2)
    ap.add_argument("--w-grad", type=float, default=0.4)
    ap.add_argument("--crop", type=int, default=0, help="0=整图 1600x1200；否则随机裁 square")
    ap.add_argument("--tag", default="ft1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-aug", action="store_true", help="不做翻转/旋转（预训练模型对翻转敏感）")
    ap.add_argument("--freeze-backbone", action="store_true", help="冻结 patch_embed~layer3，只训练解码侧")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out_dir = os.path.join(ROOT, "ckpt", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    all_ids = [f"{i:02d}" for i in range(1, 51)]
    train_ids = [i for i in all_ids if i not in VAL_IDS]
    arrs = {}
    for sid in all_ids:
        arrs[sid] = (load_img(os.path.join(DATA, f"{sid}_hazy.png")), load_img(os.path.join(DATA, f"{sid}_GT.png")))
    net = load_model().to(device)
    if args.freeze_backbone:
        frozen = {"patch_embed", "layer1", "patch_merge1", "layer2", "patch_merge2", "layer3"}
        n_free = 0
        for name, p in net.named_parameters():
            # MCT 的骨干挂在 basenet 下，参数名形如 basenet.layer3.blocks...
            top = name.split(".")
            top = top[1] if top[0] == "basenet" and len(top) > 1 else top[0]
            if top in frozen:
                p.requires_grad = False
                n_free += p.numel()
        print(f"frozen {n_free/1e3:.1f}k params", flush=True)
        opt_params = [p for p in net.parameters() if p.requires_grad]
    else:
        opt_params = net.parameters()
    net.train()
    b0 = evaluate(net, arrs, VAL_IDS, device)
    print(f"[baseline] val PSNR {b0[0]:.4f} SSIM {b0[1]:.4f} HP {b0[2]:.3f}", flush=True)

    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / args.iters))))
    log = open(os.path.join(out_dir, "log.csv"), "a", newline="")
    w = csv.writer(log)
    if log.tell() == 0:
        w.writerow(["iter", "loss", "l1", "ssim", "grad", "val_psnr", "val_ssim", "val_hp", "sec"])
    best = -1e9
    t0 = time.time()
    hist = []
    for it in range(1, args.iters + 1):
        Is, Gs = [], []
        k = 0 if args.no_aug else rng.integers(8)   # 同一批用同一旋转角，保证形状一致
        for _ in range(args.batch):
            I, G = arrs[train_ids[rng.integers(len(train_ids))]]
            if k:   # 同一对图像做相同翻转/旋转
                I, G = np.rot90(I, k % 4), np.rot90(G, k % 4)
                if k >= 4:
                    I, G = I[:, ::-1], G[:, ::-1]
            if args.crop:
                H, W = I.shape[:2]; c = args.crop
                y = rng.integers(0, H - c + 1); x = rng.integers(0, W - c + 1)
                I, G = I[y:y + c, x:x + c], G[y:y + c, x:x + c]
            Is.append(I); Gs.append(G)
        I_t = torch.from_numpy(np.stack(Is).astype(np.float32)).permute(0, 3, 1, 2).to(device)
        G_t = torch.from_numpy(np.stack(Gs).astype(np.float32)).permute(0, 3, 1, 2).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(I_t * 2 - 1)
        out = out.float().clamp(-1, 1) * 0.5 + 0.5
        loss, parts = total_loss(out, G_t, args.w_ssim, args.w_grad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        hist.append(loss.item())
        if it % 20 == 0:
            print(f"it {it:05d} loss {np.mean(hist[-20:]):.4f} l1 {parts['l1']:.4f} ssim {parts['ssim']:.4f} grad {parts['grad']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if it % args.eval_every == 0 or it == args.iters:
            vp, vs, vh = evaluate(net, arrs, VAL_IDS, device)
            print(f"[val] it {it:05d} PSNR {vp:.4f} SSIM {vs:.4f} HP {vh:.3f} ({time.time()-t0:.0f}s)", flush=True)
            w.writerow([it, f"{np.mean(hist[-args.eval_every:]):.5f}", parts['l1'], parts['ssim'], parts['grad'], f"{vp:.4f}", f"{vs:.4f}", f"{vh:.3f}", f"{time.time()-t0:.0f}"])
            log.flush()
            torch.save({"state_dict": net.state_dict(), "iter": it, "val_psnr": vp, "val_ssim": vs, "val_hp": vh, "args": vars(args)}, os.path.join(out_dir, f"it{it:05d}.pt"))
            if vp > best:
                best = vp
                torch.save({"state_dict": net.state_dict(), "iter": it, "val_psnr": vp, "val_ssim": vs, "val_hp": vh, "args": vars(args)}, os.path.join(out_dir, "best.pt"))
    print(f"done. best val psnr {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
