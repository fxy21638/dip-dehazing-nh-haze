# -*- coding: utf-8 -*-
"""
用 DehazeFormer 官方 HuggingFace Demo（IDKiro/DehazeFormer_Demo）的 MCT 混合数据权重，
在 NH-HAZE 附件图上做 CPU 推理，并按 Dehamer 官方同口径（PSNR=10*log10(1/MSE)，SSIM 用 skimage）计算指标。

用法（在 参考项目\DehazeFormer 目录下）：
    python run_demo_on_nh.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir nh_results --ids 51-55
    python run_demo_on_nh.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir nh_results_all --ids all
"""
import argparse
import os
import sys
import time
import csv

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "demo_space"))

from models import dehazeformer  # noqa: E402


def parse_ids(s):
    if s == "all":
        return list(range(1, 56))
    ids = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids += list(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="任务3 附件目录（含 XX_hazy.png / XX_GT.png）")
    ap.add_argument("--out-dir", default="nh_results")
    ap.add_argument("--ids", default="51-55", help="如 51-55 或 all")
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 8)
    net = dehazeformer()
    ckpt = os.path.join(HERE, "demo_space", "saved_models", "dehazeformer.pth")
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
    net.eval()
    print(f"model loaded: {ckpt} | params={sum(p.numel() for p in net.parameters())/1e6:.2f}M")

    out_dir = os.path.join(HERE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i in parse_ids(args.ids):
        hz = os.path.join(args.data_dir, f"{i:02d}_hazy.png")
        gt = os.path.join(args.data_dir, f"{i:02d}_GT.png")
        img = np.asarray(Image.open(hz).convert("RGB"), np.float32) / 255.0
        gt_np = np.asarray(Image.open(gt).convert("RGB"), np.float32) / 255.0
        h, w = img.shape[:2]
        x = torch.from_numpy(img * 2 - 1).permute(2, 0, 1).unsqueeze(0)
        t0 = time.time()
        with torch.no_grad():
            y = net(x).clamp_(-1, 1)[0] * 0.5 + 0.5
        dt = time.time() - t0
        out = y.permute(1, 2, 0).numpy().astype(np.float32)

        mse = float(np.mean((out - gt_np) ** 2))
        psnr = 10.0 * np.log10(1.0 / mse)
        ssim = float(ssim_fn(out, gt_np, data_range=1, channel_axis=-1))
        mse_in = float(np.mean((img - gt_np) ** 2))
        psnr_in = 10.0 * np.log10(1.0 / mse_in)
        ssim_in = float(ssim_fn(img, gt_np, data_range=1, channel_axis=-1))
        Image.fromarray(np.round(out * 255).clip(0, 255).astype(np.uint8)).save(
            os.path.join(out_dir, f"{i:02d}_dehazeformer.png"))
        rows.append(dict(id=f"{i:02d}", psnr_in=psnr_in, ssim_in=ssim_in, psnr=psnr, ssim=ssim, sec=dt))
        print(f"{i:02d}: in {psnr_in:.2f}/{ssim_in:.4f} -> DehazeFormer(MCT mix) {psnr:.2f} dB / {ssim:.4f}  ({dt:.1f}s)")

    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"mean PSNR={np.mean([r['psnr'] for r in rows]):.2f} dB, mean SSIM={np.mean([r['ssim'] for r in rows]):.4f}, "
          f"total {sum(r['sec'] for r in rows):.1f}s")


if __name__ == "__main__":
    main()