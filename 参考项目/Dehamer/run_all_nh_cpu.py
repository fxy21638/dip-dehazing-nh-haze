# -*- coding: utf-8 -*-
"""
Dehamer 全 55 幅 CPU 推理脚本（不改动官方算法/指标口径，只做批量与逐图记录）。

用法（在 参考项目\Dehamer 目录下）：
    python run_all_nh_cpu.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir NH_results_all
    python run_all_nh_cpu.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir NH_results_all --ids 1-55
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from skimage.metrics import structural_similarity as ssim_fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from swin_unet import UNet_emb  # noqa: E402

MEAN = torch.tensor([0.64, 0.6, 0.58])[:, None, None]
STD = torch.tensor([0.14, 0.15, 0.152])[:, None, None]


def parse_ids(s):
    if s == "all":
        return list(range(1, 56))
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="NH_results_all")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "ckpts", "NH", "model.safetensors"))
    ap.add_argument("--ids", default="all")
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 16)
    net = UNet_emb()
    sd = load_file(args.ckpt)
    missing, unexpected = net.load_state_dict(sd, strict=True)
    net.eval()
    print(f"loaded {args.ckpt} | params={sum(p.numel() for p in net.parameters())/1e6:.2f}M")

    out_dir = os.path.join(HERE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i in parse_ids(args.ids):
        hz_p = os.path.join(args.data_dir, f"{i:02d}_hazy.png")
        gt_p = os.path.join(args.data_dir, f"{i:02d}_GT.png")
        hz = np.asarray(Image.open(hz_p).convert("RGB"), np.float32) / 255.0
        gt = np.asarray(Image.open(gt_p).convert("RGB"), np.float32) / 255.0
        h, w = hz.shape[:2]
        # 官方 ValData：topleft 裁剪到 16 的倍数（1600×1200 本身满足，不裁）
        H, W = h - h % 16, w - w % 16
        hz_t = torch.from_numpy(hz[:H, :W]).permute(2, 0, 1)[None]
        hz_t = (hz_t - MEAN) / STD
        t0 = time.time()
        with torch.no_grad():
            out_t = net(hz_t)  # 不 clamp，与官方 to_psnr / to_ssim 口径一致
        dt = time.time() - t0
        out = out_t[0].permute(1, 2, 0).numpy()  # float，可能超出 [0,1]（官方按未截断值算指标）
        gt_c = gt[:H, :W]
        mse = float(np.mean((out - gt_c) ** 2))
        psnr = 10.0 * np.log10(1.0 / mse)
        ssim = float(ssim_fn(out, gt_c, data_range=1, channel_axis=-1))
        save_np = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(save_np).save(os.path.join(out_dir, f"{i:02d}_dehamer.png"))
        rows.append(dict(id=f"{i:02d}", psnr=psnr, ssim=ssim, sec=dt))
        print(f"{i:02d}: Dehamer {psnr:.2f} dB / {ssim:.4f}  ({dt:.1f}s)", flush=True)

    csv_p = os.path.join(out_dir, "metrics.csv")
    with open(csv_p, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"mean PSNR={np.mean([r['psnr'] for r in rows]):.2f} dB, mean SSIM={np.mean([r['ssim'] for r in rows]):.4f}, "
          f"total {sum(r['sec'] for r in rows):.1f}s -> {csv_p}")


if __name__ == "__main__":
    main()