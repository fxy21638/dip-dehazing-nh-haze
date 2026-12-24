# -*- coding: utf-8 -*-
"""用微调后的 DehazeFormer-MCT 权重在指定图片上推理，输出 PNG 与逐图指标 CSV。
用法:
  python 31_df_ft_infer.py --ckpt ckpt/ft3/best.pt --ids 01-50 --out out/ft3
"""
import argparse
import csv
import importlib.util
import os
import sys
import numpy as np
from PIL import Image
import torch
from skimage.metrics import structural_similarity as ssim_fn

ROOT = "/root/autodl-tmp/nh"
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def parse_ids(s):
    if s == "all":
        return [f"{i:02d}" for i in range(1, 56)]
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += [f"{i:02d}" for i in range(int(a), int(b) + 1)]
        elif part.strip():
            out.append(f"{int(part):02d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default="01-50")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ft", os.path.join(ROOT, "scripts", "30_df_finetune_gpu.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    net = m.load_model().cuda().eval()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state_dict"])
    print(f"ckpt {args.ckpt} iter {ck.get('iter')} val_psnr {ck.get('val_psnr'):.4f} val_ssim {ck.get('val_ssim'):.4f} val_hp {ck.get('val_hp'):.3f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    with torch.no_grad():
        for sid in parse_ids(args.ids):
            I = np.asarray(Image.open(os.path.join(ROOT, "data", f"{sid}_hazy.png")).convert("RGB"), np.float32) / 255.0
            x = torch.from_numpy(I).permute(2, 0, 1)[None].cuda() * 2 - 1
            out = net(x).clamp_(-1, 1)[0] * 0.5 + 0.5
            out = out.permute(1, 2, 0).cpu().numpy()
            Image.fromarray((out * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(os.path.join(args.out, f"{sid}_dfft.png"))
            gp = os.path.join(ROOT, "data", f"{sid}_GT.png")
            if os.path.exists(gp):
                G = np.asarray(Image.open(gp).convert("RGB"), np.float32) / 255.0
                mse = float(((out - G) ** 2).mean())
                rows.append(dict(id=sid, psnr=10 * np.log10(1 / mse), ssim=float(ssim_fn(G, out, data_range=1, channel_axis=-1))))
    if rows:
        with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"mean PSNR {np.mean([r['psnr'] for r in rows]):.4f} SSIM {np.mean([r['ssim'] for r in rows]):.4f} over {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
