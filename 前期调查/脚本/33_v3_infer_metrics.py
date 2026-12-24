# -*- coding: utf-8 -*-
"""PG-Refine v3 批量推理 + 指标（云端 GPU / 本地 CPU 均可）。
用法:
  python 33_v3_infer_metrics.py --ckpt ckpt/PGRefineV3/gpu_ft3/best.pt --ids 01-50 \
      --data-dir data --df-dir out/ft3 --df-pattern "{id}_dfft.png" --out out/v3_ft3 --device cuda
输出: {id}_v3.png、metrics.csv（逐图 PSNR/SSIM/HP + 六处裁片 PSNR/HP）。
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

HERE = os.path.dirname(os.path.abspath(__file__))
CROPS = {  # 六处顽固问题 (x0,y0,x1,y1)
    "c02": (180, 80, 660, 440), "c03": (0, 0, 480, 360), "c04": (320, 100, 800, 460),
    "c07": (640, 60, 1120, 420), "c09": (1040, 820, 1520, 1180), "c21": (300, 40, 780, 400),
}


def parse_ids(spec):
    if spec.lower() == "all":
        return [f"{i:02d}" for i in range(1, 56)]
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-"); out += [f"{i:02d}" for i in range(int(a), int(b) + 1)]
        elif part.strip():
            out.append(f"{int(part):02d}")
    return out


def hp_ratio(a, b):
    a = a - cv_blur(a); b = b - cv_blur(b)
    return float(np.sqrt((a ** 2).mean() / ((b ** 2).mean() + 1e-12)))


def cv_blur(y):
    import cv2
    return cv2.GaussianBlur(y, (0, 0), 6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default="01-50")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--df-dir", required=True)
    ap.add_argument("--df-pattern", default="{id}_dehazeformer.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default="v3")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("v3t", os.path.join(HERE, "19_pg_refine_v3_train.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = m.PGRefineV3(base=ck["args"]["base"]).to(device)
    net.load_state_dict(ck["model"]); net.eval()
    print(f"ckpt {args.ckpt} epoch {ck.get('epoch')} val_psnr {ck.get('val_psnr'):.4f} "
          f"val_ssim {ck.get('val_ssim'):.4f} val_hp {ck.get('val_hp', float('nan')):.3f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    with torch.no_grad():
        for sid in parse_ids(args.ids):
            I = np.asarray(Image.open(os.path.join(args.data_dir, f"{sid}_hazy.png")).convert("RGB"), np.uint8)
            J = np.asarray(Image.open(os.path.join(args.df_dir, args.df_pattern.format(id=sid))).convert("RGB"), np.uint8)
            out, _ = net(m.to_t(I).to(device), m.to_t(J).to(device))
            out = out[0].permute(1, 2, 0).cpu().numpy()
            Image.fromarray((out * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(os.path.join(args.out, f"{sid}_{args.suffix}.png"))
            gp = os.path.join(args.data_dir, f"{sid}_GT.png")
            if not os.path.exists(gp):
                continue
            G = np.asarray(Image.open(gp).convert("RGB"), np.float32) / 255.0
            row = dict(id=sid, psnr=10 * np.log10(1 / np.mean((out - G) ** 2)),
                       ssim=float(ssim_fn(G, out, data_range=1, channel_axis=-1)), hp=hp_ratio(out.mean(-1), G.mean(-1)))
            for k, (x0, y0, x1, y1) in CROPS.items():
                o = out[y0:y1, x0:x1]; g = G[y0:y1, x0:x1]
                row[f"{k}_psnr"] = 10 * np.log10(1 / np.mean((o - g) ** 2))
                row[f"{k}_hp"] = hp_ratio(o.mean(-1), g.mean(-1))
            rows.append(row)
            print(sid, f"PSNR {row['psnr']:.2f} SSIM {row['ssim']:.4f} HP {row['hp']:.3f}", flush=True)
    if rows:
        keys = list(rows[0].keys())
        with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        mean = {k: float(np.mean([r[k] for r in rows])) for k in keys if k != "id"}
        print("MEAN over", len(rows), " ".join(f"{k}={v:.4f}" for k, v in mean.items()), flush=True)
        with open(os.path.join(args.out, "metrics_mean.txt"), "w") as f:
            f.write(" ".join(f"{k}={v:.4f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
