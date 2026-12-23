# -*- coding: utf-8 -*-
"""Line A / P3 安全守护后处理（作用在 PG-Refine 输出上，不训练、不使用 GT）：
  1) sat_match: 若 PG 在某像素的饱和度低于 DF 基线，则按比例恢复色度（不超 DF 饱和度）；
  2) dark_clamp: DF 暗部像素处不把亮度进一步抬高（恢复 OEI_dark）；
  3) dehalo: 低饱和强边缘带内对正向局部亮度过冲做软抑制（白晕守护，gamma 可调）；
  4) fog_contrast: 残雾区域（hazy 明显亮于输出处）的轻度局部对比恢复（可选，gain 可调）。
用法:
  python 13_pg_guard.py --data-dir <数据> --base-dir <DF输出> --pred-dir <PG输出> --ids 01-50 \
      --out-dir <输出目录> --sat-match 1.0 --dark-clamp 1.0 --dehalo 0.0 --fog-gain 0.0
"""
import argparse
import os
import numpy as np
import cv2
from PIL import Image


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def save(p, a):
    Image.fromarray((np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(p)


def Y(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def sat(a):
    mx = a.max(-1); mn = a.min(-1)
    return (mx - mn) / (mx + 1e-6)


def gradmag(y):
    gy, gx = np.gradient(y)
    return np.sqrt(gx * gx + gy * gy)


def parse_ids(spec):
    spec = str(spec).strip()
    if spec.lower() == "all":
        return [f"{i:02d}" for i in range(1, 56)]
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(f"{i:02d}" for i in range(int(a), int(b) + 1))
        elif part:
            out.append(f"{int(part):02d}")
    return out


def sat_match(J0, J1, w=1.0, extra=0.0):
    if w <= 0:
        return J1
    y1 = Y(J1); s0 = sat(J0); s1 = sat(J1)
    target = np.maximum(s1, s0 * (1.0 + extra))
    ratio = np.clip((target - s1) / (s1 + 1e-6), 0.0, 1.0)
    scale = 1.0 + w * ratio
    C1 = J1 - y1[..., None]
    return np.clip(y1[..., None] + C1 * scale[..., None], 0.0, 1.0)


def dark_clamp(J0, J1, w=1.0, thr=0.025):
    if w <= 0:
        return J1
    y0 = Y(J0); y1 = Y(J1)
    dmask = (y0 < thr)
    add = np.where(dmask, -w * np.maximum(0.0, y1 - y0), 0.0)
    return np.clip(J1 + add[..., None], 0.0, 1.0)


def dehalo(J0, J1, gamma=0.2, sigma=8.0):
    if gamma <= 0:
        return J1
    y0 = Y(J0); y1 = Y(J1)
    g = np.maximum(gradmag(y0), gradmag(y1))
    thr = np.quantile(g, 0.90)
    edge = (g > thr).astype(np.float32)
    edge = cv2.dilate(edge, np.ones((9, 9), np.uint8))
    s1 = sat(J1)
    low = np.clip(1.0 - s1 / 0.25, 0.0, 1.0)
    detail = y1 - cv2.GaussianBlur(y1, (0, 0), sigma)
    y2 = y1 - gamma * np.maximum(0.0, detail) * edge * low
    return np.clip(J1 + (y2 - y1)[..., None], 0.0, 1.0)


def fog_contrast(I, J1, gain=0.0, sigma=8.0, thr=0.05):
    if gain <= 0:
        return J1
    yI = Y(I); y1 = Y(J1)
    # 残雾代理：hazy 比去雾输出更亮，且输出局部较平滑（梯度小）
    m1 = np.clip((yI - y1 - thr) / 0.08, 0.0, 1.0)
    g = gradmag(y1)
    m2 = np.clip((0.06 - g) / 0.04, 0.0, 1.0)
    m = m1 * m2
    detail = y1 - cv2.GaussianBlur(y1, (0, 0), sigma)
    y2 = y1 + gain * detail * m
    return np.clip(J1 + (y2 - y1)[..., None], 0.0, 1.0)


def apply_guard(I, J0, J1, args):
    out = sat_match(J0, J1, args.sat_match, args.sat_extra)
    out = dark_clamp(J0, out, args.dark_clamp, args.dark_thr)
    out = dehalo(J0, out, args.dehalo, args.dehalo_sigma)
    out = fog_contrast(I, out, args.fog_gain, args.fog_sigma, args.fog_thr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--ids", default="01-50")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sat-match", type=float, default=1.0)
    ap.add_argument("--sat-extra", type=float, default=0.0)
    ap.add_argument("--dark-clamp", type=float, default=1.0)
    ap.add_argument("--dark-thr", type=float, default=0.025)
    ap.add_argument("--dehalo", type=float, default=0.0)
    ap.add_argument("--dehalo-sigma", type=float, default=8.0)
    ap.add_argument("--fog-gain", type=float, default=0.0)
    ap.add_argument("--fog-sigma", type=float, default=8.0)
    ap.add_argument("--fog-thr", type=float, default=0.05)
    ap.add_argument("--suffix", default="guard")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for sid in parse_ids(args.ids):
        I = load(os.path.join(args.data_dir, f"{sid}_hazy.png"))
        J0 = load(os.path.join(args.base_dir, f"{sid}_dehazeformer.png"))
        J1 = load(os.path.join(args.pred_dir, f"{sid}_pgrefine.png"))
        out = apply_guard(I, J0, J1, args)
        save(os.path.join(args.out_dir, f"{sid}_{args.suffix}.png"), out)
        print(f"{sid} done", flush=True)


if __name__ == "__main__":
    main()