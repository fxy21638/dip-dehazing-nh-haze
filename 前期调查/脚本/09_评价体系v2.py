# -*- coding: utf-8 -*-
"""任务3 评价体系 v2：主指标 + 失真指数（RHI / HaloW / GSI / OEI / GMS）。
用法:
  python 09_评价体系v2.py --data-dir <任务3数据目录> --pred-dir <输出目录> --pattern "{id}*.png" --ids all --out-csv <csv> [--label name]
说明:
  - 指标定义见《任务三_第二轮创新改进计划_定稿.md》§3.1，D0 版本；阈值在 01–50 校准后冻结，不要用 51–55 调阈值。
  - 颜色转换: skimage.color.rgb2lab(rgb, illuminant='D65')；ΔE00: skimage.color.deltaE_ciede2000。
"""
import argparse
import csv
import glob
import os
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, binary_dilation, sobel
from skimage.metrics import structural_similarity as ssim_fn
from skimage.color import rgb2lab, deltaE_ciede2000

TAU_G = 0.05


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def saturation(a):
    mx = a.max(axis=-1)
    mn = a.min(axis=-1)
    return (mx - mn) / (mx + 1e-6)


def local_std(y, size=15):
    m = uniform_filter(y, size=size, mode="reflect")
    m2 = uniform_filter(y * y, size=size, mode="reflect")
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def grad_abs(y):
    gy, gx = np.gradient(y)
    return np.abs(gx) + np.abs(gy)


def gms_map(ga, gb, c=0.0025):
    num = 2.0 * ga * gb + c
    den = ga * ga + gb * gb + c
    return num / den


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


def eval_one(hazy_p, gt_p, pred_p):
    I = load(hazy_p)
    G = load(gt_p)
    J = load(pred_p)
    # --- basic metrics ---
    mse = float(np.mean((J - G) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    ssim = float(ssim_fn(G, J, data_range=1.0, channel_axis=-1))
    lab_g = rgb2lab(G.astype(np.float64))
    lab_j = rgb2lab(J.astype(np.float64))
    de = deltaE_ciede2000(lab_g, lab_j)
    de_mean = float(np.mean(de))
    de_p95 = float(np.percentile(de, 95))
    mae = float(np.mean(np.abs(J - G)))
    # --- luminance / masks ---
    yI, yG, yJ = luma(I), luma(G), luma(J)
    lcG = local_std(yG)
    lcJ = local_std(yJ)
    # RHI: 原图与 GT 差异大、且 GT 有局部纹理的雾区
    m_fog = (np.abs(yI - yG) > 0.10) & (lcG > 0.04)
    if m_fog.any():
        term_lc = np.maximum(0.0, 1.0 - lcJ[m_fog] / np.maximum(lcG[m_fog], 1e-6))
        term_lift = np.maximum(0.0, yJ[m_fog] - yG[m_fog])
        rhi = float(np.mean(term_lc + 0.5 * term_lift))
    else:
        rhi = 0.0
    # HaloW: GT 强边缘（Sobel 前 10%，膨胀 4 px）带内，正过冲 × 低饱和权重
    gy, gx = sobel(yG, axis=0), sobel(yG, axis=1)
    gmag = np.hypot(gx, gy)
    thr = np.percentile(gmag, 90)
    strong = gmag >= thr
    band = binary_dilation(strong, iterations=4)
    satJ = saturation(J)
    over = np.maximum(0.0, yJ - yG - 0.02)
    low_sat_w = 1.0 - np.clip(satJ / 0.25, 0.0, 1.0)
    halo_w = float(np.mean(over[band] * low_sat_w[band])) if band.any() else 0.0
    halo_area = float(np.mean((over[band] > 0.02) & (satJ[band] < 0.25))) if band.any() else 0.0
    # GSI: 较亮、局部平缓像素上的正向绿偏
    gJ = J[..., 1] - 0.5 * (J[..., 0] + J[..., 2])
    gG = G[..., 1] - 0.5 * (G[..., 0] + G[..., 2])
    grJ = grad_abs(yJ)
    m_smooth = (yG > 0.15) & (grJ < TAU_G)
    if m_smooth.any():
        dg = np.maximum(0.0, gJ - gG)
        gsi = float(np.mean(dg[m_smooth] / (1.0 + grJ[m_smooth] / TAU_G)))
    else:
        gsi = 0.0
    green_area = float(np.mean((gJ - gG) > 0.03))
    # OEI: 过增强（暗部截断 / 高饱和）相对 GT 的增量
    oei_dark = float(np.mean(yJ < 0.02) - np.mean(yG < 0.02))
    oei_sat = float(np.mean(satJ > 0.85) - np.mean(saturation(G) > 0.85))
    # GMS: 梯度幅值相似度
    gms = float(np.mean(gms_map(np.hypot(sobel(yJ, 0), sobel(yJ, 1)), gmag)))
    return dict(psnr=psnr, ssim=ssim, de00_mean=de_mean, de00_p95=de_p95, mae=mae,
                rhi=rhi, halo_w=halo_w, halo_area=halo_area, gsi=gsi, green_area=green_area,
                oei_dark=oei_dark, oei_sat=oei_sat, gms=gms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--pattern", default="{id}*.png", help="relative filename pattern inside pred-dir")
    ap.add_argument("--ids", default="all")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    ids = parse_ids(args.ids)
    rows = []
    for sid in ids:
        gt_p = os.path.join(args.data_dir, f"{sid}_GT.png")
        hazy_p = os.path.join(args.data_dir, f"{sid}_hazy.png")
        pat = os.path.join(args.pred_dir, args.pattern.format(id=sid))
        cands = sorted(glob.glob(pat))
        # 排除 GT/hazy 文件误匹配
        cands = [c for c in cands if not c.endswith("_GT.png") and not c.endswith("_hazy.png")]
        if not cands:
            raise FileNotFoundError(f"no prediction for id={sid}: {pat}")
        pred_p = cands[0]
        m = eval_one(hazy_p, gt_p, pred_p)
        row = {"label": args.label, "id": sid, "file": os.path.basename(pred_p), **m}
        rows.append(row)
        if not args.quiet:
            print(f"{args.label} {sid}: PSNR {m['psnr']:.2f} SSIM {m['ssim']:.4f} dE00 {m['de00_mean']:.2f} "
                  f"RHI {m['rhi']:.4f} HaloW {m['halo_w']:.4f} GSI {m['gsi']:.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    keys = list(rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    nums = ["psnr", "ssim", "de00_mean", "de00_p95", "mae", "rhi", "halo_w", "halo_area", "gsi", "green_area", "oei_dark", "oei_sat", "gms"]
    print(f"\n=== {args.label} ({len(rows)} imgs) ===")
    for k in nums:
        v = np.array([float(r[k]) for r in rows])
        print(f"{k:12s} mean {v.mean():8.4f}  std {v.std():8.4f}  min {v.min():8.4f}  max {v.max():8.4f}")


if __name__ == "__main__":
    main()