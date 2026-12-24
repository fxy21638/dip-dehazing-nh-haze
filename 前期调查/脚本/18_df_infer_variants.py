# -*- coding: utf-8 -*-
"""DF 推理方式对照（零训练）：整图 / 分块重叠 / 翻转TTA / 分块+TTA。
只在一组指定图上评估 PSNR、SSIM 与高频能量比（HP能量 输出/GT），不触碰 51-55。
用法: python 18_df_infer_variants.py --ids 05,09,11,19,22,30,33,36,40,46 --out-dir <目录>
"""
import argparse
import os
import sys
import time
import csv
import numpy as np
import torch
import cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "demo_space")
sys.path.insert(0, DF_DIR)
from models import dehazeformer  # noqa: E402


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def hp(y, s=6.0):
    return y - cv2.GaussianBlur(y, (0, 0), s)


def hp_ratio(out, gt):
    a, b = hp(out.mean(-1)), hp(gt.mean(-1))
    return float(np.sqrt((a ** 2).mean() / ((b ** 2).mean() + 1e-12)))


def run(net, img):
    x = torch.from_numpy(img * 2 - 1).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        y = net(x).clamp_(-1, 1)[0] * 0.5 + 0.5
    return y.permute(1, 2, 0).numpy()


def flip(img, k):
    return [img, img[:, ::-1], img[::-1], img[::-1, ::-1]][k]


def unflip(o, k):
    return [o, o[:, ::-1], o[::-1], o[::-1, ::-1]][k]


def infer(net, img, tile=None, tta=False):
    if tile is None:
        outs = [unflip(run(net, np.ascontiguousarray(flip(img, k))), k) for k in range(4)] if tta else [run(net, img)]
        return np.mean(outs, 0)
    H, W = img.shape[:2]
    th, tw = tile
    sy, sx = th // 2, tw // 2
    ys = list(range(0, H, sy)); xs = list(range(0, W, sx))
    acc = np.zeros_like(img); wacc = np.zeros((H, W, 1), np.float32)
    wy = np.hanning(th * 2)[th:][:, None]; wx = np.hanning(tw * 2)[tw:][None, :]
    for y in ys:
        for x in xs:
            y0 = max(0, min(y, H - th)); x0 = max(0, min(x, W - tw))
            t = img[y0:y0 + th, x0:x0 + tw]
            o = infer(net, t, None, tta)
            acc[y0:y0 + th, x0:x0 + tw] += o * (wy * wx)[..., None]
            wacc[y0:y0 + th, x0:x0 + tw] += (wy * wx)[..., None]
    return acc / np.maximum(wacc, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="05,09,11,19,22,30,33,36,40,46")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "前期调查", "模型", "DFVariants"))
    ap.add_argument("--save-ids", default="09")
    args = ap.parse_args()
    ids = [s.strip().zfill(2) for s in args.ids.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    net = dehazeformer()
    net.load_state_dict(torch.load(os.path.join(DF_DIR, "saved_models", "dehazeformer.pth"), map_location="cpu", weights_only=False)["state_dict"])
    net.eval()
    variants = [("full", None, False), ("flip", None, True), ("tile800", (800, 800), False), ("tile800+flip", (800, 800), True)]
    rows = []
    for sid in ids:
        img = load(os.path.join(DATA, f"{sid}_hazy.png"))
        gt = load(os.path.join(DATA, f"{sid}_GT.png"))
        for name, tile, tta in variants:
            t0 = time.time()
            out = infer(net, img, tile, tta)
            mse = float(((out - gt) ** 2).mean())
            rows.append(dict(id=sid, variant=name, psnr=10 * np.log10(1 / mse),
                             ssim=float(ssim_fn(gt, out, data_range=1, channel_axis=-1)), hp=hp_ratio(out, gt), sec=time.time() - t0))
            if sid in args.save_ids.split(","):
                Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)).save(os.path.join(args.out_dir, f"{sid}_{name}.png"))
            r = rows[-1]
            print(f"{sid} {name:13s} PSNR {r['psnr']:.3f} SSIM {r['ssim']:.4f} HP {r['hp']:.3f} ({r['sec']:.1f}s)", flush=True)
    with open(os.path.join(args.out_dir, "variants.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("---- mean ----")
    for name, _, _ in variants:
        rs = [r for r in rows if r["variant"] == name]
        print(f"{name:13s} PSNR {np.mean([r['psnr'] for r in rs]):.4f} SSIM {np.mean([r['ssim'] for r in rs]):.4f} HP {np.mean([r['hp'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
