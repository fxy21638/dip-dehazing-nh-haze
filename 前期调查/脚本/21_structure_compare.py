# -*- coding: utf-8 -*-
"""六处顽固问题 100% 裁片对比：有雾 | DF | 若干候选 | GT，并标注每个裁片的 PSNR 与高频能量比。
用法:
  python 21_structure_compare.py --out <jpg> --cand "v2守护=<目录>={id}_guard.png" --cand "v3=<目录>={id}_pgrefine_v3.png"
"""
import argparse
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
FONT = r"C:\Windows\Fonts\msyh.ttc"
CROPS = [
    ("02", "柳条边缘残雾", (180, 80, 660, 440)),
    ("03", "左上建筑崩坏", (0, 0, 480, 360)),
    ("04", "钢架模糊", (320, 100, 800, 460)),
    ("07", "木架/板面模糊", (640, 60, 1120, 420)),
    ("09", "调色板模糊", (1040, 820, 1520, 1180)),
    ("21", "电线杆抖动", (300, 40, 780, 400)),
]


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def hp(y, s=6.0):
    return y - cv2.GaussianBlur(y, (0, 0), s)


def score(a, g):
    mse = float(((a - g) ** 2).mean())
    ha, hb = hp(a.mean(-1)), hp(g.mean(-1))
    return 10 * np.log10(1 / mse), float(np.sqrt((ha ** 2).mean() / ((hb ** 2).mean() + 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand", action="append", default=[], help="名称=目录=文件名模板")
    ap.add_argument("--tile-w", type=int, default=400)
    args = ap.parse_args()
    cands = []
    for c in args.cand:
        name, d, pat = c.split("=")
        cands.append((name, d, pat))
    cols = ["有雾输入", "DF 基线"] + [c[0] for c in cands] + ["GT"]
    font = ImageFont.truetype(FONT, 15)
    head = 28
    rows = []
    for sid, label, (x0, y0, x1, y1) in CROPS:
        ims = [load(os.path.join(DATA, f"{sid}_hazy.png"))[y0:y1, x0:x1],
               load(os.path.join(DF_DIR, f"{sid}_dehazeformer.png"))[y0:y1, x0:x1]]
        for _, d, pat in cands:
            ims.append(load(os.path.join(d, pat.format(id=sid)))[y0:y1, x0:x1])
        G = load(os.path.join(DATA, f"{sid}_GT.png"))[y0:y1, x0:x1]
        ims.append(G)
        th = int(ims[0].shape[0] * args.tile_w / ims[0].shape[1])
        tiles = []
        for k, (im, lab) in enumerate(zip(ims, cols)):
            t = Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).resize((args.tile_w, th), Image.LANCZOS)
            tile = Image.new("RGB", (args.tile_w, th + 22), (30, 30, 30))
            tile.paste(t, (0, 22))
            d = ImageDraw.Draw(tile)
            txt = f"#{sid} {label}" if k == 0 else lab
            if 0 < k < len(ims) - 1:
                p, r = score(ims[k], G)
                txt += f"   {p:.2f} dB  HP {r:.2f}"
            d.text((6, 2), txt, font=font, fill=(255, 255, 255))
            tiles.append(tile)
        rows.append(np.concatenate([np.asarray(t) for t in tiles], axis=1))
    canvas = Image.new("RGB", (rows[0].shape[1], rows[0].shape[0] * len(rows)), (0, 0, 0))
    for i, r in enumerate(rows):
        canvas.paste(Image.fromarray(r), (0, i * r.shape[0]))
    canvas.save(args.out, quality=93)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()
