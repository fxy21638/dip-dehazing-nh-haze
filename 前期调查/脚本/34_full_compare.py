# -*- coding: utf-8 -*-
"""全图四栏（有雾 / 基线 / 候选 / GT）对比图，等比缩放到统一宽度。
用法:
  python 34_full_compare.py --ids 53,55 --cand "v3清晰版=目录={id}_v3.png" --out 输出.jpg [--width 700]
"""
import argparse
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.uint8)


def fit(img, w):
    h = int(round(img.shape[0] * w / img.shape[1]))
    return np.asarray(Image.fromarray(img).resize((w, h), Image.LANCZOS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--cand", action="append", default=[], help="名称=目录=文件名模板")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=700)
    args = ap.parse_args()
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
    except Exception:
        font = ImageFont.load_default()
    rows = []
    for sid in [s.strip() for s in args.ids.split(",") if s.strip()]:
        cols = [("有雾输入", fit(load(os.path.join(DATA, f"{sid}_hazy.png")), args.width)),
                ("DF 基线", fit(load(os.path.join(DF_DIR, f"{sid}_dehazeformer.png")), args.width))]
        for c in args.cand:
            name, d, pat = c.split("=")
            cols.append((name, fit(load(os.path.join(d, pat.format(id=sid))), args.width)))
        cols.append(("GT", fit(load(os.path.join(DATA, f"{sid}_GT.png")), args.width)))
        rows.append((sid, cols))
    W = args.width * len(rows[0][1]) + 8 * (len(rows[0][1]) - 1)
    H = sum(c[1].shape[0] + 28 for _, cols in rows for c in cols[:1]) + 8 * (len(rows) - 1)
    canvas = Image.new("RGB", (W, H), (30, 30, 30))
    dr = ImageDraw.Draw(canvas)
    y = 0
    for sid, cols in rows:
        x = 0
        for name, img in cols:
            dr.text((x + 6, y + 4), f"#{sid} {name}", fill=(230, 230, 230), font=font)
            canvas.paste(Image.fromarray(img), (x, y + 28))
            x += args.width + 8
        y += cols[0][1].shape[0] + 28 + 8
    canvas.save(args.out, quality=90)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()
