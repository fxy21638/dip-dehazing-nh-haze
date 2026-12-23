# -*- coding: utf-8 -*-
"""生成难例目视对比图：全图（输入 / DF / 候选 / GT）与固定 100% 裁片（DF / 候选 / GT）。
用法:
  python 14_hardcase_visual.py --pred-dir <候选输出目录> --pred-pattern "{id}_guard.png" \
      --ids 08,10,26,28,47 --out-full <全图.jpg> --out-crop <裁片.jpg> [--crop-index 0]
"""
import argparse
import importlib.util
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
FONT = r"C:\Windows\Fonts\msyh.ttc"
REVIEW_SCRIPT = os.path.join(ROOT, "前期调查", "脚本", "10_目视审查包.py")


def load_crops():
    spec = importlib.util.spec_from_file_location("review_mod", REVIEW_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CROPS, mod.DEFAULT_CROPS


def open_rgb(p):
    return Image.open(p).convert("RGB")


def sheet(rows, labels, tile_w, tile_h, path, crop_mode=False, meta=None):
    font = ImageFont.truetype(FONT, 24)
    title_font = ImageFont.truetype(FONT, 22)
    header = 44
    label_h = 34 if crop_mode else 0
    canvas = Image.new("RGB", (tile_w * len(labels), header + len(rows) * (tile_h + label_h)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for c, lab in enumerate(labels):
        d.rectangle([c * tile_w, 0, (c + 1) * tile_w, header], fill=(0, 0, 0))
        d.text((c * tile_w + 8, 6), lab, font=font, fill=(255, 255, 255))
    for r, row in enumerate(rows):
        y0 = header + r * (tile_h + label_h)
        for c, im in enumerate(row):
            canvas.paste(im.resize((tile_w, tile_h), Image.LANCZOS), (c * tile_w, y0))
            if crop_mode:
                d.rectangle([c * tile_w, y0, (c + 1) * tile_w, y0 + label_h], fill=(0, 0, 0))
                d.text((c * tile_w + 8, y0 + 3), meta[r], font=title_font, fill=(255, 255, 255))
    canvas.save(path, quality=92)
    print("saved", path, canvas.size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--pred-pattern", default="{id}_guard.png")
    ap.add_argument("--ids", default="08,10,26,28,47")
    ap.add_argument("--out-full", required=True)
    ap.add_argument("--out-crop", required=True)
    ap.add_argument("--crop-index", type=int, default=0)
    ap.add_argument("--full-w", type=int, default=440)
    ap.add_argument("--full-h", type=int, default=330)
    ap.add_argument("--crop-w", type=int, default=440)
    ap.add_argument("--crop-h", type=int, default=360)
    args = ap.parse_args()
    crops, default_crops = load_crops()
    ids = [s.strip().zfill(2) for s in args.ids.split(",") if s.strip()]
    full_rows, crop_rows, row_meta = [], [], []
    for sid in ids:
        hazy = open_rgb(os.path.join(DATA, f"{sid}_hazy.png"))
        df = open_rgb(os.path.join(DF, f"{sid}_dehazeformer.png"))
        cand = open_rgb(os.path.join(args.pred_dir, args.pred_pattern.format(id=sid)))
        gt = open_rgb(os.path.join(DATA, f"{sid}_GT.png"))
        full_rows.append([hazy, df, cand, gt])
        boxes = crops.get(sid, default_crops)
        box = boxes[min(args.crop_index, len(boxes) - 1)]
        crop_rows.append([df.crop(box), cand.crop(box), gt.crop(box)])
        row_meta.append(f"#{sid} 100% crop{args.crop_index+1}")
    sheet(full_rows, ["输入", "DF 基线", "PG-Refine+guard", "GT"], args.full_w, args.full_h, args.out_full)
    sheet(crop_rows, ["DF 基线", "PG-Refine+guard", "GT"], args.crop_w, args.crop_h, args.out_crop, crop_mode=True, meta=row_meta)