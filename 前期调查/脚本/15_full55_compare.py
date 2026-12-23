# -*- coding: utf-8 -*-
"""全量 55 张四栏对比合成图：原图（有雾）/ 优化之前（DF 基线）/ 优化之后（PG-Refine+安全守护）/ 参考（GT）。
用法:
  python 15_full55_compare.py --cand-dir <候选 guard 输出目录> --out-dir <输出目录>
输出:
  <out-dir>/<ID>_四栏对比.jpg                每张一张（默认 640x480/栏）
  <out-dir>/总览_01-11_四栏对比.jpg ...      分页总览（默认每页 11 行）
"""
import argparse
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA_DEFAULT = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
BASE_DEFAULT = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
FONT = r"C:\Windows\Fonts\msyh.ttc"
LABELS = ["原图（有雾）", "优化之前（DF 基线）", "优化之后（PG-Refine + 安全守护）", "参考（GT）"]


def parse_ids(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(f"{i:02d}" for i in range(int(a), int(b) + 1))
        else:
            out.append(f"{int(part):02d}")
    return sorted(set(out))


def open_rgb(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return Image.open(path).convert("RGB")


def build_individual(imgs, sid, out_path, tile_w, tile_h):
    title_h, header_h = 38, 52
    canvas = Image.new("RGB", (tile_w * 4, title_h + header_h + tile_h), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(FONT, 21)
    head_font = ImageFont.truetype(FONT, 22)
    d.rectangle([0, 0, tile_w * 4, title_h], fill=(245, 245, 245))
    d.text((14, 7), f"任务三 NH-HAZE 去雾全量对比  #{sid}    原图 / 优化之前 / 优化之后 / 参考",
           font=title_font, fill=(30, 30, 30))
    for c, lab in enumerate(LABELS):
        x0 = c * tile_w
        d.rectangle([x0, title_h, x0 + tile_w, title_h + header_h], fill=(28, 28, 28))
        d.text((x0 + tile_w // 2, title_h + header_h // 2), lab, font=head_font,
               fill=(255, 255, 255), anchor="mm")
        im = imgs[c].resize((tile_w, tile_h), Image.LANCZOS)
        canvas.paste(im, (x0, title_h + header_h))
    canvas.save(out_path, quality=92, subsampling=1)


def build_overview(rows, start_id, end_id, out_path, tile_w, tile_h):
    header_h, row_label_h = 44, 30
    canvas = Image.new("RGB", (tile_w * 4, header_h + len(rows) * (row_label_h + tile_h)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    head_font = ImageFont.truetype(FONT, 22)
    row_font = ImageFont.truetype(FONT, 18)
    for c, lab in enumerate(LABELS):
        x0 = c * tile_w
        d.rectangle([x0, 0, x0 + tile_w, header_h], fill=(28, 28, 28))
        d.text((x0 + tile_w // 2, header_h // 2), lab, font=head_font,
               fill=(255, 255, 255), anchor="mm")
    for r, (sid, imgs) in enumerate(rows):
        y0 = header_h + r * (row_label_h + tile_h)
        d.rectangle([0, y0, tile_w * 4, y0 + row_label_h], fill=(235, 235, 235))
        d.text((10, y0 + row_label_h // 2), f"#{sid}", font=row_font, fill=(20, 20, 20), anchor="lm")
        y1 = y0 + row_label_h
        for c, im in enumerate(imgs):
            canvas.paste(im.resize((tile_w, tile_h), Image.LANCZOS), (c * tile_w, y1))
    canvas.save(out_path, quality=90, subsampling=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--base-dir", default=BASE_DEFAULT)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--cand-pattern", default="{id}_guard.png")
    ap.add_argument("--ids", default="01-55")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tile-w", type=int, default=640)
    ap.add_argument("--tile-h", type=int, default=480)
    ap.add_argument("--overview-w", type=int, default=400)
    ap.add_argument("--overview-h", type=int, default=300)
    ap.add_argument("--rows-per-sheet", type=int, default=11)
    ap.add_argument("--skip-overview", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ids = parse_ids(args.ids)
    if not ids:
        raise SystemExit("empty ids")
    all_imgs = {}
    for sid in ids:
        imgs = [
            open_rgb(os.path.join(args.data_dir, f"{sid}_hazy.png")),
            open_rgb(os.path.join(args.base_dir, f"{sid}_dehazeformer.png")),
            open_rgb(os.path.join(args.cand_dir, args.cand_pattern.format(id=sid))),
            open_rgb(os.path.join(args.data_dir, f"{sid}_GT.png")),
        ]
        all_imgs[sid] = imgs
        build_individual(imgs, sid, os.path.join(args.out_dir, f"{sid}_四栏对比.jpg"), args.tile_w, args.tile_h)
        print("saved", sid, flush=True)
    if not args.skip_overview:
        n = max(1, args.rows_per_sheet)
        for k in range(0, len(ids), n):
            chunk = ids[k:k + n]
            rows = [(sid, all_imgs[sid]) for sid in chunk]
            name = f"总览_{chunk[0]}-{chunk[-1]}_四栏对比.jpg"
            build_overview(rows, chunk[0], chunk[-1], os.path.join(args.out_dir, name),
                           args.overview_w, args.overview_h)
            print("saved overview", name, flush=True)
    print("done ids=", len(ids), "out=", args.out_dir)


if __name__ == "__main__":
    main()