# -*- coding: utf-8 -*-
"""生成匿名目视审查包：全图 + 固定 100% 裁片（输入 / A / B / GT 四列），A/B 顺序逐图随机。
用法:
  python 10_目视审查包.py --data-dir <数据> --baseline-dir <基线输出> --candidate-dir <候选输出> \
      --base-pattern "{id}*.png" --cand-pattern "{id}*.png" --ids 51-55 --out-dir <目录> --seed 20261223
输出:
  out-dir/<id>_full.jpg, out-dir/<id>_crop1..3.jpg, out-dir/blind_key.json
注意: 盲评人先看 out-dir 图片并填分，之后才打开 blind_key.json。
"""
import argparse
import glob
import json
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
if not os.path.exists(FONT_PATH):
    FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"

# 固定 100% 裁片框 (left, top, right, bottom)，按“亮雾/远景、强边缘、暗部植被/细节”覆盖
CROPS = {
    "08": [(0, 0, 800, 850), (400, 100, 1400, 1000), (700, 300, 1600, 1150)],
    "10": [(800, 0, 1600, 900), (0, 200, 900, 1000), (500, 300, 1400, 1100)],
    "26": [(0, 200, 900, 1000), (600, 150, 1600, 1050), (0, 0, 800, 750)],
    "28": [(700, 0, 1600, 750), (0, 250, 900, 1000), (500, 300, 1400, 1100)],
    "47": [(0, 350, 700, 1050), (500, 0, 1200, 700), (900, 200, 1600, 950)],
    "51": [(0, 250, 1000, 1150), (600, 0, 1500, 800), (700, 350, 1600, 1100)],
    "52": [(400, 100, 1400, 1000), (0, 0, 800, 800), (800, 200, 1600, 1000)],
    "53": [(300, 100, 1500, 1000), (0, 0, 900, 700), (900, 300, 1600, 1000)],
    "54": [(400, 100, 1400, 1000), (0, 0, 800, 750), (700, 300, 1600, 1100)],
    "55": [(300, 250, 1300, 1050), (0, 0, 800, 800), (800, 200, 1600, 1000)],
}
DEFAULT_CROPS = [(0, 0, 1000, 800), (600, 200, 1600, 1000), (300, 400, 1300, 1150)]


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


def find_file(d, pattern, sid):
    cands = sorted(glob.glob(os.path.join(d, pattern.format(id=sid))))
    cands = [c for c in cands if not c.endswith("_GT.png") and not c.endswith("_hazy.png")]
    if not cands:
        raise FileNotFoundError(f"no file for {sid} in {d} pattern {pattern}")
    return cands[0]


def make_sheet(cols, tile_w, tile_h, title_left=""):
    font_tag = ImageFont.truetype(FONT_PATH, 24)
    font_title = ImageFont.truetype(FONT_PATH, 26)
    canvas = Image.new("RGB", (tile_w * len(cols), tile_h + 44), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c, (label, im) in enumerate(cols):
        if label == "GT":
            # GT 只做参考，放在最后一列；本身不匿名
            pass
        vis = im.resize((tile_w, tile_h), Image.LANCZOS)
        canvas.paste(vis, (c * tile_w, 44))
        draw.rectangle([c * tile_w, 0, c * tile_w + tile_w, 44], fill=(0, 0, 0))
        draw.text((c * tile_w + 8, 6), label, font=font_tag, fill=(255, 255, 255))
    # 底部信息
    if title_left:
        draw.rectangle([0, 44, 520, 44 + 30], fill=(0, 0, 0))
        draw.text((8, 46), title_left, font=font_title, fill=(255, 255, 255))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--baseline-dir", required=True)
    ap.add_argument("--candidate-dir", required=True)
    ap.add_argument("--base-pattern", default="{id}*.png")
    ap.add_argument("--cand-pattern", default="{id}*.png")
    ap.add_argument("--ids", default="51-55")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--tile-w", type=int, default=420)
    ap.add_argument("--tile-h", type=int, default=315)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    key = {}
    for sid in parse_ids(args.ids):
        base_p = find_file(args.baseline_dir, args.base_pattern, sid)
        cand_p = find_file(args.candidate_dir, args.cand_pattern, sid)
        hazy_p = os.path.join(args.data_dir, f"{sid}_hazy.png")
        gt_p = os.path.join(args.data_dir, f"{sid}_GT.png")
        ims = {
            "hazy": Image.open(hazy_p).convert("RGB"),
            "base": Image.open(base_p).convert("RGB"),
            "cand": Image.open(cand_p).convert("RGB"),
            "GT": Image.open(gt_p).convert("RGB"),
        }
        # 逐图随机 A/B（盲评用）；key 记录候选在哪边
        cand_first = rng.random() < 0.5
        key[sid] = {"candidate": "A" if cand_first else "B"}
        if cand_first:
            cols = [("输入", ims["hazy"]), ("A", ims["cand"]), ("B", ims["base"]), ("GT", ims["GT"])]
        else:
            cols = [("输入", ims["hazy"]), ("A", ims["base"]), ("B", ims["cand"]), ("GT", ims["GT"])]
        sheet = make_sheet(cols, args.tile_w, args.tile_h, title_left=f"#{sid} 全图")
        sheet.save(os.path.join(args.out_dir, f"{sid}_full.jpg"), quality=92)
        boxes = CROPS.get(sid, DEFAULT_CROPS)
        for ci, box in enumerate(boxes[:3]):
            crop_cols = []
            for label, im in cols:
                crop_cols.append((label, im.crop(box)))
            csheet = make_sheet(crop_cols, args.tile_w, args.tile_h, title_left=f"#{sid} 裁片{ci+1} 100%")
            csheet.save(os.path.join(args.out_dir, f"{sid}_crop{ci+1}.jpg"), quality=92)

    with open(os.path.join(args.out_dir, "blind_key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=2)
    print("saved review pack:", args.out_dir, "ids:", len(key))
    # 同时输出一份空盲评表模板
    tpl = os.path.join(args.out_dir, "盲评表_模板.md")
    lines = ["# 匿名盲评表（先看图片填写，再看指标）", "",
             "| 图号 | 整体偏好(A/B/平) | 白雾残留(0-3) | 边缘白晕/发糊(0-3) | 绿雾/偏色(0-3) | 过锐/压暗/过增强(0-3) | 结构伪影(0-3) | 我看到了什么（文字） |",
             "|---|---|---|---|---|---|---|---|"]
    for sid in key:
        lines.append(f"| {sid} |  |  |  |  |  |  |  |")
    open(tpl, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("template:", tpl)


if __name__ == "__main__":
    main()