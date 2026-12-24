# -*- coding: utf-8 -*-
"""按“局部误差下降最多”自动选窗口，输出 100% 像素级局部对比：有雾 / DF 基线 / 候选 / GT。
窗口选择完全由指标决定（240x240 窗口内 MSE 相对 GT 的下降量最大），不靠肉眼挑图。
用法:
  python 35_gain_crops.py --ids 06,24,43 --cand-dir <目录> --cand-pattern "{id}_v3.png" \
      --cand-name "新模型清晰版" --out 输出.jpg [--rows-per-sheet 3] [--win 240] [--ctx 480]
"""
import argparse
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
FONT = r"C:\Windows\Fonts\msyh.ttc"


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def psnr(a, b):
    return 10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-12))


def best_window(df, cand, gt, win, stride):
    H, W, _ = gt.shape
    best = (-1e9, 0, 0)
    for y in range(0, H - win + 1, stride):
        for x in range(0, W - win + 1, stride):
            g = gt[y:y + win, x:x + win]
            drop = np.mean((df[y:y + win, x:x + win] - g) ** 2) - np.mean((cand[y:y + win, x:x + win] - g) ** 2)
            if drop > best[0]:
                best = (drop, y, x)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--cand-pattern", default="{id}_v3.png")
    ap.add_argument("--cand-name", default="新模型")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows-per-sheet", type=int, default=3)
    ap.add_argument("--win", type=int, default=240)
    ap.add_argument("--ctx", type=int, default=480, help="展示窗口边长（100% 像素）")
    ap.add_argument("--stride", type=int, default=60)
    args = ap.parse_args()
    ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    font = ImageFont.truetype(FONT, 20)
    small = ImageFont.truetype(FONT, 17)
    lab_h, pad = 30, 6
    rows = []
    for sid in ids:
        hz = load(os.path.join(DATA, f"{sid}_hazy.png"))
        df = load(os.path.join(DF_DIR, f"{sid}_dehazeformer.png"))
        cd = load(os.path.join(args.cand_dir, args.cand_pattern.format(id=sid)))
        gt = load(os.path.join(DATA, f"{sid}_GT.png"))
        H, W, _ = gt.shape
        # 1) 在 win 窗口上找误差下降最大处；2) 以该窗口中心取 ctx 展示窗口
        y, x = best_window(df, cd, gt, args.win, args.stride)
        cy, cx = y + args.win // 2, x + args.win // 2
        y0 = max(0, min(H - args.ctx, cy - args.ctx // 2))
        x0 = max(0, min(W - args.ctx, cx - args.ctx // 2))
        s = (slice(y0, y0 + args.ctx), slice(x0, x0 + args.ctx))
        p_df, p_cd = psnr(df[s], gt[s]), psnr(cd[s], gt[s])
        tiles = [(hz[s], "有雾输入"), (df[s], f"DF 基线  局部 {p_df:.2f} dB"),
                (cd[s], f"{args.cand_name}  局部 {p_cd:.2f} dB"), (gt[s], "GT")]
        rows.append((sid, psnr(df, gt), psnr(cd, gt), (x0, y0), tiles))
        print(f"#{sid} crop@({x0},{y0}) whole {psnr(df, gt):.2f}->{psnr(cd, gt):.2f}  local {p_df:.2f}->{p_cd:.2f}", flush=True)

    for k in range(0, len(rows), args.rows_per_sheet):
        chunk = rows[k:k + args.rows_per_sheet]
        W = args.ctx * 4 + pad * 3
        Hh = sum(args.ctx + lab_h + pad for _ in chunk)
        canvas = Image.new("RGB", (W, Hh), (28, 28, 28))
        d = ImageDraw.Draw(canvas)
        yy = 0
        for sid, wdf, wcd, (x0, y0), tiles in chunk:
            for c, (arr, lab) in enumerate(tiles):
                xx = c * (args.ctx + pad)
                d.text((xx + 6, yy + 4), f"#{sid}  {lab}" if c else f"#{sid} {lab}   整图 {wdf:.2f}→{wcd:.2f} dB  @({x0},{y0})",
                       fill=(235, 235, 235), font=font if c in (1, 2) else small)
                canvas.paste(Image.fromarray((arr * 255 + 0.5).clip(0, 255).astype(np.uint8)), (xx, yy + lab_h))
            yy += args.ctx + lab_h + pad
        out = args.out if len(rows) <= args.rows_per_sheet else args.out.replace(".jpg", f"_{k // args.rows_per_sheet + 1}.jpg")
        canvas.save(out, quality=93, subsampling=0)
        print("saved", out, canvas.size, flush=True)


if __name__ == "__main__":
    main()
