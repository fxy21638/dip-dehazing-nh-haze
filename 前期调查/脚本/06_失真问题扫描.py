# -*- coding: utf-8 -*-
"""任务3 失真问题扫描：绿色偏色、暗部白雾抬升、局部对比损失、MAE。
输出: 前期调查\数据\任务3_失真问题扫描.csv
说明: 数值只用于定位可疑图/区域；结论必须回到原图与 100% 裁片目视确认。
"""
import csv
import os
import numpy as np
from PIL import Image

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
REF = os.path.join(ROOT, "参考项目")
OUT_CSV = os.path.join(ROOT, "前期调查", "数据", "任务3_失真问题扫描.csv")


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def green_excess(a):
    # 绿色相对红/蓝的超出量，G-(R+B)/2 的正部
    return np.maximum(0.0, a[..., 1] - (a[..., 0] + a[..., 2]) / 2.0)


def metrics(a, g):
    ya, yg = luma(a), luma(g)
    dark = yg < 0.4
    dark_lift = float(np.mean(np.maximum(0.0, ya - yg)[dark])) if dark.any() else 0.0
    B = 32
    H, W = ya.shape
    hb, wb = H // B, W // B
    ya_blk = ya[:hb * B, :wb * B].reshape(hb, B, wb, B).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    yg_blk = yg[:hb * B, :wb * B].reshape(hb, B, wb, B).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    sa, sg = ya_blk.std(-1), yg_blk.std(-1)
    m = sg > 0.08
    contrast_loss = float(np.mean(np.maximum(0.0, 1.0 - sa[m] / sg[m]))) if m.any() else 0.0
    return {
        "green_shift_vs_gt": float(np.mean(green_excess(a) - green_excess(g))),
        "green_excess": float(np.mean(green_excess(a))),
        "dark_lift": dark_lift,
        "contrast_loss": contrast_loss,
        "mae": float(np.mean(np.abs(a - g))),
    }


def main():
    models = {
        "Dehamer": lambda i: os.path.join(REF, "Dehamer", "NH_results_all", f"{i}_dehamer.png"),
        "DehazeFormer": lambda i: os.path.join(REF, "DehazeFormer", "nh_results_all", f"{i}_dehazeformer.png"),
        "DW-GAN": lambda i: os.path.join(REF, "DW-GAN", "nh_output", f"{i}_dwgan.png"),
    }
    rows = []
    for name, fn in models.items():
        for i in range(1, 56):
            sid = f"{i:02d}"
            if name == "DW-GAN" and i < 51:
                continue
            gt = load(os.path.join(DATA, f"{sid}_GT.png"))
            out = load(fn(sid))
            m = metrics(out, gt)
            rows.append({"model": name, "id": sid, **m})
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model", "id", "green_shift_vs_gt", "green_excess", "dark_lift", "contrast_loss", "mae"])
        w.writeheader()
        w.writerows(rows)
    print("saved", OUT_CSV, len(rows), "rows")


if __name__ == "__main__":
    main()