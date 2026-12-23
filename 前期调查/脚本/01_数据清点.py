import os, glob, json
import numpy as np
from PIL import Image

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业\课程设计"

def info(path):
    im = Image.open(path)
    d = {"file": os.path.basename(path), "size": im.size, "mode": im.mode, "format": im.format}
    d["n_frames"] = getattr(im, "n_frames", 1)
    if im.mode == "P":
        d["palette_colors"] = len(im.getpalette()) // 3
    a = np.array(im.convert("RGB"))
    g = np.array(im.convert("L")).astype(np.float32)
    d["mean"] = round(float(g.mean()), 1)
    d["std"] = round(float(g.std()), 1)
    d["min"], d["max"] = int(g.min()), int(g.max())
    d["pct_zero"] = round(float((g == 0).mean() * 100), 2)
    d["pct_sat"] = round(float((g >= 250).mean() * 100), 2)
    d["uniq_gray"] = int(len(np.unique(g)))
    # channel diff (color or not)
    d["is_gray"] = bool(np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]))
    return d

for task in ["任务3-图像去雾", "任务4-水下激光干涉图像增强", "任务5-干涉条纹扭曲校正"]:
    files = sorted(glob.glob(os.path.join(ROOT, task, "*")))
    print("=" * 20, task, len(files), "files")
    rows = [info(f) for f in files]
    # compact print
    for r in rows[:6]:
        print(r)
    sizes = {}
    for r in rows:
        sizes[(r["size"], r["mode"], r["format"])] = sizes.get((r["size"], r["mode"], r["format"]), 0) + 1
    print("styles:", sizes)
    stds = [r["std"] for r in rows]; means = [r["mean"] for r in rows]
    print("mean range", min(means), max(means), "| std range", min(stds), max(stds), "| gray all?", all(r["is_gray"] for r in rows))
    print("zero% range", min(r["pct_zero"] for r in rows), max(r["pct_zero"] for r in rows))