import os, glob, re
import numpy as np
import cv2
from PIL import Image

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业\课程设计"
OUT = r"C:\Users\21638\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38461609022247938\agents\m_0cwrFgerL0t\scratch\prev_imgs"

def load(p):
    return np.array(Image.open(p).convert("L")).astype(np.float32)

print("=" * 30, "TASK 4")
f4 = sorted(glob.glob(os.path.join(ROOT, "任务4-水下激光干涉图像增强", "*.bmp")))
rows = []
for f in f4:
    g = load(f)
    h, w = g.shape
    # center patch (disc interior proxy) and background corners
    c = g[h//2-120:h//2+120, w//2-120:w//2+120]
    bg = np.concatenate([g[:80, :80].ravel(), g[:80, -80:].ravel()])
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx**2 + gy**2)
    # high-frequency energy inside disc interior
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    rows.append(dict(f=os.path.basename(f), mean=float(g.mean()), p50=float(np.percentile(g, 50)),
                     p99=float(np.percentile(g, 99)), bg=float(bg.mean()), cstd=float(c.std()),
                     lapstd=float(lap[h//2-120:h//2+120, w//2-120:w//2+120].std()),
                     gmean=float(gm.mean()), cliplo=float((g <= 1).mean()*100), cliphi=float((g >= 254).mean()*100)))
print(f"{'file':14s} {'mean':>6s} {'p50':>5s} {'p99':>5s} {'bg':>6s} {'cstd':>6s} {'lap':>6s} {'gmean':>6s}")
for r in rows:
    print(f"{r['f']:14s} {r['mean']:6.1f} {r['p50']:5.0f} {r['p99']:5.0f} {r['bg']:6.1f} {r['cstd']:6.1f} {r['lapstd']:6.1f} {r['gmean']:6.1f}")

# group by mean brightness: dark (<80) vs bright
dark = [r for r in rows if r["mean"] < 80]
bri = [r for r in rows if r["mean"] >= 80]
print("dark n=", len(dark), "bright n=", len(bri))
print("dark files:", [r["f"] for r in dark])
print("bright files:", [r["f"] for r in bri])

# crops for visual close-up: bright 00, 20, 25; dark 10, 10(2), 10(3), 10(4)
def crop_view(name, box, outname, scale=1.0):
    g = np.array(Image.open(os.path.join(ROOT, "任务4-水下激光干涉图像增强", name)).convert("L"))
    x0, y0, x1, y1 = box
    c = g[y0:y1, x0:x1]
    if scale != 1: c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    Image.fromarray(c).save(os.path.join(OUT, outname)); print(outname, c.shape)

crop_view("00.bmp", (560, 150, 1360, 750), "c4_00_bright.png")
crop_view("10.bmp", (560, 150, 1360, 750), "c4_10_dark.png")
crop_view("10 (2).bmp", (560, 150, 1360, 750), "c4_10_2.png")
crop_view("10 (3).bmp", (560, 150, 1360, 750), "c4_10_3.png")
crop_view("10 (4).bmp", (560, 150, 1360, 750), "c4_10_4.png")

print("=" * 30, "TASK 5")
f5 = sorted(glob.glob(os.path.join(ROOT, "任务5-干涉条纹扭曲校正", "*.bmp")))
for f in f5:
    g = load(f)
    h, w = g.shape
    # row/col wrap count: fraction of adjacent-pixel jumps > 128
    jump_h = float((np.abs(np.diff(g, axis=1)) > 128).mean()*100)
    jump_v = float((np.abs(np.diff(g, axis=0)) > 128).mean()*100)
    cum = np.cumsum(g.reshape(-1))
    print(f"{os.path.basename(f):22s} {w}x{h} mean={g.mean():6.1f} std={g.std():5.1f} jumpH%={jump_h:5.2f} jumpV%={jump_v:5.2f} zeros%={(g==0).mean()*100:5.2f} p50={np.percentile(g,50):5.1f} p99={np.percentile(g,99):5.1f}")

# closeup of 29-3 and 扭曲区域示例 and 无异常扭曲图-1
crop_view2 = None
def cv2load(p):
    return np.array(Image.open(p).convert("L"))
for nm in ["29-3 - 1.bmp", "扭曲区域示例.bmp", "无异常扭曲图-1.bmp", "无异常扭曲图-2.bmp", "无异常扭曲图.bmp"]:
    g = cv2load(os.path.join(ROOT, "任务5-干涉条纹扭曲校正", nm))
    print(nm, g.shape)
# profile along middle row of 29-3 to see sawtooth
g = cv2load(os.path.join(ROOT, "任务5-干涉条纹扭曲校正", "29-3 - 1.bmp"))
row = g[600, 500:1000]
print("row sample:", row[::10].tolist())