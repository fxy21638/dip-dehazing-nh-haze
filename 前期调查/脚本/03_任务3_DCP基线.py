import os, glob, time
import numpy as np
import cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业\课程设计\任务3-图像去雾"

def box(x, r):
    return cv2.boxFilter(x, -1, (2*r+1, 2*r+1), normalize=True, borderType=cv2.BORDER_REFLECT)

def guided_filter(I, p, r, eps):
    mI = box(I, r); mp = box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return box(a, r) * I + box(b, r)

def dcp(hazy, omega=0.95, wsize=15, t0=0.1, gf_r=60, gf_eps=1e-3):
    x = hazy.astype(np.float32) / 255.0
    dark = x.min(axis=2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (wsize, wsize))
    darkc = cv2.erode(dark, k)
    # atmospheric light: top 0.1% brightest in dark channel, averaged among those
    n = darkc.size
    idx = np.argsort(darkc.ravel())[-max(1, int(n * 0.001)):]
    A = x.reshape(-1, 3)[idx].mean(axis=0)
    # transmission from dark channel of normalized image
    norm = (x / A[None, None, :]).min(axis=2)
    t = 1 - omega * cv2.erode(norm, k)
    gray = x.mean(axis=2)
    t = guided_filter(gray, t, gf_r, gf_eps)
    t = np.clip(t, t0, 1)
    J = (x - A[None, None, :]) / t[..., None] + A[None, None, :]
    J = np.clip(J, 0, 1)
    return (J * 255 + 0.5).astype(np.uint8), A, t

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99

pairs = []
for f in sorted(glob.glob(os.path.join(ROOT, "*_hazy.png"))):
    i = os.path.basename(f).split("_")[0]
    pairs.append((f, os.path.join(ROOT, f"{i}_GT.png")))

t0 = time.time()
res = []
for fh, fg in pairs:
    hz = np.array(Image.open(fh).convert("RGB"))
    gt = np.array(Image.open(fg).convert("RGB"))
    p0 = psnr(hz, gt); s0 = ssim_fn(hz, gt, channel_axis=2, data_range=255)
    out, A, t = dcp(hz)
    p1 = psnr(out, gt); s1 = ssim_fn(out, gt, channel_axis=2, data_range=255)
    # dehaze power / non-uniformity metric: fraction of pixels with t<0.5, std of t
    res.append((os.path.basename(fh), p0, s0, p1, s1, A.mean()*255, t.mean(), t.std(), (t < 0.5).mean()*100))
    print(f"{res[-1][0]:14s} PSNR {p0:5.2f}->{p1:5.2f}  SSIM {s0:.3f}->{s1:.3f}  A={A.mean()*255:5.1f} tmean={t.mean():.2f} tstd={t.std():.2f} t<0.5:{res[-1][8]:5.1f}%")

arr = np.array([r[1:] for r in res])
np.savetxt(r"C:\Users\21638\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38461609022247938\agents\m_0cwrFgerL0t\scratch\t3_dcp_results.csv", arr, delimiter=",")
print("elapsed", round(time.time() - t0, 1), "s")
m = arr.mean(axis=0)
print("MEAN hazy PSNR %.2f SSIM %.3f | DCP PSNR %.2f SSIM %.3f | A %.1f tmean %.2f tstd %.2f" % (m[0], m[1], m[2], m[3], m[4], m[5], m[6]))
print("DCP PSNR range %.2f - %.2f, SSIM range %.3f - %.3f" % (arr[:, 2].min(), arr[:, 2].max(), arr[:, 3].min(), arr[:, 3].max()))
print("haze A range %.1f-%.1f, tstd range %.2f-%.2f" % (arr[:, 4].min(), arr[:, 4].max(), arr[:, 6].min(), arr[:, 6].max()))
print("DCP PSNR gain mean %.2f, min %.2f, max %.2f" % ((arr[:,2]-arr[:,0]).mean(), (arr[:,2]-arr[:,0]).min(), (arr[:,2]-arr[:,0]).max()))
# save 3 example comparisons
OUTP = r"C:\Users\21638\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38461609022247938\agents\m_0cwrFgerL0t\scratch\prev_imgs"
for name in ["01", "07", "20"]:
    hz = np.array(Image.open(os.path.join(ROOT, f"{name}_hazy.png")).convert("RGB"))
    gt = np.array(Image.open(os.path.join(ROOT, f"{name}_GT.png")).convert("RGB"))
    out, A, t = dcp(hz)
    vis = np.concatenate([cv2.resize(hz, (640, 480)), cv2.resize(out, (640, 480)), cv2.resize(gt, (640, 480))], axis=1)
    Image.fromarray(vis).save(os.path.join(OUTP, f"dcp_{name}.jpg"), quality=88)