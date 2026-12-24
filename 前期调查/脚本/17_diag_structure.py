# -*- coding: utf-8 -*-
"""第三轮诊断：把 DF 基线在六处顽固问题上的误差分解为 低频(残雾薄纱) 与 高频(细节丢失)，
并检查有雾图中是否仍保留可被利用的高频结构。
输出: 前期调查/数据/diag_structure.txt 与 前期调查/图/第三轮/diag_structure.jpg
"""
import os
import numpy as np
import cv2
from PIL import Image

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
OUT_TXT = os.path.join(ROOT, "前期调查", "数据", "diag_structure.txt")
OUT_IMG_DIR = os.path.join(ROOT, "前期调查", "图", "第三轮")

# (x0, y0, x1, y1)  与复核图一致
CROPS = {
    "02": ("柳条边缘残雾", (180, 80, 660, 440)),
    "03": ("左上建筑崩坏", (0, 0, 480, 360)),
    "04": ("钢架模糊", (320, 100, 800, 460)),
    "07": ("木架/板面模糊", (640, 60, 1120, 420)),
    "09": ("调色板模糊", (1040, 820, 1520, 1180)),
    "21": ("电线杆抖动", (300, 40, 780, 400)),
}


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def Y(a):
    return a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def hp(y, sigma=6.0):
    return y - cv2.GaussianBlur(y, (0, 0), sigma)


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    lines = []
    rows_img = []
    hdr = ["图号", "问题", "DF-MSE", "低频占比", "高频占比", "DF偏亮", "DC(DF)", "HP能量DF/GT", "HP能量I/GT",
           "corr(HP_DF,HP_GT)", "corr(HP_I,HP_GT)", "corr(HP_I,HP_DF)"]
    lines.append(" | ".join(hdr))
    for sid, (name, (x0, y0, x1, y1)) in CROPS.items():
        I = load(os.path.join(DATA, f"{sid}_hazy.png"))[y0:y1, x0:x1]
        J = load(os.path.join(DF_DIR, f"{sid}_dehazeformer.png"))[y0:y1, x0:x1]
        G = load(os.path.join(DATA, f"{sid}_GT.png"))[y0:y1, x0:x1]
        yI, yJ, yG = Y(I), Y(J), Y(G)
        e = yJ - yG
        e_lp = cv2.GaussianBlur(e, (0, 0), 8.0)
        e_hp = e - e_lp
        mse = float((e ** 2).mean())
        lp_share = float((e_lp ** 2).mean() / (mse + 1e-12))
        hp_share = float((e_hp ** 2).mean() / (mse + 1e-12))
        bias = float(e.mean())
        dcJ = float(cv2.erode(J.min(-1), np.ones((15, 15), np.uint8)).mean())
        hJ, hI, hG = hp(yJ), hp(yI), hp(yG)
        rJ = float(np.sqrt((hJ ** 2).mean() / ((hG ** 2).mean() + 1e-12)))
        rI = float(np.sqrt((hI ** 2).mean() / ((hG ** 2).mean() + 1e-12)))
        cJG, cIG, cIJ = corr(hJ, hG), corr(hI, hG), corr(hI, hJ)
        lines.append(f"{sid} | {name} | {mse*1e3:.2f}e-3 | {lp_share:.2f} | {hp_share:.2f} | {bias*255:+.1f}/255 | "
                     f"{dcJ:.3f} | {rJ:.2f} | {rI:.2f} | {cJG:.3f} | {cIG:.3f} | {cIJ:.3f}")

        # 可视化：有雾 | DF | GT | 误差低频 | 误差高频 | |HP| 有雾/GT/DF
        def g(x, lo, hi):
            return np.clip((x - lo) / (hi - lo), 0, 1)
        vis = [
            (I * 255).astype(np.uint8),
            (J * 255).astype(np.uint8),
            (G * 255).astype(np.uint8),
            cv2.applyColorMap((g(e_lp, -0.25, 0.25) * 255).astype(np.uint8), cv2.COLORMAP_JET),
            cv2.applyColorMap((g(e_hp, -0.15, 0.15) * 255).astype(np.uint8), cv2.COLORMAP_JET),
            np.repeat((g(np.abs(hI), 0, 0.08) * 255).astype(np.uint8)[..., None], 3, -1),
            np.repeat((g(np.abs(hJ), 0, 0.08) * 255).astype(np.uint8)[..., None], 3, -1),
            np.repeat((g(np.abs(hG), 0, 0.08) * 255).astype(np.uint8)[..., None], 3, -1),
        ]
        h = vis[0].shape[0]
        tiles = []
        for k, v in enumerate(vis):
            t = cv2.resize(np.ascontiguousarray(v), (300, int(h * 300 / v.shape[1])), interpolation=cv2.INTER_AREA)
            t = cv2.copyMakeBorder(t, 22, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
            cv2.putText(t, ["hazy", "DF", "GT", "err low", "err high", "|HP| hazy", "|HP| DF", "|HP| GT"][k],
                        (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        rows_img.append(np.concatenate(tiles, axis=1))
    W = max(r.shape[1] for r in rows_img)
    rows_img = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows_img]
    Image.fromarray(np.concatenate(rows_img, axis=0)).save(os.path.join(OUT_IMG_DIR, "diag_structure.jpg"), quality=92)
    txt = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
