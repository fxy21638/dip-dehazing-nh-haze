# -*- coding: utf-8 -*-
"""生成 51-55 四模型对比拼图: hazy / Dehamer / DehazeFormer-MCT / DW-GAN / GT (5 行 x 5 列)."""
import os
import numpy as np
import cv2
from PIL import Image

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
REF = os.path.join(ROOT, "参考项目")
OUT = os.path.join(REF, "对比图_51-55_hazy_Dehamer_DehazeFormer_DWGAN_GT.jpg")

rows = [
    ("hazy", lambda i: os.path.join(DATA, f"{i}_hazy.png")),
    ("Dehamer", lambda i: os.path.join(REF, "Dehamer", "NH_results", f"{i}_hazy.png")),
    ("DehazeFormer-MCT", lambda i: os.path.join(REF, "DehazeFormer", "nh_results", f"{i}_dehazeformer.png")),
    ("DW-GAN", lambda i: os.path.join(REF, "DW-GAN", "nh_output", f"{i}_dwgan.png")),
    ("GT", lambda i: os.path.join(DATA, f"{i}_GT.png")),
]
ids = ["51", "52", "53", "54", "55"]
TW, TH = 480, 360

canvas = np.zeros((TH * len(rows), TW * len(ids), 3), dtype=np.uint8)
for r, (label, fn) in enumerate(rows):
    for c, i in enumerate(ids):
        img = np.asarray(Image.open(fn(i)).convert("RGB"))[:, :, ::-1].copy()  # RGB->BGR, 规避 cv2 中文路径限制
        img = cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA)
        canvas[r * TH:(r + 1) * TH, c * TW:(c + 1) * TW] = img
        if c == 0:
            cv2.rectangle(canvas, (0, r * TH), (215, r * TH + 26), (0, 0, 0), -1)
            cv2.putText(canvas, label, (6, r * TH + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        if r == 0:
            cv2.rectangle(canvas, (c * TW + TW - 44, 0), (c * TW + TW, 26), (0, 0, 0), -1)
            cv2.putText(canvas, f"#{i}", (c * TW + TW - 42, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)

Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(OUT, quality=92)
print("saved", OUT, canvas.shape, os.path.getsize(OUT))