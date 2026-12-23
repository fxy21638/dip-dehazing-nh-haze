# -*- coding: utf-8 -*-
"""生成基线（DehazeFormer-MCT）残余问题目视核对图：5 个残余问题 + 1 个白晕对照。
输出: 前期调查\图\图9_基线DehazeFormer残余问题.jpg
"""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
REF = os.path.join(ROOT, "参考项目")
OUT = os.path.join(ROOT, "前期调查", "图", "图9_基线DehazeFormer残余问题.jpg")
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
if not os.path.exists(FONT_PATH):
    FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"
F_TAG = ImageFont.truetype(FONT_PATH, 24)
F_LABEL = ImageFont.truetype(FONT_PATH, 25)

df = lambda i: os.path.join(REF, "DehazeFormer", "nh_results_all", f"{i}_dehazeformer.png")
data = lambda i, kind: os.path.join(DATA, f"{i}_{kind}.png")

ROWS = [
    ("① 白色雾气残留｜#54 中央地面仍有乳白薄雾、局部对比偏低", "54", (400, 100, 1400, 1000)),
    ("② 白雾 + 涂抹｜#28 右上远景天空/树影被抹成灰白雾块、发糊", "28", (700, 0, 1600, 750)),
    ("③ 局部残雾 + 青绿偏色｜#08 左侧滑梯区仍雾蒙蒙、偏青绿", "08", (0, 0, 800, 850)),
    ("④ 过增强 / 暗部压黑｜#26 树篱边缘发硬、绿色偏艳（反面边缘问题）", "26", (600, 150, 1600, 1050)),
    ("⑤ 绿色偏色｜#47 草坪暗部明显偏青绿（GT 为灰绿），背景发糊", "47", (0, 350, 700, 1050)),
    ("对照｜#51 基线无明显白晕（白晕主要是 Dehamer/DW-GAN 问题），但暗部偏压黑", "51", (0, 250, 1000, 1150)),
]

TW, TH = 600, 450
canvas = Image.new("RGB", (TW * 3, TH * len(ROWS)), (0, 0, 0))
draw = ImageDraw.Draw(canvas)
for r, (title, iid, box) in enumerate(ROWS):
    cols = [("有雾输入", data(iid, "hazy")), ("DehazeFormer-MCT（基线）", df(iid)), ("GT（参考）", data(iid, "GT"))]
    for c, (tag, path) in enumerate(cols):
        im = Image.open(path).convert("RGB").crop(box).resize((TW, TH), Image.LANCZOS)
        canvas.paste(im, (c * TW, r * TH))
        bbox = draw.textbbox((0, 0), tag, font=F_TAG)
        draw.rectangle([c * TW, r * TH, c * TW + (bbox[2] - bbox[0]) + 16, r * TH + 38], fill=(0, 0, 0))
        draw.text((c * TW + 8, r * TH + 4), tag, font=F_TAG, fill=(255, 255, 255))
    bbox = draw.textbbox((0, 0), title, font=F_LABEL)
    draw.rectangle([0, (r + 1) * TH - 42, bbox[2] - bbox[0] + 22, (r + 1) * TH], fill=(0, 0, 0))
    draw.text((8, (r + 1) * TH - 40), title, font=F_LABEL, fill=(255, 255, 255))

canvas.save(OUT, quality=92)
print("saved", OUT, canvas.size, os.path.getsize(OUT))