# -*- coding: utf-8 -*-
"""生成第二轮失真诊断图：三类问题的真实局部裁片目视对照。
输出: 前期调查\图\图8_任务3_三类失真目视诊断.jpg
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
REF = os.path.join(ROOT, "参考项目")
OUT = os.path.join(ROOT, "前期调查", "图", "图8_任务3_三类失真目视诊断.jpg")

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
if not os.path.exists(FONT_PATH):
    FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"
F_TAG = ImageFont.truetype(FONT_PATH, 26)
F_LABEL = ImageFont.truetype(FONT_PATH, 28)

dh = lambda i: os.path.join(REF, "Dehamer", "NH_results_all", f"{i}_dehamer.png")
df = lambda i: os.path.join(REF, "DehazeFormer", "nh_results_all", f"{i}_dehazeformer.png")
dg = lambda i: os.path.join(REF, "DW-GAN", "nh_output", f"{i}_dwgan.png")
data = lambda i, kind: os.path.join(DATA, f"{i}_{kind}.png")

ROWS = [
    ("① 白色雾气残留｜#53 DW-GAN 中景残雾发白、画面发灰", "53", (300, 100, 1500, 1000),
     [("有雾输入", data("53", "hazy")), ("DehazeFormer-MCT", df("53")), ("DW-GAN", dg("53")), ("GT（参考）", data("53", "GT"))]),
    ("② 边缘泛白模糊｜#51 Dehamer / DW-GAN 圆木边缘白晕、树皮糊", "51", (0, 250, 1000, 1150),
     [("有雾输入", data("51", "hazy")), ("Dehamer", dh("51")), ("DW-GAN", dg("51")), ("GT（参考）", data("51", "GT"))]),
    ("③ 莫名绿色雾气｜#26 Dehamer 左侧草地/树丛泛黄绿残雾（DF 为过饱和对照）", "26", (0, 200, 700, 900),
     [("有雾输入", data("26", "hazy")), ("Dehamer", dh("26")), ("DehazeFormer-MCT", df("26")), ("GT（参考）", data("26", "GT"))]),
]

TW, TH = 640, 480
canvas = Image.new("RGB", (TW * 4, TH * len(ROWS)), (0, 0, 0))
draw = ImageDraw.Draw(canvas)

for r, (title, iid, box, cols) in enumerate(ROWS):
    for c, (tag, path) in enumerate(cols):
        im = Image.open(path).convert("RGB").crop(box).resize((TW, TH), Image.LANCZOS)
        canvas.paste(im, (c * TW, r * TH))
        # 模型名小标签
        t = tag
        bbox = draw.textbbox((0, 0), t, font=F_TAG)
        tw = bbox[2] - bbox[0]
        draw.rectangle([c * TW, r * TH, c * TW + tw + 18, r * TH + 40], fill=(0, 0, 0))
        draw.text((c * TW + 8, r * TH + 3), t, font=F_TAG, fill=(255, 255, 255))
    # 行标题
    bbox = draw.textbbox((0, 0), title, font=F_LABEL)
    tw = bbox[2] - bbox[0]
    draw.rectangle([0, (r + 1) * TH - 48, tw + 24, (r + 1) * TH], fill=(0, 0, 0))
    draw.text((10, (r + 1) * TH - 45), title, font=F_LABEL, fill=(255, 255, 255))

canvas.save(OUT, quality=92)
print("saved", OUT, canvas.size, os.path.getsize(OUT))