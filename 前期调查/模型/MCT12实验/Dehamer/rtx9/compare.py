import csv
from pathlib import Path
import cv2 as cv
import numpy as np
from ..refine.quality import lab,gray,smooth
OUT=Path(__file__).resolve().parent/"结果"
KEYS=("SSIM","GMS","Chroma_ab","DeltaE76","PSNR_dB","HF_cos","HF_ratio","HF_RMSE")
REGIONS=["极浓雾区","浓雾区","整体"]

def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def diagnostic(im,ref,m):
    diff=lab(im)-ref[4]
    da,db=cv.mean(diff,m)[1:3]
    y=gray(im)
    p=y-smooth(y,1.5)
    q=ref[-1]
    power=cv.blur(q*q,(11,11))
    res=dict(a_bias=da,b_bias=db,bias_norm=float(np.hypot(da,db)))
    for key,cond in (("smooth",power<9),("texture",power>=64)):
        area=(m.astype(bool)&cond).astype(np.uint8)
        pixels=cv.countNonZero(area)
        res[key+"_pixels"]=pixels
        if pixels==0:
            res[key+"_RMSE"]=res[key+"_cos"]=""
            continue
        res[key+"_RMSE"]=np.sqrt(cv.mean((p-q)**2,area)[0])
        res[key+"_cos"]=cv.mean(p*q,area)[0]/np.sqrt(max(1e-8,cv.mean(p*p,area)[0]*cv.mean(q*q,area)[0]))
    return res
