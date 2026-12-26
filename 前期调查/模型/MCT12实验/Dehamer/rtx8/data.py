"""Read original Dense-Haze pairs by exact filename and check for potential repeated scenes."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import cv2 as cv
import numpy as np
from ..infer import DATA,read,save
from ..refine.quality import gray,smooth,dense_region


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"结果"
DENSE=ROOT/"Dense-Haze"
ZIP=ROOT/"Dense_Haze_NTIRE19.zip"
CACHE=ROOT/"cache"
NH=[f"N{i:02}" for i in range(1,56)]
DH=[f"D{i:02}" for i in range(1,34)]
VALID=NH[50:]+["D07","D18","D25","D30","D33"]
# Explicit exclusions after inspection. Do not mix validation lookalikes into the new updates.
EXCLUDE={"D22","D27","D24","N12","N26","N21","N50","N33"}
NOVEL={"D02","D03","D05","D09","D17","D28","D29","D31","D32"}


def path(scene,gt=False):
    if scene.startswith("O"):
        return ROOT/"O-HAZE"/(scene[1:]+("_GT.png" if gt else "_hazy.png"))
    return (DENSE if scene[0]=="D" else DATA)/(scene[1:]+("_GT.png" if gt else "_hazy.png"))


def extreme(im):
    y=gray(im)
    dark=cv.erode(im.min(2),np.ones((15,15),np.uint8))
    return (dark>=145)&(cv.blur(abs(y-smooth(y,1.5)),(31,31))<2.0)
