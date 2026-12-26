from pathlib import Path
import numpy as np
import cv2 as cv

DATA = Path(__file__).resolve().parents[4] / "课程设计" / "任务3-图像去雾"

def read(p):
    img = cv.imdecode(np.fromfile(p, np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(p)
    return img

def save(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv.imencode(p.suffix, img)
    if not ok:
        raise OSError(p)
    tmp = p.with_suffix(".part")
    buf.tofile(tmp)
    tmp.replace(p)
