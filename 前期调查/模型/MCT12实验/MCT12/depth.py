"""Frozen Depth Anything V2-Small on hazy inputs. Cache only relative depths."""
from pathlib import Path
import argparse,time
import cv2 as cv
import numpy as np
import torch
from MCT10.data import TRAIN,DEV,NH,VALID,read,path
from .depth_anything_v2.dpt import DepthAnythingV2
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"
OUT=ROOT/"结果"

def depth_net(device):
    model=DepthAnythingV2(encoder="vits",features=64,out_channels=[48,96,192,384])
    weights=torch.load(ROOT/"depth_anything_v2_vits.pth",weights_only=True,map_location="cpu")
    model.load_state_dict(weights,strict=True)
    return model.eval().to(device)

@torch.inference_mode()
def relative(model,x):
    a=model.infer_image(x,518)
    assert np.isfinite(a).all()
    lo,hi=np.quantile(a[::4,::4],[.01,.99])
    return np.rint(np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)

def main():
    torch.set_num_threads(6)
    cv.setNumThreads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=depth_net(device)
    print("DA V2",device,flush=True)
    CACHE.mkdir(exist_ok=True)
    ids=TRAIN+DEV+VALID+[s for s in NH if s not in TRAIN+DEV+VALID]
    assert len(ids)==len(set(ids))==60
    start=time.time()
    for i,s in enumerate(ids):
        dest=CACHE/(s+".npy")
        if not dest.exists():
            a=relative(model,read(path(s)))
            assert a.shape==(1200,1600) and a.std()>2
            np.save(dest,a)
        if i%5==0 or i==59:print(i+1,s,round(time.time()-start,1),flush=True)

if __name__=="__main__":main()
