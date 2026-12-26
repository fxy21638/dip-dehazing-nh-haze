"""Shared split, MCT mapping and image I/O. No test labels enter the trainers."""
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from torch.nn import functional as F
from .dehazeformer import MCT
from Dehamer.rtx8.data import path,VALID,EXCLUDE,NH,read,save,extreme,dense_region
from Dehamer.refine.algorithm import haze_map
from Dehamer.rtx9.network import bands
from Dehamer.rtx.losses import luminance,lab

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"
OUT=ROOT/"结果"
DEV="N05 N09 N11 N19 N22 N30 N36 N40 N46".split()
TRAIN=[s for s in NH[:50] if s not in EXCLUDE and s not in DEV]
assert len(TRAIN)==36 and not (set(TRAIN+DEV)&(set(VALID)|EXCLUDE))


def setup(cpu=False):
    torch.set_num_threads(4)
    cv.setNumThreads(3)
    if cpu:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA environment")
    print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    torch.backends.cudnn.allow_tf32=True
    return torch.device("cuda:0")


def tensor(im,device):
    return torch.from_numpy(cv.cvtColor(im,cv.COLOR_BGR2RGB)).to(device).float().permute(2,0,1)[None]/255


def png(z):
    if not torch.isfinite(z).all():
        raise ArithmeticError("Invalid output")
    return (z[0].flip(0).permute(1,2,0)*255).round().clamp(0,255).byte().cpu().numpy()


class GPU_MCT(MCT):
    def get_coord(self,x):
        b,_,h,w=x.shape
        y,xp=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing="ij")
        return xp.expand(b,1,h,w),y.expand(b,1,h,w)

    def project(self,x,curves,coords):
        u,v=coords
        cube=torch.stack(curves.float().chunk(3,1),1)
        mapped=[F.grid_sample(c,torch.stack([u,v,a],4),mode="bilinear",padding_mode="border",align_corners=True)
                for c,a in zip(cube.chunk(3,2),x.chunk(3,1))]
        return ((sum(mapped).squeeze(2)+1)*.5).clamp(0,1)


def load(device,tuned=True):
    model=GPU_MCT()
    ck=torch.load(ROOT/("mct_best.pt" if tuned else "dehazeformer.pth"),map_location="cpu",weights_only=True)
    model.load_state_dict(ck["state_dict"],strict=True)
    return model.to(device).eval()


def prepare():
    setup(True)
    CACHE.mkdir(exist_ok=True)
    for i,s in enumerate(TRAIN+DEV):
        x=read(path(s))
        gt=read(path(s,True))
        w=np.rint(255*haze_map(x)).astype(np.uint8)
        e=extreme(x).astype(np.uint8)*255
        arr=np.concatenate((x[:,:,::-1],gt[:,:,::-1],w[:,:,None],e[:,:,None]),axis=2)
        assert arr.shape==(1200,1600,8)
        np.save(CACHE/f"{s}.npy",arr)
        if i%10==0:
            print("prepared",i+1,flush=True)


if __name__=="__main__":
    prepare()
