"""V12. Single image from raw haze, or reuse V11 saved outputs for batch inference."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F
from MCT10.data import read,path,save,haze_map,VALID,NH,DEV,TRAIN
from MCT11.network import OUT as OLD
from .depth import CACHE,ROOT,OUT,depth_net,relative
from .network import WaveDepth
from .detail import enhance

def load(device):
    tag=(ROOT/"active.txt").read_text().strip()
    ck=torch.load(ROOT/(tag+".pt"),map_location="cpu",weights_only=True)
    assert ck["train"]==TRAIN and ck["dev"]==DEV and ck["base"]==5700
    model=WaveDepth()
    model.load_state_dict(ck["net"])
    print("Trained",ck["device"],ck["step"],"Inference",device,flush=True)
    return model.eval().to(device,memory_format=torch.channels_last)

@torch.inference_mode()
def predict(model,im,base,depth,device,ablate=False):
    h,w=im.shape[:2]
    assert base.shape==im.shape and depth.shape==(h,w)
    def rgb(a):return torch.tensor(cv.cvtColor(a,cv.COLOR_BGR2RGB),device=device).float().permute(2,0,1)[None]
    x,y=rgb(im),rgb(base)
    z=torch.tensor(depth,device=device).float()[None,None]/255
    m=torch.tensor(haze_map(im),device=device)[None,None]
    a=F.pad(torch.cat([x,y,z,m],dim=1),(0,-w%32,0,-h%32),mode="replicate")
    def forward(a):
        x,y,d,m=a.split([3,3,1,1],dim=1)
        return model(x,y,d,m)
    def png(u):
        assert torch.isfinite(u).all()
        return u[0,:,:h,:w].round().clamp(0,255).byte().permute(1,2,0).flip(2).cpu().numpy()
    def restore(a):
        return png((forward(a)+forward(a.flip([2,3])).flip([2,3]))*.5)
    outputs={"第十二版":restore(a)}
    outputs["十二版增强"]=enhance(im,outputs["第十二版"],depth)
    if ablate:
        a[:,6:7]=.5
        outputs["固定深度"]=restore(a)
    return outputs


def main(args):
    torch.set_num_threads(5)
    cv.setNumThreads(3)
    device=torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    model=load(device)
    if args.input:
        if args.input.resolve()==args.out.resolve():raise ValueError("Output overwrites input")
        im=read(args.input)
        if args.base:
            if args.out.resolve()==args.base.resolve():raise ValueError("Output overwrites base")
            base=read(args.base)
        else:
            from MCT11.run import Model
            base=Model(device).predict(im)["第十一版"]
        depth=relative(depth_net(device),im)
        save(args.out,predict(model,im,base,depth,device)["十二版增强" if args.detail else "第十二版"])
        return
    ids=VALID+NH[:50] if args.all else VALID
    if args.rest:ids=NH[:50]
    for s in ids:
        im=read(path(s))
        base=read(OLD/"第十一版"/f"{s}.png")
        depth=np.load(CACHE/(s+".npy"))
        if s in VALID:
            save(OUT/"深度图"/f"{s}.png",cv.applyColorMap(depth,cv.COLORMAP_VIRIDIS))
        for name,arr in predict(model,im,base,depth,device,s in VALID).items():
            save(OUT/name/f"{s}.png",arr)
        print(s,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path)
    p.add_argument("--base",type=Path,help="Optional cached V11 prediction for this input")
    p.add_argument("--out",type=Path,default=OUT/"单图.png")
    p.add_argument("--all",action="store_true")
    p.add_argument("--rest",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--detail",action="store_true")
    main(p.parse_args())
