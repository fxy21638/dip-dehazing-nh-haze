"""Single-image inference from haze alone or export full-resolution paired benchmarks."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from .data import ROOT,OUT,TRAIN,DEV,NH,VALID,read,save,setup,path,load,tensor,png,haze_map
from .network import Multiband


class Model:
    def __init__(self,device):
        self.device=device
        self.mct=load(device)
        head=torch.load(ROOT/"multiband.pt",map_location="cpu",weights_only=True)
        parent=torch.load(ROOT/"mct_best.pt",map_location="cpu",weights_only=True)
        assert head["mct"]==parent["step"] and head["train"]==parent["train"]==TRAIN
        self.refiner=Multiband().eval()
        self.refiner.load_state_dict(head["net"])
        self.refiner.to(device,memory_format=torch.channels_last)

    @torch.inference_mode()
    def predict(self,im):
        x=tensor(im,self.device)
        m=(self.mct(2*x-1)*127.5+127.5).round().clamp(0,255)
        h,w=im.shape[:2]
        weight=torch.from_numpy(haze_map(im)).to(self.device)[None,None]
        def pad(v):
            return torch.nn.functional.pad(v,(0,-w%4,0,-h%4),mode="replicate")
        restored=self.refiner(pad(x*255),pad(m),pad(weight))
        return png(m/255),png(restored[:,:,:h,:w]/255)


@torch.inference_mode()
def main(args):
    device=setup(args.cpu)
    model=Model(device)
    if args.input:
        if args.input.resolve()==args.out.resolve():
            raise ValueError("Output must not replace input")
        save(args.out,model.predict(read(args.input))[1])
        return
    original=load(device,False)
    ids=VALID+["N21"]+[s for s in NH[:50] if s!="N21"] if args.all else VALID
    for s in ids:
        im=read(path(s))
        if s in VALID:
            save(OUT/"官方MCT"/(s+".png"),png(.5*original(tensor(im,device)*2-1)+.5))
        base,final=model.predict(im)
        save(OUT/"微调MCT"/(s+".png"),base)
        save(OUT/"第十版"/(s+".png"),final)
        print(s,round(torch.cuda.max_memory_allocated()/2**20) if not args.cpu else 0,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path,default=OUT/"单图.png")
    p.add_argument("--all",action="store_true")
    main(p.parse_args())
