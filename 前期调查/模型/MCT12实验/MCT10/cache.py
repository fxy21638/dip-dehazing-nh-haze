"""Cache selected MCT outputs for the refinement stage. No test data used."""
import numpy as np
import torch
from .data import CACHE,TRAIN,DEV,setup,load,png


@torch.inference_mode()
def prepare():
    device=setup()
    net=load(device)
    for i,s in enumerate(TRAIN+DEV):
        a=torch.from_numpy(np.load(CACHE/f"{s}.npy")[:,:,:3].copy()).to(device).float().permute(2,0,1)[None]/127.5-1
        b=png(.5+.5*net(a))
        np.save(CACHE/f"{s}_mct.npy",b[:,:,::-1])
        if i%10==0:
            print("MCT cache",i+1,flush=True)


if __name__=="__main__":
    prepare()
