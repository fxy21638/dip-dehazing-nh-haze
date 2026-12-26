"""Image-only inference. No ground truth, scene index or metric input in Model.predict."""
import argparse,json
from pathlib import Path
import torch
import torch.nn.functional as F
from MCT10.data import setup,tensor,haze_map,load,png,VALID,NH,DEV,TRAIN,read,path,save
from .network import Detail,ROOT,OUT
from .mapping import mapping


class Model:
    def __init__(self,device):
        self.device=device
        self.mct=load(device)
        cfg=json.loads((ROOT/"mapping.json").read_text())
        ck=torch.load(ROOT/"detail.pt",map_location="cpu",weights_only=True)
        assert cfg["dev"]==ck["dev"]==DEV and ck["train"]==TRAIN and ck["base"]==6000 and ck["mct"]==500
        self.config=cfg["config"]
        self.head=Detail().eval()
        self.head.load_state_dict(ck["net"])
        self.head.to(device,memory_format=torch.channels_last)

    @torch.inference_mode()
    def predict(self,im,ablate=False):
        x=tensor(im,self.device)
        h,w=im.shape[:2]
        def pad(v):
            return F.pad(v,(0,-w%4,0,-h%4),mode="replicate")
        a=pad(x*255)
        weight=pad(torch.from_numpy(haze_map(im)).to(self.device)[None,None])
        def restore(m,flips):
            y=pad(m)
            out=self.head(a,y,weight)
            for dims in flips:
                out+=self.head(a.flip(dims),y.flip(dims),weight.flip(dims)).flip(dims)
            return png(out[:,:,:h,:w]/(255*(len(flips)+1)))
        results={}
        if ablate:
            results["仅新重建"]=restore(mapping(self.mct,x,"native"),[])
        y=mapping(self.mct,x,self.config)
        results["第十一版"]=restore(y,[(3,),(2,),(2,3)])
        return results


def main(args):
    device=setup(args.cpu)
    model=Model(device)
    if args.input:
        if args.input.resolve()==args.out.resolve():raise ValueError("Keep input intact")
        image=read(args.input)
        restored=model.predict(image)["第十一版"]
        if args.texture:
            from MCT10.run import Model as Previous
            from .texture import enhance
            restored=enhance(image,Previous(device).predict(image)[1],restored)
        save(args.out,restored)
        return
    ids=VALID if not args.all else VALID+NH[:50]
    if args.rest:ids=NH[:50]
    for s in ids:
        for name,image in model.predict(read(path(s)),s in VALID).items():
            save(OUT/name/f"{s}.png",image)
        print(s,round(torch.cuda.max_memory_allocated()/2**20) if not args.cpu else 0,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path,default=OUT/"单图.png")
    p.add_argument("--all",action="store_true")
    p.add_argument("--rest",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--texture",action="store_true",help="For single-image input, enable local detail compensation")
    main(p.parse_args())
