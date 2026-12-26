"""Train the spatial multiband refiner. Select solely on the nine development frames."""
import csv,json,math,time
import numpy as np
import torch
from .data import ROOT,CACHE,TRAIN,DEV,setup,lab,luminance,bands
from .network import Multiband,loss

SEED=1043
STEPS=2400
SIDE=112
BATCH=6


class Dataset:
    def __init__(self):
        self.rng=np.random.default_rng(SEED)
        self.queue=[]
        self.count=dict.fromkeys(TRAIN,0)
        self.data={s:(np.load(CACHE/f"{s}.npy",mmap_mode="r"),np.load(CACHE/f"{s}_mct.npy",mmap_mode="r"))
                   for s in TRAIN+DEV}

    def crop(self,s,y,x):
        a,b=self.data[s]
        return np.concatenate([a[y:y+SIDE,x:x+SIDE],b[y:y+SIDE,x:x+SIDE]],axis=2)

    def batch(self):
        rng=self.rng
        patches=[]
        for j in range(BATCH):
            if not self.queue:
                self.queue=rng.permutation(TRAIN).tolist()
            s=self.queue.pop()
            self.count[s]+=1
            n=5 if j<3 else 1
            xs,ys=rng.integers(0,1601-SIDE,n),rng.integers(0,1201-SIDE,n)
            def value(k):
                patch=self.data[s][0][ys[k]:ys[k]+SIDE:6,xs[k]:xs[k]+SIDE:6]
                return patch[:,:,7].mean()+.5*patch[:,:,6].mean()+min(35,patch[:,:,1].std())
            k=max(range(n),key=value)
            crop=self.crop(s,ys[k],xs[k])
            if rng.random()<.5:crop=crop[:,::-1]
            patches.append(crop)
        return np.stack(patches)

    def dev(self):
        for s in DEV:
            yield np.stack([self.crop(s,y,x) for y in (160,544,928) for x in (140,544,948,1352)])


def unpack(a,device):
    x,t,w,e,y=torch.from_numpy(a).to(device).float().permute(0,3,1,2).split([3,3,1,1,3],1)
    return x,t,w/255,e/255,y


@torch.no_grad()
def evaluate(model,dev):
    vals=[]
    for x,t,w,e,y in dev:
        out=model(x,y,w).clamp(0,255) if model is not None else y
        p,t=out[:,:,10:-10,10:-10],t[:,:,10:-10,10:-10]
        ab=(lab(p)-lab(t))[:,1:].norm(dim=1).mean()
        psnr=10*torch.log10(255**2/(p-t).square().mean())
        hf=(bands(luminance(p))-bands(luminance(t))).square().mean().sqrt()
        vals.append(torch.stack([psnr,ab,hf]))
    return torch.stack(vals).mean(0).tolist()


def train(extend=False):
    device=setup()
    torch.manual_seed(SEED)
    bank=Dataset()
    dev=[unpack(a,device) for a in bank.dev()]
    model=Multiband().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.00075,weight_decay=.002,fused=True)
    params=list(model.parameters())
    ema=[p.detach().clone() for p in params]
    mct=torch.load(ROOT/"mct_best.pt",map_location="cpu",weights_only=True)
    baseline=evaluate(None,dev)
    print("dev baseline",baseline,"MCT",mct["step"],flush=True)
    steps=3600 if extend else STEPS
    offset=0
    elapsed=0
    log=[]
    val=[[0,*baseline]]
    best=-1e6
    if extend:
        meta=json.loads((ROOT/"training.json").read_text())
        assert meta["step"]==STEPS
        elapsed=meta["seconds"]
        offset=STEPS
        def rows(file):
            with (ROOT/file).open() as f:
                return [[int(r[0])]+[float(v) for v in r[1:]] for r in list(csv.reader(f))[1:]]
        log=rows("refine_log.csv")
        val=rows("dev.csv")
        bank.count=meta["seen"]
        bank.rng=np.random.default_rng(SEED+1)
        best_step=meta["selected"]
        _,a,b,c=next(row for row in val if row[0]==best_step)
        best=a-.4*b-.5*c
        ck=torch.load(ROOT/"multiband.pt",map_location="cpu",weights_only=True)
        torch.save(ck,ROOT/"first_stage.pt")
        model.load_state_dict(ck["net"])
        ema=[p.detach().clone() for p in params]
    start=time.perf_counter()
    for j in range(1,steps+1):
        i=offset+j
        x,t,w,e,y=unpack(bank.batch(),device)
        opt.param_groups[0]["lr"]=(.00033 if extend else .00075)*min(1,j/90)*(.06+.94*math.cos(.5*math.pi*j/steps)**2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=model(x,y,w)
        value,terms=loss(out.float(),t,w,e)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema,[p.detach() for p in params],max(.012,2/(1+j)))
        log.append([i,value.item(),*terms.tolist(),e.mean().item()])
        if i%300==0 or i==100:
            with torch.no_grad():
                original=[p.detach().clone() for p in params]
                for p,a in zip(params,ema):p.copy_(a)
                psnr,ab,hf=evaluate(model,dev)
                val.append([i,psnr,ab,hf])
                score=psnr-.40*ab-.50*hf
                if score>best:
                    best=score
                    best_step=i
                    torch.save(dict(net=model.state_dict(),step=i,mct=mct["step"],train=TRAIN,dev=DEV),ROOT/"multiband.pt")
                for p,a in zip(params,original):p.copy_(a)
            meta=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                      batch=BATCH,side=SIDE,seed=SEED,params=sum(p.numel() for p in params),mct_step=mct["step"],
                      step=i,selected=best_step,seen=bank.count,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                      seconds=round(elapsed+time.perf_counter()-start,2))
            print(i,meta["seconds"],"dev",np.round(val[-1][1:],5),"selected",best_step,flush=True)
            (ROOT/"training.json").write_text(json.dumps(meta,indent=2))
            for name,header,rows in [("refine_log","step,loss,pixel,ab,structure,spectrum,gradient,extreme",log),
                                     ("dev","step,psnr,ab,hf",val)]:
                with (ROOT/(name+".csv")).open("w",newline="") as f:
                    wr=csv.writer(f)
                    wr.writerow(header.split(","))
                    wr.writerows(rows)


if __name__=="__main__":
    import sys
    train("--extend" in sys.argv)
