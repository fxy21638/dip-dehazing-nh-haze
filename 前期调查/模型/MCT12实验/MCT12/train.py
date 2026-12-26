"""Tune V11 texture stem and depth-guided wavelet decoder; no N51-55 selection."""
import csv,json,time,math,argparse
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from MCT10.data import TRAIN,DEV,VALID,CACHE as INPUT,read
from MCT11.network import ROOT as OLD,OUT as V11
from .depth import CACHE,ROOT
from .network import WaveDepth,loss,mean,lab,luminance

SIDE=96
SEED=1255

def baseline(s):
    dest=CACHE/(s+"_v11.npy")
    if not dest.exists():np.save(dest,read(V11/"第十一版"/(s+".png"))[:,:,::-1].copy())
    return np.load(dest,mmap_mode="r")

class Bank:
    def __init__(self):
        self.rng=np.random.default_rng(SEED)
        self.queue=[]
        self.data={}
        self.pts={}
        self.count=dict.fromkeys(TRAIN,0)
        for s in TRAIN+DEV:
            raw=np.load(INPUT/(s+".npy"),mmap_mode="r")
            dep=np.load(CACHE/(s+".npy"),mmap_mode="r")
            self.data[s]=(raw,baseline(s),dep)
            self.pts[s]=np.argwhere(raw[::8,::8,7]>0)*8
    def crop(self,s,y,x):
        a,b,c=self.data[s]
        ix=np.s_[y:y+SIDE,x:x+SIDE]
        return np.concatenate((a[ix],b[ix],c[ix][:,:,None]),2)
    def pick(self,s,rng,dense):
        pts=self.pts[s]
        if dense and len(pts):
            y,x=pts[rng.integers(len(pts))]-rng.integers(26,70,2)
            return self.crop(s,int(np.clip(y,0,1200-SIDE)),int(np.clip(x,0,1600-SIDE)))
        return self.crop(s,rng.integers(1201-SIDE),rng.integers(1601-SIDE))
    def batch(self,n):
        patches=[]
        for j in range(n):
            if not self.queue:self.queue=self.rng.permutation(TRAIN).tolist()
            s=self.queue.pop()
            self.count[s]+=1
            p=self.pick(s,self.rng,j<n*.55)
            if self.rng.random()<.5:p=p[::-1]
            if self.rng.random()<.5:p=p[:,::-1]
            patches.append(p)
        return np.stack(patches)
    def dev(self):
        rng=np.random.default_rng(151)
        for s in DEV:
            yield np.stack([self.pick(s,rng,k<6) for k in range(12)])

def unpack(a,device):
    x,t,w,e,y,d=torch.tensor(a,device=device).permute(0,3,1,2).float().split([3,3,1,1,3,1],1)
    return x,t,w/255,e/255,y,d/255

@torch.no_grad()
def evaluate(model,dev):
    results=[]
    for x,t,w,e,y,d in dev:
        p=model(x,y,d,w).clamp(0,255) if model else y
        p,t,e=[z[:,:,10:-10,10:-10] for z in (p,t,e)]
        a,b=luminance(p),luminance(t)
        u,v=mean(a,7),mean(b,7)
        sim=(2*(mean(a*b,7)-u*v)+58.52)/((mean(a*a,7)-u*u).relu()+(mean(b*b,7)-v*v).relu()+58.52)
        def hi(v):return v-mean(mean(mean(v,3),3),3)
        def avg(v):return ((e+.1)*v).sum()/(e+.1).sum()
        h,r=hi(a),hi(b)
        ps=10*torch.log10(255**2/(p-t).square().mean())
        err=avg((h-r).square()).sqrt()
        cos=avg(h*r)/(avg(h*h)*avg(r*r)+1e-6).sqrt()
        ratio=(avg(h*h)/(avg(r*r)+1e-6)).sqrt()
        ab=(lab(p)-lab(t))[:,1:].norm(dim=1).mean()
        results.append(torch.stack([ps,ab,err,avg(sim),cos,ratio]))
    ps,ab,hf,ss,cos,ratio=torch.stack(results).mean(0).tolist()
    return [ps,ab,hf,ss,cos,ratio,ps-.7*ab-.22*hf+36*ss+14*cos-1.10*abs(1-ratio)]


def train(cpu=False,resume=False,balanced=False):
    torch.set_num_threads(4)
    cv.setNumThreads(2)
    if cpu:device=torch.device("cpu")
    else:
        assert torch.cuda.is_available() and "4060" in torch.cuda.get_device_name(),"RTX 4060 not visible"
        device=torch.device("cuda")
    batch,steps=(3,1008) if cpu else (6,3024)
    tag=("balanced" if balanced else "cpu") if cpu else "gpu"
    parent="cpu" if cpu or not (ROOT/"balanced.pt").exists() else "balanced"
    name="CPU" if cpu else torch.cuda.get_device_name()
    print(name,steps,"steps",flush=True)
    torch.manual_seed(SEED)
    bank=Bank()
    assert not set(TRAIN+DEV)&set(VALID)
    dev=[unpack(a,device) for a in bank.dev()]
    model=WaveDepth()
    ck=torch.load(OLD/"detail.pt",map_location="cpu",weights_only=True)
    assert ck["train"]==TRAIN and ck["dev"]==DEV
    model.stem.load_state_dict({k[5:]:v for k,v in ck["net"].items() if k.startswith("stem.")})
    if resume:
        assert tag!=parent
        model.load_state_dict(torch.load(ROOT/(parent+".pt"),map_location="cpu",weights_only=True)["net"])
        bank.rng=np.random.default_rng(SEED+1)
    model.to(device,memory_format=torch.channels_last)
    params=list(model.parameters())
    opt=torch.optim.AdamW([dict(params=model.stem.parameters()),dict(params=[p for k,p in model.named_parameters() if not k.startswith("stem.")])],weight_decay=.002,foreach=True)
    ema=[p.detach().clone() for p in params]
    baseline_stats=evaluate(None,dev)
    print("V11 dev",np.round(baseline_stats,5),flush=True)
    best=-1e9
    start=time.perf_counter()
    with (ROOT/(tag+"_loss.csv")).open("w",newline="") as f,(ROOT/(tag+"_dev.csv")).open("w",newline="") as g:
        log,val=csv.writer(f),csv.writer(g)
        log.writerow("step,total,pixel,structure,frequency,power,hf,band,chroma,extreme".split(","))
        val.writerow("step,psnr,ab,hf,ss,cos,ratio,score".split(","))
        val.writerow([0,*baseline_stats])
        for i in range(1,steps+1):
            x,t,w,e,y,d=unpack(bank.batch(batch),device)
            sched=min(1,i/48)*(.08+.92*math.cos(.5*math.pi*i/steps)**2)
            for group,rate in zip(opt.param_groups,[.00011,.00060]):
                group["lr"]=rate*sched*(.55 if resume else 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=not cpu):
                out=model(x,y,d,w)
            value,terms=loss(out.float(),t,y,w,e,d,balanced=balanced)
            value.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(ema,[p.detach() for p in params],max(.02,2/(1+i)))
            log.writerow([i,value.item(),*terms.tolist(),e.mean().item()])
            if i%(steps//12)==0 or i==24:
                with torch.no_grad():
                    original=[p.detach().clone() for p in params]
                    for p,a in zip(params,ema):p.copy_(a)
                    stats=evaluate(model,dev)
                    val.writerow([i,*stats])
                    if stats[-1]>best:
                        best=stats[-1]
                        selected=i
                        torch.save(dict(net=model.state_dict(),step=i,device=name,train=TRAIN,dev=DEV,base=ck["step"]),ROOT/(tag+".pt"))
                    for p,a in zip(params,original):p.copy_(a)
                meta=dict(device=name,torch=str(torch.__version__),batch=batch,side=SIDE,seed=SEED,
                          params=sum(p.numel() for p in params),step=i,selected=selected,seen=bank.count,resume=resume,parent=parent if resume else None,balanced=balanced,
                          peak_MiB=0 if cpu else torch.cuda.max_memory_allocated()/2**20,seconds=round(time.perf_counter()-start,2))
                (ROOT/(tag+".json")).write_text(json.dumps(meta,indent=2))
                f.flush()
                g.flush()
                print(i,meta["seconds"],np.round(stats,5),selected,flush=True)
    (ROOT/"active.txt").write_text(tag)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cpu",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--balanced",action="store_true")
    a=ap.parse_args()
    train(a.cpu,a.resume,a.balanced)
