"""V11. Train only on NH training scenes. Select using both uniform and dense DEV crops."""
import csv,json,time,math
import numpy as np
import torch
from MCT10.data import ROOT as OLD,TRAIN,DEV,VALID,setup,lab,luminance
from MCT10.train import Dataset,unpack,SIDE,BATCH
from .network import ROOT,Detail,objective,mean

SEED=1152
STEPS=6000


class Bank(Dataset):
    def __init__(self):
        super().__init__()
        self.rng=np.random.default_rng(SEED)
        self.centers={}
        for s,(a,_) in self.data.items():
            pts=np.argwhere(a[::8,::8,7]>0)*8
            self.centers[s]=pts
    def sample(self,s,rng):
        pts=self.centers[s]
        if len(pts):
            y,x=pts[rng.integers(len(pts))]+rng.integers(-76,-36,2)
            return self.crop(s,max(0,min(1200-SIDE,y)),max(0,min(1600-SIDE,x)))
        return self.crop(s,rng.integers(1201-SIDE),rng.integers(1601-SIDE))
    def batch(self):
        rng=self.rng
        patches=[]
        for j in range(BATCH):
            if not self.queue:self.queue=rng.permutation(TRAIN).tolist()
            s=self.queue.pop()
            self.count[s]+=1
            if j<3:
                # Keep a mixture of flat, weakly structured and strongly structured dense patches.
                candidates=[self.sample(s,rng) for _ in range(3 if j<2 else 1)]
                def score(a):
                    b=a[12:-12:4,12:-12:4]
                    return b[:,:,7].mean()+min(50,b[:,:,1].std()*2)
                a=max(candidates,key=score)
            else:
                a=self.crop(s,rng.integers(1201-SIDE),rng.integers(1601-SIDE))
            if rng.random()<.5:a=a[:,::-1]
            if rng.random()<.5:a=a[::-1]
            patches.append(a)
        return np.stack(patches)
    def development(self):
        rng=np.random.default_rng(151)
        for s,fixed in zip(DEV,self.dev()):
            yield np.concatenate([fixed,np.stack([self.sample(s,rng) for _ in range(8)])])


@torch.no_grad()
def evaluate(model,dev):
    vals=[]
    for x,t,w,e,y in dev:
        p=model(x,y,w).clamp(0,255)
        p,t,e=[v[:,:,12:-12,12:-12] for v in (p,t,e)]
        err=p-t
        psnr=10*torch.log10(255**2/err[:12].square().mean())
        ab=(lab(p)-lab(t))[:,1:].norm(dim=1).mean()
        u,v=mean(p,7),mean(t,7)
        sim=(2*(mean(p*t,7)-u*v)+58.52)/((mean(p*p,7)-u*u).relu()+(mean(t*t,7)-v*v).relu()+58.52)
        a=luminance(err)
        hf=(a-mean(mean(mean(a,3),3),3)).square()
        mask=e+.05
        energy=((mask*hf).sum()/mask.sum()).sqrt()
        structure=(sim*mask).sum()/(3*mask.sum())
        vals.append(torch.stack([psnr,ab,energy,structure]))
    ps,ab,hf,ss=torch.stack(vals).mean(0).tolist()
    return [ps,ab,hf,ss,ps-.65*ab-.60*hf+32*ss]


def train():
    device=setup()
    torch.manual_seed(SEED)
    bank=Bank()
    dev=[unpack(a,device) for a in bank.development()]
    model=Detail().to(device,memory_format=torch.channels_last)
    init=torch.load(OLD/"multiband.pt",map_location="cpu",weights_only=True)
    assert init["train"]==TRAIN and init["dev"]==DEV and not set(VALID)&set(TRAIN+DEV)
    model.base.load_state_dict(init["net"])
    params=list(model.parameters())
    extra=[p for n,p in model.named_parameters() if not n.startswith("base.")]
    opt=torch.optim.AdamW([dict(params=model.base.parameters()),dict(params=extra)],weight_decay=.002,fused=True)
    ema=[p.detach().clone() for p in params]
    baseline=evaluate(model,dev)
    print("DEV V10",baseline,flush=True)
    best=-1e9
    start=time.perf_counter()
    with (ROOT/"log.csv").open("w",newline="") as f,(ROOT/"dev.csv").open("w",newline="") as g:
        log,val=csv.writer(f),csv.writer(g)
        log.writerow("step,total,pixel,ab,structure,hfe,phase,directional,extreme".split(","))
        val.writerow("step,psnr,ab,hf,structure,score".split(","))
        val.writerow([0,*baseline])
        for i in range(1,STEPS+1):
            x,t,w,e,y=unpack(bank.batch(),device)
            sched=min(1,i/120)*(.06+.94*math.cos(.5*math.pi*i/STEPS)**2)
            for group,rate in zip(opt.param_groups,[.000092,.00062]):group["lr"]=rate*sched
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model(x,y,w)
            loss,terms=objective(out,t,w,e)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,[p.detach() for p in params],max(.012,2/(1+i)))
            log.writerow([i,loss.item(),*terms.tolist(),e.mean().item()])
            if i%300==0 or i==100:
                with torch.no_grad():
                    original=[p.detach().clone() for p in params]
                    for p,a in zip(params,ema):p.copy_(a)
                    stats=evaluate(model,dev)
                    val.writerow([i,*stats])
                    if stats[-1]>best:
                        best=stats[-1]
                        selected=i
                        torch.save(dict(net=model.state_dict(),step=i,train=TRAIN,dev=DEV,base=init["step"],mct=init["mct"]),ROOT/"detail.pt")
                    for p,a in zip(params,original):p.copy_(a)
                meta=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                          batch=BATCH,side=SIDE,seed=SEED,params=sum(p.numel() for p in params),
                          step=i,selected=selected,seen=bank.count,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                          seconds=round(time.perf_counter()-start,2))
                (ROOT/"training.json").write_text(json.dumps(meta,indent=2))
                f.flush()
                g.flush()
                print(i,meta["seconds"],np.round(stats,5),selected,flush=True)


if __name__=="__main__":train()
