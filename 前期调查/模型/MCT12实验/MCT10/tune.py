"""Adapt MCT from full-frame context with exact full-frame grid coordinates."""
import csv,json,math,time
import numpy as np
import torch
from torch.nn import functional as F
from .data import ROOT,CACHE,TRAIN,DEV,setup,load,lab,luminance

SEED=1042
STEPS=500


def objective(z,t,w,e):
    wt=.7+.45*w+.75*e
    pix=(wt*((z-t).square()+1e-6).sqrt()).mean()
    def pool(v):return F.avg_pool2d(v,7,3)
    a,b=luminance(z),luminance(t)
    ma,mb=pool(a),pool(b)
    va,vb=pool(a*a)-ma.square(),pool(b*b)-mb.square()
    sim=1-(2*(pool(a*b)-ma*mb)+.0009)/(va.clamp_min(0)+vb.clamp_min(0)+.0009)
    structure=(pool(wt)*sim).mean()
    diff=lab(F.avg_pool2d(z,4)*255)-lab(F.avg_pool2d(t,4)*255)
    color=(F.avg_pool2d(wt,4)*(diff[:,1:].square().sum(1,keepdim=True)+.25).sqrt()).mean()/100
    grad=0
    for weight in [1,.55,.3]:
        d=a-b
        grad=grad+weight*((d[:,:,1:]-d[:,:,:-1]).abs().mean()+(d[:,:,:,1:]-d[:,:,:,:-1]).abs().mean())
        a,b=F.avg_pool2d(a,2),F.avg_pool2d(b,2)
    return pix+.34*color+.095*structure+.105*grad


def run():
    device=setup()
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    net=load(device,False)
    samples={}
    for s in TRAIN+DEV:
        a=torch.from_numpy(np.load(CACHE/f"{s}.npy")).to(device).permute(2,0,1)[None]
        small=F.interpolate(a[:,:3].float()/127.5-1,256,mode="area")
        samples[s]=(small,a)
    coords=net.get_coord(a)
    @torch.no_grad()
    def evaluate():
        net.eval()
        vals=[]
        for s in DEV:
            small,a=samples[s]
            x=a[:,:,::3,::3].float()/255
            y=net.project(x[:,:3]*2-1,net.basenet(small),[k[:,:,::3,::3] for k in coords])
            ref=x[:,3:6]
            psnr=-10*torch.log10((y-ref).square().mean())
            diff=lab(255*y)[:,1:]-lab(255*ref)[:,1:]
            ab=diff.norm(dim=1).mean()
            vals.append(torch.stack([psnr,ab]))
        net.train()
        return torch.stack(vals).mean(0).tolist()
    net.eval()
    with torch.no_grad():
        test=a[:,:3].float()/127.5-1
        mapped=net.project(test,net.basenet(small),coords)
        delta=((net(test).clamp(-1,1)+1)*.5-mapped).abs().max().item()
        assert delta<1e-4,delta
    ps,ab=evaluate()
    print("initial",ps,ab,"projection difference",delta,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=1.2e-5,weight_decay=.0005,fused=True)
    opt.zero_grad(set_to_none=True)
    ema=[p.detach().clone() for p in net.parameters()]
    start=time.perf_counter()
    best=-1e6
    log=[[0,0,ps,ab,0]]
    loss_hist=[]
    pool=[]
    for i in range(1,STEPS+1):
        if not pool:pool=rng.permutation(TRAIN).tolist()
        s=pool.pop()
        small,a=samples[s]
        # Sparse uniform samples for the whole frame plus three full-resolution windows.
        rois=[]
        for j in range(3):
            x,y=rng.integers(0,[1600-192+1,1200-192+1])
            rois.append((slice(y,y+192),slice(x,x+192)))
        def take(v):
            return torch.cat([v[:,:,r,c] for r,c in rois],3)
        patch=take(a).float()/255
        grid=a[:,:,::6,::6].float()/255
        opt.param_groups[0]["lr"]=1.25e-5*min(i/35,1)*(.08+.92*math.cos(i*math.pi/(2*STEPS))**2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            param=net.basenet(small)
        z=net.project(patch[:,:3]*2-1,param,[take(v) for v in coords])
        full=net.project(grid[:,:3]*2-1,param,[v[:,:,::6,::6] for v in coords])
        loss=objective(z,patch[:,3:6],patch[:,6:7],patch[:,7:8])+.65*F.smooth_l1_loss(full,grid[:,3:6],beta=.04)
        loss.backward()
        if i==1:
            assert all(p.grad is not None and p.grad.is_cuda for p in net.parameters() if p.requires_grad)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema,[p.detach() for p in net.parameters()],max(.06,2/(i+1)))
        loss_hist.append(loss.item())
        if i%100==0 or i==25:
            with torch.no_grad():
                current=[p.detach().clone() for p in net.parameters()]
                for p,v in zip(net.parameters(),ema):p.copy_(v)
                ps,ab=evaluate()
                seconds=round(time.perf_counter()-start,2)
                log.append([i,float(np.mean(loss_hist[-100:])),ps,ab,seconds])
                print("MCT",log[-1],flush=True)
                score=ps-.30*ab
                if score>best:
                    best=score
                    torch.save(dict(state_dict=net.state_dict(),train=TRAIN,dev=DEV,step=i,psnr=ps,ab=ab,seed=SEED),ROOT/"mct_best.pt")
                for p,v in zip(net.parameters(),current):p.copy_(v)
            with (ROOT/"mct_log.csv").open("w",newline="") as f:
                wr=csv.writer(f)
                wr.writerow(["step","loss","dev_psnr","dev_ab","seconds"])
                wr.writerows(log)
    print("MCT peak MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)


if __name__=="__main__":
    run()
