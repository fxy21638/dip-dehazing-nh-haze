"""Joint fine-tuning of a warm-started multiband model and a directional RGB detail decoder."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from MCT10.network import Multiband,Residual,mean,luminance,lab

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"结果"


def directional(y):
    # Opposite samples on each axis: recover both polarities without a spatial shift.
    q=F.pad(y,(1,1,1,1),mode="replicate")
    return torch.cat([y-.5*(q[:,:,1:-1,:-2]+q[:,:,1:-1,2:]),
                      y-.5*(q[:,:,:-2,1:-1]+q[:,:,2:,1:-1]),
                      y-.5*(q[:,:,:-2,:-2]+q[:,:,2:,2:]),
                      y-.5*(q[:,:,:-2,2:]+q[:,:,2:,:-2])],1)


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Multiband()
        self.stem=nn.Sequential(nn.Conv2d(24,32,3,padding=1),nn.SiLU(),Residual(32))
        self.context=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(128,64,1),nn.SiLU(),
                                   Residual(64),Residual(64,2),Residual(64,3),Residual(64),
                                   nn.Conv2d(64,96,1),nn.PixelShuffle(2))
        self.decode=nn.Sequential(nn.Conv2d(56,32,3,padding=1),nn.SiLU(),Residual(32),
                                  nn.Conv2d(32,8,3,padding=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,x,y,w):
        z=self.base(x,y,w)
        a,b=luminance(x),luminance(z)
        dx,dz=directional(a),directional(b)
        fine=x-mean(x,3)
        mid=x-mean(x,7)
        power=mean((a-mean(a,5)).square(),7).add(.64).sqrt()
        scale=mean((b-mean(b,5)).square(),7).add(4).sqrt()
        features=torch.cat([fine/power,mid/power,(z-mean(z,3))/scale,dx/power,dz/scale,
                            x/128-1,w,power.log(),scale.log(),(b-luminance(y))/16],1)
        f=self.stem(features.contiguous(memory_format=torch.channels_last))
        heads=self.decode(torch.cat([f,self.context(f)],1)).float()
        gain,detail,gate,ab=heads.split([4,1,1,2],1)
        # Local correction has zero DC on constant inputs. No global shift from the new decoder.
        d=(gain.tanh()*dz).sum(1,keepdim=True)*.38+15*detail.tanh()
        d=d*(.5+gate.sigmoid())
        dr,db=(6*ab.tanh()).chunk(2,1)
        green=-.299*dr-.114*db
        rgb=d+torch.cat((green+dr,green,green+db),1)
        return z+rgb-mean(rgb,7)


def objective(pred,gt,w,e):
    p,t,w,e=[v[:,:,12:-12,12:-12] for v in (pred,gt,w,e)]
    m=.70+.30*w+.85*e
    err=p-t
    fidelity=(m*((err.square()+1).sqrt()/36+.16*(err/24).square())).mean()
    def pool(x):return F.avg_pool2d(x,7,2)
    # RGB local covariance, including chromatic edges.
    u,v=pool(p),pool(t)
    contrast=1-(2*(pool(p*t)-u*v)+58.52)/((pool(p*p)-u*u).relu()+(pool(t*t)-v*v).relu()+58.52)
    ss=(pool(m)*contrast).mean()
    color=(lab(F.avg_pool2d(p,2))-lab(F.avg_pool2d(t,2)))[:,1:]
    chroma=(F.avg_pool2d(m,2)*(color.square().sum(1,keepdim=True)+.25).sqrt()).mean()/8
    chroma=chroma+.035*F.avg_pool2d(color,10).abs().mean()
    a,b=luminance(p),luminance(t)
    def high(y):
        return y-mean(mean(mean(y,3),3),3)
    h,r=high(a),high(b)
    # Penalize large high-frequency errors while retaining local phase in low-contrast areas.
    hfe=(m*(h-r).square()).mean()/170
    hp,rp=pool(h*h),pool(r*r)
    phase=(pool(m)*(1-(2*pool(h*r)+16)/(hp+rp+16))).mean()
    delta=directional(a-b)
    edges=(m*(delta.square()+1).sqrt()).mean()/15
    total=.85*fidelity+.72*chroma+3.8*ss+.50*hfe+.62*phase+.30*edges
    return total,torch.stack([fidelity,chroma,ss,hfe,phase,edges]).detach()
