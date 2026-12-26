"""Spatial reconstruction with explicit signed input transfer in three bands."""
import torch
from torch import nn
from torch.nn import functional as F
from .data import bands,luminance,lab
from Dehamer.rtx6.network import Residual,mean


def energy(b):
    return (mean(b.square(),7)+.7).sqrt()


class Multiband(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine=nn.Sequential(nn.Conv2d(16,24,3,padding=1),nn.SiLU(),Residual(24))
        self.mid=nn.Sequential(nn.Conv2d(24,40,4,2,1),nn.SiLU(),Residual(40))
        self.coarse=nn.Sequential(nn.Conv2d(40,64,4,2,1),nn.SiLU(),Residual(64),Residual(64,2),
                                  Residual(64),nn.Conv2d(64,128,1),nn.PixelShuffle(2))
        self.up=nn.Sequential(nn.Conv2d(72,40,3,padding=1),nn.SiLU(),Residual(40),
                              nn.Conv2d(40,80,1),nn.PixelShuffle(2))
        self.texture=nn.Sequential(nn.Conv2d(44,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,7,3,padding=1))
        self.color=nn.Sequential(nn.Conv2d(72,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,1))
        for head in [self.texture,self.color]:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self,x,y,w,detail=True,color=True):
        # Inputs are RGB in 8-bit units. The high-pass sources are named, not selected by channel index.
        a,b=bands(luminance(x)),bands(luminance(y))
        sa,sb=energy(a),energy(b)
        corr=mean(a*b,7)/(sa*sb)
        features=torch.cat((x/128-1,y/128-1,a/sa,b/sb,corr,w),1)
        local=self.fine(features.contiguous(memory_format=torch.channels_last))
        mid=self.mid(local)
        z=torch.cat((mid,self.coarse(mid)),1)
        low=self.color(z).float()
        high=self.texture(torch.cat((local,self.up(z)),1)).float()
        # Bounded chromatic residuals leave luminance unchanged except for the exposure output.
        dl,dr,db=F.interpolate(low,scale_factor=2,mode="bilinear",align_corners=False).chunk(3,1)
        dr,db=15*(dr*.6).tanh(),15*(db*.6).tanh()
        dg=29*(dl*.55).tanh()-.299*dr-.114*db
        base=y+torch.cat([dg+dr,dg,dg+db],1) if color else y
        if not detail:
            return base
        gains,transfer,extra=high.split([3,3,1],1)
        agreement=(.24+.76*((corr-.03)/.72).clamp(0,1))
        residual=(.80*gains.tanh()*b+5*agreement*transfer.tanh()*a/sa).sum(1,keepdim=True)
        raw=16*extra.tanh()+residual
        return base+(.55+.45*w)*38*((raw-mean(raw,9))/38).tanh()


def loss(pred,target,w,e):
    p,t,w,e=[a[:,:,10:-10,10:-10] for a in (pred,target,w,e)]
    m=.70+.35*w+.55*e
    fidelity=(m*((p-t).square()+1).sqrt()).mean()/32
    a,b=luminance(p),luminance(t)
    def pool(z):return F.avg_pool2d(z,7,3)
    pa,pb=pool(a),pool(b)
    va,vb=pool(a*a)-pa**2,pool(b*b)-pb**2
    ssim=1-(2*(pool(a*b)-pa*pb)+58.52)/(va.clamp_min(0)+vb.clamp_min(0)+58.52)
    structure=(pool(m)*ssim).mean()
    diff=lab(F.avg_pool2d(p,2))[:,1:]-lab(F.avg_pool2d(t,2))[:,1:]
    ab=(F.avg_pool2d(m,2)*(diff.square().sum(1,keepdim=True)+.25).sqrt()).mean()/7
    ab=ab+.3*F.avg_pool2d(diff,12).abs().mean()/7
    z,r=bands(a),bands(b)
    # Match phase and power without rewarding energy increases in flat reference regions.
    power=lambda v:F.avg_pool2d(v,8,4)
    vp,vr=power(z*z),power(r*r)
    sign=1-(2*power(z*r)+12)/(vp+vr+12)
    spectral=(power(m)*(sign+.16*((vp+18)/(vr+18)).log().abs())).mean()
    gradient=(m*((z-r).abs())).mean()/14
    total=fidelity+.60*ab+1.5*structure+.85*spectral+.55*gradient
    return total,torch.stack([fidelity,ab,structure,spectral,gradient]).detach()
