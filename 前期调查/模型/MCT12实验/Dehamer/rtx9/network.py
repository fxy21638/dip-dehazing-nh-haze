"""Small spatial residual decoder with separate frequency and opponent-color paths."""
import torch
from torch import nn
from torch.nn import functional as F
from ..rtx.losses import luminance
from ..rtx6.network import Residual,mean


def bands(y):
    a=mean(y,3)
    b=mean(a,5)
    c=mean(b,11)
    return torch.cat([y-a,a-b,b-c],1)


def uv(a):
    return a[:,[0,2]]-a[:,1:2]


def neighbors(a):
    return F.avg_pool2d(a,4,4)


def expand(t,y):
    return F.interpolate(t,size=y.shape[-2:],mode="bilinear",align_corners=False)


def signals(a):
    y=luminance(a)
    b=bands(y)
    return y,b,(neighbors(b.square())+.5).sqrt()


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Conv2d(18,32,3,padding=1),nn.SiLU(),Residual(32),Residual(32,2))
        self.frequency=nn.Sequential(nn.Conv2d(32,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,7,1))
        self.chroma=nn.Sequential(nn.Conv2d(38,32,1),nn.SiLU(),Residual(32),nn.Conv2d(32,5,1))
        for m in (self.frequency[-1],self.chroma[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self,x,y,w,ctx):
        a,fx,ax=signals(x)
        b,fy,ay=signals(y)
        corr=neighbors(fx*fy)/(ax*ay)
        inp=torch.cat([neighbors(a)/128-1,neighbors(b)/128-1,neighbors(uv(x))/24,
                       neighbors(uv(y))/24,neighbors(w),ax.log(),ay.log(),corr,
                       neighbors(a-b)/96,neighbors((a-b).abs())/96],1)
        z=self.embed(inp.contiguous(memory_format=torch.channels_last))
        # Three learnable signed detail gains and three input-guided transfers.
        f=self.frequency(z)
        gains,transfer,gate=f.split([3,3,1],1)
        agree=((corr-.12)/.70).clamp(0,1)
        gain=.65*gains.tanh()
        guided=1.5*transfer.tanh()*agree
        corr_y=(fy*expand(gain,b)+fx*expand(guided,b)).sum(1,keepdim=True)
        detail=22*torch.tanh(corr_y/22)*expand(.25+.75*gate.sigmoid(),b)
        # Scene color conditioning uses only input estimates of airlight and dark-quartile color.
        clear,sky=ctx[:,:,None,None].chunk(2,1)
        vector=torch.cat([luminance(clear)/128-1,uv(clear)/28,luminance(sky)/128-1,uv(sky)/28],1)
        cond=vector.expand(-1,-1,*z.shape[2:])
        field=self.chroma(torch.cat((z,cond),1))
        exposure,offset,scale=expand(mean(field,3),b).split([1,2,2],1)
        shift=10*offset.tanh()+.42*scale.tanh()*mean(uv(y),5).clamp(-40,40)
        dr,db=shift.chunk(2,1)
        dg=-.299*dr-.114*db
        color=torch.cat([dg+dr,dg,dg+db],1)
        light=8*exposure.tanh()
        return (.20+.80*w)*detail,(.55+.45*w)*(color+light)
