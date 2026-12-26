"""Multiscale residual decoder conditioned on both input and restored images."""
import torch
from torch import nn
from torch.nn import functional as F
from ..rtx.losses import luminance


def mean(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)


class Residual(nn.Module):
    def __init__(self,c,dilation=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=dilation,dilation=dilation),
                               nn.SiLU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):
        return x+.25*self.net(x)


def features(rgb):
    y=luminance(rgb)
    a=mean(y,3)
    b=mean(a,7)
    c=mean(b,15)
    chroma=rgb[:,[0,2]]-rgb[:,1:2]
    return torch.cat([y/128-1,chroma/24,torch.asinh((y-a)/3),
                      torch.asinh((a-b)/6),torch.asinh((b-c)/10)],1)


class DetailUNet(nn.Module):
    """No spatial resizing of the output; pixel unshuffle retains the four subpixel phases."""
    def __init__(self):
        super().__init__()
        self.shallow=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(52,40,3,padding=1),
                                   nn.SiLU(),Residual(40),Residual(40))
        self.context=nn.Sequential(nn.Conv2d(40,64,3,2,1),nn.SiLU(),Residual(64),
                                   Residual(64,2),Residual(64),nn.Conv2d(64,80,1),nn.PixelShuffle(2))
        self.merge=nn.Sequential(nn.Conv2d(60,40,3,padding=1),nn.SiLU(),Residual(40))
        self.detail=nn.Sequential(nn.Conv2d(40,4,3,padding=1),nn.PixelShuffle(2))
        self.color=nn.Sequential(nn.Conv2d(40,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,1))
        for layer in (self.detail[0],self.color[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,haze,base,weight):
        f=torch.cat((features(haze),features(base),weight),1)
        z=self.shallow(f.contiguous(memory_format=torch.channels_last))
        z=self.merge(torch.cat((z,self.context(z)),1))
        high=self.detail(z)
        # Separate the brightness high-pass from the slowly varying color field.
        high=36*torch.tanh((high-mean(high,7))*.35)
        low=F.interpolate(self.color(z),scale_factor=2,mode="bilinear",align_corners=False)
        light,red,blue=(16*torch.tanh(mean(low,7)*.4)).chunk(3,1)
        g=light-.299*red-.114*blue
        correction=torch.cat((g+red,g,g+blue),1)+high
        return base+(.18+.82*weight)*correction
