"""Depth-guided two-level wavelet refiner for frozen V11 predictions.
DGAM/DPFM adapted to the local texture branch from Zuo et al., arXiv:2601.06909.
"""
import torch
from torch import nn
from torch.nn import functional as F
from MCT11.network import Residual,directional,luminance,mean,lab

def haar(a):
    u,v,r,s=F.pixel_unshuffle(a,2).chunk(4,1)
    return (u+v+r+s)*.5,torch.cat([u-v+r-s,u+v-r-s,u-v-r+s],1)*.5

def inverse(a,b):
    h,v,d=b.chunk(3,1)
    return F.pixel_shuffle(torch.cat([a+h+v+d,a-h+v-d,a+h-v-d,a-h-v+d],1)*.5,2)

def conv(a,b):return nn.Conv2d(a,b,3,padding=1)
def pool(a):return F.avg_pool2d(a,2)

class DGAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.refine=nn.Sequential(conv(1,8),nn.ReLU(),conv(8,8),nn.ReLU(),conv(8,1))
        self.encode=nn.Sequential(conv(4,16),nn.InstanceNorm2d(16),nn.GELU(),nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(16,8,1),nn.GELU(),nn.Conv2d(8,4,1),nn.Sigmoid())
        self.mix=conv(4,32)
    def forward(self,x,d):
        z=d+.25*self.refine(d)
        rgbd=torch.cat([x,z],1)
        return self.mix(rgbd*self.encode(rgbd)),z

class DPFM(nn.Module):
    """Two heads. Each 4x4 query window attends to a 6x6 overlapping neighbourhood."""
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(32)
        self.prior=nn.Sequential(conv(1,16),nn.SiLU(),conv(16,16))
        self.x=nn.Conv2d(32,48,1)
        self.d=nn.Conv2d(16,48,1)
        self.mix=nn.Conv2d(16,32,1)
        self.ff=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,48),nn.GELU(),nn.Linear(48,32))
        self.bias=nn.Parameter(torch.zeros(2,16,36))
    def forward(self,x,d):
        n,c,h,w=x.shape
        def project(a):
            q,kv=a.split([16,32],1)
            q=q.reshape(n,2,8,h//4,4,w//4,4).permute(0,3,5,1,4,6,2).reshape(-1,2,16,8)
            kv=F.unfold(kv,6,padding=1,stride=4).reshape(n,2,2,8,36,-1).permute(1,0,5,2,4,3)
            k,v=kv.reshape(2,-1,2,36,8).unbind(0)
            return q,k,v
        q,k,v=project(self.x(self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)))
        a,b,c=project(self.d(self.prior(d)))
        def attend(query,key,value):
            return ((query@key.transpose(-1,-2))*.35355339+self.bias).softmax(-1)@value
        merged=attend(a,k,v)+attend(q,b,c)
        merged=merged.reshape(n,h//4,w//4,2,4,4,8).permute(0,3,6,1,4,2,5).reshape(n,16,h,w)
        x=x+self.mix(merged)
        return x+self.ff(x.permute(0,2,3,1)).permute(0,3,1,2)

class WaveDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(24,32),nn.SiLU(),Residual(32))
        self.channel=DGAM()
        self.hi=conv(6,32)
        self.mid=nn.Sequential(conv(38,32),nn.SiLU(),Residual(32))
        self.fuse=DPFM()
        self.low=DPFM()
        self.up=nn.Sequential(conv(32,64),nn.PixelShuffle(2))
        self.coarse=conv(32,7)
        self.fine=nn.Sequential(conv(48,32),nn.SiLU(),Residual(32),conv(32,6))
        for head in (self.coarse,self.fine[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
    def forward(self,x,y,d,w):
        # x and y in 8-bit RGB units, d = normalized relative inverse depth.
        u,v=luminance(x),luminance(y)
        lx,hx=haar(u)
        ly,hy=haar(v)
        _,mx=haar(lx)
        _,my=haar(ly)
        a,b=lx*.5,ly*.5
        raw,base=pool(x),pool(y)
        sx=(mean((a-mean(a,5)).square(),7)+.64).sqrt()
        sy=(mean((b-mean(b,5)).square(),7)+4).sqrt()
        rgb=raw/128-1
        features=torch.cat([(raw-mean(raw,3))/sx,(raw-mean(raw,7))/sx,(base-mean(base,3))/sy,
                            directional(a)/sx,directional(b)/sy,rgb,pool(w),sx.log(),sy.log(),(b-a)/128],1)
        guide,z=self.channel(rgb,pool(d)*2-1)
        fine=self.stem(features)+guide+self.hi(torch.cat([hx/sx,hy/sy],1))
        mid=self.mid(torch.cat([pool(fine),mx/pool(sx),my/pool(sy)],1))
        geom=pool(z)
        mid=self.fuse(mid,geom)
        low=self.low(pool(mid),pool(geom))
        mid=mid+F.interpolate(low,scale_factor=2,mode="bilinear",align_corners=False)
        p=self.coarse(mid).float()
        q=self.fine(torch.cat([fine,self.up(mid)],1)).float()
        # Reconstruct signed wavelet corrections. No coloured edge injection.
        def corr(coeffs,ref,k):
            gain,res=coeffs.chunk(2,1)
            return .45*gain.tanh()*ref+k*res.tanh()
        dc=6*p[:,:1].tanh()
        change=inverse(inverse(dc-mean(dc,5),corr(p[:,1:],my,10)),corr(q,hy,6))
        return y+(.50+.50*w)*20*(change/20).tanh()

def loss(p,t,y,w,e,d,balanced=False):
    a,b=luminance(p),luminance(t)
    edge=(abs(d-mean(d,7))*40).clamp(0,1)
    m=.65+.40*w+.85*e+.22*edge
    def crop(x):return x[:,:,8:-8,8:-8]
    a,b,m=crop(a),crop(b),crop(m)
    def patch(v):return F.avg_pool2d(v,7,2)
    def structure(v,z):
        vv=patch(v*v)-patch(v).square()
        zz=patch(z*z)-patch(z).square()
        sim=(2*(patch(v*z)-patch(v)*patch(z))+58.52)/(vv.relu()+zz.relu()+58.52)
        return (patch(m)*(1-sim)).mean()
    def high(v):return v-mean(mean(mean(v,3),3),3)
    r,s=high(a),high(b)
    rr,ss,rs=patch(r*r),patch(s*s),patch(r*s)
    freq=(patch(m)*(1-(2*rs+12)/(rr+ss+12))).mean()
    # Contrast target only where there is visible signal in the baseline.
    reliability=patch(high(crop(luminance(y))).square()).detach()
    power=(patch(m)*((rr+9)/(ss+9)).log().abs()*reliability/(reliability+18)).mean()
    pixel=(m*((a-b).square()+1).sqrt()).mean()/30
    hf=(m*(r-s).square()).mean()/144
    wa,ha=haar(a)
    wb,hb=haar(b)
    band=(pool(m)*(ha-hb).abs()).mean()/16+(pool(pool(m))*(haar(wa)[1]-haar(wb)[1]).abs()).mean()/48
    color=(lab(pool(crop(p)))-lab(pool(crop(t))))[:,1:]
    chroma=(pool(m)*(color.square().sum(1,keepdim=True)+.25).sqrt()).mean()/7
    struct=structure(a,b)
    total=.5*pixel+4.2*struct+.8*freq+.36*power+.28*hf+.26*band+.7*chroma
    if balanced:
        alignment=1-((m*r*s).mean()/((m*r*r).mean()*(m*s*s).mean()+.01).sqrt())
        total=.8*pixel+5*struct+.70*freq+.092*power+.54*hf+.20*band+.70*chroma+1.35*alignment
    return total,torch.stack([pixel,struct,freq,power,hf,band,chroma]).detach()
