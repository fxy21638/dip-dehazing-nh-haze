"""All losses run in float32; inputs are RGB in [0,255]."""
import torch
from torch.nn import functional as F


def lab(rgb):
    # sRGB to D65 CIELAB; lower bounds protect both branches of torch.where.
    x=(rgb/255).clamp(0,1)
    x=torch.where(x>.04045,((x+.055)/1.055).pow(2.4),x/12.92)
    mat=x.new_tensor([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],
                      [.0193339,.1191920,.9503041]])
    mat=mat/x.new_tensor([.95047,1.,1.08883])[:,None]
    xyz=F.conv2d(x,mat[:,:,None,None])
    f=torch.where(xyz>.00885645,xyz.clamp_min(.00885645).pow(1/3),7.787037*xyz+16/116)
    a,b,c=f.chunk(3,1)
    return torch.cat((116*b-16,500*(a-b),200*(b-c)),1)


def luminance(x):
    return .299*x[:,:1]+.587*x[:,1:2]+.114*x[:,2:3]


def gradients(y):
    k=y.new_tensor([[-1.,0,1],[-2,0,2],[-1,0,1]])/8
    g=F.conv2d(y,torch.stack((k,k.T))[:,None])
    return (g.square().sum(1,keepdim=True)+.01).sqrt()


def texture(y,t,w):
    def pool(x):
        return F.avg_pool2d(x,9,3)
    my,mt=pool(y),pool(t)
    vy=(pool(y*y)-my.square()).clamp_min(0)
    vt=(pool(t*t)-mt.square()).clamp_min(0)
    cov=pool(y*t)-my*mt
    structure=1-(2*cov+58.52)/(vy+vt+58.52)
    energy=((vy+24)/(vt+24)).log().abs()
    gy,gt=gradients(y),gradients(t)
    gms=(gy-gt).square()/(gy.square()+gt.square()+25)
    err=y-t
    high=err-F.avg_pool2d(err,5,1,2,count_include_pad=False)
    return ((pool(w)*(structure+.075*energy)).mean()+
            .55*(w[:,:,1:-1,1:-1]*gms).mean()+.018*(w*high.abs()).mean())


def objective(pred,target,weight,delta):
    pred,target,weight,delta=[x[:,:,16:-16,16:-16] for x in (pred,target,weight,delta)]
    w=.4+1.6*weight
    pixel=(w*((pred-target).square()+1).sqrt()).mean()/32
    dl=lab(pred)-lab(target)
    ab=(dl[:,1:].square().sum(1,keepdim=True)+.25).sqrt()
    chroma=(w*ab).mean()/7+.4*F.avg_pool2d(w*dl[:,1:],12).abs().mean()/6
    y,t=luminance(pred),luminance(target)
    detail=texture(y,t,w)+.55*texture(*[F.avg_pool2d(x,2) for x in (y,t,w)])
    # Keep residuals small on clean areas and avoid drifting exposure or broad hue changes.
    low=F.avg_pool2d(delta,12).abs().mean()
    keep=(((1-.6*weight)*delta).square()).mean()
    penalty=.024*low+.006*keep
    total=pixel+1.3*chroma+4*detail+penalty
    return total,torch.stack([pixel,chroma,detail,penalty]).detach()
