"""All 60 full-resolution scenes. Split names refer to MCT10--12 only."""
import csv,json,time,math
from pathlib import Path
import cv2 as cv
import torch
from torch.nn import functional as F
import numpy as np
from MCT10.data import TRAIN,DEV,VALID,NH,read,path,extreme,dense_region
from Dehamer.refine.quality import gray,gauss,smooth,lab
ROOT=Path(__file__).resolve().parent
TOP=ROOT.parents[1]
IDS=NH+VALID[5:]
METHODS=['有雾输入','第九版','第十版','第十一版','保纹理','第十二版','十二版增强']
GROUPS=['原验证集','Dense-Haze','开发集','近似视角','训练集']
def group(s):
    return GROUPS[0 if s in VALID[:5] else 1 if s.startswith('D') else 2 if s in DEV else 4 if s in TRAIN else 3]
def source(s,k):
    if k=='有雾输入':return path(s)
    if k=='无雾参考':return path(s,True)
    folder=['','Dehamer/rtx9','MCT10','MCT11','MCT11','MCT12','MCT12'][METHODS.index(k)]
    return TOP/folder/'结果'/k/(s+'.png')
def write(p,rows):
    with (ROOT/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def lab64(x):
    t=(x/255).double()
    t=torch.where(t>.04045,((t+.055)/1.055)**2.4,t/12.92)
    M=t.new_tensor([[.412453,.357580,.180423],[.212671,.715160,.072169],[.019334,.119193,.950227]])
    xyz=(M@t.flatten(1))/t.new_tensor([.95047,1.,1.08883])[:,None]
    a,b,c=torch.where(xyz>.008856,xyz.pow(1/3),7.787*xyz+16/116)
    return (116*b-16,500*(a-b),200*(b-c))

def de00(t,z):
    L,a,b=t
    l,u,v=z
    rad=math.pi/180
    def frac(c):
        q=(c/25)**7
        return (q/(1+q)).sqrt()
    g=1.5-.5*frac((torch.hypot(a,b)+torch.hypot(u,v))*.5)
    c1,c2=torch.hypot(g*a,b),torch.hypot(g*u,v)
    h1=torch.atan2(b,g*a)%(2*math.pi)
    h2=torch.atan2(v,g*u)%(2*math.pi)
    dh=h2-h1
    h=(h2+h1)*.5
    h=torch.where(dh.abs()>math.pi,(h+math.pi)%(2*math.pi),h)
    h=torch.where(c1*c2==0,h1+h2,h)
    dh=torch.where(dh>math.pi,dh-2*math.pi,torch.where(dh< -math.pi,dh+2*math.pi,dh))
    c=(c1+c2)/2
    t=1-.17*(h-30*rad).cos()+.24*(2*h).cos()+.32*(3*h+6*rad).cos()-.20*(4*h-63*rad).cos()
    y=((l+L)/2-50)**2
    dl=(l-L)/(1+.015*y/(20+y).sqrt())
    dc=(c2-c1)/(1+.045*c)
    dp=2*(c1*c2).sqrt()*(dh/2).sin()/(1+.015*c*t)
    rot=-2*frac(c)*torch.sin(60*rad*torch.exp(-((h/rad-275)/25)**2))
    return (dl**2+dc**2+dp**2+rot*dc*dp).clamp_min(0).sqrt().mean()

def tensor(im,device):return torch.as_tensor(im,device=device).permute(2,0,1).flip(0).contiguous().float()
def pool(x):return F.avg_pool2d(x,7,1)
def score(s,device):
    im=read(path(s))
    gt=read(path(s,True))
    assert im.shape==gt.shape==(1200,1600,3)
    ex=extreme(im).astype('uint8')
    dense=dense_region(im).astype('uint8')
    assert not np.any(ex & (1-dense))
    t=tensor(gt,device)
    u=pool(t)
    vt=pool(t*t)-u*u
    ref=lab64(t)
    lum=gray(gt)
    hi=lum-smooth(lum,1.5)
    m=gauss(lum)
    vv=gauss(lum*lum)-m*m
    lt=lab(gt)
    out=[]
    for name in METHODS:
        a=im if name==METHODS[0] else read(source(s,name))
        assert a.shape==gt.shape
        j=tensor(a,device)
        v=pool(j)
        c=48/49
        sim=(2*u*v+6.5025)/(u*u+v*v+6.5025)*(2*(pool(j*t)-u*v)+58.5225*c)/(vt+pool(j*j)-v*v+58.5225*c)
        g=torch.stack((10*torch.log10(255**2/(j-t).square().mean()),sim.mean(),de00(ref,lab64(j))))
        y=gray(a)
        n=gauss(y)
        sm=(2*m*n+6.5025)*(2*(gauss(lum*y)-m*n)+58.5225)/((m*m+n*n+6.5025)*(vv+gauss(y*y)-n*n+58.5225))
        hp=y-smooth(y,1.5)
        dl,da,db=cv.split(lab(a)-lt)
        ab=cv.magnitude(da,db)
        err=(hi-hp)**2
        pp=hp*hp
        tt=hi*hi
        hpgt=hp*hi
        ps,ss,de=g.tolist()
        r=dict(ID=s,Group=group(s),Method=name,PSNR=ps,RGB_SSIM=ss,DE00=de,Chroma=float(ab.mean()),HF_RMSE=math.sqrt(float(err.mean())),Bias_a=float(da.mean()),Bias_b=float(db.mean()))
        for key,mask in [('Dense',dense),('Extreme',ex)]:
            count=int(mask.sum())
            r[key+'_pixels']=count
            def avg(a):return cv.mean(a,mask)[0]
            vals=dict(SSIM=None,Chroma=None,HF_RMSE=None,HF_cos=None,HF_ratio=None)
            if count:
                p,q=avg(pp),avg(tt)
                vals.update(SSIM=cv.mean(sm[5:-5,5:-5],mask[5:-5,5:-5])[0] if mask[5:-5,5:-5].any() else None,Chroma=avg(ab),HF_RMSE=math.sqrt(avg(err)),HF_cos=avg(hpgt)/math.sqrt(max(p*q,1e-12)),HF_ratio=math.sqrt(p/max(q,1e-12)))
            r.update({key+'_'+k:v for k,v in vals.items()})
        out.append(r)
    return out

@torch.inference_mode()
def run():
    cv.setNumThreads(3)
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(torch.cuda.get_device_name() if device=='cuda' else 'cpu',flush=True)
    start=time.perf_counter()
    cache=ROOT/'records'
    cache.mkdir(exist_ok=True)
    order=VALID+DEV+[s for s in NH if group(s)==GROUPS[3]]+TRAIN
    for i,s in enumerate(order):
        dest=cache/(s+'.json')
        if not dest.exists() or dest.stat().st_mtime<max(source(s,k).stat().st_mtime for k in METHODS+['无雾参考']):
            rows=score(s,device)
            dest.write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False),encoding='utf8')
        print(i+1,s,round(time.perf_counter()-start,2),flush=True)
    write('逐图完整指标.csv',[r for s in IDS for r in json.loads((cache/(s+'.json')).read_text(encoding='utf8'))])
if __name__=='__main__':run()
