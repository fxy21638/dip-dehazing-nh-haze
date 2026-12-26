"""Common whole-image protocol for NH-HAZE 51-55. GitHub data imported as reported, never imputed."""
import csv
from pathlib import Path
from statistics import mean
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter,sobel,binary_dilation

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"结果"
DATA=ROOT.parent.parent/"任务3-图像去雾"
V9=ROOT.parent/"Dehamer"/"rtx9"/"结果"
KEYS=["psnr","ssim","de00_mean","rhi","halo_area","gms"]
NAMES=["第九版","九版融合","官方MCT","微调MCT","第十版"]


def read(p):
    return np.asarray(Image.open(p).convert("RGB"),np.float32)/255


def write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def y(a):
    return .299*a[:,:,0]+.587*a[:,:,1]+.114*a[:,:,2]


def std(a):
    return np.sqrt(np.maximum(uniform_filter(a*a,15)-uniform_filter(a,15)**2,0))


def grad(a):
    return np.hypot(sobel(a,0),sobel(a,1))


def metrics(x,g,j):
    from skimage.metrics import structural_similarity
    from skimage.color import rgb2lab,deltaE_ciede2000
    assert g.shape==x.shape==j.shape==(1200,1600,3)
    p=10*np.log10(1/float(np.mean((j-g)**2)))
    s=structural_similarity(g,j,data_range=1.,channel_axis=-1)
    de=np.mean([deltaE_ciede2000(rgb2lab(g[r:r+120].astype(float)),rgb2lab(j[r:r+120].astype(float))).mean() for r in range(0,1200,120)])
    a,b=y(g),y(j)
    u,v=std(a),std(b)
    m=(abs(y(x)-a)>.1)&(u>.04)
    rhi=(np.maximum(0,1-v[m]/u[m])+.5*np.maximum(0,b[m]-a[m])).mean()
    h,z=grad(a),grad(b)
    gms=((2*h*z+.0025)/(h*h+z*z+.0025)).mean()
    edge=binary_dilation(h>=np.percentile(h,90),iterations=4)
    sat=(j.max(axis=2)-j.min(axis=2))/(j.max(axis=2)+1e-6)
    halo=((b[edge]-a[edge]-.02>.02)&(sat[edge]<.25)).mean()
    return dict(zip(KEYS,[p,s,de,rhi,halo,gms]))


def main():
    rows=[]
    for ep in (13,29):
        with (ROOT/f"github_ep{ep}.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append(dict(Method=f"GitHub ep{ep}",ID=r["id"],Source="仓库报告",**{k:float(r[k]) for k in KEYS}))
    for name in NAMES:
        for i in range(51,56):
            pred=(V9 if name in NAMES[:2] else OUT)/name/f"N{i}.png"
            score=metrics(read(DATA/f"{i}_hazy.png"),read(DATA/f"{i}_GT.png"),read(pred))
            rows.append(dict(Method=name,ID=str(i),Source="本地实测",**score))
        print(name,flush=True)
    summary=[]
    for name in NAMES+["GitHub ep13","GitHub ep29"]:
        items=[r for r in rows if r["Method"]==name]
        assert [r["ID"] for r in items]==list(map(str,range(51,56)))
        avg={k:mean(float(r[k]) for r in items) for k in KEYS}
        print(name,*[round(v,6) for v in avg.values()],flush=True)
        summary.append(dict(Method=name,Source=items[0]["Source"],**avg))
    write(OUT/"同口径明细.csv",rows)
    write(OUT/"同口径汇总.csv",summary)


if __name__=="__main__":
    main()
