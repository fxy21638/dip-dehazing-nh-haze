"""Original V9 masked protocol on the same saved PNGs. No region results for unavailable images."""
import cv2 as cv
from statistics import mean
import numpy as np
from .data import ROOT,OUT,path,read,save,VALID,extreme,dense_region
from Dehamer.rtx9.compare import OUT as V9,read_rows,write,KEYS,REGIONS,diagnostic
from Dehamer.refine.quality import reference,evaluate

METHODS=["第九版","官方MCT","微调MCT","第十版","九版融合"]


def source(s,name):
    return (V9 if name in ["第九版","九版融合"] else OUT)/name/(s+".png")


def compare():
    cv.setNumThreads(3)
    rows=[]
    details=[]
    old=read_rows(V9/"明细.csv")
    for s in VALID:
        x=read(path(s))
        e,d=extreme(x),dense_region(x)
        mask=e.astype(np.uint8)
        assert np.array_equal(mask*255,read(V9/"极浓雾掩膜"/(s+".png"))[:,:,0])
        save(OUT/"极浓雾掩膜"/(s+".png"),mask*255)
        ref=reference(read(path(s,True)))
        for name in METHODS:
            a=read(source(s,name))
            if name in ("第九版","九版融合"):
                rows.extend(r for r in old if r["ID"]==s and r["Method"]==name)
            else:
                stats=dict(evaluate(a,ref,d))
                stats["极浓雾区"]=dict(evaluate(a,ref,e))["浓雾区"]
                for k,n in zip(REGIONS,[e.sum(),d.sum(),e.size]):
                    rows.append(dict(ID=s,Method=name,Region=k,Pixels=int(n),**{j:stats[k][j] for j in KEYS}))
            details.append(dict(ID=s,Method=name,**diagnostic(a,ref,mask)))
        print(s,flush=True)
    summary=[]
    for code in "ND":
        for region in REGIONS:
            for name in METHODS:
                rr=[r for r in rows if r["ID"][0]==code and r["Method"]==name and r["Region"]==region]
                assert len(rr)==5
                avg={k:mean(float(r[k]) for r in rr) for k in KEYS}
                summary.append(dict(Dataset=code,Region=region,Method=name,**avg))
                if region=="极浓雾区" or region=="整体" and code=="N":
                    print(code,region,name,*[round(v,5) for v in avg.values()])
    write(OUT/"明细.csv",rows)
    write(OUT/"汇总.csv",summary)
    write(OUT/"偏色与纹理.csv",details)


if __name__=="__main__":
    compare()
