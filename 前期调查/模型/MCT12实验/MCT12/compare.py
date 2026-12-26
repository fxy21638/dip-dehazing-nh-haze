"""Mask protocol from V10. Use the identical input-only mask for each method."""
from statistics import mean
import cv2 as cv
import numpy as np
from MCT10.data import OUT as PREV,VALID,read,path,extreme,dense_region
from MCT10.compare import read_rows,write,KEYS,REGIONS,diagnostic
from Dehamer.refine.quality import reference,evaluate
from .depth import ROOT,OUT
from MCT11.network import OUT as ELEVEN

METHODS=["第十一版","保纹理","固定深度","第十二版","十二版增强"]


def source(s,name):
    if name in METHODS[:2]:return ELEVEN/name/f"{s}.png"
    return OUT/name/f"{s}.png"


def compare():
    cv.setNumThreads(4)
    rows,diagnostics=[],[]
    prev={(r["ID"],r["Method"],r["Region"]):r for r in read_rows(ELEVEN/"明细.csv")}
    for s in VALID:
        x=read(path(s))
        e,d=extreme(x),dense_region(x)
        mask=e.astype(np.uint8)
        assert np.array_equal(255*mask,read(PREV/"极浓雾掩膜"/f"{s}.png")[:,:,0])
        ref=reference(read(path(s,True)))
        for name in METHODS:
            a=read(source(s,name))
            assert a.shape==ref[0].shape==(1200,1600,3)
            if name in METHODS[:2]:
                rows.extend(prev[s,name,k] for k in REGIONS)
            else:
                stats=dict(evaluate(a,ref,d))
                stats["极浓雾区"]=dict(evaluate(a,ref,e))["浓雾区"]
                for k,n in zip(REGIONS,[e.sum(),d.sum(),d.size]):
                    rows.append(dict(ID=s,Method=name,Region=k,Pixels=int(n),**{j:stats[k][j] for j in KEYS}))
            diagnostics.append(dict(ID=s,Method=name,**diagnostic(a,ref,mask)))
        print(s,flush=True)
    summary=[]
    for code in "ND":
        for region in REGIONS:
            for name in METHODS:
                rr=[r for r in rows if r["ID"][0]==code and r["Region"]==region and r["Method"]==name]
                assert len(rr)==5
                avg={k:mean(float(r[k]) for r in rr) for k in KEYS}
                summary.append(dict(Dataset=code,Region=region,Method=name,**avg))
                if region=="极浓雾区":print(code,name,*[round(v,5) for v in avg.values()])
    write(OUT/"明细.csv",rows)
    write(OUT/"汇总.csv",summary)
    write(OUT/"偏色与纹理.csv",diagnostics)
    write(OUT/"图52和55.csv",[r for r in rows if r["ID"] in ("N52","N55") and r["Region"]=="极浓雾区"])


if __name__=="__main__":compare()
