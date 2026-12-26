"""Independent cross-checks on the exported files, training split and frozen comparison."""
from statistics import mean
import json
import cv2 as cv
import numpy as np
import torch
from MCT10.data import VALID,NH,TRAIN,DEV,setup,read,path,extreme,dense_region
from MCT10.benchmark import KEYS as WHOLE
from .network import WaveDepth,haar,inverse
from .depth import ROOT,OUT,CACHE
from MCT11.network import ROOT as OLD
from .compare import source,read_rows,METHODS,KEYS,REGIONS


def means(rows,group,keys):
    assert len(group)==5
    for key in keys:
        assert abs(float(rows[key])-mean(float(r[key]) for r in group))<1e-6


def check():
    setup(True)
    tag=(ROOT/"active.txt").read_text().strip()
    assert tag=="gpu"
    info=json.loads((ROOT/"gpu.json").read_text())
    log=read_rows(ROOT/"gpu_loss.csv")
    assert len(log)==info["step"]==3024 and set(info["seen"])==set(TRAIN)
    assert set(info["seen"].values())=={504}
    assert all(i==int(r["step"]) for i,r in enumerate(log,1))
    assert np.isfinite([[float(v) for v in r.values()] for r in log]).all()
    ck=torch.load(ROOT/"gpu.pt",map_location="cpu",weights_only=True)
    init=torch.load(ROOT/"balanced.pt",map_location="cpu",weights_only=True)
    assert ck["train"]==TRAIN and ck["dev"]==DEV and not set(VALID)&set(TRAIN+DEV)
    assert info["selected"]==ck["step"]==int(max(read_rows(ROOT/"gpu_dev.csv")[1:],key=lambda r:float(r["score"]))["step"])
    assert ck["base"]==init["base"]==5700 and info["parent"]=="balanced" and info["resume"]
    assert "4060" in ck["device"] and ck["device"]==info["device"] and info["peak_MiB"]>0
    model=WaveDepth()
    model.load_state_dict(ck["net"])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    changed=[k for k,v in ck["net"].items() if not torch.equal(v,init["net"][k])]
    assert all(any(k.startswith(prefix+".") for k in changed) for prefix in ("channel","fuse","low","coarse","fine","stem"))
    t=torch.rand(4,1,96,96)*255
    assert (inverse(*haar(t))-t).abs().max()<.0001
    print("GPU checkpoint",ck["step"],len(changed),"updated tensors. Haar reconstruction OK",flush=True)
    rows=read_rows(OUT/"明细.csv")
    idx={(r["ID"],r["Method"],r["Region"]):r for r in rows}
    assert len(idx)==len(rows)==150
    for s in VALID:
        x=read(path(s))
        gt=read(path(s,True))
        masks=[extreme(x).astype(np.uint8),dense_region(x).astype(np.uint8),None]
        for name in METHODS:
            a=read(source(s,name))
            for region,mask in zip(REGIONS,masks):
                n=cv.countNonZero(mask) if mask is not None else 1920000
                ps=10*np.log10(n*3*255**2/cv.norm(a,gt,cv.NORM_L2SQR,mask=mask))
                row=idx[s,name,region]
                assert int(row["Pixels"])==n and abs(ps-float(row["PSNR_dB"]))<1e-5
    for r in read_rows(OUT/"汇总.csv"):
        means(r,[idx[s,r["Method"],r["Region"]] for s in VALID if s.startswith(r["Dataset"])],KEYS)
    assert read_rows(OUT/"图52和55.csv")==[r for r in rows if r["ID"] in ("N52","N55") and r["Region"]=="极浓雾区"]
    print("150 masked and whole measurements OK",flush=True)
    common=read_rows(OUT/"同口径明细.csv")
    assert len(common)==35
    old={(r["Method"],r["ID"]):r for r in read_rows(OLD/"结果"/"同口径明细.csv")}
    for r in common:
        if r["Source"]=="本地实测":
            assert abs(float(idx["N"+r["ID"],r["Method"],"整体"]["PSNR_dB"])-float(r["psnr"]))<1e-4
        k=r["Method"],r["ID"]
        if k in old:assert all(abs(float(r[j])-float(old[k][j]))<1e-5 for j in WHOLE)
    for r in read_rows(OUT/"同口径汇总.csv"):
        means(r,[v for v in common if v["Method"]==r["Method"]],WHOLE)
    print("35 common rows OK",flush=True)
    for s in NH+VALID[5:]:
        for name in ("第十二版","十二版增强"):
            assert source(s,name).stat().st_mtime_ns>=(ROOT/"active.txt").stat().st_mtime_ns
            a=read(source(s,name))
            assert a.shape==(1200,1600,3) and a.std()>1
    print("120 full resolution exports OK",flush=True)


if __name__=="__main__":check()
