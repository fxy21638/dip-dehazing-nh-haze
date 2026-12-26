"""Select a single MCT inference configuration using the nine development frames only."""
import csv,json
import torch
from torch.nn import functional as F
from MCT10.data import DEV,setup,load,lab,read,path,tensor
from .network import ROOT

SETS={
    "native":[(256,False)],
    "mirror":[(256,False),(256,True)],
    "multiscale":[(s,f) for s in (224,256,288) for f in (False,True)],
    "large":[(s,f) for s in (256,288,320) for f in (False,True)],
    "wide":[(s,f) for s in (192,224,256,288,320) for f in (False,True)]
}


def predictions(net,x,views):
    for side,flip in views:
        small=F.interpolate(x,(side,side),mode="area")
        curves=net.basenet(small.flip(3) if flip else small)
        yield net.mapping(x,curves.flip(3) if flip else curves)


def mapping(net,x,config):
    terms=SETS[config]
    avg=sum(predictions(net,x*2-1,terms))/len(terms)
    return (avg*127.5+127.5).round().clamp(0,255)


@torch.inference_mode()
def select():
    device=setup()
    net=load(device)
    rows=[]
    for s in DEV:
        x=tensor(read(path(s)),device)
        t=tensor(read(path(s,True)),device)[:,:,::3,::3]*255
        ct=lab(t)
        cache={k:v[:,:,::3,::3].contiguous() for k,v in zip(SETS["wide"],predictions(net,x*2-1,SETS["wide"]))}
        for name,views in SETS.items():
            out=((sum(cache[k] for k in views)/len(views)+1)*127.5).round().clamp(0,255)
            ps=10*torch.log10(255**2/(out-t).square().mean())
            ab=(lab(out)-ct)[:,1:].norm(dim=1).mean()
            rows.append([s,name,ps.item(),ab.item(),(ps-.65*ab).item()])
        print(s,flush=True)
    scores={name:sum(r[-1] for r in rows if r[1]==name)/len(DEV) for name in SETS}
    selected=max(scores,key=scores.get)
    print(scores,selected,flush=True)
    with (ROOT/"mapping.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scene","view","psnr","ab","score"])
        w.writerows(rows)
    (ROOT/"mapping.json").write_text(json.dumps(dict(config=selected,scores=scores,dev=DEV),indent=2))


if __name__=="__main__":select()
