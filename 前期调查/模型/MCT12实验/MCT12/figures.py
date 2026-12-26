"""Offline comparison page and native-pixel crops. The ROIs depend only on input haze."""
from pathlib import Path
import json,os
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
from Dehamer.figures import font
from .depth import ROOT,OUT
from MCT10.data import OUT as PREV,VALID,read,path,extreme
from Dehamer.refine.quality import gray,smooth
from .compare import source,read_rows,KEYS


def rel(p):
    assert p.is_file(),p
    return Path(os.path.relpath(p,ROOT)).as_posix()


def crop(s):
    im=read(path(s))
    m=extreme(im).astype(np.float32)
    y=gray(im)
    evidence=np.minimum(abs(y-smooth(y,2)),4)
    score=cv.boxFilter(m*(1+.9*evidence),-1,(420,240),normalize=False)
    y,x=np.unravel_index(score[120:1081,210:1391].argmax(),(961,1181))
    return int(x),int(y)


def export():
    cv.setNumThreads(4)
    scenes,avg={},{"N":{},"D":{}}
    metrics=read_rows(OUT/"明细.csv")
    methods=list(dict.fromkeys(r["Method"] for r in metrics))
    for s in VALID:
        mapping={k:rel(source(s,k)) for k in methods}
        mapping.update(相对深度=rel(OUT/"深度图"/(s+".png")),有雾输入=rel(path(s)),无雾参考=rel(path(s,True)),极浓雾掩膜=rel(PREV/"极浓雾掩膜"/(s+".png")))
        scenes[s]=dict(crop=crop(s),paths=mapping,scores={})
    for r in metrics+read_rows(OUT/"汇总.csv"):
        g=scenes[r["ID"]]["scores"] if "ID" in r else avg[r["Dataset"]]
        g.setdefault(r["Region"],{})[r["Method"]]=[float(r[k]) for k in KEYS]
        if "ID" in r and r["Region"]=="极浓雾区":
            scenes[r["ID"]]["coverage"]=int(r["Pixels"])/19200
    payload=dict(scenes=scenes,averages=avg,common=read_rows(OUT/"同口径汇总.csv"),individual=read_rows(OUT/"同口径明细.csv"))
    (OUT/"viewer.js").write_text("const report="+json.dumps(payload,ensure_ascii=False)+";",encoding="utf8")
    for code,title in [("N","原验证集"),("D","Dense-Haze")]:
        board=Image.new("RGB",(2176,1650),"#f3f6f5")
        draw=ImageDraw.Draw(board)
        names=methods[:4]+["无雾参考"]
        for j,k in enumerate(names):
            draw.text((16+432*j,10),k,font=font(25,True),fill="#006958" if j==3 else "#18313e")
        for i,s in enumerate(k for k in VALID if k[0]==code):
            r=scenes[s]
            x,y=r["crop"]
            top=58+316*i
            draw.text((16,top),f"{s}   ·   {title}   ·   局部原尺寸 420 × 240   ·   左上角 ({x}, {y})   ·   整图极浓雾覆盖率 {r['coverage']:.2f}%",font=font(19,True),fill="#18313e")
            for j,name in enumerate(names):
                a=read(ROOT/r["paths"][name])[y:y+240,x:x+420]
                left=16+432*j
                board.paste(Image.fromarray(cv.cvtColor(a,cv.COLOR_BGR2RGB)),(left,top+32))
                text="指标覆盖本图全部极浓雾区域"
                if j<4:
                    t=r["scores"]["极浓雾区"][name]
                    text=f"SSIM {t[0]:.4f}    色度误差 {t[2]:.2f}    高频误差 {t[7]:.2f}"
                draw.text((left,top+276),text,font=font(17),fill="#006958" if j==3 else "#18313e")
        board.save(OUT/f"{title}局部对照.png")


if __name__=="__main__":
    export()
