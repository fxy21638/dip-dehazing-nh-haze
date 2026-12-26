"""Visual comparison of the complete frames, using common area resampling."""
from PIL import Image,ImageDraw
import cv2 as cv
from Dehamer.figures import font
from .compare import OUT,VALID,source,path,read,read_rows


def export():
    cv.setNumThreads(4)
    data={(r["ID"],r["Method"]):r for r in read_rows(OUT/"明细.csv") if r["Region"]=="整体"}
    canvas=Image.new("RGB",(1680,1850),"#f3f6f5")
    draw=ImageDraw.Draw(canvas)
    names=["第十一版","保纹理","第十二版","无雾参考"]
    for j,k in enumerate(names):
        draw.text((20+416*j,9),k,font=font(23,True),fill="#006958" if j==2 else "#18313e")
    for i,s in enumerate(VALID[:5]):
        for j,k in enumerate(names):
            a=read(path(s,True) if j==3 else source(s,k))
            tile=cv.resize(a,(400,300),interpolation=cv.INTER_AREA)
            x,y=20+416*j,53+358*i
            canvas.paste(Image.fromarray(cv.cvtColor(tile,cv.COLOR_BGR2RGB)),(x,y))
            if j<3:
                r=data[s,k]
                message=f"{s}   色度误差 {float(r['Chroma_ab']):.3f}    ΔE76 {float(r['DeltaE76']):.3f}"
            else:
                message=f"{s}   整图同尺度显示"
            draw.text((x,y+306),message,font=font(18),fill="#18313e")
    canvas.save(OUT/"原验证集整图颜色.png")


if __name__=="__main__":
    export()
