"""Compare identical native crops and high-pass images at a fixed gain."""
from PIL import Image,ImageDraw
import cv2 as cv
import numpy as np
from Dehamer.figures import font
from Dehamer.refine.quality import gray,smooth
from .compare import read_rows,OUT,source,path,read,extreme


def focus(s):
    image=read(path(s))
    m=extreme(image)
    y=gray(image)
    score=m.astype(np.float32)*(1+.8*np.minimum(abs(y-smooth(y,2)),4))
    scores=cv.boxFilter(score,-1,(320,168),normalize=False)
    y,x=np.unravel_index(scores[84:1117,160:1441].argmax(),(1033,1281))
    return int(x),int(y)


def export():
    data={(r["ID"],r["Method"]):r for r in read_rows(OUT/"图52和55.csv")}
    names=["第十一版","第十二版","十二版增强","无雾参考"]
    board=Image.new("RGB",(1360,612),"#f4f7f6")
    detail=Image.new("RGB",(1360,806),"#f4f7f6")
    for current,high in [(board,False),(detail,True)]:
        draw=ImageDraw.Draw(current)
        for j,name in enumerate(names):
            draw.text((16+336*j,9),name,font=font(22,True),fill="#006753" if j==2 else "#1c3545")
        for i,s in enumerate(["N52","N55"]):
            x,y=focus(s)
            top=54+i*(371 if high else 277)
            draw.text((16,top),f"图 {s[1:]}     选区 ({x}, {y})     320 × 168 像素",font=font(17,True),fill="#1c3545")
            for j,name in enumerate(names):
                left=16+j*336
                a=read(path(s,True) if j==3 else source(s,name))
                tile=a[y:y+168,x:x+320]
                current.paste(Image.fromarray(cv.cvtColor(tile,cv.COLOR_BGR2RGB)),(left,top+30))
                if high:
                    lum=gray(a)
                    f=(128+4*(lum-smooth(lum,1.5))).clip(0,255).astype(np.uint8)
                    current.paste(Image.fromarray(f[y:y+168,x:x+320]),(left,top+200))
                else:
                    if j==3:
                        message="指标覆盖全部极浓雾区"
                        line="图像按原始像素裁剪"
                    else:
                        r=data[s,name]
                        message=f"SSIM  {float(r['SSIM']):.4f}     高频误差  {float(r['HF_RMSE']):.3f}"
                        line=f"高频余弦  {float(r['HF_cos']):.4f}     色度误差  {float(r['Chroma_ab']):.3f}"
                    draw.text((left,top+205),message,font=font(16),fill="#006753" if j==2 else "#1c3545")
                    draw.text((left,top+229),line,font=font(16),fill="#006753" if j==2 else "#1c3545")
    board.save(OUT/"图52和55局部对照.png")
    detail.save(OUT/"图52和55高频对照.png")


if __name__=="__main__":export()
