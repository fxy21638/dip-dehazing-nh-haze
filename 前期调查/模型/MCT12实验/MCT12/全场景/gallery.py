"""Linked offline report assets. Coordinates use only the hazy input."""
import json,os
from PIL import Image,ImageDraw
import numpy as np
import cv2 as cv
from Dehamer.figures import font
from .measure import ROOT,TOP,IDS,METHODS,source,group,read,extreme,dense_region,gray,smooth

def prepare():
    cv.setNumThreads(2)
    thumb=ROOT/'缩略图'
    thumb.mkdir(exist_ok=True)
    book=ROOT/'全图对照'
    book.mkdir(exist_ok=True)
    index={}
    def rel(p):
        assert p.is_file(),p
        return os.path.relpath(p,ROOT).replace(chr(92),'/')
    pages=[IDS[50:55]+IDS[55:]]+[IDS[k:k+10] for k in range(0,50,10)]
    names=['有雾输入','第十一版','第十二版','十二版增强','无雾参考']
    for pg,page in enumerate(pages,1):
        board=Image.new("RGB",(1712,2960),"#f0f4f3")
        draw=ImageDraw.Draw(board)
        draw.text((22,15),f"全场景对照     /     {pg:02}      {page[0]} – {page[-1]}",fill="#0c3940",font=font(27,True))
        draw.text((1150,19),"缩略图仅供浏览，评分使用 1600 × 1200 原图",fill="#41676b",font=font(21))
        for j,name in enumerate(names):
            draw.text((22+336*j,62),name,fill="#0a775e" if j==2 else "#18313e",font=font(23,True))
        for i,s in enumerate(page):
            locations={n:rel(source(s,n)) for n in METHODS+['无雾参考']}
            im=read(source(s,'有雾输入'))
            e=extreme(im)
            d=dense_region(im)
            l=gray(im)
            weight=e.astype(np.float32) if e.any() else d.astype(np.float32) if d.any() else np.ones(e.shape,np.float32)
            strength=weight*(1+np.minimum(abs(l-smooth(l,2)),4))
            score=cv.boxFilter(strength,-1,(400,240),normalize=False)[120:1081,200:1401]
            y,x=np.unravel_index(score.argmax(),score.shape)
            jtop=105+284*i
            cap=f"{s}     {group(s)}      极浓雾 {e.mean()*100:.2f}%"
            draw.text((22,jtop),cap,fill="#16323b",font=font(18,True))
            for j,n in enumerate(names):
                a=im if not j else read(source(s,n))
                tile=cv.resize(a,(324,243),interpolation=cv.INTER_AREA)
                board.paste(Image.fromarray(cv.cvtColor(tile,cv.COLOR_BGR2RGB)),(22+336*j,jtop+28))
                if j==2:cv.imencode(".jpg",cv.resize(tile,(208,156),interpolation=cv.INTER_AREA),[cv.IMWRITE_JPEG_QUALITY,91])[1].tofile(thumb/(s+".jpg"))
            overlay=im.astype(np.float32)*.52
            overlay[d]=(50,166,212)
            overlay[e]=(65,68,231)
            cv.imencode(".png",overlay.astype(np.uint8))[1].tofile(thumb/(s+"_mask.png"))
            locations['雾区示意']=rel(thumb/(s+"_mask.png"))
            cache=TOP/'MCT12'/'cache'/(s+'.npy')
            dep=cv.applyColorMap(np.load(cache),cv.COLORMAP_VIRIDIS)
            cv.imencode('.png',dep)[1].tofile(thumb/(s+'_depth.png'))
            locations['相对深度']=rel(thumb/(s+'_depth.png'))
            index[s]=dict(paths=locations,roi=[int(x),int(y)],group=group(s),page=pg,thumb=rel(thumb/(s+'.jpg')))
        board.save(book/f"{pg:02}.jpg",quality=95,subsampling=0)
        print("sheet",pg,flush=True)
    (ROOT/'scenes.json').write_text(json.dumps(index,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':prepare()
