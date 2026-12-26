"""全图和浓雾区指标。掩膜只用输入图生成，所有算法共用。"""
import cv2 as cv
import numpy as np
from .texture import gray, smooth


def dense_region(im):
    # 暗通道超过 45% 动态范围且 31×31 局部高频均值小于 5 灰度级。
    b,g,r = cv.split(im)
    dark = cv.erode(cv.min(b,cv.min(g,r)),np.ones((15,15),np.uint8))
    y = gray(im)
    return (dark>=115)&(cv.blur(abs(y-smooth(y,1.5)),(31,31))<5)


def lab(im):
    return cv.cvtColor(im.astype(np.float32)/255,cv.COLOR_BGR2LAB)


def gauss(y):
    return cv.GaussianBlur(y,(11,11),1.5)


def gradients(y):
    return cv.magnitude(cv.Sobel(y,cv.CV_32F,1,0,scale=1/8),
                        cv.Sobel(y,cv.CV_32F,0,1,scale=1/8))


def reference(gt):
    y = gray(gt)
    m = gauss(y)
    return gt,y,m,gauss(y*y)-m*m,lab(gt),gradients(y),y-smooth(y,1.5)


def evaluate(im,ref,mask):
    gt,y,m,v,colors,edge,hi = ref
    x = gray(im)
    u = gauss(x)
    cov = gauss(x*y)-u*m
    vx = gauss(x*x)-u*u
    c1,c2 = (.01*255)**2,(.03*255)**2
    ssim = (2*u*m+c1)*(2*cov+c2)/((u*u+m*m+c1)*(v+vx+c2))
    color = lab(im)-colors
    dl,da,db = cv.split(color)
    ab = da*da+db*db
    grad = gradients(x)
    hf = x-smooth(x,1.5)
    sq_err = cv.absdiff(im,gt).astype(np.float32)**2
    mse = sum(cv.split(sq_err))/3
    arrays = dict(MSE=mse,SSIM=ssim,DeltaE76=np.sqrt(dl*dl+ab),Chroma_ab=np.sqrt(ab),
                  GMS=(2*grad*edge+25)/(grad*grad+edge*edge+25),
                  HF_product=hf*hi,HF_power=hf*hf,Target_power=hi*hi,HF_error=(hf-hi)**2)
    areas = {"整体":None,"浓雾区":mask.astype(np.uint8)}
    for name,area in areas.items():
        if area is not None and not area.any():
            continue
        data = {}
        for k,t in arrays.items():
            if k=="SSIM":
                data[k]=cv.mean(t[5:-5,5:-5],None if area is None else area[5:-5,5:-5])[0]
            else:
                data[k]=cv.mean(t,area)[0]
        data["PSNR_dB"]=10*np.log10(255**2/max(data.pop("MSE"),1e-12))
        p,q=data.pop("HF_power"),data.pop("Target_power")
        data["HF_cos"]=data.pop("HF_product")/np.sqrt(max(p*q,1e-12))
        data["HF_ratio"]=np.sqrt(p/max(q,1e-12))
        data["HF_RMSE"]=np.sqrt(data.pop("HF_error"))
        yield name,data
