"""Dehamer 后处理。外部接口 refine(hazy, dehamer, net)，不需要参考图。"""
import cv2 as cv
import numpy as np
from .texture import gray, pool, smooth, texture_delta


def haze_map(im):
    """由输入决定的连续雾区权重。暗通道偏高且局部高频较弱时权重更高。"""
    y = gray(im)
    b,g,r = cv.split(im)
    dark = cv.erode(cv.min(b,cv.min(g,r)),np.ones((15,15),np.uint8))
    amplitude = cv.blur(np.abs(y-smooth(y,1.5)),(31,31))
    score = np.clip((dark.astype(np.float32)-45)/100,0,1) / (1+(amplitude/6)**2)
    # 排除接近饱和、没有可辨信息的白色区域。
    score *= np.clip((250-cv.blur(y,(31,31)))/30,0,1)
    return cv.resize(smooth(pool(score),1.5),y.shape[::-1])


def chroma(im):
    return im[..., [0,2]]-im[...,1:2]


def color_delta(hazy,restored):
    """用低频色度估计并校正场景色调漂移。返回 BGR 加性修正量，理论上亮度不变。"""
    i,j = pool(hazy.astype(np.float32)),pool(restored.astype(np.float32))
    ci,cj = chroma(i),chroma(j)
    y = gray(i)
    activity = cv.blur(abs(y-smooth(y,1)),(5,5))
    lo,hi = np.percentile(activity,[10,90])
    quiet = ci[activity<=lo].mean(0)
    busy = ci[activity>=hi].mean(0)
    mu = ci.mean((0,1))
    ratio = np.linalg.norm(mu)/(np.linalg.norm(ci.std((0,1)))+1)
    consistent = np.exp(-.5*np.sum((quiet-busy)**2)/36)
    trust = (ratio**6/(ratio**6+3.5**6))*consistent
    # 色度在平坦和纹理丰富区域都稳定时，按曝光比保留共同的色调。
    anchor = mu*np.clip(gray(j).mean()/max(y.mean(),1),.4,1.2)
    field = smooth(cj,3)
    drift = anchor - .7*cj.mean((0,1)) - .3*field
    # 用场景色度的均方根区分弱色噪声和有色物体。弱色时向中性收缩，
    # 色彩丰富时小幅补偿饱和度，强色物体保留色相并限制增加量。
    strength = np.sqrt(np.mean(np.sum(cj**2,axis=-1)))
    gain = .18*np.tanh((strength-13)/4)
    boost = gain*field/(1+np.sum(field**2,axis=-1,keepdims=True)/1600)
    correction = trust*np.clip(drift,-25,25)+(1-trust)*boost
    db,dr = cv.split(correction)
    dg = -.114*db-.299*dr
    change = cv.merge((db+dg,dg,dr+dg))
    # 以色度的小尺度包络抑制去雾产生的彩色颗粒，限制真实色边的改变量。
    full = chroma(restored.astype(np.float32))
    db,dr = cv.split(smooth(full,2.4)-full)
    dg = -.114*db-.299*dr
    denoise = 3*np.tanh(cv.merge((db+dg,dg,dr+dg))/5)
    return cv.resize(change,hazy.shape[1::-1])+denoise,float(trust)


def components(hazy,base,net):
    if hazy.shape != base.shape or hazy.dtype!=np.uint8 or base.dtype!=np.uint8:
        raise ValueError("需要同尺寸的 8 位三通道输入和 Dehamer 输出")
    w = haze_map(hazy)
    delta = texture_delta(gray(hazy),gray(base),net)
    color,trust = color_delta(hazy,base)
    return w,delta*w,color*w[...,None],trust


def combine(base,detail,color):
    return np.rint(np.clip(base.astype(np.float32)+detail[...,None]+color,0,255)).astype(np.uint8)


def refine(hazy,base,net):
    _,detail,color,_ = components(hazy,base,net)
    return combine(base,detail,color)
