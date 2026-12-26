"""Optional, input-only local detail compensation for V11. Never mix in reference-image pixels."""
import cv2 as cv
import numpy as np


def enhance(im,previous,current):
    def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
    def lum(a):return cv.cvtColor(a.astype(np.float32),cv.COLOR_BGR2GRAY)
    x,a,b=map(lum,(im,previous,current))
    dark=cv.erode(im.min(2),np.ones((15,15),np.uint8)).astype(np.float32)
    weak=cv.blur(abs(x-blur(x,1.5)),(31,31))
    haze=np.clip((dark-115)/30,0,1)*np.clip((4-weak)/2,0,1)
    w=blur(cv.dilate(haze,np.ones((13,13),np.uint8)),4)
    # Use the V10 local energy only as a scale. Edge positions and polarity come from V11.
    def band(p,q,ratio):
        def avg(v):return cv.blur(v,(15,15))
        s,t=avg(p*p),avg(q*q)
        agreement=avg(p*q)/np.sqrt((s+1)*(t+1))
        confidence=np.clip((agreement-.55)/.4,0,1)*t/(t+5)
        gain=np.clip(ratio*np.sqrt((s+2)/(t+2))-1,0,.45)
        return confidence*gain*q
    p,q=blur(a,1.5),blur(b,1.5)
    detail=band(a-p,b-q,1.08)+band(p-blur(a,5),q-blur(b,5),1.10)
    # Preserve the V10 low-frequency colour in the least reliable regions.
    rgb_diff=previous.astype(np.float32)-current.astype(np.float32)
    chroma=blur(rgb_diff-(a-b)[:,:,None],3)
    z=current.astype(np.float32)+w[:,:,None]*(chroma+(14*np.tanh(detail/14))[:,:,None])
    return np.rint(z).clip(0,255).astype(np.uint8)


if __name__=="__main__":
    from MCT10.data import read,save,path,NH,VALID,OUT as OLD
    from .network import OUT
    cv.setNumThreads(3)
    for s in VALID+NH[:50]:
        a=enhance(read(path(s)),read(OLD/"第十版"/f"{s}.png"),read(OUT/"第十一版"/f"{s}.png"))
        save(OUT/"保纹理"/f"{s}.png",a)
        if s in VALID:print(s,flush=True)
