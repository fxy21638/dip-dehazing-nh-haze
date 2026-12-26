"""Optional stationary wavelet contrast recovery, in luminance only."""
import cv2 as cv
import numpy as np

def enhance(im,base,depth):
    x=cv.cvtColor(im.astype(np.float32),cv.COLOR_BGR2GRAY)
    y=cv.cvtColor(base.astype(np.float32),cv.COLOR_BGR2GRAY)
    d=depth.astype(np.float32)/255
    def low(a,r):
        k=np.zeros(4*r+1,np.float32)
        k[::r]=np.array([1,4,6,4,1],np.float32)/16
        return cv.sepFilter2D(a,-1,k,k)
    def avg(a):return cv.blur(a,(13,13))
    dark=cv.erode(im.min(2),np.ones((15,15),np.uint8)).astype(np.float32)
    weak=cv.blur(abs(x-cv.GaussianBlur(x,(0,0),1.5)),(31,31))
    w=((dark-112)/30).clip(0,1)*((4.5-weak)/2.5).clip(0,1)
    w=cv.GaussianBlur(cv.dilate(w,np.ones((11,11),np.uint8)),(0,0),3)
    # Lower gains near depth discontinuities and in uncorrelated, flat or noisy areas.
    geo=(1-.40*d)/(1+8*np.sqrt(np.maximum(0,avg(d*d)-avg(d)**2)))
    extra=np.zeros_like(y)
    for r,amount in ((1,.17),(2,.25),(4,.16)):
        b,c=low(x,r),low(y,r)
        u,v=x-b,y-c
        p,q=avg(u*u),avg(v*v)
        agree=avg(u*v)/np.sqrt((p+.03)*(q+1))
        extra+=amount*v*((agree-.30)/.55).clip(0,1)*q/(q+8)
        x,y=b,c
    return np.rint(base.astype(np.float32)+(w*geo*12*np.tanh(extra/12))[:,:,None]).clip(0,255).astype(np.uint8)
