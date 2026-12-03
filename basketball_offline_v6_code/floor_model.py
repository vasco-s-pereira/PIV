"""Clip-level dominant chroma, separate registration and marking masks.
Inspired by Wen et al. (2016): central-weighted CrCb histogram; our own
robust spatial envelope and multi-component rules, not their mesh warp.
"""
import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import median_filter

def read_small(path):
    im=cv2.imdecode(np.fromfile(str(path),np.uint8),1)
    if im is None: raise OSError(path)
    s=min(1.,640/im.shape[1]); return cv2.resize(im,None,fx=s,fy=s)

def estimate(paths, step=12):
    hist=np.zeros((16,16),float)
    for p in paths[::step]:
        im=read_small(p); y,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb))
        h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
        yy=np.linspace(0,1,len(y))[:,None]
        w=np.maximum(0,1-abs(yy-.65)/.30)*(v>=100)*(h>=4)*(h<=42)*(s>=18)
        hist+=np.bincount((cr.astype(int)//16*16+cb//16).ravel(),weights=np.broadcast_to(w,y.shape).ravel(),minlength=256).reshape(16,16)
    peak=np.array(np.unravel_index(hist.argmax(),hist.shape)); center=peak*16+7.5
    return center,hist

def largest(mask):
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=np.zeros_like(mask)
    if cs: cv2.drawContours(out,[max(cs,key=cv2.contourArea)],-1,1,-1)
    return out

def relaxed_mask(im):
    h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV));warm=(h>=4)&(h<=42)
    seed=(warm&(s>=18)&(v>=85)).astype(np.uint8)
    return largest(cv2.morphologyEx(cv2.morphologyEx(seed,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)))

def envelope(im,center,radius=24):
 h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV)); y,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb));H,W=h.shape
 d=np.hypot(cr.astype(float)-center[0],cb.astype(float)-center[1]);core=((d<=radius)&(v>=70)).astype(np.uint8)
 core=cv2.morphologyEx(core,cv2.MORPH_OPEN,np.ones((5,5),np.uint8));core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((9,13),np.uint8))
 n,l,st,_=cv2.connectedComponentsWithStats(core,8); keep=np.zeros_like(core)
 if n<=1:return keep
 main=1+np.argmax(st[1:,4]);a=(l==main).astype(np.uint8);near=cv2.dilate(a,np.ones((61,91),np.uint8))
 for i in range(1,n):
  if i==main or (st[i,4]>=H*W*.004 and np.any((l==i)&(near>0))):keep[l==i]=1
 # Per-column robust bounds from support in nearby columns. Only interpolate short gaps.
 top=np.full(W,np.nan);bottom=top.copy()
 count=keep.sum(axis=0).astype(int);valid_cols=count>=20
 ranks=np.cumsum(keep,axis=0)
 for frac,dest in ((.025,top),(.975,bottom)):
  pos=np.maximum(count-1,0)*frac;lo=np.floor(pos).astype(int);hi=np.ceil(pos).astype(int)
  yl=(ranks>lo[None,:]).argmax(axis=0);yh=(ranks>hi[None,:]).argmax(axis=0)
  dest[valid_cols]=(yl+(yh-yl)*(pos-lo))[valid_cols]
 good=np.flatnonzero(np.isfinite(top));
 if len(good)<30:return keep
 xx=np.arange(W);valid=(xx>=good[0]-8)&(xx<=good[-1]+8)
 t=median_filter(np.interp(xx,good,top[good]),size=31);b=median_filter(np.interp(xx,good,bottom[good]),size=31)
 # Fill within the supported floor band (no global convex hull).
 yy=np.arange(H)[:,None];reg=((yy>=t[None,:]-5)&(yy<=b[None,:]+5)&valid[None,:]).astype(np.uint8)
 relaxed=relaxed_mask(im)
 reg |= relaxed & cv2.dilate(reg,np.ones((15,15),np.uint8))
 return reg
