"""Build one static mosaic from registered keyframes (Wen et al.).
The registration masks are reused; the marking detector does not run Hough per frame.
"""
import warnings
import cv2,numpy as np
from motion import project,read_small
from floor_model import largest


def write_image(path,im):
    ok,data=cv2.imencode(path.suffix,im)
    if not ok:raise OSError(f'Cannot encode {path}')
    data.tofile(str(path))


def marking_pixels(im,region):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);s=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[:,:,1]
    black=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((9,9),np.uint8))
    white=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
    inner=cv2.erode(region,np.ones((5,5),np.uint8))
    return (((black>24)|((white>32)&(s<80)))&(inner>0)).astype(np.uint8)


def accumulate(paths,G,graphics,out):
    z=np.load(out/'floor_masks.npz');masks=z['masks'];flashes=set(z['flashes'].tolist());inds=np.flatnonzero(np.isfinite(G[:,0,0]));bounds=[];data=[]
    for i in inds:
        im,_=read_small(paths[i]);region=masks[i]
        # Do not use the spatially inferred registration support as colour evidence
        # in overexposed frames. Preserve the observed conservative chromatic region.
        if i in flashes or region.mean()<.06:
            h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV));seed=((h>=4)&(h<=42)&(s>=24)&(v>=110)).astype(np.uint8)
            seed=cv2.morphologyEx(cv2.morphologyEx(seed,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8));cs,_=cv2.findContours(seed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);region=np.zeros_like(seed)
            if cs and cv2.contourArea(max(cs,key=cv2.contourArea))>=seed.size*.06:cv2.drawContours(region,[max(cs,key=cv2.contourArea)],-1,1,-1)
        points=cv2.findNonZero(region)
        if points is None:continue
        q=project(G[i],points.reshape(-1,2)[::30]);bounds.extend(q[np.isfinite(q).all(1)&(abs(q).max(1)<5000)])
        data.append((i,im,region,marking_pixels(im,region)))
    if not bounds:raise RuntimeError('No valid floor support in the registration graph')
    lo=np.floor(np.min(bounds,axis=0)).astype(int)-5;hi=np.ceil(np.max(bounds,axis=0)).astype(int)+5;w,h=hi-lo+1
    if w*h>5_000_000:raise RuntimeError(f'Unbounded or implausible mosaic: {w}x{h}')
    T=np.array([[1.,0,-lo[0]],[0,1.,-lo[1]],[0,0,1.]])
    votes=np.zeros((h,w),np.float32);coverage=votes.copy();rgb=[];valid=[]
    for i,im,region,markings in data:
        H=T@G[i];mask=region*(1-graphics);seen=cv2.warpPerspective(mask,H,(w,h),flags=cv2.INTER_NEAREST)>0
        mark=cv2.warpPerspective(markings*mask,H,(w,h),flags=cv2.INTER_NEAREST)>0;votes+=mark;coverage+=seen
        rgb.append(cv2.warpPerspective(im,H,(w,h)));valid.append(seen)
    rgb=np.asarray(rgb);valid=np.asarray(valid);median=np.zeros((h,w,3),np.uint8)
    for y in range(0,h,24):
        a=rgb[:,y:y+24].astype(np.float32);a[~valid[:,y:y+24]]=np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);median[y:y+24]=np.nan_to_num(np.nanmedian(a,axis=0)).astype(np.uint8)
    ratio=votes/np.maximum(coverage,1);consensus=((ratio>=.28)&(coverage>=3)).astype(np.uint8)
    write_image(out/'court_mosaic.jpg',median);write_image(out/'marking_consensus.png',consensus*255);write_image(out/'coverage.png',np.uint8(np.clip(coverage/max(coverage.max(),1)*255,0,255)))
    np.savez(out/'mosaic.npz',T=T,coverage=coverage,ratio=ratio,median=median,consensus=consensus)
    print('canvas',w,h,'keyframes',len(data),'coverage>=3',int((coverage>=3).sum()),flush=True)
    return T,coverage,ratio,median,consensus
