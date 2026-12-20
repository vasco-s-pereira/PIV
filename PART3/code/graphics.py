"""Exclude fixed screen graphics; not part of 3D floor segmentation."""
import cv2,numpy as np

def static_graphics(images):
    a=np.stack([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images[::max(1,len(images)//35)]])
    med=np.median(a,axis=0).astype(np.uint8)
    stable=(np.std(a.astype(np.float32),axis=0)<12).astype(np.uint8)
    e=(cv2.Canny(med,50,120)>0).astype(np.uint8)*stable
    mask=cv2.dilate(cv2.morphologyEx(e,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)),np.ones((9,9),np.uint8))
    # Detect long broadcast ticker bands, including the changing text inside.
    h,w=mask.shape;rows=np.flatnonzero((mask.mean(1)>.32)&(np.arange(h)>.86*h))
    if len(rows)>=5:
        lo=max(0,rows.min()-5);hi=min(h,rows.max()+6);mask[lo:hi]=1
    return mask

