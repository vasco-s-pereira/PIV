"""Rectify one reference frame and fit its visible court markings."""
import cv2,numpy as np
from geometry import project,rectify
from calibration import fit


def calibrate(im,mask,K,n,d,model,ppm=32):
    R=rectify(K,n,d);y,x=np.nonzero(mask)
    pts=project(R@np.eye(3),np.c_[x,y][::40]);pts=pts[np.isfinite(pts).all(1)&(abs(pts).max(1)<80)]
    if not len(pts):raise RuntimeError('No valid rectified plane points')
    lo=np.floor(pts.min(0)*ppm)-4;hi=np.ceil(pts.max(0)*ppm)+4;w,h=(hi-lo+1).astype(int)
    if w*h>4e6:raise RuntimeError('Unbounded rectification')
    A=np.array([[ppm,0,-lo[0]],[0,ppm,-lo[1]],[0,0,1.]])@R
    rgb=cv2.warpPerspective(im,A@np.eye(3),(w,h));valid=cv2.warpPerspective(mask,A@np.eye(3),(w,h),flags=cv2.INTER_NEAREST)>0
    rgb[~valid]=0;C,info,edges=fit(rgb,valid.astype(np.int64),model)
    return np.linalg.solve(C,A),info,rgb,C
