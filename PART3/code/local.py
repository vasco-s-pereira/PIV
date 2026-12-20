"""Rectify one reference frame and fit its visible court markings."""
import cv2,numpy as np
from geometry import project,rectify
from calibration import fit


def calibrate(im,mask,K,n,d,model,ppm=32,band=(.56,1.55)):
    R=rectify(K,n,d);y,x=np.nonzero(mask)
    pts=project(R@np.eye(3),np.c_[x,y][::40]);pts=pts[np.isfinite(pts).all(1)&(abs(pts).max(1)<80)]
    if not len(pts):raise RuntimeError('No valid rectified plane points')
    lo=np.floor(pts.min(0)*ppm)-4;hi=np.ceil(pts.max(0)*ppm)+4;w,h=(hi-lo+1).astype(int)
    if w*h>4e6:raise RuntimeError('Unbounded rectification')
    A=np.array([[ppm,0,-lo[0]],[0,ppm,-lo[1]],[0,0,1.]])@R
    rgb=cv2.warpPerspective(im,A@np.eye(3),(w,h));valid=cv2.warpPerspective(mask,A@np.eye(3),(w,h),flags=cv2.INTER_NEAREST)>0
    rgb[~valid]=0;C,info,edges=fit(rgb,valid.astype(np.int64),model,ppm,band)
    return np.linalg.solve(C,A),info,rgb,C


def court_scale(H,K,n,d,mask):
    """Depth-plane metres per court metre along court x and court y for an image->court homography H.

    (1,1) means the monocular depth agrees with the court model. Measured at the court
    position of the floor-mask centroid (the visible part of the floor)."""
    y,x=np.nonzero(mask)
    if not len(x):return [float('nan')]*2
    M=rectify(K,n,d)@np.linalg.inv(H);c=project(H,[[x.mean(),y.mean()]])[0];e=1e-2
    p=project(M,[c,c+[e,0],c+[0,e]]);J=np.c_[p[1]-p[0],p[2]-p[0]]/e
    return [float(v) for v in np.linalg.norm(J,axis=0)]


def scale_mode(scales,weights,bandwidth=.07,tol=.2):
    """Weighted kernel-density mode of the per-axis log scales of accepted anchors.

    Returns (mode (sx,sy), fraction of the weight within +-tol of it on both axes)."""
    s=np.log(np.asarray(scales,float).reshape(-1,2));w=np.asarray(weights,float);ok=np.isfinite(s).all(1)&(w>0);s,w=s[ok],w[ok]
    if not len(s):return [float('nan')]*2,0.
    d2=((s[:,None]-s[None])**2).sum(-1);dens=(w[None]*np.exp(-.5*d2/bandwidth**2)).sum(1)
    c=s[dens.argmax()];near=(abs(s-c)<np.log(1+tol)).all(1)
    m=(w[near,None]*s[near]).sum(0)/w[near].sum()  # refine with the members of the mode
    near=(abs(s-m)<np.log(1+tol)).all(1)
    return [float(v) for v in np.exp(m)],float(w[near].sum()/w.sum())
