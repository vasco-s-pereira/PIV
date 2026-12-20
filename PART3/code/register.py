"""SIFT + reciprocal KNN + RANSAC; direct/anchor/chain comparison."""
import cv2,numpy as np
from geometry import project


def features(image,mask,sift):
    k,d=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),mask*255)
    xy=np.array([p.pt for p in k],np.float32).reshape(-1,2)
    if d is None:return xy,np.empty((0,128),np.float32)
    return xy,np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1e-12))


def match(a,b):
    p,d=a;q,e=b
    if min(len(p),len(q))<12:return None
    bf=cv2.BFMatcher();fw=bf.knnMatch(d,e,k=2);bw=bf.match(e,d);back={m.queryIdx:m.trainIdx for m in bw}
    good=[m for m,n in fw if m.distance<.8*n.distance and back.get(m.trainIdx)==m.queryIdx]
    if len(good)<12:return None
    x=p[[m.queryIdx for m in good]];y=q[[m.trainIdx for m in good]]
    H,m=cv2.findHomography(x,y,cv2.RANSAC,2,maxIters=1000,confidence=.995)
    if H is None:return None
    m=m.ravel()>0;x=x[m];y=y[m]
    if len(x)<15 or m.mean()<.35 or np.ptp(x,axis=0).min()<20 or np.ptp(x,axis=0).max()<70:return None
    probe=project(H,[[80,130],[560,130],[560,315],[80,315]])
    if not np.isfinite(probe).all() or not cv2.isContourConvex(probe.astype(np.float32)) or not .25<cv2.contourArea(probe.astype(np.float32))/(480*185)<4 or np.linalg.det(H)<0:return None
    return H,x,y,len(x)


def court_errors(G,held,source=None):
    """Held-out consistency on the court, in metres: a static floor point seen in frames i and j
    should land on the same court position. Pairs spanning a reference switch are also reported."""
    err=[];sw=[]
    for i,j,x,y in held:
        if np.isfinite(G[[i,j]]).all():
            e=np.linalg.norm(project(G[i],x)-project(G[j],y),axis=1);e=e[np.isfinite(e)];err.append(e)
            if source is not None and len(set(source[i:j+1].tolist()))>1:sw.append(e)
    def stats(v):
        if not v:return None
        p=np.concatenate(v);return dict(pairs=len(v),points=int(len(p)),median_m=float(np.median(p)),p95_m=float(np.percentile(p,95)))
    return dict(all=stats(err),across_switch=stats(sw))


def errors(G,held):
    err=[];pairs=0
    for i,j,x,y in held:
        if np.isfinite(G[[i,j]]).all():
            e=np.linalg.norm(project(np.linalg.solve(G[j],G[i]),x)-y,axis=1);err.extend(e);pairs+=1
    return dict(frames=int(np.isfinite(G[:,0,0]).sum()),pairs=pairs,points=len(err),median_px=float(np.median(err)) if err else None,p95_px=float(np.percentile(err,95)) if err else None)
