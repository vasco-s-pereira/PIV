"""Conservative abrupt-shot detection before registration.
Appearance discontinuity proposes candidates; geometric verification rejects pans;
two-sided flash detection rejects short exposure bursts. No player masks.
"""
import cv2,numpy as np
from motion import read_small,extract_features,pair,project
from floor_model import estimate,envelope

def detect_shots(paths, *, report=None):
    n=len(paths)
    if n<2:return [(0,n)]
    thumbs=[];hist=[];lum=[]
    for p in paths:
        im,_=read_small(p);im=cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA);thumbs.append(im)
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);h=cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256]);hist.append(cv2.normalize(h,None,alpha=1,norm_type=cv2.NORM_L1));lum.append(float(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).mean()))
    def delta(i,j):return float(np.mean(abs(thumbs[i].astype(np.float32)-thumbs[j].astype(np.float32))))/255
    d=np.array([delta(i-1,i) for i in range(1,n)]);bh=np.array([cv2.compareHist(hist[i-1],hist[i],cv2.HISTCMP_BHATTACHARYYA) for i in range(1,n)])
    flash=set()
    for i in range(1,n-1):
        if i in flash or lum[i]<=lum[i-1]+20:continue
        for j in range(i+1,min(n,i+5)):
            if abs(lum[i-1]-lum[j])<10:
                if all(lum[k]>max(lum[i-1],lum[j])+20 for k in range(i,j)) and delta(i-1,j)<.65*min(d[i-1],d[j-1]):
                    flash.update(range(i,j))
                break
            if lum[j]<=lum[i-1]+20:break
    cuts=[];details=[];sift=cv2.SIFT_create(nfeatures=1200,contrastThreshold=.025)
    for i in range(1,n):
        a=d[i-1];b=bh[i-1];near=d[max(0,i-10):min(len(d),i+9)];typ=float(np.median(near));candidate=(a>.13 and a>2.8*max(typ,.025)) or (b>.42 and a>.09) or a>.28
        if not candidate:continue
        info={'index':i,'before':paths[i-1].name,'after':paths[i].name,'pixel_delta':float(a),'hist_distance':float(b),'local_median':typ,'cut':False}
        if i in flash or i-1 in flash:info['reason']='short flash burst'
        else:
            im0,_=read_small(paths[i-1]);im1,_=read_small(paths[i]);
            if im0.shape!=im1.shape:info['reason']='resolution change';info['cut']=True
            else:
                region=np.ones(im0.shape[:2],np.uint8);zero=np.zeros_like(region)
                r0=envelope(im0,estimate([paths[i-1]])[0]);r1=envelope(im1,estimate([paths[i]])[0]);
                # Reject graphics and audience matches: use floor support whenever sufficient.
                if r0.mean()<.08 or r1.mean()<.08:
                    r0=r1=region.copy();r0[:int(.15*len(r0))]=0;r0[int(.85*len(r0)):]=0
                f0=extract_features(im0,r0,zero,sift);f1=extract_features(im1,r1,zero,sift);m=pair(f1,f0,region.shape)
                if m is None:info['reason']='appearance jump and no reliable geometric continuity';info['cut']=True
                else:
                    H=m[0];h,w=region.shape;warped=cv2.warpPerspective(im1,H,(w,h));valid=(cv2.warpPerspective(r1,H,(w,h),flags=cv2.INTER_NEAREST)>0)&(r0>0)
                    x0=cv2.GaussianBlur(im0,(15,15),3).astype(float);x1=cv2.GaussianBlur(warped,(15,15),3).astype(float)
                    aligned=float(np.mean(abs(x0[valid]-x1[valid]))/255) if valid.mean()>.08 else 1.
                    info['aligned_delta']=aligned;info['inliers']=int(m[3]);info['cut']=bool(aligned>max(.12,.75*a));info['reason']='appearance remains discontinuous after alignment' if info['cut'] else 'geometrically continuous' 
        if info['cut']:cuts.append(i)
        details.append(info)
    if report is not None:report.update({'cuts':cuts,'flash_indices':sorted(flash),'candidates':details,'frames':n})
    edges=[0]+cuts+[n];return list(zip(edges[:-1],edges[1:]))
