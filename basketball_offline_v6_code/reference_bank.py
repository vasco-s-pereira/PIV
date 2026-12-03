"""Calibrated same-court reference bank for incomplete shots (Wen et al., sec 3.2).
Use actual coplanar feature matches; reject inconsistent hypotheses. No player boxes.
"""
from pathlib import Path
import hashlib
import cv2,numpy as np
from motion import read_small,extract_features,pair,project,norm
from calibrate import WORLD8

def model_id(model):return hashlib.sha256(Path(model).read_bytes()).hexdigest()

def build_bank(paths,Hc,masks,graphics,model,dest,step=12,exclude=()):
    sift=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.025);xy=[];desc=[];hs=[];names=[];starts=[0];exclude=set(exclude)
    for i in sorted(set(range(0,len(paths),step))|{len(paths)-1}):
        if i in exclude or not np.isfinite(Hc[i]).all():continue
        im,_=read_small(paths[i]);p,d=extract_features(im,masks[i],graphics,sift)
        if len(p)<20:continue
        xy.append(p);desc.append(d);hs.append(Hc[i]);names.append(paths[i].name);starts.append(starts[-1]+len(p))
    if not hs:raise RuntimeError('No valid reference features')
    np.savez_compressed(dest,xy=np.concatenate(xy),desc=np.concatenate(desc),Hc=hs,starts=starts,names=names,model_id=model_id(model))
    return len(hs)

def fit_reference(paths,G,T,masks,graphics,model,bankpath,out):
    z=np.load(bankpath,allow_pickle=False)
    if str(z['model_id'])!=model_id(model):raise RuntimeError('Reference bank has a different court model')
    xy,desc,starts,hs=z['xy'],z['desc'],z['starts'],z['Hc'];refs=[(xy[a:b],desc[a:b]) for a,b in zip(starts[:-1],starts[1:])]
    active=np.flatnonzero(np.isfinite(G[:,0,0]));ids=active[np.unique(np.linspace(0,len(active)-1,min(10,len(active)),dtype=int))]
    sift=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.025);groups=[]
    for i in ids:
        im,_=read_small(paths[i]);q=extract_features(im,masks[i],graphics,sift);local=[]
        for j,r in enumerate(refs):
            m=pair(q,r,im.shape[:2]);
            if m is None or m[3]<35:continue
            H,p,b,c=m;world=project(hs[j],b);mos=project(T@G[i],p);valid=np.isfinite(world).all(1)&np.isfinite(mos).all(1)&(world[:,0]>-.4)&(world[:,0]<29.05)&(world[:,1]>-.4)&(world[:,1]<15.64)
            if valid.sum()<20:continue
            local.append((c,int(i),j,mos[valid],world[valid],p[valid]))
        # Avoid overcounting a query frame with many nearly identical references.
        groups.extend(sorted(local,key=lambda a:-a[0])[:3])
    if len({g[1] for g in groups})<2:raise RuntimeError('No consistent same-court reference matches in at least two query frames')
    candidates=[]
    for c,i,j,mos,world,p in groups:
        H,_=cv2.findHomography(mos,world,0)
        if H is None:continue
        good=[];res=[]
        for g in groups:
            d=np.linalg.norm(project(H,g[3])-g[4],axis=1);v=float(np.median(d))
            if v<.4:good.append(g);res.append(v)
        distinct=len({g[1] for g in good});candidates.append((distinct,-float(np.median(res)) if res else -1e9,H,good))
    if not candidates:raise RuntimeError('No valid reference hypothesis')
    distinct,_,H,good=max(candidates,key=lambda x:x[:2])
    if distinct<2:raise RuntimeError('Reference geometry inconsistent across query frames')
    # One strongest geometrically agreeing correspondence group per query frame.
    best={}
    for g in good:
        if g[1] not in best or g[0]>best[g[1]][0]:best[g[1]]=g
    a=np.vstack([g[3] for g in best.values()]);b=np.vstack([g[4] for g in best.values()]);H,ok=cv2.findHomography(a,b,cv2.RANSAC,.25,maxIters=3000,confidence=.995)
    if H is None or ok.mean()<.55:raise RuntimeError('Reference correspondences fail robust metric fit')
    C=norm(np.linalg.inv(H));lane=project(C,WORLD8).astype(np.float32)
    # Keep only verified individual feature correspondences as sparse absolute anchors
    # in the existing joint solve, represented by two orthogonal metric lines per point.
    obs=[]
    for _,i,j,mos,world,p in best.values():
        valid=np.flatnonzero(np.linalg.norm(project(H,mos)-world,axis=1)<.25)
        if len(valid)>12:valid=valid[np.linspace(0,len(valid)-1,12).astype(int)]
        for k in valid:
            x,y=world[k];obs.append((i,np.array([[x,y],[x+1,y]]),p[k:k+1],'reference_point'));obs.append((i,np.array([[x,y],[x,y+1]]),p[k:k+1],'reference_point'))
    np.savez(out/'calibration.npz',world_to_mosaic=C,lane_points=lane,world8=WORLD8,score=float(ok.mean()),mode='reference')
    print('Reference calibration:',len(best),'query frames',len(obs)//2,'verified feature anchors; inlier fraction',float(ok.mean()),flush=True)
    return C,lane,obs,{'query_frames':len(best),'anchors':len(obs)//2,'inlier_fraction':float(ok.mean()),'median_fit_m':float(np.median(np.linalg.norm(project(H,a)-b,axis=1)))}
