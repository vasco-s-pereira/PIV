"""Finite boundary line association using one-sided hardwood support."""
import cv2,numpy as np
from motion import project

def sample(im,xy):
    xy=np.asarray(xy,np.float32);return cv2.remap(im,xy[...,0].reshape(-1,1),xy[...,1].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(xy.shape[:-1])

def boundary_observation(im,seg,H,world,name,center,graphics):
    h,w=im.shape[:2];p=project(H,world);v=p[1]-p[0];L=np.linalg.norm(v)
    if not np.isfinite(p).all() or not 30<L<10000:return None
    u=v/L;n=np.array([-u[1],u[0]]);inside=project(H,np.array([[14.3256,7.62]]))[0]
    if (inside-p.mean(0))@n<0:n=-n
    vec=seg[:,1]-seg[:,0];length=np.linalg.norm(vec,axis=1);a=(seg-p[0])@u;d=(seg-p[0])@n
    ov=np.maximum(0,np.minimum(a.max(1),L)-np.maximum(a.min(1),0))
    ids=np.flatnonzero((abs(vec@u)/np.maximum(length,1e-6)>np.cos(np.deg2rad(9)))&(ov>=25)&(abs(d).mean(1)<28)&(abs(d).max(1)<42))
    if not len(ids):return None
    t=np.linspace(0,1,max(20,min(180,int(L/4))))
    if name=='baseline':t=t[(t<.32)|(t>.68)]
    xy=project(H,world[0]+t[:,None]*(world[1]-world[0]));ok=(xy[:,0]>12)&(xy[:,0]<w-12)&(xy[:,1]>12)&(xy[:,1]<h-12);xy=xy[ok]
    if len(xy)<8:return None
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb).astype(np.float32);chroma=np.exp(-((lab[:,:,1]-center[0])**2+(lab[:,:,2]-center[1])**2)/(2*16**2)).astype(np.float32)
    gray=lab[:,:,0];candidates=[]
    for j in ids:
        vj=vec[j]/length[j];nj=np.array([-vj[1],vj[0]])
        if nj@n<0:nj=-nj
        q=xy-((xy-seg[j,0])@nj)[:,None]*nj
        good=(q[:,0]>10)&(q[:,0]<w-10)&(q[:,1]>10)&(q[:,1]<h-10);q=q[good]
        if len(q)<8:continue
        q=q[sample(graphics.astype(np.float32),q)<.5]
        if len(q)<8:continue
        inn=np.mean([sample(chroma,q+k*nj) for k in (4,7,10)],axis=0);outer=np.mean([sample(chroma,q-k*nj) for k in (4,7,10)],axis=0)
        diff=inn-outer;mid=sample(gray,q);aa=sample(gray,q+3*nj);bb=sample(gray,q-3*nj)
        stripe=np.maximum(np.minimum(aa-mid,bb-mid),np.minimum(mid-aa,mid-bb))/35
        support=(diff>.16)&(inn>.40);strength=np.clip(diff,0,1)+.15*np.clip(stripe,0,1)
        score=float(np.mean(strength)*np.sqrt(support.mean())+.08*min(ov[j]/100,1)-.0015*abs(d[j]).mean())
        if support.sum()<max(5,.20*len(q)) or score<.09:continue
        q=q[support];off=np.arange(-2,3,dtype=float);loc=q[:,None]+off[None,:,None]*nj
        mid=sample(gray,loc);a1=sample(gray,loc+3*nj);b1=sample(gray,loc-3*nj);r=np.maximum(np.minimum(a1-mid,b1-mid),np.minimum(mid-a1,mid-b1))
        k=r.argmax(1);delta=off[k];delta[r.max(1)<10]=0;q=q+delta[:,None]*nj
        if len(q)>16:q=q[np.linspace(0,len(q)-1,16).astype(int)]
        candidates.append((score,q))
    if not candidates:return None
    return max(candidates,key=lambda x:x[0])[1]

def coherent_arc(strength,offsets):
    """Dynamic programming over candidate normal offsets: smooth path with occlusions.
    Score only strong stripe samples after finding the continuous path.
    """
    reward=np.clip(strength,0,45);cost=1.8*abs(offsets[:,None]-offsets[None,:]);cost[abs(offsets[:,None]-offsets[None,:])>4]=1e4
    dp=reward[0].copy();back=[]
    for r in reward[1:]:
        a=dp[:,None]-cost;ix=a.argmax(0);dp=a[ix,np.arange(len(offsets))]+r;back.append(ix)
    k=int(dp.argmax());path=[k]
    for ix in reversed(back):k=int(ix[k]);path.append(k)
    return np.array(path[::-1])
