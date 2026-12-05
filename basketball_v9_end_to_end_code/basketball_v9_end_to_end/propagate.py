"""Direct registration to independent absolute anchors; no pose optimization."""
import cv2,numpy as np
from scipy.ndimage import map_coordinates
from scipy.io import loadmat
from geometry import project
from register import match
from calibration import model_samples,evidence


def candidates(fs,anchors,radius=60):
    n=len(fs);out={};cache={}
    for i in range(n):
        for j in anchors:
            if abs(i-j)>radius:continue
            if i==j:out[i,j]=(np.eye(3),10000);continue
            a,b=sorted((i,j))
            # Reserve offset-7 pairs for the common diagnostic test.
            if b-a==7 and a%3==0:continue
            if (a,b) not in cache:cache[a,b]=match(fs[a],fs[b])
            r=cache[a,b]
            if r is not None:out[i,j]=(r[0] if i==a else np.linalg.inv(r[0]),r[3])
    return out


def image_score(H,fields,valid,model):
    points,tangents,weights,groups=model
    M=np.linalg.inv(H);q=project(M,points);r=project(M,points+.15*tangents)-q
    a=np.arctan2(r[:,1],r[:,0])%np.pi;z=a*len(fields)/np.pi;z0=np.floor(z).astype(int);f=z-z0
    vis=map_coordinates(valid,[q[:,1],q[:,0]],order=1,mode='constant',cval=0,prefilter=False)
    d0=map_coordinates(fields,[z0%len(fields),q[:,1],q[:,0]],order=1,mode='constant',cval=30,prefilter=False)
    d1=map_coordinates(fields,[(z0+1)%len(fields),q[:,1],q[:,0]],order=1,mode='constant',cval=30,prefilter=False)
    d=(1-f)*d0+f*d1;num=np.bincount(groups,weights=vis*np.exp(-d/2.5));den=np.bincount(groups,weights=vis,minlength=len(num));ok=den>=5
    fraction=(weights*vis).sum()/weights.sum()
    return float(np.mean(num[ok]/den[ok])*np.sqrt(fraction)) if ok.sum()>=4 and fraction>.12 else 0.


def select_path(ims,masks,fs,anchors,model,radius=60,links=None):
    """Choose a sequence of existing hypotheses, never alter their homographies.

    Node cost: visible-marking support. Edge cost: inconsistency on static
    consecutive-frame correspondences. One-hop links recover missing direct matches.
    """
    links=candidates(fs,anchors,radius) if links is None else dict(links)
    n=len(ims);ids=sorted(anchors);m=len(ids);adj=[match(fs[i],fs[i+1]) for i in range(n-1)]
    direct=dict(links)
    for i in range(n):
        for j in ids:
            if abs(i-j)>radius or (i,j) in links:continue
            for k in (i-1,i+1):
                if not 0<=k<n or (k,j) not in direct:continue
                r=adj[min(i,k)]
                if r is not None:
                    g=r[0] if k>i else np.linalg.inv(r[0]);links[i,j]=(direct[k,j][0]@g,min(direct[k,j][1],r[3]));break
    H=np.full((n,m,3,3),np.nan);q=np.zeros((n,m));samples=model_samples(loadmat(model,simplify_cells=True)['lines'])
    for i in range(n):
        fields,valid,_=evidence(ims[i],masks[i]);valid=valid.astype(np.float32)
        for a,j in enumerate(ids):
            if (i,j) in links:
                H[i,a]=anchors[j]@links[i,j][0];q[i,a]=image_score(H[i,a],fields,valid,samples)
    # Average evidence over a small neighbourhood, excluding unavailable views.
    # This scores hypotheses, not a smoothed homography sequence.
    unary=np.full((n,m),np.inf)
    for i in range(n):
        for a in range(m):
            if not np.isfinite(H[i,a]).all():continue
            s=q[max(0,i-7):min(n,i+8),a];s=s[s>0]
            if len(s):unary[i,a]=-np.log(max(float(np.median(s)),1e-4))
    # Viterbi / shortest path through time. Reprojection error uses only
    # consecutive matches, never the offset-7 diagnostic observations.
    cost=unary[0].copy();parent=np.full((n,m),-1,int);paths=np.full(n,-1,int)
    for i in range(1,n):
        nxt=np.full(m,np.inf);r=adj[i-1]
        if r is None:raise RuntimeError('No consecutive registration: split the shot before calibration')
        _,x,y,_=r
        for b in np.flatnonzero(np.isfinite(unary[i])):
            for a in np.flatnonzero(np.isfinite(cost)):
                err=np.linalg.norm(project(np.linalg.solve(H[i,b],H[i-1,a]),x)-y,axis=1)
                penalty=np.log1p(np.median(err)/2.)*4
                v=cost[a]+unary[i,b]+penalty
                if v<nxt[b]:nxt[b]=v;parent[i,b]=a
        cost=nxt
        if not np.isfinite(cost).any():raise RuntimeError(f'No connected calibration at frame {i+1}')
    paths[-1]=np.argmin(cost)
    for i in range(n-1,0,-1):paths[i-1]=parent[i,paths[i]]
    return H[np.arange(n),paths],np.array(ids)[paths],q
