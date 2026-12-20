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


def blend_path(H,paths,half,width=640,height=360):
    """Cross-fade between consecutive selected hypotheses around each reference switch.

    H: (n,m,3,3) image->court hypotheses (NaN when unavailable); paths: selected index per frame.
    Weights are the selection indicator smoothed by a box of 2*half+1 frames, so far from a
    switch the selected homography is returned unchanged. Near a switch the court
    positions of a fixed image grid are averaged and a homography is refitted, which spreads
    the disagreement between the two references over 2*half+1 frames instead of one.
    """
    n,m=H.shape[:2];sel=paths>=0;out=np.full((n,3,3),np.nan);out[sel]=H[np.flatnonzero(sel),paths[sel]];blended=np.zeros(n,bool)
    if half<1:return out,blended
    ind=np.zeros((n,m));ind[np.flatnonzero(sel),paths[sel]]=1
    k=np.ones(2*half+1);w=np.stack([np.convolve(np.pad(ind[:,a],half,mode='edge'),k,'valid') for a in range(m)],1)/len(k)
    gx,gy=np.meshgrid(np.linspace(0,width-1,9),np.linspace(height*.3,height-1,6));grid=np.c_[gx.ravel(),gy.ravel()].astype(np.float32)
    for i in range(n):
        if not sel[i] or w[i,paths[i]]>1-1e-9:continue
        ok=np.isfinite(H[i]).all(axis=(1,2))&(w[i]>0)
        if ok.sum()<2:continue
        ww=w[i,ok]/w[i,ok].sum();q=sum(c*project(G,grid) for c,G in zip(ww,H[i,ok]))
        G,_=cv2.findHomography(grid,q.astype(np.float32),0)
        if G is not None and np.isfinite(G).all():out[i]=G;blended[i]=True
    return out,blended


def select_path(ims,masks,fs,anchors,model,radius=60,links=None,blend=0,dump=None,consensus=False,info=None):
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
    # Run separately on each stretch of frames that has hypotheses and consecutive registration;
    # frames in between are bridged afterwards (see bridge_gaps). Without gaps this is the original V9 path.
    if consensus:
        keep=trusted_anchors(H,ids,info=info)
        if keep.any():
            unary[:,~keep]=np.inf
            added=long_links(H,q,unary,ims,masks,fs,anchors,ids,keep,samples)
        else:added=0
        if info is not None:info.update(trusted_anchors=[int(ids[a])+1 for a in np.flatnonzero(keep)],long_links=added,
                                         frames_without_hypothesis=int((~np.isfinite(unary).any(1)).sum()))
    if dump is not None:
        np.savez_compressed(dump,H=H,q=q,unary=unary,ids=np.array(ids),adj=np.array([r[0] if r is not None else np.full((3,3),np.nan) for r in adj]),
                            adj_x=np.array([r[1] for r in adj if r is not None],dtype=object),adj_y=np.array([r[2] for r in adj if r is not None],dtype=object),adj_ok=np.array([r is not None for r in adj]))
    has=np.isfinite(unary).any(1);paths=np.full(n,-1,int);i=0
    while i<n:
        if not has[i]:i+=1;continue
        cost=unary[i].copy();parent={};start=i;i+=1
        while i<n and has[i] and adj[i-1] is not None:
            nxt=np.full(m,np.inf);par=np.full(m,-1,int);_,x,y,_=adj[i-1]
            for b in np.flatnonzero(np.isfinite(unary[i])):
                for a in np.flatnonzero(np.isfinite(cost)):
                    err=np.linalg.norm(project(np.linalg.solve(H[i,b],H[i-1,a]),x)-y,axis=1)
                    penalty=np.log1p(np.median(err)/2.)*4
                    v=cost[a]+unary[i,b]+penalty
                    if v<nxt[b]:nxt[b]=v;par[b]=a
            if not np.isfinite(nxt).any():break
            cost=nxt;parent[i]=par;i+=1
        end=i-1;paths[end]=int(np.argmin(cost))
        for k in range(end,start,-1):paths[k-1]=parent[k][paths[k]]
    if not (paths>=0).any():raise RuntimeError('No connected calibration')
    if blend>0:Hs,_=blend_path(H,paths,blend,ims.shape[2],ims.shape[1])
    else:
        Hs=np.full((n,3,3),np.nan);ok=paths>=0;Hs[ok]=H[np.flatnonzero(ok),paths[ok]]
    Hs,bridged=bridge_gaps(Hs,paths<0,adj)
    src=np.where(paths>=0,np.array(ids)[np.maximum(paths,0)],-1)
    return Hs,src,q


def bridge_gaps(Hs,gap,adj):
    """Fill frames without anchor hypotheses by chaining consecutive registrations from both
    sides of the gap and cross-fading the two chains (court positions of an image grid)."""
    n=len(Hs);out=Hs.copy();bridged=np.zeros(n,bool);i=0
    while i<n:
        if not gap[i]:i+=1;continue
        a=i
        while i<n and gap[i]:i+=1
        b=i-1;L,R=a-1,b+1
        fw=np.full((b-a+1,3,3),np.nan);bw=fw.copy()
        if L>=0 and np.isfinite(out[L]).all():
            G=out[L]
            for k in range(a,b+1):
                if adj[k-1] is None:break
                G=G@np.linalg.inv(adj[k-1][0]);fw[k-a]=G
        if R<n and np.isfinite(out[R]).all():
            G=out[R]
            for k in range(b,a-1,-1):
                if adj[k] is None:break
                G=G@adj[k][0];bw[k-a]=G
        gx,gy=np.meshgrid(np.linspace(0,639,9),np.linspace(108,359,6));grid=np.c_[gx.ravel(),gy.ravel()].astype(np.float32)
        for k in range(a,b+1):
            f,g=fw[k-a],bw[k-a];okf,okg=np.isfinite(f).all(),np.isfinite(g).all()
            if okf and okg:
                w=(k-L)/(R-L);q=(1-w)*project(f,grid)+w*project(g,grid)
                G,_=cv2.findHomography(grid,q.astype(np.float32),0)
                if G is not None:out[k]=G;bridged[k]=True
            elif okf or okg:out[k]=f if okf else g;bridged[k]=True
    return out,bridged


def _grid():
    gx,gy=np.meshgrid(np.linspace(0,639,9),np.linspace(108,359,6));return np.c_[gx.ravel(),gy.ravel()]


def anchor_disagreement(H):
    """Median court distance (m) between two anchors' hypotheses, over frames where both have a direct one."""
    n,m=H.shape[:2];fin=np.isfinite(H).all(axis=(2,3));grid=_grid()
    P={(i,a):project(H[i,a],grid) for i in range(n) for a in np.flatnonzero(fin[i])}
    D=np.full((m,m),np.nan)
    for a in range(m):
        for b in range(a+1,m):
            fr=np.flatnonzero(fin[:,a]&fin[:,b])
            if len(fr)>=5:D[a,b]=D[b,a]=float(np.median([np.median(np.linalg.norm(P[i,a]-P[i,b],axis=1)) for i in fr]))
    return D


def trusted_anchors(H,ids,tau=1.5,min_frac=.5,min_agree=2,info=None):
    """Keep anchors whose court hypotheses agree with their neighbours' (multi-frame consensus).

    Two anchors are compared on the frames where both have a direct hypothesis: the median distance,
    on the court, between where each puts a fixed image grid (anchor_disagreement). An anchor is
    dropped, worst first, while it agrees (< tau metres) with fewer than min_frac of its remaining
    comparable neighbours; finally it is kept only if it agrees with at least min_agree kept anchors.
    Correct neighbouring anchors differ by about 0.1-1.5 m, wrong fits by 3-25 m. tau=1.5 was chosen on
    clip4/clip6: at 1.0 a correct anchor (clip6, frame 1) was lost in a chain of removals; at 2.0 a
    consistent wrong group survived in clip4."""
    m=H.shape[1];D=anchor_disagreement(H);keep=np.ones(m,bool);dropped=[]
    while True:
        worst,wa=None,1.
        for a in np.flatnonzero(keep):
            nb=np.flatnonzero(keep&np.isfinite(D[a]));nb=nb[nb!=a]
            if len(nb)<2:continue
            agree=float(np.mean(D[a,nb]<tau))
            if agree<min_frac and agree<wa:worst,wa=a,agree
        if worst is None:break
        keep[worst]=False;dropped.append(int(ids[worst])+1)
    agree=np.array([(keep&(D[a]<tau)).sum() for a in range(m)])
    final=keep&(agree>=min_agree)
    if info is not None:info.update(dropped_disagreeing=dropped,dropped_isolated=[int(ids[a])+1 for a in np.flatnonzero(keep&~final)])
    return final


def long_links(H,q,unary,ims,masks,fs,anchors,ids,keep,samples,long_radius=300,per_frame=2,key_step=10):
    """Give frames without a trusted hypothesis direct links at longer range (in place).

    Round 1: direct registration to trusted anchors up to long_radius frames away.
    Round 2: registration to already-solved keyframes at any distance (e.g. a late centre-court view
    matches an early centre-court view); the hypothesis keeps the column of the anchor it derives from.
    Direct links avoid the drift of chaining hundreds of consecutive homographies."""
    n=len(ims);added=0
    def add(i,a,G,cache):
        nonlocal added
        if cache[0] is None:f,v,_=evidence(ims[i],masks[i]);cache[0]=(f,v.astype(np.float32))
        H[i,a]=G;q[i,a]=image_score(G,cache[0][0],cache[0][1],samples);unary[i,a]=-np.log(max(q[i,a],1e-4));added+=1
    for i in np.flatnonzero(~np.isfinite(unary).any(1)):
        got=0;cache=[None]
        for a in sorted((a for a in np.flatnonzero(keep) if abs(ids[a]-i)<=long_radius),key=lambda a:abs(ids[a]-i)):
            r=match(fs[i],fs[ids[a]])
            if r is None:continue
            add(i,a,anchors[ids[a]]@r[0],cache);got+=1
            if got>=per_frame:break
    gap=~np.isfinite(unary).any(1);solved=[j for j in range(0,n,key_step) if not gap[j]]
    for i in np.flatnonzero(gap):
        got=0;cache=[None]
        for j in sorted(solved,key=lambda j:abs(j-i)):
            r=match(fs[i],fs[j])
            if r is None:continue
            a=int(np.argmin(unary[j]))
            if np.isfinite(H[i,a]).all():continue
            add(i,a,H[j,a]@r[0],cache);got+=1
            if got>=per_frame:break
    return added
