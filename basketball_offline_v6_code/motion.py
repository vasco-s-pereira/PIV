"""All-frame OpenCV feature registration and one robust global graph solve."""
import cv2,numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import least_squares

def project(H,p):
    p=np.asarray(p).reshape(-1,2);q=np.c_[p,np.ones(len(p))]@H.T;return q[:,:2]/q[:,2:]
def norm(H):return H/H[2,2]
def read_small(p):
    im=cv2.imdecode(np.fromfile(str(p),np.uint8),1);s=min(1.,640/im.shape[1]);return cv2.resize(im,None,fx=s,fy=s),s

def static_graphics(paths):
    a=np.stack([cv2.cvtColor(read_small(p)[0],cv2.COLOR_BGR2GRAY) for p in paths[::max(1,len(paths)//35)]])
    med=np.median(a,axis=0).astype(np.uint8)
    stable=(np.std(a.astype(np.float32),axis=0)<12).astype(np.uint8)
    e=(cv2.Canny(med,50,120)>0).astype(np.uint8)*stable
    mask=cv2.dilate(cv2.morphologyEx(e,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)),np.ones((9,9),np.uint8))
    # Detect long broadcast ticker bands, including the changing text inside.
    h,w=mask.shape;rows=np.flatnonzero((mask.mean(1)>.32)&(np.arange(h)>.86*h))
    if len(rows)>=5:
        lo=max(0,rows.min()-5);hi=min(h,rows.max()+6);mask[lo:hi]=1
    return mask

def extract_features(im, region, graphics, sift):
    mask=cv2.erode(region,np.ones((3,3),np.uint8))*(1-graphics)*255
    kp,d=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
    xy=np.array([k.pt for k in kp],np.float32).reshape(-1,2)
    if d is None: d=np.empty((0,128),np.float32)
    else: d=np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1e-12))
    return xy,d

def weighted_features(im,region,graphics,sift,center,full,feature_width=640):
    # Use the original efficient 640-pixel SIFT scale. Confidence is soft,
    # based on the surrounding chroma, not player boxes or a foreground mask.
    h,w=region.shape
    if feature_width==640:
        big=im;bh,bw=big.shape[:2];mask=cv2.erode(region,np.ones((3,3),np.uint8))*(1-graphics)*255
    else:
        factor=min(1.,feature_width/full.shape[1]);big=cv2.resize(full,None,fx=factor,fy=factor);bh,bw=big.shape[:2];mask=cv2.resize((region*(1-graphics)*255).astype(np.uint8),(bw,bh),interpolation=cv2.INTER_NEAREST)
    kp,d=sift.detectAndCompute(cv2.cvtColor(big,cv2.COLOR_BGR2GRAY),mask)
    xy=np.array([k.pt for k in kp],np.float32).reshape(-1,2)*np.array([w/bw,h/bh],np.float32)
    if d is None:return xy,np.empty((0,128),np.float32),np.empty(0,np.float32)
    d=np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1e-12));_,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb));prob=np.exp(-((cr.astype(np.float32)-center[0])**2+(cb.astype(np.float32)-center[1])**2)/(2*17**2)).astype(np.float32)
    near=cv2.boxFilter(prob,-1,(15,15));ij=np.clip(np.rint(xy).astype(int),[0,0],[w-1,h-1]);quality=near[ij[:,1],ij[:,0]]
    return xy,d,quality

def frame_evidence(paths,center,graphics,sift,feature_width=640):
    """Use neighbouring masks only when the image is overexposed and the colour mask collapses."""
    from floor_model import envelope
    def read(i):
        full=cv2.imdecode(np.fromfile(str(paths[i]),np.uint8),1);scale=min(1.,640/full.shape[1]);im=cv2.resize(full,None,fx=scale,fy=scale);mask=envelope(im,center)
        return im,mask,float(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).mean()),scale,full
    fs=[];masks=[];scales=[];flashes=[];prev=None;cache={};replacement={}
    # A flash can persist for several consecutive decoded frames (e.g. repeated
    # frames in a 60 FPS broadcast). Look ahead at most four frames, requiring
    # BOTH a brightness spike and collapsed chroma support, bracketed by
    # similar normally exposed frames. Do not bridge ordinary camera cuts.
    def get(i):
        if i not in cache:cache[i]=read(i)
        return cache[i]
    for i in range(len(paths)):
        cur=get(i);im,mask,luma,scale,full=cur
        if i not in replacement and prev is not None and luma>prev[2]+20 and mask.mean()<.25*prev[1].mean():
            for j in range(i+1,min(len(paths),i+5)):
                nxt=get(j)
                if abs(prev[2]-nxt[2])<10 and nxt[1].mean()>0:
                    burst=[get(k) for k in range(i,j)]
                    if all(x[2]>max(prev[2],nxt[2])+20 and x[1].mean()<.25*min(prev[1].mean(),nxt[1].mean()) for x in burst):
                        recovered=cv2.dilate(prev[1]|nxt[1],np.ones((9,9),np.uint8))
                        for k in range(i,j):replacement[k]=recovered
                    break
                if not (nxt[2]>prev[2]+20 and nxt[1].mean()<.25*prev[1].mean()):break
        if i in replacement:mask=replacement.pop(i);flashes.append(i)
        fs.append(weighted_features(im,mask,graphics,sift,center,full,feature_width));masks.append(mask);scales.append(scale)
        if (i+1)%100==0:print('features',i+1,flush=True)
        prev=cur;cache.pop(i,None)
    return fs,masks,np.array(scales),flashes

def pair(a,b,shape=(360,640)):
    x,da=a[:2];y,db=b[:2]
    if min(len(x),len(y))<20:return None
    bf=cv2.BFMatcher(cv2.NORM_L2);fw=bf.knnMatch(da,db,k=2);bw=bf.knnMatch(db,da,k=1)
    good=[m for m,n in fw if m.distance<.8*n.distance and bw[m.trainIdx][0].trainIdx==m.queryIdx]
    if len(good)<20:return None
    p=x[[m.queryIdx for m in good]];q=y[[m.trainIdx for m in good]]
    # All correspondences remain eligible. The floor confidence only ranks
    # robust hypotheses and selects reliable observations for graph fitting.
    H,m=cv2.findHomography(p,q,cv2.RANSAC,2.,maxIters=1000,confidence=.995)
    if H is None:return None
    conf=np.minimum(a[2][[m.queryIdx for m in good]],b[2][[m.trainIdx for m in good]]) if len(a)>2 and len(b)>2 else np.ones(len(good))
    weight=.25+.75*conf**2
    candidates=[(H,m.ravel().astype(bool))];sel=conf>.48
    if sel.sum()>=12 and np.ptp(p[sel],axis=0).min()>20 and np.ptp(p[sel],axis=0).max()>70:
        h2,_=cv2.findHomography(p[sel],q[sel],cv2.RANSAC,2.,maxIters=1000,confidence=.995)
        if h2 is not None:candidates.append((h2,np.linalg.norm(project(h2,p)-q,axis=1)<2.))
    probes=np.array([[80,140],[560,140],[560,310],[80,310],[320,225]])*np.array([shape[1]/640,shape[0]/360])
    best=None
    for h,m in candidates:
        c=int(m.sum())
        if c<18 or c/len(good)<.35 or np.ptp(p[m],axis=0).min()<25 or np.ptp(p[m],axis=0).max()<80:continue
        r=project(h,probes);ratio=cv2.contourArea(r[:4].astype(np.float32))/cv2.contourArea(probes[:4].astype(np.float32))
        if not np.isfinite(r).all() or np.max(abs(r))>4000 or not cv2.isContourConvex(r[:4].astype(np.float32)) or not .25<ratio<4 or np.linalg.det(h)<0:continue
        score=np.sum(weight[m]);
        if best is None or score>best[0]:best=score,h,m,c
    if best is None:return None
    _,H,m,c=best
    reliable=m&(conf>.48)
    if reliable.sum()>=18 and np.ptp(p[reliable],axis=0).min()>25 and np.ptp(p[reliable],axis=0).max()>80:
        h2,_=cv2.findHomography(p[reliable],q[reliable],0)
        if h2 is not None and np.median(np.linalg.norm(project(h2,p[m])-q[m],axis=1))<2.:
            H=h2;m=reliable
    p,q=p[m],q[m]
    if len(p)>60:
        k=np.linspace(0,len(p)-1,60).astype(int);p,q=p[k],q[k]
    return norm(H),p,q,c


def pair_detail(a,b,shape=(360,640)):
    x,da=a[:2];y,db=b[:2]
    if min(len(x),len(y))<20:return None
    bf=cv2.BFMatcher(cv2.NORM_L2);fw=bf.knnMatch(da,db,k=2);bw=bf.knnMatch(db,da,k=1)
    good=[m for m,n in fw if m.distance<.8*n.distance and bw[m.trainIdx][0].trainIdx==m.queryIdx]
    if len(good)<20:return None
    p=x[[m.queryIdx for m in good]];q=y[[m.trainIdx for m in good]]
    H,m=cv2.findHomography(p,q,cv2.RANSAC,2.,maxIters=1000,confidence=.995)
    if H is None:return None
    if len(a)>2 and len(b)>2:
        qa=a[2][[m.queryIdx for m in good]];qb=b[2][[m.trainIdx for m in good]];conf=np.minimum(qa,qb);weight=.15+.85*conf**2
        candidates=[H];sel=conf>.48
        if sel.sum()>=12 and np.ptp(p[sel],axis=0).min()>20 and np.ptp(p[sel],axis=0).max()>70:
            h2,_=cv2.findHomography(p[sel],q[sel],cv2.RANSAC,2.,maxIters=1000,confidence=.995)
            if h2 is not None:candidates.append(h2)
        best=None
        for h2 in candidates:
            er=np.linalg.norm(project(h2,p)-q,axis=1);ok=er<2.
            if ok.sum()<18:continue
            # Score support on the dominant planar surface; retain some evidence
            # from logos and painted regions with low hardwood probability.
            score=np.sum(weight[ok]);
            if best is None or score>best[0]:best=score,h2,ok
        if best is not None:
            _,H,m=best
            reliable=m&(conf>.48)
            if reliable.sum()>=18 and np.ptp(p[reliable],axis=0).min()>25 and np.ptp(p[reliable],axis=0).max()>80:
                h2,_=cv2.findHomography(p[reliable],q[reliable],0)
                if h2 is not None:H=h2;m=reliable
        m=np.asarray(m).ravel().astype(bool)
    else:m=m.ravel().astype(bool)
    p,q=p[m],q[m];c=len(p)
    if c<18 or c/len(good)<(.20 if len(a)>2 else .35) or np.ptp(p,axis=0).min()<25 or np.ptp(p,axis=0).max()<80:return None
    probes=np.array([[80,140],[560,140],[560,310],[80,310],[320,225]])*np.array([shape[1]/640,shape[0]/360])
    r=project(H,probes);ratio=cv2.contourArea(r[:4].astype(np.float32))/cv2.contourArea(probes[:4].astype(np.float32))
    if not np.isfinite(r).all() or np.max(abs(r))>4000 or not cv2.isContourConvex(r[:4].astype(np.float32)) or not .25<ratio<4 or np.linalg.det(H)<0:return None
    if c>60:
        k=np.linspace(0,c-1,60).astype(int);p,q=p[k],q[k]
    return norm(H),p,q,c


def initialize(n,edges,root=None):
    adj=np.full((n,n),np.inf);np.fill_diagonal(adj,0);lookup={}
    for i,j,H,p,q,c in edges:
        adj[i,j]=adj[j,i]=1+30/c;lookup[i,j]=H
    ds,pre=dijkstra(adj,directed=False,return_predecessors=True);reach=np.isfinite(ds).sum(1)
    if root is None:
        cand=np.flatnonzero(reach==reach.max());root=int(cand[np.argmin(np.sum(np.where(np.isfinite(ds[cand]),ds[cand],0),axis=1))])
    G=np.full((n,3,3),np.nan);G[root]=np.eye(3)
    for j in np.argsort(ds[root]):
        if j==root or not np.isfinite(ds[root,j]):continue
        i=pre[root,j]; H=lookup[i,j] if i<j else np.linalg.inv(lookup[j,i]);G[j]=norm(G[i]@H)
    return G,root

def optimize(G,edges,root,shape):
    from scipy.sparse import csr_matrix
    import time
    h,w=shape; T=np.array([[2/w,0,-1],[0,2/w,-h/w],[0,0,1.]]); Ti=np.linalg.inv(T)
    active=np.flatnonzero(np.isfinite(G[:,0,0])); free=active[active!=root]; idx=np.full(len(G),-1);idx[free]=np.arange(len(free)); base=G.copy()
    base[active]=np.array([norm(T@G[i]@Ti) for i in active]);base[root]=np.eye(3)
    ii=[];jj=[];pp=[];qq=[];weights=[]
    for i,j,H,p,q,c in edges:
        if not np.isfinite(G[[i,j]]).all():continue
        a=project(G[j],p);b=project(G[i],q)
        if np.median(np.linalg.norm(a-b,axis=1))>25:continue
        z=np.c_[p,np.ones(len(p))]@G[j].T;J=(G[j][:2,:2][None]-a[:,:,None]*G[j][2,:2][None,None,:])/z[:,2,None,None]
        weight=np.clip(1/np.sqrt(np.maximum(np.abs(np.linalg.det(J)),.04)),.2,5)
        ii.extend([i]*len(p));jj.extend([j]*len(p));pp.extend(project(T,p));qq.extend(project(T,q));weights.extend(weight)
    if not pp or not len(free):return G,{}
    ii=np.array(ii,int);jj=np.array(jj,int);p=np.c_[pp,np.ones(len(pp))];q=np.c_[qq,np.ones(len(qq))];weight=np.array(weights)*w/2
    x0=base[free].reshape(-1,9)[:,:8].ravel()
    def unpack(x):
        a=base.copy();a[free]=np.c_[x.reshape(-1,8),np.ones(len(free))].reshape(-1,3,3);return a
    def calc(x):
        a=unpack(x);return np.einsum('nij,nj->ni',a[jj],p),np.einsum('nij,nj->ni',a[ii],q)
    def residual(x):
        u,v=calc(x);return ((u[:,:2]/u[:,2:]-v[:,:2]/v[:,2:])*weight[:,None]).ravel()
    rows=[];cols=[];parts=[]
    for nodes in (jj,ii):
        k=np.flatnonzero(nodes!=root);parts.append(k)
        rows.append(np.broadcast_to((2*k[:,None]+np.arange(2))[...,None],(len(k),2,8)).ravel());cols.append(np.broadcast_to((idx[nodes[k],None]*8+np.arange(8))[:,None,:],(len(k),2,8)).ravel())
    rows=np.concatenate(rows);cols=np.concatenate(cols)
    def jac(x):
        u,v=calc(x);data=[]
        for z,pts,k,sgn in ((u,p,parts[0],1),(v,q,parts[1],-1)):
            t=pts[k]/z[k,2,None];a=z[k,:2]/z[k,2,None];D=np.zeros((len(k),2,8));D[:,0,:3]=t;D[:,1,3:6]=t;D[:,:,6:]=-a[:,:,None]*t[:,None,:2];D*=sgn*weight[k,None,None];data.append(D.ravel())
        return csr_matrix((np.concatenate(data),(rows,cols)),shape=(2*len(p),len(x)))
    start=time.perf_counter();before=float(np.median(abs(residual(x0))))
    fit=least_squares(residual,x0,jac=jac,loss='soft_l1',f_scale=1.5,max_nfev=12,tr_options={'maxiter':60},x_scale='jac')
    after=float(np.median(abs(residual(fit.x))));result=G.copy();result[active]=[norm(Ti@a@T) for a in unpack(fit.x)[active]]
    print('joint solve',before,after,'seconds',time.perf_counter()-start,flush=True)
    return result,{'fit_median_before':before,'fit_median_after':after,'optimizer_evaluations':fit.nfev}

def errors(G,edges):
    e=[]
    for i,j,H,p,q,c in edges:
        if np.isfinite(G[[i,j]]).all():e.extend(np.linalg.norm(project(np.linalg.solve(G[i],G[j]),p)-q,axis=1))
    return {'coverage':int(np.isfinite(G[:,0,0]).sum()),'test_points':len(e),'test_median_px':float(np.median(e)) if len(e) else None,'test_p95_px':float(np.percentile(e,95)) if len(e) else None}

def register(paths,center,graphics,out,feature_width=640):
    import os,time,json,pickle
    t=time.perf_counter();shape=graphics.shape;sift=cv2.SIFT_create(nfeatures=2000 if feature_width==640 else 3000,contrastThreshold=.025 if feature_width==640 else .015)
    fs,masks,scales,flashes=frame_evidence(paths,center,graphics,sift,feature_width)
    print('illumination spikes',[i+1 for i in flashes],flush=True)
    np.savez_compressed(out/'floor_masks.npz',masks=np.asarray(masks),scales=scales,flashes=flashes)
    extract_time=time.perf_counter()-t;n=len(paths)
    pairs={(i,i+1) for i in range(n-1)}|{(i,i+4) for i in range(n-4)}
    keys=np.unique(np.r_[np.arange(0,n,8),n-1]);pairs.update((int(i),int(j)) for a,i in enumerate(keys) for j in keys[a+1:a+4]);anchors=keys[::3];pairs.update((int(i),int(j)) for a,i in enumerate(anchors) for j in anchors[a+2:]);test={(i,i+2) for i in range(0,n-2,4)};pairs-=test
    t=time.perf_counter();edges=[];held=[]
    for k,(i,j) in enumerate(sorted(pairs|test)):
        m=(pair if feature_width==640 else pair_detail)(fs[j],fs[i],shape);
        if m is not None and (j-i<=24 or m[3]>=35):(held if (i,j) in test else edges).append((i,j,*m))
        if (k+1)%500==0:print('pairs',k+1,'accepted',len(edges),flush=True)
    match_time=time.perf_counter()-t;print('edges',len(edges),'held',len(held),flush=True)
    with (out/'edges.pkl').open('wb') as f:pickle.dump((edges,held,shape),f)
    initial,root=initialize(n,edges);chain,_=initialize(n,[e for e in edges if e[1]-e[0]==1],root);short,_=initialize(n,[e for e in edges if e[1]-e[0]<=4],root)
    t=time.perf_counter();G,fit=optimize(initial,edges,root,shape);opt_time=time.perf_counter()-t
    results={'feature_width':feature_width,'frames':n,'flash_frames':[i+1 for i in flashes],'root':root+1,'edges':len(edges),'held_edges':len(held),'times_s':{'extract':extract_time,'match':match_time,'optimize':opt_time},'adjacent':errors(chain,held),'short_graph':errors(short,held),'full_graph':errors(initial,held),'optimized':errors(G,held),**fit}
    np.savez(out/'motion_graph.npz',G=G,initial=initial,chain=chain,short=short,root=root,ids=keys,names=[p.name for p in paths]);(out/'motion_report.json').write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True);return G,root,keys
