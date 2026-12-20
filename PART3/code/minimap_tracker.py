"""Offline tracking-by-detection. Input IDs are never used by tracker."""
import argparse, csv, json, time
from pathlib import Path
import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

L,W=94*.3048,50*.3048

def project(H,p):
    p=np.asarray(p,float).reshape(-1,2); q=np.c_[p,np.ones(len(p))]@H.T
    with np.errstate(divide='ignore',invalid='ignore'): return q[:,:2]/q[:,2:]

def hist(crop,region):
    if crop.size==0: return np.zeros(216+8+8+8,np.float32)
    x0,y0,x1,y1=region; h,w=crop.shape[:2]; a=crop[int(y0*h):max(int(y0*h)+1,int(y1*h)),int(x0*w):max(int(x0*w)+1,int(x1*w))]
    if not a.size: return np.zeros(240,np.float32)
    a=cv2.resize(a,(32,48)); hsv=cv2.cvtColor(a,cv2.COLOR_BGR2HSV); H,S,V=hsv.reshape(-1,3).T.astype(int)
    # Achromatic pixels use a separate hue bin; value distinguishes white and black.
    hb=np.minimum(H//18,9); hb=np.where(S<35,11,hb); sb=np.minimum(S//86,2); vb=np.minimum(V//43,5)
    wt=np.tile(np.exp(-((np.arange(32)-15.5)/13)**2),48)
    def b(x,n):
        a=np.bincount(x,weights=wt,minlength=n).astype(np.float32); return a/max(a.sum(),1e-8)
    j=b((hb*3+sb)*6+vb,216); v=b(V//32,8); s=b(S//32,8); gray=b(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).ravel()//32,8)
    return np.sqrt(np.r_[.4*j,.25*v,.15*s,.20*gray]).astype(np.float32)

TORSO=(.23,.20,.77,.53); FULL=(0,0,1,1); SHORTS=(.23,.49,.77,.73)

def read_detections(path):
    # Deliberately skip column 1 (ground-truth IDs) at the input boundary.
    a=np.loadtxt(path,delimiter=',',usecols=(0,2,3,4,5),ndmin=2)
    if not np.isfinite(a).all() or np.any(a[:,3:]<=0): raise ValueError('Invalid detection geometry')
    if np.any(a[:,0]!=a[:,0].astype(int)): raise ValueError('Non-integer frame numbers')
    rng=np.random.default_rng(42); ids=[]; frames=[]
    for f in np.unique(a[:,0].astype(int)):
        idx=np.flatnonzero(a[:,0]==f); idx=idx[np.lexsort(a[idx,1:5].T[::-1])]; idx=idx[rng.permutation(len(idx))]; ids.extend(idx); frames.extend([f]*len(idx))
    ids=np.array(ids); return np.array(frames),a[ids,1:5],ids

def read_image(path):
    im=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
    if im is None: raise OSError(f'Cannot read {path}')
    return im

def estimate_floor(files):
    # Same centrally weighted 16x16 CrCb histogram as V5 (Wen et al.).
    histogram=np.zeros(256)
    for path in files[::12]:
        im=read_image(path); im=cv2.resize(im,(640,round(im.shape[0]*640/im.shape[1])))
        _,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb)); w=1-np.abs(np.linspace(-1,1,len(cr)))[:,None]
        histogram+=np.bincount((cr.astype(int)//16*16+cb//16).ravel(),weights=np.broadcast_to(w,cr.shape).ravel(),minlength=256)
    i=histogram.argmax();return np.array([i//16,i%16])*16+7.5

def reid_descriptor(crop,center,hog):
    a=cv2.resize(crop,(64,128)); torso=a[22:65,14:50]
    gray=cv2.cvtColor(cv2.resize(torso,(32,32)),cv2.COLOR_BGR2GRAY); v=hog.compute(gray).ravel(); v/=max(np.linalg.norm(v),1e-8)
    hsv=cv2.cvtColor(a,cv2.COLOR_BGR2HSV); H,S,V=hsv.transpose(2,0,1); _,Cr,Cb=cv2.cvtColor(a,cv2.COLOR_BGR2YCrCb).transpose(2,0,1).astype(float)
    # Suppress likely background ONLY in crop appearance descriptors, never in SIFT.
    bg=((H>=5)&(H<=40)&(S>35)&(V>140))|((abs(Cr-center[0])<14)&(abs(Cb-center[1])<14)&(V>115))
    fs=[]
    for lo,hi in [(8,29),(24,63),(57,88),(85,112),(110,128)]:
        z=hsv[lo:hi,12:52].reshape(-1,3).astype(int); z=z[(~bg[lo:hi,12:52]).ravel()]
        if len(z)<20: fs.append(np.zeros(96));continue
        h,s,val=z.T; hb=np.where(s<35,7,np.minimum(h//26,6)); sb=np.minimum(s//86,2); vb=np.minimum(val//64,3)
        b=np.bincount((hb*3+sb)*4+vb,minlength=96); fs.append(np.sqrt(b/b.sum()))
    return np.r_[v,np.concatenate(fs)].astype(np.float32)

def role_features(crop):
    """HSV distribution summaries for top, shorts/trousers and lower body."""
    a=cv2.resize(crop,(48,96)); hsv=cv2.cvtColor(a,cv2.COLOR_BGR2HSV).astype(float); vals=[]
    for lo,hi in [(15,40),(44,67),(60,84)]:
        H,S,V=hsv[lo:hi,14:34].reshape(-1,3).T; g=S<65
        vals.extend([np.quantile(V,.25)/255,np.median(V)/255,np.quantile(V,.75)/255,np.median(S)/255,(V<90).mean(),(V>180).mean(),(g&(V>=90)&(V<=200)).mean(),(g&(V>175)).mean()])
    return np.array(vals,np.float32)

def fit_groups(D,groups=2):
    if groups==2:
        p,c=team_model(D['torso'],2);return p,None,{'method':'torso HSV K-means'}
    # Experimental 3-group model for GENERIC person boxes that include referees.
    X=D['role']; feat=np.c_[X*.35,D['torso']*.8,D['shorts']*.6]; model=KMeans(n_clusters=3,n_init=20,random_state=42).fit(feat)
    stats=np.stack([X[model.labels_==i].mean(0) for i in range(3)]); contrast=stats[:,1]-(stats[:,9]+stats[:,17])/2
    c=int(contrast.argmax()); margin=contrast[c]-np.sort(contrast)[-2]; supported=bool(contrast[c]>.18 and margin>.12 and stats[c,6]>.25 and (stats[c,12]+stats[c,20])/2>.4)
    order=sorted([i for i in range(3) if i!=c],key=lambda i:stats[i,1])+[c] if supported else list(np.argsort(stats[:,1])); centers=model.cluster_centers_[order]
    d=cdist(feat,centers); p=np.exp(-(d-d.min(1,keepdims=True))*8);p/=p.sum(1,keepdims=True)
    return p,2 if supported else None,{'method':'experimental HSV + upper/lower uniform contrast','referee_pattern_supported':supported,'cluster_contrast':contrast[order].tolist(),'upper_neutral_fraction':stats[order,6].tolist(),'lower_dark_fraction':((stats[order,12]+stats[order,20])/2).tolist()}

def prepare(images,homographies,boxes,center=None):
    frames,b,idx=read_detections(boxes); files=sorted((p for p in Path(images).glob('*.jpg') if p.stem.isdigit()),key=lambda p:int(p.stem)); by={int(p.stem):p for p in files}
    if not files:raise ValueError('No numbered JPGs')
    if not set(frames).issubset(by):raise ValueError('Detection frame numbers do not match JPG filenames')
    if center is None:center=estimate_floor(files)
    xy=np.full((len(b),2),np.nan); T=[]; U=[]; F=[]; quality=[]; E=[]; Q=[]; R=[]
    hog=cv2.HOGDescriptor((32,32),(16,16),(8,8),(8,8),9); hd=hog.getDescriptorSize()
    for f in np.unique(frames):
        im=read_image(by[f]); hh,ww=im.shape[:2]; rr=np.flatnonzero(frames==f)
        path=Path(homographies)/f'homography_{by[f].stem}.mat'
        if path.exists():
            H=loadmat(path)['Hc']; xy[rr]=project(H,b[rr,:2]+b[rr,2:]*[.5,1.])
        for k in rr:
            x,y,w,h=b[k]; x0,y0=max(0,int(x)),max(0,int(y)); x1,y1=min(ww,int(x+w)),min(hh,int(y+h)); crop=im[y0:y1,x0:x1]
            if not crop.size: crop=np.zeros((8,8,3),np.uint8)
            T.append(hist(crop,TORSO)); U.append(hist(crop,SHORTS)); F.append(hist(crop,FULL)); quality.append(min(1,w/55)*min(1,h/100))
            R.append(role_features(crop)); E.append(reid_descriptor(crop,center,hog)); ov=max([iou(b[k],b[j]) for j in rr if j!=k]+[0]);Q.append((x>5 and x+w<ww-5 and y+h<hh-5)*max(0,1-ov*2)*min(1,w/80))
    return dict(frames=frames,b=b,idx=idx,xy=xy,torso=np.array(T),shorts=np.array(U),full=np.array(F),quality=np.array(quality),gallery=np.array(E),gallery_quality=np.array(Q),role=np.array(R),hogdim=hd,floor_center=center)

def team_model(feat,groups=2):
    model=KMeans(n_clusters=groups,n_init=10,random_state=42).fit(feat)
    centers=model.cluster_centers_; order=np.argsort((centers[:,216:224]**2)@np.arange(8)); centers=centers[order]
    d=cdist(feat,centers); probs=np.exp(-(d-d.min(1,keepdims=True))*8); probs/=probs.sum(1,keepdims=True)
    return probs,centers

def iou(a,b):
    p=np.maximum(a[:2],b[:2]); q=np.minimum(a[:2]+a[2:],b[:2]+b[2:]); inter=np.maximum(q-p,0).prod(); return inter/max(a[2:].prod()+b[2:].prod()-inter,1)

def adist(a,b): return float(np.linalg.norm(a-b)/np.sqrt(2))

class Track:
    def __init__(self,id,k,D):
        self.id=id; self.indices=[]; self.state=np.r_[D['xy'][k],0.,0.]; self.P=np.diag([.25,.25,4.,4.]); self.last=int(D['frames'][k]); self.app=None; self.team=None; self.gallery=[]; self.update(k,D,initial=True)
    def predict(self,f,fps):
        dt=(f-self.last)/fps; A=np.eye(4); A[:2,2:]=np.eye(2)*dt; q=np.vstack((np.eye(2)*dt*dt/2,np.eye(2)*dt)); return A@self.state,A@self.P@A.T+q@q.T*16
    def update(self,k,D,initial=False,fps=30):
        f=int(D['frames'][k]); pos=D['xy'][k]; app=D['app'][k]; team=D['prob'][k];
        if not initial:
            z,P=self.predict(f,fps); R=np.eye(2)*.10**2; K=P[:,:2]@np.linalg.inv(P[:2,:2]+R); self.state=z+K@(pos-z[:2]); self.P=(np.eye(4)-K@np.eye(4)[:2])@P
        self.last=f; self.indices.append(k); self.app=app.copy() if self.app is None else .85*self.app+.15*app; self.team=team.copy() if self.team is None else .95*self.team+.05*team; self.gallery.append(app); self.gallery=self.gallery[-20:]

def assign(cost,limit):
    if not cost.size: return []
    n,m=cost.shape; aug=np.full((n,m+n),limit); aug[:,:m]=cost; a,b=linear_sum_assignment(aug); return [(i,j) for i,j in zip(a,b) if j<m and cost[i,j]<limit]

def track(D,mode='iou_hybrid',fps=30,max_age=12,weight=.28):
    out=np.full(len(D['frames']),-1,int); tracks=[]; nextid=1
    for f in np.unique(D['frames']):
        ks=np.flatnonzero((D['frames']==f)&np.isfinite(D['xy']).all(1)); active=[t for t in tracks if f-t.last<=max_age]; costs=np.full((len(active),len(ks)),1e3)
        for i,t in enumerate(active):
            pred,P=t.predict(f,fps); gap=f-t.last; last=t.indices[-1]; gate=.65+8*gap/fps
            for j,k in enumerate(ks):
                dp=np.linalg.norm(D['xy'][k]-pred[:2]); ip=iou(D['b'][last],D['b'][k]);
                if mode=='iou':
                    if ip>.05:costs[i,j]=1-ip
                    continue
                if dp>gate and (ip<.2 or gap>2):continue
                dc=min(dp/gate,2.); di=1-ip if gap<=2 else .5
                if mode=='iou_hybrid':
                    app=.65*adist(t.app,D['app'][k])+.35*min(adist(a,D['app'][k]) for a in t.gallery[::3]); team=1-float(t.team@D['prob'][k]); cost=.72*(1-ip if gap<=3 else .65)+.18*dc+.10*app+.05*team
                elif mode=='motion': cost=.75*dc+.25*di
                else:
                    app=.65*adist(t.app,D['app'][k])+.35*min(adist(a,D['app'][k]) for a in t.gallery[::3]); team=1-float(t.team@D['prob'][k]); cost=(.75-weight/2)*dc+(.25-weight/2)*di+weight*app+.08*team
                costs[i,j]=cost
        assigned=set()
        for i,j in assign(costs,.95):
            t=active[i]; k=ks[j]; t.update(k,D,fps=fps); out[k]=t.id; assigned.add(j)
        for j,k in enumerate(ks):
            if j not in assigned:
                t=Track(nextid,k,D); tracks.append(t); out[k]=nextid;nextid+=1
    return out,tracks

def stitch(D,out,tracks,fps=30,limit=.64,max_gap=180,app_weight=.6):
    # Tracklets form a time-ordered DAG. Solve global one-to-one end/start links.
    n=len(tracks); c=np.full((n,n),1e3); desc=[]
    for t in tracks:
        z=np.array(t.indices); p=D['prob'][z].mean(0); a=np.median(D['app'][z],axis=0); a/=max(np.linalg.norm(a),1e-9); desc.append((z,p,a))
    for i,(a,pa,aa) in enumerate(desc):
        for j,(b,pb,ab) in enumerate(desc):
            gap=D['frames'][b[0]]-D['frames'][a[-1]]
            if gap<1 or gap>max_gap:continue
            dist=np.linalg.norm(D['xy'][a[-1]]-D['xy'][b[0]]); maxdist=.7+9*gap/fps
            if dist>maxdist:continue
            # Compare entire tracklet and endpoint appearance, with soft team compatibility.
            ap=adist(aa,ab); ep=cdist(D['app'][a[-min(15,len(a)):]],D['app'][b[:min(15,len(b))]])/np.sqrt(2); ap=.65*ap+.35*np.quantile(ep,.2)
            team=1-pa@pb; cost=app_weight*ap+.20*team+.18*dist/maxdist+.08*gap/max_gap
            c[i,j]=cost
    pairs=assign(c,limit); parent={tracks[j].id:tracks[i].id for i,j in pairs}; result=out.copy()
    for t in tracks:
        a=t.id
        while a in parent:a=parent[a]
        result[out==t.id]=a
    # re-number in first appearance order
    mapping={v:i+1 for i,v in enumerate(dict.fromkeys(result[result>=0]))}; result=np.array([mapping.get(v,-1) for v in result]); return result,[(tracks[i].id,tracks[j].id,float(c[i,j])) for i,j in pairs]

def consensus(D,ids):
    lab=np.argmax(D['prob'],axis=1); confidence=np.max(D['prob'],axis=1)
    for t in np.unique(ids[ids>=0]):
        a=ids==t; p=np.average(D['prob'][a],axis=0,weights=D['quality'][a]); lab[a]=p.argmax();confidence[a]=p.max()
    return lab,confidence

def evaluate(frames,ids,gt):
    valid=ids>=0; g=np.unique(gt); p=np.unique(ids[valid]); mat=np.zeros((len(g),len(p)),int); gm={x:i for i,x in enumerate(g)}; pm={x:i for i,x in enumerate(p)}
    for a,b in zip(gt[valid],ids[valid]):mat[gm[a],pm[b]]+=1
    r,c=linear_sum_assignment(-mat); tp=mat[r,c].sum(); last={}; lastf={}; switches=0; gap_switch=0
    for f,gid,pid in zip(frames,gt,ids):
        if pid<0:continue
        if gid in last and last[gid]!=pid:
            switches+=1;gap_switch+=f-lastf[gid]>1
        last[gid]=pid;lastf[gid]=f
    return dict(IDF1=float(2*tp/(len(gt)+valid.sum())),IDTP=int(tp),ID_switches=int(switches),gap_switches=int(gap_switch),tracks=len(p),coverage=int(valid.sum()),mapping={int(p[j]):int(g[i]) for i,j in zip(r,c)})

def gallery_stitch(D,out,tracks,E,Q,hogdim,fps=30,limit=.48,max_gap=180):
    n=len(tracks); c=np.full((n,n),1e3); desc=[]
    for t in tracks:
        z=np.array(t.indices); p=D['prob'][z].mean(0); a=z[Q[z]>.3];
        if len(a)<5:a=z[np.argsort(Q[z])[-min(20,len(z)):]]
        a=a[np.linspace(0,len(a)-1,min(60,len(a)),dtype=int)]
        desc.append((z,p,a))
    for i,(a,pa,ag) in enumerate(desc):
        for j,(b,pb,bg) in enumerate(desc):
            gap=D['frames'][b[0]]-D['frames'][a[-1]]
            if gap<1 or gap>max_gap:continue
            dist=np.linalg.norm(D['xy'][a[-1]]-D['xy'][b[0]]); maxdist=.7+9*gap/fps
            if dist>maxdist:continue
            # Compare diverse clean views, not only the often clipped exit/re-entry crop.
            def nearest(s):
                d=cdist(E[ag,s],E[bg,s])/np.sqrt(2);return (np.median(d.min(0))+np.median(d.min(1)))/2
            texture=nearest(slice(0,hogdim)); parts=np.array([nearest(slice(hogdim+96*k,hogdim+96*(k+1))) for k in range(5)])
            app=.15*texture+.85*np.dot(parts,[.15,.25,.20,.20,.20]); team=1-pa@pb
            if pa.max()>.75 and pb.max()>.75 and pa.argmax()!=pb.argmax():continue
            c[i,j]=.68*app+.17*team+.10*dist/maxdist+.05*gap/max_gap
    pairs=assign(c,limit); parent={tracks[j].id:tracks[i].id for i,j in pairs}; result=out.copy()
    for t in tracks:
        a=t.id
        while a in parent:a=parent[a]
        result[out==t.id]=a
    mapping={v:i+1 for i,v in enumerate(dict.fromkeys(result[result>=0]))}; result=np.array([mapping.get(v,-1) for v in result]); return result,[(tracks[i].id,tracks[j].id,float(c[i,j])) for i,j in pairs]
