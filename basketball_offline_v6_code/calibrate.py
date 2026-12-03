"""Geometry-only full-court initializer from straight line configurations.
Farin et al. (2004): search line/model correspondences and score projected model.
Our implementation assumes a reconstructed sideline view, not a particular paint colour.
"""
from pathlib import Path
import cv2,numpy as np
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from motion import project,norm
from line_geometry import merge_segments
from mosaic_court import write_image

WORLD8=np.array([[0,17],[19,17],[19,33],[0,33],[75,17],[94,17],[94,33],[75,33]],np.float32)*.3048
BOUNDARY=np.array([[0,0],[94,0],[94,50],[0,50]],np.float32)*.3048

def sample_curves(curves,spacing=.20):
    result=[]
    for c in curves:
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        if dist[-1]<1e-8:continue
        t=np.linspace(0,dist[-1],max(3,int(np.ceil(dist[-1]/spacing))+1));result.extend(np.c_[np.interp(t,dist,c[:,0]),np.interp(t,dist,c[:,1])])
    return np.asarray(result)

def line_segments(im,min_length=25):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    raw=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:return np.empty((0,2,2))
    s=raw.reshape(-1,2,2);return s[np.linalg.norm(s[:,1]-s[:,0],axis=1)>=min_length].astype(float)

def homogeneous_lines(s):
    l=np.cross(np.c_[s[:,0],np.ones(len(s))],np.c_[s[:,1],np.ones(len(s))]);return l/np.linalg.norm(l[:,:2],axis=1)[:,None]

def intersect(a,b):
    p=np.cross(a,b);return p[:2]/p[2] if abs(p[2])>1e-8 else np.array([np.nan,np.nan])

def lane_hypotheses(s,shape,side):
    h,w=shape;l=homogeneous_lines(s);mid=s.mean(1);v=s[:,1]-s[:,0];length=np.linalg.norm(v,axis=1)
    # Mirror coordinates for the right end so that the lane's inner edge is always to the right.
    a=s.copy();a[:,:,0]=s[:,:,0] if side==0 else w-s[:,:,0]
    xm=a[:,:,0].mean(1);lo=a[:,:,0].min(1);hi=a[:,:,0].max(1);horizontal=abs(v[:,1])<.18*abs(v[:,0]);
    horiz=np.flatnonzero(horizontal&(length>.105*w)&(xm<.38*w)&(hi>.18*w)&(hi<.48*w));horiz=horiz[np.argsort(length[horiz])[-16:]]
    trans=np.flatnonzero((~horizontal)&(length>max(25,.075*h))&(xm<.45*w));trans=trans[np.argsort(length[trans])[-65:]]
    cands=[]
    for i in horiz:
        for j in horiz:
            if i==j:continue
            # Compare at the common x position; the far line lies above the near line.
            refx=(s[i,:,0].mean()+s[j,:,0].mean())/2
            y1=-(l[i,0]*refx+l[i,2])/l[i,1];y2=-(l[j,0]*refx+l[j,2])/l[j,1]
            if not .075*h<y2-y1<.27*h:continue
            if abs(hi[i]-hi[j])>.10*w or abs(lo[i]-lo[j])>.17*w:continue
            inner=[];outer=[]
            for k in trans:
                p=intersect(l[i],l[k]);q=intersect(l[j],l[k]);r=np.array([p,q]);
                if not np.isfinite(r).all():continue
                xx=r[:,0] if side==0 else w-r[:,0]
                # Crossing must be near the relevant ends of both lane boundaries.
                di=np.mean(abs(xx-[hi[i],hi[j]]));do=np.mean(abs(xx-[lo[i],lo[j]]))
                if di<.065*w and min(xx)>.17*w and max(xx)<.47*w:
                    # Visible free-throw segment must lie between the lane sides.
                    fitdist=np.linalg.norm(mid[k]-r.mean(0));inner.append((di+.25*fitdist,p,q,k))
                if do<.13*w and max(xx)<.29*w and min(xx)>-.04*w:
                    outer.append((do-.04*length[k],p,q,k))
            for si,pi,qi,k in sorted(inner,key=lambda a:a[0])[:5]:
                for so,po,qo,b in sorted(outer,key=lambda a:a[0])[:5]:
                    if k==b:continue
                    width=(abs(pi[0]-po[0])+abs(qi[0]-qo[0]))/2
                    if not .12*w<width<.32*w:continue
                    pts=np.array([po,pi,qi,qo] if side==0 else [pi,po,qo,qi],np.float32)
                    if not cv2.isContourConvex(pts):continue
                    cost=si+so+.12*abs(hi[i]-hi[j])-.06*(length[i]+length[j]);cands.append((cost,pts))
    cands.sort(key=lambda t:t[0]);out=[]
    for _,p in cands:
        if all(np.mean(np.linalg.norm(p-q,axis=1))>5 for q in out):out.append(p)
        if len(out)==40:break
    return out

def fit_model(model,out):
    z=np.load(out/'mosaic.npz');im=z['median'];m=z['consensus'];cov=z['coverage'];h,w=m.shape;curves=loadmat(model,simplify_cells=True)['lines'];samples=sample_curves(curves,.25)
    raw=line_segments(im,30);s=merge_segments(raw,angle=3,distance=4,gap=50)
    # Include long consensus Hough segments to bridge occluded baselines; LSD captures the actual stripe edges.
    raw=cv2.HoughLinesP(m*255,1,np.pi/360,35,minLineLength=65,maxLineGap=25)
    if raw is not None:
        hh=merge_segments(raw.reshape(-1,2,2),angle=2,distance=4,gap=40);v=hh[:,1]-hh[:,0];s=np.concatenate([s,hh[(abs(v[:,1])>.2*abs(v[:,0]))&(np.linalg.norm(v,axis=1)>100)]])
    left=lane_hypotheses(s,m.shape,0);right=lane_hypotheses(s,m.shape,1);print('geometry lane candidates',len(left),len(right),flush=True)
    if not left or not right:raise RuntimeError('Insufficient geometric lane evidence for a full-court fit; partial views need a calibrated reference')
    dt=cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);black=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((11,11),np.uint8));white=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((11,11),np.uint8));ridge=((black>15)|(white>25))&(cv2.erode((cov>2).astype(np.uint8),np.ones((7,7),np.uint8))>0);local_dt=cv2.distanceTransform((~ridge).astype(np.uint8),cv2.DIST_L2,5)
    center=np.load(out/'floor_center.npy');_,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb));core=((np.hypot(cr.astype(float)-center[0],cb.astype(float)-center[1])<24)&(cov>2)).astype(np.uint8)
    core=cv2.morphologyEx(core,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    band=[]
    for x in range(int(.27*w),int(.77*w),max(1,int(w/80))):
        yy=np.flatnonzero(core[:,x]);
        if len(yy)>30:band.append([x,*np.quantile(yy,[.05,.95])])
    band=np.asarray(band)
    if band.ndim!=2 or len(band)<5:raise RuntimeError('Insufficient observed floor boundary for full-court fit')
    def boundary_error(H):
        c=project(H,BOUNDARY);x=band[:,0];top=np.interp(x,c[:2,0],c[:2,1]);bot=np.interp(x,c[[3,2],0],c[[3,2],1]);return np.r_[top-band[:,1],.6*(bot-band[:,2])]

    def score(H):
        c=project(H,BOUNDARY);d=np.c_[BOUNDARY,np.ones(4)]@H[2]
        if not np.isfinite(c).all() or not (np.all(d>0) or np.all(d<0)) or not cv2.isContourConvex(c.astype(np.float32)):return -1
        if min(c[1,0]-c[0,0],c[2,0]-c[3,0])<.45*w or max(c[0,0],c[3,0])>.4*w or min(c[1,0],c[2,0])<.6*w:return -1
        if c[:,0].min()<-.25*w or c[:,0].max()>1.25*w or c[:,1].min()<-.5*h or c[:,1].max()>1.6*h:return -1
        if min(c[3,1]-c[0,1],c[2,1]-c[1,1])<.2*h:return -1
        p=project(H,samples);visible=map_coordinates(cov,[p[:,1],p[:,0]],order=0,mode='constant',cval=0)>2
        if visible.mean()<.48:return -1
        d=map_coordinates(dt,[p[visible,1],p[visible,0]],order=1,mode='constant',cval=30)
        return float(np.mean(np.exp(-d/4))*visible.mean()**.35*np.exp(-np.median(abs(boundary_error(H)))/22))
    # Score each lane against its own surrounding geometry rather than assuming a distortion-free mosaic.
    # Use sidelines, baseline and three-point/free-throw arcs as additional evidence.
    def local_rank(candidates,side):
        world=WORLD8[side*4:side*4+4];cur=curves[3:13] if side==0 else curves[13:23]
        x0=0 if side==0 else 28.6512;x1=14.3256
        extra=[np.array([[x0,0],[x1,0]]),np.array([[x0,15.24],[x1,15.24]]),np.array([[x0,0],[x0,15.24]])]
        # Avoid forcing the invisible restricted area and dashed circle portions.
        # Fit lane lines and the actual solid outside free-throw semicircle, 3pt arc, and boundaries.
        free=cur[3];free=free[free[:,0]>=5.7912] if side==0 else free[free[:,0]<=22.86]
        pieces=list(cur[:3])+[free,cur[4],cur[5],cur[6]]+extra
        groups=[sample_curves([c],.12) for c in pieces];pts=np.vstack(groups);results=[]
        for p in candidates:
            H=cv2.getPerspectiveTransform(world,p);q=project(H,pts);vis=map_coordinates(cov,[q[:,1],q[:,0]],order=0,mode='constant',cval=0)>2
            if vis.mean()<.4:continue
            v=map_coordinates(local_dt,[q[vis,1],q[vis,0]],order=1,mode='constant',cval=30)
            corners=project(H,np.array([[x0,0],[x1,0],[x1,15.24],[x0,15.24]]));
            if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):continue
            # Boundary penalty only near this half, not across the distorted other half.
            sel=band[(band[:,0]<w*.48) if side==0 else (band[:,0]>w*.58)]
            if len(sel):
                top=np.interp(sel[:,0],np.sort(corners[:2,0]),corners[:2,1][np.argsort(corners[:2,0])]);bot=np.interp(sel[:,0],np.sort(corners[2:,0]),corners[2:,1][np.argsort(corners[2:,0])]);pen=np.median(abs(top-sel[:,1]))+.5*np.median(abs(bot-sel[:,2]))
            else:pen=0
            # Individual marking scores avoid letting the long sidelines dominate short lane sides.
            scores=[]
            for gp in groups:
                x=project(H,gp);ok=map_coordinates(cov,[x[:,1],x[:,0]],order=0,mode='constant',cval=0)>2
                if ok.sum()>=6:scores.append(np.mean(np.exp(-map_coordinates(local_dt,[x[ok,1],x[ok,0]],order=1,mode='constant',cval=30)/3)))
            score=np.mean(scores)*vis.mean()**.3*np.exp(-pen/25);results.append((score,p,H))
        results.sort(key=lambda t:-t[0]);refined=[]
        for score,p,H in results[:8]:
            x0=p.ravel();q=project(H,pts);vis=map_coordinates(cov,[q[:,1],q[:,0]],order=0,mode='constant',cval=0)>2;sel=pts[vis];lim=np.tile([22.,12.],4)
            def unpack(x):return cv2.getPerspectiveTransform(world,x.reshape(4,2).astype(np.float32))
            def resid(x):
                q=project(unpack(x),sel);d=map_coordinates(local_dt,[q[:,1],q[:,0]],order=1,mode='constant',cval=25);return np.r_[np.minimum(d,25),.12*(x-x0)]
            f=least_squares(resid,x0,bounds=(x0-lim,x0+lim),loss='soft_l1',f_scale=2,max_nfev=35,diff_step=1e-4);H2=unpack(f.x);r=np.median(abs(resid(f.x)));refined.append((score*np.exp(-r/6),f.x.reshape(4,2).astype(np.float32),H2))
        refined.sort(key=lambda t:-t[0]);return refined
    L=local_rank(left,0);R=local_rank(right,1)
    if not L or not R:raise RuntimeError('No valid local lane configuration')
    print('local scores',L[0][0],R[0][0],flush=True)
    if min(L[0][0],R[0][0])<.10:raise RuntimeError('One end lacks independent geometric evidence for full-court calibration')
    local_points=np.vstack([L[0][1],R[0][1]])
    # Fit a single initial homography; retain both independent geometric observations for the joint solve.
    left=[x[1] for x in L[:5]];right=[x[1] for x in R[:5]]
    candidates=[]
    for l in left:
        for r in right:
            p=np.vstack([l,r]);H,_=cv2.findHomography(WORLD8,p,0)
            if H is None:continue
            v=score(H)
            if v>0:candidates.append((v*np.exp(-np.mean(np.linalg.norm(project(H,WORLD8)-p,axis=1))/60),H,p))
    if not candidates:raise RuntimeError('No nondegenerate full-court hypothesis')
    candidates.sort(key=lambda a:-a[0]);best=candidates[0]
    for _,H,p in candidates[:6]:
        x0=project(H,BOUNDARY).ravel();lim=np.tile([45.,18.],4)
        def unpack(x):return cv2.getPerspectiveTransform(BOUNDARY,x.reshape(4,2).astype(np.float32))
        points=project(H,samples);visible=map_coordinates(cov,[points[:,1],points[:,0]],order=0,mode='constant',cval=0)>2;pts=samples[visible]
        def res(x):
            M=unpack(x);q=project(M,pts);d=map_coordinates(dt,[q[:,1],q[:,0]],order=1,mode='constant',cval=30)
            return np.r_[np.minimum(d,30),.1*(x-x0),(project(M,WORLD8)-p).ravel(),boundary_error(M)*.7]
        f=least_squares(res,x0,bounds=(x0-lim,x0+lim),loss='soft_l1',f_scale=3,max_nfev=35,diff_step=1e-4);M=unpack(f.x);v=score(M)*np.exp(-np.mean(np.linalg.norm(project(M,WORLD8)-p,axis=1))/60)
        if v>best[0]:best=v,M,p
    v,H,p=best;print('geometry score',v,'hypotheses',len(candidates),flush=True)
    if v<.08:raise RuntimeError('Weak full-court geometry score; try partial calibration')
    np.savez(out/'calibration.npz',world_to_mosaic=H,score=v,lane_points=local_points,world8=WORLD8)
    overlay=im.copy()
    for c in curves:cv2.polylines(overlay,[np.rint(project(H,c)).astype(np.int32)],False,(0,255,0),2,cv2.LINE_AA)
    for point in local_points:cv2.circle(overlay,tuple(point.astype(int)),5,(255,0,255),-1)
    write_image(out/'court_model_overlay.jpg',overlay);write_image(out/'court_rectified.jpg',cv2.warpPerspective(im,np.diag([55,55,1])@np.linalg.inv(H),(1576,838)))
    return H

if __name__=='__main__':
    import sys
    cv2.setNumThreads(3);fit_model(Path(sys.argv[1]),Path(sys.argv[2]))
