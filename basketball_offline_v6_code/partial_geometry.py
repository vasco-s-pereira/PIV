"""One visible lane initialization, classical model-line assignment (Farin).
Require independent visible arc and boundary evidence; reject ambiguous hypotheses.
Assumes conventional sideline broadcast, far sideline is y=0. No paint colour required.
"""
import cv2,numpy as np
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from motion import project,norm
from calibrate import WORLD8,BOUNDARY,line_segments,homogeneous_lines,intersect,sample_curves
from line_geometry import merge_segments
from mosaic_court import write_image

def candidates(s,shape):
    h,w=shape;l=homogeneous_lines(s);v=s[:,1]-s[:,0];length=np.linalg.norm(v,axis=1);mid=s.mean(1);lo=s[:,:,0].min(1);hi=s[:,:,0].max(1)
    hz=np.flatnonzero((abs(v[:,1])<.25*abs(v[:,0]))&(length>.075*w));hz=hz[np.argsort(length[hz])[-24:]]
    tr=np.flatnonzero((abs(v[:,1])>.28*abs(v[:,0]))&(length>max(25,.07*h)));tr=tr[np.argsort(length[tr])[-60:]]
    out=[]
    for i in hz:
        for j in hz:
            if i==j:continue
            overlap=min(hi[i],hi[j])-max(lo[i],lo[j]);
            if overlap<.25*min(length[i],length[j]):continue
            x=(mid[i,0]+mid[j,0])/2;y1=-(l[i,0]*x+l[i,2])/l[i,1];y2=-(l[j,0]*x+l[j,2])/l[j,1]
            if not max(18,.07*h)<y2-y1<.36*h:continue
            ends=[[],[]]
            for k in tr:
                p=intersect(l[i],l[k]);q=intersect(l[j],l[k]);r=np.array([p,q]);
                if not np.isfinite(r).all() or not ((r[:,0]>-.12*w)&(r[:,0]<1.12*w)&(r[:,1]>-.12*h)&(r[:,1]<1.12*h)).all():continue
                for e,target in enumerate(([lo[i],lo[j]],[hi[i],hi[j]])):
                    d=np.mean(abs(r[:,0]-target))
                    if d<.16*w:ends[e].append((d-.04*length[k],p,q,k))
            for sl,pl,ql,kl in sorted(ends[0],key=lambda x:x[0])[:5]:
                for sr,pr,qr,kr in sorted(ends[1],key=lambda x:x[0])[:5]:
                    if kl==kr:continue
                    width=(pr[0]-pl[0]+qr[0]-ql[0])/2
                    if not .11*w<width<.8*w:continue
                    p=np.array([pl,pr,qr,ql],np.float32)
                    if not cv2.isContourConvex(p):continue
                    out.append((sl+sr-.05*(length[i]+length[j]),p))
    out.sort(key=lambda t:t[0]);keep=[]
    for score,p in out:
        if all(np.mean(np.linalg.norm(p-q,axis=1))>5 for q in keep):keep.append(p)
        if len(keep)>=180:break
    return keep

def fit_partial(model,out):
    z=np.load(out/'mosaic.npz');im=z['median'];cov=z['coverage'];m=z['consensus'];h,w=m.shape;curves=loadmat(model,simplify_cells=True)['lines'];s=merge_segments(line_segments(im,25),angle=3,distance=4,gap=25)
    if len(s)<4:raise RuntimeError('No sufficient straight markings for partial calibration')
    cands=candidates(s,m.shape);print('Partial lane hypotheses',len(cands),flush=True)
    if not cands:raise RuntimeError('No visible lane quadrangle')
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);black=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((9,9),np.uint8));white=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8));valid=cv2.erode((cov>=2).astype(np.uint8),np.ones((7,7),np.uint8))>0
    ridge=((black>15)|(white>25))&valid;dt=cv2.distanceTransform((~ridge).astype(np.uint8),cv2.DIST_L2,5)
    def lookup(a,xy,order=1,cval=0):return map_coordinates(a,[xy[:,1],xy[:,0]],order=order,mode='constant',cval=cval)
    # Baselines are boundaries, not arbitrary line segments. Test hardwood on the
    # inside and a contrasting apron or end of visible support on the outside.
    center=np.load(out/'floor_center.npy') if (out/'floor_center.npy').exists() else None
    if center is None:raise RuntimeError('Missing clip colour model for partial boundary validation')
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb).astype(np.float32)
    chroma=np.exp(-((lab[:,:,1]-center[0])**2+(lab[:,:,2]-center[1])**2)/(2*16**2)).astype(np.float32)
    def baseline_support(H,side):
        x=0 if side==0 else 28.6512;sgn=1 if side==0 else -1
        y=np.r_[np.linspace(.4,4.7,30),np.linspace(10.55,14.85,30)]
        world=np.c_[np.full(len(y),x),y];a=project(H,world+np.array([.35*sgn,0.]));b=project(H,world-np.array([.35*sgn,0.]))
        ok=(a[:,0]>3)&(a[:,0]<w-3)&(a[:,1]>3)&(a[:,1]<h-3)&(b[:,0]>3)&(b[:,0]<w-3)&(b[:,1]>3)&(b[:,1]<h-3)&(lookup(cov,a,0)>1)
        if ok.sum()<8:return 0.
        inner=lookup(chroma,a[ok]);outer=lookup(chroma,b[ok]);d=inner-outer
        return float(np.mean(np.clip(d,0,1))*np.sqrt(np.mean((d>.15)&(inner>.4))))
    groups={}
    for side in (0,1):
        x=0 if side==0 else 28.6512;idx=3+10*side;free=curves[idx+3];free=free[free[:,0]>=5.7912] if side==0 else free[free[:,0]<=22.86]
        pieces={'lane_far':curves[idx],'lane_near':curves[idx+1],'free_throw':curves[idx+2],'free_arc':free,'three_arc':curves[idx+6],'baseline':np.array([[x,0],[x,15.24]]),'far_sideline':np.array([[x,0],[14.3256,0]]),'near_sideline':np.array([[x,15.24],[14.3256,15.24]]),'midcourt':curves[1]}
        groups[side]={k:sample_curves([v],.12) for k,v in pieces.items()}
    def score(H,side):
        c=project(H,BOUNDARY);d=np.c_[BOUNDARY,np.ones(4)]@H[2]
        if not np.isfinite(c).all() or not (np.all(d>0) or np.all(d<0)) or not cv2.isContourConvex(c.astype(np.float32)):return None
        if min(c[1,0]-c[0,0],c[2,0]-c[3,0])<.8*w or c[3,1]-c[0,1]<.15*h or c[2,1]-c[1,1]<.15*h:return None
        scores={};visibles={}
        for name,pts in groups[side].items():
            q=project(H,pts);vis=lookup(cov,q,0)>1
            if vis.sum()<8:continue
            d=lookup(dt,q[vis],1,25);scores[name]=float(np.mean(np.exp(-d/3)));visibles[name]=float(vis.mean())
        # Require a full lane plus independent arc and boundary observations. Abstain otherwise.
        needed=['lane_far','lane_near','free_throw','free_arc','three_arc','baseline']
        if any(k not in scores for k in needed):return None
        if min(visibles[k] for k in needed[:5])<.30:return None
        boundary=baseline_support(H,side)
        if boundary<.12:return None
        if min(scores[k] for k in needed[:3])<.22 or min(scores[k] for k in needed[3:5])<.18 or scores['baseline']<.18:return None
        if max(scores.get('far_sideline',0),scores.get('near_sideline',0))<.18:return None
        val=np.mean([scores[k] for k in needed]+[max(scores.get('far_sideline',0),scores.get('near_sideline',0))])
        scores['baseline_chroma_support']=boundary
        return float(val*(.75+.25*min(boundary/.5,1))),scores
    ranked=[]
    for p in cands:
        for side in (0,1):
            H=cv2.getPerspectiveTransform(WORLD8[4*side:4*side+4],p);v=score(H,side)
            if v:ranked.append((v[0],H,p,side,v[1]))
    if not ranked:raise RuntimeError('No partial hypothesis supported by lane, arcs and boundary')
    ranked.sort(key=lambda a:-a[0]);refined=[]
    for initial,H,p,side,_ in ranked[:8]:
        gp=groups[side];pts=[]
        for name in ['lane_far','lane_near','free_throw','free_arc','three_arc','baseline','far_sideline','near_sideline']:
            x=gp[name];q=project(H,x);ok=lookup(cov,q,0)>1
            if ok.sum()>=8:pts.extend(x[ok][::max(1,int(ok.sum()/50))])
        pts=np.asarray(pts);world=WORLD8[4*side:4*side+4];x0=p.ravel();lim=np.tile([12.,8.],4)
        def unpack(x):return cv2.getPerspectiveTransform(world,x.reshape(4,2).astype(np.float32))
        def resid(x):return np.r_[np.minimum(lookup(dt,project(unpack(x),pts),1,25),25),.25*(x-x0)]
        f=least_squares(resid,x0,bounds=(x0-lim,x0+lim),loss='soft_l1',f_scale=2,max_nfev=25,diff_step=1e-4);M=unpack(f.x);v=score(M,side)
        if v:refined.append((v[0],M,f.x.reshape(4,2),side,v[1]))
    ranked+=refined;ranked.sort(key=lambda a:-a[0]);v,H,p,side,scores=ranked[0]
    # Reject competing substantially different metric placements with near-equal support.
    for v2,H2,_,side2,_ in ranked[1:]:
        if v2<v-.025:break
        if side2!=side or np.mean(np.linalg.norm(project(H2,WORLD8[side*4:side*4+4])-project(H,WORLD8[side*4:side*4+4]),axis=1))>18:raise RuntimeError('Ambiguous partial court model hypotheses; use a calibrated reference')
    if v<.35:raise RuntimeError('Weak partial calibration score; use a calibrated reference')
    lane=project(H,WORLD8).astype(np.float32);np.savez(out/'calibration.npz',world_to_mosaic=H,score=v,lane_points=lane,world8=WORLD8,mode='partial_geometry',side=side)
    overlay=im.copy()
    for c in curves:
        q=project(H,c)
        if np.isfinite(q).all() and abs(q).max()<100000:cv2.polylines(overlay,[np.rint(q).astype(np.int32)],False,(0,255,0),2,cv2.LINE_AA)
    write_image(out/'court_model_overlay.jpg',overlay);print('Partial score',v,'side',side,'markings',scores,flush=True)
    return H
