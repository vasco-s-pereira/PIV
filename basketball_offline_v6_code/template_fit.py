"""Orientation-aware geometric model fitting on a rectified mosaic.
A single hypothesis is selected per visible half to seed the existing joint
feature/marking solve. No arena-specific colours or manual points.
Inspired by Farin model matching and Alemán-Flores line/circle primitives.
"""
import cv2,numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.io import loadmat
from motion import project
from calibrate import WORLD8, BOUNDARY,sample_curves
from mosaic_court import write_image

W,Y=28.6512,15.24

def lookup(a,p,order=1,cval=0):
    return map_coordinates(a,[p[:,1],p[:,0]],order=order,mode='constant',cval=cval,prefilter=False)

def fields(im,valid):
    """Directional ridge evidence for light OR dark narrow painted lines.
    Normal-direction contrast, averaged along the tangent, suppresses isolated
    corners/wood texture. Use colour as well as luminance, not fixed line colour.
    """
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    h,w=valid.shape;yy,xx=np.mgrid[:h,:w].astype(np.float32)
    bank=[];responses=[];inside=cv2.erode(valid.astype(np.uint8),np.ones((15,15),np.uint8))>0
    for a in np.arange(12)*np.pi/12:
        u=np.array([np.cos(a),np.sin(a)]);n=np.array([-u[1],u[0]])
        best=np.zeros((h,w),np.float32)
        for d in (2.,4.,7.):
            plus=cv2.remap(gray,xx+np.float32(n[0]*d),yy+np.float32(n[1]*d),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            minus=cv2.remap(gray,xx-np.float32(n[0]*d),yy-np.float32(n[1]*d),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            r=np.maximum(np.minimum(plus-gray,minus-gray),np.minimum(gray-plus,gray-minus));r=np.maximum(r[:,:,0],.85*np.max(r[:,:,1:],axis=2));best=np.maximum(best,r)
        k=np.zeros((15,15),np.float32);p=np.rint(7-6*u).astype(int);q=np.rint(7+6*u).astype(int);cv2.line(k,tuple(p),tuple(q),1,1);k/=k.sum()
        best=cv2.filter2D(best,-1,k);best[~inside]=0;responses.append(best)
    R=np.array(responses);peak=R.max(0)
    for k in range(12):
        # Adjacent orientations accepted softly; stronger transverse ridges rejected.
        r=R[k];mask=(r>=5)&(r>=.70*peak)&inside
        bank.append(cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5))
    return np.array(bank),peak

def pieces(curves,side):
    idx=3+10*side;cx=5.7912 if side==0 else W-5.7912;x=0 if side==0 else W
    free=curves[idx+3];free=free[free[:,0]>=cx] if side==0 else free[free[:,0]<=cx]
    return [('lane_far',curves[idx]),('lane_near',curves[idx+1]),('free_throw',curves[idx+2]),('free_arc',free),('corner_far',curves[idx+4]),('corner_near',curves[idx+5]),('three_arc',curves[idx+6]),('far_sideline',np.array([[x,0],[W/2,0]])),('near_sideline',np.array([[x,Y],[W/2,Y]])),('baseline',np.array([[x,0],[x,Y]])),('midcourt',curves[1])]

def fit_seeds(model,out,C,lane):
    z=np.load(out/'mosaic.npz');im=z['median'];cov=z['coverage'];curves=loadmat(model,simplify_cells=True)['lines'];S=np.array([[40.,0,90],[0,40.,90],[0,0,1.]])
    shape=(int(W*40+180),int(Y*40+180));A=S@np.linalg.inv(C);rect=cv2.warpPerspective(im,A,shape);valid=cv2.warpPerspective((cov>=2).astype(np.uint8),A,shape,flags=cv2.INTER_NEAREST)>0
    bank,peak=fields(rect,valid);write_image(out/'directional_ridges.jpg',np.uint8(np.clip(peak*5,0,255)))
    selected=[];report=[]
    for side in (0,1):
        origin=np.array([W*.25 if side==0 else W*.75,Y/2]);P0=np.array([[10,0,origin[0]],[0,10,origin[1]],[0,0,1.]])
        groups=[];weights=[];names=[]
        for name,c in pieces(curves,side):
            p=sample_curves([c],.12);q=project(S,p);vis=lookup(valid.astype(np.uint8),q,0)>0
            # Visible portions only, with margin; no forcing hidden boundaries.
            if vis.sum()<8:continue
            p=p[vis];t=np.gradient(sample_curves([c],.12),axis=0)[vis];t/=np.maximum(np.linalg.norm(t,axis=1)[:,None],1e-8)
            groups.append((p,t));names.append(name);weights.append(.55 if name in ('far_sideline','near_sideline','baseline','midcourt') else 1.)
        internal=sum(n in ('lane_far','lane_near','free_throw','free_arc','three_arc') for n in names)
        if internal<3:
            selected.append(lane[4*side:4*side+4]);report.append({'side':side,'status':'not visible'});continue
        pp=np.vstack([g[0] for g in groups]);tt=np.vstack([g[1] for g in groups]);p=(pp-origin)/10;pn=p+tt*.002;ns=np.array([len(g[0]) for g in groups]);ids=np.repeat(np.arange(len(groups)),ns);ww=np.sqrt(np.array(weights)[ids]/ns[ids])*np.sqrt(len(pp)/len(groups))
        def matrix(x):
            return np.array([[1+x[0],x[1],x[2]],[x[3],1+x[4],x[5]],[x[6],x[7],1.]])
        def distances(x):
            M=matrix(x);q=project(M,p)*400+project(S,origin[None])[0];r=project(M,pn)*400+project(S,origin[None])[0];v=r-q
            angle=(np.arctan2(v[:,1],v[:,0])%np.pi)*12/np.pi;lo=np.floor(angle).astype(int)%12;frac=angle-np.floor(angle);hi=(lo+1)%12
            # interpolation between orientation bins preserves smooth local derivatives
            d=np.zeros(len(q));e=d.copy()
            for k in range(12):
                j=lo==k
                if j.any():d[j]=lookup(bank[k],q[j],cval=40)
                j=hi==k
                if j.any():e[j]=lookup(bank[k],q[j],cval=40)
            return np.minimum(d*(1-frac)+e*frac,40)
        def res(x):return np.r_[ww*distances(x), x*np.array([6,8,3,8,6,3,10,10])]
        def cost(x):
            d=distances(x);scores=[float(np.mean(np.exp(-d[ids==k]/5))) for k in range(len(groups))];return float(np.average(scores,weights=weights)),scores
        # All existing geometry is a candidate; do not assume one rectification is exact.
        initial=[np.zeros(8)]
        L=cv2.getPerspectiveTransform(WORLD8[4*side:4*side+4],lane[4*side:4*side+4].astype(np.float32));M=np.linalg.inv(P0)@np.linalg.inv(C)@L@P0;M/=M[2,2];x=M.ravel()[:8]-np.eye(3).ravel()[:8]
        lim=np.array([.30,.18,.23,.18,.30,.18,.20,.20]);initial.append(np.clip(x,-lim*.95,lim*.95))
        # Generic coarse search over translation and horizontal scale; not arena-specific.
        for dx in np.linspace(-.16,.16,9):
            for dy in np.linspace(-.10,.10,5):
                for sx in (-.12,0,.12):
                    x=np.zeros(8);x[[0,2,5]]=[sx,dx,dy];initial.append(x)
        ranked=sorted([(cost(x)[0],x) for x in initial],key=lambda t:-t[0]);best=ranked[0];base_score=cost(initial[1])[0]
        for _,x in ranked[:8]:
            f=least_squares(res,x,bounds=(-lim,lim),loss='soft_l1',f_scale=3,max_nfev=35,diff_step=1e-3);score,_=cost(f.x)
            if score>best[0]:best=score,f.x
        score,x=best;M=C@P0@matrix(x)@np.linalg.inv(P0);new=project(M,WORLD8[4*side:4*side+4]);_,scores=cost(x)
        # Avoid changing an already good seed without positive evidence.
        if score<base_score+.025 or score<.28 or not cv2.isContourConvex(new.astype(np.float32)):
            new=lane[4*side:4*side+4];status='kept original'
        else:status='updated'
        selected.append(new);report.append({'side':side,'status':status,'old_score':base_score,'new_score':score,'scores':dict(zip(names,scores)),'params':x.tolist()})
    print('Directional template fit',report,flush=True)
    return np.vstack(selected).astype(np.float32),report
