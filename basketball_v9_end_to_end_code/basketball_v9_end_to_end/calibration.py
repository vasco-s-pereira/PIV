"""One visible-marking template fit, with increasing geometric freedom.
No required landmark, arena-specific seed, or frame-wise correction.
"""
import cv2
from itertools import combinations
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
from geometry import project

W,Y=28.6512,15.24
CORNERS=np.float32([[0,0],[W,0],[W,Y],[0,Y]])
CENTER=np.array([W/2,Y/2])
RADIUS=W/2


def model_samples(curves):
    """Solid, normally visible court markings; no dashed semicircles or restricted area."""
    lines=[(np.array([a,b]),1.) for a,b in zip(CORNERS,np.roll(CORNERS,-1,axis=0))]
    lines.extend([(curves[1],1.),(curves[2],.55)])
    for i,side in [(3,0),(13,1)]:
        lines.extend((curves[i+k],1.) for k in (0,1,2,4,5,6))
        c=curves[i+3];c=c[c[:,0]>=5.7912] if side==0 else c[c[:,0]<=W-5.7912]
        lines.append((c,.8))
    points=[];tangents=[];weights=[];groups=[]
    for i,(c,w) in enumerate(lines):
        a,b=c[:-1],c[1:];length=np.linalg.norm(b-a,axis=1);s=np.r_[0,np.cumsum(length)]
        n=max(3,int(s[-1]/.12));t=(np.arange(n)+.5)*s[-1]/n
        p=np.column_stack([np.interp(t,s,c[:,j]) for j in range(2)])
        k=np.clip(np.searchsorted(s,t)-1,0,len(a)-1);v=(b-a)[k];v/=np.linalg.norm(v,axis=1)[:,None]
        points.append(p);tangents.append(v);weights.extend([w/np.sqrt(len(p))]*len(p));groups.extend([i]*len(p))
    return np.vstack(points),np.vstack(tangents),np.array(weights),np.array(groups)


def evidence(im,coverage,bins=8):
    """Directional distance to observed image edges, inside reconstructed support."""
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);gray=cv2.GaussianBlur(gray,(3,3),.65)
    valid=cv2.erode((coverage>0).astype(np.uint8),np.ones((7,7),np.uint8))
    edges=(cv2.Canny(gray,30,80)>0)&(valid>0)
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0);dy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    angle=(np.arctan2(dy,dx)+np.pi/2)%np.pi
    fields=[]
    for i in range(bins):
        diff=abs((angle-i*np.pi/bins+np.pi/2)%np.pi-np.pi/2)
        fields.append(cv2.distanceTransform((~(edges&(diff<np.pi/6))).astype(np.uint8),cv2.DIST_L2,5))
    return np.asarray(fields),valid,edges



def line_pairs(im, valid, coords, axis, ppm, band=(.56,1.55)):
    """Match observed parallel-line pairs to metric line spacings."""
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    raw=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:return []
    seg=raw.reshape(-1,2,2);v=seg[:,1]-seg[:,0]
    length=np.linalg.norm(v,axis=1);mid=seg.mean(1)
    q=np.clip(np.rint(mid).astype(int),[0,0],[im.shape[1]-1,im.shape[0]-1])
    keep=(length>35)&(abs(v[:,axis])>.88*length)&(valid[q[:,1],q[:,0]]>0)
    seg=seg[keep];length=length[keep];mid=mid[keep]
    lines=np.cross(np.c_[seg[:,0],np.ones(len(seg))],np.c_[seg[:,1],np.ones(len(seg))])
    lines/=np.maximum(np.linalg.norm(lines[:,:2],axis=1)[:,None],1e-8)
    lines*=np.sign(lines[:,1-axis][:,None])
    # Deduplicate the two edges of thick markings and fragmented collinear lines.
    pos=-(lines[:,axis]*im.shape[1-axis]/2+lines[:,2])/lines[:,1-axis]
    ids=[]
    for i in np.argsort(-length):
        if all(abs(pos[i]-pos[j])>5 or abs(lines[i,axis]-lines[j,axis])>.045 for j in ids):ids.append(i)
        if len(ids)>=16:break
    ids=sorted(ids,key=lambda i:pos[i]);out=[]
    for i,j in combinations(ids,2):
        if abs(lines[i,axis]-lines[j,axis])>.25:continue
        for a,b in combinations(coords,2):
            s=(pos[j]-pos[i])/(b-a)
            if band[0]*ppm<s<band[1]*ppm:
                out.append((lines[i],lines[j],a,b,s,float(np.sqrt(length[i]*length[j]))))
    return out


def fit(im,cov,model,ppm=32,band=(.56,1.55)):
    """band: allowed (rectified metres per court metre) for line-pair spacings; default = original V9.
    Either one (lo,hi) for both axes or ((lo,hi) along court x, (lo,hi) along court y)."""
    bx,by=band if np.ndim(band)==2 else (band,band)
    curves=loadmat(model,simplify_cells=True)['lines']
    points,tangents,weights,groups=model_samples(curves)
    fields,valid,edges=evidence(im,cov);bins=len(fields);h,w=valid.shape
    # Coordinates of actual straight court markings, not an arena-specific template.
    xs=[0,5.7912,W/2,W-5.7912,W];ys=[0,.9144,5.1816,Y-5.1816,Y-.9144,Y]
    hp=line_pairs(im,valid,ys,0,ppm,by);vp=line_pairs(im,valid,xs,1,ppm,bx)
    def inter(a,b):
        q=np.cross(a,b)
        return q[:2]/q[2] if abs(q[2])>1e-6 else np.array([np.nan,np.nan])
    candidates=[]
    for a,b,y0,y1,sy,_ in hp:
        for c,d,x0,x1,sx,_ in vp:
            if not .65<sx/sy<1.54:continue
            q=np.float32([inter(a,c),inter(a,d),inter(b,d),inter(b,c)])
            if not np.isfinite(q).all() or not cv2.isContourConvex(q):continue
            C=cv2.getPerspectiveTransform(np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]),q)
            z=np.c_[CORNERS,np.ones(4)]@C[2]
            if z.min()<=0 or z.max()/z.min()>2.2:continue
            corners=project(C,CORNERS)
            if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):continue
            if cv2.contourArea(corners.astype(np.float32),oriented=True)<=0:continue
            candidates.append(C)
    if not candidates:raise RuntimeError('No valid line-intersection hypotheses')
    # Fast screening with a sparse sampling of the same model markings.
    # No scale/rotation grid, nonlinear refinement or parameter search.
    take=np.arange(0,len(points),4);P=np.c_[points[take],np.ones(len(take))];Q=np.c_[points[take]+.15*tangents[take],np.ones(len(take))]
    def screen(Cs):
        u=Cs@P.T;v=Cs@Q.T
        xy=u[:,:2]/u[:,2:];delta=v[:,:2]/v[:,2:]-xy
        x=np.rint(xy[:,0]).astype(int);y=np.rint(xy[:,1]).astype(int)
        inside=(x>=0)&(x<w)&(y>=0)&(y<h)
        x=x.clip(0,w-1);y=y.clip(0,h-1);vis=inside&(valid[y,x]>0)
        angle=np.rint((np.arctan2(delta[:,1],delta[:,0])%np.pi)*bins/np.pi).astype(int)%bins
        d=fields[angle,y,x];wv=vis*weights[take];frac=wv.sum(1)/weights[take].sum()
        s=(wv*np.exp(-d/5)).sum(1)/np.maximum(wv.sum(1),1e-9)*np.sqrt(frac)
        s[frac<.18]=-1
        return s
    Cs=np.asarray(candidates)
    scores=np.concatenate([screen(Cs[i:i+256]) for i in range(0,len(Cs),256)])
    # Full balanced score of the strongest discrete hypotheses.
    valid_float=valid.astype(np.float32)
    def score(H):
        q=project(H,points);r=project(H,points+.15*tangents)-q
        a=np.arctan2(r[:,1],r[:,0])%np.pi;z=a*bins/np.pi;z0=np.floor(z).astype(int);f=z-z0
        vis=map_coordinates(valid_float,[q[:,1],q[:,0]],order=1,mode='constant',cval=0,prefilter=False)
        d0=map_coordinates(fields,[z0%bins,q[:,1],q[:,0]],order=1,mode='constant',cval=30,prefilter=False)
        d1=map_coordinates(fields,[(z0+1)%bins,q[:,1],q[:,0]],order=1,mode='constant',cval=30,prefilter=False)
        d=(1-f)*d0+f*d1;wv=weights*vis;fraction=wv.sum()/weights.sum()
        num=np.bincount(groups,weights=vis*np.exp(-d/5));den=np.bincount(groups,weights=vis,minlength=len(num));ok=den>=8
        if fraction<.18 or not ok.any():return None
        supported=(vis>.5)&(d<4);spread=np.ptp(points[supported],axis=0) if supported.any() else np.zeros(2)
        return dict(score=float(np.mean(num[ok]/den[ok])*np.sqrt(fraction)),visible_fraction=float(fraction),edge_support=float(np.sum(wv*(d<4))/wv.sum()),groups=int(np.sum(np.bincount(groups,weights=vis*(d<4))>=5)),supported_span_m=spread.tolist())
    ranked=[]
    for i in np.argsort(scores)[-100:]:
        info=score(Cs[i])
        if info and info['groups']>=4 and info['edge_support']>=.45 and min(info['supported_span_m'])>=3:
            ranked.append((info['score'],int(i),info))
    if not ranked:raise RuntimeError('Insufficient visible court marking support')
    _,i,info=max(ranked,key=lambda a:a[0])
    return Cs[i],dict(info,hypotheses=len(Cs),kind='line_intersections'),edges.astype(np.uint8)*255
