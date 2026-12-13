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
# NBA centre circle and free-throw circle: 6 ft. Only the centre circle is crossed
# by a line that runs on to the sidelines; the free-throw line stops at the lane.
CIRCLE_R=6*0.3048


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


def _quad_ok(C):
    """Court rectangle stays in front of the camera and is a convex, non-mirrored quad."""
    z=np.c_[CORNERS,np.ones(4)]@C[2]
    if z.min()<=0 or z.max()/z.min()>2.2:return False
    corners=project(C,CORNERS)
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):return False
    return cv2.contourArea(corners.astype(np.float32),oriented=True)>0


def sideline_pair(im,ppm,band):
    """The two long horizontal markings one court-width apart, if both are visible.

    Returns (y_top, y_bottom, pixels per court metre) in the rectified image.
    """
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    raw=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:return None
    bx,by=band if np.ndim(band)==2 else (band,band)
    slo,shi=float(min(bx[0],by[0])),float(max(bx[1],by[1]))
    rows=[]
    for p,q in raw.reshape(-1,2,2):
        v=q-p;L=float(np.linalg.norm(v))
        if L<80 or abs(float(v[0]))<.9*L:continue
        rows.append((float((p[1]+q[1])/2),L))
    if len(rows)<2:return None
    rows.sort();clusters=[]
    for y,L in rows:
        if not clusters or abs(y-clusters[-1][0])>=8:clusters.append([y,L])
        else:clusters[-1][1]+=L
    long=[c for c in clusters if c[1]>250]
    best=None
    for i,j in combinations(range(len(long)),2):
        y0,y1=sorted((long[i][0],long[j][0]));sep=y1-y0;s=sep/Y
        if slo*ppm<s<shi*ppm and (best is None or long[i][1]+long[j][1]>best[0]):
            best=(long[i][1]+long[j][1],y0,y1,s)
    return None if best is None else (best[1],best[2],best[3])


def centre_circles(im,edges,valid,ppm,band,sidelines=None):
    """Full centre circles in a rectified frame: right radius, nearly complete, and crossed by a long line.

    Returns (cx, cy, rx, ry) in rectified pixels. rx/ry absorb the depth scale
    difference between court length and width. Free-throw semicircles and a
    painted logo are rejected: the free-throw line does not extend ~3 m past
    the circle on both sides, and logo strokes are shorter than the midcourt line.
    """
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    bx,by=band if np.ndim(band)==2 else (band,band)
    slo,shi=float(min(bx[0],by[0])),float(max(bx[1],by[1]))
    rmin=max(8,int(CIRCLE_R*ppm*slo));rmax=int(np.ceil(CIRCLE_R*ppm*shi))
    found=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,dp=1.2,minDist=rmin,param1=80,param2=30,minRadius=rmin,maxRadius=rmax)
    if found is None:return []
    raw=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    segs=np.zeros((0,2,2)) if raw is None else raw.reshape(-1,2,2)
    # 3 m past the circle on both sides: the midcourt line reaches the sidelines,
    # the free-throw line and a centre logo do not.
    beyond=3.0*ppm*slo
    h,w=edges.shape;kept=[]
    for cx,cy,r in found[0]:
        if cx<0.75*r or cy<0.75*r or cx>w-1-0.75*r or cy>h-1-0.75*r:continue
        xi,yi=int(round(cx)),int(round(cy))
        if not (0<=xi<w and 0<=yi<h and valid[yi,xi]>0):continue
        if _circle_coverage(edges,cx,cy,r)<0.92:continue
        if not _long_line(segs,cx,cy,r,beyond):continue
        refined=_refine_circle(gray,edges,cx,cy,r)
        if refined is None:continue
        cx,cy,rx,ry=refined
        if max(rx,ry)>1.9*min(rx,ry):continue
        if sidelines is not None:
            y0,y1,sy=sidelines
            if abs((y0+y1)/2-cy)>.18*(y1-y0) or not .72*CIRCLE_R*sy<ry<1.40*CIRCLE_R*sy:continue
        kept.append((float(cx),float(cy),float(rx),float(ry),_circle_coverage(edges,cx,cy,r)))
    kept.sort(key=lambda t:-t[4])
    out=[]
    for cx,cy,rx,ry,_ in kept:
        if all(np.hypot(cx-ox,cy-oy)>0.6*max(rx,ry,orx,ory) for ox,oy,orx,ory in out):
            out.append((cx,cy,rx,ry))
    return out


def _circle_coverage(edges,cx,cy,r,sectors=12):
    h,w=edges.shape;hit=0;rad=int(max(2,0.35*r))
    for k in range(sectors):
        ang=2*np.pi*(k+.5)/sectors
        x,y=int(round(cx+r*np.cos(ang))),int(round(cy+r*np.sin(ang)))
        y0,y1=max(0,y-rad),min(h,y+rad+1);x0,x1=max(0,x-rad),min(w,x+rad+1)
        if y0<y1 and x0<x1 and edges[y0:y1,x0:x1].any():hit+=1
    return hit/sectors


def _long_line(segs,cx,cy,r,beyond):
    """Collinear segments through the centre that continue well past the circle on both sides.

    LSD splits the midcourt line where the circle crosses it, so one fragment is not enough.
    """
    near=[]
    for p,q in segs:
        v=q-p;L=float(np.linalg.norm(v))
        if L<15:continue
        dist=abs(float(v[0]*(cy-p[1])-v[1]*(cx-p[0])))/L
        # Hough can place the centre a fraction of a radius off the midcourt line.
        if dist<=max(6.,.45*r):near.append((np.arctan2(v[1],v[0])%np.pi,p,q))
    used=np.zeros(len(near),bool)
    for i,(ang,_,_) in enumerate(near):
        if used[i]:continue
        members=[i]
        for j,(ang2,_,_) in enumerate(near):
            if used[j] or j==i:continue
            if abs((ang-ang2+np.pi/2)%np.pi-np.pi/2)<np.deg2rad(8):members.append(j)
        for m in members:used[m]=True
        d=near[members[0]][2]-near[members[0]][1];d=d/np.linalg.norm(d)
        ts=[np.dot(pt,d) for m in members for pt in near[m][1:]]
        tc=float(np.dot([cx,cy],d))
        if tc-r-min(ts)>=beyond and max(ts)-(tc+r)>=beyond:return True
    return False


def _ellipse_inliers(ell,pts,tol=3.5):
    (ecx,ecy),(MA,ma),ang=ell
    A,B=MA/2.,ma/2.
    if min(A,B)<5:return np.zeros(len(pts),bool)
    th=np.deg2rad(ang);c,s=np.cos(th),np.sin(th)
    d=pts-[ecx,ecy]
    xr=c*d[:,0]+s*d[:,1];yr=-s*d[:,0]+c*d[:,1]
    rho=np.sqrt((xr/A)**2+(yr/B)**2)
    return np.abs(rho-1)*min(A,B)<tol


def _refine_circle(gray,edges,cx,cy,r):
    """Ellipse through radially oriented edges. A straight logo does not share that gradient."""
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    ys,xs=np.nonzero(edges)
    dx=xs.astype(np.float64)-cx;dy=ys.astype(np.float64)-cy;rad=np.hypot(dx,dy)
    keep=(rad>.65*r)&(rad<1.4*r)
    if keep.sum()<30:return None
    dx,dy,xs,ys=dx[keep],dy[keep],xs[keep],ys[keep]
    g=np.arctan2(gy[ys,xs],gx[ys,xs]);a=np.arctan2(dy,dx)
    delta=np.abs((g-a+np.pi)%(2*np.pi)-np.pi);delta=np.minimum(delta,np.pi-delta)
    pts=np.c_[xs,ys][delta<np.deg2rad(30)].astype(np.float32)
    if len(pts)<30:return None
    rng=np.random.default_rng(0);best=None;bn=0
    for _ in range(80):
        try:ell=cv2.fitEllipse(pts[rng.choice(len(pts),8,replace=False)])
        except cv2.error:continue
        (ecx,ecy),(MA,ma),_=ell
        if np.hypot(ecx-cx,ecy-cy)>.35*r or min(MA,ma)<r or max(MA,ma)>3.1*r or max(MA,ma)>1.9*min(MA,ma):continue
        n=int(_ellipse_inliers(ell,pts).sum())
        if n>bn:bn=n;best=ell
    if best is None or bn<max(40,int(.35*len(pts))):return None
    (ecx,ecy),(MA,ma),ang=best;th=np.deg2rad(ang)
    axes=[(MA/2.,np.array([np.cos(th),np.sin(th)])),(ma/2.,np.array([-np.sin(th),np.cos(th)]))]
    horiz=max(axes,key=lambda t:abs(t[1][0]));vert=min(axes,key=lambda t:abs(t[1][0]))
    if abs(horiz[1][0])<np.cos(np.deg2rad(20)):return None
    return float(ecx),float(ecy),float(horiz[0]),float(vert[0])


def _on_centre(H,circles):
    """True when H maps the model centre circle onto a detected one. No detection means no constraint."""
    if not circles:return True
    c=project(H,[CENTER])[0]
    arm=project(H,[CENTER+[CIRCLE_R,0]])[0]
    if not (np.isfinite(c).all() and np.isfinite(arm).all()):return False
    rad=float(np.linalg.norm(arm-c))
    for cx,cy,rx,ry in circles:
        reach=max(rx,ry)
        if np.hypot(c[0]-cx,c[1]-cy)<=.85*reach and .5*min(rx,ry)<=rad<=1.8*reach:return True
    return False


def fit(im,cov,model,ppm=32,band=(.56,1.55)):
    """band: allowed (rectified metres per court metre) for line-pair spacings; default = original V9.
    Either one (lo,hi) for both axes or ((lo,hi) along court x, (lo,hi) along court y).
    When a centre circle is visible, hypotheses that miss it are dropped. That rejects a
    key-shaped centre logo, which has a plausible scale but the wrong court translation.
    """
    bx,by=band if np.ndim(band)==2 else (band,band)
    curves=loadmat(model,simplify_cells=True)['lines']
    points,tangents,weights,groups=model_samples(curves)
    fields,valid,edges=evidence(im,cov);bins=len(fields);h,w=valid.shape
    sidelines=sideline_pair(im,ppm,band)
    circles=centre_circles(im,edges,valid,ppm,band,sidelines)
    # Coordinates of actual straight court markings, not an arena-specific template.
    xs=[0,5.7912,W/2,W-5.7912,W];ys=[0,.9144,5.1816,Y-5.1816,Y-.9144,Y]
    hp=line_pairs(im,valid,ys,0,ppm,by);vp=line_pairs(im,valid,xs,1,ppm,bx)
    def inter(a,b):
        q=np.cross(a,b)
        return q[:2]/q[2] if abs(q[2])>1e-6 else np.array([np.nan,np.nan])
    candidates=[];kinds=[]
    for a,b,y0,y1,sy,_ in hp:
        for c,d,x0,x1,sx,_ in vp:
            if not .65<sx/sy<1.54:continue
            q=np.float32([inter(a,c),inter(a,d),inter(b,d),inter(b,c)])
            if not np.isfinite(q).all() or not cv2.isContourConvex(q):continue
            C=cv2.getPerspectiveTransform(np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]),q)
            if _quad_ok(C):candidates.append(C);kinds.append('line_intersections')
    # Named centre-circle correspondences. Four sign flips: the circle does not
    # identify which baseline is which, and the marking score decides.
    for cx,cy,rx,ry in circles:
        quads=[]
        if sidelines is not None:
            y0,y1,_=sidelines
            # Sideline spacing fixes the width scale. The circle fixes the centre and the length scale.
            for fx in (+1.,-1.):
                img=np.float32([[cx,y0],[cx,y1],[cx-fx*rx,cy],[cx+fx*rx,cy]])
                quads.append((np.float32([[W/2,0],[W/2,Y],[W/2-fx*CIRCLE_R,Y/2],[W/2+fx*CIRCLE_R,Y/2]]),img))
                quads.append((np.float32([[W/2,Y],[W/2,0],[W/2-fx*CIRCLE_R,Y/2],[W/2+fx*CIRCLE_R,Y/2]]),img))
        else:
            img=np.float32([[cx-rx,cy],[cx,cy-ry],[cx+rx,cy],[cx,cy+ry]])
            for fx in (+1.,-1.):
                for fy in (+1.,-1.):
                    quads.append((np.float32([[W/2-fx*CIRCLE_R,Y/2],[W/2,Y/2-fy*CIRCLE_R],[W/2+fx*CIRCLE_R,Y/2],[W/2,Y/2+fy*CIRCLE_R]]),img))
        for court,img in quads:
            C=cv2.getPerspectiveTransform(court,img)
            if _quad_ok(C):candidates.append(C);kinds.append('centre_circle')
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
    # Screen the best line hypotheses, and every centre-circle hypothesis: a centre
    # view can have too little painted length for the fast sample to rank it.
    order=list(np.argsort(scores)[-100:])
    order.extend(i for i,k in enumerate(kinds) if k=='centre_circle' and i not in order)
    for i in order:
        info=score(Cs[i])
        if not info:continue
        span=info['supported_span_m']
        span_ok=min(span)>=3
        strict=info['groups']>=4 and info['edge_support']>=.45 and span_ok
        # Keys are often out of frame at midcourt, so the global edge fraction is lower.
        # Require the circle match and a long supported marking (the sideline or midcourt line).
        partial=kinds[i]=='centre_circle' and info['groups']>=4 and info['edge_support']>=.22 and span_ok and max(span)>=8
        if circles and not _on_centre(Cs[i],circles):continue
        if strict or partial:ranked.append((info['score'],int(i),info))
    if not ranked:raise RuntimeError('Insufficient visible court marking support')
    _,i,info=max(ranked,key=lambda a:a[0])
    return Cs[i],dict(info,hypotheses=len(Cs),kind=kinds[i],centre_circles=len(circles)),edges.astype(np.uint8)*255
