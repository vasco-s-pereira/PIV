"""Experimental quadrangle initializer, inspired by Wen et al. 2016.
Fits observed hardwood hull, then refines a single court homography using markings.
No manually selected points or player annotations.
"""
import cv2,numpy as np
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from motion import project
from calibrate import BOUNDARY,WORLD8,sample_curves
from mosaic_court import write_image

def fit_silhouette(model,out):
    z=np.load(out/'mosaic.npz');im=z['median'];cov=z['coverage'];h,w=cov.shape
    c=np.load(out/'floor_center.npy');_,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb));d=np.hypot(cr.astype(float)-c[0],cb.astype(float)-c[1]);core=((d<24)&(cov>2)).astype(np.uint8)
    core=cv2.morphologyEx(core,cv2.MORPH_OPEN,np.ones((7,7),np.uint8));core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
    cs,_=cv2.findContours(core,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cs:raise RuntimeError('No hardwood region')
    hull=cv2.convexHull(max(cs,key=cv2.contourArea));per=cv2.arcLength(hull,True);corners=None
    for eps in np.linspace(.003,.035,65):
        p=cv2.approxPolyDP(hull,eps*per,True).reshape(-1,2)
        if len(p)==4:corners=p.astype(float);break
    if corners is None:raise RuntimeError('No quadrangular hardwood envelope')
    # Standard sideline camera ordering: top left, top right, bottom right, bottom left.
    a=corners[np.argsort(corners[:,1])];a[:2]=a[:2][np.argsort(a[:2,0])];a[2:]=a[2:][np.argsort(-a[2:,0])];corners=a
    if (corners[1,0]-corners[0,0])<.4*w or (corners[2,0]-corners[3,0])<.6*w or np.ptp(corners[:,1])<.3*h or not cv2.isContourConvex(corners.astype(np.float32)):raise RuntimeError('Not a plausible complete court silhouette')
    # Fit the 4 sides to dense contour observations, using robust line regression near each initial side.
    cont=max(cs,key=cv2.contourArea).reshape(-1,2).astype(float);lines=[]
    for i in range(4):
        a,b=corners[i],corners[(i+1)%4];v=b-a;L=np.linalg.norm(v);u=v/L;n=np.array([-u[1],u[0]]);p=cont-a;t=p@u;err=p@n
        sel=cont[(t>.08*L)&(t<.92*L)&(abs(err)<max(12,.045*h))]
        if len(sel)>20:
            vx,vy,x,y=cv2.fitLine(sel.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel();l=np.array([-vy,vx,vy*x-vx*y]);lines.append(l)
        else:lines.append(np.r_[n,-n@a])
    q=np.cross(np.roll(lines,1,axis=0),lines);q=q[:,:2]/q[:,2:];corners=q if np.isfinite(q).all() and cv2.isContourConvex(q.astype(np.float32)) and abs(q-corners).max()<.15*w else corners
    H0=cv2.getPerspectiveTransform(BOUNDARY,corners.astype(np.float32));curves=loadmat(model,simplify_cells=True)['lines'];gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    black=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((9,9),np.uint8));white=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8));valid=cv2.erode((cov>=2).astype(np.uint8),np.ones((7,7),np.uint8))>0
    ridge=((black>15)|(white>25))&valid;dt=cv2.distanceTransform((~ridge).astype(np.uint8),cv2.DIST_L2,5)
    # Use internal markings, not just outer boundary. Preserve the observed silhouette as a soft prior.
    pieces=[curves[k] for k in (1,3,4,5,7,8,9,13,14,15,17,18,19)]
    for side,k in [(0,6),(1,16)]:
        p=curves[k];pieces.append(p[p[:,0]>=5.7912] if side==0 else p[p[:,0]<=22.86])
    groups=[sample_curves([p],.18) for p in pieces];points=np.vstack(groups)
    def lookup(a,xy,order=1,cval=0):return map_coordinates(a,[xy[:,1],xy[:,0]],order=order,mode='constant',cval=cval)
    x0=corners.ravel();bounds=np.tile([.045*w,.07*h],4)
    def unpack(x):return cv2.getPerspectiveTransform(BOUNDARY,x.reshape(4,2).astype(np.float32))
    def res(x):
        M=unpack(x);p=project(M,points);dd=lookup(dt,p,1,35)
        return np.r_[np.minimum(dd,35),.12*(x-x0)]
    f=least_squares(res,x0,bounds=(x0-bounds,x0+bounds),loss='soft_l1',f_scale=3,max_nfev=50,diff_step=1e-4);H=unpack(f.x)
    p=project(H,points);vis=lookup(cov,p,0)>1;scores=[float(np.mean(np.exp(-lookup(dt,project(H,g),1,35)/4))) for g in groups]
    # Require widely distributed internal evidence. This is a conservative heuristic, not a ground-truth accuracy check.
    if vis.mean()<.7 or np.mean(scores)<.18:raise RuntimeError('Weak internal marking support after silhouette fit')
    print('silhouette corners',corners,'internal score',np.mean(scores),'visible',vis.mean(),flush=True)
    np.savez(out/'calibration.npz',world_to_mosaic=H,score=np.mean(scores),lane_points=project(H,WORLD8).astype(np.float32),world8=WORLD8)
    over=im.copy()
    for c in curves:cv2.polylines(over,[np.rint(project(H,c)).astype(np.int32)],False,(0,255,0),2,cv2.LINE_AA)
    write_image(out/'court_model_overlay.jpg',over);write_image(out/'court_rectified.jpg',cv2.warpPerspective(im,np.diag([55,55,1])@np.linalg.inv(H),(1576,838)))
    return H
