"""Export Part-1-compatible relative/metric homographies and one diagnostic video."""
import cv2,numpy as np
from scipy.io import savemat,loadmat
from motion import project,norm,read_small
from mosaic_court import write_image


def draw_model(im,world_to_image,curves,color):
    if not np.isfinite(world_to_image).all():return im
    for c in curves:
        q=project(world_to_image,c);d=np.c_[c,np.ones(len(c))]@world_to_image[2]
        if np.isfinite(q).all() and abs(q).max()<100000 and (np.all(d>0) or np.all(d<0)):
            cv2.polylines(im,[np.rint(q).astype(np.int32)],False,color,2,cv2.LINE_AA)
    return im


def export(paths,out,model,Hc,globalHc,G,root,scales,fps=30,baseline=None,video=True):
    curves=loadmat(model,simplify_cells=True)['lines'];dest=out/'homographies';dest.mkdir(exist_ok=True)
    Sref=np.diag([scales[root],scales[root],1.]);ref=Hc[root]@Sref
    if not np.isfinite(ref).all():raise RuntimeError('Invalid calibrated reference')
    A=np.array([[20,0,33],[0,20,25],[0,0,1.]]);writer=None;montage=[];selected=set(np.linspace(0,len(paths)-1,min(len(paths),12),dtype=int));finite=0
    for i,p in enumerate(paths):
        S=np.diag([scales[i],scales[i],1.]);M=Hc[i]@S;raw=np.linalg.inv(Sref)@G[i]@S;valid=np.isfinite(M).all()
        if valid:finite+=1
        savemat(dest/f'homography_{p.stem}.mat',{'H':norm(np.linalg.solve(ref,M)) if valid else np.full((3,3),np.nan),'Hc':M,'H_motion':norm(raw) if np.isfinite(raw).all() else raw,'Hc_global':globalHc[i]@S})
        if not video and i not in selected:continue
        im,_=read_small(p);im_h,im_w=im.shape[:2];vis=im.copy();rect=np.zeros((360,640,3),np.uint8)
        if valid:
            draw_model(vis,np.linalg.inv(Hc[i]),curves,(0,255,0));rect=cv2.warpPerspective(im,A@Hc[i],(640,360));draw_model(rect,A,curves,(0,255,0))
        cv2.putText(vis,f'Joint calibration | {i+1}',(10,22),0,.55,(0,255,0),2)
        cv2.putText(rect,'Top down (metres)',(10,22),0,.55,(0,255,0),2)
        vis=cv2.resize(vis,(640,360));panels=[vis,rect]
        if baseline is not None:
            base=im.copy()
            try:
                b=loadmat(baseline/f'homography_{p.stem}.mat')['Hc'];draw_model(base,S@np.linalg.inv(b),curves,(0,200,255))
            except (OSError,ValueError,np.linalg.LinAlgError,KeyError):pass
            cv2.putText(base,'Baseline',(10,22),0,.55,(0,200,255),2);panels.insert(0,cv2.resize(base,(640,360)))
        frame=np.hstack(panels)
        if video:
            if writer is None:
                writer=cv2.VideoWriter(str(out/'court_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(frame.shape[1],frame.shape[0]))
                if not writer.isOpened():raise OSError('Cannot open video writer; use --no-video to export matrices only')
            writer.write(frame)
        if i in selected:montage.append(np.hstack(panels[:2]))
    if writer is not None:writer.release()
    if montage:write_image(out/'overlay_montage.jpg',np.vstack(montage))
    print('exported',finite,'/',len(paths),'finite Hc',flush=True)
    return finite
