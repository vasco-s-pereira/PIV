"""Input and output for cached depth clips."""
import configparser,json
from pathlib import Path
import cv2,numpy as np
from scipy.io import savemat,loadmat
from geometry import project

def draw(im,H,curves,color=(0,255,0)):
    for c in curves:
        q=project(H,c);z=np.c_[c,np.ones(len(c))]@H[2]
        if np.isfinite(q).all() and abs(q).max()<100000 and (np.all(z>0) or np.all(z<0)):
            cv2.polylines(im,[np.rint(q).astype(np.int32)],False,color,2,cv2.LINE_AA)
    return im


def read_clip(clip):
    meta=json.loads((clip/'intrinsics.json').read_text());paths=sorted((clip/meta.get('frames_dir','img1')).glob('*.jpg'));views={int(v['frame_index']):v for v in meta['views']}
    if not paths or {int(p.stem) for p in paths}!=set(views):raise RuntimeError('Frame filenames must exactly match intrinsics.json indices')
    frames=[];Ks=[];depthfiles=[];scales=[]
    for p in paths:
        im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
        if im is None:raise RuntimeError(f'Cannot decode {p}')
        h,w=im.shape[:2];v=views[int(p.stem)];s=min(1.,640/w);small=cv2.resize(im,None,fx=s,fy=s);hh,ww=small.shape[:2];S=np.diag([ww/w,hh/h,1.]);K=np.asarray(v['intrinsic'],float)
        if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0:raise RuntimeError(f'Invalid intrinsics for {p.name}')
        if meta.get('image_shape_hw',[h,w])!=[h,w]:raise RuntimeError('Depth metadata and RGB image dimensions differ')
        frames.append(small);Ks.append(S@K);scales.append(S);depthfiles.append(clip/v['depth_npy'])
    if any(im.shape!=frames[0].shape for im in frames):raise RuntimeError('Frames must have consistent dimensions')
    cfg=configparser.ConfigParser();cfg.read(clip/'seqinfo.ini');fps=cfg.getfloat('Sequence','frameRate',fallback=25.)
    return paths,np.asarray(frames),np.asarray(Ks),depthfiles,np.asarray(scales),fps



def export(out,paths,ims,masks,H,source,scales,fps,model,video=True):
    """H maps reduced-resolution image pixels to the common metric court."""
    curves=loadmat(model,simplify_cells=True)['lines'];Hfull=H@scales
    dest=out/'homographies';dest.mkdir(exist_ok=True);maskdir=out/'masks';maskdir.mkdir(exist_ok=True)
    valid=np.isfinite(H).all(axis=(1,2));ref=Hfull[np.flatnonzero(valid)[0]] if valid.any() else np.eye(3)
    rectmat=np.array([[20,0,33],[0,20,25],[0,0,1.]])
    writer=maskwriter=None;montage=[];select=set(np.linspace(0,len(paths)-1,min(len(paths),9),dtype=int))
    for i,p in enumerate(paths):
        M=Hfull[i];savemat(dest/f'homography_{p.stem}.mat',dict(H=np.linalg.solve(ref,M),Hc=M,anchor_index=int(source[i])+1))
        cv2.imwrite(str(maskdir/f'{p.stem}.png'),masks[i]*255)
        if not video and i not in select:continue
        im=ims[i];masked=im.copy();masked[masks[i]==0]//=4;vis=im.copy();rect=np.zeros((360,640,3),np.uint8)
        if valid[i]:
            draw(vis,np.linalg.inv(H[i]),curves);rect=cv2.warpPerspective(im,rectmat@H[i],(640,360));rm=cv2.warpPerspective(masks[i],rectmat@H[i],(640,360),flags=cv2.INTER_NEAREST);rect[rm==0]=0;draw(rect,rectmat,curves)
        cv2.putText(vis,f'V9 | Frame {p.stem} | Ref {source[i]+1}',(10,24),0,.58,(0,255,0),2)
        cv2.putText(rect,'Metric court | top-down' if valid[i] else 'No valid calibration',(10,24),0,.55,(0,255,0),2)
        cv2.putText(masked,'3D plane mask (graphics excluded)',(10,24),0,.55,(0,255,255),2)
        panel=np.hstack([vis,rect]);maskpanel=np.hstack([im,masked])
        if video:
            if writer is None:
                writer=cv2.VideoWriter(str(out/'court_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,360));maskwriter=cv2.VideoWriter(str(out/'mask_video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,360))
                if not writer.isOpened() or not maskwriter.isOpened():raise RuntimeError('Cannot open video writers')
            writer.write(panel);maskwriter.write(maskpanel)
        if i in select:montage.append(panel)
    if writer is not None:writer.release();maskwriter.release()
    if montage:cv2.imwrite(str(out/'overlay_montage.jpg'),np.vstack(montage))
    np.savez(out/'homographies.npz',Hc=Hfull,frame_names=[p.name for p in paths],anchor_index=source)
    return int(valid.sum())
