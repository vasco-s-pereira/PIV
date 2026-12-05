"""Unrestricted 3D RANSAC: local automatic calibration, direct propagation and hypothesis selection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from geometry import floor_plane
from graphics import static_graphics
from register import features,match,errors
from local import calibrate
from propagate import select_path,candidates
from io_utils import read_clip,export,draw
from scipy.io import loadmat


def fit_anchor(task):
    i,im,mask,K,n,d,model=task;cv2.setNumThreads(1);t=time.perf_counter()
    try:
        H,info,rect,C=calibrate(im,mask,K,n,d,model);info['seconds']=time.perf_counter()-t
        return i,H,info,rect,C
    except (RuntimeError,ValueError,np.linalg.LinAlgError,cv2.error) as e:
        return i,None,dict(error=str(e)),None,None


def anchor_tasks(ims,masks,Ks,normals,ds,model,step):
    n=len(ims);ids=sorted(set([*range(0,n,step),n-1]))
    for i in ids:
        yield (i,ims[i],masks[i],Ks[i],normals[i],ds[i],model)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--limit',type=int,default=None);p.add_argument('--anchor-step',type=int,default=15);p.add_argument('--radius',type=int,default=60)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--tolerance',type=float,default=.22);p.add_argument('--no-graphics',action='store_true');p.add_argument('--no-video',action='store_true');p.add_argument('--model',type=Path,default=Path(__file__).with_name('courtmodel.mat'));a=p.parse_args()
    if a.anchor_step<1 or a.radius<1 or a.workers<1 or a.tolerance<=0:p.error('Invalid parameter')
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):p.error('Choose an empty output directory')
    cv2.setNumThreads(2);times={};start=time.perf_counter();paths,ims,Ks,depthfiles,scales,fps=read_clip(a.clip);n=len(ims)
    if a.limit is not None:
        if a.limit<1:p.error('Limit must be positive')
        paths,ims,Ks,depthfiles,scales=[v[:a.limit] for v in (paths,ims,Ks,depthfiles,scales)]
        n=len(ims)
    if ims.shape[1:3]!=(360,640):raise RuntimeError('Tested at 640x360; input must be 16:9 and at least 640 pixels wide')
    times['read_rgb']=time.perf_counter()-start;t=time.perf_counter();graphics=np.zeros(ims.shape[1:3],np.uint8) if a.no_graphics else static_graphics(ims)
    masks=[];raw=[];normals=[];ds=[];plane_stats=[]
    for i,path in enumerate(depthfiles):
        depth=np.load(path,allow_pickle=False);h,w=ims[i].shape[:2]
        if depth.ndim!=2 or tuple(depth.shape)!=(round(h/scales[i,1,1]),round(w/scales[i,0,0])):raise RuntimeError(f'Depth shape mismatch {path}')
        m,v,d,s,r=floor_plane(cv2.resize(depth,(w,h),interpolation=cv2.INTER_NEAREST),Ks[i],a.tolerance)
        raw.append(m);m=m*(1-graphics);masks.append(m);normals.append(v);ds.append(d);plane_stats.append([i+1,*v,d,s,r,float(m.mean())])
    masks=np.asarray(masks);times['plane_masks']=time.perf_counter()-t
    np.savez_compressed(out/'floor_masks.npz',masks=masks,plane_masks=raw,normals=normals,distance=ds,intrinsics=Ks,frame_names=[p.name for p in paths]);np.savetxt(out/'plane_stats.csv',plane_stats,delimiter=',',header='frame,nx,ny,nz,distance_m,sample_inlier_ratio,all_valid_median_residual_m,effective_mask_fraction',comments='');cv2.imwrite(str(out/'graphics.png'),graphics*255)
    t=time.perf_counter();sift=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.025);fs=[features(im,m,sift) for im,m in zip(ims,masks)];times['sift']=time.perf_counter()-t
    t=time.perf_counter();jobs=list(anchor_tasks(ims,masks,Ks,normals,ds,a.model,a.anchor_step));anchors={};reports={};anchor_dir=out/'anchors';anchor_dir.mkdir();curves=loadmat(a.model,simplify_cells=True)['lines']
    # Spawn avoids forking OpenCV's thread pool; each fit is independent.
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
        for i,H,info,rect,C in pool.map(fit_anchor,jobs):
            info['used_frames']=[int(paths[i].stem)];reports[str(i+1)]=info
            if H is not None:
                anchors[i]=H;np.save(anchor_dir/f'{i+1}.npy',H);cv2.imwrite(str(anchor_dir/f'{i+1}.jpg'),draw(ims[i].copy(),np.linalg.inv(H),curves));cv2.imwrite(str(anchor_dir/f'{i+1}_rect.jpg'),draw(rect.copy(),C,curves))
            print('Anchor',i+1,info,flush=True)
    if not anchors:raise RuntimeError('No valid calibrated anchors')
    times['calibrate_anchors']=time.perf_counter()-t;(out/'anchor_report.json').write_text(json.dumps(reports,indent=2));t=time.perf_counter()
    links=candidates(fs,anchors,a.radius)
    H,source,_=select_path(ims,masks,fs,anchors,a.model,a.radius,links)
    times['propagate']=time.perf_counter()-t;t=time.perf_counter();registered=export(out,paths,ims,masks,H,source,scales,fps,a.model,not a.no_video);times['export']=time.perf_counter()-t
    held=[]
    for i in range(0,n-7,3):
        r=match(fs[i],fs[i+7])
        if r is not None:held.append((i,i+7,r[1],r[2]))
    report=dict(frames=n,registered=registered,anchors_attempted=len(jobs),anchors_accepted=len(anchors),selection="path",window=0,direct_links=len(links),anchor_switches=[dict(frame=i+1,anchor=int(source[i])+1) for i in range(n) if i==0 or source[i]!=source[i-1]],relative=errors(H,held),times_s=times,wall_s=time.perf_counter()-start)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
