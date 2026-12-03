"""Offline classical basketball calibration, independent per continuous shot.
No player-box masking or KLT/recovery passes. Supports partial geometry and an
optional same-court reference bank. All estimates are in metres after export.
"""
import argparse,os,json,time,pickle,shutil,copy
from pathlib import Path
# Prevent nested BLAS thread oversubscription during sparse least squares.
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import cv2,numpy as np
from floor_model import estimate
from motion import register,static_graphics,errors,project
from mosaic_court import accumulate,write_image
from calibrate import fit_model
from partial_geometry import fit_partial
from silhouette import fit_silhouette
from template_fit import fit_seeds
from reference_bank import build_bank,fit_reference
from joint_calibration import observations,solve
from export import export
from shots import detect_shots


def run_shot(paths,out,a):
    out.mkdir(exist_ok=True,parents=True)
    if len(paths)<8:raise RuntimeError('Shot too short for reliable mosaic reconstruction (minimum 8 frames)')
    stages=['motion','mosaic','calibration','joint','export'];start=stages.index(a.resume_from) if a.resume_from else 0;times={};t=time.perf_counter()
    if start==0:
        center,_=estimate(paths);np.save(out/'floor_center.npy',center);print('Clip dominant CrCb:',center,flush=True)
        graphics=static_graphics(paths);write_image(out/'graphics.png',graphics*255);register(paths,center,graphics,out,feature_width=int(a.feature_width));times['motion']=time.perf_counter()-t
    z=np.load(out/'motion_graph.npz');G=z['G'];root=int(z['root']);keys=z['ids'];center=np.load(out/'floor_center.npy')
    if list(z['names'])!=[x.name for x in paths]:raise RuntimeError('Saved graph has different frame filenames. Use a fresh output directory.')
    graphics=(cv2.imdecode(np.fromfile(str(out/'graphics.png'),np.uint8),0)>0).astype(np.uint8);f=np.load(out/'floor_masks.npz');masks=f['masks'];scales=f['scales'];
    if start<=1:
        t=time.perf_counter();sample=G.copy();sample[~np.isin(np.arange(len(G)),keys)]=np.nan;accumulate(paths,sample,graphics,out);times['mosaic']=time.perf_counter()-t
    T=np.load(out/'mosaic.npz')['T'];anchor_path=out/'reference_observations.pkl';mode_path=out/'calibration_mode.json';
    if start<=2:
        t=time.perf_counter();failures=[];mode=None;refobs=[];ref_report=None
        # All are initialization alternatives for the SAME joint solver, not successive corrections.
        options={'auto':['full','reference','partial','silhouette'] if a.reference_bank else ['full','partial','silhouette'],'full':['full'],'partial':['partial'],'reference':['reference'],'silhouette':['silhouette']}[a.calibration_mode]
        for attempt in options:
            try:
                if attempt=='full':fit_model(a.model,out)
                elif attempt=='partial':fit_partial(a.model,out)
                elif attempt=='silhouette':fit_silhouette(a.model,out)
                else:
                    if not a.reference_bank:raise RuntimeError('Reference mode needs --reference-bank')
                    _,_,refobs,ref_report=fit_reference(paths,G,T,masks,graphics,a.model,a.reference_bank,out)
                mode=attempt;break
            except (RuntimeError,cv2.error,np.linalg.LinAlgError,ValueError) as e:
                failures.append({'mode':attempt,'reason':str(e)});print('Rejected',attempt,'initializer:',e,flush=True)
        if mode is None:
            mode_path.write_text(json.dumps({'mode':None,'rejected':failures},indent=2));raise RuntimeError('No reliable full/partial court initializer: '+str(failures))
        if refobs:
            with anchor_path.open('wb') as f:pickle.dump(refobs,f)
        elif anchor_path.exists():anchor_path.unlink()
        mode_path.write_text(json.dumps({'mode':mode,'rejected':failures,'reference':ref_report},indent=2));times['calibration']=time.perf_counter()-t
    cal=np.load(out/'calibration.npz');C=cal['world_to_mosaic'];lane=cal['lane_points'];mode_info=json.loads(mode_path.read_text()) if mode_path.exists() else {'mode':'full','rejected':[]}
    if start<=3:
        t=time.perf_counter()
        # Only load locally generated registration cache, never an untrusted external pickle.
        with (out/'edges.pkl').open('rb') as f:edges,held,shape=pickle.load(f)
        if mode_info['mode']!='reference':
            lane,fit_report=fit_seeds(a.model,out,C,lane)
            (out/'template_report.json').write_text(json.dumps(fit_report,indent=2));np.save(out/'lane_seeds.npy',lane)
        obs=observations(paths,G,T,C,lane,a.model,graphics,masks,center=center)
        if mode_info['mode']=='reference':
            with anchor_path.open('rb') as f:obs.extend(pickle.load(f))
        Hc,globalHc=solve(G,T,C,edges,obs,shape,weight=1.5)
        # Reject projective poles inside observed floor support. Coverage is not a quality certificate.
        for i,H in enumerate(Hc):
            xy=cv2.findNonZero(masks[i]);
            if xy is None or not np.isfinite(H).all():continue
            q=xy.reshape(-1,2)[::100];d=np.c_[q,np.ones(len(q))]@H[2]
            if not (np.all(d>0) or np.all(d<0)):Hc[i]=np.nan
        np.savez(out/'joint_calibration.npz',Hc=Hc,globalHc=globalHc)
        (out/'joint_report.json').write_text(json.dumps({'observations':len(obs),'relative':errors(Hc,held)},indent=2));times['joint']=time.perf_counter()-t
    t=time.perf_counter();j=np.load(out/'joint_calibration.npz');finite=export(paths,out,a.model,j['Hc'],j['globalHc'],G,root,scales,a.fps,a.baseline,not a.no_video);times['export']=time.perf_counter()-t
    if a.save_reference:
        if mode_info['mode']=='full':
            build_bank(paths,j['Hc'],masks,graphics,a.model,out/'reference_bank.npz');print('Saved calibrated reference bank',flush=True)
        else:print('Reference bank not saved: requires full-court initializer',flush=True)
    report={'registered':finite,'frames':len(paths),'calibration_mode':mode_info['mode'],'times_s':times};(out/'run_report.json').write_text(json.dumps(report,indent=2));return report


def run_auto(paths,out,a):
    """One primary feature scale; retry only if it cannot yield usable geometry.
    No pose mixing or frame-by-frame correction between candidates.
    """
    if a.resume_from or a.feature_width!='auto':
        if a.feature_width=='auto':
            cached=json.loads((out/'motion_report.json').read_text());a=copy.copy(a);a.feature_width=str(cached.get('feature_width',640))
        return run_shot(paths,out,a)
    failures=[]
    for width in ('640','960'):
        args=copy.copy(a);args.feature_width=width;args.no_video=True;args.save_reference=False
        try:
            r=run_shot(paths,out,args)
            if r['registered']<.95*len(paths):raise RuntimeError('Less than 95% finite calibration coverage')
            # The directional score is evidence, not an accuracy guarantee.
            f=out/'template_report.json'
            if f.exists():
                scores=[x['new_score'] for x in json.loads(f.read_text()) if 'new_score' in x]
                if scores and min(scores)<.5:raise RuntimeError('Weak directional court marking support')
        except (RuntimeError,cv2.error,np.linalg.LinAlgError,ValueError) as e:
            failures.append({'feature_width':int(width),'reason':str(e)})
            print('Rejected feature scale',width,e,flush=True)
            dest=out/f'attempt_{width}';dest.mkdir(exist_ok=True)
            for x in list(out.iterdir()):
                if x.name.startswith('attempt_') or x.name=='shot_report.json':continue
                shutil.move(str(x),str(dest/x.name))
            continue
        args.resume_from='export';args.no_video=a.no_video;args.save_reference=a.save_reference
        report=run_shot(paths,out,args);report['times_s'].update(r['times_s']);report['feature_width']=int(width);report['rejected_scales']=failures
        (out/'run_report.json').write_text(json.dumps(report,indent=2));return report
    (out/'scale_report.json').write_text(json.dumps({'status':'rejected','attempts':failures},indent=2))
    raise RuntimeError('No feature scale produced acceptable calibration: '+str(failures))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('images',type=Path);p.add_argument('out',type=Path);p.add_argument('--model',type=Path,default=Path(__file__).with_name('courtmodel.mat'));p.add_argument('--baseline',type=Path);p.add_argument('--fps',type=float,default=30);p.add_argument('--threads',type=int,default=3);p.add_argument('--feature-width',choices=['auto','640','960'],default='auto');p.add_argument('--no-video',action='store_true');p.add_argument('--resume-from',choices=['mosaic','calibration','joint','export']);p.add_argument('--single-shot',action='store_true',help='disable automatic shot detection');p.add_argument('--calibration-mode',choices=['auto','full','partial','reference','silhouette'],default='auto');p.add_argument('--reference-bank',type=Path,help='optional previously calibrated same-court reference bank');p.add_argument('--save-reference',action='store_true',help='save reference bank after successful full-court calibration');a=p.parse_args();cv2.setNumThreads(a.threads)
    paths=sorted((x for x in a.images.glob('*.jpg') if x.stem.isdigit()),key=lambda x:int(x.stem));out=a.out;out.mkdir(exist_ok=True,parents=True)
    if not paths:p.error('No numbered JPG files in images directory')
    if a.reference_bank and not a.reference_bank.is_file():p.error('Reference bank file does not exist')
    if not a.resume_from and any(out.iterdir()):p.error('Choose an empty output directory or use --resume-from')
    if a.resume_from:
        if not (out/'motion_graph.npz').exists():p.error('Resume requires a specific shot directory containing motion_graph.npz and exactly its original frames')
        run_auto(paths,out,a);return
    report={};t=time.perf_counter()
    ranges=[(0,len(paths))] if a.single_shot else detect_shots(paths,report=report)
    report.update({'shot_detection_s':time.perf_counter()-t,'shots':[],'automatic_detection':not a.single_shot});(out/'shot_report.json').write_text(json.dumps(report,indent=2));print('Detected',len(ranges),'shot(s)',flush=True)
    for k,(lo,hi) in enumerate(ranges):
        dest=out if len(ranges)==1 else out/f'shot_{k+1:03d}';entry={'shot':k+1,'first':paths[lo].name,'last':paths[hi-1].name,'frames':hi-lo,'output':str(dest.relative_to(out))};
        try:entry.update(run_auto(paths[lo:hi],dest,a));entry['status']='calibrated'
        except (RuntimeError,cv2.error,np.linalg.LinAlgError,ValueError) as e:
            if len(ranges)==1:raise
            entry.update({'status':'uncalibrated','reason':str(e),'registered':0});print('Shot rejected:',k+1,e,flush=True)
        report['shots'].append(entry);(out/'shot_report.json').write_text(json.dumps(report,indent=2))
    print('Total calibrated:',sum(s.get('registered',0) for s in report['shots']),'/',len(paths),flush=True)
if __name__=='__main__':main()
