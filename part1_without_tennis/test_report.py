#!/usr/bin/env python3
"""Part 1 report experiments. Keep beside main1.py and part1.py.
python test_report.py --quick --all
python test_report.py --all --datasets datasets
python test_report.py --tests real --real drone ./frames ./reference
Manual landmark CSV: frame,x,y,ref_x,ref_y (numeric frame suffix).
All generated data and results go in a new run directory. Inputs are never changed.
Notes: requires the updated Part 1 implementation with reference_image().
The direct/sequential strategies still execute shared cut/re-anchor logic and
compute other candidates; their runtime is not that of optimized standalone
algorithms. A_basic ablation retains the shared RANSAC and cut logic.
Synthetic accuracy uses a grid over the mutually visible region; error summaries
exclude invalid estimates, but success-rate denominators include them. Blank and
unrelated frames are evaluated for rejection. The re-anchor may retrospectively
fill the first recovered frame, so recovery_delay_final_outputs is not latency.
Timing includes feature/output file I/O, excludes plotting and evaluation.
Memory is sampled whole-process RSS, not isolated per-stage allocation.
Real-world error is only computed for independently annotated landmarks.
--quick reduces synthetic tests only, not supplied real datasets.
"""
import argparse
import csv
import functools
import inspect
import json
import os
import platform
import sys
import time
import threading
from contextlib import ExitStack, contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import cv2
import numpy as np
import scipy
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import main1
import part1 as tracker
try:
    import psutil
except ImportError:
    psutil = None

TESTS = ('accuracy','strategies','robustness','cuts','ablation','runtime','sensitivity','scalability','real')
STRATEGIES = ('direct','sequential','hybrid')
EXTS = ('.jpg','.jpeg','.png')


def csv_out(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def json_out(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def read(path):
    data=np.frombuffer(Path(path).read_bytes(),dtype=np.uint8)
    im=cv2.imdecode(data,cv2.IMREAD_COLOR) if data.size else None
    if im is None: raise ValueError(f'Cannot read {path}')
    return im


def write(path,im):
    path=Path(path)
    ok,encoded=cv2.imencode(path.suffix,im)
    if not ok: raise IOError(f'Cannot encode {path}')
    path.write_bytes(encoded.tobytes())


def texture(w,h,seed,source=None):
    if source: return cv2.resize(read(source),(w,h))
    rng=np.random.default_rng(seed)
    im=cv2.resize(rng.integers(30,200,(max(2,h//32),max(2,w//32),3),dtype=np.uint8),(w,h),interpolation=cv2.INTER_CUBIC)
    for i in range(max(60,w*h//1300)):
        x,y=int(rng.integers(w)),int(rng.integers(h)); r=int(rng.integers(3,19)); c=tuple(map(int,rng.integers(0,256,3)))
        if i%3==0: cv2.circle(im,(x,y),r,c,-1)
        elif i%3==1: cv2.rectangle(im,(x,y),(x+2*r,y+r),c,-1)
        else: cv2.line(im,(x,y),(x+2*r,y-r),c,2)
        if i%13==0: cv2.putText(im,str(i),(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1)
    return im


def pose(w,h,dx=0,dy=0,angle=0,scale=1,perspective=0):
    # Reference -> frame, inverse of the required output.
    A=np.vstack([cv2.getRotationMatrix2D((w/2,h/2),angle,scale),[0.,0.,1.]])
    A[0,2]+=dx; A[1,2]+=dy
    P=np.eye(3); P[2,:2]=[perspective/w,-perspective/h*.5]
    return A@P


def motion(w,h,n,large=False):
    for i in range(n):
        t=i/max(n-1,1); s=np.sin(np.pi*t)
        yield pose(w,h,dx=(.78 if large else .2)*w*s,dy=.08*h*np.sin(2*np.pi*t),angle=12*np.sin(2*np.pi*t),scale=1+.12*s,perspective=.035*np.sin(2*np.pi*t))


def degrade(im,kind,v,rng):
    if kind=='noise': return np.clip(im.astype(float)+rng.normal(0,v,im.shape),0,255).astype(np.uint8)
    if kind=='blur':
        k=int(v); a=np.zeros((k,k),np.float32); a[k//2,:]=1/k
        return cv2.filter2D(im,-1,a)
    if kind=='brightness': return np.clip(im.astype(float)*v,0,255).astype(np.uint8)
    if kind=='occlusion':
        im=im.copy(); w=im.shape[1]; d=int(w*v); x=(w-d)//2; im[:,x:x+d]=70
    return im


class RSS:
    """Approximate native process peak RSS, sampled every 20 ms, if psutil installed."""
    def __enter__(self):
        self.peak=None
        if psutil:
            self.p=psutil.Process(); self.peak=self.p.memory_info().rss; self.stop=threading.Event()
            def sample():
                while not self.stop.wait(.02): self.peak=max(self.peak,self.p.memory_info().rss)
            self.t=threading.Thread(target=sample,daemon=True); self.t.start()
        return self
    def __exit__(self,*args):
        if self.peak is not None:
            self.stop.set(); self.t.join(); self.peak=max(self.peak,self.p.memory_info().rss)
    @property
    def mib(self): return self.peak/2**20 if self.peak is not None else None


@contextmanager
def profile_calls(names):
    # Exclusive timings: do not count nested DLT/LM time twice under RANSAC.
    times={}; stack=[]
    def wrap(name,fn):
        @functools.wraps(fn)
        def call(*a,**kw):
            record=[time.perf_counter(),0.]; stack.append(record)
            try: return fn(*a,**kw)
            finally:
                dt=time.perf_counter()-record[0]; stack.pop()
                if stack: stack[-1][1]+=dt
                item=times.setdefault(name,[0.,0]); item[0]+=max(0.,dt-record[1]); item[1]+=1
        return call
    with ExitStack() as es:
        for name in names: es.enter_context(patch.object(tracker,name,wrap(name,getattr(tracker,name))))
        yield times


def override(fn,**opts):
    sig=inspect.signature(fn)
    @functools.wraps(fn)
    def call(*a,**kw):
        b=sig.bind_partial(*a,**kw); b.arguments.update(opts)
        return fn(*b.args,**b.kwargs)
    return call


@contextmanager
def variant(disable=(),params=None):
    # Test-only modifications; production source is unchanged.
    params=params or {}; disable=set(disable)
    with ExitStack() as es:
        def change(k,v): es.enter_context(patch.object(tracker,k,v))
        if 'normalization' in disable: change('normalize_points',lambda p:(np.asarray(p,dtype=float),np.eye(3)))
        if 'rootsift' in disable: change('rootsift',lambda d:np.asarray(d,dtype=np.float32))
        opts={}
        if 'mutual' in disable: opts['mutual_check']=False
        if 'ratio' in params: opts['ratio_thresh']=params['ratio']
        if opts: change('match_descriptors',override(tracker.match_descriptors,**opts))
        if 'guided' in disable: change('match_guided',lambda *a,**kw:(np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,np.float32)))
        else:
            opts={}
            if 'radius' in params: opts['radius']=params['radius']
            if 'ratio' in params: opts['ratio_thresh']=params['ratio']
            if opts: change('match_guided',override(tracker.match_guided,**opts))
        if 'lm' in disable: change('refine_homography',lambda H,*a,**kw:H)
        if 'validation' in disable:
            change('MIN_SPAN',(0.,0.)); change('is_plausible',lambda H,*a:tracker.is_valid_homography(H))
        if 'threshold' in params: change('RANSAC_THRESH',params['threshold'])
        if 'iterations' in params: change('ransac_homography',override(tracker.ransac_homography,max_iters=int(params['iterations'])))
        yield


def project(H,p):
    q=np.column_stack((p,np.ones(len(p))))@H.T
    with np.errstate(divide='ignore',invalid='ignore'): return q[:,:2]/q[:,2,None]


def grid(w,h):
    x,y=np.meshgrid(np.linspace(0,w-1,25),np.linspace(0,h-1,19)); return np.column_stack((x.ravel(),y.ravel()))


def error(H,p,q):
    if H is None or not len(p): return None
    d=np.linalg.norm(project(H,p)-q,axis=1)
    return float(np.sqrt(np.mean(d*d))) if np.all(np.isfinite(d)) else None


def pct(a,b): return 100*a/b if b else None


def summarize(rows,threshold):
    gt=[r for r in rows if r['expected']=='align']; neg=[r for r in rows if r['expected']=='reject']; valid=[r for r in rows if r['valid']]
    e=np.array([r['rmse_px'] for r in gt if r['rmse_px'] is not None]); inliers=[r['inliers'] for r in valid if r['inliers'] is not None]
    s=dict(frames=len(rows),valid_pct=pct(len(valid),len(rows)),invalid_frames=len(rows)-len(valid),gt_align_frames=len(gt),gt_reject_frames=len(neg),evaluated_frames=len(e),
           correct_pct=pct(sum(r['rmse_px'] is not None and r['rmse_px']<=threshold for r in gt),len(gt)),
           wrong_accept_pct=pct(sum(r['valid'] and (r['rmse_px'] is None or r['rmse_px']>threshold) for r in gt),len(gt)),
           false_reject_pct=pct(sum(not r['valid'] for r in gt),len(gt)),false_accept_pct=pct(sum(r['valid'] for r in neg),len(neg)),median_inliers=float(np.median(inliers)) if inliers else None)
    for key,fn in [('mean_frame_rmse_px',np.mean),('median_frame_rmse_px',np.median),('p95_frame_rmse_px',lambda e:np.percentile(e,95)),('max_frame_rmse_px',np.max),('rms_frame_rmse_px',lambda e:np.sqrt(np.mean(e*e)))]: s[key]=float(fn(e)) if len(e) else None
    for t in (1,3,5): s[f'within_{t}px_pct']=pct(int(np.sum(e<=t)),len(gt))
    return s


class Suite:
    def __init__(self,a):
        self.a=a; self.w=a.width; self.h=a.height; self.n=a.frames; self.root=Path(a.output).resolve()/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'); self.root.mkdir(parents=True)
        self.tables={}; self.cache={}; self.records=[]; self.issues=[]; self.motion_case=None
        json_out(self.root/'environment.json',dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),logical_cpus=os.cpu_count(),numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,opencv_threads=cv2.getNumThreads(),blas_threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},args=vars(a),rss_sample_ms=20 if psutil else None))

    def table(self,name,rows):
        self.tables.setdefault(name,[]).extend(rows); csv_out(self.root/f'{name}.csv',self.tables[name])

    def synth(self,name,poses,kind=None,value=None,neg=(),w=None,h=None):
        w,h=w or self.w,h or self.h; neg=set(neg)
        folder=self.root/'generated'/name; images=folder/'images'; ref=folder/'reference'; images.mkdir(parents=True); ref.mkdir(); gt={}
        base=texture(3*w,2*h,self.a.seed,self.a.source); other=texture(3*w,2*h,self.a.seed+913)
        # Larger canvas avoids black borders revealing the exact transform.
        C=np.array([[1.,0.,-w],[0.,1.,-h/2],[0.,0.,1.]])
        write(ref/'templateimg.jpg',cv2.warpPerspective(base,C,(w,h)))
        for i,A in enumerate(poses,1):
            im=cv2.warpPerspective(other if i in neg else base,A@C,(w,h))
            if kind and i>1: im=degrade(im,kind,value,np.random.default_rng(self.a.seed+i))
            write(images/f'frame_{i:04d}.jpg',im); gt[i]=None if i in neg else np.linalg.inv(A)
        json_out(folder/'ground_truth.json',{str(k):v.tolist() if v is not None else None for k,v in gt.items()})
        return ref,images,gt

    def motion_data(self):
        if self.motion_case is None: self.motion_case=self.synth('motion',motion(self.w,self.h,self.n,True))
        return self.motion_case

    def extract(self,ref,images,features,log):
        # Execute actual main1.main, intercepting only its final tracking call.
        with log.open('a',encoding='utf-8') as f, redirect_stdout(f), patch.object(sys,'argv',['main1.py',str(ref),str(images),str(features),str(features.parent/'unused')]), patch.object(main1,'part1',lambda *a,**kw:None):
            with RSS() as mem:
                t=time.perf_counter(); main1.main(); elapsed=time.perf_counter()-t
        return elapsed,mem.mib

    def run(self,case,data,strategy='hybrid',tag=None,disable=(),params=None,fresh=False,profile=False,visual=False,manual=None):
        ref,images,gt=data; tag=tag or strategy; folder=self.root/'runs'/case/tag; folder.mkdir(parents=True,exist_ok=True); features=self.root/'features'/case
        print(f'  {case}/{tag}',flush=True)
        if fresh or case not in self.cache: self.cache[case]=self.extract(ref,images,features,folder/'console.log')
        ft,fram=self.cache[case]; out=folder/'homographies'; out.mkdir(exist_ok=True)
        names=('load_feature_mat','match_descriptors','match_guided','ransac_homography','dlt_homography','refine_homography','save_homography')
        with (folder/'console.log').open('a',encoding='utf-8') as f, redirect_stdout(f), variant(disable,params), ExitStack() as es:
            times=es.enter_context(profile_calls(names)) if profile else {}
            with RSS() as mem:
                t=time.perf_counter(); tracker.part1(str(ref),str(images),str(features),str(out),strategy=strategy); elapsed=time.perf_counter()-t
        rows=self.measure(data,out,manual,folder if visual else None); csv_out(folder/'per_frame.csv',rows)
        s=summarize(rows,self.a.threshold); n=len(rows)
        s.update(case=case,variant=tag,strategy=strategy,feature_seconds=ft,tracking_seconds=elapsed,total_seconds=ft+elapsed,tracking_ms_per_frame=elapsed*1000/n,end_to_end_ms_per_frame=(elapsed+ft)*1000/n,end_to_end_fps=n/(elapsed+ft),feature_peak_rss_mib=fram,tracking_peak_rss_mib=mem.mib,profiled=profile)
        if times:
            pr=[dict(stage=k,seconds=v[0],ms_per_frame=v[0]*1000/n,calls=v[1]) for k,v in times.items()]
            for k,v in [('other_tracking',max(0,elapsed-sum(v[0] for v in times.values()))),('feature_extraction',ft)]: pr.append(dict(stage=k,seconds=v,ms_per_frame=v*1000/n,calls=None))
            csv_out(folder/'profile.csv',pr)
            fig,ax=plt.subplots(figsize=(8,4)); ax.barh([r['stage'] for r in pr],[r['ms_per_frame'] for r in pr]); ax.set_xlabel('Exclusive ms/frame'); fig.tight_layout(); fig.savefig(folder/'profile.png',dpi=180); plt.close(fig)
        json_out(folder/'summary.json',s); self.records.append(s); csv_out(self.root/'all_runs.csv',self.records)
        return s,rows

    def measure(self,data,out,manual,visual):
        ref,images,gt=data; frames=tracker.list_frames(str(images)); files={p.stem:p for p in images.iterdir() if p.is_file() and p.suffix.lower() in EXTS}
        if not frames or len({n for n,_,_ in frames})!=len(frames): raise ValueError(f'Empty or duplicate numbered frames: {images}')
        annotations={}
        if manual:
            with Path(manual).open(newline='') as f:
                for r in csv.DictReader(f): annotations.setdefault(int(r['frame']),[]).append([float(r[k]) for k in ('x','y','ref_x','ref_y')])
            if set(annotations)-{n for n,_,_ in frames}: raise ValueError('Landmark CSV contains unknown frames')
        reference,_=tracker.reference_image(str(ref),str(images)); refim=read(reference); rh,rw=refim.shape[:2]
        log={e['frame']:e for e in json.loads((out/'tracking_log.json').read_text())}; rows=[]; matrices={}
        for n,numstr,name in frames:
            p=out/f'homography_{numstr}.mat'; H=None
            if p.is_file():
                m=loadmat(p).get('H')
                if m is not None and m.shape==(3,3) and np.all(np.isfinite(m)) and np.linalg.matrix_rank(m)==3: H=m
            matrices[n]=H; expected='unknown'; err=None; samples=0; overlap=None
            if gt is not None:
                if gt[n] is None: expected='reject'
                else:
                    w,h=tracker.image_size(str(files[name])); pts=grid(w,h); dst=project(gt[n],pts)
                    visible=np.isfinite(dst).all(axis=1)&(dst[:,0]>=0)&(dst[:,0]<=rw-1)&(dst[:,1]>=0)&(dst[:,1]<=rh-1)
                    samples=int(visible.sum()); overlap=float(visible.mean()*100)
                    if samples>=4: expected='align'; err=error(H,pts[visible],dst[visible])
            elif n in annotations:
                p=np.asarray(annotations[n]); samples=len(p); expected='align'; err=error(H,p[:,:2],p[:,2:])
            e=log.get(n,{}); rows.append(dict(frame=n,filename=files[name].name,valid=H is not None,expected=expected,rmse_px=err,evaluation_points=samples,grid_overlap_pct=overlap,method=e.get('method'),inliers=e.get('inliers'),reason=e.get('reason')))
        if visual:
            d=visual/'visualizations'; d.mkdir(exist_ok=True); picks=set(np.linspace(0,len(rows)-1,min(6,len(rows)),dtype=int).tolist()); measured=[i for i,r in enumerate(rows) if r['rmse_px'] is not None]; rejected=[i for i,r in enumerate(rows) if not r['valid']]
            if measured: picks.add(max(measured,key=lambda i:rows[i]['rmse_px']))
            if rejected: picks.add(rejected[0])
            for i in sorted(picks):
                r=rows[i]; H=matrices[r['frame']]; im=read(images/r['filename']); panels=[refim,cv2.resize(im,(rw,rh))]; labels=['reference','current']
                if H is not None:
                    warp=cv2.warpPerspective(im,H,(rw,rh)); mask=cv2.warpPerspective(np.ones(im.shape[:2],np.uint8),H,(rw,rh),flags=cv2.INTER_NEAREST)>0
                    yy,xx=np.indices((rh,rw)); checker=refim.copy(); use=mask & (((xx//40+yy//40)%2)==0); checker[use]=warp[use]; blend=refim.copy(); blend[mask]=cv2.addWeighted(refim,.5,warp,.5,0)[mask]
                    panels += [warp,checker,blend]; labels += ['warped','checkerboard','overlay']
                for label,panel in zip(labels,panels): write(d/f"{r['frame']:04d}_{label}.png",panel)
        return rows

    def plot(self,name,series,xlabel='Frame',ylabel='Frame RMSE (px)',threshold=None):
        fig,ax=plt.subplots(figsize=(8,4.4))
        for label,x,y in series: ax.plot(x,[np.nan if v is None else v for v in y],marker='.' if len(x)<30 else None,label=label)
        if threshold is not None: ax.axhline(threshold,ls='--',color='gray',label=f'{threshold:g} px threshold')
        ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); d=self.root/'plots'; d.mkdir(exist_ok=True); fig.savefig(d/f'{name}.png',dpi=180); plt.close(fig)

    def accuracy(self):
        s,r=self.run('motion',self.motion_data(),visual=True); self.table('accuracy',[s]); self.plot('accuracy',[('hybrid',[v['frame'] for v in r],[v['rmse_px'] for v in r])],threshold=self.a.threshold)

    def strategies(self):
        stats=[]; lines=[]
        for strategy in STRATEGIES:
            s,r=self.run('motion',self.motion_data(),strategy,tag='compare_'+strategy); stats.append(s); lines.append((strategy,[v['frame'] for v in r],[v['rmse_px'] for v in r]))
        self.table('strategy_comparison',stats); self.plot('strategy_error',lines,threshold=self.a.threshold)
        self.plot('strategy_acceptance',[(r['strategy'],[r['strategy']],[r['correct_pct']]) for r in stats],xlabel='Strategy',ylabel='Correct frames (%)')

    def robustness(self):
        levels={'noise':[0,5,10,20,40],'blur':[1,5,11,21,31],'brightness':[.4,.7,1,1.3,1.6],'occlusion':[0,.1,.25,.5,.75],'rotation':[0,10,20,30,45],'scale':[.5,.75,1,1.5,2],'overlap':[1,.75,.5,.25,.1]}
        for kind,values in levels.items():
            if self.a.quick: values=[values[0],values[len(values)//2],values[-1]]
            rows=[]
            for v in values:
                n=3 if self.a.quick else 7; poses=[np.eye(3)]
                for i in range(1,n):
                    if kind=='rotation': A=pose(self.w,self.h,angle=v)
                    elif kind=='scale': A=pose(self.w,self.h,scale=v)
                    elif kind=='overlap': A=pose(self.w,self.h,dx=(1-v)*self.w)
                    else: A=pose(self.w,self.h,dx=(.04+(i-n/2)*.005)*self.w,angle=3)
                    poses.append(A)
                name=f'robust_{kind}_{v:g}'; data=self.synth(name,poses,kind,v); s,r=self.run(name,data); target=r[1:]; stats=summarize(target,self.a.threshold)
                stats.update(test=kind,level=v,tracking_seconds=s['tracking_seconds'],mean_grid_overlap_pct=float(np.mean([x['grid_overlap_pct'] for x in target]))); rows.append(stats)
            self.table('robustness',rows)
            for key,yl in [('median_frame_rmse_px','Median frame RMSE (px)'),('correct_pct','Correct frames (%)')]: self.plot(f'robust_{kind}_{key}',[(kind,[r['level'] for r in rows],[r[key] for r in rows])],kind,yl)

    def cuts(self):
        k=max(4,self.n//3); data=self.synth('cuts',motion(self.w,self.h,3*k),neg=range(k+1,2*k+1)); s,r=self.run('cuts',data,visual=True)
        ret=2*k+1; recovered=[x['frame'] for x in r if x['frame']>=ret and x['rmse_px'] is not None and x['rmse_px']<=self.a.threshold]
        self.table('failure_analysis',[dict(s,return_frame=ret,first_correct_frame=recovered[0] if recovered else None,recovery_delay_final_outputs=recovered[0]-ret if recovered else None)])
        self.plot('cuts_acceptance',[('expected align',[x['frame'] for x in r],[int(x['expected']=='align') for x in r]),('valid output',[x['frame'] for x in r],[int(x['valid']) for x in r])],ylabel='Acceptance (0/1)')
        data=self.synth('blank',motion(self.w,self.h,6))
        # No observable correspondences: expect abstention, even though a physical pose exists.
        for i in (3,4):
            write(data[1]/f'frame_{i:04d}.jpg',np.full((self.h,self.w,3),127,np.uint8)); data[2][i]=None
        json_out(data[1].parent/'ground_truth.json',{str(k):v.tolist() if v is not None else None for k,v in data[2].items()})
        s,r=self.run('blank',data,visual=True); self.table('failure_analysis',[s])

    def ablation(self):
        steps=['normalization','rootsift','mutual','guided','lm','validation']; rows=[]
        for i in range(len(steps)+1):
            disable=steps[i:]; tag='A_basic' if i==0 else f'{chr(65+i)}_add_{steps[i-1]}'
            s,_=self.run('motion',self.motion_data(),'direct',tag=tag,disable=disable); rows.append(dict(s,disabled=';'.join(disable)))
        s,_=self.run('motion',self.motion_data(),tag='H_hybrid'); rows.append(dict(s,disabled='')); self.table('ablation',rows); self.plot('ablation',[('correct frames',list('ABCDEFGH'),[r['correct_pct'] for r in rows])],xlabel='Configuration',ylabel='Correct frames (%)')

    def sensitivity(self):
        for key,levels in {'ratio':[.6,.7,.8,.9],'threshold':[1,2,3.5,5,8],'radius':[1,2,3,5,10],'iterations':[100,500,1000,2000]}.items():
            if self.a.quick: levels=[levels[0],levels[len(levels)//2],levels[-1]]
            rows=[]
            for v in levels:
                s,_=self.run('motion',self.motion_data(),tag=f'sensitivity_{key}_{v}',params={key:v}); rows.append(dict(s,parameter=key,value=v))
            self.table('sensitivity',rows); self.plot(f'sensitivity_{key}',[(key,levels,[r['correct_pct'] for r in rows])],key,'Correct frames (%)')

    def runtime(self):
        rows=[]
        for strategy in STRATEGIES:
            for i in range(self.a.repeats):
                s,_=self.run('motion',self.motion_data(),strategy,tag=f'timing_{strategy}_{i+1}',fresh=True); rows.append(dict(s,repeat=i+1))
        self.table('runtime',rows); med=[]
        for strategy in STRATEGIES:
            group=[r for r in rows if r['strategy']==strategy]; keys=['feature_seconds','tracking_seconds','total_seconds','tracking_ms_per_frame','end_to_end_ms_per_frame','end_to_end_fps','feature_peak_rss_mib','tracking_peak_rss_mib']
            med.append(dict(strategy=strategy,repeats=len(group),**{f'median_{k}':float(np.median([r[k] for r in group if r[k] is not None])) if any(r[k] is not None for r in group) else None for k in keys}))
        self.table('runtime_medians',med); self.run('motion',self.motion_data(),tag='profile_hybrid',profile=True)

    def scalability(self):
        rows=[]; counts=[8,16] if self.a.quick else self.a.scalability_frames; specs=[('frames',n,self.w,self.h) for n in counts]
        specs += [('pixels',min(self.n,30),int(self.w*f),int(self.h*f)) for f in ([.75,1] if self.a.quick else [.5,1,1.5,2])]
        for sweep,n,w,h in specs:
            name=f'scale_{sweep}_{n}_{w}x{h}'; data=self.synth(name,motion(w,h,n),w=w,h=h)
            for i in range(self.a.repeats):
                s,_=self.run(name,data,tag=f'repeat_{i+1}',fresh=True); rows.append(dict(s,sweep=sweep,value=n if sweep=='frames' else w*h,repeat=i+1,width=w,height=h))
            self.table('scalability',rows[-self.a.repeats:])
        for sweep in ('frames','pixels'):
            vals=sorted({r['value'] for r in rows if r['sweep']==sweep}); med=[float(np.median([r['total_seconds'] for r in rows if r['sweep']==sweep and r['value']==v])) for v in vals]; self.plot(f'scalability_{sweep}',[('median',vals,med)],sweep,'End-to-end seconds')

    def real(self):
        data={name:(Path(ref).resolve(),Path(im).resolve()) for name,im,ref in self.a.real}; root=Path(self.a.datasets); manual=dict(self.a.landmarks)
        if root.is_dir():
            for folder in sorted(root.iterdir()):
                if not folder.is_dir(): continue
                im=folder/'images' if (folder/'images').is_dir() else folder; ref=folder/'reference' if (folder/'reference').is_dir() else folder
                if any(p.is_file() and p.suffix.lower() in EXTS and p.stem[-1:].isdigit() for p in im.iterdir()): data.setdefault(folder.name,(ref.resolve(),im.resolve()))
        if not data:
            print('  No real datasets found; use --real NAME IMAGES REFDIR or --datasets DIR.'); self.issues.append(dict(test='real',message='No real datasets supplied (skipped)')); return
        for name,(ref,im) in data.items():
            if Path(name).name!=name or name in ('','.','..'): raise ValueError('Dataset name must be a simple directory name')
            case='real_'+name; s,r=self.run(case,(ref,im,None),visual=True,manual=manual.get(name)); self.table('real_world',[s]); self.plot(case+'_inliers',[('accepted inliers',[x['frame'] for x in r],[x['inliers'] if x['valid'] else None for x in r])],ylabel='Inliers')
            if any(x['rmse_px'] is not None for x in r): self.plot(case+'_error',[('manual landmarks',[x['frame'] for x in r],[x['rmse_px'] for x in r])],threshold=self.a.threshold)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--all',action='store_true'); p.add_argument('--tests',nargs='+',choices=TESTS); p.add_argument('--quick',action='store_true',help='Small smoke suite, not report-quality'); p.add_argument('--source',help='Optional textured planar image'); p.add_argument('--datasets',default='datasets'); p.add_argument('--real',nargs=3,action='append',default=[],metavar=('NAME','IMAGES','REFDIR')); p.add_argument('--landmarks',nargs=2,action='append',default=[],metavar=('NAME','CSV')); p.add_argument('--output',default='report_results'); p.add_argument('--seed',type=int,default=42); p.add_argument('--width',type=int); p.add_argument('--height',type=int); p.add_argument('--frames',type=int); p.add_argument('--threshold',type=float,default=3.); p.add_argument('--repeats',type=int); p.add_argument('--opencv-threads',type=int,default=1); p.add_argument('--scalability-frames',type=int,nargs='+',default=[50,100,250,500,1000]); a=p.parse_args()
    a.width=a.width or (320 if a.quick else 640); a.height=a.height or (240 if a.quick else 480); a.frames=a.frames or (9 if a.quick else 80); a.repeats=a.repeats or (1 if a.quick else 3)
    if a.all and a.tests: p.error('Choose --all or --tests, not both')
    if min(a.width,a.height)<100 or a.frames<3 or a.repeats<1 or a.threshold<=0 or any(n<3 for n in a.scalability_frames): p.error('Invalid dimensions, frame count, repeats or threshold')
    cv2.setNumThreads(a.opencv_threads); cv2.setRNGSeed(a.seed); suite=Suite(a); tests=TESTS if a.all else (a.tests or ('accuracy','strategies','cuts','real')); print(f'Results: {suite.root}',flush=True)
    for test in tests:
        print(f'[{test}]',flush=True)
        try: getattr(suite,test)()
        except Exception as e:
            import traceback
            traceback.print_exc(); suite.issues.append(dict(test=test,message=str(e),traceback=traceback.format_exc()))
        json_out(suite.root/'issues.json',suite.issues)
    print(f'Finished. Results: {suite.root}',flush=True); return 1 if any('traceback' in i for i in suite.issues) else 0

if __name__=='__main__': raise SystemExit(main())
