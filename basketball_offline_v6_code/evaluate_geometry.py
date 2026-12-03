"""Approximate visual development evaluation; never used during calibration.
Hc in joint_calibration.npz maps width-640 processing image to metres.
Golden State uses point correspondences; other clips use point-to-curve error.
"""
from pathlib import Path
import argparse,csv,json,numpy as np
from scipy.io import loadmat
from motion import project
from template_fit import pieces,W,Y

def distance(p,q):
    a=q[:-1];v=q[1:]-a;t=np.clip(np.sum((p-a)*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1e-8),0,1);return float(np.min(np.linalg.norm(p-a-t[:,None]*v,axis=1)))

def evaluate(H,rows,curves,clip,frame_stride=1):
    names={'baseline_left':[np.array([[0,0],[0,Y]])],'baseline_right':[np.array([[W,0],[W,Y]])],'far_sideline':[np.array([[0,0],[W,0]])],'near_sideline':[np.array([[0,Y],[W,Y]])],'midcourt':[curves[1]]}
    for side in (0,1):
        prefix='left_' if side==0 else 'right_';ps=dict(pieces(curves,side))
        for name,c in ps.items():names[prefix+name]=[c]
        # The complete three-point marking includes the straight corner sections.
        names[prefix+'three_arc']=[ps[k] for k in ('three_arc','corner_far','corner_near')]
    result=[]
    for r in rows:
        frame=(int(r['frame'])-1)*frame_stride
        if frame>=len(H) or not np.isfinite(H[frame]).all():result.append({**r,'error_px':None});continue
        h=np.linalg.inv(H[frame])
        if clip=='gold':
            p=np.array([float(r['u_px']),float(r['v_px'])]);q=project(h,np.array([[float(r['x_ft']),float(r['y_ft'])]])*.3048)[0];e=float(np.linalg.norm(p-q))
        else:
            p=np.array([float(r['u']),float(r['v'])]);e=min(distance(p,project(h,c)) for c in names[r['marking']])
        result.append({**r,'error_px':e})
    e=np.array([r['error_px'] for r in result if r['error_px'] is not None]);return {'observations':len(rows),'evaluated':len(e),'median_px':float(np.median(e)) if len(e) else None,'mean_px':float(np.mean(e)) if len(e) else None,'p95_px':float(np.percentile(e,95)) if len(e) else None,'max_px':float(np.max(e)) if len(e) else None,'points':result}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('--clip',required=True,choices=['gold','no','det']);p.add_argument('--frame-stride',type=int,default=1,help='2 for Detroit native 60 FPS using every-other-frame development labels');p.add_argument('--model',type=Path,default=Path(__file__).with_name('courtmodel.mat'));p.add_argument('--out',type=Path);a=p.parse_args();d=Path(__file__).with_name('evaluation');f=d/('gold_landmarks.csv' if a.clip=='gold' else 'marking_eval.csv')
    rows=list(csv.DictReader(f.open()));rows=[r for r in rows if a.clip=='gold' or r['clip']==a.clip];H=np.load(a.results/'joint_calibration.npz')['Hc'];curves=loadmat(a.model,simplify_cells=True)['lines'];report=evaluate(H,rows,curves,a.clip,a.frame_stride);print(json.dumps({k:v for k,v in report.items() if k!='points'},indent=2));
    if a.out:a.out.write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
