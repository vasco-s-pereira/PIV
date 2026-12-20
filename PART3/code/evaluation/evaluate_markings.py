"""Evaluate point and boundary labels using original frame names (640x360 labels)."""
import argparse,csv,json
from pathlib import Path
import sys
import numpy as np

# pipeline modules are one folder up, in CODE/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from geometry import project


def stats(e):
    return dict(n=len(e),median_px=float(np.median(e)),mean_px=float(np.mean(e)),max_px=float(np.max(e))) if e else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('predictions',type=Path);p.add_argument('--points',type=Path,default=Path(__file__).with_name('landmarks_clip6.csv'));p.add_argument('--boundaries',type=Path,default=Path(__file__).with_name('boundary_labels.csv'));a=p.parse_args()
    d=np.load(a.predictions);H={int(Path(n).stem):h@np.diag([2.,2.,1.]) for n,h in zip(d['frame_names'],d['Hc'])};points=[];boundaries={}
    for o in csv.DictReader(a.points.open()):
        i=int(o['frame'])
        if i not in H:continue
        q=project(np.linalg.inv(H[i]),[[float(o['x_ft'])*.3048,float(o['y_ft'])*.3048]])[0];points.append(float(np.linalg.norm(q-[float(o['u_px']),float(o['v_px'])])))
    lines={'right_baseline':[1.,0.,-28.6512],'far_sideline':[0.,1.,0.]}
    for o in csv.DictReader(a.boundaries.open()):
        i=int(o['frame']);k=o['marking']
        if i not in H:continue
        l=H[i].T@lines[k];v=abs(l@np.array([float(o['u_px']),float(o['v_px']),1.]))/np.linalg.norm(l[:2]);boundaries.setdefault(k,[]).append(float(v))
    print(json.dumps(dict(points=stats(points),boundaries={k:stats(e) for k,e in boundaries.items()},combined_boundary=stats(sum(boundaries.values(),[]))),indent=2))
if __name__=='__main__':main()
