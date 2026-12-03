"""Image-evidence check on frames not sampled by the joint marking solver.
This measures directional ridge support, not ground-truth reprojection error.
Use identical frames and masks to compare candidate Hc files. No corrections.
"""
from pathlib import Path
import argparse,json,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import cv2,numpy as np
from scipy.io import loadmat
from motion import project,read_small
from calibrate import sample_curves
from template_fit import fields,pieces,lookup

def check(paths, masks, graphics, calibrations, model, count=20):
    curves=loadmat(model,simplify_cells=True)['lines']
    groups=[(str(side)+'_'+name,sample_curves([c],.10)) for side in (0,1) for name,c in pieces(curves,side) if name in ('lane_far','lane_near','free_throw','free_arc','three_arc','corner_far','corner_near')]
    groups += [('midcourt',sample_curves([curves[1]],.10)),('center_circle',sample_curves([curves[2]],.10))]
    # joint_calibration observes frames at indices 0,4,8,...; sample other indices.
    candidates=np.flatnonzero(np.arange(len(paths))%4!=0);ids=candidates[np.linspace(0,len(candidates)-1,min(count,len(candidates)),dtype=int)]
    result={name:[] for name in calibrations}
    for i in ids:
        im,_=read_small(paths[i]);valid=(masks[i]*(1-graphics)).astype(np.uint8)
        bank,_=fields(im,valid)
        for name,Hc in calibrations.items():
            h=Hc[i];vals=[];ng=0;points=0
            if np.isfinite(h).all():
                H=np.linalg.inv(h)
                for label,p in groups:
                    d=np.c_[p,np.ones(len(p))]@H[2]
                    if not (np.all(d>0) or np.all(d<0)):continue
                    q=project(H,p);t=np.gradient(q,axis=0);ok=(lookup(valid,q,0)>0)&np.isfinite(q).all(1)
                    if ok.sum()<8:continue
                    angle=np.rint((np.arctan2(t[:,1],t[:,0])%np.pi)*12/np.pi).astype(int)%12
                    q=q[ok];angle=angle[ok];z=np.zeros(len(q))
                    for k in range(12):
                        j=angle==k
                        if j.any():z[j]=lookup(bank[k],q[j],cval=40)
                    vals.append(float(np.mean(np.exp(-z/3))));ng+=1;points+=len(q)
            result[name].append({'frame':int(i+1),'score':float(np.mean(vals)) if len(vals)>=2 else None,'visible_groups':ng,'samples':points})
    summary={}
    for name,r in result.items():
        scores=[x['score'] for x in r if x['score'] is not None];summary[name]={'evaluated_frames':len(r),'scored_frames':len(scores),'median_support':float(np.median(scores)) if scores else None,'mean_support':float(np.mean(scores)) if scores else None,'p10_support':float(np.percentile(scores,10)) if scores else None,'frames':r}
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('images',type=Path);p.add_argument('results',type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--samples',type=int,default=20);p.add_argument('--model',type=Path,default=Path(__file__).with_name('courtmodel.mat'));a=p.parse_args();cv2.setNumThreads(3)
    paths=sorted(a.images.glob('*.jpg'),key=lambda p:int(p.stem));masks=np.load(a.results/'floor_masks.npz')['masks'];graphics=(cv2.imread(str(a.results/'graphics.png'),0)>0).astype(np.uint8)
    hs={'new':np.load(a.results/'joint_calibration.npz')['Hc']}
    if a.baseline:hs['baseline']=np.load(a.baseline/'joint_calibration.npz')['Hc']
    out=check(paths,masks,graphics,hs,a.model,a.samples);(a.results/'marking_support.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:{a:b for a,b in v.items() if a!='frames'} for k,v in out.items()},indent=2))
