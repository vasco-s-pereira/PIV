"""Player minimap: no input ID column is read until optional evaluation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from minimap_tracker import *
from scipy.signal import savgol_filter

COLORS=[(48,38,35),(245,245,245),(20,160,230)]
INK=(39,61,83); WOOD=(190,216,235)

def color(g,ref=None):
    if g<0:return (145,145,145)
    if ref is not None and g==ref:return COLORS[2]
    idx=g-(ref is not None and ref<g); return COLORS[min(idx,2)]
def group_name(g,ref=None,groups=2):
    if g<0:return 'Unknown'
    if ref is not None and g==ref:return 'Referee (candidate)'
    if groups==3 and ref is None:return f'Group {g+1}'
    return 'Team '+chr(65+g-(ref is not None and ref<g))

def text(im,s,xy,scale=.48,fg=(255,255,255),bg=(25,25,25)):
    cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,bg,3,cv2.LINE_AA);cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,fg,1,cv2.LINE_AA)

def draw_court(curves,width=800,height=450):
    im=np.full((height,width,3),(37,40,44),np.uint8); scale=min((width-66)/L,(height-78)/W); offset=np.array([(width-scale*L)/2,43.]); A=np.array([[scale,0,offset[0]],[0,scale,offset[1]],[0,0,1.]])
    q=np.rint(project(A,[[0,0],[L,W]])).astype(int);cv2.rectangle(im,tuple(q[0]),tuple(q[1]),WOOD,-1)
    for c in curves:cv2.polylines(im,[np.rint(project(A,c)).astype(np.int32)],False,INK,2,cv2.LINE_AA)
    return im,A

def render(images,homographies,out,D,ids,lab,confidence,model,fps,ref=None,smooth_window=0,groups=2):
    files=sorted((p for p in Path(images).glob('*.jpg') if p.stem.isdigit()),key=lambda p:int(p.stem)); curves=loadmat(model,simplify_cells=True)['lines'];base,A=draw_court(curves)
    coords=D['xy'].copy()
    if smooth_window:
        if smooth_window<3 or smooth_window%2==0:raise ValueError('Smooth window must be odd and >=3')
        for tid in np.unique(ids[ids>=0]):
            a=np.flatnonzero(ids==tid); parts=np.split(a,np.flatnonzero(np.diff(D['frames'][a])!=1)+1)
            for k in parts:
                n=min(smooth_window,len(k) if len(k)%2 else len(k)-1)
                if n>=3:coords[k]=savgol_filter(coords[k],n,min(2,n-1),axis=0)
    out.mkdir(parents=True,exist_ok=True);writer=cv2.VideoWriter(str(out/'minimap.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1600,450));
    if not writer.isOpened():raise RuntimeError('Cannot open MP4 writer')
    clean=cv2.VideoWriter(str(out/'minimap_only.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(800,450))
    if not clean.isOpened():
        writer.release(); raise RuntimeError('Cannot open clean minimap MP4 writer')
    montage=[]; sample=set(np.linspace(0,len(files)-1,min(len(files),8),dtype=int));
    for i,p in enumerate(files):
        f=int(p.stem); im=read_image(p); h,w=im.shape[:2]; left=cv2.resize(im,(800,450)); S=np.diag([800/w,450/h,1.]); right=base.copy(); ks=np.flatnonzero((D['frames']==f)&(ids>=0)); hp=Path(homographies)/f'homography_{p.stem}.mat'
        if hp.exists():
            H=loadmat(hp)['Hc'];
            if np.isfinite(H).all():
                try:
                    inv=S@np.linalg.inv(H)
                    for c in curves:
                        q=project(inv,c);d=np.c_[c,np.ones(len(c))]@inv[2]
                        if np.isfinite(q).all() and abs(q).max()<1e5 and (np.all(d>0) or np.all(d<0)):cv2.polylines(left,[np.rint(q).astype(np.int32)],False,(65,205,100),1,cv2.LINE_AA)
                except np.linalg.LinAlgError:pass
        points=[]
        for k in ks:
            x,y,bw,bh=D['b'][k];a=np.rint([x*800/w,y*450/h]).astype(int);b=np.rint([(x+bw)*800/w,(y+bh)*450/h]).astype(int); c=color(lab[k],ref);cv2.rectangle(left,tuple(a),tuple(b),(20,20,20),3);cv2.rectangle(left,tuple(a),tuple(b),c,1);text(left,str(ids[k]),(a[0]+2,max(a[1]-4,14)),.55)
            foot=np.rint([(x+bw/2)*800/w,(y+bh)*450/h]).astype(int);cv2.circle(left,tuple(foot),3,c,-1,cv2.LINE_AA)
            pos=project(A,coords[k])[0]
            if not np.isfinite(pos).all() or np.any(abs(pos)>1e5):continue
            pt=tuple(np.rint(pos).astype(int));points.append((pt,c,str(ids[k])))
        # Draw the true positions first, then move text labels only to avoid collisions.
        for pt,c,label in points:
            cv2.circle(right,pt,8,(27,34,41),-1,cv2.LINE_AA);cv2.circle(right,pt,6,c,-1,cv2.LINE_AA)
        occupied=[]
        for pt,c,label in points:
            tw,th=cv2.getTextSize(label,0,.47,1)[0]; chosen=None
            for radius in (13,24,36,49,65):
                for angle in (-np.pi/2,0,np.pi/2,np.pi,-np.pi/4,np.pi/4,-3*np.pi/4,3*np.pi/4):
                    xx=int(pt[0]+radius*np.cos(angle)-tw/2); yy=int(pt[1]+radius*np.sin(angle)+th/2)
                    box=(xx-3,yy-th-3,xx+tw+3,yy+3)
                    if box[0]<5 or box[2]>795 or box[1]<31 or box[3]>419:continue
                    if any(box[0]<r[2] and box[2]>r[0] and box[1]<r[3] and box[3]>r[1] for r in occupied):continue
                    if any(box[0]-7<=p[0]<=box[2]+7 and box[1]-7<=p[1]<=box[3]+7 for p,_,_ in points):continue
                    chosen=(xx,yy,box);break
                if chosen:break
            if chosen is None:chosen=(pt[0]+8,pt[1]-7,(pt[0]+5,pt[1]-th-10,pt[0]+tw+11,pt[1]-4))
            xx,yy,box=chosen;occupied.append(box);cv2.line(right,pt,(xx+tw//2,yy-th//2),(60,70,80),1,cv2.LINE_AA);cv2.rectangle(right,(box[0],box[1]),(box[2],box[3]),(30,35,40),-1);cv2.putText(right,label,(xx,yy),0,.47,(255,255,255),1,cv2.LINE_AA)
        text(left,f'FRAME {f}  |  {len(ks)} observed players',(10,21),.55);text(right,'METRIC COURT  |  28.65 x 15.24 m',(25,26),.58)
        for n,g in enumerate(sorted(set(lab[lab>=0]))):
            xx=25+n*195;cv2.circle(right,(xx+7,425),8,color(g,ref),-1,cv2.LINE_AA);text(right,group_name(g,ref,groups),(xx+20,430),.50)
        frame=np.hstack([left,right]);writer.write(frame);clean.write(right)
        if i in sample:montage.append(cv2.resize(frame,(1200,338)))
    writer.release();clean.release()
    if montage:cv2.imencode('.jpg',np.vstack(montage))[1].tofile(str(out/'minimap_montage.jpg'))
    return coords

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('images',type=Path);p.add_argument('homographies',type=Path);p.add_argument('boxes',type=Path);p.add_argument('out',type=Path);p.add_argument('--fps',type=float,default=30);p.add_argument('--model',type=Path,default=Path(__file__).with_name('courtmodel.mat'));p.add_argument('--groups',type=int,choices=[2,3],default=2);p.add_argument('--referee-cluster',type=int,choices=[1,2,3],help='Optional confirmed 1-based cluster for generic person detections; not inferred from player-only annotations');p.add_argument('--floor-center',type=Path);p.add_argument('--max-gap-seconds',type=float,default=6.);p.add_argument('--smooth-window',type=int,default=0);p.add_argument('--evaluate',action='store_true',help='Only after inference: compare output with GT IDs in same input rows');p.add_argument('--team-labels',type=Path,help='Optional evaluation-only JSON GT ID -> visual team label (0/1)');p.add_argument('--no-video',action='store_true');a=p.parse_args();cv2.setNumThreads(2);cv2.setRNGSeed(42)
    if a.fps<=0:p.error('fps must be positive')
    if a.referee_cluster is not None and (a.groups!=3 or a.referee_cluster>a.groups):p.error('Referee cluster requires --groups 3')
    if a.team_labels and not a.evaluate:p.error('--team-labels is evaluation-only and requires --evaluate')
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):p.error('Output directory must be empty')
    t=time.perf_counter();D=prepare(a.images,a.homographies,a.boxes,np.load(a.floor_center) if a.floor_center else None); feature_time=time.perf_counter()-t
    t=time.perf_counter();D['prob'],ref,group_diag=fit_groups(D,a.groups);ref=a.referee_cluster-1 if a.referee_cluster is not None else ref;D['app']=np.c_[D['torso']*.8,D['shorts']*.6]; y,tr=track(D,'iou_hybrid',a.fps,max_age=max(1,round(.4*a.fps))); ids,links=gallery_stitch(D,y,tr,D['gallery'],D['gallery_quality'],D['hogdim'],a.fps,max_gap=round(a.max_gap_seconds*a.fps)); lab,conf=consensus(D,ids); lab[(conf<.58)|(ids<0)]=-1; association_time=time.perf_counter()-t
    t=time.perf_counter();coords=D['xy'] if a.no_video else render(a.images,a.homographies,a.out,D,ids,lab,conf,a.model,a.fps,ref,a.smooth_window,a.groups);render_time=time.perf_counter()-t
    with (a.out/'tracks.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','track_id','group','cluster_affinity','x','y','w','h','court_x_m','court_y_m','display_x_m','display_y_m','outside_court']);
        for k in range(len(ids)):
            pos=D['xy'][k];outside=bool(np.isfinite(pos).all() and np.any((pos<0)|(pos>[L,W])));w.writerow([D['frames'][k],ids[k],group_name(lab[k],ref,a.groups),round(float(conf[k]),4),*D['b'][k],*pos,*coords[k],int(outside)])
    valid=ids>=0; np.savetxt(a.out/'mot_predictions.txt',np.c_[D['frames'][valid],ids[valid],D['b'][valid],np.ones((valid.sum(),1)),np.full((valid.sum(),3),-1)],delimiter=',',fmt=['%d','%d','%.2f','%.2f','%.2f','%.2f','%.2f','%d','%d','%d'])
    report={'detections':len(ids),'projected':int(valid.sum()),'tracklets':len(tr),'final_tracks':len(np.unique(ids[valid])),'links':links,'floor_center':D['floor_center'].tolist(),'group_counts':{str(int(g)+1):int((lab==g).sum()) for g in np.unique(lab)},'unknown_groups':int((lab<0).sum()),'time_s':{'feature_extraction':feature_time,'association':association_time,'render':render_time},'group_diagnostic':group_diag,'referee_status':'No referee class inferred' if ref is None else 'Experimental candidate cluster; not a verified referee detection'}
    # Only here, after prediction/export, is ground-truth identity loaded.
    if a.evaluate:
        gt=np.loadtxt(a.boxes,delimiter=',',usecols=(1,),ndmin=1)[D['idx']].astype(int);report['evaluation']=evaluate(D['frames'],ids,gt);report['evaluation_before_stitch']=evaluate(D['frames'],y,gt)
        if a.team_labels:
            labels=json.loads(a.team_labels.read_text()); true=np.array([labels.get(str(g),-1) for g in gt]); keep=true>=0; ok=keep&(lab>=0); report['team_evaluation']={'known':int(keep.sum()),'assigned':int(ok.sum()),'accuracy_best_cluster_permutation':float(max(np.sum(lab[ok]==true[ok]),np.sum((1-lab[ok])==true[ok]))/max(1,keep.sum())) if a.groups==2 else None}
    (a.out/'report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
