"""One joint absolute calibration of all registered images.
Relative SIFT correspondence terms maintain temporal consistency; semantic straight-line
constraints anchor the graph in metric court coordinates. No per-frame correction or interpolation.
Inspired by model/line matching (Farin) and segment reprojection (TVCalib), not their exact methods.
"""
import cv2,numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import least_squares
from scipy.io import loadmat
from motion import project,norm,read_small,errors
from calibrate import line_segments,WORLD8
from semantic import boundary_observation,coherent_arc,sample as sample_image


def observations(paths,G,T,C,lane,model,graphics,masks,step=4,center=None):
    curves=loadmat(model,simplify_cells=True)['lines'];W=28.6512;Y=15.24
    local=[cv2.getPerspectiveTransform(WORLD8[:4],lane[:4]),cv2.getPerspectiveTransform(WORLD8[4:],lane[4:])]
    # Each straight marking is explicitly labelled by its metric endpoints.
    lines=[]
    for side in (0,1):
        x=0 if side==0 else W;x1=W/2
        for y in (0,Y):lines.append((side,np.array([[x,y],[x1,y]]), 'far_sideline' if y==0 else 'near_sideline'))
        lines.append((side,np.array([[x,0],[x,Y]]),'baseline'))
        for k in ([3,4,5,7,8] if side==0 else [13,14,15,17,18]):lines.append((side,curves[k],f'line{k}'))
    lines.append((-1,curves[1],'midcourt'))
    output=[];counts={};detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    for i in range(0,len(paths),step):
        if not np.isfinite(G[i]).all():continue
        im,_=read_small(paths[i]);h,w=im.shape[:2];gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);raw=detector.detect(gray)[0]
        if raw is None:continue
        seg=raw.reshape(-1,2,2).astype(float);allseg=seg.copy();v=seg[:,1]-seg[:,0];length=np.linalg.norm(v,axis=1);mid=seg.mean(1)
        q=np.rint(mid).astype(int);valid=(length>=24)&(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h);k=np.flatnonzero(valid);k=k[(masks[i]*(1-graphics))[q[k,1],q[k,0]]>0];seg=seg[k];v=v[k];length=length[k];mid=mid[k]
        if not len(seg):continue
        A=np.linalg.inv(T@G[i]);globalH=A@C;seeds=[A@L for L in local];used=set()
        for side,world,name in lines:
            if name in ('near_sideline','line7','line8','line17','line18'):continue
            # Local mosaic line configuration is an observation seed, NOT the final pose.
            H=globalH if side==-1 else seeds[side]
            if center is not None and name in ('baseline','far_sideline'):
                obs=boundary_observation(im,allseg,H,world,name,center,graphics)
                if obs is not None:
                    output.append((i,world,obs,name));counts[name]=counts.get(name,0)+1
                continue
            p=project(H,world);dv=p[1]-p[0];L=np.linalg.norm(dv)
            if not np.isfinite(p).all() or L<30 or L>10000:continue
            u=dv/L;n=np.array([-u[1],u[0]]);a=(seg-p[0])@u;dist=abs((seg-p[0])@n);overlap=np.maximum(0,np.minimum(a.max(1),L)-np.maximum(a.min(1),0));align=abs(v@u)/length
            # Search only close, parallel, overlapping image segments; stronger support for the outer sidelines.
            k=np.flatnonzero((align>np.cos(np.deg2rad(10)))&(overlap>=22)&(dist.mean(1)<10)&(dist.max(1)<16))
            if not len(k):continue
            val=overlap[k]/(1+.12*dist[k].mean(1)**2);j=int(k[np.argmax(val)])
            if j in used:continue
            used.add(j);obs=np.linspace(seg[j,0],seg[j,1],max(3,min(12,int(length[j]/8))))
            # Keep points within expected finite segment extent, rather than its infinite extrapolation.
            t=(obs-p[0])@u;obs=obs[(t>=-5)&(t<=L+5)]
            if len(obs)<3:continue
            # LSD detects edges, not marking centres. Move at most two pixels to a supported stripe centre.
            if center is not None:
                loc=obs[:,None]+np.arange(-2,3)[None,:,None]*n
                mm=sample_image(gray,loc).astype(float);aa=sample_image(gray,loc+3*n).astype(float);bb=sample_image(gray,loc-3*n).astype(float)
                rr=np.maximum(np.minimum(aa-mm,bb-mm),np.minimum(mm-aa,mm-bb));ii=rr.argmax(1);good=rr.max(1)>10
                obs[good]=loc[np.arange(len(obs)),ii][good]
            output.append((i,world,obs,name));counts[name]=counts.get(name,0)+1
        # Match the visible, solid portions of the three-point and free-throw circles.
        # The response requires a thin stripe with similar-sign contrast on both sides.
        for side,indices in ((0,(6,9)),(1,(16,19))):
            H=seeds[side]
            for kcurve in indices:
                world=curves[kcurve]
                if kcurve in (6,16):
                    cx=5.7912 if side==0 else 22.86;cy=7.62;r=1.8288
                    world=world[world[:,0]>=cx] if side==0 else world[world[:,0]<=cx]
                else:cx=1.6002 if side==0 else 28.6512-1.6002;cy=7.62;r=23.75*.3048
                q=project(H,world);valid=np.isfinite(q).all(1)
                if valid.sum()<8:continue
                # Uniform sampling in image arclength, not model angle.
                lens=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
                if lens[-1]<35 or lens[-1]>4000:continue
                u=np.linspace(0,lens[-1],max(8,int(lens[-1]/6)))
                pts=np.c_[np.interp(u,lens,q[:,0]),np.interp(u,lens,q[:,1])];d=np.gradient(pts,axis=0);n=np.c_[-d[:,1],d[:,0]]/np.maximum(np.linalg.norm(d,axis=1)[:,None],1e-8)
                inside=(pts[:,0]>15)&(pts[:,0]<w-15)&(pts[:,1]>15)&(pts[:,1]<h-15);pts=pts[inside];n=n[inside]
                if len(pts)<8:continue
                offsets=np.arange(-12,13,dtype=float);loc=pts[:,None]+n[:,None]*offsets[None,:,None]
                def sample(a):return cv2.remap(gray,a[...,0].astype(np.float32),a[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
                mid=sample(loc);a=sample(loc+n[:,None]*3);b=sample(loc-n[:,None]*3);strength=np.maximum(np.minimum(a-mid,b-mid),np.minimum(mid-a,mid-b));strength-=.7*abs(offsets)[None,:]
                ix=coherent_arc(strength,offsets) if center is not None else strength.argmax(1);peaks=strength[np.arange(len(pts)),ix];delta=offsets[ix];good=peaks>12
                if good.sum()<max(6,len(pts)*.35):continue
                # Reject isolated matches far from the consensus normal displacement.
                med=np.median(delta[good]);good&=abs(delta-med)<=7
                if good.sum()<max(6,len(pts)*.30):continue
                obs=loc[np.arange(len(pts)),ix][good];xy=np.rint(obs).astype(int);ok=(masks[i]*(1-graphics))[xy[:,1],xy[:,0]]>0;obs=obs[ok]
                if len(obs)<6:continue
                output.append((i,np.array([cx,cy,r]),obs,f'arc{kcurve}'));counts[f'arc{kcurve}']=counts.get(f'arc{kcurve}',0)+1
    print('absolute line observations',len(output),counts,flush=True)
    return output


def solve(G,T,C,edges,obs,shape,weight=1.):
    """Sparse robust graph solve in normalized metric coordinates; residuals scaled to image pixels."""
    h,w=shape;N=np.array([[2/w,0,-1],[0,2/w,-h/w],[0,0,1.]]) ; Ni=np.linalg.inv(N)
    W=np.array([[2/28.6512,0,-1],[0,2/28.6512,-15.24/28.6512],[0,0,1.]]) ; Wi=np.linalg.inv(W)
    active=np.flatnonzero(np.isfinite(G[:,0,0]));idx=np.full(len(G),-1);idx[active]=np.arange(len(active));base=np.array([norm(W@np.linalg.inv(C)@T@G[i]@Ni) for i in active]);Hc=np.full_like(G,np.nan);Hc[active]=[norm(Wi@a@N) for a in base]
    def jacobian(H,p):
        z=np.c_[p,np.ones(len(p))]@H.T;u=z[:,:2]/z[:,2:];return (H[:2,:2][None]-u[:,:,None]*H[2,:2][None,None,:])/z[:,2,None,None]
    ii=[];jj=[];pp=[];qq=[];ww=[]
    for i,j,H,p,q,c in edges:
        if idx[i]<0 or idx[j]<0:continue
        # Reject grossly inconsistent graph measurements before refinement.
        if np.median(np.linalg.norm(project(np.linalg.solve(G[i],G[j]),p)-q,axis=1))>12:continue
        J=jacobian(W@Hc[j],p);scale=np.sqrt(np.maximum(abs(np.linalg.det(J)),1e-10));ww.extend(1/scale);ii.extend([idx[i]]*len(p));jj.extend([idx[j]]*len(p));pp.extend(project(N,p));qq.extend(project(N,q))
    ii=np.array(ii,int);jj=np.array(jj,int);p=np.c_[pp,np.ones(len(pp))];q=np.c_[qq,np.ones(len(qq))];ww=np.array(ww)
    oi=[];op=[];on=[];oc=[];ow=[];isc=[];centers=[];radii=[]
    for i,world,px,name in obs:
        if idx[i]<0:continue
        circle=world.ndim==1
        if circle:
            a=project(W,world[:2].reshape(1,2))[0];r=world[2]*W[0,0];v=project(W@Hc[i],px)-a;n=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-8);c=np.zeros(len(px));center=np.tile(a,(len(px),1))
        else:
            a,b=project(W,world);u=(b-a)/np.linalg.norm(b-a);n=np.tile(np.array([-u[1],u[0]]),(len(px),1));c=-n@a;center=np.zeros((len(px),2));r=0
        J=jacobian(W@Hc[i],px);s=np.linalg.norm(np.einsum('ni,nij->nj',n,J),axis=1);s=np.maximum(s,1e-5)
        # Strongest constraints are internal lane lines; boundary detections are noisier.
        strength=.6 if name in ('far_sideline','baseline') else 1.
        oi.extend([idx[i]]*len(px));op.extend(project(N,px));on.extend(n);oc.extend(c);ow.extend(weight*strength/s);isc.extend([circle]*len(px));centers.extend(center);radii.extend([r]*len(px))
    oi=np.array(oi,int);op=np.c_[op,np.ones(len(op))];on=np.array(on);oc=np.array(oc);ow=np.array(ow);isc=np.array(isc,bool);centers=np.array(centers);radii=np.array(radii)
    x0=base.reshape(-1,9)[:,:8].ravel();nrel=2*len(p);nobs=len(op)
    if nobs<20:raise RuntimeError('Insufficient absolute line observations')
    def unpack(x):return np.c_[x.reshape(-1,8),np.ones(len(active))].reshape(-1,3,3)
    def calc(x):
        A=unpack(x);return np.einsum('nij,nj->ni',A[jj],p),np.einsum('nij,nj->ni',A[ii],q),np.einsum('nij,nj->ni',A[oi],op)
    def residual(x):
        a,b,c=calc(x);v=(a[:,:2]/a[:,2:]-b[:,:2]/b[:,2:])*ww[:,None];xy=c[:,:2]/c[:,2:];u=np.sum(xy*on,axis=1)+oc;u[isc]=np.linalg.norm(xy[isc]-centers[isc],axis=1)-radii[isc]
        return np.r_[v.ravel(),u*ow]
    rows=np.concatenate([np.broadcast_to((2*np.arange(len(p))[:,None]+np.arange(2))[...,None],(len(p),2,8)).ravel()]*2+[np.repeat(nrel+np.arange(nobs),8)])
    cols=np.concatenate([np.broadcast_to((idxs[:,None]*8+np.arange(8))[:,None,:],(len(idxs),2,8)).ravel() for idxs in (jj,ii)]+[(oi[:,None]*8+np.arange(8)).ravel()])
    def deriv(z,pts):
        t=pts/z[:,2,None];a=z[:,:2]/z[:,2,None];D=np.zeros((len(z),2,8));D[:,0,:3]=t;D[:,1,3:6]=t;D[:,:,6:]=-a[:,:,None]*t[:,None,:2];return D
    def jac(x):
        a,b,c=calc(x);direction=on.copy();vec=c[isc,:2]/c[isc,2:]-centers[isc];direction[isc]=vec/np.maximum(np.linalg.norm(vec,axis=1)[:,None],1e-8);data=np.r_[(deriv(a,p)*ww[:,None,None]).ravel(),(-deriv(b,q)*ww[:,None,None]).ravel(),(np.einsum('ni,nij->nj',direction,deriv(c,op))*ow[:,None]).ravel()]
        return csr_matrix((data,(rows,cols)),shape=(nrel+nobs,len(x)))
    r0=residual(x0);fit=least_squares(residual,x0,jac=jac,loss='soft_l1',f_scale=2,max_nfev=35,tr_options={'maxiter':120},x_scale='jac');r1=residual(fit.x)
    out=np.full_like(G,np.nan);out[active]=[norm(Wi@a@N) for a in unpack(fit.x)];print('joint relative',np.median(abs(r0[:nrel])),np.median(abs(r1[:nrel])),'absolute',np.median(abs(r0[nrel:]))/weight,np.median(abs(r1[nrel:]))/weight,flush=True)
    return out, Hc

if __name__=='__main__':
    import sys,pickle,time,json
    from pathlib import Path
    cv2.setNumThreads(3);paths=sorted(Path(sys.argv[1]).glob('[0-9]*.jpg'));out=Path(sys.argv[2]);model=Path(sys.argv[3]);z=np.load(out/'motion_graph.npz');G=z['G'];T=np.load(out/'mosaic.npz')['T'];cal=np.load(out/'calibration.npz');C=cal['world_to_mosaic'];lane=cal['lane_points'];graphics=(cv2.imread(str(out/'graphics.png'),0)>0).astype(np.uint8);masks=np.load(out/'floor_masks.npz')['masks'];edges,held,shape=pickle.load(open(out/'edges.pkl','rb'))
    obs=observations(paths,G,T,C,lane,model,graphics,masks);pickle.dump(obs,open(out/'line_observations.pkl','wb'));Hc,globalHc=solve(G,T,C,edges,obs,shape,weight=1.5);print('held relative',errors(Hc,held));np.savez(out/'joint_calibration.npz',Hc=Hc,globalHc=globalHc);np.savez(out/'observations.npz',frames=[x[0] for x in obs],names=[x[3] for x in obs]);
