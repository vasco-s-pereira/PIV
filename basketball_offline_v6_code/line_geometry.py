"""Merge overlapping collinear segments by total least squares."""
import cv2,numpy as np

def merge_segments(segments, angle=3.,distance=4.,gap=25.):
    groups=[]
    for seg in sorted(np.asarray(segments).reshape(-1,2,2),key=lambda a:-np.linalg.norm(a[1]-a[0])):
        v=seg[1]-seg[0];L=np.linalg.norm(v)
        if L<1:continue
        u=v/L
        for k,g in enumerate(groups):
            c=g.mean(0);_,_,vt=np.linalg.svd(g-c,full_matrices=False);d=vt[0];n=np.array([-d[1],d[0]])
            if abs(u@d)<np.cos(np.deg2rad(angle)) or np.max(abs((seg-c)@n))>distance:continue
            p=(seg-c)@d;q=(g-c)@d
            if max(p.min()-q.max(),q.min()-p.max())>gap:continue
            groups[k]=np.vstack([g,seg]);break
        else:groups.append(seg.copy())
    out=[]
    for g in groups:
        c=g.mean(0);_,_,vt=np.linalg.svd(g-c,full_matrices=False);d=vt[0];t=(g-c)@d;out.append([c+t.min()*d,c+t.max()*d])
    return np.asarray(out).reshape(-1,2,2)

