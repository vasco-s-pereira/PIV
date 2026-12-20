"""Cached metric depth -> floor plane. No colour segmentation or player boxes."""
import cv2
import numpy as np


def project(H, xy):
    p = np.asarray(xy).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


def floor_plane(depth, K, tolerance=.22):
    """Fit the dominant plane over all valid depth pixels.

    K is in pixel coordinates at the depth resolution. Depth is camera Z.
    No image-location or plane-orientation prior.
    """
    h, w = depth.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    rays = np.stack([(xx-K[0,2])/K[0,0], (yy-K[1,2])/K[1,1], np.ones_like(xx)], -1)
    points = rays * depth[...,None]
    valid = np.isfinite(depth) & (depth > 0)
    seed = valid
    rng = np.random.default_rng(42)
    all_points = points[seed]
    p = all_points[rng.choice(len(all_points), min(5000, len(all_points)), replace=False)]
    if len(p)<100: raise RuntimeError('Insufficient valid depth')
    rng = np.random.default_rng(42)
    q = p[rng.integers(len(p), size=(256,3))]
    n = np.cross(q[:,1]-q[:,0], q[:,2]-q[:,0]); length=np.linalg.norm(n,axis=1)
    n /= np.maximum(length[:,None],1e-10)
    n *= np.where(n[:,1]<0,-1.,1.)[:,None]
    d = (n*q[:,0]).sum(1)
    votes = (np.abs(p@n.T-d)<tolerance).sum(0)
    votes[length<1e-6] = 0
    if votes.max()<.15*len(p): raise RuntimeError('No supported floor plane')
    j = votes.argmax(); inliers = np.abs(p@n[j]-d[j])<tolerance
    c = p[inliers].mean(0)
    _,_,vt = np.linalg.svd(p[inliers]-c,full_matrices=False)
    n = vt[-1]; n *= np.sign(n[1]); d = float(n@c)
    residual=np.abs(points@n-d)
    return (valid & (residual<tolerance)).astype(np.uint8), n, d, float(inliers.mean()), float(np.median(residual[seed]))


def rectify(K, normal, distance):
    """Image -> metric coordinates on plane, x roughly camera right, y near."""
    x=np.array([1.,0,0])-normal[0]*normal; x/=np.linalg.norm(x)
    y=np.cross(normal,x)
    return np.vstack([distance*x,distance*y,normal])@np.linalg.inv(K)
