#!/usr/bin/env python3
"""Visualize existing Part 1 homographies without recomputing them.

Usage: python visualize.py REFDIR IMAGES_DIR HOMOGRAPHY_DIR OUTPUT.mp4
Optional: --fps 15 --width 640 --mode checkerboard --snapshots 6
Rotation: --geometry rotation [--hfov DEGREES] [--pano-width 2048]
Mosaic: --geometry mosaic [--mosaic-max-side 4096] [--mosaic-max-megapixels 8]
"""
import argparse
import json
import re
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
import csv

EXTS = ('.jpg', '.jpeg', '.png')


def frames_in(folder):
    frames = []
    for p in Path(folder).iterdir():
        match = re.search(r'(\d+)$', p.stem)
        if p.is_file() and p.suffix.lower() in EXTS and match:
            frames.append((int(match[1]), match[1], p))
    frames.sort(key=lambda f: (f[0], f[1], f[2].name))
    if not frames:
        raise ValueError(f'No numbered images in {folder}')
    if len({f[0] for f in frames}) != len(frames):
        raise ValueError('Duplicate frame numbers: homography mapping is ambiguous')
    return frames


def read_image(path):
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if im is None:
        raise ValueError(f'Cannot read image: {path}')
    return im


def read_h(path):
    if not path.is_file():
        return None, 'Missing homography'
    try:
        H = np.asarray(loadmat(str(path))['H'], dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            return None, 'Rejected / invalid homography'
        if np.linalg.matrix_rank(H) != 3:
            return None, 'Singular homography'
        return H, ''
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as e:
        return None, f'Unreadable homography: {e}'


def fit(im, width, height):
    h, w = im.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    panel = np.full((height, width, 3), 24, np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    panel[y:y+nh, x:x+nw] = resized
    return panel


def label(im, text, xy, color=(235,235,235), scale=.55):
    cv2.putText(im, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def composite(ref, warped, valid, mode):
    # Outside the overlap show the reference, darkened; never blend black padding.
    out = (ref.astype(np.float32) * .35).astype(np.uint8)
    if mode == 'overlay':
        blend = cv2.addWeighted(ref, .5, warped, .5, 0)
    elif mode == 'checkerboard':
        h, w = ref.shape[:2]
        step = max(12, min(w,h)//8)
        grid = ((np.arange(h)[:,None]//step + np.arange(w)[None,:]//step) % 2).astype(bool)
        blend = np.where(grid[...,None], ref, warped)
    else:
        # Reference in red, aligned frame in cyan: matching gray edges coincide.
        r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        blend = cv2.merge((g,g,r))
    out[valid] = blend[valid]
    return out


def camera_matrix(w, h, focal):
    """Centered principal point, square pixels, zero skew."""
    return np.array([[focal, 0., (w-1)/2], [0., focal, (h-1)/2], [0., 0., 1.]])


def rotation_from_h(H, K):
    """Recover oriented current-to-reference rotation from projective H.

    H is defined only up to a nonzero scale. Choose the sign with positive
    determinant, remove scale, then project onto SO(3). The residual is a
    relative Frobenius norm; it is a model diagnostic, not ground-truth error.
    """
    A = np.linalg.solve(K, H @ K)
    A /= np.linalg.norm(A)
    if np.linalg.det(A) < 0:
        A = -A
    U, singular, Vt = np.linalg.svd(A)
    R = U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt
    scale = np.sum(A * R) / 3
    residual = float(np.linalg.norm(A - scale * R))
    return R, residual


def estimate_focal(homographies, w, h):
    """Fit common focal length using scaled-rotation consistency of H matrices.

    Assumes same perspective intrinsics in every frame. In-plane rotations
    alone cannot identify focal length; in that case ask for --hfov explicitly.
    """
    # Exclude identities and in-plane rotations that provide little focal information.
    informative = []
    for H in homographies:
        if H is None:
            continue
        K = camera_matrix(w, h, w/2)
        A = np.linalg.solve(K, H @ K)
        if np.linalg.norm(A[2, :2]) + np.linalg.norm(A[:2, 2]) > 1e-3*np.linalg.norm(A):
            informative.append(H)
    if len(informative) < 2:
        raise ValueError('Cannot estimate focal length reliably; supply --hfov (horizontal degrees).')
    def cost(log_f):
        K = camera_matrix(w, h, np.exp(log_f))
        errors = [rotation_from_h(H, K)[1] for H in informative]
        return float(np.median(np.square(errors)))
    # Search a broad range of horizontal FOVs, then refine the best grid basin.
    bounds = np.log([w/(2*np.tan(np.deg2rad(165/2))), w/(2*np.tan(np.deg2rad(10/2)))])
    grid = np.linspace(*bounds, 81)
    values = np.array([cost(x) for x in grid])
    best = int(np.argmin(values))
    if best in (0, len(grid)-1) or np.ptp(values) < 1e-8:
        raise ValueError('Focal estimate is ambiguous or at search boundary; supply --hfov.')
    result = minimize_scalar(cost, bounds=(grid[best-1], grid[best+1]), method='bounded')
    return float(np.exp(result.x))


def rotation_overlap(current, H, K, ref_rays):
    """Warp the actual estimated H, but exclude physically backward rays.

    Under pure rotation the calibrated H is proportional to a proper rotation.
    Resolve the arbitrary projective sign by enforcing positive determinant.
    Do not replace H by the fitted rotation here: the overlay should reveal
    errors in the original homography, not silently correct them.
    """
    h, w = current.shape[:2]
    A = np.linalg.solve(K, H @ K)
    A /= np.linalg.norm(A)
    if np.linalg.det(A) < 0:
        A = -A
    rays = ref_rays @ np.linalg.inv(A).T
    z = rays[..., 2]
    safe = np.where(z > 1e-8, z, 1.)
    mx = K[0,0]*rays[...,0]/safe + K[0,2]
    my = K[1,1]*rays[...,1]/safe + K[1,2]
    tol = 1e-7  # tolerate numerical roundoff exactly on the image boundary
    valid = (z > 1e-8) & (mx >= -tol) & (mx <= w-1+tol) & (my >= -tol) & (my <= h-1+tol)
    mx = np.where(valid, np.clip(mx,0,w-1), -1).astype(np.float32)
    my = np.where(valid, np.clip(my,0,h-1), -1).astype(np.float32)
    warped = cv2.remap(current, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped[~valid] = 0
    return warped, valid


class Panorama:
    """Incremental equirectangular mosaic of oriented perspective views."""
    def __init__(self, width):
        self.width = width
        self.height = width//2
        lon = ((np.arange(width, dtype=np.float32)+.5)/width-.5)*2*np.pi
        lat = ((np.arange(self.height, dtype=np.float32)+.5)/self.height-.5)*np.pi
        lon, lat = np.meshgrid(lon,lat)
        self.rays = np.stack((np.sin(lon)*np.cos(lat), np.sin(lat), np.cos(lon)*np.cos(lat)),axis=-1)
        self.sum = np.zeros((self.height,width,3), np.float32)
        self.weight = np.zeros((self.height,width), np.float32)

    def add(self, im, R, K):
        h,w = im.shape[:2]
        v = self.rays @ R.astype(np.float32)
        z = v[...,2]
        safe = np.where(z > 1e-8,z,1.)
        x = K[0,0]*v[...,0]/safe+K[0,2]
        y = K[1,1]*v[...,1]/safe+K[1,2]
        valid = (z>1e-8)&(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
        mx = np.where(valid,x,-1).astype(np.float32)
        my = np.where(valid,y,-1).astype(np.float32)
        warped = cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        # Feather edges to reduce seams; no black padding contributes.
        edge = np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))
        weight = np.where(valid,np.clip(edge/(.12*min(w,h)),.02,1.),0).astype(np.float32)
        self.sum += warped*weight[...,None]
        self.weight += weight

    def image(self):
        return np.clip(self.sum/np.maximum(self.weight[...,None],1e-8),0,255).astype(np.uint8)

    def coverage(self):
        return float(np.mean(self.weight>0))


def planar_bounds(H, w, h, extent_limit):
    """Finite projected footprint, excluding homographies crossing infinity.

    This is only a visualization safety check, not an accuracy test.
    Coordinates are in the reference image's projective coordinate system.
    """
    corners = np.array([[0.,0.,1.],[w,0.,1.],[w,h,1.],[0.,h,1.]])
    q = corners @ (H / np.max(np.abs(H))).T
    z = q[:,2]
    tol = 1e-9 * np.max(np.abs(z))
    if not (np.all(z > tol) or np.all(z < -tol)):
        return None, 'Footprint crosses or approaches projective infinity'
    xy = q[:,:2] / z[:,None]
    if not np.isfinite(xy).all() or np.max(np.abs(xy)) > extent_limit:
        return None, 'Footprint exceeds mosaic extent limit'
    edges = np.roll(xy,-1,axis=0)-xy
    cross = edges[:,0]*np.roll(edges,-1,axis=0)[:,1]-edges[:,1]*np.roll(edges,-1,axis=0)[:,0]
    if not (np.all(cross > 0) or np.all(cross < 0)):
        return None, 'Degenerate projected footprint'
    return (xy.min(axis=0), xy.max(axis=0)), ''


class PlanarMosaic:
    """Fixed, expanded canvas in reference coordinates; no H re-estimation.

    A prepass finds the union of finite image footprints. A single uniform
    scale limits memory without changing relative frame placement. Only the
    current footprint is warped/updated, rather than the whole canvas.
    """
    def __init__(self, ref, frames, homography_dir, max_side, max_pixels, max_extent):
        rh,rw = ref.shape[:2]
        lo = np.array([0.,0.]); hi = np.array([float(rw),float(rh)])
        self.entries = {}
        limit = max_extent * max(rw,rh)
        for num,numstr,path in frames:
            H, reason = read_h(homography_dir / f'homography_{numstr}.mat')
            bounds = None
            if H is not None:
                h,w = read_image(path).shape[:2]
                bounds, reason = planar_bounds(H,w,h,limit)
                if bounds is not None:
                    lo = np.minimum(lo,bounds[0]); hi = np.maximum(hi,bounds[1])
            self.entries[num] = (H,bounds,reason)
        # Reserve one pixel at either edge for interpolation and rounding.
        self.origin = np.floor(lo)-1
        extent = np.ceil(hi)+1-self.origin
        self.scale = min(1., (max_side-2)/max(extent), np.sqrt((max_pixels*.98)/np.prod(extent)))
        self.width,self.height = (np.ceil(extent*self.scale).astype(int)+1).tolist()
        if self.width*self.height > max_pixels or max(self.width,self.height)>max_side:
            # Very thin canvases can otherwise exceed the budget after rounding.
            self.scale *= min((max_side-2)/max(self.width,self.height),
                              (max_pixels-2)/(self.width*self.height))*.98
            self.width,self.height = (np.ceil(extent*self.scale).astype(int)+1).tolist()
        if self.width*self.height > max_pixels or max(self.width,self.height)>max_side:
            raise ValueError('Mosaic dimensions exceed configured canvas budget')
        self.T = np.array([[self.scale,0.,-self.scale*self.origin[0]],
                           [0.,self.scale,-self.scale*self.origin[1]], [0.,0.,1.]])
        self.sum = np.zeros((self.height,self.width,3),np.float32)
        self.weight = np.zeros((self.height,self.width),np.float32)
        self.preview = np.zeros((self.height,self.width,3),np.uint8)
        self.covered = 0
        self.add(ref,np.eye(3),(np.array([0.,0.]),np.array([float(rw),float(rh)])))

    def add(self, im, H, bounds):
        h,w = im.shape[:2]
        lo,hi = [(v-self.origin)*self.scale for v in bounds]
        x0,y0 = np.maximum(np.floor(lo).astype(int)-2,0)
        x1,y1 = np.minimum(np.ceil(hi).astype(int)+2,[self.width,self.height])
        if x1<=x0 or y1<=y0:
            return False
        shift = np.array([[1.,0.,-x0],[0.,1.,-y0],[0.,0.,1.]])
        M = shift @ self.T @ H
        # Feathering with premultiplied RGB: black padding never contributes.
        x = np.minimum(np.arange(w)+1,w-np.arange(w))
        y = np.minimum(np.arange(h)+1,h-np.arange(h))
        feather = np.clip(np.minimum(y[:,None],x[None,:])/max(1.,.12*min(w,h)),.02,1.).astype(np.float32)
        size = (int(x1-x0),int(y1-y0))
        a = cv2.warpPerspective(feather,M,size,flags=cv2.INTER_LINEAR)
        b = cv2.warpPerspective(im.astype(np.float32)*feather[...,None],M,size,flags=cv2.INTER_LINEAR)
        region = np.s_[y0:y1,x0:x1]
        weights = self.weight[region]
        valid = a > 1e-8
        if not valid.any():
            return False
        self.covered += int(np.count_nonzero(valid & (weights<=1e-8)))
        self.sum[region] += b
        weights += a
        self.preview[region] = np.clip(self.sum[region]/np.maximum(weights[...,None],1e-8),0,255).astype(np.uint8)
        return True

    def image(self):
        return self.preview

    def coverage(self):
        return self.covered/(self.width*self.height)


def write_png(path, im):
    ok, encoded = cv2.imencode('.png', im)
    if not ok:
        raise IOError(f'Cannot encode {path}')
    Path(path).write_bytes(encoded.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('refdir', type=Path)
    p.add_argument('images_dir', type=Path)
    p.add_argument('homography_dir', type=Path)
    p.add_argument('output', type=Path, help='Output .mp4 path')
    p.add_argument('--fps', type=float, default=15, help='Video playback rate, not processing speed')
    p.add_argument('--width', type=int, default=640, help='Width of each of the three panels')
    p.add_argument('--mode', choices=['overlay','checkerboard','redcyan'], default='overlay')
    p.add_argument('--geometry', choices=['planar','mosaic','rotation'], default='planar', help='Fixed reference warp, expanded planar mosaic, or pure rotation')
    p.add_argument('--hfov', type=float, help='Horizontal FOV in degrees for rotation mode; estimate from H if omitted')
    p.add_argument('--pano-width', type=int, default=2048, help='Full equirectangular panorama width (height = width/2)')
    p.add_argument('--max-rotation-residual', type=float, default=.10, help='Exclude rotation fits above this relative residual; diagnostic threshold, not ground truth')
    p.add_argument('--mosaic-max-side', type=int, default=4096, help='Maximum output mosaic width or height; uniformly downscale if needed')
    p.add_argument('--mosaic-max-megapixels', type=float, default=8, help='Maximum mosaic canvas area in megapixels')
    p.add_argument('--mosaic-max-extent', type=float, default=200, help='Reject footprints farther than this multiple of the larger reference dimension; visualization safety only')
    p.add_argument('--snapshots', type=int, default=0, help='Save this many evenly spaced comparison PNGs, plus first failure')
    args = p.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0 or args.width < 240 or args.snapshots < 0:
        p.error('Use positive finite FPS, width >= 240 and snapshots >= 0')
    if args.hfov is not None and not 0 < args.hfov < 180:
        p.error('--hfov must be between 0 and 180 degrees')
    if args.pano_width < 256 or args.pano_width % 2 or not 0 < args.max_rotation_residual <= 1:
        p.error('Use even panorama width >= 256 and rotation residual threshold in (0,1]')
    if not 256 <= args.mosaic_max_side <= 30000 or not np.isfinite(args.mosaic_max_megapixels) or args.mosaic_max_megapixels < .1 or not np.isfinite(args.mosaic_max_extent) or args.mosaic_max_extent < 1:
        p.error('Use mosaic max side 256..30000, max megapixels >= .1, and finite max extent >= 1')
    if args.output.suffix.lower() != '.mp4':
        p.error('Output filename must end in .mp4')
    if not args.homography_dir.is_dir():
        p.error(f'Homography directory does not exist: {args.homography_dir}')
    frames = frames_in(args.images_dir)
    refpath = next((args.refdir / ('templateimg'+e) for e in EXTS if (args.refdir / ('templateimg'+e)).is_file()), frames[0][2])
    ref = read_image(refpath)
    rh, rw = ref.shape[:2]
    print(f'Reference: {refpath}\nFrames: {len(frames)}')
    rotation_mode = args.geometry == 'rotation'
    pano = None
    mosaic_mode = args.geometry == 'mosaic'
    mosaic = None
    mosaic_rows = []
    if mosaic_mode:
        print('Mosaic: scanning projected image footprints...')
        mosaic = PlanarMosaic(ref,frames,args.homography_dir,args.mosaic_max_side,int(args.mosaic_max_megapixels*1e6),args.mosaic_max_extent)
        print(f'Mosaic canvas: {mosaic.width} x {mosaic.height}; scale: {mosaic.scale:.4f} px per reference pixel')
    rotation_rows = []
    if rotation_mode:
        matrices = [read_h(args.homography_dir / f'homography_{numstr}.mat')[0] for _,numstr,_ in frames]
        focal = rw/(2*np.tan(np.deg2rad(args.hfov/2))) if args.hfov is not None else estimate_focal(matrices,rw,rh)
        K = camera_matrix(rw,rh,focal)
        hfov = np.rad2deg(2*np.arctan(rw/(2*focal)))
        print(f'Rotation mode: horizontal FOV {hfov:.3f} deg ({"provided" if args.hfov is not None else "estimated"}); focal {focal:.2f} px')
        x,y = np.meshgrid(np.arange(rw),np.arange(rh))
        ref_rays = np.stack(((x-K[0,2])/focal,(y-K[1,2])/focal,np.ones_like(x)),axis=-1)
        pano = Panorama(args.pano_width)
        pano.add(ref,np.eye(3),K)
    logs = {}
    logpath = args.homography_dir / 'tracking_log.json'
    if logpath.is_file():
        try:
            logs = {int(x['frame']): x for x in json.loads(logpath.read_text(encoding='utf-8'))}
        except (ValueError, KeyError, TypeError, OSError):
            print('Warning: could not read tracking log; proceeding without metadata')
    pw = (args.width // 2)*2
    ph = max(2, round(pw*rh/rw/2)*2)
    header, footer = 36, 54
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Use an ASCII relative filename for OpenCV's video backend, then move it.
    temporary_video = Path(f'.piv_video_{uuid.uuid4().hex}.mp4')
    writer = cv2.VideoWriter(str(temporary_video), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (3*pw, ph+header+footer))
    if not writer.isOpened():
        writer.release()
        temporary_video.unlink(missing_ok=True)
        raise RuntimeError('Cannot open MP4 writer. Check OpenCV video codec support.')
    selected = set(np.linspace(0,len(frames)-1,min(args.snapshots,len(frames)),dtype=int)) if args.snapshots else set()
    snapdir = args.output.with_name(args.output.stem+'_snapshots')
    counts = {'valid':0,'rejected':0,'no_overlap':0}
    first_failure_saved = False
    try:
        for idx,(num,numstr,path) in enumerate(frames):
            current = read_image(path)
            if mosaic_mode:
                H, bounds, reason = mosaic.entries[num]
            else:
                H, reason = read_h(args.homography_dir / f'homography_{numstr}.mat')
            warped = np.zeros_like(ref)
            mask = np.zeros((rh,rw), bool)
            residual = None
            yaw = None
            accepted_rotation = False
            accepted_mosaic = False
            if rotation_mode and H is not None:
                if current.shape != ref.shape:
                    reason = 'Rotation mode requires same image dimensions'
                else:
                    R, residual = rotation_from_h(H,K)
                    yaw = float(np.rad2deg(np.arctan2(R[0,2],R[2,2])))
                    if residual > args.max_rotation_residual:
                        reason = 'Poor pure-rotation model fit; excluded from panorama'
                    else:
                        accepted_rotation = True
                        warped, mask = rotation_overlap(current,H,K,ref_rays)
                        if not (idx == 0 and path.resolve() == refpath.resolve()):
                            pano.add(current,R,K)
            elif mosaic_mode and H is not None:
                if bounds is not None:
                    try:
                        warped = cv2.warpPerspective(current,H,(rw,rh))
                        mask = cv2.warpPerspective(np.full(current.shape[:2],255,np.uint8),H,(rw,rh)) == 255
                        if (idx == 0 and path.resolve() == refpath.resolve() and abs(H[2,2]) > 1e-12
                                and np.allclose(H/H[2,2],np.eye(3))):
                            accepted_mosaic = True  # Reference already seeded the mosaic.
                        else:
                            accepted_mosaic = mosaic.add(current,H,bounds)
                        if not accepted_mosaic:
                            reason = 'Footprint too small at mosaic resolution'
                    except cv2.error:
                        reason = 'Mosaic warp failed'
            elif H is not None:
                try:
                    warped = cv2.warpPerspective(current,H,(rw,rh))
                    # Warp a mask with the same interpolation as the RGB image.
                    # Keep only fully supported pixels, excluding interpolated padding.
                    mask = cv2.warpPerspective(np.full(current.shape[:2],255,np.uint8),H,(rw,rh)) == 255
                except cv2.error:
                    H, reason = None, 'Warp failed'
            if H is None:
                counts['rejected'] += 1
                comp = (ref.astype(np.float32)*.35).astype(np.uint8)
                warped = np.zeros_like(ref)
            else:
                counts['valid'] += 1
                if not mask.any() and (not rotation_mode or accepted_rotation) and (not mosaic_mode or accepted_mosaic):
                    counts['no_overlap'] += 1
                    reason = ('No physical overlap with reference' if rotation_mode else
                              'No reference overlap; added to mosaic' if mosaic_mode else 'No overlap with reference')
                comp = composite(ref, warped, mask, args.mode)
            if rotation_mode:
                rotation_rows.append(dict(frame=numstr,finite_h=H is not None,used_rotation=accepted_rotation,
                    rotation_residual=residual,yaw_degrees=yaw,reference_overlap_pct=100*mask.mean() if accepted_rotation else None,
                    panorama_coverage_pct=100*pano.coverage(),status=reason))
            if mosaic_mode:
                mosaic_rows.append(dict(frame=numstr,finite_h=H is not None,used_mosaic=accepted_mosaic,
                    reference_overlap_pct=100*mask.mean() if accepted_mosaic else None,
                    mosaic_coverage_pct=100*mosaic.coverage(),canvas_scale=mosaic.scale,status=reason))
            canvas = np.full((ph+header+footer,3*pw,3),24,np.uint8)
            if rotation_mode:
                panels = (('Original frame',current),('Physical reference comparison',comp),('Accumulating 360 panorama',pano.image()))
            elif mosaic_mode:
                panels = (('Original frame',current),('Reference comparison',comp),('Accumulating planar mosaic',mosaic.image()))
            else:
                panels = tuple(zip(('Original frame','Warped to reference', {'overlay':'50/50 reference overlay','checkerboard':'Reference checkerboard','redcyan':'Reference red / warped cyan'}[args.mode]), (current,warped,comp)))
            for k,(title,im) in enumerate(panels):
                canvas[header:header+ph,k*pw:(k+1)*pw] = fit(im,pw,ph)
                label(canvas,title,(k*pw+10,24))
            meta = logs.get(num,{})
            method = meta.get('method','not logged')
            inliers = meta.get('inliers','n/a')
            status = reason or 'Finite homography (not proof of correct alignment)'
            overlap_text = f'{100*mask.mean():.1f}%' if (not rotation_mode or accepted_rotation) and (not mosaic_mode or accepted_mosaic) and H is not None else 'n/a'
            label(canvas,f'Frame {numstr} ({idx+1}/{len(frames)}) | {method} | inliers: {inliers} | reference overlap: {overlap_text}',(10,header+ph+20))
            if mosaic_mode:
                status += f' | mosaic coverage {100*mosaic.coverage():.1f}% of canvas'
            if rotation_mode and residual is not None:
                status += f' | rotation residual {residual:.4f} | yaw {yaw:.1f} deg'
            label(canvas,status,(10,header+ph+42),(100,150,255) if reason else (200,230,200))
            writer.write(canvas)
            failed = (not accepted_mosaic) if mosaic_mode else bool(reason)
            if idx in selected or (args.snapshots and failed and not first_failure_saved):
                snapdir.mkdir(exist_ok=True)
                ok, encoded = cv2.imencode('.png', canvas)
                if not ok:
                    raise IOError(f'Cannot encode snapshot for {numstr}')
                (snapdir/f'frame_{numstr}.png').write_bytes(encoded.tobytes())
                if failed:
                    first_failure_saved = True
            if (idx+1)%50==0 or idx+1==len(frames):
                print(f'{idx+1}/{len(frames)} frames')
    except BaseException:
        writer.release()
        temporary_video.unlink(missing_ok=True)
        raise
    finally:
        writer.release()
    try:
        shutil.move(str(temporary_video), str(args.output))
    finally:
        temporary_video.unlink(missing_ok=True)
    print(f'Video: {args.output}\nFinite homographies: {counts["valid"]}/{len(frames)}; rejected/missing: {counts["rejected"]}; finite but no overlap: {counts["no_overlap"]}')
    if rotation_mode:
        pano_path = args.output.with_name(args.output.stem+'_panorama.png')
        write_png(pano_path,pano.image())
        csv_path = args.output.with_name(args.output.stem+'_rotation.csv')
        with csv_path.open('w',newline='',encoding='utf-8') as f:
            writer_csv = csv.DictWriter(f,fieldnames=list(rotation_rows[0]))
            writer_csv.writeheader(); writer_csv.writerows(rotation_rows)
        print(f'Panorama: {pano_path}; coverage: {100*pano.coverage():.1f}% of equirectangular pixels')
        print(f'Rotation diagnostics: {csv_path}; used {sum(r["used_rotation"] for r in rotation_rows)}/{len(frames)} frames')
    if mosaic_mode:
        mosaic_path = args.output.with_name(args.output.stem+'_mosaic.png')
        write_png(mosaic_path,mosaic.image())
        csv_path = args.output.with_name(args.output.stem+'_mosaic.csv')
        with csv_path.open('w',newline='',encoding='utf-8') as f:
            writer_csv = csv.DictWriter(f,fieldnames=list(mosaic_rows[0]))
            writer_csv.writeheader(); writer_csv.writerows(mosaic_rows)
        print(f'Mosaic: {mosaic_path}; coverage: {100*mosaic.coverage():.1f}% of canvas')
        print(f'Mosaic diagnostics: {csv_path}; used {sum(r["used_mosaic"] for r in mosaic_rows)}/{len(frames)} frames')
    if args.snapshots:
        print(f'Snapshots: {snapdir}')


if __name__ == '__main__':
    main()
