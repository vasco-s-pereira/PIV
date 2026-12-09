#!/usr/bin/env python3
"""
main2.py — PIV 2026, Part II: 3D registration of an RGB-D sequence and fusion.

    python main2.py path_to_refdir path_images_dir path_output_dir

path_to_refdir    templatergb.jpg + templatedepth.mat ({"depth", "K"})
path_images_dir   somename_NNNN.jpg + somename_NNNN.mat ({"depth", "K"})
path_output_dir   receives
                    transform_NNNN.mat   {"R": (3,3), "T": (3,1)} for EVERY frame,
                                         frame NNNN -> reference:  X_ref = R X + T
                    pointcloud.mat       {"xyz": (M,3) metres, reference frame,
                                          "rgb": (M,3) uint8}
                    pointcloud.ply       the same cloud, for MeshLab / CloudCompare

Pipeline (one frame at a time)
------------------------------
1. Load the frame, convert depth to metres, discard invalid depth
   (pointcloud.depth_to_metres), back-project it (pointcloud.backproject).
2. SIFT + RootSIFT features, matched as in Part I and lifted to 3D through the
   depth (matching3d.match_3d_report). Each match with invalid depth on either
   side is dropped.
3. RANSAC with 3-point Procrustes (registration.ransac_rigid) gives (R, T)
   between this frame and an ANCHOR: the reference, the neighbouring frame or
   a keyframe (see "drift" below). Composing with the anchor's own pose gives
   an initial frame -> reference transform.
4. ICP (icp.icp) refines it on the dense cloud, point-to-plane by default,
   with the RANSAC inliers kept as extra point-to-point terms.
5. Sanity checks decide whether the ICP result is kept.
6. Fusion: every frame is moved into the reference frame and merged on a
   voxel grid (pointcloud.VoxelFusion) — one averaged point per voxel.

Drift (strategy "hybrid", the default)
--------------------------------------
Registering each frame only to its predecessor accumulates error. Instead:
  * every frame is first matched directly to the REFERENCE; when that works,
    there is no chain at all, so no drift;
  * otherwise it is matched to its neighbour and to the keyframes nearest to
    where the camera should be, and the anchor with most inliers wins;
  * ICP aligns the frame to a MAP built from the reference and all keyframes
    (already in reference coordinates), not just to the previous frame, so
    each new frame is pulled onto everything reconstructed so far;
  * a frame becomes a keyframe when less than KF_OVERLAP of it is already in
    the map; when the camera comes back to a mapped region, the frame
    re-anchors to that region (or to the reference) automatically.
The two textbook alternatives are kept for comparison in the report:
  --strategy sequential   anchor = previous frame, ICP target = previous frame
  --strategy reference    anchor = reference only, ICP target = reference

Allowed packages only: numpy, scipy (cKDTree for neighbours, loadmat/savemat),
cv2 for reading images and SIFT. All 3D estimation is our own code.

Group modules: matching3d.py (3D correspondences), registration.py
(Procrustes + RANSAC), icp.py (ICP, sequence tools), pointcloud.py
(back-projection, normals, voxel fusion, PLY), part1.py (RootSIFT + matcher).
"""

import argparse
import json
import os
import re
import sys
import time

import cv2
import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

import icp as icpm
import matching3d as m3d
import part1
import pointcloud as pc
import registration as reg


# Parameters
PARAMS = {
    "n_features": 4000,          # strongest SIFT keypoints kept per frame
    "edge_rel": 0.05,            # flying-pixel test: depth jump > 5% of depth
    "min_inliers": 15,           # RANSAC inliers needed to accept a pair estimate
    "strong_inliers": 60,        # this many with the reference -> use it directly
    "min_spread": 0.10,          # inliers must span 10% of the image in u and v
    "ransac_rel": 0.05,          # first RANSAC threshold = 5% of the median depth
    "ransac_floor_rel": 0.004,   # refined threshold never below 0.4% of the depth
    "ransac_iters": 2000,
    "n_kf_candidates": 3,        # keyframes tried besides reference and neighbour
    "kf_overlap": 0.75,          # new keyframe when less than this is already mapped
    "fuse_voxel_px": 1.5,        # fusion voxel, in pixel footprints
    "icp_voxel_px": 3.0,         # ICP / map voxel, in pixel footprints
    "icp_src_points": 20000,     # source points used by ICP
    "icp_method": "point_to_plane",
    "icp_iters": 40,
    "icp_gate_rel": 0.03,        # initial ICP pair gate = 3% of the depth
    "icp_gate_rel_blind": 0.08,  # ... when there is no feature estimate
    "icp_max_jump_deg": 5.0,     # ICP may not move the RANSAC estimate more than this
    "icp_max_jump_rel": 0.10,    # ... or more than 10% of the depth
    "min_overlap": 0.30,         # ICP result needs this fraction of points paired
    "max_points": 4_500_000,     # fused cloud cap (rule: under ~5M)
    "min_ref_points": 1000,      # fewer valid reference depth pixels -> stop with an error
}


# Input
def read_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def frame_number_str(stem, fallback):
    m = re.search(r"(\d+)$", stem)
    return m.group(1) if m else f"{fallback:04d}"


def load_rgbd(rgb_path, mat_path, scale, K_fallback=None):
    """RGB uint8, depth in metres (NaN invalid), K. Depth and image share pixels."""
    rgb = read_rgb(rgb_path)
    raw, K = m3d.load_depth_mat(mat_path)
    if K is None:
        if K_fallback is None:
            raise ValueError(f"{mat_path} has no K")
        K = K_fallback
    z = pc.depth_to_metres(raw, scale, edge_rel=PARAMS["edge_rel"])
    if z.shape != rgb.shape[:2]:
        # registered depth of another size: bring the colour image to the depth grid
        rgb = cv2.resize(rgb, (z.shape[1], z.shape[0]), interpolation=cv2.INTER_AREA)
    return rgb, z, np.asarray(K, np.float64)


def sift_features(rgb):
    """(pts (N,2) as (u,v), RootSIFT des (N,128)), at most n_features keypoints."""
    sift = cv2.SIFT_create(nfeatures=PARAMS["n_features"])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kp, des = sift.detectAndCompute(gray, None)
    if des is None or len(kp) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    pts = np.array([k.pt for k in kp], dtype=np.float64)
    return pts, part1.rootsift(des)


def icp_clouds(z, K, voxel, n_src, seed=0):
    """
    Dense cloud prepared for ICP, in the camera frame:
      full   (voxel-downsampled points, normals)  -> used as map / target
      src    random subset of n_src of them        -> used as ICP source
    """
    xyz, _ = pc.backproject(z, K)
    pts, = pc.voxel_downsample(xyz, voxel)
    nrm, _ = pc.estimate_normals(pts, k=16)
    rng = np.random.default_rng(seed)
    if len(pts) > n_src:
        sel = rng.choice(len(pts), n_src, replace=False)
    else:
        sel = np.arange(len(pts))
    return (pts, nrm), (pts[sel], nrm[sel])


# One pair: features -> 3D correspondences -> RANSAC (two passes)
def estimate_pair(feat_a, z_a, K_a, feat_b, z_b, K_b, img_size):
    """
    Rigid transform frame a -> frame b from SIFT matches lifted to 3D.

    Pass 1 uses a loose threshold (ransac_rel x depth). The inlier residuals
    of pass 1 give the actual noise level, so pass 2 re-runs RANSAC with
    3 x (robust sigma) — a threshold the data chose, not a guess.
    Returns a dict, or None when the estimate is not trustworthy.
    """
    rep = m3d.match_3d_report(None, z_a, K_a, None, z_b, K_b, features1=feat_a, features2=feat_b)
    P1, P2 = rep["P1"], rep["P2"]
    out = {"n_matches": int(rep["stats"]["n_matches_2d"]), "n_3d": int(len(P1)), "n_inliers": 0}
    if len(P1) < PARAMS["min_inliers"]:
        return None
    zmed = float(np.median(np.concatenate((P1[:, 2], P2[:, 2]))))
    thr0 = PARAMS["ransac_rel"] * zmed
    R, T, mask = reg.ransac_rigid(P1, P2, thr0, max_iterations=PARAMS["ransac_iters"], min_inliers=PARAMS["min_inliers"])
    if R is None:
        return None
    res = np.linalg.norm(P1 @ R.T + T.ravel() - P2, axis=1)
    sigma = 1.4826 * float(np.median(res[mask]))
    thr1 = float(np.clip(3.0 * sigma, PARAMS["ransac_floor_rel"] * zmed, thr0))
    R1, T1, mask1 = reg.ransac_rigid(P1, P2, thr1, max_iterations=PARAMS["ransac_iters"], min_inliers=PARAMS["min_inliers"])
    if R1 is not None and mask1.sum() >= PARAMS["min_inliers"]:
        R, T, mask, thr = R1, T1, mask1, thr1
    else:
        thr = thr0
    n_in = int(mask.sum())
    uv = rep["uv1"][mask]
    w, h = img_size
    spread = min(np.ptp(uv[:, 0]) / w, np.ptp(uv[:, 1]) / h) if n_in else 0.0
    if n_in < PARAMS["min_inliers"] or spread < PARAMS["min_spread"]:
        return None
    res = np.linalg.norm(P1[mask] @ R.T + T.ravel() - P2[mask], axis=1)
    out.update({"R": R, "T": T, "n_inliers": n_in, "thr": thr,
                "rms": float(np.sqrt(np.mean(res ** 2))), "spread": float(spread),
                "P1": P1[mask], "P2": P2[mask]})
    return out


# The map that ICP aligns to (reference + keyframes, in reference coordinates)
class Map:
    def __init__(self, voxel):
        self.voxel = voxel
        self.pts = np.zeros((0, 3))
        self.nrm = np.zeros((0, 3))
        self.tree = None

    def add(self, pts_ref, nrm_ref):
        pts = np.vstack((self.pts, pts_ref))
        nrm = np.vstack((self.nrm, nrm_ref))
        pts, nrm = pc.voxel_downsample(pts, self.voxel, nrm)
        nn = np.linalg.norm(nrm, axis=1, keepdims=True)
        self.pts, self.nrm = pts, nrm / np.maximum(nn, 1e-12)
        self.tree = cKDTree(self.pts)


def moved_cloud(cloud, R, T):
    pts, nrm = cloud
    return pc.transform(pts, R, T), nrm @ R.T


# Choosing the anchor: agreement gate (the 3D version of Part I's
# "direct vs sequential" check)

AGREE_DEG, AGREE_REL = 3.0, 0.05     # two valid estimates of the same pose agree this well
MOTION_DEG, MOTION_REL = 15.0, 0.30  # max camera motion between neighbouring frames


def pose_gap(pa, pb):
    """(rotation in degrees, translation in metres) between two poses."""
    dR = pa[0] @ pb[0].T
    return icpm.rotation_angle_deg(dR), float(np.linalg.norm(pa[1] - pb[1]))


def choose_anchor(cands, nb_pose, zmed):
    """
    Pick one candidate (label, estimate, anchor pose).

    Every candidate gives an absolute pose (frame -> reference). A match to
    the reference can be confidently wrong: on a repetitive facade the
    reference may contain an identical-looking patch somewhere else, and
    RANSAC happily agrees with it. The neighbouring frame overlaps much more,
    so its estimate is the safest prediction. Rules:

      * if the neighbour gave an estimate, keep only candidates that agree
        with it (AGREE_DEG / AGREE_REL);
      * otherwise, keep candidates within plausible camera motion of the
        neighbour's pose (MOTION_DEG / MOTION_REL);
      * unless two or more other candidates agree with each other and not
        with that prediction (the chain broke and the map/reference knows
        better): then that group wins ("reanchor");
      * among the kept ones prefer the reference when it has at least half
        the inliers of the best (no chain at all, so no drift), else take
        the one with most inliers.
    """
    if not cands:
        return None, "no estimate"
    absp = [icpm.compose(*c[2], c[1]["R"], c[1]["T"]) for c in cands]

    def agree(a, b, deg, rel):
        g = pose_gap(a, b)
        return g[0] <= deg and g[1] <= rel * zmed

    nb_idx = [k for k, c in enumerate(cands) if c[0].startswith("nb:")]
    if nb_idx:
        pred, deg, rel, why = absp[nb_idx[0]], AGREE_DEG, AGREE_REL, "agrees with neighbour"
    elif nb_pose is not None:
        pred, deg, rel, why = nb_pose, MOTION_DEG, MOTION_REL, "within motion of neighbour"
    else:
        pred, why = None, "no prediction"

    keep = list(range(len(cands)))
    if pred is not None:
        keep = [k for k in keep if agree(absp[k], pred, deg, rel)]
        others = [k for k in range(len(cands)) if k not in keep]
        # a group of >= 2 mutually agreeing candidates that the prediction rejected
        for k in others:
            group = [j for j in others if agree(absp[j], absp[k], AGREE_DEG, AGREE_REL)]
            if len(group) >= 2 and sum(cands[j][1]["n_inliers"] for j in group) > \
                    sum(cands[j][1]["n_inliers"] for j in keep):
                keep, why = group, "reanchor (group disagrees with neighbour)"
                break
    if not keep:
        return None, "all candidates rejected by the agreement gate"
    best = max(keep, key=lambda k: cands[k][1]["n_inliers"])
    refs = [k for k in keep if cands[k][0] == "ref"]
    if refs and cands[refs[0]][1]["n_inliers"] >= max(PARAMS["min_inliers"],
                                                      0.5 * cands[best][1]["n_inliers"]):
        best = refs[0]
    rejected = [cands[k][0] for k in range(len(cands)) if k not in keep]
    if rejected:
        why += "; rejected " + ",".join(rejected)
    return cands[best], why


# ------------------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------------------
def run(refdir, images_dir, out_dir, strategy="hybrid", icp_method=None, diag=False):
    t_start = time.time()
    P = PARAMS
    icp_method = icp_method or P["icp_method"]
    os.makedirs(out_dir, exist_ok=True)

    # ---- reference ----------------------------------------------------------
    ref_rgb_path, ref_mat_path = m3d.find_reference(refdir)
    raw_ref, K_ref = m3d.load_depth_mat(ref_mat_path)
    scale = pc.guess_depth_scale(raw_ref)
    frames = m3d.list_rgbd_frames(images_dir)
    if K_ref is None:
        if not frames:
            raise ValueError("reference depth has no K and there are no frames")
        _, K_ref = m3d.load_depth_mat(frames[0][2])
    ref_rgb, z_ref, K_ref = load_rgbd(ref_rgb_path, ref_mat_path, scale, K_ref)
    n_valid = int(np.isfinite(z_ref).sum())
    if n_valid < P["min_ref_points"]:
        raise ValueError(f"reference depth {ref_mat_path} has only {n_valid} valid pixels after "
                         f"cleaning (need {P['min_ref_points']}); check the depth file and its units")
    h, w = z_ref.shape
    zmed = float(np.nanmedian(z_ref))
    footprint = zmed / K_ref[0, 0]
    v_fuse = P["fuse_voxel_px"] * footprint
    v_icp = P["icp_voxel_px"] * footprint
    print(f"reference: {w}x{h}, depth unit x{scale:g} -> metres, median depth {zmed:.2f} m, "
          f"valid {np.isfinite(z_ref).mean():.0%}")
    print(f"voxels: fusion {v_fuse * 1000:.1f} mm, ICP {v_icp * 1000:.1f} mm; "
          f"strategy {strategy}, ICP {icp_method}; {len(frames)} frames")

    ref_feat = sift_features(ref_rgb)
    ref_full, _ = icp_clouds(z_ref, K_ref, v_icp, P["icp_src_points"])
    ref_cloud_ref = ref_full                      # reference cloud is already in reference coords
    the_map = Map(v_icp)
    the_map.add(*ref_full)

    n = len(frames)
    names = [f[3] for f in frames]
    nums = [frame_number_str(f[3], i + 1) for i, f in enumerate(frames)]
    feats = [None] * n
    sizes = [None] * n
    ref_est = [None] * n

    # ---- pass 0: features of every frame and its direct match to the reference
    for i, (_, rgb_path, mat_path, stem) in enumerate(frames):
        try:
            rgb, z, K = load_rgbd(rgb_path, mat_path, scale, K_ref)
        except Exception as exc:                  # unreadable frame: handled below
            print(f"  {stem}: cannot load ({exc})")
            continue
        feats[i] = sift_features(rgb)
        sizes[i] = (z.shape[1], z.shape[0])
        if strategy != "sequential" or i == 0:
            ref_est[i] = estimate_pair(feats[i], z, K, ref_feat, z_ref, K_ref, sizes[i])
    n_ref = np.array([e["n_inliers"] if e else 0 for e in ref_est])

    # ---- processing order: start at the frame that best matches the reference
    #      and walk outwards, so every frame has a registered neighbour.
    seed = int(np.argmax(n_ref)) if n_ref.max() > 0 else 0
    if strategy == "sequential":
        seed = 0
    order = [(i, i - 1) for i in range(seed, n)] + [(i, i + 1) for i in range(seed - 1, -1, -1)]

    poses = [None] * n
    log = [None] * n
    keyframes = []                                 # frame indices
    kf_depth = {}                                  # index -> (z, K) for keyframes and last frame
    prev_cloud = {}                                # index -> full cloud in reference coords (sequential)

    for i, nb in order:
        t0 = time.time()
        rec = {"frame": names[i], "num": nums[i]}
        if feats[i] is None:                      # unreadable frame: copy the neighbour
            poses[i] = poses[nb] if 0 <= nb < n and poses[nb] is not None else (np.eye(3), np.zeros((3, 1)))
            rec.update({"status": "failed", "reason": "unreadable"})
            log[i] = rec
            continue
        _, rgb_path, mat_path, _ = frames[i]
        rgb, z, K = load_rgbd(rgb_path, mat_path, scale, K_ref)
        full, src = icp_clouds(z, K, v_icp, P["icp_src_points"], seed=i)
        has_nb = 0 <= nb < n and poses[nb] is not None and log[nb] and log[nb]["status"] != "failed"
        # constant-velocity prediction: the camera repeats its last motion
        # (body frame: pose_nb o (pose_nb2^-1 o pose_nb)); falls back to the
        # neighbour's pose when there is no second neighbour yet.
        pred = None
        if has_nb:
            pred = poses[nb]
            nb2 = nb - 1 if nb < i else nb + 1
            if 0 <= nb2 < n and poses[nb2] is not None and log[nb2] and log[nb2]["status"] != "failed":
                delta = icpm.compose(*icpm.invert(*poses[nb2]), *poses[nb])
                pred = icpm.compose(*poses[nb], *delta)

        # -- candidate anchors ------------------------------------------------
        cands = []                                 # (label, estimate, anchor pose)
        if ref_est[i] is not None and strategy in ("hybrid", "reference"):
            cands.append(("ref", ref_est[i], (np.eye(3), np.zeros((3, 1)))))
        if strategy == "sequential" and i == seed and ref_est[i] is not None:
            cands.append(("ref", ref_est[i], (np.eye(3), np.zeros((3, 1)))))
        ref_strong = bool(cands) and cands[0][1]["n_inliers"] >= P["strong_inliers"]
        tried = set()
        if strategy in ("hybrid", "sequential") and has_nb:
            zn, Kn = kf_depth[nb]
            e = estimate_pair(feats[i], z, K, feats[nb], zn, Kn, sizes[i])
            if e is not None:
                cands.append((f"nb:{names[nb]}", e, poses[nb]))
            tried.add(nb)
        if strategy == "hybrid" and not ref_strong and keyframes:
            Rp, Tp = poses[nb] if has_nb else (np.eye(3), np.zeros((3, 1)))
            scores = []
            for k in keyframes:
                if k in tried:
                    continue
                Rk, Tk = poses[k]
                dc = np.linalg.norm(Tk - Tp) / zmed
                da = 1.0 - float(Rk[:, 2] @ Rp[:, 2])
                scores.append((dc + da, k))
            for _, k in sorted(scores)[: P["n_kf_candidates"]]:
                zk, Kk = kf_depth[k]
                e = estimate_pair(feats[i], z, K, feats[k], zk, Kk, sizes[i])
                if e is not None:
                    cands.append((f"kf:{names[k]}", e, poses[k]))

        # -- choose the anchor -------------------------------------------------
        if strategy == "hybrid":
            best, why = choose_anchor(cands, pred, zmed)
            rec["choice"] = why
        else:
            best = max(cands, key=lambda c: c[1]["n_inliers"]) if cands else None
        if best is not None:
            label, est, (Ra, Ta) = best
            R_init, T_init = icpm.compose(Ra, Ta, est["R"], est["T"])
            feat_src = est["P1"]
            feat_dst = pc.transform(est["P2"], Ra, Ta)
            rec.update({"anchor": label, "inliers": est["n_inliers"], "ransac_rms": est["rms"],
                        "ransac_thr": est["thr"], "n_3d": est["n_3d"]})
            gate0 = P["icp_gate_rel"] * zmed
        elif has_nb:
            R_init, T_init = pred
            feat_src = feat_dst = None
            rec.update({"anchor": "none (motion prediction)", "inliers": 0})
            gate0 = P["icp_gate_rel_blind"] * zmed
        else:
            R_init, T_init = np.eye(3), np.zeros((3, 1))
            feat_src = feat_dst = None
            rec.update({"anchor": "none (identity)", "inliers": 0})
            gate0 = P["icp_gate_rel_blind"] * zmed

        # -- ICP target ----------------------------------------------------------
        if strategy == "hybrid":
            tgt_pts, tgt_nrm, tgt_tree = the_map.pts, the_map.nrm, the_map.tree
        elif strategy == "reference" or not has_nb:
            tgt_pts, tgt_nrm = ref_cloud_ref
            tgt_tree = the_map.tree if strategy == "reference" else cKDTree(tgt_pts)
        else:
            tgt_pts, tgt_nrm = prev_cloud[nb]
            tgt_tree = cKDTree(tgt_pts)

        status = "ok"
        R, T = R_init, T_init
        if icp_method != "none":
            Ri, Ti, info = icpm.icp(src[0], tgt_pts, R_init, T_init, dst_tree=tgt_tree,
                                    dst_normals=tgt_nrm, src_normals=src[1], method=icp_method,
                                    max_iter=P["icp_iters"], max_dist=gate0, min_dist=v_icp,
                                    feat_src=feat_src, feat_dst=feat_dst)
            dR, dT = icpm.compose(Ri, Ti, *icpm.invert(R_init, T_init))
            jump_deg = icpm.rotation_angle_deg(dR)
            jump_m = float(np.linalg.norm(Ti - T_init))
            rec.update({"icp_rms": info["rms"], "icp_overlap": info["overlap"], "icp_iters": info["iterations"],
                        "icp_jump_deg": jump_deg, "icp_jump_m": jump_m, "icp_median": info.get("median")})
            good = info["overlap"] >= P["min_overlap"]
            small = jump_deg <= P["icp_max_jump_deg"] and jump_m <= P["icp_max_jump_rel"] * zmed
            if best is not None:
                if good and small:
                    R, T = Ri, Ti
                else:
                    status = "ransac_only"          # ICP disagreed with a solid RANSAC: keep RANSAC
            else:
                if good:
                    R, T = Ri, Ti
                    status = "icp_only"
                else:
                    status = "failed"
        elif best is None:
            status = "failed"
        R = icpm.project_to_rotation(R)
        poses[i] = (R, np.asarray(T, np.float64).reshape(3, 1))
        rec["status"] = status

        # -- map / keyframes -----------------------------------------------------
        mapped = icpm.icp_quality(src[0], the_map.pts, R, T, the_map.tree, 1.5 * v_icp)["overlap"]
        rec["mapped"] = mapped
        is_kf = status != "failed" and (i == seed or mapped < P["kf_overlap"])
        if is_kf and strategy == "hybrid":
            the_map.add(*moved_cloud(full, R, T))
            keyframes.append(i)
        rec["keyframe"] = bool(is_kf and strategy == "hybrid")
        kf_depth[i] = (z, K)
        if strategy == "sequential":
            prev_cloud[i] = moved_cloud(full, R, T)
            prev_cloud.pop(nb, None)
        # keep depth only for keyframes and the frame just processed
        for k in list(kf_depth):
            if k != i and k not in keyframes:
                del kf_depth[k]
        rec["time_s"] = time.time() - t0
        log[i] = rec
        print(f"  {names[i]}: {status:<11} anchor {rec.get('anchor', '-'):<22} inl {rec.get('inliers', 0):4d}"
              f"  icp rms {1000 * rec.get('icp_rms', np.nan):6.1f} mm  overlap {rec.get('icp_overlap', np.nan):.2f}"
              f"{'  [kf]' if rec['keyframe'] else ''}  {rec['time_s']:.1f}s", flush=True)

    # ---- failed frames: interpolate between the nearest good frames ---------------
    good = [k for k in range(n) if log[k]["status"] != "failed"]
    for i in range(n):
        if log[i]["status"] != "failed" or not good:
            continue
        lo = max([k for k in good if k < i], default=None)
        hi = min([k for k in good if k > i], default=None)
        if lo is not None and hi is not None:
            poses[i] = icpm.interpolate_pose(poses[lo], poses[hi], (i - lo) / (hi - lo))
            log[i]["pose_from"] = f"interpolated {names[lo]}..{names[hi]}"
        else:
            poses[i] = poses[lo if lo is not None else hi]
            log[i]["pose_from"] = f"copied {names[lo if lo is not None else hi]}"
        print(f"  {names[i]}: failed -> pose {log[i]['pose_from']} (not fused)")

    # ---- write one transform per frame ------------------------------------------
    for i in range(n):
        R, T = poses[i]
        sio.savemat(os.path.join(out_dir, f"transform_{nums[i]}.mat"),
                    {"R": np.asarray(R, np.float64), "T": np.asarray(T, np.float64).reshape(3, 1)})

    # ---- fusion -------------------------------------------------------------
    fusion = pc.VoxelFusion(v_fuse)
    xyz, col = pc.backproject(z_ref, K_ref, ref_rgb)
    fusion.add("template", xyz.astype(np.float64), col)
    for i, (_, rgb_path, mat_path, stem) in enumerate(frames):
        if log[i]["status"] == "failed":
            continue
        rgb, z, K = load_rgbd(rgb_path, mat_path, scale, K_ref)
        xyz, col = pc.backproject(z, K, rgb)
        R, T = poses[i]
        fusion.add(stem, pc.transform(xyz, R, T), col)
    xyz, rgb, v_used = fusion.result(max_points=P["max_points"])
    if len(xyz) == 0:
        raise ValueError("the fused point cloud is empty: no frame had valid depth")
    sio.savemat(os.path.join(out_dir, "pointcloud.mat"), {"xyz": xyz.astype(np.float64), "rgb": rgb})
    pc.write_ply(os.path.join(out_dir, "pointcloud.ply"), xyz, rgb)

    n_failed = sum(1 for r in log if r["status"] == "failed")
    contrib = sum(1 for k, v in fusion.per_frame.items() if k != "template" and v[1] > 0)
    print(f"fused cloud: {fusion.points_in:,} points in -> {len(xyz):,} points out, voxel {v_used * 1000:.1f} mm; "
          f"{contrib}/{n} frames contribute, {n_failed} failed, {len(keyframes)} keyframes; "
          f"{time.time() - t_start:.0f}s total")

    if diag:
        summary = {
            "params": PARAMS, "strategy": strategy, "icp_method": icp_method,
            "depth_scale": scale, "median_depth": zmed, "voxel_fuse": v_fuse, "voxel_used": v_used,
            "voxel_icp": v_icp, "points_in": fusion.points_in, "points_out": int(len(xyz)),
            "per_frame_fusion": fusion.per_frame, "seed": names[seed], "keyframes": [names[k] for k in keyframes],
            "frames": [_jsonable(r) for r in log], "time_s": time.time() - t_start,
        }
        with open(os.path.join(out_dir, "main2_log.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    return poses, log


def _jsonable(rec):
    out = {}
    for k, v in rec.items():
        if isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int, bool, np.bool_)):
            out[k] = v if isinstance(v, bool) else int(v)
        else:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="PIV Part II: RGB-D registration and fusion")
    ap.add_argument("path_to_refdir")
    ap.add_argument("path_images_dir")
    ap.add_argument("path_output_dir")
    ap.add_argument("--strategy", default="hybrid", choices=("hybrid", "sequential", "reference"))
    ap.add_argument("--icp", default=None, choices=("point_to_plane", "point_to_point", "none"))
    ap.add_argument("--diag", action="store_true", help="also write main2_log.json (per-frame diagnostics)")
    args = ap.parse_args(argv)
    try:
        run(args.path_to_refdir, args.path_images_dir, args.path_output_dir,
            strategy=args.strategy, icp_method=args.icp, diag=args.diag)
    except (ValueError, IOError) as exc:
        print(f"main2: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
