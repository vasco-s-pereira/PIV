#!/usr/bin/env python3
"""Register RGB-D frames to a reference and fuse them into a point cloud.

Usage: python main2.py path_to_refdir path_images_dir path_output_dir
Pair templatergb.jpg with templatedepth.mat and each numbered frame with
its depth MAT file (depth, K). Each transform_NNNN.mat maps frame points
into the reference as X_ref = R @ X + T. The fused cloud is saved in metres
as pointcloud.mat (xyz, rgb) and pointcloud.ply.

One forward pass. Each frame is matched to the reference first and, if that
estimate is not solid, to the last frame that did register. ICP then refines
against that anchor's cloud and is kept only when the original feature
inliers stay aligned.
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
import pointcloud as pc
import registration as reg


# Parameters
PARAMS = {
    "n_features": 4000,          # strongest SIFT keypoints kept per frame
    "edge_rel": 0.05,            # flying-pixel test: depth jump > 5% of depth
    "min_inliers": 15,           # RANSAC inliers needed to accept a pair estimate
    "min_spread": 0.10,          # inliers must span 10% of the image in u and v
    "ransac_rel": 0.05,          # first RANSAC threshold = 5% of the median depth
    "ransac_floor_rel": 0.004,   # refined threshold never below 0.4% of the depth
    "ransac_iters": 2000,
    "direct_min_inliers": 30,    # a direct match also needs this many inliers
    "direct_max_rms_rel": 0.05,  # ... and a 3D residual under 5% of the median depth
    "direct_min_overlap": 0.45,  # ... and this much of the frame on the reference surface
    "fuse_voxel_px": 1.5,        # fusion voxel, in pixel footprints
    "icp_voxel_px": 3.0,         # ICP voxel, in pixel footprints
    "icp_src_points": 20000,     # source points used by ICP
    "icp_method": "point_to_plane",
    "icp_iters": 40,
    "icp_gate_rel": 0.03,        # ICP pair gate = 3% of the depth
    "icp_feat_tol": 1.25,        # ICP may grow the feature RMS by at most 25%
    "icp_min_support": 0.5,      # this fraction of the RANSAC inliers must stay within thr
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


def load_rgbd(rgb_path, mat_path, scale, K_fallback=None, *, z_max=None, saturation=None):
    """RGB uint8, depth in metres (NaN invalid), K. Depth and image share pixels."""
    rgb = read_rgb(rgb_path)
    raw, K = m3d.load_depth_mat(mat_path)
    if K is None:
        if K_fallback is None:
            raise ValueError(f"{mat_path} has no K")
        K = K_fallback
    z = pc.depth_to_metres(raw, scale, edge_rel=PARAMS["edge_rel"], z_max=z_max, saturation=saturation)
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
    return pts, m3d.rootsift(des)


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


def accept_direct(est, zmed):
    """Use a reference match when its inliers are spread out and the residual is within the depth noise.

    On these sequences a correct match to the reference lands near 5% of the
    median depth (a couple of centimetres). A 1% gate sits below that noise
    and rejects the match, so the camera can never re-anchor.
    """
    if est is None:
        return False
    return (est["n_inliers"] >= PARAMS["direct_min_inliers"]
            and est["rms"] <= PARAMS["direct_max_rms_rel"] * zmed)


def keep_icp(feat_before, feat_after, support, overlap, voxel):
    """Keep an ICP update only when the same feature inliers stay put.

    A dense surface fit can slide along a wall. Allow 25% over the RANSAC
    residual, and at least one voxel so a residual already that small is not
    rejected for noise. The voxel allowance does not stack on top of the 25%.
    """
    limit = PARAMS["icp_feat_tol"] * max(feat_before, voxel)
    return (feat_after <= limit and overlap >= PARAMS["min_overlap"]
            and support >= PARAMS["icp_min_support"])


def feature_rms(source, rotation, translation, target):
    """RMS and per-point residual of source mapped onto target, both in one frame."""
    residual = np.linalg.norm(
        np.asarray(source) @ np.asarray(rotation).T + np.asarray(translation).ravel() - target, axis=1)
    if residual.size == 0:
        return np.inf, residual
    return float(np.sqrt(np.mean(residual ** 2))), residual


def _anchor_cloud(points, normals, rotation, translation):
    """Move a camera-frame ICP cloud into the reference frame."""
    moved = pc.transform(points, rotation, translation)
    turned = normals @ np.asarray(rotation).T
    turned = turned / np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
    return moved, turned


def refine_against(est, anchor_pose, target, src, zmed, voxel, icp_method):
    """RANSAC pose composed into the reference, then ICP against that anchor's cloud.

    Returns the pose actually kept and the overlap of that pose. ICP is dropped
    when it moves the feature inliers; the overlap is measured after that choice,
    so a direct match onto a repeated patch cannot hide behind a rejected update.
    """
    tgt_pts, tgt_nrm, tgt_tree = target
    R0, T0 = icpm.compose(anchor_pose[0], anchor_pose[1], est["R"], est["T"])
    feat_dst = pc.transform(est["P2"], anchor_pose[0], anchor_pose[1])
    feat_before, _ = feature_rms(est["P1"], R0, T0, feat_dst)
    rotation, translation = R0, T0
    accepted = False
    detail = {"feat_rms_before": feat_before, "icp_accepted": False}
    if icp_method != "none":
        Ri, Ti, info = icpm.icp(
            src[0], tgt_pts, R0, T0, dst_tree=tgt_tree, dst_normals=tgt_nrm, src_normals=src[1],
            method=icp_method, max_iter=PARAMS["icp_iters"], max_dist=PARAMS["icp_gate_rel"] * zmed,
            min_dist=voxel, feat_src=est["P1"], feat_dst=feat_dst)
        feat_after, res_after = feature_rms(est["P1"], Ri, Ti, feat_dst)
        support = float(np.mean(res_after < est["thr"])) if res_after.size else 0.0
        accepted = keep_icp(feat_before, feat_after, support, info["overlap"], voxel)
        detail.update({
            "icp_rms": info["rms"], "icp_iters": info["iterations"],
            "feat_rms_after": feat_after, "icp_support": support, "icp_accepted": bool(accepted),
        })
        if accepted:
            rotation, translation = Ri, Ti
    rotation = icpm.project_to_rotation(rotation)
    translation = np.asarray(translation, np.float64).reshape(3, 1)
    overlap = icpm.icp_quality(
        src[0], tgt_pts, rotation, translation, tgt_tree, PARAMS["icp_gate_rel"] * zmed,
        dst_normals=tgt_nrm)["overlap"]
    detail["icp_overlap"] = overlap
    return (rotation, translation), overlap, detail


# ------------------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------------------
def run(refdir, images_dir, out_dir, icp_method=None, diag=False, *, z_max=None, saturation=None):
    t_start = time.time()
    if z_max is not None and (not np.isfinite(z_max) or z_max <= 0):
        raise ValueError("maximum depth must be finite and positive (metres)")
    if saturation is not None and not np.isfinite(saturation):
        raise ValueError("saturation must be a finite raw depth value")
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
    ref_rgb, z_ref, K_ref = load_rgbd(ref_rgb_path, ref_mat_path, scale, K_ref, z_max=z_max, saturation=saturation)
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
          f"ICP {icp_method}; {len(frames)} frames")

    ref_feat = sift_features(ref_rgb)
    ref_full, _ = icp_clouds(z_ref, K_ref, v_icp, P["icp_src_points"])
    ref_pts, ref_nrm = ref_full
    ref_tree = cKDTree(ref_pts)
    identity = (np.eye(3), np.zeros((3, 1)))

    n = len(frames)
    names = [f[3] for f in frames]
    nums = [frame_number_str(f[3], i + 1) for i, f in enumerate(frames)]
    poses = [None] * n
    log = [None] * n
    last = None                                    # last frame that registered

    for i, (_, rgb_path, mat_path, stem) in enumerate(frames):
        t0 = time.time()
        rec = {"frame": names[i], "num": nums[i]}
        try:
            rgb, z, K = load_rgbd(rgb_path, mat_path, scale, K_ref, z_max=z_max, saturation=saturation)
        except Exception as exc:                  # unreadable frame: a pose is filled in below
            print(f"  {stem}: cannot load ({exc})")
            rec.update({"status": "failed", "reason": "unreadable", "time_s": time.time() - t0})
            log[i] = rec
            continue
        feat = sift_features(rgb)
        size = (z.shape[1], z.shape[0])
        full, src = icp_clouds(z, K, v_icp, P["icp_src_points"], seed=i)

        # Reference first. Drop it when the kept pose does not land on the
        # reference cloud: a repeated façade or street can match with a small
        # residual and still be the wrong patch. Then use the previous frame.
        method, est, pose, detail = None, None, None, None
        est_ref = estimate_pair(feat, z, K, ref_feat, z_ref, K_ref, size)
        if accept_direct(est_ref, zmed):
            pose, overlap, detail = refine_against(
                est_ref, identity, (ref_pts, ref_nrm, ref_tree), src, zmed, v_icp, icp_method)
            if overlap >= P["direct_min_overlap"]:
                method, est = "direct", est_ref
                rec["anchor"] = "reference"
            else:
                rec["direct_overlap"] = overlap
        if method is None and last is not None:
            est_seq = estimate_pair(feat, z, K, last["feat"], last["z"], last["K"], size)
            if est_seq is not None:
                pose, overlap, detail = refine_against(
                    est_seq, last["pose"], (last["pts"], last["nrm"], last["tree"]),
                    src, zmed, v_icp, icp_method)
                method, est = "sequential", est_seq
                rec["anchor"] = last["name"]

        if method is None:
            rec.update({"status": "failed", "reason": "no estimate", "inliers": 0,
                        "time_s": time.time() - t0})
            log[i] = rec
            print(f"  {names[i]}: failed      no estimate  {rec['time_s']:.1f}s", flush=True)
            continue

        poses[i] = pose
        moved, turned = _anchor_cloud(full[0], full[1], pose[0], pose[1])
        if len(moved) >= 10:
            last = {"name": names[i], "feat": feat, "z": z, "K": K, "pose": poses[i],
                    "pts": moved, "nrm": turned, "tree": cKDTree(moved)}
        rec.update({
            "status": method, "inliers": est["n_inliers"], "ransac_rms": est["rms"],
            "ransac_thr": est["thr"], "n_3d": est["n_3d"], "time_s": time.time() - t0, **detail,
        })
        log[i] = rec
        after = rec.get("feat_rms_after", np.nan)
        if icp_method == "none":
            icp_word = "off"
        elif rec["icp_accepted"]:
            icp_word = "kept"
        else:
            icp_word = "rejected"
        print(f"  {names[i]}: {method:<11} anchor {rec['anchor']:<16} inl {est['n_inliers']:4d}"
              f"  feat {1000 * rec['feat_rms_before']:6.1f}->{1000 * after:6.1f} mm"
              f"  overlap {rec['icp_overlap']:.2f}  icp {icp_word}"
              f"  {rec['time_s']:.1f}s", flush=True)

    # ---- failed frames: copy the nearest successful pose -------------------------
    good = [k for k in range(n) if log[k] is not None and log[k]["status"] != "failed"]
    if not good:
        raise ValueError("no frame registered to the reference; cannot estimate fallback poses")
    for i in range(n):
        if log[i]["status"] != "failed":
            continue
        earlier = [k for k in good if k < i]
        donor = earlier[-1] if earlier else good[0]
        poses[i] = poses[donor]
        log[i]["pose_from"] = f"copied {names[donor]}"
        print(f"  {names[i]}: failed -> pose {log[i]['pose_from']}")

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
        if log[i].get("reason") == "unreadable":
            continue
        rgb, z, K = load_rgbd(rgb_path, mat_path, scale, K_ref, z_max=z_max, saturation=saturation)
        xyz, col = pc.backproject(z, K, rgb)
        R, T = poses[i]
        fusion.add(stem, pc.transform(xyz, R, T), col)
    xyz, rgb, v_used = fusion.result(max_points=P["max_points"])
    if len(xyz) == 0:
        raise ValueError("the fused point cloud is empty: no frame had valid depth")
    sio.savemat(os.path.join(out_dir, "pointcloud.mat"), {"xyz": xyz.astype(np.float64), "rgb": rgb})
    pc.write_ply(os.path.join(out_dir, "pointcloud.ply"), xyz, rgb)

    counts = {key: sum(1 for rec in log if rec["status"] == key) for key in ("direct", "sequential", "failed")}
    contrib = sum(1 for key, value in fusion.per_frame.items() if key != "template" and value[1] > 0)
    print(f"fused cloud: {fusion.points_in:,} points in -> {len(xyz):,} points out, voxel {v_used * 1000:.1f} mm; "
          f"{contrib}/{n} frames contribute; "
          f"{counts['direct']} direct, {counts['sequential']} sequential, {counts['failed']} failed; "
          f"{time.time() - t_start:.0f}s total")

    if diag:
        summary = {
            "params": PARAMS, "icp_method": icp_method,
            "depth_scale": scale, "median_depth": zmed, "voxel_fuse": v_fuse, "voxel_used": v_used,
            "voxel_icp": v_icp, "points_in": fusion.points_in, "points_out": int(len(xyz)),
            "per_frame_fusion": {key: [int(a), int(b)] for key, (a, b) in fusion.per_frame.items()},
            "counts": counts, "frames": [_jsonable(rec) for rec in log], "time_s": time.time() - t_start,
        }
        with open(os.path.join(out_dir, "main2_log.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=1)
            handle.write("\n")
    return poses, log


def _jsonable(rec):
    out = {}
    for key, value in rec.items():
        if isinstance(value, (np.floating, float)):
            out[key] = float(value)
        elif isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (np.integer, int)):
            out[key] = int(value)
        else:
            out[key] = value
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="PIV Part II: RGB-D registration and fusion")
    ap.add_argument("path_to_refdir")
    ap.add_argument("path_images_dir")
    ap.add_argument("path_output_dir")
    ap.add_argument("--icp", default=None, choices=("point_to_plane", "point_to_point", "none"))
    ap.add_argument("--max-depth-m", type=float, help="maximum valid sensor depth in metres")
    ap.add_argument("--saturation-raw", type=float, help="known sensor clipping value in raw depth units")
    ap.add_argument("--diag", action="store_true", help="also write main2_log.json (per-frame diagnostics)")
    args = ap.parse_args(argv)
    try:
        run(args.path_to_refdir, args.path_images_dir, args.path_output_dir,
            icp_method=args.icp, diag=args.diag,
            z_max=args.max_depth_m, saturation=args.saturation_raw)
    except (ValueError, IOError) as exc:
        print(f"main2: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
