#!/usr/bin/env python3
"""Register RGB-D frames to a reference and fuse them into a point cloud.

Usage: python main2.py path_to_refdir path_images_dir path_output_dir
Transforms map frame coordinates to the reference in metres.
"""

import os
import re
import sys

import cv2
import icp as icpm
import matching3d as m3d
import numpy as np
import pointcloud as pc
import registration as reg
import scipy.io as sio
from scipy.spatial import cKDTree

PARAMS = {
    "n_features": 4000,           # strongest SIFT keypoints kept per frame
    "edge_rel": 0.05,             # flying-pixel test: depth jump > 5% of depth

    "min_inliers": 15,            # RANSAC inliers needed to accept a pair estimate
    "min_spread": 0.10,           # inliers must span 10% of the image in u and v
    "ransac_rel": 0.05,           # RANSAC threshold = 5% of the median depth
    "ransac_iters": 2000,

    "direct_min_inliers": 30,     # a direct match also needs this many inliers
    "direct_max_rms_rel": 0.05,   # maximum RMS relative to median depth
    "direct_min_overlap": 0.45,   # minimum overlap with the reference

    "fuse_voxel_px": 1.5,         # fusion voxel, in pixel footprints
    "icp_voxel_px": 3.0,          # ICP voxel, in pixel footprints

    "icp_src_points": 20000,      # source points used by ICP
    "icp_method": "point_to_plane",
    "icp_iters": 40,
    "icp_gate_rel": 0.03,         # ICP pair gate = 3% of the depth
    "icp_feat_tol": 1.25,         # ICP may grow the feature RMS by at most 25%
    "icp_min_support": 0.5,       # this fraction of the RANSAC inliers must stay within thr
    "min_overlap": 0.30,          # ICP result needs this fraction of points paired

    "max_points": 4_500_000,      # fused cloud cap (rule: under ~5M)
    "min_ref_points": 1000,       # fewer valid reference depth pixels -> stop with an error
}


def read_rgb(path):
    # Read bytes first so OpenCV handles non-ASCII Windows paths.
    encoded = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if bgr is None:
        raise OSError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def frame_number_str(stem, fallback):
    m = re.search(r"(\d+)$", stem)
    return m.group(1) if m else f"{fallback:04d}"


def load_rgbd(
    rgb_path, mat_path, scale, K_fallback=None, *,
    z_max=None, saturation=None, edge_rel=PARAMS["edge_rel"],
):
    """RGB uint8, depth in metres (NaN invalid), K. Depth and image share pixels."""

    rgb = read_rgb(rgb_path)
    raw, K = m3d.load_depth_mat(mat_path)

    if K is None:
        if K_fallback is None:
            raise ValueError(f"{mat_path} has no K")
        K = K_fallback

    z = pc.depth_to_metres(
        raw, scale, edge_rel=edge_rel, z_max=z_max, saturation=saturation
    )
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
    (pts,) = pc.voxel_downsample(xyz, voxel)
    nrm, _ = pc.estimate_normals(pts, k=16)

    rng = np.random.default_rng(seed)
    if len(pts) > n_src:
        sel = rng.choice(len(pts), n_src, replace=False)
    else:
        sel = np.arange(len(pts))

    return (pts, nrm), (pts[sel], nrm[sel])


def estimate_pair(feat_a, z_a, K_a, feat_b, z_b, K_b, img_size):
    """
    Rigid transform frame a -> frame b from SIFT matches lifted to 3D.

    The RANSAC threshold scales with the median correspondence depth.
    Returns a dict, or None when the estimate is not trustworthy.
    """
    P1, P2, pixels = m3d.match_3d(feat_a, z_a, K_a, feat_b, z_b, K_b)
    if len(P1) < PARAMS["min_inliers"]:
        return None

    zmed = float(np.median(np.concatenate((P1[:, 2], P2[:, 2]))))
    thr = PARAMS["ransac_rel"] * zmed
    R, T, mask = reg.ransac_rigid(
        P1, P2, thr,
        max_iterations=PARAMS["ransac_iters"], min_inliers=PARAMS["min_inliers"]
    )
    if R is None:
        return None

    n_in = int(mask.sum())
    uv = pixels[mask]
    w, h = img_size
    spread = min(np.ptp(uv[:, 0]) / w, np.ptp(uv[:, 1]) / h) if n_in else 0.0
    if n_in < PARAMS["min_inliers"] or spread < PARAMS["min_spread"]:
        return None

    res = np.linalg.norm(P1[mask] @ R.T + T.ravel() - P2[mask], axis=1)

    return {
        "R": R, "T": T,
        "n_inliers": n_in, "thr": thr,
        "rms": float(np.sqrt(np.mean(res**2))),
        "n_3d": len(P1),
        "P1": P1[mask], "P2": P2[mask],
    }


def accept_direct(est, zmed):
    if est is None:
        return False

    return (
        est["n_inliers"] >= PARAMS["direct_min_inliers"]
        and est["rms"] <= PARAMS["direct_max_rms_rel"] * zmed
    )


def keep_icp(feat_before, feat_after, support, overlap, voxel):
    # Limit sliding on flat surfaces while allowing for voxel discretisation.
    limit = PARAMS["icp_feat_tol"] * max(feat_before, voxel)
    return (
        feat_after <= limit
        and overlap >= PARAMS["min_overlap"]
        and support >= PARAMS["icp_min_support"]
    )


def feature_rms(source, rotation, translation, target):
    """RMS and per-point residual of source mapped onto target, both in one frame."""
    residual = np.linalg.norm(
        np.asarray(source) @ np.asarray(rotation).T + np.asarray(translation).ravel() - target,
        axis=1,
    )
    if residual.size == 0:
        return np.inf, residual

    return float(np.sqrt(np.mean(residual**2))), residual


def _anchor_cloud(points, normals, rotation, translation):
    """Move a camera-frame ICP cloud into the reference frame."""
    moved = pc.transform(points, rotation, translation)
    turned = normals @ np.asarray(rotation).T
    turned = turned / np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
    return moved, turned


def refine_against(est, anchor_pose, target, src, zmed, voxel, icp_method, report):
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

    if report:
        report.before_icp(feat_before)

    if icp_method != "none":
        Ri, Ti, paired, gate, iterations = icpm.icp(
            src[0], tgt_pts, R0, T0,
            dst_tree=tgt_tree, dst_normals=tgt_nrm, src_normals=src[1],
            method=icp_method, max_iter=PARAMS["icp_iters"],
            max_dist=PARAMS["icp_gate_rel"] * zmed, min_dist=voxel,
            feat_src=est["P1"], feat_dst=feat_dst,
        )

        feat_after, res_after = feature_rms(est["P1"], Ri, Ti, feat_dst)
        support = float(np.mean(res_after < est["thr"])) if res_after.size else 0.0
        accepted = keep_icp(feat_before, feat_after, support, paired, voxel)

        if report:
            report.after_icp(
                src[0], target, Ri, Ti, gate, iterations, feat_after, support, accepted
            )

        if accepted:
            rotation, translation = Ri, Ti

    rotation = icpm.project_to_rotation(rotation)
    translation = np.asarray(translation, np.float64).reshape(3, 1)
    overlap = icpm.overlap(
        src[0], rotation, translation, tgt_tree, PARAMS["icp_gate_rel"] * zmed
    )

    return (rotation, translation), overlap


def run(
    refdir, images_dir, out_dir, *,
    icp_method=None, report=None, z_max=None, saturation=None,
):
    if z_max is not None and (not np.isfinite(z_max) or z_max <= 0):
        raise ValueError("maximum depth must be finite and positive (metres)")
    if saturation is not None and not np.isfinite(saturation):
        raise ValueError("saturation must be a finite raw depth value")

    P = PARAMS
    icp_method = icp_method or P["icp_method"]
    os.makedirs(out_dir, exist_ok=True)

    ref_rgb_path, ref_mat_path = m3d.find_reference(refdir)
    raw_ref, K_ref = m3d.load_depth_mat(ref_mat_path)
    scale = pc.guess_depth_scale(raw_ref)
    frames = m3d.list_rgbd_frames(images_dir)

    if K_ref is None:
        if not frames:
            raise ValueError("reference depth has no K and there are no frames")
        _, K_ref = m3d.load_depth_mat(frames[0][2])

    ref_rgb, z_ref, K_ref = load_rgbd(
        ref_rgb_path, ref_mat_path, scale, K_ref, z_max=z_max, saturation=saturation
    )

    n_valid = int(np.isfinite(z_ref).sum())
    if n_valid < P["min_ref_points"]:
        raise ValueError(
            f"reference depth {ref_mat_path} has only {n_valid} valid pixels after "
            f"cleaning (need {P['min_ref_points']}); check the depth file and its units"
        )

    zmed = float(np.nanmedian(z_ref))
    footprint = zmed / K_ref[0, 0]
    v_fuse = P["fuse_voxel_px"] * footprint
    v_icp = P["icp_voxel_px"] * footprint

    if report:
        report.start(scale, zmed, v_fuse, v_icp, icp_method)

    ref_feat = sift_features(ref_rgb)
    ref_full, _ = icp_clouds(z_ref, K_ref, v_icp, P["icp_src_points"])
    ref_pts, ref_nrm = ref_full
    ref_tree = cKDTree(ref_pts)
    identity = (np.eye(3), np.zeros((3, 1)))

    n = len(frames)
    nums = [frame_number_str(f[3], i + 1) for i, f in enumerate(frames)]
    poses = [None] * n
    unreadable = set()
    last = None

    for i, (_, rgb_path, mat_path, stem) in enumerate(frames):
        if report:
            report.begin(stem, nums[i])

        try:
            rgb, z, K = load_rgbd(
                rgb_path, mat_path, scale, K_ref, z_max=z_max, saturation=saturation
            )
        except Exception as exc:  # unreadable frame: a pose is filled in below
            print(f"  {stem}: cannot load ({exc})")
            unreadable.add(i)

            if report:
                report.failed("unreadable")
            continue

        feat = sift_features(rgb)
        size = (z.shape[1], z.shape[0])
        full, src = icp_clouds(z, K, v_icp, P["icp_src_points"], seed=i)

        # Reference first. Drop it when the kept pose does not land on the
        # reference cloud: a repeated façade or street can match with a small
        # residual and still be the wrong patch. Then use the previous frame.
        method = None
        est_ref = estimate_pair(feat, z, K, ref_feat, z_ref, K_ref, size)

        if accept_direct(est_ref, zmed):
            pose, overlap = refine_against(
                est_ref, identity, (ref_pts, ref_nrm, ref_tree),
                src, zmed, v_icp, icp_method, report,
            )

            if overlap >= P["direct_min_overlap"]:
                method, est = "direct", est_ref
                anchor = "reference"
            elif report:
                report.rejected_direct(overlap)

        if method is None and last is not None:
            est_seq = estimate_pair(feat, z, K, last["feat"], last["z"], last["K"], size)

            if est_seq is not None:
                pose, overlap = refine_against(
                    est_seq, last["pose"],
                    (last["pts"], last["nrm"], last["tree"]),
                    src, zmed, v_icp, icp_method, report,
                )

                method, est = "sequential", est_seq
                anchor = last["name"]

        if method is None:
            if report:
                report.failed("no estimate")
            continue

        poses[i] = pose
        moved, turned = _anchor_cloud(full[0], full[1], pose[0], pose[1])

        if len(moved) >= 10:
            last = {
                "name": stem, "feat": feat,
                "z": z, "K": K,
                "pose": poses[i],
                "pts": moved, "nrm": turned, "tree": cKDTree(moved),
            }

        if report:
            report.registered(method, anchor, est, overlap)

    good = [i for i, pose in enumerate(poses) if pose is not None]
    if not good:
        raise ValueError("no frame registered to the reference; cannot estimate fallback poses")

    # Fill gaps from the previous success, or the first success for leading gaps.
    donor = good[0]

    for i in range(n):
        if poses[i] is None:
            poses[i] = poses[donor]
            if report:
                report.copied(i, donor)
        else:
            donor = i

        R, T = poses[i]
        sio.savemat(
            os.path.join(out_dir, f"transform_{nums[i]}.mat"),
            {"R": np.asarray(R, np.float64), "T": np.asarray(T, np.float64).reshape(3, 1)},
        )

    # Retain depth edges for fusion after estimating poses on filtered depth.
    fusion = pc.VoxelFusion(v_fuse)
    z_full = pc.depth_to_metres(
        raw_ref, scale, edge_rel=None, z_max=z_max, saturation=saturation
    )

    xyz, col = pc.backproject(z_full, K_ref, ref_rgb)
    fusion.add("template", xyz.astype(np.float64), col)

    for i, (_, rgb_path, mat_path, stem) in enumerate(frames):
        if i in unreadable:
            continue

        rgb, z, K = load_rgbd(
            rgb_path, mat_path, scale, K_ref,
            z_max=z_max, saturation=saturation, edge_rel=None
        )

        xyz, col = pc.backproject(z, K, rgb)
        R, T = poses[i]
        fusion.add(stem, pc.transform(xyz, R, T), col)

    xyz, rgb, v_used = fusion.result(max_points=P["max_points"])
    if len(xyz) == 0:
        raise ValueError("the fused point cloud is empty: no frame had valid depth")

    sio.savemat(
        os.path.join(out_dir, "pointcloud.mat"),
        {"xyz": xyz.astype(np.float64), "rgb": rgb}
    )
    pc.write_ply(os.path.join(out_dir, "pointcloud.ply"), xyz, rgb)

    if report:
        report.finish(fusion, len(xyz), v_used)

    return poses


def main():
    if len(sys.argv) != 4:
        sys.exit("Usage: python main2.py path_to_refdir path_images_dir path_output_dir")

    try:
        run(*sys.argv[1:])
    except (OSError, ValueError) as exc:
        sys.exit(f"main2: error: {exc}")


if __name__ == "__main__":
    main()
