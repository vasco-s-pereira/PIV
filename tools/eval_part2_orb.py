#!/usr/bin/env python3
"""ORB reprojection check for a Part II run, independent of the SIFT matches.

Pairs are fixed: every consecutive frame, every frame and the one two steps
on, and (with --loop) the first frame with the last. Streetview is a loop,
so pass --loop there. For each pair the script matches ORB descriptors,
lifts the matches with the source depth, maps them through the output poses
and reports the median pixel error in the destination image.

Typical error is the median of those pair medians. Worst error is the maximum.
Pairs with fewer than 15 points that land in the image are listed and left
out of both numbers.

    python tools/eval_part2_orb.py REFDIR IMAGES_DIR OUTPUT_DIR --loop \
        --vggt datasets/part2/streetview/vggt_poses.json --out runs/part2/streetview_simple_orb.json

With --vggt, also the rotation angle between each output pose and the VGGT
frame-to-reference pose.
"""

import argparse
import json
import os
import re
import sys

import cv2
import numpy as np
import scipy.io as sio

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PART2", "CODE")
sys.path.insert(0, CODE)

import matching3d as m3d  # noqa: E402
import pointcloud as pc  # noqa: E402


MIN_POINTS = 15
ORB_FEATURES = 4000
RATIO = 0.75


def frame_number_str(stem, fallback):
    match = re.search(r"(\d+)$", stem)
    return match.group(1) if match else f"{fallback:04d}"


def pair_list(n, loop):
    pairs = [(i, i + 1) for i in range(n - 1)]
    pairs += [(i, i + 2) for i in range(n - 2)]
    if loop and n > 2:
        pairs.append((0, n - 1))
    return pairs


def orb_matches(image_a, image_b):
    """Mutually nearest ORB matches that also pass Lowe's ratio test."""
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    key_a, des_a = orb.detectAndCompute(gray_a, None)
    key_b, des_b = orb.detectAndCompute(gray_b, None)
    empty = np.zeros((0, 2)), np.zeros((0, 2))
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return empty
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def kept(matches):
        chosen = {}
        for pair in matches:
            if len(pair) < 2:
                continue
            best, second = pair
            if best.distance < RATIO * second.distance:
                chosen[best.queryIdx] = best.trainIdx
        return chosen

    forward = kept(matcher.knnMatch(des_a, des_b, k=2))
    backward = kept(matcher.knnMatch(des_b, des_a, k=2))
    agreed = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    if not agreed:
        return empty
    pts_a = np.array([key_a[i].pt for i, _ in agreed], np.float64)
    pts_b = np.array([key_b[j].pt for _, j in agreed], np.float64)
    return pts_a, pts_b


def load_pose(out_dir, number):
    path = os.path.join(out_dir, f"transform_{number}.mat")
    if not os.path.isfile(path):
        return None
    data = sio.loadmat(path)
    rotation = np.asarray(data["R"], np.float64)
    translation = np.asarray(data["T"], np.float64).reshape(3, 1)
    return rotation, translation


def map_to_destination(points, pose_a, pose_b):
    """Points in camera a, through the reference, into camera b."""
    rotation_a, translation_a = pose_a
    rotation_b, translation_b = pose_b
    in_ref = points @ rotation_a.T + translation_a.ravel()
    return (in_ref - translation_b.ravel()) @ rotation_b


def median_reprojection(uv_a, uv_b, depth, K_a, K_b, pose_a, pose_b, width, height):
    z_raw, inside = m3d.sample_depth(depth, uv_a)
    ok = inside & np.isfinite(z_raw) & (z_raw > 0)
    if not ok.any():
        return None, 0
    points = m3d.backproject_pixels(uv_a[ok], z_raw[ok], K_a)
    destination = map_to_destination(points, pose_a, pose_b)
    z = destination[:, 2]
    finite = np.isfinite(destination).all(axis=1) & (z > 1e-6)
    u = np.full(len(destination), np.nan)
    v = np.full(len(destination), np.nan)
    u[finite] = K_b[0, 0] * destination[finite, 0] / z[finite] + K_b[0, 2]
    v[finite] = K_b[1, 1] * destination[finite, 1] / z[finite] + K_b[1, 2]
    landed = finite & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not landed.any():
        return None, 0
    error = np.hypot(u[landed] - uv_b[ok][landed, 0], v[landed] - uv_b[ok][landed, 1])
    return float(np.median(error)), int(landed.sum())


def rotation_angle_deg(rotation):
    cosine = (np.trace(rotation) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def contract(out_dir, frames):
    """Output rules: one pose per frame, proper rotations, matching MAT and PLY under 5M points."""
    problems = []
    for index, frame in enumerate(frames):
        number = frame_number_str(frame[3], index + 1)
        path = os.path.join(out_dir, f"transform_{number}.mat")
        if not os.path.isfile(path):
            problems.append(f"missing transform_{number}.mat")
            continue
        data = sio.loadmat(path)
        rotation = np.asarray(data.get("R"))
        translation = np.asarray(data.get("T"))
        if rotation.shape != (3, 3) or translation.shape != (3, 1):
            problems.append(f"transform_{number}.mat shapes R {rotation.shape} T {translation.shape}")
            continue
        if abs(np.linalg.det(rotation) - 1.0) > 1e-6:
            problems.append(f"transform_{number}.mat det(R) = {np.linalg.det(rotation):.6f}")
        if np.linalg.norm(rotation.T @ rotation - np.eye(3)) > 1e-6:
            problems.append(f"transform_{number}.mat is not orthogonal")
    cloud_path = os.path.join(out_dir, "pointcloud.mat")
    if not os.path.isfile(cloud_path):
        problems.append("missing pointcloud.mat")
        return problems
    cloud = sio.loadmat(cloud_path)
    xyz = np.asarray(cloud["xyz"])
    rgb = np.asarray(cloud["rgb"])
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        problems.append(f"xyz shape {xyz.shape}")
    if rgb.shape != xyz.shape or rgb.dtype != np.uint8:
        problems.append(f"rgb shape {rgb.shape} dtype {rgb.dtype}")
    if len(xyz) > 5_000_000:
        problems.append(f"{len(xyz)} points exceeds 5 million")
    ply_path = os.path.join(out_dir, "pointcloud.ply")
    if not os.path.isfile(ply_path):
        problems.append("missing pointcloud.ply")
    else:
        ply_xyz, _ = pc.read_ply(ply_path)
        if len(ply_xyz) != len(xyz) or np.max(np.abs(ply_xyz - xyz)) > 1e-3:
            problems.append("pointcloud.ply differs from pointcloud.mat")
    return problems


def vggt_rotation(out_dir, frames, vggt_path):
    with open(vggt_path, encoding="utf-8") as handle:
        poses = {item["num"]: item for item in json.load(handle)["frames"]}
    angles = []
    for index, frame in enumerate(frames):
        number = frame_number_str(frame[3], index + 1)
        ours = load_pose(out_dir, number)
        theirs = poses.get(number)
        if ours is None or theirs is None:
            continue
        angles.append({
            "frame": frame[3],
            "rot_deg": rotation_angle_deg(ours[0] @ np.asarray(theirs["R"]).T),
        })
    values = np.array([item["rot_deg"] for item in angles], float)
    summary = None
    if values.size:
        summary = {"median_deg": float(np.median(values)), "max_deg": float(values.max()), "n": int(values.size)}
    return summary, angles


def evaluate(refdir, images_dir, out_dir, loop, vggt_path):
    del refdir  # poses already map into the reference; the images carry K and depth
    frames = m3d.list_rgbd_frames(images_dir)
    names = [frame[3] for frame in frames]
    loaded = []
    for index, (_, rgb_path, mat_path, _) in enumerate(frames):
        image = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        depth, K = m3d.load_depth_mat(mat_path)
        number = frame_number_str(names[index], index + 1)
        loaded.append({
            "image": image, "depth": depth, "K": K, "pose": load_pose(out_dir, number),
            "size": (image.shape[1], image.shape[0]),
        })
    rows = []
    for a, b in pair_list(len(frames), loop):
        row = {"pair": [names[a], names[b]], "gap": int(b - a)}
        if loaded[a]["pose"] is None or loaded[b]["pose"] is None:
            row["status"] = "missing pose"
            rows.append(row)
            continue
        uv_a, uv_b = orb_matches(loaded[a]["image"], loaded[b]["image"])
        row["n_matches"] = int(len(uv_a))
        median, count = median_reprojection(
            uv_a, uv_b, loaded[a]["depth"], loaded[a]["K"], loaded[b]["K"],
            loaded[a]["pose"], loaded[b]["pose"], loaded[b]["size"][0], loaded[b]["size"][1])
        row["n_reprojected"] = count
        if median is None or count < MIN_POINTS:
            row["status"] = "too few points"
        else:
            row["status"] = "ok"
            row["median_px"] = median
        rows.append(row)
    used = [row["median_px"] for row in rows if row["status"] == "ok"]
    summary = {"n_pairs": len(rows), "n_used": len(used), "typical_px": None, "worst_px": None}
    if used:
        summary["typical_px"] = float(np.median(used))
        summary["worst_px"] = float(np.max(used))
        worst = max((row for row in rows if row["status"] == "ok"), key=lambda row: row["median_px"])
        summary["worst_pair"] = worst["pair"]
    report = {
        "images_dir": images_dir,
        "out_dir": out_dir,
        "loop": bool(loop),
        "min_points": MIN_POINTS,
        "pairs": [[names[a], names[b]] for a, b in pair_list(len(frames), loop)],
        "summary": summary,
        "rows": rows,
        "contract_problems": contract(out_dir, frames),
    }
    if vggt_path:
        vggt_summary, vggt_frames = vggt_rotation(out_dir, frames, vggt_path)
        report["vggt_rotation"] = vggt_summary
        report["vggt_frames"] = vggt_frames
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("refdir")
    parser.add_argument("images_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--loop", action="store_true", help="also score the first frame against the last")
    parser.add_argument("--vggt", default=None, help="vggt_poses.json from prepare_part2_vggt.py")
    parser.add_argument("--out", default=None, help="write the report JSON here")
    args = parser.parse_args()
    report = evaluate(args.refdir, args.images_dir, args.out_dir, args.loop, args.vggt)
    summary = report["summary"]
    typical = summary["typical_px"]
    worst = summary["worst_px"]
    typical_txt = f"{typical:.2f}" if typical is not None else "n/a"
    worst_txt = f"{worst:.2f}" if worst is not None else "n/a"
    print(f"ORB pairs {summary['n_used']}/{summary['n_pairs']}: typical {typical_txt} px, worst {worst_txt} px"
          + (f" on {'-'.join(summary['worst_pair'])}" if worst is not None else ""))
    if report["contract_problems"]:
        print("contract PROBLEMS: " + "; ".join(report["contract_problems"]))
    else:
        print("contract OK")
    if "vggt_rotation" in report and report["vggt_rotation"]:
        rotation = report["vggt_rotation"]
        print(f"VGGT rotation discrepancy: median {rotation['median_deg']:.2f} deg, max {rotation['max_deg']:.2f} deg")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
            handle.write("\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
