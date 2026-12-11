#!/usr/bin/env python3
"""Match RootSIFT features and back-project pixel pairs with valid depth in both frames.

Pass the source frame first. Corresponding rows of the two (N, 3) outputs
satisfy P2 approximately equal to P1 @ R.T + T.ravel()."""

import argparse
import json
import os
import re
import sys
import warnings

import cv2
import numpy as np
import scipy.io as sio



IMG_EXTS = (".jpg", ".jpeg", ".png")
REF_RGB_STEM = "templatergb"
REF_DEPTH_NAME = "templatedepth.mat"


RATIO_THRESH = 0.8


def rootsift(des, eps=1e-12):
    """
    RootSIFT (Arandjelovic & Zisserman 2012): L1-normalise, then square root.
    Euclidean distance between RootSIFT vectors is the Hellinger distance between
    the original histograms, which compares SIFT descriptors better than plain L2.
    The result has unit L2 norm, so distances lie in [0, sqrt(2)].
    """
    des = np.asarray(des, dtype=np.float32)
    if len(des) == 0:
        return des
    des = np.maximum(des, 0)
    return np.sqrt(des / (des.sum(axis=1, keepdims=True) + eps))


def _unique_targets(i1, i2, d):
    """Sort by distance and keep at most one match per target index."""
    order = np.argsort(d, kind="stable")
    i1, i2, d = i1[order], i2[order], d[order]
    _, first = np.unique(i2, return_index=True)
    first.sort()
    return i1[first], i2[first], d[first]


KNN_BATCH_SIZE = 512


def knn_batched_two_way(des1, des2, mutual_check=True, batch_size=KNN_BATCH_SIZE):
    """Exhaustive Euclidean k=2 search, optionally with reverse k=1.

    Each distance block is reused for the reverse search, so each descriptor
    pair is compared once. Float64 avoids most cancellation issues for very
    similar RootSIFT descriptors. Ties are resolved by lowest index.
    Peak distance storage is O(batch_size * len(des2)).
    Returns squared forward distances, forward indices, reverse indices.
    """
    A = np.ascontiguousarray(des1, dtype=np.float64)
    B = np.ascontiguousarray(des2, dtype=np.float64)
    n, m = len(A), len(B)
    if n == 0 or m < 2 or batch_size < 1:
        raise ValueError("KNN needs a nonempty source, at least two targets and positive batch size")
    an = np.einsum("ij,ij->i", A, A)
    bn = np.einsum("ij,ij->i", B, B)
    distances = np.empty((n, 2), dtype=np.float64)
    indices = np.empty((n, 2), dtype=np.int64)
    reverse = np.full(m, -1, dtype=np.int64) if mutual_check else None
    reverse_dist = np.full(m, np.inf) if mutual_check else None
    columns = np.arange(m)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        D = A[start:end] @ B.T
        D *= -2.0
        D += an[start:end, None]
        D += bn[None, :]
        np.maximum(D, 0.0, out=D)

        if mutual_check:
            # Nearest source for every target in this batch; update global best.
            r = np.argmin(D, axis=0)
            rd = D[r, columns]
            better = rd < reverse_dist
            reverse_dist[better] = rd[better]
            reverse[better] = start + r[better]

        # Two minima without sorting or allocating a full index matrix.
        rows = np.arange(end - start)
        first = np.argmin(D, axis=1)
        distances[start:end, 0] = D[rows, first]
        D[rows, first] = np.inf
        second = np.argmin(D, axis=1)
        distances[start:end, 1] = D[rows, second]
        indices[start:end, 0] = first
        indices[start:end, 1] = second
    return distances, indices, reverse


def match_descriptors(des1, des2, ratio_thresh=RATIO_THRESH, mutual_check=True,
                      matcher=knn_batched_two_way):
    """KNN, Lowe ratio test and optional mutual nearest neighbour.

    Squared distances preserve the ratio test for nonnegative thresholds.
    The returned match distances are Euclidean, as in the original matcher.
    """
    empty = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    if len(des1) == 0 or len(des2) < 2 or ratio_thresh <= 0:
        return empty
    d2, idx, back = matcher(des1, des2, mutual_check)
    keep = d2[:, 0] < ratio_thresh ** 2 * d2[:, 1]
    i1 = np.flatnonzero(keep)
    i2 = idx[keep, 0]
    d = np.sqrt(d2[keep, 0])
    if mutual_check and len(i1):
        agree = back[i2] == i1
        i1, i2, d = i1[agree], i2[agree], d[agree]
    return _unique_targets(i1, i2, d.astype(np.float32))


def match_sift_features(pts1, des1, pts2, des2, ratio_thresh=RATIO_THRESH,
                        mutual_check=True):
    """Same interface as before: returns the matched points of both sets."""
    if len(des1) < 4 or len(des2) < 4:
        return np.empty((0, 2)), np.empty((0, 2))
    i1, i2, _ = match_descriptors(des1, des2, ratio_thresh, mutual_check)
    return pts1[i1], pts2[i2]


# Images, depth, intrinsics
def _as_uint8_image(rgb):
    """RGB uint8 image from an array or a file path. Files are read as BGR."""
    if isinstance(rgb, (str, os.PathLike)):
        bgr = cv2.imread(os.fspath(rgb), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"could not read image {rgb}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    im = np.asarray(rgb)
    if im.ndim == 2:
        im = np.repeat(im[:, :, None], 3, axis=2)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[:, :, :3]
    if im.ndim != 3 or im.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 image, got shape {im.shape}")
    if im.dtype == np.uint8:
        return im
    im = im.astype(np.float64)
    if im.size and np.nanmax(im) <= 1.0:
        im = im * 255.0
    return np.clip(im, 0, 255).astype(np.uint8)


def _as_depth(depth):
    """2D depth image. A path is read as a .mat with key 'depth'."""
    K = None
    if isinstance(depth, (str, os.PathLike)):
        depth, K = load_depth_mat(depth)
    depth = np.squeeze(np.asarray(depth))
    if depth.ndim != 2:
        raise ValueError(f"depth must be a 2D image, got shape {depth.shape}")
    return depth, K


def _as_K(K):
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(K).all() or K[0, 0] == 0.0 or K[1, 1] == 0.0:
        raise ValueError(f"invalid camera matrix K:\n{K}")
    return K


def load_depth_mat(path):
    """
    Load a Part II depth file.

    Returns (depth, K). K is None when the file has no 'K' entry
    (some reference files store it beside the depth).
    """
    data = sio.loadmat(path)
    if "depth" not in data:
        raise KeyError(f"{path} has no 'depth' entry")
    depth = np.squeeze(np.asarray(data["depth"]))
    K = None
    if "K" in data:
        K = _as_K(data["K"])
    return depth, K


def frame_number(stem):
    """Trailing integer of somename_NNNN, or None."""
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def list_rgbd_frames(images_dir):
    """
    Frames that have both an image and a sibling .mat, sorted by frame number.

    Each item is (number, image_path, mat_path, stem).
    """
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"no such directory: {images_dir}\n"
            "Part II frames are not in this repo. Download facade or streetview "
            "from PIVHUB (/DATASETS/PART2) and point this command at the folder "
            "that contains somename_NNNN.jpg next to somename_NNNN.mat."
        )
    frames = []
    for name in os.listdir(images_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXTS:
            continue
        mat = os.path.join(images_dir, stem + ".mat")
        if os.path.isfile(mat):
            frames.append((
                frame_number(stem),
                os.path.join(images_dir, name),
                mat,
                stem,
            ))
    frames.sort(key=lambda t: (t[0] is None, t[0] if t[0] is not None else 0, t[3]))
    return frames


def find_reference(refdir):
    """Return (templatergb path, templatedepth.mat path)."""
    rgb = None
    for ext in IMG_EXTS:
        path = os.path.join(refdir, REF_RGB_STEM + ext)
        if os.path.isfile(path):
            rgb = path
            break
    depth = os.path.join(refdir, REF_DEPTH_NAME)
    if rgb is None or not os.path.isfile(depth):
        raise FileNotFoundError(
            f"{refdir} needs {REF_RGB_STEM}.jpg and {REF_DEPTH_NAME}"
        )
    return rgb, depth


# Sparse back-projection (matched pixels only; the dense cloud is Student 1)
def backproject_pixels(uv, z, K):
    """
    Pinhole back-projection of pixels that already have a depth.

        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy

    uv is (N, 2) with u = column and v = row. z is (N,). K is 3x3.
    Returns (N, 3) in the same unit as z.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if len(uv) != len(z):
        raise ValueError(f"uv and z length differ ({len(uv)} vs {len(z)})")
    K = _as_K(K)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (uv[:, 0] - cx) * z / fx
    y = (uv[:, 1] - cy) * z / fy
    return np.column_stack((x, y, z))


def sample_depth(depth, uv):
    """
    Nearest-pixel depth at sub-pixel locations.

    Integer depth maps use the type maximum (65535 on uint16 Kinect-style
    files) as an invalid reading. Returns z (N,) float64 with NaN where the
    rounded pixel falls outside the image, and a boolean inside mask.
    """
    depth = np.squeeze(np.asarray(depth))
    if depth.ndim != 2:
        raise ValueError(f"depth must be a 2D image, got shape {depth.shape}")
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    h, w = depth.shape
    u = np.rint(uv[:, 0]).astype(np.int64)
    v = np.rint(uv[:, 1]).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z = np.full(uv.shape[0], np.nan, dtype=np.float64)
    if inside.any():
        z[inside] = depth[v[inside], u[inside]]
        if np.issubdtype(depth.dtype, np.integer):
            sentinel = float(np.iinfo(depth.dtype).max)
            hit = inside & (z == sentinel)
            z[hit] = np.nan
    return z, inside


def valid_depth_mask(z, z_min=0.0, z_max=None):
    """Finite depths strictly above z_min, and at most z_max when that is set."""
    z = np.asarray(z, dtype=np.float64)
    ok = np.isfinite(z) & (z > z_min)
    if z_max is not None:
        ok &= z <= z_max
    return ok


def correspondences_from_pixels(uv1, uv2, depth1, depth2, K1, K2, depth_scale=1.0, z_min=0.0, z_max=None):
    """
    Lift an existing list of 2D matches.

    uv1[i] corresponds to uv2[i]. Depth is multiplied by depth_scale before
    the range check, so z_min / z_max are in the scaled unit (metres if
    depth_scale converts millimetres).

    Returns P1, P2, uv1_kept, uv2_kept, stats.
    """
    uv1 = np.asarray(uv1, dtype=np.float64).reshape(-1, 2)
    uv2 = np.asarray(uv2, dtype=np.float64).reshape(-1, 2)
    if len(uv1) != len(uv2):
        raise ValueError(f"match lists differ in length ({len(uv1)} vs {len(uv2)})")

    z1_raw, in1 = sample_depth(depth1, uv1)
    z2_raw, in2 = sample_depth(depth2, uv2)
    in_both = in1 & in2
    z1 = z1_raw * depth_scale
    z2 = z2_raw * depth_scale
    ok1 = in_both & valid_depth_mask(z1, z_min, z_max)
    ok2 = in_both & valid_depth_mask(z2, z_min, z_max)
    good = ok1 & ok2

    n_oob = int((~in_both).sum())
    n_only_1 = int((in_both & ~ok1 & ok2).sum())
    n_only_2 = int((in_both & ok1 & ~ok2).sum())
    n_both_bad = int((in_both & ~ok1 & ~ok2).sum())
    n_bad = n_only_1 + n_only_2 + n_both_bad
    stats = {
        "n_matches_2d": int(len(uv1)),
        "n_out_of_bounds": n_oob,
        "n_invalid_depth": n_bad,
        "n_invalid_only_1": n_only_1,
        "n_invalid_only_2": n_only_2,
        "n_invalid_both": n_both_bad,
        "n_correspondences": int(good.sum()),
    }
    if good.any():
        stats["depth_median_1"] = float(np.median(z1[good]))
        stats["depth_median_2"] = float(np.median(z2[good]))
    else:
        stats["depth_median_1"] = None
        stats["depth_median_2"] = None

    P1 = backproject_pixels(uv1[good], z1[good], K1)
    P2 = backproject_pixels(uv2[good], z2[good], K2)
    return P1, P2, uv1[good], uv2[good], stats


# ------------------------------------------------------------------------------
# SIFT matching, then the lift
# ------------------------------------------------------------------------------
def extract_sift(rgb):
    """
    SIFT keypoints and RootSIFT descriptors.

    Returns pts (N, 2) float64 as (u, v) and des (N, 128) float32.
    """
    im = _as_uint8_image(rgb)
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(im, None)
    if des is None or len(kp) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    pts = np.array([k.pt for k in kp], dtype=np.float64)
    return pts, rootsift(des)


def match_3d_report(rgb1, depth1, K1, rgb2, depth2, K2, *,
                    ratio_thresh=None, mutual_check=True,
                    depth_scale=1.0, z_min=0.0, z_max=None,
                    features1=None, features2=None):
    """
    Full correspondence result for one pair.

    rgb is an HxWx3 array or an image path. depth is an HxW array or a .mat
    path. When depth is a path and K is None, K is taken from that file.

    features1 / features2, when given, are (pts, RootSIFT des) from
    extract_sift, so a frame that enters several pairs is described once.

    Returns a dict with P1, P2, uv1, uv2 and stats. stats includes
    n_matches_2d, n_invalid_depth (split into only side 1, only side 2, and
    both) and n_correspondences.
    """
    if ratio_thresh is None:
        ratio_thresh = RATIO_THRESH

    depth1, K1_file = _as_depth(depth1)
    depth2, K2_file = _as_depth(depth2)
    if K1 is None:
        K1 = K1_file
    if K2 is None:
        K2 = K2_file
    if K1 is None or K2 is None:
        raise ValueError("K is missing: pass it in, or store it in the depth .mat")
    K1, K2 = _as_K(K1), _as_K(K2)

    hw1 = hw2 = None
    if features1 is None:
        im1 = _as_uint8_image(rgb1)
        hw1 = im1.shape[:2]
        features1 = extract_sift(im1)
    if features2 is None:
        im2 = _as_uint8_image(rgb2)
        hw2 = im2.shape[:2]
        features2 = extract_sift(im2)
    if hw1 is not None and depth1.shape != hw1:
        warnings.warn(
            f"depth1 shape {depth1.shape} differs from image1 shape {hw1}",
            stacklevel=2,
        )
    if hw2 is not None and depth2.shape != hw2:
        warnings.warn(
            f"depth2 shape {depth2.shape} differs from image2 shape {hw2}",
            stacklevel=2,
        )

    pts1, des1 = features1
    pts2, des2 = features2
    uv1, uv2 = match_sift_features(
        pts1, des1, pts2, des2,
        ratio_thresh=ratio_thresh, mutual_check=mutual_check,
    )
    P1, P2, uv1k, uv2k, stats = correspondences_from_pixels(
        uv1, uv2, depth1, depth2, K1, K2,
        depth_scale=depth_scale, z_min=z_min, z_max=z_max,
    )
    stats["n_keypoints_1"] = int(len(pts1))
    stats["n_keypoints_2"] = int(len(pts2))
    return {"P1": P1, "P2": P2, "uv1": uv1k, "uv2": uv2k, "stats": stats}


def match_3d(rgb1, depth1, K1, rgb2, depth2, K2, **kwargs):
    """
    3D correspondences between two RGB-D frames.

    Returns P1, P2 with shape (N, 3). See the module docstring for the
    camera-1 -> camera-2 convention. Extra keyword arguments are forwarded
    to match_3d_report (depth_scale, z_min, z_max, ratio_thresh, features).
    """
    report = match_3d_report(rgb1, depth1, K1, rgb2, depth2, K2, **kwargs)
    return report["P1"], report["P2"]


# Sequence report: adjacent frames vs a longer baseline
def _spread(n, k):
    if n <= 0:
        return []
    k = min(int(k), n)
    idx = np.unique(np.rint(np.linspace(0, n - 1, k)).astype(int))
    return idx.tolist()


def _pair_row(tag, name_a, name_b, rgb1, depth1, K1, rgb2, depth2, K2, cache, **kwargs):
    if rgb1 not in cache:
        cache[rgb1] = extract_sift(rgb1)
    if rgb2 not in cache:
        cache[rgb2] = extract_sift(rgb2)
    report = match_3d_report(
        rgb1, depth1, K1, rgb2, depth2, K2,
        features1=cache[rgb1], features2=cache[rgb2], **kwargs,
    )
    return {
        "gap": tag,
        "frame_a": name_a,
        "frame_b": name_b,
        "stats": report["stats"],
    }


def correspondence_report(images_dir, gaps=(1, 5, 10), n_pairs=6, refdir=None, **match_kwargs):
    """
    Match a spread of frame pairs at each gap, counted in frames of the
    sorted RGB-D sequence (not in the raw frame number).

    With refdir, also match templatergb against a spread of frames. The gap
    recorded for those rows is the frame's index in the sequence.

    Returns a list of {gap, frame_a, frame_b, stats}. Point clouds are not
    kept. Pass depth_scale / z_min / z_max through match_kwargs.
    """
    frames = list_rgbd_frames(images_dir)
    if len(frames) < 2:
        raise FileNotFoundError(
            f"no RGB-D pairs in {images_dir} "
            "(expected somename_NNNN.jpg next to somename_NNNN.mat)"
        )

    cache = {}
    rows = []
    for gap in gaps:
        gap = int(gap)
        n_start = len(frames) - gap
        if n_start <= 0:
            continue
        for s in _spread(n_start, n_pairs):
            _, rgb_a, mat_a, stem_a = frames[s]
            _, rgb_b, mat_b, stem_b = frames[s + gap]
            depth_a, K_a = load_depth_mat(mat_a)
            depth_b, K_b = load_depth_mat(mat_b)
            rows.append(_pair_row(
                gap, stem_a, stem_b,
                rgb_a, depth_a, K_a, rgb_b, depth_b, K_b,
                cache, **match_kwargs,
            ))

    if refdir is not None:
        ref_rgb, ref_mat = find_reference(refdir)
        ref_depth, ref_K = load_depth_mat(ref_mat)
        for s in _spread(len(frames), n_pairs):
            num, rgb, mat, stem = frames[s]
            depth, K = load_depth_mat(mat)
            # Reference is the target: points of the frame land in the reference.
            rows.append(_pair_row(
                int(num if num is not None else s), stem, REF_RGB_STEM,
                rgb, depth, K, ref_rgb, ref_depth, ref_K,
                cache, **match_kwargs,
            ))
    return rows


def summarize_gaps(rows):
    """Median 2D matches, invalid depths and 3D correspondences per gap."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["gap"], []).append(row["stats"])
    summary = {}
    for gap, stats in grouped.items():
        def med(key):
            return float(np.median([s[key] for s in stats]))
        summary[gap] = {
            "n_pairs": len(stats),
            "median_matches_2d": med("n_matches_2d"),
            "median_invalid_depth": med("n_invalid_depth"),
            "median_correspondences": med("n_correspondences"),
        }
    return summary


def format_report(rows):
    """Text table of one correspondence_report, plus a per-gap median line."""
    header = (
        f"{'gap':>5}  {'frame_a':<18} {'frame_b':<18}"
        f" {'kp1':>6} {'kp2':>6} {'match2d':>8} {'bad_depth':>10}"
        f" {'oob':>5} {'valid3d':>8} {'z_med':>8}"
    )
    lines = [header]
    for row in rows:
        s = row["stats"]
        zmed = s["depth_median_1"]
        ztxt = f"{zmed:8.3f}" if zmed is not None else f"{'—':>8}"
        lines.append(
            f"{row['gap']:5}  {row['frame_a']:<18} {row['frame_b']:<18}"
            f" {s['n_keypoints_1']:6d} {s['n_keypoints_2']:6d}"
            f" {s['n_matches_2d']:8d} {s['n_invalid_depth']:10d}"
            f" {s['n_out_of_bounds']:5d} {s['n_correspondences']:8d} {ztxt}"
        )
    lines.append("")
    lines.append("median over pairs at the same gap:")
    for gap, s in summarize_gaps(rows).items():
        lines.append(
            f"  gap {gap}: {s['n_pairs']} pairs, "
            f"2D matches {s['median_matches_2d']:.0f}, "
            f"invalid depth {s['median_invalid_depth']:.0f}, "
            f"3D correspondences {s['median_correspondences']:.0f}"
        )
    return "\n".join(lines)


def _jsonable_rows(rows):
    out = []
    for row in rows:
        stats = {}
        for key, value in row["stats"].items():
            if isinstance(value, (np.floating, float)):
                stats[key] = float(value)
            elif isinstance(value, (np.integer, int)):
                stats[key] = int(value)
            else:
                stats[key] = value
        out.append({
            "gap": row["gap"],
            "frame_a": row["frame_a"],
            "frame_b": row["frame_b"],
            "stats": stats,
        })
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="3D correspondences between RGB-D frames (Part II, matching).",
    )
    parser.add_argument(
        "images_dir", nargs="?",
        help="directory of somename_NNNN.jpg + somename_NNNN.mat",
    )
    parser.add_argument("--ref", default=None, help="reference dir (templatergb, templatedepth)")
    parser.add_argument("--gaps", default="1,5,10", help="frame gaps, comma separated")
    parser.add_argument("--n-pairs", type=int, default=6, help="pairs sampled per gap")
    parser.add_argument(
        "--depth-scale", type=float, default=1.0,
        help="multiply raw depth by this (0.001 when the file is millimetres)",
    )
    parser.add_argument("--z-min", type=float, default=0.0, help="drop depths at or below this, after scaling")
    parser.add_argument("--z-max", type=float, default=None, help="drop depths above this, after scaling")
    parser.add_argument("--out", default=None, help="write the counts as JSON")
    args = parser.parse_args(argv)

    if not args.images_dir:
        parser.print_help()
        return 0

    gaps = tuple(int(g) for g in args.gaps.split(",") if g.strip())
    try:
        rows = correspondence_report(
            args.images_dir, gaps=gaps, n_pairs=args.n_pairs, refdir=args.ref,
            depth_scale=args.depth_scale, z_min=args.z_min, z_max=args.z_max,
        )
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(format_report(rows))
    if args.out:
        payload = {"rows": _jsonable_rows(rows), "summary": {}}
        for gap, summary in summarize_gaps(rows).items():
            payload["summary"][str(gap)] = summary
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
