"""Private Part II diagnostics. Run with the three main2 paths, or use 'matches --help'."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import main2
from matching3d import (
    REF_RGB_STEM,
    find_reference,
    list_rgbd_frames,
    load_depth_mat,
    match_sift_features,
    rootsift,
    sample_depth,
)


class Report:
    def __init__(self, output):
        self.output = Path(output)
        self.started = time.perf_counter()
        self.frames = []

    def start(self, scale, zmed, v_fuse, v_icp, method):
        self.summary = {
            "params": main2.PARAMS,
            "icp_method": method,
            "depth_scale": scale,
            "median_depth": zmed,
            "voxel_fuse": v_fuse,
            "voxel_icp": v_icp,
        }

    def begin(self, stem, num):
        self.t0 = time.perf_counter()
        self.frame = {"frame": stem, "num": num}
        self.frames.append(self.frame)

    def before_icp(self, rms):
        self.detail = {"feat_rms_before": rms, "icp_accepted": False}

    def after_icp(self, src, target, R, T, gate, iterations, rms, support, accepted):
        points, normals, tree = target
        moved = np.asarray(src, np.float64) @ R.T + T.ravel()
        d, idx = tree.query(moved, distance_upper_bound=gate)
        ok = np.isfinite(d)
        residual = np.einsum("ij,ij->i", normals[idx[ok]], moved[ok] - points[idx[ok]])
        self.detail.update(
            icp_rms=float(np.sqrt(np.mean(residual**2))) if ok.any() else np.inf,
            icp_iters=iterations,
            feat_rms_after=rms,
            icp_support=support,
            icp_accepted=bool(accepted),
        )

    def rejected_direct(self, overlap):
        self.frame["direct_overlap"] = overlap

    def registered(self, method, anchor, est, overlap):
        self.frame.update(
            status=method,
            anchor=anchor,
            inliers=est["n_inliers"],
            ransac_rms=est["rms"],
            ransac_thr=est["thr"],
            n_3d=est["n_3d"],
            icp_overlap=overlap,
            time_s=time.perf_counter() - self.t0,
            **self.detail,
        )
        rec = self.frame
        icp_method = self.summary["icp_method"]
        after = rec.get("feat_rms_after", np.nan)
        if icp_method == "none":
            icp_word = "off"
        elif rec["icp_accepted"]:
            icp_word = "kept"
        else:
            icp_word = "rejected"
        print(
            f"  {rec['frame']}: {method:<11} anchor {rec['anchor']:<16} inl {est['n_inliers']:4d}"
            f"  feat {1000 * rec['feat_rms_before']:6.1f}->{1000 * after:6.1f} mm"
            f"  overlap {rec['icp_overlap']:.2f}  icp {icp_word}"
            f"  {rec['time_s']:.1f}s",
            flush=True,
        )

    # ---- failed frames: copy the nearest successful pose -------------------------

    def failed(self, reason):
        self.frame.update(status="failed", reason=reason, time_s=time.perf_counter() - self.t0)
        if reason == "no estimate":
            self.frame["inliers"] = 0

    def copied(self, i, donor):
        self.frames[i]["pose_from"] = "copied " + self.frames[donor]["frame"]

    def finish(self, fusion, size, voxel):
        counts = {
            key: sum(r["status"] == key for r in self.frames)
            for key in ("direct", "sequential", "failed")
        }
        self.summary.update(
            voxel_used=voxel,
            points_in=fusion.points_in,
            points_out=size,
            per_frame_fusion=fusion.per_frame,
            counts=counts,
            frames=self.frames,
            time_s=time.perf_counter() - self.started,
        )
        print(f"{size:,} points, voxel {voxel * 1000:.2f} mm, {counts}")
        (self.output / "main2_log.json").write_text(
            json.dumps(self.summary, indent=1, default=lambda v: v.item()) + "\n", encoding="utf8"
        )


def valid_depth_mask(z, z_min=0.0, z_max=None):
    """Finite depths strictly above z_min, and at most z_max when that is set."""
    z = np.asarray(z, dtype=np.float64)
    ok = np.isfinite(z) & (z > z_min)
    if z_max is not None:
        ok &= z <= z_max
    return ok


def match_stats(features1, features2, depth1, depth2, depth_scale=1.0, z_min=0.0, z_max=None):
    uv1, uv2 = match_sift_features(*features1, *features2)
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
        "n_matches_2d": len(uv1),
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

    stats.update(n_keypoints_1=len(features1[0]), n_keypoints_2=len(features2[0]))
    return stats


def extract_sift(rgb):
    """
    SIFT keypoints and RootSIFT descriptors.

    Returns pts (N, 2) float64 as (u, v) and des (N, 128) float32.
    """
    im = main2.read_rgb(str(rgb))
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(im, None)
    if des is None or len(kp) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    pts = np.array([k.pt for k in kp], dtype=np.float64)
    return pts, rootsift(des)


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
    stats = match_stats(cache[rgb1], cache[rgb2], depth1, depth2, **kwargs)
    return {
        "gap": tag,
        "frame_a": name_a,
        "frame_b": name_b,
        "stats": stats,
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
            f"no RGB-D pairs in {images_dir} (expected somename_NNNN.jpg next to somename_NNNN.mat)"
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
            rows.append(
                _pair_row(
                    gap,
                    stem_a,
                    stem_b,
                    rgb_a,
                    depth_a,
                    K_a,
                    rgb_b,
                    depth_b,
                    K_b,
                    cache,
                    **match_kwargs,
                )
            )

    if refdir is not None:
        ref_rgb, ref_mat = find_reference(refdir)
        ref_depth, ref_K = load_depth_mat(ref_mat)
        for s in _spread(len(frames), n_pairs):
            num, rgb, mat, stem = frames[s]
            depth, K = load_depth_mat(mat)
            # Reference is the target: points of the frame land in the reference.
            rows.append(
                _pair_row(
                    int(num if num is not None else s),
                    stem,
                    REF_RGB_STEM,
                    rgb,
                    depth,
                    K,
                    ref_rgb,
                    ref_depth,
                    ref_K,
                    cache,
                    **match_kwargs,
                )
            )
    return rows


def summarize_gaps(rows):
    """Median 2D matches, invalid depths and 3D correspondences per gap."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["gap"], []).append(row["stats"])
    summary = {}
    for gap, stats in grouped.items():

        def med(key, stats=stats):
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
        out.append(
            {
                "gap": row["gap"],
                "frame_a": row["frame_a"],
                "frame_b": row["frame_b"],
                "stats": stats,
            }
        )
    return out


def matches(argv=None):
    parser = argparse.ArgumentParser(
        description="3D correspondences between RGB-D frames (Part II, matching).",
    )
    parser.add_argument(
        "images_dir",
        nargs="?",
        help="directory of somename_NNNN.jpg + somename_NNNN.mat",
    )
    parser.add_argument("--ref", default=None, help="reference dir (templatergb, templatedepth)")
    parser.add_argument("--gaps", default="1,5,10", help="frame gaps, comma separated")
    parser.add_argument("--n-pairs", type=int, default=6, help="pairs sampled per gap")
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=1.0,
        help="multiply raw depth by this (0.001 when the file is millimetres)",
    )
    parser.add_argument(
        "--z-min", type=float, default=0.0, help="drop depths at or below this, after scaling"
    )
    parser.add_argument(
        "--z-max", type=float, default=None, help="drop depths above this, after scaling"
    )
    parser.add_argument("--out", default=None, help="write the counts as JSON")
    args = parser.parse_args(argv)

    if not args.images_dir:
        parser.print_help()
        return 0

    gaps = tuple(int(g) for g in args.gaps.split(",") if g.strip())
    try:
        rows = correspondence_report(
            args.images_dir,
            gaps=gaps,
            n_pairs=args.n_pairs,
            refdir=args.ref,
            depth_scale=args.depth_scale,
            z_min=args.z_min,
            z_max=args.z_max,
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


def main(argv):
    if argv[:1] == ["matches"]:
        return matches(argv[1:])
    parser = argparse.ArgumentParser(description="Run Part II and write main2_log.json")
    parser.add_argument("reference")
    parser.add_argument("images")
    parser.add_argument("output")
    parser.add_argument("--icp", choices=("point_to_plane", "point_to_point", "none"))
    parser.add_argument("--max-depth-m", type=float)
    parser.add_argument("--saturation-raw", type=float)
    args = parser.parse_args(argv)
    main2.run(
        args.reference,
        args.images,
        args.output,
        report=Report(args.output),
        icp_method=args.icp,
        z_max=args.max_depth_m,
        saturation=args.saturation_raw,
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
