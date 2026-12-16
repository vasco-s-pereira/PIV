#!/usr/bin/env python3
"""
check_part2.py — quality checks of a Part II run (Appendix A of the brief).

    python tools/check_part2.py REFDIR IMAGES_DIR OUTPUT_DIR [--gt GT_DIR] [--figs FIG_DIR]

Runs after main2.py, reads only its outputs and the input data, and reports:

  rules        every frame has transform_NNNN.mat with R (3,3) and T (3,1);
               pointcloud.mat has xyz (M,3) and rgb (M,3) uint8; the PLY
               matches; M under 5 million
  rotation     ||R^T R - I|| and det(R) of every output (must be exactly +1)
  inlier       RMS of the 3D feature correspondences between neighbouring
  residual     frames after applying the OUTPUT transforms (not the ones
               RANSAC found) — a wrong (R, T) shows up as a large residual
  cloud to     median nearest-neighbour distance from each frame (moved by
  cloud        its output transform) to the previous frame and to the
               reference cloud, with the overlap fraction
  cycle        loops i -> j -> k -> i of INDEPENDENT pairwise estimates
               (RANSAC + ICP on each pair); residual rotation / translation
  chain vs     the output's relative pose i -> j versus a direct pairwise
  direct       estimate for frames far apart: drift shows up here
  thickness    RANSAC plane fit on the largest flat region of the fused cloud;
               spread of the residuals, compared with a single frame, and the
               offset of each frame along the plane normal
  coverage     frames contributing to the fused cloud; points before / after
  ground truth (synthetic data, --gt) rotation and translation error per frame

With --figs it also writes the fused cloud rendered from three viewpoints,
in colour and coloured by frame, plus a plot of the per-frame metrics.
Results are printed and saved as OUTPUT_DIR/checks.json.
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "PART2", "CODE"))

import icp as icpm            # noqa: E402
import main2                  # noqa: E402
import matching3d as m3d      # noqa: E402
import pointcloud as pc       # noqa: E402


# ------------------------------------------------------------------------------
def read_ply_xyz(path):
    """xyz of a PLY written by pointcloud.write_ply (binary, float xyz + uchar rgb)."""
    with open(path, "rb") as f:
        n = None
        for line in iter(f.readline, b""):
            line = line.decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        rec = np.frombuffer(f.read(), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                             ("r", "u1"), ("g", "u1"), ("b", "u1")], count=n)
    return np.column_stack((rec["x"], rec["y"], rec["z"])).astype(np.float64)


def load_outputs(out_dir, frames):
    poses, problems = [], []
    for i, f in enumerate(frames):
        num = main2.frame_number_str(f[3], i + 1)
        path = os.path.join(out_dir, f"transform_{num}.mat")
        if not os.path.isfile(path):
            problems.append(f"missing {os.path.basename(path)}")
            poses.append(None)
            continue
        d = sio.loadmat(path)
        R, T = np.asarray(d.get("R")), np.asarray(d.get("T"))
        if R.shape != (3, 3) or T.shape != (3, 1):
            problems.append(f"{os.path.basename(path)}: R {R.shape}, T {T.shape}")
        poses.append((R.astype(np.float64), T.astype(np.float64).reshape(3, 1)))
    return poses, problems


def rel_pose(pa, pb):
    """Transform frame a -> frame b from the two absolute (frame -> ref) poses."""
    return icpm.compose(*icpm.invert(*pb), *pa)


def pose_err(pa, pb):
    return icpm.rotation_angle_deg(pa[0] @ pb[0].T), float(np.linalg.norm(pa[1] - pb[1]))


def plane_ransac(xyz, thr, iters=500, seed=0):
    """Largest plane: (normal, d) with n.x + d = 0, fitted by our own RANSAC + SVD."""
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        s = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ s[0]
        cnt = int((np.abs(xyz @ n + d) < thr).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    n, d = best
    inl = np.abs(xyz @ n + d) < thr
    c = xyz[inl].mean(axis=0)
    _, _, Vt = np.linalg.svd(xyz[inl] - c, full_matrices=False)
    n = Vt[2]
    return n, -n @ c


# ------------------------------------------------------------------------------
# Rendering (numpy z-buffer splatting) for the figures
# ------------------------------------------------------------------------------
def look_at(C, target):
    z = target - C
    z /= np.linalg.norm(z)
    up = np.array([0.0, -1.0, 0.0])
    if abs(z @ up) > 0.99:
        up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)          # camera -> world


def render(xyz, colors, R_wc, C, size=(800, 600), f=None, point=2):
    W, H = size
    f = f or 0.9 * W
    pc_ = (xyz - C) @ R_wc                       # world -> camera
    z = pc_[:, 2]
    ok = z > 1e-3
    u = (f * pc_[ok, 0] / z[ok] + W / 2).astype(np.int64)
    v = (f * pc_[ok, 1] / z[ok] + H / 2).astype(np.int64)
    col = colors[ok]
    zz = z[ok]
    img = np.full((H, W, 3), 255, np.uint8)
    order = np.argsort(-zz)                      # far first, near last (painter)
    for du in range(point):
        for dv in range(point):
            uu, vv = u[order] + du, v[order] + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[m], uu[m]] = col[order][m]
    return img


def views(xyz):
    c = np.median(xyz, axis=0)
    span = np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0)
    r = float(np.linalg.norm(span))
    return {
        "reference": (np.eye(3), np.zeros(3)),
        "above": (look_at(c + np.array([0, -1.2 * r, -0.2 * r]), c), c + np.array([0, -1.2 * r, -0.2 * r])),
        "side": (look_at(c + np.array([-0.9 * r, -0.4 * r, -0.6 * r]), c), c + np.array([-0.9 * r, -0.4 * r, -0.6 * r])),
    }


# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refdir")
    ap.add_argument("images_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--gt", default=None)
    ap.add_argument("--figs", default=None)
    ap.add_argument("--gaps", default="3,6", help="cycle gaps g: loops i, i+g, i+2g")
    ap.add_argument("--far", default="10,20", help="frame gaps for chain vs direct")
    args = ap.parse_args()

    frames = m3d.list_rgbd_frames(args.images_dir)
    n = len(frames)
    names = [f[3] for f in frames]
    report = {"n_frames": n}
    poses, problems = load_outputs(args.out_dir, frames)

    # ---------------- rules: outputs and formats --------------------------------
    pcm = sio.loadmat(os.path.join(args.out_dir, "pointcloud.mat"))
    xyz, rgb = np.asarray(pcm["xyz"]), np.asarray(pcm["rgb"])
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        problems.append(f"xyz shape {xyz.shape}")
    if rgb.shape != xyz.shape or rgb.dtype != np.uint8:
        problems.append(f"rgb shape {rgb.shape} dtype {rgb.dtype}")
    if len(xyz) > 5_000_000:
        problems.append(f"{len(xyz):,} points (> 5M)")
    ply = os.path.join(args.out_dir, "pointcloud.ply")
    if os.path.isfile(ply):
        pxyz = read_ply_xyz(ply)
        if len(pxyz) != len(xyz) or np.abs(pxyz - xyz).max() > 1e-3:
            problems.append("pointcloud.ply differs from pointcloud.mat")
    report["rules_problems"] = problems
    print(f"[rules] {n} frames, {len(xyz):,} fused points — "
          + ("OK" if not problems else "PROBLEMS: " + "; ".join(problems)))

    # ---------------- rotation validity -------------------------------------------
    orth = max(float(np.linalg.norm(p[0].T @ p[0] - np.eye(3))) for p in poses if p is not None)
    dets = [float(np.linalg.det(p[0])) for p in poses if p is not None]
    report["rotation"] = {"max_orth_err": orth, "det_min": min(dets), "det_max": max(dets)}
    print(f"[rotation] max ||R^T R - I|| = {orth:.1e}, det in [{min(dets):.6f}, {max(dets):.6f}]")

    # ---------------- load frames once (depth, features, ICP clouds) ------------------
    ref_rgb_path, ref_mat = m3d.find_reference(args.refdir)
    raw, K_ref = m3d.load_depth_mat(ref_mat)
    scale = pc.guess_depth_scale(raw)
    ref_rgb, z_ref, K_ref = main2.load_rgbd(ref_rgb_path, ref_mat, scale, K_ref)
    zmed = float(np.nanmedian(z_ref))
    vox = main2.PARAMS["icp_voxel_px"] * zmed / K_ref[0, 0]
    gate = 0.05 * zmed
    data = []
    for (_, rp, mp, stem) in frames:
        rgb_i, z_i, K_i = main2.load_rgbd(rp, mp, scale, K_ref)
        full, src = main2.icp_clouds(z_i, K_i, vox, 15000)
        data.append({"z": z_i, "K": K_i, "feat": main2.sift_features(rgb_i), "full": full, "src": src,
                     "size": (z_i.shape[1], z_i.shape[0])})
    ref_full, _ = main2.icp_clouds(z_ref, K_ref, vox, 15000)
    ref_tree = cKDTree(ref_full[0])

    def pair_estimate(a, b):
        """Independent estimate a -> b: RANSAC on features, then ICP (point-to-plane)."""
        da, db = data[a], data[b]
        e = main2.estimate_pair(da["feat"], da["z"], da["K"], db["feat"], db["z"], db["K"], da["size"])
        if e is None:
            return None
        R, T, *_ = icpm.icp(da["src"][0], db["full"][0], e["R"], e["T"], dst_normals=db["full"][1],
                            src_normals=da["src"][1], max_dist=0.03 * zmed, min_dist=vox,
                            feat_src=e["P1"], feat_dst=e["P2"])
        return (R, T)

    # ---------------- per-frame: inlier residual and cloud-to-cloud --------------------
    per = []
    for i in range(n):
        row = {"frame": names[i]}
        if poses[i] is None:
            per.append(row)
            continue
        Ri, Ti = poses[i]
        moved = pc.transform(data[i]["src"][0], Ri, Ti)
        d_ref, _ = ref_tree.query(moved, distance_upper_bound=gate)
        okr = np.isfinite(d_ref)
        row["c2c_ref_median"] = float(np.median(d_ref[okr])) if okr.mean() > 0.05 else None
        row["overlap_ref"] = float(okr.mean())
        if i > 0 and poses[i - 1] is not None:
            prev = pc.transform(data[i - 1]["full"][0], *poses[i - 1])
            d_prev, _ = cKDTree(prev).query(moved, distance_upper_bound=gate)
            okp = np.isfinite(d_prev)
            row["c2c_prev_median"] = float(np.median(d_prev[okp])) if okp.any() else None
            row["overlap_prev"] = float(okp.mean())
            P1, P2, _ = m3d.match_3d(data[i]["feat"], data[i]["z"], data[i]["K"],
                                     data[i - 1]["feat"], data[i - 1]["z"], data[i - 1]["K"])
            if len(P1) >= 3:
                Rr, Tr = rel_pose(poses[i], poses[i - 1])
                res = np.linalg.norm(P1 @ Rr.T + Tr.ravel() - P2, axis=1)
                inl = res < gate
                row["inlier_rms_prev"] = float(np.sqrt(np.mean(res[inl] ** 2))) if inl.any() else None
                row["inlier_frac_prev"] = float(inl.mean())
        per.append(row)

    def stat(key):
        v = np.array([r[key] for r in per if r.get(key) is not None], float)
        return (float(np.median(v)), float(v.max())) if v.size else (None, None)

    for key, label in (("inlier_rms_prev", "inlier residual (neighbours)"),
                       ("c2c_prev_median", "cloud-to-cloud vs previous"),
                       ("c2c_ref_median", "cloud-to-cloud vs reference")):
        med, mx = stat(key)
        report[key] = {"median": med, "max": mx}
        if med is not None:
            print(f"[{label}] median {1000 * med:.1f} mm, worst frame {1000 * mx:.1f} mm")
    fr = [r["inlier_frac_prev"] for r in per if r.get("inlier_frac_prev") is not None]
    if fr:
        print(f"[inlier fraction (neighbours, gate {100 * gate:.0f} cm)] median {np.median(fr):.0%}, worst {min(fr):.0%}")

    # ---------------- cycle consistency and chain vs direct ------------------------------
    cyc = []
    for g in [int(x) for x in args.gaps.split(",")]:
        for i in range(0, n - 2 * g, max(1, g)):
            j, k = i + g, i + 2 * g
            a, b, c = pair_estimate(i, j), pair_estimate(j, k), pair_estimate(k, i)
            if a is None or b is None or c is None:
                cyc.append({"loop": [names[i], names[j], names[k]], "status": "pair failed"})
                continue
            Rl, Tl = icpm.compose(*c, *icpm.compose(*b, *a))
            cyc.append({"loop": [names[i], names[j], names[k]], "gap": g,
                        "rot_deg": icpm.rotation_angle_deg(Rl), "trans_m": float(np.linalg.norm(Tl))})
    ok = [c for c in cyc if "rot_deg" in c]
    report["cycle"] = cyc
    if ok:
        r = np.array([c["rot_deg"] for c in ok])
        t = np.array([c["trans_m"] for c in ok])
        print(f"[cycle i->j->k->i] {len(ok)} loops ({len(cyc) - len(ok)} with a failed pair): "
              f"rotation median {np.median(r):.3f}° max {r.max():.3f}°, translation median {1000 * np.median(t):.1f} mm "
              f"max {1000 * t.max():.1f} mm")
    cvd = []
    for g in [int(x) for x in args.far.split(",")]:
        for i in range(0, n - g, max(1, g // 2)):
            j = i + g
            d = pair_estimate(i, j)
            if d is None or poses[i] is None or poses[j] is None:
                continue
            e = pose_err(rel_pose(poses[i], poses[j]), d)
            cvd.append({"pair": [names[i], names[j]], "gap": g, "rot_deg": e[0], "trans_m": e[1]})
    report["chain_vs_direct"] = cvd
    if cvd:
        r = np.array([c["rot_deg"] for c in cvd])
        t = np.array([c["trans_m"] for c in cvd])
        print(f"[chain vs direct, gaps {args.far}] {len(cvd)} pairs: rotation median {np.median(r):.3f}° max {r.max():.3f}°,"
              f" translation median {1000 * np.median(t):.1f} mm max {1000 * t.max():.1f} mm")

    # ---------------- surface thickness ---------------------------------------------------
    sub = xyz[np.random.default_rng(0).choice(len(xyz), min(len(xyz), 300000), replace=False)]
    band = 0.03 * zmed
    nrm, d0 = plane_ransac(sub, band)
    res_f = sub @ nrm + d0
    res_f = res_f[np.abs(res_f) < band]
    ref_xyz = ref_full[0]
    res_r = ref_xyz @ nrm + d0
    res_r = res_r[np.abs(res_r) < band]
    offsets = []
    for i in range(n):
        if poses[i] is None:
            continue
        m = pc.transform(data[i]["full"][0], *poses[i])
        r_i = m @ nrm + d0
        r_i = r_i[np.abs(r_i) < band]
        if len(r_i) > 200:
            offsets.append((names[i], float(np.median(r_i)), float(np.std(r_i))))
    th = {"plane_normal": nrm.tolist(), "fused_std": float(np.std(res_f)),
          "fused_p5_p95": float(np.percentile(res_f, 95) - np.percentile(res_f, 5)),
          "ref_frame_std": float(np.std(res_r)) if len(res_r) else None,
          "frame_offsets": offsets}
    report["thickness"] = th
    offs = np.array([o[1] for o in offsets])
    print(f"[surface thickness, largest plane] fused std {1000 * th['fused_std']:.1f} mm "
          f"(5-95%: {1000 * th['fused_p5_p95']:.1f} mm) vs single voxelised frame {1000 * (th['ref_frame_std'] or np.nan):.1f} mm; "
          f"per-frame offset along the normal: spread {1000 * (offs.max() - offs.min()):.1f} mm over {len(offs)} frames")

    # ---------------- coverage --------------------------------------------------------------
    log_path = os.path.join(args.out_dir, "main2_log.json")
    if os.path.isfile(log_path):
        lg = json.load(open(log_path))
        pf = lg["per_frame_fusion"]
        contrib = sum(1 for k, v in pf.items() if k != "template" and v[1] > 0)
        failed = [r["frame"] for r in lg["frames"] if r["status"] == "failed"]
        report["coverage"] = {"frames_contributing": contrib, "frames": n, "failed": failed,
                              "points_in": lg["points_in"], "points_out": lg["points_out"],
                              "voxel_m": lg["voxel_used"]}
        print(f"[coverage] {contrib}/{n} frames contribute, failed: {failed or 'none'}; "
              f"{lg['points_in']:,} points -> {lg['points_out']:,} after the {1000 * lg['voxel_used']:.1f} mm voxel grid")

    # ---------------- ground truth -------------------------------------------------------------
    if args.gt:
        errs = []
        for i, f in enumerate(frames):
            num = main2.frame_number_str(f[3], i + 1)
            g = sio.loadmat(os.path.join(args.gt, f"transform_{num}.mat"))
            e = pose_err(poses[i], (g["R"], g["T"]))
            errs.append(e)
            per[i]["gt_rot_deg"], per[i]["gt_trans_m"] = e
        r = np.array([e[0] for e in errs])
        t = np.array([e[1] for e in errs])
        report["ground_truth"] = {"rot_median": float(np.median(r)), "rot_max": float(r.max()),
                                  "trans_median": float(np.median(t)), "trans_max": float(t.max())}
        print(f"[ground truth] rotation error median {np.median(r):.3f}° max {r.max():.3f}°; "
              f"translation error median {100 * np.median(t):.2f} cm max {100 * t.max():.2f} cm "
              f"({100 * t.max() / zmed:.2f}% of the median depth)")

    report["per_frame"] = per
    with open(os.path.join(args.out_dir, "checks.json"), "w") as fjs:
        json.dump(report, fjs, indent=1)

    # ---------------- figures --------------------------------------------------------------------
    if args.figs:
        import cv2
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(args.figs, exist_ok=True)
        cmap = plt.get_cmap("turbo")
        fx, fc = [], []
        for i in range(n):
            if poses[i] is None:
                continue
            m = pc.transform(data[i]["full"][0], *poses[i])
            fx.append(m)
            fc.append(np.tile((np.array(cmap(i / max(n - 1, 1))[:3]) * 255).astype(np.uint8), (len(m), 1)))
        fx, fc = np.vstack(fx), np.vstack(fc)
        for name, (Rv, Cv) in views(xyz).items():
            a = render(xyz, rgb, Rv, Cv)
            b = render(fx, fc, Rv, Cv)
            cv2.imwrite(os.path.join(args.figs, f"cloud_{name}.png"),
                        cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_RGB2BGR))
        fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        x = np.arange(n)
        ax[0].plot(x, [1000 * (r.get("inlier_rms_prev") or np.nan) for r in per], label="inlier RMS vs previous")
        ax[0].plot(x, [1000 * (r.get("c2c_prev_median") or np.nan) for r in per], label="cloud-to-cloud vs previous")
        ax[0].plot(x, [1000 * (r.get("c2c_ref_median") or np.nan) for r in per], label="cloud-to-cloud vs reference")
        ax[0].set_ylabel("mm")
        ax[0].legend(fontsize=8)
        ax[1].plot(x, [r.get("overlap_ref", np.nan) for r in per], label="overlap with reference")
        ax[1].plot(x, [r.get("overlap_prev", np.nan) for r in per], label="overlap with previous")
        ax[1].set_ylabel("fraction")
        ax[1].legend(fontsize=8)
        if args.gt:
            ax[2].plot(x, [100 * r["gt_trans_m"] for r in per], label="translation error (cm)")
            ax[2].plot(x, [r["gt_rot_deg"] for r in per], label="rotation error (deg)")
            ax[2].legend(fontsize=8)
        else:
            ax[2].plot([o[1] * 1000 for o in offsets], label="offset along plane normal (mm)")
            ax[2].legend(fontsize=8)
        ax[2].set_xlabel("frame index")
        fig.tight_layout()
        fig.savefig(os.path.join(args.figs, "per_frame.png"), dpi=110)
        print(f"figures in {args.figs}")


if __name__ == "__main__":
    main()
