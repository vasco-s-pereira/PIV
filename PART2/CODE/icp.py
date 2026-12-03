"""
icp.py — Iterative Closest Point refinement of a rigid transform (Part II).

The RANSAC estimate from the SIFT correspondences is a good starting point,
but it only uses a few hundred points. ICP refines it on the dense clouds:

    repeat
        1. move the source cloud with the current (R, T)
        2. pair every moved point with its nearest target point (k-d tree)
        3. throw away pairs that are too far apart (they are not the same
           surface: occlusions, parts seen by only one frame)
        4. solve for the small rigid motion that best explains the pairs
        5. compose it with (R, T)
    until the motion is negligible

Two error metrics are implemented:

  point_to_point   minimise ||R p + T - q||^2 — closed form, with the same
                   SVD Procrustes as RANSAC (registration.procrustes).
  point_to_plane   minimise (n_q . (R p + T - q))^2 — only the distance along
                   the target normal counts, so points may slide along the
                   surface. Converges in far fewer iterations on real scenes.
                   Solved by linearising the rotation (small angle) and a
                   6x6 least-squares system, then using the exact rotation.

Optional feature terms: the RANSAC inlier correspondences can be added as
point-to-point residuals. On a flat wall the dense term cannot see a slide
along the wall (every position fits the plane equally well); the matched
features can. Both terms have the same units and similar noise (depth noise),
so they are added with weight 1.

Convention (same as registration.py and main2.py):
    X_target = R @ X_source + T        T shaped (3, 1), metres

Allowed tools only: numpy, scipy.spatial.cKDTree for the nearest neighbours.
"""

import numpy as np
from scipy.spatial import cKDTree

from registration import procrustes


# ------------------------------------------------------------------------------
# Small rotation helpers
# ------------------------------------------------------------------------------
def rodrigues(w):
    """Rotation matrix of the axis-angle vector w (radians), exact formula."""
    w = np.asarray(w, np.float64).reshape(3)
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * (Kx @ Kx)


def rotation_log(R):
    """Axis-angle vector w of a rotation matrix (inverse of rodrigues)."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(c)
    if theta < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - theta < 1e-6:                     # 180 degrees: axis from R + I
        k = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        k *= np.sign(np.where(np.abs(v) > 1e-12, v, 1.0))
        return theta * k / max(np.linalg.norm(k), 1e-12)
    return theta * v / (2.0 * np.sin(theta))


def interpolate_pose(pa, pb, t):
    """Pose a fraction t of the way from pa to pb (rotation along the geodesic)."""
    Ra, Ta = pa
    Rb, Tb = pb
    R = Ra @ rodrigues(t * rotation_log(Ra.T @ Rb))
    T = (1.0 - t) * np.asarray(Ta).reshape(3, 1) + t * np.asarray(Tb).reshape(3, 1)
    return R, T


def rotation_angle_deg(R):
    """Angle of a rotation matrix, in degrees."""
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def project_to_rotation(R):
    """Closest proper rotation (removes round-off drift after many products)."""
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def compose(R_a, T_a, R_b, T_b):
    """(R_a, T_a) after (R_b, T_b):  X -> R_a (R_b X + T_b) + T_a."""
    R = R_a @ R_b
    T = R_a @ np.asarray(T_b).reshape(3, 1) + np.asarray(T_a).reshape(3, 1)
    return R, T


def invert(R, T):
    """Inverse rigid transform."""
    return R.T, -R.T @ np.asarray(T).reshape(3, 1)


# ------------------------------------------------------------------------------
# ICP
# ------------------------------------------------------------------------------
def _robust_sigma(r):
    """Standard deviation estimate that ignores outliers (1.4826 x MAD)."""
    r = np.asarray(r)
    if r.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(r - np.median(r))))


def icp(src, dst, R0, T0, *, dst_tree=None, dst_normals=None, src_normals=None,
        method="point_to_plane", max_iter=40, max_dist=0.10, min_dist=0.01,
        normal_angle_deg=60.0, tol_rot_deg=1e-3, tol_trans=1e-4,
        feat_src=None, feat_dst=None, feat_weight=1.0, huber_k=1.5):
    """
    Refine (R0, T0) so that  R @ src + T  lies on dst.

    Parameters
    ----------
    src, dst        (N, 3) and (M, 3) clouds in metres (source frame / target frame).
    R0, T0          initial transform source -> target, (3, 3) and (3, 1).
    dst_tree        cKDTree of dst (built here if not given; pass it to reuse).
    dst_normals     (M, 3) unit normals of dst, needed for point_to_plane.
    src_normals     (N, 3) unit normals of src, optional; when both are given
                    pairs whose normals differ by more than normal_angle_deg
                    are rejected (front and back of a thin wall, edges).
    method          "point_to_plane" or "point_to_point".
    max_dist        initial pair-rejection distance (metres). It then adapts
                    each iteration to 3 x (robust spread of the distances),
                    never below min_dist and never above max_dist.
    feat_src/dst    optional (F, 3) matched feature points (source / target
                    frame) added as point-to-point residuals.

    Returns
    -------
    R, T, info      info has: iterations, converged, n_pairs, overlap
                    (fraction of source points that found a partner within
                    the final gate), rms (point-to-plane or point distance
                    over the final pairs), rms_point (plain distance),
                    gate (final rejection distance), feat_rms, cond
                    (condition number of the normal equations, large means
                    a direction is unconstrained — e.g. sliding on a plane).
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if method not in ("point_to_plane", "point_to_point"):
        raise ValueError(f"unknown ICP method {method!r}")
    if method == "point_to_plane" and dst_normals is None:
        raise ValueError("point_to_plane needs dst_normals")
    if dst_tree is None:
        dst_tree = cKDTree(dst)
    R = np.asarray(R0, np.float64).copy()
    T = np.asarray(T0, np.float64).reshape(3, 1).copy()
    use_feat = feat_src is not None and feat_dst is not None and len(feat_src) >= 3
    if use_feat:
        fs = np.asarray(feat_src, np.float64)
        fd = np.asarray(feat_dst, np.float64)
    cos_max = np.cos(np.radians(normal_angle_deg))

    gate = float(max_dist)
    converged = False
    cond = np.nan
    it = 0
    for it in range(1, max_iter + 1):
        moved = src @ R.T + T.ravel()
        d, idx = dst_tree.query(moved, k=1, distance_upper_bound=gate)
        ok = np.isfinite(d)
        if src_normals is not None and dst_normals is not None:
            ns = np.asarray(src_normals)[ok] @ R.T
            cosang = np.abs(np.einsum("ij,ij->i", ns, dst_normals[idx[ok]]))
            sub = np.where(ok)[0]
            ok[sub[cosang < cos_max]] = False
        if ok.sum() < 10:
            break
        p = moved[ok]
        q = dst[idx[ok]]

        if method == "point_to_point":
            P_all, Q_all = p, q
            if use_feat:
                P_all = np.vstack((p, fs @ R.T + T.ravel()))
                Q_all = np.vstack((q, fd))
            try:
                dR, dT = procrustes(P_all, Q_all)
            except ValueError:
                break
            dT = dT.ravel()
        else:
            n = dst_normals[idx[ok]]
            r = np.einsum("ij,ij->i", n, p - q)                    # signed distance to plane
            J = np.hstack((np.cross(p, n), n))                      # d r / d [w, t]
            s = max(_robust_sigma(r), 1e-6)
            a = np.abs(r) / (huber_k * s)
            w = np.where(a <= 1.0, 1.0, 1.0 / np.maximum(a, 1e-12))  # Huber weights
            A = (J * w[:, None]).T @ J
            b = -(J * w[:, None]).T @ r
            if use_feat:
                pf = fs @ R.T + T.ravel()
                rf = pf - fd                                        # (F, 3)
                sf = max(_robust_sigma(np.linalg.norm(rf, axis=1)), 1e-6)
                af = np.linalg.norm(rf, axis=1) / (huber_k * max(sf, s))
                wf = feat_weight * np.where(af <= 1.0, 1.0, 1.0 / np.maximum(af, 1e-12))
                for c in range(3):
                    # residual component c: pf_c + (w x pf)_c + t_c - fd_c
                    e = np.zeros(3)
                    e[c] = 1.0
                    Jw = np.cross(pf, e)                            # d (w x p)_c / d w = p x e_c
                    Jc = np.hstack((Jw, np.tile(e, (len(pf), 1))))
                    A += (Jc * wf[:, None]).T @ Jc
                    b += -(Jc * wf[:, None]).T @ rf[:, c]
            try:
                ev = np.linalg.eigvalsh(A)
                cond = float(ev[-1] / max(ev[0], 1e-300))
                x = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(6), b)
            except np.linalg.LinAlgError:
                break
            dR = rodrigues(x[:3])
            dT = x[3:]

        R = dR @ R
        T = (dR @ T).reshape(3, 1) + np.asarray(dT).reshape(3, 1)
        # adapt the gate to the current spread of distances
        dist_ok = d[ok]
        gate = float(np.clip(3.0 * (np.median(dist_ok) + _robust_sigma(dist_ok)), min_dist, max_dist))
        if rotation_angle_deg(dR) < tol_rot_deg and np.linalg.norm(dT) < tol_trans:
            converged = True
            break

    R = project_to_rotation(R)
    info = icp_quality(src, dst, R, T, dst_tree, gate, dst_normals=dst_normals)
    info.update({"iterations": it, "converged": converged, "cond": cond, "method": method})
    if use_feat:
        fr = np.linalg.norm(fs @ R.T + T.ravel() - fd, axis=1)
        info["feat_rms"] = float(np.sqrt(np.mean(fr ** 2)))
    return R, T, info


def icp_quality(src, dst, R, T, dst_tree, gate, dst_normals=None):
    """
    Overlap and residuals of src moved by (R, T) against dst.

    overlap   fraction of source points with a target point within gate
    rms_point RMS nearest-neighbour distance over those points
    rms       RMS point-to-plane distance when normals are given, else rms_point
    median    median nearest-neighbour distance (Appendix A cloud-to-cloud)
    """
    dst = np.asarray(dst, np.float64)
    moved = np.asarray(src, np.float64) @ R.T + np.asarray(T).ravel()
    d, idx = dst_tree.query(moved, k=1, distance_upper_bound=gate)
    ok = np.isfinite(d)
    out = {"gate": float(gate), "n_pairs": int(ok.sum()),
           "overlap": float(ok.mean()) if len(ok) else 0.0}
    if ok.any():
        out["rms_point"] = float(np.sqrt(np.mean(d[ok] ** 2)))
        out["median"] = float(np.median(d[ok]))
        if dst_normals is not None:
            r = np.einsum("ij,ij->i", dst_normals[idx[ok]], moved[ok] - dst[idx[ok]])
            out["rms"] = float(np.sqrt(np.mean(r ** 2)))
        else:
            out["rms"] = out["rms_point"]
    else:
        out.update({"rms_point": np.inf, "median": np.inf, "rms": np.inf})
    return out
