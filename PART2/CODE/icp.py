"""Refine a rigid pose with point-to-plane or point-to-point ICP.

The pose maps source points onto the target:  x -> R x + T, with T a (3, 1)
column in metres. Point-to-plane is the one to use on depth: a wall only
constrains motion along its normal, so matched image features are added as
point-to-point rows and stop the cloud sliding along the surface. A step is
kept only when the robust residual falls.
"""

import numpy as np
from registration import procrustes
from scipy.spatial import cKDTree


def rodrigues(w):
    """Rotation matrix of an axis-angle vector, in radians."""
    w = np.asarray(w, np.float64).reshape(3)
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    Kx = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(theta) * Kx + (1.0 - np.cos(theta)) * (Kx @ Kx)


def rotation_angle_deg(R):
    """Angle of a rotation matrix, in degrees."""
    cosine = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def project_to_rotation(R):
    """Closest proper rotation. Drops the reflection a raw SVD can return."""
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def compose(R_a, T_a, R_b, T_b):
    """(R_a, T_a) after (R_b, T_b):  x -> R_a (R_b x + T_b) + T_a."""
    R = np.asarray(R_a, np.float64) @ np.asarray(R_b, np.float64)
    T = R_a @ np.asarray(T_b, np.float64).reshape(3, 1) + np.asarray(T_a, np.float64).reshape(3, 1)
    return R, T


def invert(R, T):
    """Inverse of x -> R x + T."""
    R = np.asarray(R, np.float64)
    T = np.asarray(T, np.float64).reshape(3, 1)
    Ri = R.T
    return Ri, -Ri @ T


def _robust_sigma(values):
    """Spread that ignores outliers: 1.4826 times the MAD."""
    values = np.asarray(values, np.float64)
    if values.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def _huber(residual, k, scale=None):
    """Weight 1 inside k robust-sigmas, then 1/ratio. One weight per residual."""
    if scale is None:
        scale = _robust_sigma(residual)
    ratio = np.abs(residual) / (k * max(scale, 1e-6))
    return np.where(ratio <= 1.0, 1.0, 1.0 / np.maximum(ratio, 1e-12))


def _plane_system(points, target, normals, weight):
    """Point-to-plane rows. Twist (w, t) moves a point by w×p + t."""
    residual = np.einsum("ij,ij->i", normals, points - target)
    jacobian = np.hstack((np.cross(points, normals), normals))
    weighted = jacobian * weight[:, None]
    return weighted.T @ jacobian, -(weighted.T @ residual)


def _feature_system(points, target, weight):
    """Point-to-point rows for the same twist, one 3-vector residual per match."""
    residual = points - target
    basis = np.eye(3)
    # Row c of the rotation block is d(w×p)_c / dw = p × e_c.
    rotation = np.cross(basis[None, :, :], points[:, None, :]).transpose(0, 2, 1)
    translation = np.broadcast_to(np.eye(3), (len(points), 3, 3)).copy()
    jacobian = np.concatenate((rotation, translation), axis=2)
    scale = np.sqrt(weight)[:, None, None]
    weighted = jacobian * scale
    rhs = residual * np.sqrt(weight)[:, None]
    return (
        np.einsum("fij,fik->jk", weighted, weighted),
        -np.einsum("fij,fi->j", weighted, rhs),
    )


def _match(src, R, T, tree, gate, src_normals, dst_normals, cos_min):
    """Nearest target point within the gate, dropping pairs whose normals disagree."""
    moved = src @ R.T + T.ravel()
    distance, index = tree.query(moved, k=1, distance_upper_bound=gate)
    ok = np.isfinite(distance)
    if src_normals is not None and dst_normals is not None and ok.any():
        transformed = src_normals[ok] @ R.T
        aligned = np.abs(np.einsum("ij,ij->i", transformed, dst_normals[index[ok]]))
        ok[np.where(ok)[0][aligned < cos_min]] = False
    return moved, distance, index, ok


def _solve_plane(points, target, normals, feat_points, feat_target, huber_k, feat_weight):
    """One damped Gauss-Newton step. Features are up-weighted so a plane cannot slide."""
    residual = np.einsum("ij,ij->i", normals, points - target)
    weight = _huber(residual, huber_k) / len(points)
    hessian, gradient = _plane_system(points, target, normals, weight)
    if feat_points is not None:
        delta = feat_points - feat_target
        # Share the plane's scale so a few bad matches cannot set their own tolerance.
        scale = max(_robust_sigma(np.linalg.norm(delta, axis=1)), _robust_sigma(residual), 1e-6)
        feat_w = feat_weight / len(feat_points) * _huber(
            np.linalg.norm(delta, axis=1), huber_k, scale
        )
        fh, fg = _feature_system(feat_points, feat_target, feat_w)
        hessian = hessian + fh
        gradient = gradient + fg
    damp = 1e-9 * np.trace(hessian)
    step = np.linalg.solve(hessian + damp * np.eye(6), gradient)
    return rodrigues(step[:3]), step[3:], residual


def icp(
    src, dst, R0, T0, *,
    dst_tree=None, dst_normals=None, src_normals=None,
    method="point_to_plane", max_iter=40,
    max_dist=0.10, min_dist=0.01,
    normal_angle_deg=60.0,
    tol_rot_deg=1e-3, tol_trans=1e-4,
    feat_src=None, feat_dst=None, feat_weight=3.0,
    huber_k=1.5,
):
    """Refine a source-to-target pose.

    Returns R, T, the fraction of source points within max_dist, max_dist, and
    the iteration count. The correspondence gate shrinks during the loop;
    overlap is still scored at max_dist, which is what the caller asked for.
    Feature matches are already paired and are not searched for again.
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
    feat_src = np.asarray(feat_src, np.float64) if use_feat else None
    feat_dst = np.asarray(feat_dst, np.float64) if use_feat else None
    cos_min = np.cos(np.radians(normal_angle_deg))
    gate = float(max_dist)
    it = 0

    for it in range(1, max_iter + 1):
        _moved, distance, index, ok = _match(
            src, R, T, dst_tree, gate, src_normals, dst_normals, cos_min
        )
        if int(ok.sum()) < 10:
            break

        points = _moved[ok]
        matched = dst[index[ok]]
        if method == "point_to_point":
            stacked_p, stacked_q = points, matched
            if use_feat:
                stacked_p = np.vstack((points, feat_src @ R.T + T.ravel()))
                stacked_q = np.vstack((matched, feat_dst))
            try:
                dR, dT = procrustes(stacked_p, stacked_q)
            except ValueError:
                break
            dT = np.asarray(dT, np.float64).ravel()
            residual = None
        else:
            try:
                dR, dT, residual = _solve_plane(
                    points, matched, dst_normals[index[ok]],
                    feat_src @ R.T + T.ravel() if use_feat else None,
                    feat_dst if use_feat else None,
                    huber_k, feat_weight,
                )
            except np.linalg.LinAlgError:
                break

        candidate_R = dR @ R
        candidate_T = (dR @ T).reshape(3, 1) + np.asarray(dT, np.float64).reshape(3, 1)
        if residual is not None and not _step_helps(
            points, matched, dst_normals[index[ok]], dR, dT, residual
        ):
            break

        R, T = candidate_R, candidate_T
        kept = distance[ok]
        gate = float(np.clip(np.median(kept) + _robust_sigma(kept), min_dist, gate))
        if rotation_angle_deg(dR) < tol_rot_deg and np.linalg.norm(dT) < tol_trans:
            break

    R = project_to_rotation(R)
    # Overlap is scored at the caller's gate. The gate used inside the loop
    # shrinks, and scoring against that would reject a pose that did land.
    return R, T, overlap(src, R, T, dst_tree, max_dist), float(max_dist), it


def _step_helps(points, matched, normals, dR, dT, residual):
    """True when the real rigid step lowers the median plane residual."""
    updated = points @ dR.T + np.asarray(dT, np.float64).ravel()
    after = np.einsum("ij,ij->i", normals, updated - matched)
    return float(np.median(np.abs(after))) <= float(np.median(np.abs(residual))) * 1.001


def overlap(src, R, T, dst_tree, gate):
    """Fraction of transformed source points within the distance gate."""
    if len(src) == 0:
        return 0.0
    moved = np.asarray(src, np.float64) @ np.asarray(R, np.float64).T + np.asarray(T).ravel()
    distances, _ = dst_tree.query(moved, k=1, distance_upper_bound=gate)
    return float(np.isfinite(distances).mean())
