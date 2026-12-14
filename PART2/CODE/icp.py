"""Refine a source-to-target rigid transform with point-to-point or point-to-plane ICP.

Optional feature matches constrain motion along planar surfaces. Translation
is a (3, 1) vector in metres."""

import numpy as np
from registration import procrustes
from scipy.spatial import cKDTree


def rodrigues(w):
    """Rotation matrix of the axis-angle vector w (radians), exact formula."""
    w = np.asarray(w, np.float64).reshape(3)
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)

    k = w / theta
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * (Kx @ Kx)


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


def _robust_sigma(r):
    """Standard deviation estimate that ignores outliers (1.4826 x MAD)."""
    r = np.asarray(r)
    if r.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(r - np.median(r))))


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
    """Refine the source pose using an adaptive correspondence distance.

    Point-to-plane updates can include feature pairs to constrain sliding
    along flat surfaces. Return the pose, final overlap, gate and iteration count.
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
            r = np.einsum("ij,ij->i", n, p - q)  # signed distance to plane
            J = np.hstack((np.cross(p, n), n))  # d r / d [w, t]

            s = max(_robust_sigma(r), 1e-6)
            a = np.abs(r) / (huber_k * s)
            w = np.where(a <= 1.0, 1.0, 1.0 / np.maximum(a, 1e-12))  # Huber weights

            # Normalize each group by its correspondence count before combining them.
            w /= len(p)

            A = (J * w[:, None]).T @ J
            b = -(J * w[:, None]).T @ r

            if use_feat:
                pf = fs @ R.T + T.ravel()
                rf = pf - fd  # (F, 3)

                sf = max(_robust_sigma(np.linalg.norm(rf, axis=1)), 1e-6)
                af = np.linalg.norm(rf, axis=1) / (huber_k * max(sf, s))
                wf = feat_weight / len(fs) * np.where(af <= 1.0, 1.0, 1.0 / np.maximum(af, 1e-12))

                for c in range(3):
                    # residual component c: pf_c + (w x pf)_c + t_c - fd_c
                    e = np.zeros(3)
                    e[c] = 1.0

                    Jw = np.cross(pf, e)  # d (w x p)_c / d w = p x e_c
                    Jc = np.hstack((Jw, np.tile(e, (len(pf), 1))))

                    A += (Jc * wf[:, None]).T @ Jc
                    b += -(Jc * wf[:, None]).T @ rf[:, c]

            try:
                x = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(6), b)
            except np.linalg.LinAlgError:
                break

            dR = rodrigues(x[:3])
            dT = x[3:]

        R = dR @ R
        T = (dR @ T).reshape(3, 1) + np.asarray(dT).reshape(3, 1)

        # adapt the gate to the current spread of distances
        dist_ok = d[ok]
        gate = float(
            np.clip(3.0 * (np.median(dist_ok) + _robust_sigma(dist_ok)), min_dist, max_dist)
        )

        if rotation_angle_deg(dR) < tol_rot_deg and np.linalg.norm(dT) < tol_trans:
            break

    R = project_to_rotation(R)
    return R, T, overlap(src, R, T, dst_tree, gate), gate, it


def overlap(src, R, T, dst_tree, gate):
    """Fraction of transformed source points within the target distance gate."""
    moved = src @ R.T + T.ravel()
    distances, _ = dst_tree.query(moved, k=1, distance_upper_bound=gate)
    return float(np.isfinite(distances).mean()) if len(src) else 0.0
