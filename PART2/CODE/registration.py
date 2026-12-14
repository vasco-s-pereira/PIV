"""Rigid registration of matched 3D points using NumPy only.

P1 and P2 are corresponding (N, 3) arrays in metres. Transform direction is
P1 -> P2: aligned = P1 @ R.T + T.reshape(1, 3).
R is (3, 3), T is (3, 1). Scale is fixed at one.

procrustes raises ValueError for invalid or degenerate inputs. ransac_rigid
ignores nonfinite pairs and returns (None, None, all_false_mask) if estimation
fails. Its mask always indexes the original input rows.
"""

import numpy as np


def _point_pairs(P1, P2):
    source = np.asarray(P1, dtype=np.float64)
    target = np.asarray(P2, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or source.shape != target.shape:
        raise ValueError("P1 and P2 must have matching shape (N, 3)")
    return source, target


def _procrustes(source, target, degeneracy_tol):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean

    # Rank two is sufficient: planar scenes and three-point samples are valid.
    for centered in (source_centered, target_centered):
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[0] == 0 or singular[1] <= degeneracy_tol * singular[0]:
            raise ValueError("Points are coincident or nearly collinear")

    covariance = source_centered.T @ target_centered
    U, singular, Vt = np.linalg.svd(covariance)
    # For exact rigid matches covariance singular values are squared point-set
    # singular values. Use the squared relative tolerance consistently.
    if singular[0] == 0 or singular[1] <= degeneracy_tol**2 * singular[0]:
        raise ValueError("Correspondences do not constrain a stable rotation")

    correction = np.eye(3)
    correction[2, 2] = 1.0 if np.linalg.det(Vt.T @ U.T) > 0 else -1.0
    rotation = Vt.T @ correction @ U.T
    translation = target_mean - rotation @ source_mean
    return rotation, translation.reshape(3, 1)


def procrustes(P1, P2, *, degeneracy_tol=1e-6):
    """Least-squares proper rotation and translation from matched finite points.

    At least three non-collinear pairs are required. degeneracy_tol is a
    dimensionless relative singular-value tolerance, not a distance threshold.
    """
    source, target = _point_pairs(P1, P2)
    if len(source) < 3 or not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("At least three finite point pairs are required")
    if not np.isfinite(degeneracy_tol) or not 0 < degeneracy_tol < 1:
        raise ValueError("degeneracy_tol must lie between zero and one")

    return _procrustes(source, target, degeneracy_tol)


def _score(source, target, rotation, translation, threshold):
    residuals = np.linalg.norm(source @ rotation.T + translation.ravel() - target, axis=1)
    mask = residuals < threshold

    # Consensus first, then bounded residual cost over the same complete data.
    cost = np.minimum(residuals / threshold, 1.0) ** 2
    quality = (int(mask.sum()), -float(cost.sum()))
    return mask, quality


def _refine(
    source, target, rotation, translation, mask, quality,
    threshold, degeneracy_tol, steps,
):
    for _ in range(steps):
        try:
            candidate_R, candidate_T = _procrustes(source[mask], target[mask], degeneracy_tol)
        except (ValueError, np.linalg.LinAlgError):
            break

        candidate_mask, candidate_quality = _score(
            source, target, candidate_R, candidate_T, threshold
        )
        if candidate_quality < quality:
            break

        stable = np.array_equal(candidate_mask, mask)
        rotation, translation = candidate_R, candidate_T
        mask, quality = candidate_mask, candidate_quality
        if stable:
            break

    return rotation, translation, mask, quality


def ransac_rigid(
    P1, P2, threshold_m, *,
    max_iterations=2000, confidence=0.999, min_inliers=6, seed=42,
    degeneracy_tol=1e-6, refinement_steps=5,
):
    """Robust source-to-target rigid alignment with adaptive three-point RANSAC.

    threshold_m is a required positive Euclidean residual threshold in metres.
    Choose it from the depth uncertainty and matching noise of the actual data.
    The iteration limit counts all attempted samples, including degenerate ones.
    Confidence is a sampling target under the RANSAC assumptions, not a guarantee
    that a returned transform is correct. Increase max_iterations for low inlier
    fractions. min_inliers is an absolute acceptance floor.

    Returns (R, T, inlier_mask). On insufficient valid data, degeneracy, or lack
    of consensus, returns (None, None, a boolean mask containing only False).
    Malformed inputs or invalid settings raise ValueError.
    """

    source, target = _point_pairs(P1, P2)
    if not np.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError("threshold_m must be finite and positive")

    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must lie between zero and one")

    if not np.isfinite(degeneracy_tol) or not 0 < degeneracy_tol < 1:
        raise ValueError("degeneracy_tol must lie between zero and one")

    for name, value, minimum in (
        ("max_iterations", max_iterations, 1),
        ("min_inliers", min_inliers, 3),
        ("refinement_steps", refinement_steps, 1),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")

    output_mask = np.zeros(len(source), dtype=bool)
    valid = np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1)
    source, target = source[valid], target[valid]
    count = len(source)
    if count < min_inliers:
        return None, None, output_mask

    rng = np.random.default_rng(seed)
    best = None
    best_quality = (0, -np.inf)
    budget = max_iterations
    iteration = 0

    while iteration < budget:
        iteration += 1
        sample = rng.choice(count, 3, replace=False)
        try:
            rotation, translation = _procrustes(source[sample], target[sample], degeneracy_tol)
        except (ValueError, np.linalg.LinAlgError):
            continue

        mask, quality = _score(source, target, rotation, translation, threshold_m)
        if quality[0] < min_inliers or quality <= best_quality:
            continue

        rotation, translation, mask, quality = _refine(
            source, target, rotation, translation, mask, quality,
            threshold_m, degeneracy_tol, refinement_steps,
        )

        best = rotation, translation, mask
        best_quality = quality

        # Exact all-inlier probability for drawing three without replacement.
        inliers = quality[0]
        probability = (
            (inliers / count)
            * ((inliers - 1) / (count - 1))
            * ((inliers - 2) / (count - 2))
        )

        if probability >= 1.0:
            budget = iteration
        else:
            required = int(np.ceil(np.log1p(-confidence) / np.log1p(-probability)))
            budget = min(budget, max(iteration, required))

    if best is None:
        return None, None, output_mask

    rotation, translation, mask = best

    # One Huber-weighted Procrustes pass on the final consensus.
    a, b = source[mask], target[mask]
    residuals = np.linalg.norm(a @ rotation.T + translation.ravel() - b, axis=1)
    weights = np.minimum(1.0, 0.25 * threshold_m / np.maximum(residuals, 1e-12))

    source_mean = np.average(a, axis=0, weights=weights)
    target_mean = np.average(b, axis=0, weights=weights)
    covariance = ((a - source_mean) * weights[:, None]).T @ (b - target_mean)
    U, _, Vt = np.linalg.svd(covariance)
    Vt[-1] *= np.sign(np.linalg.det(Vt.T @ U.T))
    candidate_R = Vt.T @ U.T
    candidate_T = (target_mean - candidate_R @ source_mean).reshape(3, 1)

    updated, _ = _score(source, target, candidate_R, candidate_T, threshold_m)
    if updated.sum() >= min_inliers:
        rotation, translation, mask = candidate_R, candidate_T, updated

    output_mask[valid] = mask
    return rotation, translation, output_mask
