#!/usr/bin/env python3
"""Match RootSIFT features and back-project pixel pairs with valid depth in both frames.

Pass the source frame first. Corresponding rows of the two (N, 3) outputs
satisfy P2 approximately equal to P1 @ R.T + T.ravel()."""

import os
import re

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


def match_descriptors(des1, des2, ratio_thresh=RATIO_THRESH):
    """Apply Lowe's ratio test and require a reciprocal match."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    reverse = matcher.match(des2, des1)

    matches = [
        a
        for a, b in pairs
        if a.distance < ratio_thresh * b.distance
        and reverse[a.trainIdx].trainIdx == a.queryIdx
    ]

    # Keep a stable order for seeded RANSAC sampling.
    matches.sort(key=lambda match: match.distance)

    return (
        np.array([a.queryIdx for a in matches], dtype=np.int64),
        np.array([a.trainIdx for a in matches], dtype=np.int64),
    )


def match_sift_features(pts1, des1, pts2, des2, ratio_thresh=RATIO_THRESH):
    """Return matched pixel coordinates in both frames."""
    if len(des1) < 4 or len(des2) < 4:
        return np.empty((0, 2)), np.empty((0, 2))

    i1, i2 = match_descriptors(des1, des2, ratio_thresh)
    return pts1[i1], pts2[i2]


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
            frames.append(
                (frame_number(stem), os.path.join(images_dir, name), mat, stem)
            )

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
        raise FileNotFoundError(f"{refdir} needs {REF_RGB_STEM}.jpg and {REF_DEPTH_NAME}")
    return rgb, depth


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


def match_3d(features1, depth1, K1, features2, depth2, K2):
    """Lift matches with valid depth in both frames. Keep source pixels for the spread test."""

    uv1, uv2 = match_sift_features(*features1, *features2)
    z1, _ = sample_depth(depth1, uv1)
    z2, _ = sample_depth(depth2, uv2)
    valid = np.isfinite(z1) & (z1 > 0) & np.isfinite(z2) & (z2 > 0)

    P1 = backproject_pixels(uv1[valid], z1[valid], K1)
    P2 = backproject_pixels(uv2[valid], z2[valid], K2)
    return P1, P2, uv1[valid]
