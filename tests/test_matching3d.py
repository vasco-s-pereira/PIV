"""
Tests for matching3d.py (Part II, Student 2: 3D correspondences).

Geometry and invalid-depth counts are checked on synthetic pixels.
SIFT + lift is checked on a real rally frame with a synthetic depth map,
because the Part II RGB-D set is not in the repository.
"""

import os
import sys
import tempfile

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matching3d


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRAME_A = os.path.join(ROOT, "datasets", "rally_04", "frame_0000.jpg")
FRAME_B = os.path.join(ROOT, "datasets", "rally_04", "frame_0001.jpg")
FRAME_FAR = os.path.join(ROOT, "datasets", "rally_04", "frame_0448.jpg")


def _K(fx=100.0, fy=100.0, cx=50.0, cy=40.0):
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def _assert_accounting(stats):
    total = stats["n_out_of_bounds"] + stats["n_invalid_depth"] + stats["n_correspondences"]
    assert total == stats["n_matches_2d"], stats
    split = (stats["n_invalid_only_1"] + stats["n_invalid_only_2"]
             + stats["n_invalid_both"])
    assert split == stats["n_invalid_depth"], stats


def test_backproject_formula():
    """X = (u - cx) Z / fx, Y = (v - cy) Z / fy, on three hand-computed pixels."""
    K = _K(fx=100.0, fy=50.0, cx=10.0, cy=20.0)
    uv = np.array([[10.0, 20.0],
                   [110.0, 20.0],
                   [10.0, 70.0]])
    z = np.array([2.0, 2.0, 4.0])
    P = matching3d.backproject_pixels(uv, z, K)
    expected = np.array([
        [0.0, 0.0, 2.0],
        [(110.0 - 10.0) * 2.0 / 100.0, 0.0, 2.0],
        [0.0, (70.0 - 20.0) * 4.0 / 50.0, 4.0],
    ])
    assert np.allclose(P, expected), P
    print("[PASS] test_backproject_formula")


def test_invalid_depth_counts():
    """
    Five matches: one good, depth missing only on side 1, only on side 2,
    on both, and one pixel outside the map. Counts have to match exactly.
    """
    h, w = 6, 8
    depth1 = np.full((h, w), 2.0)
    depth2 = np.full((h, w), 3.0)
    # (u, v) = (2, 1) zero on side 1 only
    depth1[1, 2] = 0.0
    # (u, v) = (3, 1) NaN on side 2 only
    depth2[1, 3] = np.nan
    # (u, v) = (4, 1) invalid on both
    depth1[1, 4] = -1.0
    depth2[1, 4] = 0.0

    uv1 = np.array([
        [1.0, 1.0],   # valid both
        [2.0, 1.0],   # invalid only 1
        [3.0, 1.0],   # invalid only 2
        [4.0, 1.0],   # invalid both
        [-5.0, 1.0],  # outside depth1
    ])
    uv2 = uv1.copy()
    P1, P2, uv1k, uv2k, stats = matching3d.correspondences_from_pixels(
        uv1, uv2, depth1, depth2, _K(), _K(),
    )
    _assert_accounting(stats)
    assert stats["n_matches_2d"] == 5
    assert stats["n_correspondences"] == 1
    assert stats["n_invalid_only_1"] == 1
    assert stats["n_invalid_only_2"] == 1
    assert stats["n_invalid_both"] == 1
    assert stats["n_invalid_depth"] == 3
    assert stats["n_out_of_bounds"] == 1
    assert P1.shape == P2.shape == (1, 3)
    assert uv1k.shape == (1, 2)
    # The surviving pixel is (1, 1). Side 1 depth 2 m, side 2 depth 3 m.
    K = _K()
    assert np.isclose(P1[0, 2], 2.0) and np.isclose(P2[0, 2], 3.0)
    assert np.isclose(P1[0, 0], (1.0 - K[0, 2]) * 2.0 / K[0, 0])
    print("[PASS] test_invalid_depth_counts")


def test_millimetre_scale_and_uint16_sentinel():
    """uint16 max is an invalid reading; 2000 with scale 0.001 is 2 metres."""
    depth = np.full((5, 5), 2000, dtype=np.uint16)
    depth[2, 2] = np.iinfo(np.uint16).max
    depth[0, 0] = 0
    uv_good = np.array([[1.0, 1.0]])
    uv_sentinel = np.array([[2.0, 2.0]])
    uv_zero = np.array([[0.0, 0.0]])
    K = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    P1, P2, _, _, stats = matching3d.correspondences_from_pixels(
        uv_good, uv_good, depth, depth, K, K, depth_scale=0.001,
    )
    assert stats["n_correspondences"] == 1
    assert np.allclose(P1, [[2.0, 2.0, 2.0]]), P1

    _, _, _, _, bad = matching3d.correspondences_from_pixels(
        np.vstack([uv_sentinel, uv_zero]),
        np.vstack([uv_sentinel, uv_zero]),
        depth, depth, K, K, depth_scale=0.001,
    )
    assert bad["n_correspondences"] == 0
    assert bad["n_invalid_both"] == 2
    print("[PASS] test_millimetre_scale_and_uint16_sentinel")


def _load_small(path, width=640):
    import cv2
    im = matching3d._as_uint8_image(path)
    h, w = im.shape[:2]
    if w <= width:
        return im
    scale = width / float(w)
    return cv2.resize(im, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _plane_depth(hw, z=4.0):
    return np.full(hw, z, dtype=np.float64)


def test_sift_lift_same_and_shifted_frame():
    """Same photo twice, then a 12 px shift. The lift has to follow the pixels."""
    assert os.path.isfile(FRAME_A), FRAME_A
    rgb = _load_small(FRAME_A)
    h, w = rgb.shape[:2]
    fx = 800.0
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]])
    Z = 4.0
    depth = _plane_depth((h, w), Z)
    depth2 = depth.copy()
    depth2[h // 2:h // 2 + 40, :] = np.nan

    feats = matching3d.extract_sift(rgb)
    report = matching3d.match_3d_report(
        rgb, depth, K, rgb, depth2, K, features1=feats, features2=feats,
    )
    stats = report["stats"]
    _assert_accounting(stats)
    assert stats["n_correspondences"] > 30, stats
    assert stats["n_invalid_only_2"] > 0, stats
    assert np.allclose(report["P1"], report["P2"], atol=1e-6)
    uv = report["uv1"]
    X = (uv[:, 0] - K[0, 2]) * Z / fx
    Y = (uv[:, 1] - K[1, 2]) * Z / fx
    assert np.allclose(report["P1"][:, 0], X)
    assert np.allclose(report["P1"][:, 1], Y)

    P1, P2 = matching3d.match_3d(rgb, depth, K, rgb, depth, K, features1=feats, features2=feats)
    assert P1.shape == P2.shape and P1.shape[1] == 3
    assert len(P1) >= stats["n_correspondences"]

    du = 12
    rgb_shift = np.zeros_like(rgb)
    rgb_shift[:, du:] = rgb[:, :-du]
    depth_shift = _plane_depth((h, w), Z)
    shifted = matching3d.match_3d_report(rgb, depth, K, rgb_shift, depth_shift, K, features1=feats)
    assert shifted["stats"]["n_correspondences"] > 20, shifted["stats"]
    du_hat = np.median(shifted["uv2"][:, 0] - shifted["uv1"][:, 0])
    dx = np.median(shifted["P2"][:, 0] - shifted["P1"][:, 0])
    assert abs(du_hat - du) < 1.0, du_hat
    assert abs(dx - du * Z / fx) < 0.02, dx
    print(
        "[PASS] test_sift_lift_same_and_shifted_frame"
        f" (same={stats['n_correspondences']} 3D,"
        f" invalid_depth={stats['n_invalid_depth']},"
        f" shift={shifted['stats']['n_correspondences']} 3D)"
    )


def test_farther_frames_keep_fewer_matches():
    """Adjacent rally frames share more 2D matches than the two ends of the rally."""
    for path in (FRAME_A, FRAME_B, FRAME_FAR):
        assert os.path.isfile(path), path
    a, b, far = _load_small(FRAME_A), _load_small(FRAME_B), _load_small(FRAME_FAR)
    h, w = a.shape[:2]
    K = np.array([[700.0, 0.0, w / 2.0], [0.0, 700.0, h / 2.0], [0.0, 0.0, 1.0]])
    depth = _plane_depth((h, w), 5.0)
    fa, fb, ff = (matching3d.extract_sift(im) for im in (a, b, far))
    near = matching3d.match_3d_report(
        a, depth, K, b, depth, K, features1=fa, features2=fb,
    )
    distant = matching3d.match_3d_report(
        a, depth, K, far, depth, K, features1=fa, features2=ff,
    )
    _assert_accounting(near["stats"])
    _assert_accounting(distant["stats"])
    n_near = near["stats"]["n_matches_2d"]
    n_far = distant["stats"]["n_matches_2d"]
    assert n_near > n_far, (n_near, n_far)
    assert near["stats"]["n_correspondences"] == n_near  # the plane has no holes
    print(
        "[PASS] test_farther_frames_keep_fewer_matches"
        f" (adjacent 2D={n_near}, far 2D={n_far})"
    )


def test_directory_report_roundtrip():
    """Tiny RGB-D directory in the Part II layout: jpg + mat with depth and K."""
    import cv2
    rgb = _load_small(FRAME_A, width=320)
    h, w = rgb.shape[:2]
    K = np.array([[400.0, 0.0, w / 2.0], [0.0, 400.0, h / 2.0], [0.0, 0.0, 1.0]])
    depth_ok = _plane_depth((h, w), 2.5)
    depth_hole = depth_ok.copy()
    depth_hole[:, :40] = 0.0

    with tempfile.TemporaryDirectory(prefix="piv_m3d_") as tmp:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for stem, depth in (("frame_0000", depth_ok), ("frame_0001", depth_hole),
                            ("frame_0002", depth_ok)):
            cv2.imwrite(os.path.join(tmp, stem + ".jpg"), bgr)
            sio.savemat(os.path.join(tmp, stem + ".mat"), {"depth": depth, "K": K})

        frames = matching3d.list_rgbd_frames(tmp)
        assert [f[3] for f in frames] == ["frame_0000", "frame_0001", "frame_0002"]

        rows = matching3d.correspondence_report(tmp, gaps=(1, 2), n_pairs=2)
        assert len(rows) == 3  # gap 1: two starts; gap 2: one start
        for row in rows:
            _assert_accounting(row["stats"])
            assert row["stats"]["n_correspondences"] > 0
        # gap 1 includes the pair whose second frame has a zero band
        hole_rows = [r for r in rows if r["frame_b"] == "frame_0001"]
        assert hole_rows and hole_rows[0]["stats"]["n_invalid_depth"] > 0

        text = matching3d.format_report(rows)
        assert "valid3d" in text and "invalid depth" in text

        P1, P2 = matching3d.match_3d(
            os.path.join(tmp, "frame_0000.jpg"),
            os.path.join(tmp, "frame_0000.mat"),
            None,
            os.path.join(tmp, "frame_0002.jpg"),
            os.path.join(tmp, "frame_0002.mat"),
            None,
        )
        assert P1.shape == P2.shape and P1.shape[0] > 0
        assert np.allclose(np.median(P1[:, 2]), 2.5)
    print("[PASS] test_directory_report_roundtrip")


def test_no_registration_solver():
    """Matching may use cv2 for SIFT. It must not call a 3D or RANSAC solver."""
    path = os.path.join(ROOT, "matching3d.py")
    with open(path, encoding="utf-8") as f:
        # Comments mention the rule; the executable lines must not call solvers.
        code = "\n".join(
            line.split("#", 1)[0] for line in f.read().splitlines()
        )
    for banned in ("findHomography", "estimateAffine3D", "getPerspectiveTransform",
                   "open3d", "cv2.RANSAC"):
        assert banned not in code, banned
    print("[PASS] test_no_registration_solver")


if __name__ == "__main__":
    test_backproject_formula()
    test_invalid_depth_counts()
    test_millimetre_scale_and_uint16_sentinel()
    test_no_registration_solver()
    test_sift_lift_same_and_shifted_frame()
    test_farther_frames_keep_fewer_matches()
    test_directory_report_roundtrip()
    print("\nALL matching3d TESTS PASSED")
