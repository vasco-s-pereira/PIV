"""Centre-circle anchor on a rectified frame.

A key-shaped logo at midcourt used to be accepted as a lane: same scale, wrong translation.
The centre circle and the sidelines have to pull that anchor back. Frames with no centre
circle keep the original line-intersection fit. Labels are not read.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calibration import CIRCLE_R, CENTER, W, Y, fit
from geometry import project

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "courtmodel.mat")
PPM = 32


def paint(scale=(0.80, 0.66), logo=False, keys=False, circle=True, baselines=False, ft=False):
    """Rectified court drawing. Returns the image, the floor mask and the true centre pixel."""
    im = np.full((700, 1000, 3), (45, 95, 160), np.uint8)
    h, w = im.shape[:2]
    cx, cy = w / 2, h / 2
    sx, sy = scale

    def pix(x, y):
        return (int(round(cx + (x - W / 2) * PPM * sx)), int(round(cy + (y - Y / 2) * PPM * sy)))

    def seg(a, b, t=2):
        cv2.line(im, pix(*a), pix(*b), (240, 240, 240), t, cv2.LINE_AA)

    if baselines:
        for a, b in (((0, 0), (W, 0)), ((W, 0), (W, Y)), ((W, Y), (0, Y)), ((0, Y), (0, 0))):
            seg(a, b, 3)
    else:
        seg((0, 0), (W, 0), 3)
        seg((0, Y), (W, Y), 3)
    seg((W / 2, 0), (W / 2, Y), 2)
    if circle:
        axes = (int(round(CIRCLE_R * PPM * sx)), int(round(CIRCLE_R * PPM * sy)))
        cv2.ellipse(im, pix(W / 2, Y / 2), axes, 0, 0, 360, (240, 240, 240), 2, cv2.LINE_AA)
    if keys or baselines:
        for left in (True, False):
            xa, xb = (0, 5.7912) if left else (W, W - 5.7912)
            y0, y1 = 5.1816, Y - 5.1816
            seg((xa, y0), (xb, y0))
            seg((xa, y1), (xb, y1))
            seg((xb, y0), (xb, y1))
    if ft:
        cv2.ellipse(im, pix(5.7912, Y / 2), (int(round(CIRCLE_R * PPM * sx)), int(round(CIRCLE_R * PPM * sy))),
                    0, -90, 90, (240, 240, 240), 2, cv2.LINE_AA)
        seg((5.7912, 5.1816), (5.7912, Y - 5.1816), 2)
    if logo:
        hw, hh = 5.7912 / 2, (Y - 2 * 5.1816) / 2
        x0, x1 = W / 2 - hw, W / 2 + hw
        y0, y1 = Y / 2 - hh, Y / 2 + hh
        for t in np.linspace(0, 1, 8):
            yy = y0 + (y1 - y0) * t
            seg((x0, yy), (x1, yy), 2)
        seg((x0, y0), (x0, y1), 3)
        seg((x1, y0), (x1, y1), 3)
    valid = np.zeros(im.shape[:2], np.int64)
    valid[15:-15, 15:-15] = 1
    return im, valid, np.array([cx, cy])


def centre_error(scale=(0.80, 0.66), **kwargs):
    im, valid, truth = paint(scale=scale, **kwargs)
    H, info, _ = fit(im, valid, MODEL)
    err = float(np.linalg.norm(project(H, [CENTER])[0] - truth))
    return err, info


def test_logo_does_not_shift_the_court():
    """The old line fit put the lane on this logo (hundreds of pixels off). The circle must hold the centre."""
    for name, scale in (("aniso", (0.80, 0.66)), ("iso", (1.0, 1.0)), ("mild", (0.90, 0.75))):
        err, info = centre_error(scale=scale, logo=True, circle=True)
        assert err < 15, (name, err, info["kind"])
        assert info["kind"] == "centre_circle", (name, info["kind"])
        assert info["centre_circles"] == 1
        print(f"[PASS] logo {name} centre error {err:.2f}px")


def test_full_court_still_uses_lines():
    err, info = centre_error(logo=True, keys=True, circle=True, baselines=True)
    assert err < 10, err
    assert info["kind"] == "line_intersections"
    print(f"[PASS] full court centre error {err:.2f}px via {info['kind']}")


def test_no_circle_keeps_line_fit():
    err, info = centre_error(logo=False, keys=True, circle=False, baselines=True)
    assert err < 10, err
    assert info["centre_circles"] == 0
    assert info["kind"] == "line_intersections"
    ft_err, ft_info = centre_error(logo=False, keys=True, circle=False, baselines=True, ft=True)
    assert ft_err < 10 and ft_info["centre_circles"] == 0, (ft_err, ft_info["centre_circles"])
    print(f"[PASS] no centre circle: line fit {err:.2f}px, free-throw semicircle not used")


def test_fitter_does_not_read_labels():
    text = open(os.path.join(HERE, "calibration.py"), encoding="utf-8").read()
    assert "landmarks" not in text and "csv" not in text
    print("[PASS] calibration does not read landmark labels")


if __name__ == "__main__":
    test_logo_does_not_shift_the_court()
    test_full_court_still_uses_lines()
    test_no_circle_keeps_line_fit()
    test_fitter_does_not_read_labels()
    print("\nALL centre-circle TESTS PASSED")
