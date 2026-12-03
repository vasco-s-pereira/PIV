#!/usr/bin/env python3
"""
make_synthetic_rgbd.py — synthetic RGB-D sequences with known camera poses.

Ray-casts a small textured street scene (a facade with pillars and a balcony,
the ground, two boxes in front) from a moving pinhole camera and writes the
files in exactly the layout of the Part II delivery:

    <out>/ref/templatergb.jpg
    <out>/ref/templatedepth.mat          {"depth", "K"}
    <out>/images/<name>_NNNN.jpg
    <out>/images/<name>_NNNN.mat         {"depth", "K"}
    <out>/gt/transform_NNNN.mat          ground truth {"R", "T"}, frame -> reference

The ground truth uses the same convention main2.py must output:
    X_ref = R @ X_frame + T          (T shaped (3, 1), metres)

Two sequences are produced:
    sweep — walks 9 m along the facade and comes back. The middle frames do
            not see any of the reference view, so they can only be reached by
            chaining; the last frames see it again. Depth: float32 metres.
    pan   — walks forward and pans left and right. Depth: uint16 millimetres,
            to check the unit detection.

Depth noise grows with the square of the range (Kinect-like), a few pixels
are dropped, the images get JPEG noise and a small exposure change per frame.

Usage:
    python tools/make_synthetic_rgbd.py OUT_DIR [--frames 45] [--seq sweep|pan|both]
"""

import argparse
import os

import cv2
import numpy as np
import scipy.io as sio
import skimage.data as skd

W, H = 640, 480
K = np.array([[525.0, 0.0, 319.5],
              [0.0, 525.0, 239.5],
              [0.0, 0.0, 1.0]])
SUPER = 2                      # supersampling factor for the RGB (anti-aliasing)
CAM_HEIGHT = 1.6               # ground plane is y = +1.6 (y points down)


# ------------------------------------------------------------------------------
# Textures
# ------------------------------------------------------------------------------
def _rgb(im):
    im = np.asarray(im)
    if im.ndim == 2:
        im = np.repeat(im[:, :, None], 3, axis=2)
    return im[:, :, :3].astype(np.float32)


def _tint(gray, color):
    g = _rgb(gray) / 255.0
    return np.clip(g * np.asarray(color, np.float32)[None, None, :], 0, 255)


def _paste(canvas, img, x, y, w):
    h = int(round(img.shape[0] * w / img.shape[1]))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    canvas[y:y + h, x:x + w] = small
    return canvas


def _smooth_noise(h, w, cells, rng, amp):
    """Low-frequency random field (stains, weathering), never periodic."""
    small = rng.normal(0, 1, (max(cells * h // w, 2), cells, 1)).astype(np.float32)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return big.reshape(h, w, 1) * amp


def facade_texture(px_per_m=100, width_m=24.0, height_m=6.6, seed=0):
    """Brick wall drawn brick by brick (each with its own tint), weathering
    stains, posters with random crops and a shop sign. Like a real facade it
    is locally repetitive (bricks), but no two places are identical."""
    rng = np.random.default_rng(seed)
    Wt, Ht = int(width_m * px_per_m), int(height_m * px_per_m)
    tex = np.full((Ht, Wt, 3), (200, 200, 195), np.float32)        # mortar
    bw, bh = int(0.25 * px_per_m), int(0.075 * px_per_m)
    for row, y in enumerate(range(0, Ht, bh)):
        off = (row % 2) * bw // 2
        for x in range(-off, Wt, bw):
            c = np.array((175, 95, 70)) * rng.uniform(0.75, 1.2) + rng.normal(0, 12, 3)
            cv2.rectangle(tex, (x + 1, y + 1), (x + bw - 2, y + bh - 2), tuple(float(v) for v in c), -1)
    tex += rng.normal(0, 10, tex.shape).astype(np.float32)
    tex *= 1.0 + _smooth_noise(Ht, Wt, 40, rng, 0.15)
    posters = [_rgb(skd.astronaut()), _rgb(skd.coffee()), _rgb(skd.chelsea()),
               _rgb(skd.rocket()), _rgb(skd.hubble_deep_field()),
               _rgb(skd.immunohistochemistry()), _rgb(skd.retina()),
               _rgb(skd.cat()), _rgb(skd.colorwheel()),
               _tint(skd.camera(), (200, 220, 255)), _tint(skd.coins(), (255, 230, 160)),
               _tint(skd.moon(), (180, 255, 200))]
    x = 20
    i = 0
    while x < Wt - 200:
        img = posters[i % len(posters)]
        hh, ww = img.shape[:2]
        cy, cx = int(rng.integers(0, hh // 3)), int(rng.integers(0, ww // 3))
        img = img[cy:cy + 2 * hh // 3, cx:cx + 2 * ww // 3]        # a different crop each time
        w = int(rng.integers(110, 200))
        y = int(rng.integers(110, Ht - 260))
        _paste(tex, img, x, y, w)
        x += w + int(rng.integers(30, 90))
        i += 1
    sign = cv2.resize(_tint(skd.text(), (255, 255, 255)), (Wt // 3, 90))
    for k in range(3):
        tex[8:98, k * (Wt // 3):(k + 1) * (Wt // 3)] = sign * rng.uniform(0.8, 1.1)
    return np.clip(tex, 0, 255).astype(np.float32)


def ground_texture(seed=1):
    """Gravel tiles with random flips and tints, stains and painted marks."""
    rng = np.random.default_rng(seed)
    g = _tint(skd.gravel(), (170, 165, 150))
    rows, cols = 2, 6
    tex = np.zeros((rows * 512, cols * 512, 3), np.float32)
    for r in range(rows):
        for c in range(cols):
            t = g
            if rng.random() < 0.5:
                t = t[:, ::-1]
            if rng.random() < 0.5:
                t = t[::-1]
            t = np.rot90(t, int(rng.integers(0, 4)))
            tex[r * 512:(r + 1) * 512, c * 512:(c + 1) * 512] = t * rng.uniform(0.85, 1.15, 3)
    tex *= 1.0 + _smooth_noise(tex.shape[0], tex.shape[1], 30, rng, 0.2)
    for _ in range(40):
        x0, y0 = int(rng.integers(0, tex.shape[1] - 80)), int(rng.integers(0, tex.shape[0] - 80))
        col = tuple(float(v) for v in rng.uniform(40, 250, 3))
        if rng.random() < 0.5:
            cv2.rectangle(tex, (x0, y0), (x0 + int(rng.integers(20, 80)), y0 + int(rng.integers(20, 80))), col, -1)
        else:
            cv2.circle(tex, (x0 + 40, y0 + 40), int(rng.integers(10, 38)), col, int(rng.integers(3, 9)))
    return np.clip(tex, 0, 255).astype(np.float32)


def box_texture(kind):
    if kind == 0:
        return _rgb(skd.astronaut())
    if kind == 1:
        return _rgb(skd.coffee())
    if kind == 2:
        return _tint(skd.grass(), (120, 220, 110))
    return _rgb(skd.immunohistochemistry())


# ------------------------------------------------------------------------------
# Scene: textured rectangles (origin o, edges a and b, texture)
# ------------------------------------------------------------------------------
class Rect:
    def __init__(self, o, a, b, tex):
        self.o = np.asarray(o, np.float64)
        self.a = np.asarray(a, np.float64)
        self.b = np.asarray(b, np.float64)
        n = np.cross(self.a, self.b)
        self.n = n / np.linalg.norm(n)
        self.tex = tex


def box(x0, x1, y0, y1, z0, z1, tex):
    """Axis-aligned box as 5 rectangles (no bottom face)."""
    return [
        Rect((x0, y0, z0), (x1 - x0, 0, 0), (0, y1 - y0, 0), tex),   # front (z0)
        Rect((x0, y0, z1), (x1 - x0, 0, 0), (0, y1 - y0, 0), tex),   # back (z1)
        Rect((x0, y0, z0), (0, 0, z1 - z0), (0, y1 - y0, 0), tex),   # left (x0)
        Rect((x1, y0, z0), (0, 0, z1 - z0), (0, y1 - y0, 0), tex),   # right (x1)
        Rect((x0, y0, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), tex),   # top (y0)
    ]


def build_scene():
    fac = facade_texture()
    rects = [
        Rect((-6.0, -5.0, 7.0), (24.0, 0, 0), (0, 6.6, 0), fac),            # facade
        Rect((-8.0, CAM_HEIGHT, 0.0), (28.0, 0, 0), (0, 0, 7.0), ground_texture()),
    ]
    g = CAM_HEIGHT
    rects += box(-1.2, -0.6, -5.0, g, 6.4, 7.0, box_texture(3))       # pillar
    rects += box(5.4, 6.0, -5.0, g, 6.4, 7.0, box_texture(3))         # pillar
    rects += box(12.0, 12.6, -5.0, g, 6.4, 7.0, box_texture(3))       # pillar
    rects += box(1.5, 4.0, -2.2, -1.9, 6.1, 7.0, box_texture(2))      # balcony
    rects += box(8.0, 10.5, -2.2, -1.9, 6.1, 7.0, box_texture(2))     # balcony
    rects += box(1.0, 2.2, g - 1.1, g, 4.0, 5.0, box_texture(0))      # box in front
    rects += box(9.0, 10.8, g - 0.8, g, 3.6, 4.6, box_texture(1))     # box in front
    return rects


def _bilinear(tex, s, t):
    """Sample tex at normalised coords s (along width) and t (along height)."""
    h, w = tex.shape[:2]
    x = np.clip(s * (w - 1), 0, w - 1.001)
    y = np.clip(t * (h - 1), 0, h - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = tex[y0, x0]
    c01 = tex[y0, x0 + 1]
    c10 = tex[y0 + 1, x0]
    c11 = tex[y0 + 1, x0 + 1]
    return (c00 * (1 - fx) * (1 - fy) + c01 * fx * (1 - fy)
            + c10 * (1 - fx) * fy + c11 * fx * fy)


def render(scene, R_wc, t_wc, super_=1):
    """Ray-cast one view. Returns rgb (H,W,3) float and depth (H,W) (inf = no hit)."""
    Wr, Hr = W * super_, H * super_
    Kr = K.copy()
    Kr[:2] *= super_
    Kr[0, 2] = (K[0, 2] + 0.5) * super_ - 0.5
    Kr[1, 2] = (K[1, 2] + 0.5) * super_ - 0.5
    u, v = np.meshgrid(np.arange(Wr, dtype=np.float64), np.arange(Hr, dtype=np.float64))
    d_cam = np.stack([(u - Kr[0, 2]) / Kr[0, 0], (v - Kr[1, 2]) / Kr[1, 1],
                      np.ones_like(u)], axis=-1).reshape(-1, 3)
    d_w = d_cam @ R_wc.T                    # ray direction, z component = 1 in camera
    c = np.asarray(t_wc, np.float64).reshape(3)
    best_t = np.full(len(d_w), np.inf)
    best_id = np.full(len(d_w), -1)
    best_st = np.zeros((len(d_w), 2))
    for k, r in enumerate(scene):
        denom = d_w @ r.n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((r.o - c) @ r.n) / denom
        p = c[None, :] + t[:, None] * d_w
        rel = p - r.o
        s = rel @ r.a / (r.a @ r.a)
        q = rel @ r.b / (r.b @ r.b)
        hit = (t > 1e-3) & (s >= 0) & (s <= 1) & (q >= 0) & (q <= 1) & (t < best_t)
        best_t[hit] = t[hit]
        best_id[hit] = k
        best_st[hit, 0] = s[hit]
        best_st[hit, 1] = q[hit]
    rgb = np.zeros((len(d_w), 3), np.float32)
    rgb[:] = (150, 190, 235)                # sky colour where nothing is hit
    for k, r in enumerate(scene):
        m = best_id == k
        if m.any():
            rgb[m] = _bilinear(r.tex, best_st[m, 0], best_st[m, 1])
    rgb = rgb.reshape(Hr, Wr, 3)
    depth = best_t.reshape(Hr, Wr)
    if super_ > 1:
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        depth = depth[super_ // 2::super_, super_ // 2::super_]
    return rgb, depth


# ------------------------------------------------------------------------------
# Camera paths
# ------------------------------------------------------------------------------
def rot_ypr(yaw, pitch, roll):
    """Camera-to-world rotation from yaw (about y), pitch (about x), roll (about z), radians."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def path_sweep(n):
    """Out 9 m along the facade over 2/3 of the frames, then back to x = 3 m."""
    poses = []
    n_out = int(round(n * 2 / 3))
    for i in range(n):
        if i <= n_out:
            x = 9.0 * i / n_out
        else:
            x = 9.0 - 6.0 * (i - n_out) / (n - 1 - n_out)
        f = i / max(n - 1, 1)
        z = 0.7 * np.sin(2 * np.pi * f)
        y = 0.12 * np.sin(6 * np.pi * f)
        yaw = np.deg2rad(12 * np.sin(3 * np.pi * f))
        pitch = np.deg2rad(-4 + 4 * np.sin(5 * np.pi * f))
        roll = np.deg2rad(3 * np.sin(4 * np.pi * f))
        poses.append((rot_ypr(yaw, pitch, roll), np.array([x, y, z])))
    return poses


def path_pan(n):
    """Walk 2.5 m towards the facade while panning +-30 degrees, then step back."""
    poses = []
    for i in range(n):
        f = i / max(n - 1, 1)
        z = 2.5 * np.sin(np.pi * f) ** 2
        x = 3.0 + 1.5 * np.sin(np.pi * f)
        yaw = np.deg2rad(30 * np.sin(2 * np.pi * f))
        pitch = np.deg2rad(-6 * np.sin(np.pi * f))
        roll = np.deg2rad(2 * np.cos(3 * np.pi * f) - 2)
        poses.append((rot_ypr(yaw, pitch, roll), np.array([x, 0.05 * np.sin(4 * np.pi * f), z])))
    return poses


# ------------------------------------------------------------------------------
# Sensor model and writing
# ------------------------------------------------------------------------------
def sensor(rgb, depth, rng, units, gain):
    depth = depth.copy()
    valid = np.isfinite(depth)
    sigma = 0.0012 * depth ** 2
    depth[valid] += rng.normal(0, 1, valid.sum()) * sigma[valid]
    drop = rng.random(depth.shape) < 0.005
    depth[drop | ~valid] = 0.0
    depth[depth > 12.0] = 0.0                     # out of sensor range
    img = np.clip(rgb * gain + rng.normal(0, 2.0, rgb.shape), 0, 255).astype(np.uint8)
    if units == "mm":
        d = np.round(depth * 1000.0)
        d = np.clip(d, 0, 65535).astype(np.uint16)
    else:
        d = depth.astype(np.float32)
    return img, d


def write_frame(path_jpg, path_mat, img, depth):
    cv2.imwrite(path_jpg, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    sio.savemat(path_mat, {"depth": depth, "K": K})


def make_sequence(out, name, poses, units, seed):
    rng = np.random.default_rng(seed)
    scene = build_scene()
    for sub in ("ref", "images", "gt"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    R0, t0 = poses[0]
    for i, (R_wc, t_wc) in enumerate(poses):
        rgb, depth = render(scene, R_wc, t_wc, super_=SUPER)
        gain = 1.0 + 0.08 * np.sin(0.7 * i)
        img, d = sensor(rgb, depth, rng, units, gain)
        num = f"{i + 1:04d}"
        write_frame(os.path.join(out, "images", f"{name}_{num}.jpg"),
                    os.path.join(out, "images", f"{name}_{num}.mat"), img, d)
        if i == 0:
            write_frame(os.path.join(out, "ref", "templatergb.jpg"),
                        os.path.join(out, "ref", "templatedepth.mat"), img, d)
        # frame -> reference:  X_ref = R0^T (R_i X + t_i - t0)
        R = R0.T @ R_wc
        T = (R0.T @ (t_wc - t0)).reshape(3, 1)
        sio.savemat(os.path.join(out, "gt", f"transform_{num}.mat"), {"R": R, "T": T})
        print(f"  {name}_{num}  valid depth {np.mean(np.asarray(d) > 0):.0%}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=45)
    ap.add_argument("--seq", default="both", choices=("sweep", "pan", "both"))
    args = ap.parse_args()
    if args.seq in ("sweep", "both"):
        print("sweep (float32 metres)")
        make_sequence(os.path.join(args.out, "sweep"), "sweep", path_sweep(args.frames), "m", 1)
    if args.seq in ("pan", "both"):
        print("pan (uint16 millimetres)")
        make_sequence(os.path.join(args.out, "pan"), "pan", path_pan(args.frames), "mm", 2)


if __name__ == "__main__":
    main()
