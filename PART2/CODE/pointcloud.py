"""
pointcloud.py — dense back-projection, depth cleaning, normals, voxel fusion, PLY.

Everything here is plain numpy (plus scipy's cKDTree for neighbour search).
No point-cloud library is used: the delivery rules forbid packages that
compute 3D transformations or remove outliers for us.

Conventions
-----------
* Depth images are converted once to float32 metres with NaN for every
  invalid pixel (missing, zero, sentinel, saturated, out of range, flying
  pixel at a depth edge). Nothing invalid is ever back-projected.
* Pixel (u, v) = (column, row). Camera frame: x right, y down, z forward.
* A rigid transform (R, T) maps frame points into the reference frame:
      X_ref = R @ X_frame + T          T shaped (3, 1)
  For (N, 3) arrays this is  X @ R.T + T.ravel().
"""

import numpy as np
from scipy.spatial import cKDTree


# ------------------------------------------------------------------------------
# Depth: units and cleaning
# ------------------------------------------------------------------------------
MM_MEDIAN_LIMIT = 250.0   # a float depth whose median exceeds this is in millimetres


def guess_depth_scale(depth_raw):
    """
    Factor that converts a raw depth image to metres.

    Integer images (uint16 Kinect / RealSense style) are millimetres. Float
    images are metres unless their median is above MM_MEDIAN_LIMIT: no indoor
    or street scene has a median range of 250 m, and no scene in millimetres
    has a median range of 25 cm.
    """
    d = np.asarray(depth_raw)
    if np.issubdtype(d.dtype, np.integer):
        return 0.001
    v = d[np.isfinite(d) & (d > 0)]
    if v.size == 0:
        return 1.0
    return 0.001 if float(np.median(v)) > MM_MEDIAN_LIMIT else 1.0


def depth_to_metres(depth_raw, scale, z_max=None, edge_rel=0.05, saturation=None):
    """
    Raw depth -> float32 metres, NaN where the reading cannot be trusted.

    Discarded: non-finite, zero or negative, the integer sentinel (65535 on
    uint16), the sensor's clipping value when it is known (saturation, in raw
    units), anything beyond z_max, and "flying pixels" — pixels whose depth
    jumps by more than edge_rel * z to a 4-neighbour, which a sensor
    interpolates between a foreground edge and the background.

    The largest depth is never discarded just because many pixels share it:
    a wall facing the camera can have every pixel at the same depth, and
    guessing "saturation" from that emptied the whole map.
    """
    d = np.squeeze(np.asarray(depth_raw))
    valid = np.isfinite(d) & (d > 0)
    if np.issubdtype(d.dtype, np.integer):
        valid &= d != np.iinfo(d.dtype).max
    z = np.where(valid, d, 0).astype(np.float32) * np.float32(scale)
    z[~valid] = np.nan

    if saturation is not None:
        z[d == saturation] = np.nan
    if z_max is not None:
        z[z > z_max] = np.nan

    if edge_rel is not None and edge_rel > 0:
        jump = np.zeros_like(z)
        for dy, dx in ((0, 1), (1, 0)):
            a = z[: z.shape[0] - dy, : z.shape[1] - dx]
            b = z[dy:, dx:]
            diff = np.abs(a - b)
            diff[~np.isfinite(diff)] = 0.0       # a NaN neighbour is not an edge
            ja = jump[: z.shape[0] - dy, : z.shape[1] - dx]
            jb = jump[dy:, dx:]
            np.maximum(ja, diff, out=ja)
            np.maximum(jb, diff, out=jb)
        with np.errstate(invalid="ignore"):
            z[jump > edge_rel * z] = np.nan
    return z


# ------------------------------------------------------------------------------
# Back-projection
# ------------------------------------------------------------------------------
def backproject(depth_m, K, rgb=None, stride=1):
    """
    Back-project every valid pixel:  X = Z * K^-1 [u, v, 1]^T.

    depth_m is float metres with NaN for invalid pixels (see depth_to_metres).
    stride > 1 keeps one pixel in stride x stride (fast previews).
    Returns xyz (N, 3) float32 in the camera frame and, when rgb is given,
    colours (N, 3) uint8 of the same pixels.
    """
    K = np.asarray(K, dtype=np.float64)
    z = depth_m[::stride, ::stride]
    h, w = z.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * stride
    v = v * stride
    ok = np.isfinite(z)
    zz = z[ok].astype(np.float64)
    x = (u[ok] - K[0, 2]) * zz / K[0, 0]
    y = (v[ok] - K[1, 2]) * zz / K[1, 1]
    xyz = np.column_stack((x, y, zz)).astype(np.float32)
    if rgb is None:
        return xyz, None
    col = np.asarray(rgb)[::stride, ::stride][ok]
    return xyz, col.astype(np.uint8)


def transform(xyz, R, T):
    """Apply X -> R X + T to an (N, 3) array."""
    return (np.asarray(xyz, np.float64) @ np.asarray(R).T
            + np.asarray(T, np.float64).reshape(1, 3))


# ------------------------------------------------------------------------------
# Voxels
# ------------------------------------------------------------------------------
_OFF = np.int64(1 << 20)          # +-1M voxels per axis


def voxel_keys(xyz, voxel):
    """One int64 key per point: the voxel it falls in (21 bits per axis)."""
    ijk = np.floor(np.asarray(xyz, np.float64) / voxel).astype(np.int64) + _OFF
    ijk = np.clip(ijk, 0, (1 << 21) - 1)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def voxel_downsample(xyz, voxel, *attrs):
    """
    Average all points (and per-point attributes) that share a voxel.

    Returns the centroids (M, 3) followed by the averaged attributes, in the
    same order they were passed. Attributes come back as float64.
    """
    xyz = np.asarray(xyz, np.float64)
    if len(xyz) == 0:
        return (xyz,) + tuple(np.asarray(a, np.float64) for a in attrs)
    keys = voxel_keys(xyz, voxel)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = [_group_mean(xyz, inv, cnt)]
    for a in attrs:
        out.append(_group_mean(np.asarray(a, np.float64), inv, cnt))
    return tuple(out)


def _group_mean(values, inv, cnt):
    m = len(cnt)
    out = np.empty((m, values.shape[1]), np.float64)
    for c in range(values.shape[1]):
        out[:, c] = np.bincount(inv, weights=values[:, c], minlength=m) / cnt
    return out


class VoxelFusion:
    """
    Incremental voxel-grid fusion of coloured clouds.

    Every voxel stores the running sum of the positions and colours of the
    points that fell in it, and their count; the output point is the average.
    This is the duplicate removal: two frames seeing the same surface patch
    produce one point, not two, and the depth noise of the frames averages out.

    Frames are buffered and merged in batches so the cost stays linear.
    """

    def __init__(self, voxel, batch=8):
        self.voxel = float(voxel)
        self.batch = batch
        self.keys = np.zeros(0, np.int64)
        self.sum_xyz = np.zeros((0, 3), np.float64)
        self.sum_rgb = np.zeros((0, 3), np.float64)
        self.count = np.zeros(0, np.float64)
        self._pending = []
        self.points_in = 0
        self.per_frame = {}          # name -> (points in, voxels touched)

    def add(self, name, xyz_ref, rgb):
        if len(xyz_ref) == 0:
            self.per_frame[name] = (0, 0)
            return
        k = voxel_keys(xyz_ref, self.voxel)
        uk, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        sx = np.stack([np.bincount(inv, weights=xyz_ref[:, c], minlength=len(uk))
                       for c in range(3)], axis=1)
        sc = np.stack([np.bincount(inv, weights=rgb[:, c].astype(np.float64), minlength=len(uk))
                       for c in range(3)], axis=1)
        self._pending.append((uk, sx, sc, cnt.astype(np.float64)))
        self.points_in += len(xyz_ref)
        self.per_frame[name] = (int(len(xyz_ref)), int(len(uk)))
        if len(self._pending) >= self.batch:
            self._merge()

    def _merge(self):
        if not self._pending:
            return
        keys = np.concatenate([self.keys] + [p[0] for p in self._pending])
        sx = np.concatenate([self.sum_xyz] + [p[1] for p in self._pending])
        sc = np.concatenate([self.sum_rgb] + [p[2] for p in self._pending])
        n = np.concatenate([self.count] + [p[3] for p in self._pending])
        self._pending = []
        uk, inv = np.unique(keys, return_inverse=True)
        inv = inv.ravel()
        m = len(uk)
        self.keys = uk
        self.sum_xyz = np.stack([np.bincount(inv, weights=sx[:, c], minlength=m) for c in range(3)], axis=1)
        self.sum_rgb = np.stack([np.bincount(inv, weights=sc[:, c], minlength=m) for c in range(3)], axis=1)
        self.count = np.bincount(inv, weights=n, minlength=m)

    def result(self, max_points=None):
        """
        Fused cloud as (xyz float64 (M,3), rgb uint8 (M,3), voxel used).

        If the cloud has more than max_points, it is re-voxelised with a
        voxel 1.25x larger until it fits (weighted by the original counts).
        """
        self._merge()
        xyz = self.sum_xyz / self.count[:, None]
        rgb = self.sum_rgb / self.count[:, None]
        voxel = self.voxel
        w = self.count
        while max_points is not None and len(xyz) > max_points:
            voxel *= 1.25
            k = voxel_keys(xyz, voxel)
            uk, inv = np.unique(k, return_inverse=True)
            inv = inv.ravel()
            m = len(uk)
            ww = np.bincount(inv, weights=w, minlength=m)
            xyz = np.stack([np.bincount(inv, weights=xyz[:, c] * w, minlength=m) for c in range(3)], 1) / ww[:, None]
            rgb = np.stack([np.bincount(inv, weights=rgb[:, c] * w, minlength=m) for c in range(3)], 1) / ww[:, None]
            w = ww
        rgb8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        return xyz, rgb8, voxel


# ------------------------------------------------------------------------------
# Normals (PCA of the k nearest neighbours)
# ------------------------------------------------------------------------------
def estimate_normals(xyz, k=16, tree=None, viewpoint=(0.0, 0.0, 0.0)):
    """
    Unit normal of every point: the eigenvector of the smallest eigenvalue
    of the covariance of its k nearest neighbours, flipped to face viewpoint.

    Also returns the "flatness" lambda_min / (lambda_1+lambda_2+lambda_3),
    near 0 on a plane and up to 1/3 on scattered points.
    """
    xyz = np.asarray(xyz, np.float64)
    n = len(xyz)
    if n < 3:
        return np.zeros((n, 3)), np.ones(n)
    k = min(k, n)
    if tree is None:
        tree = cKDTree(xyz)
    _, idx = tree.query(xyz, k=k)
    nb = xyz[idx]                                   # (n, k, 3)
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    evals, evecs = np.linalg.eigh(cov)             # ascending eigenvalues
    normals = evecs[:, :, 0]
    to_view = np.asarray(viewpoint, np.float64)[None, :] - xyz
    flip = np.einsum("ij,ij->i", normals, to_view) < 0
    normals[flip] *= -1
    flat = evals[:, 0] / np.maximum(evals.sum(axis=1), 1e-30)
    return normals, flat


# ------------------------------------------------------------------------------
# PLY output (binary little endian, opens in MeshLab / CloudCompare)
# ------------------------------------------------------------------------------
def write_ply(path, xyz, rgb):
    xyz = np.asarray(xyz, np.float32)
    rgb = np.asarray(rgb, np.uint8)
    n = len(xyz)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def read_ply(path):
    """Reader for the files write_ply produces (used by the checks)."""
    with open(path, "rb") as f:
        n = None
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        rec = np.frombuffer(f.read(), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                              ("r", "u1"), ("g", "u1"), ("b", "u1")], count=n)
    xyz = np.column_stack((rec["x"], rec["y"], rec["z"])).astype(np.float64)
    rgb = np.column_stack((rec["r"], rec["g"], rec["b"]))
    return xyz, rgb
