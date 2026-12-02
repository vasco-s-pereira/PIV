#!/usr/bin/env python3
"""
Uso:
    python main1.py path_to_refdir path_images_dir path_feature_dir path_output_dir

O que faz:
  1. Extrai SIFT de refdir/templateimg.jpg e de todas as imagens de path_images_dir.
  2. Grava um .mat por imagem em path_feature_dir, no formato do pivist/features:
         {"kp": (2 + 128, N) float32}   linha 0 = x, linha 1 = y, linhas 2..129 = descritor
     As features do template ficam em path_feature_dir/templateimg.mat.
  3. Chama part1(refdir, images_dir, feature_dir, output_dir).

Extração: por omissão usa cv2.SIFT_create() com os parâmetros por omissão, que são
exatamente os do pivist/features e da caixa do VisionIST. Se o cv2 não existir,
usa a caixa do VisionIST no endereço PIV_FEATURES_BOX (por omissão localhost:9071).

Ficheiros de features já existentes e mais recentes que a imagem não são
recalculados (útil para correr o part1 várias vezes). Para forçar: PIV_FORCE_FEATURES=1.
"""
import os
import re
from itertools import combinations

import numpy as np
from scipy.io import loadmat, savemat

import part1 as tracking
from part1 import apply_homography, dlt_homography, part1

IMG_EXTS = (".jpg", ".jpeg", ".png")
TEMPLATE_STEM = "templateimg"
BOX_ADDR = os.environ.get("PIV_FEATURES_BOX", "localhost:9071")
FORCE = os.environ.get("PIV_FORCE_FEATURES", "0") == "1"
BATCH = 16

# Mesmos valores que o cv2.SIFT_create() usa por omissão (e que o enunciado indica).
SIFT_PARAMS = {
    "nfeatures": 0,
    "n_octave_layers": 3,
    "contrast_threshold": 0.04,
    "edge_threshold": 10,
    "sigma": 1.6,
    "draw": False,
    "mat": False,
}


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------
def frame_number(stem):
    """Número NNNN no fim do nome (somename_NNNN). None se não houver."""
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def list_images(images_dir):
    """Imagens da sequência ordenadas pelo número de frame (não pela ordem alfabética)."""
    names = [f for f in os.listdir(images_dir) if f.lower().endswith(IMG_EXTS)]
    names.sort(key=lambda f: (frame_number(os.path.splitext(f)[0]) is None,
                              frame_number(os.path.splitext(f)[0]) or 0, f))
    return [os.path.join(images_dir, f) for f in names]


def find_template(refdir):
    for ext in IMG_EXTS:
        p = os.path.join(refdir, TEMPLATE_STEM + ext)
        if os.path.isfile(p):
            return p
    raise SystemExit(f"Não encontrei {TEMPLATE_STEM}.jpg em {refdir}")


def kp_matrix(points_xy, descriptors):
    """Monta a matriz (130, N) float32 do formato pivist/features. N pode ser 0."""
    if descriptors is None or len(points_xy) == 0:
        return np.zeros((130, 0), dtype=np.float32)
    xy = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2).T
    des = np.asarray(descriptors, dtype=np.float32).T
    return np.concatenate((xy, des), axis=0)


def is_up_to_date(img_path, mat_path):
    return (not FORCE and os.path.isfile(mat_path)
            and os.path.getmtime(mat_path) >= os.path.getmtime(img_path))


# ---------------------------------------------------------------------------
# Extratores
# ---------------------------------------------------------------------------
class Cv2Sift:
    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.sift = cv2.SIFT_create()

    def __call__(self, img_path):
        im = self.cv2.imread(img_path)
        if im is None:
            raise IOError(f"não consegui ler {img_path}")
        # Igual ao pivist/features: converte para RGB antes do SIFT.
        imrgb = self.cv2.cvtColor(im, self.cv2.COLOR_BGR2RGB)
        kp, des = self.sift.detectAndCompute(imrgb, None)
        return kp_matrix([k.pt for k in kp], des)


def extract_with_box(jobs):
    """jobs = [(img_path, mat_path)]. Usa a caixa de features do VisionIST."""
    from visionist_client import Visionist
    import pathlib
    box = Visionist(BOX_ADDR)
    for start in range(0, len(jobs), BATCH):
        chunk = jobs[start:start + BATCH]
        paths = [pathlib.Path(p) for p, _ in chunk]
        res = box.run(
            data={"images": paths, "names": [p.stem for p in paths]},
            config={"features": {"command": "extract", "parameters": SIFT_PARAMS}},
        )
        kp = res.fields["keypoints"]          # (n, 130, N) com padding de zeros
        counts = res.fields["counts"]         # (n,) número real de keypoints
        for i, (img_path, mat_path) in enumerate(chunk):
            n = int(counts[i])
            savemat(mat_path, {"kp": np.asarray(kp[i, :, :n], dtype=np.float32)})
            print(f"  {os.path.basename(img_path)}: {n} keypoints")


def extract_features(jobs):
    todo = [(p, m) for p, m in jobs if not is_up_to_date(p, m)]
    print(f"[main1] features: {len(jobs) - len(todo)} em cache, {len(todo)} a calcular")
    if not todo:
        return
    try:
        sift = Cv2Sift()
    except ImportError:
        print(f"[main1] cv2 indisponível, a usar a caixa VisionIST em {BOX_ADDR}")
        extract_with_box(todo)
        return
    for k, (img_path, mat_path) in enumerate(todo, 1):
        kp = sift(img_path)
        savemat(mat_path, {"kp": kp})
        if k % 25 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  {os.path.basename(img_path)}: {kp.shape[1]} keypoints")


# ---------------------------------------------------------------------------
def opencv_knn(query, database):
    """Exact L2 neighbours and reverse nearest neighbours for RootSIFT."""
    import cv2
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    query = np.ascontiguousarray(query, dtype=np.float32)
    database = np.ascontiguousarray(database, dtype=np.float32)
    indices = np.full((len(query), 2), -1, dtype=np.int64)
    distances = np.full((len(query), 2), np.inf, dtype=np.float32)
    reverse = np.full(len(database), -1, dtype=np.int64)
    if len(query) and len(database):
        for neighbours in matcher.knnMatch(query, database, k=min(2, len(database))):
            for rank, match in enumerate(neighbours):
                indices[match.queryIdx, rank] = match.trainIdx
                distances[match.queryIdx, rank] = match.distance
        for neighbours in matcher.knnMatch(database, query, k=1):
            for match in neighbours:
                reverse[match.queryIdx] = match.trainIdx
    return indices, distances, reverse


def line_candidates(mask):
    """Deduplicate Hough segments by their positions at two probe coordinates."""
    import cv2

    h, w = mask.shape
    segments = cv2.HoughLinesP(mask, 1, np.pi / 360, 45,
                               minLineLength=int(w * .075), maxLineGap=int(w * .035))
    groups = [[], []]
    if segments is None:
        return groups
    vectors = segments.reshape(-1, 2, 2)
    lengths = np.linalg.norm(vectors[:, 1] - vectors[:, 0], axis=1)
    for i in np.argsort(lengths)[::-1]:
        a, b = vectors[i]
        dx, dy = b - a
        if abs(dy) < .22 * abs(dx):
            group = 0
            probe = a[1] + (np.array([.25, .75]) * w - a[0]) * dy / dx
        elif abs(dy) > .42 * abs(dx):
            group = 1
            probe = a[0] + (np.array([.35, .8]) * h - a[1]) * dx / dy
        else:
            continue
        if len(groups[group]) >= 12 or any(np.max(abs(probe - p)) < 9 for p, _ in groups[group]):
            continue
        groups[group].append((probe, np.cross([*a, 1.], [*b, 1.])))
    return [[line for _, line in group] for group in groups]


def detect_anchor(template, model_path):
    """Fit the known court layout and require support from interior markings."""
    import cv2

    image = cv2.imread(str(template))
    if image is None:
        raise ValueError(f"Cannot read reference image: {template}")
    points = np.asarray(loadmat(str(model_path))["pts"], dtype=float)
    if points.shape == (2, 14):
        points = points.T
    if points.shape != (14, 2):
        raise ValueError("Automatic calibration expects the 14-point tennis model")
    outer = points[[0, 1, 3, 2]]
    # The internal markings validate a hypothesis independently of its four sides.
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7),
             (8, 9), (10, 11), (12, 13)]
    t = np.linspace(.08, .92, 40)[:, None]
    samples = np.vstack([(1-t)*points[a]+t*points[b] for a, b in pairs])
    original_h, original_w = image.shape[:2]
    w = min(original_w, 960)
    h = round(original_h * w / original_w)
    image = cv2.resize(image, (w, h))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((13, 13), np.uint8))
    mask = ((bright > 18) & (hsv[..., 1] < 95) & (hsv[..., 2] > 115)).astype(np.uint8)
    horizontal, vertical = line_candidates(mask)
    distance = cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)
    best = None
    best_score = 0.
    for top, bottom in combinations(horizontal, 2):
        if -top[2]/top[1] > -bottom[2]/bottom[1]:
            top, bottom = bottom, top
        for left, right in combinations(vertical, 2):
            intersections = np.cross([top, top, bottom, bottom], [left, right, right, left])
            if np.any(abs(intersections[:, 2]) < 1e-8):
                continue
            quad = intersections[:, :2]/intersections[:, 2:]
            if quad[2, 0] < quad[3, 0]:
                quad = quad[[1, 0, 3, 2]]
            if (quad[1, 0]-quad[0, 0] < .14*w or quad[2, 0]-quad[3, 0] < .25*w
                    or min(quad[2:, 1])-max(quad[:2, 1]) < .2*h
                    or np.any(quad < [-.3*w, -.1*h]) or np.any(quad > [1.3*w, 1.3*h])):
                continue
            H = dlt_homography(outer, quad)
            if H is None:
                continue
            uv = apply_homography(H, samples)
            if not np.isfinite(uv).all():
                continue
            x, y = np.rint(uv).astype(int).T
            valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            hits = np.zeros(len(samples), dtype=bool)
            hits[valid] = distance[y[valid], x[valid]] <= 3
            support = hits.reshape(-1, len(t)).mean(axis=1)
            if np.count_nonzero(support[4:] >= .55) < 3:
                continue
            score = float(support.mean())
            if score > best_score:
                best, best_score = H, score
    if best is None or best_score < .55:
        raise ValueError("Court layout could not be verified from visible markings")
    print(f"[main1] automatic court reference: line support {best_score:.1%}")
    return np.linalg.inv(np.diag([original_w/w, original_h/h, 1.]) @ best)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Part 1: Planar tracking")
    for name in ("refdir", "images_dir", "feature_dir", "output_dir"):
        parser.add_argument(name)
    parser.add_argument("--manual-anchor", action="store_true",
                        help="Use saved reference clicks for reproducing manual-anchor results")
    args = parser.parse_args()
    refdir, images_dir, feature_dir, output_dir = args.refdir, args.images_dir, args.feature_dir, args.output_dir
    try:
        import cv2
    except ImportError:
        pass  # part1 retains its NumPy matcher.
    else:
        tracking.descriptor_knn = opencv_knn

    os.makedirs(feature_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    images = list_images(images_dir)
    if not images:
        raise SystemExit(f"Não há imagens em {images_dir}")

    template = find_template(refdir)
    jobs = [(template, os.path.join(feature_dir, TEMPLATE_STEM + ".mat"))]
    jobs += [(p, os.path.join(feature_dir, os.path.splitext(os.path.basename(p))[0] + ".mat"))
             for p in images]
    extract_features(jobs)

    try:
        if args.manual_anchor:
            anchor = tracking.load_court_anchor(refdir, images_dir, output_dir)
        else:
            anchor = detect_anchor(template, os.path.join(refdir, "courtmodel.mat"))
    except (ImportError, OSError, ValueError, KeyError) as error:
        if args.manual_anchor:
            parser.error(f"Cannot load manual reference landmarks: {error}")
        print(f"[main1] court calibration unavailable: {error}")
        anchor = None
    part1(refdir, images_dir, feature_dir, output_dir, H_ref_to_court=anchor)


if __name__ == "__main__":
    main()
