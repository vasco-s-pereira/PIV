#!/usr/bin/env python3
"""
Usage:
    python main1.py path_to_refdir path_images_dir path_feature_dir path_output_dir

1. Extracts SIFT features (pivist/features format) from refdir/templateimg.jpg (or the first numbered frame if absent) and from
   every image in path_images_dir, saving one .mat per image in path_feature_dir:
       {"kp": (2 + 128, N) float32}   row 0 = x, row 1 = y, rows 2..129 = descriptor
2. Calls part1(refdir, images_dir, feature_dir, output_dir).
"""
import os
import argparse
import shutil

import cv2
import numpy as np
import scipy.io as sio

from part1 import knn_batched_two_way, part1, reference_image

EXTS = (".jpg", ".jpeg", ".png")


def get_keypoints(impath, outkp_path):
    """SIFT keypoints + descriptors of one image, saved as {'kp': (130, N)}."""
    # Decode bytes instead of passing Unicode paths to OpenCV on Windows.
    with open(impath, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if im is None:
        raise ValueError(f"Failed to read {impath}")
    imrgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    kp, des = cv2.SIFT_create().detectAndCompute(imrgb, None)
    if des is None:                                   # image without keypoints
        combined = np.zeros((130, 0), dtype=np.float32)
    else:
        xy = np.array([k.pt for k in kp], dtype=np.float32).T
        combined = np.concatenate((xy, des.T), axis=0)
    sio.savemat(outkp_path, {"kp": combined})


def knn_flann_two_way(des1, des2, mutual_check=True):
    """Approximate Euclidean search with FLANN's randomized KD-trees."""
    source = np.ascontiguousarray(des1, dtype=np.float32)
    target = np.ascontiguousarray(des2, dtype=np.float32)
    index_params = dict(algorithm=1, trees=4)
    search_params = dict(checks=64)
    target_index = cv2.flann_Index(target, index_params)
    indices, distances = target_index.knnSearch(source, 2, params=search_params)
    reverse = None
    if mutual_check:
        source_index = cv2.flann_Index(source, index_params)
        reverse, _ = source_index.knnSearch(target, 1, params=search_params)
        reverse = reverse[:, 0]
    return distances, indices, reverse


def main():
    parser = argparse.ArgumentParser(description="Extract SIFT features and track homographies")
    parser.add_argument("refdir")
    parser.add_argument("images_dir")
    parser.add_argument("feature_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--matcher", choices=["exact", "flann"], default="exact")
    args = parser.parse_args()
    refdir, images_dir = args.refdir, args.images_dir
    feature_dir, output_dir = args.feature_dir, args.output_dir
    os.makedirs(feature_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    ref_image, first_frame_ref = reference_image(refdir, images_dir)
    print(f"[main1] reference: {ref_image}")

    # sequence -> seqname_NNNN.mat
    for fname in sorted(os.listdir(images_dir)):
        if fname.lower().endswith(EXTS) and os.path.isfile(os.path.join(images_dir, fname)):
            get_keypoints(os.path.join(images_dir, fname),
                          os.path.join(feature_dir, os.path.splitext(fname)[0] + ".mat"))

    # Reference -> templateimg.mat. Reuse the first frame's features if needed.
    ref_mat = os.path.join(feature_dir, "templateimg.mat")
    if first_frame_ref:
        first_mat = os.path.join(feature_dir, os.path.splitext(os.path.basename(ref_image))[0] + ".mat")
        shutil.copyfile(first_mat, ref_mat)
    else:
        get_keypoints(ref_image, ref_mat)

    matcher = knn_flann_two_way if args.matcher == "flann" else knn_batched_two_way
    part1(refdir, images_dir, feature_dir, output_dir, matcher=matcher)


if __name__ == "__main__":
    main()
