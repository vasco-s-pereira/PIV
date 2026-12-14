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

import cv2
import numpy as np
import scipy.io as sio

from part1 import IMG_EXTS, part1, reference_image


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


def process_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    for fname in sorted(os.listdir(input_folder)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() in IMG_EXTS and stem[-1:].isdigit():
            get_keypoints(os.path.join(input_folder, fname),
                          os.path.join(output_folder, stem + ".mat"))


def main():
    parser = argparse.ArgumentParser(description="Extract SIFT features and track homographies")
    parser.add_argument("refdir")
    parser.add_argument("images_dir")
    parser.add_argument("feature_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()

    ref_image, first_frame_ref = reference_image(args.refdir, args.images_dir)
    process_folder(args.images_dir, args.feature_dir)
    if not first_frame_ref:
        get_keypoints(ref_image, os.path.join(args.feature_dir, "templateimg.mat"))
    part1(args.refdir, args.images_dir, args.feature_dir, args.output_dir)


if __name__ == "__main__":
    main()
