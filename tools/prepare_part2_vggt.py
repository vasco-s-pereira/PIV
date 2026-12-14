#!/usr/bin/env python3
"""Turn a VGGT export into the Part II reference + frame folders.

The streetview and facade folders store resized PNGs, per-view float depth
and a per-view K in intrinsics.json. main2.py expects templatergb.jpg,
templatedepth.mat (depth, K) and somename_NNNN.jpg next to somename_NNNN.mat.

The first view, in numeric order, is the reference. Every view, including
that first one, is also written as a frame. VGGT extrinsics are
camera-from-world; they are converted to the frame-to-reference pose
main2 writes (X_ref = R @ X_frame + T) and saved as vggt_poses.json.
That file is only a diagnostic. Registration does not read it.

    python tools/prepare_part2_vggt.py datasets/streetview datasets/part2/streetview
    python tools/prepare_part2_vggt.py datasets/facade datasets/part2/facade
"""

import argparse
import json
import os
import re

import cv2
import numpy as np
import scipy.io as sio


def view_number(view):
    match = re.search(r"(\d+)", view["file"])
    if match is None:
        raise ValueError(f"view file has no number: {view['file']}")
    return int(match.group(1))


def frame_to_reference(extrinsic, reference):
    """VGGT camera-from-world (3, 4) -> pose that maps this camera into the reference camera."""
    rotation_w2c = extrinsic[:, :3]
    translation_w2c = extrinsic[:, 3:4]
    ref_rotation = reference[:, :3]
    ref_translation = reference[:, 3:4]
    rotation = ref_rotation @ rotation_w2c.T
    translation = ref_translation - rotation @ translation_w2c
    return rotation, translation


def write_rgbd(image_path, depth_path, rgb_out, mat_out, depth, K):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"cannot read {image_path}")
    if image.shape[:2] != depth.shape:
        raise ValueError(f"{image_path} is {image.shape[:2]} but depth is {depth.shape}")
    if not cv2.imwrite(rgb_out, image):
        raise IOError(f"cannot write {rgb_out}")
    sio.savemat(mat_out, {"depth": np.asarray(depth, np.float64), "K": np.asarray(K, np.float64)})


def prepare(source_dir, out_dir):
    with open(os.path.join(source_dir, "intrinsics.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    views = sorted(meta["views"], key=view_number)
    if not views:
        raise ValueError(f"{source_dir} has no views")
    name = os.path.basename(os.path.normpath(out_dir))
    ref_dir = os.path.join(out_dir, "ref")
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    reference = np.asarray(views[0]["extrinsic"], np.float64)
    poses = []
    for index, view in enumerate(views):
        depth = np.load(os.path.join(source_dir, view["depth_npy"]))
        image_path = os.path.join(source_dir, view["image_resized"])
        K = np.asarray(view["intrinsic"], np.float64)
        stem = f"{name}_{index:04d}"
        write_rgbd(
            image_path, view["depth_npy"],
            os.path.join(frames_dir, stem + ".jpg"),
            os.path.join(frames_dir, stem + ".mat"),
            depth, K,
        )
        if index == 0:
            write_rgbd(
                image_path, view["depth_npy"],
                os.path.join(ref_dir, "templatergb.jpg"),
                os.path.join(ref_dir, "templatedepth.mat"),
                depth, K,
            )
        rotation, translation = frame_to_reference(np.asarray(view["extrinsic"], np.float64), reference)
        poses.append({
            "frame": stem,
            "num": f"{index:04d}",
            "file": view["file"],
            "R": rotation.tolist(),
            "T": translation.reshape(3, 1).tolist(),
        })

    with open(os.path.join(out_dir, "vggt_poses.json"), "w", encoding="utf-8") as handle:
        json.dump({"source": meta.get("source"), "frames": poses}, handle, indent=1)
        handle.write("\n")

    first = poses[0]
    last = poses[-1]
    angle = _angle_deg(np.asarray(last["R"]))
    print(f"{name}: {len(views)} views, reference {views[0]['file']} -> {ref_dir}")
    print(f"  frames {first['frame']} .. {last['frame']} in {frames_dir}")
    print(f"  VGGT pose of the last view: {angle:.2f} deg from the reference")
    return len(views)


def _angle_deg(rotation):
    cosine = (np.trace(rotation) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir", help="folder with intrinsics.json, images_resized/ and depth/")
    parser.add_argument("out_dir", help="writes ref/, frames/ and vggt_poses.json here")
    args = parser.parse_args()
    prepare(args.source_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
