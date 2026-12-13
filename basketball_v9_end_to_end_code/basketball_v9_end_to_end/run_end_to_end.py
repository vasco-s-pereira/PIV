"""V9 calibration -> player minimap. Cached depth; CPU only.

Runs the two tested modules sequentially. Keeps frame indices unchanged and
restricts tracker inputs to exactly the frames exported by calibration.
"""
import argparse
import configparser
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np


def run(cmd):
    print("Running:", subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def frame_index(name):
    return int(Path(name).stem)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--boxes", type=Path, help="MOT annotations/detections; default clip/gt/gt.txt")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    p.add_argument("--anchor-step", type=int, default=15)
    p.add_argument("--radius", type=int, default=60)
    p.add_argument("--tolerance", type=float, default=.22)
    p.add_argument("--blend", type=int, default=0, help="Cross-fade half-width at reference switches (0 = original V9)")
    p.add_argument("--consensus", action=argparse.BooleanOptionalAction, default=True,
                   help="Drop anchors that disagree with their neighbours. On by default; --no-consensus is original V9")
    p.add_argument("--scale-consensus", type=float, default=0, help="Depth-scale consensus tolerance, e.g. 0.2 (0 = original V9)")
    p.add_argument("--no-graphics", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--evaluate", action="store_true", help="Use reference IDs only after prediction")
    p.add_argument("--team-labels", type=Path, help="Evaluation-only JSON: reference ID -> 0/1")
    p.add_argument("--max-gap-seconds", type=float, default=6.)
    p.add_argument("--reuse-calibration", type=Path,
                   help="Optional existing calibration output (for tracker-only experiments)")
    a = p.parse_args()
    clip, out = a.clip.resolve(), a.out.resolve()
    boxes = (a.boxes or clip/"gt"/"gt.txt").resolve()
    if not boxes.is_file(): p.error(f"Missing bounding boxes: {boxes}")
    if a.team_labels and not a.evaluate: p.error("--team-labels requires --evaluate")
    if a.team_labels and not a.team_labels.is_file(): p.error("Missing team-label JSON")
    if a.reuse_calibration and a.limit is not None: p.error("--limit only applies to a fresh calibration")
    if a.limit is not None and a.limit < 1: p.error("--limit must be positive")
    if a.max_gap_seconds <= 0: p.error("--max-gap-seconds must be positive")
    if out.exists() and any(out.iterdir()): p.error("Choose an empty output directory")
    meta = json.loads((clip/"intrinsics.json").read_text())
    images = clip/meta.get("frames_dir", "img1")
    files = sorted((x for x in images.glob("*.jpg") if x.stem.isdigit()), key=lambda x:int(x.stem))
    if not files: p.error("No numbered RGB JPGs")
    by_name = {x.name:x for x in files}
    all_ids = {frame_index(x.name) for x in files}
    if len(all_ids) != len(files): p.error("Duplicate frame numbers")
    cfg = configparser.ConfigParser(); cfg.read(clip/"seqinfo.ini")
    fps = cfg.getfloat("Sequence", "frameRate", fallback=25.)
    if fps <= 0: p.error("Invalid FPS")
    # Validate geometry only. Do not interpret the supplied identity column here.
    with boxes.open(newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(x.strip() for x in r)]
    try:
        box_frames = [int(float(r[0])) for r in rows]
        if any(len(r)<6 or float(r[0])!=k for r,k in zip(rows,box_frames)):
            raise ValueError("Invalid MOT rows")
    except (ValueError, IndexError) as e:
        p.error(f"Invalid MOT file: {e}")
    # Allow annotations for a longer source clip: only exact matching indices are used.
    if not all_ids.intersection(box_frames): p.error("No boxes match the RGB frame numbers")
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    t = time.perf_counter()
    if a.reuse_calibration:
        cal = a.reuse_calibration.resolve()
    else:
        cal = out/"calibration"
        cmd = [sys.executable, here/"run_v9.py", clip, cal, "--workers", a.workers,
               "--anchor-step", a.anchor_step, "--radius", a.radius, "--tolerance", a.tolerance,
               "--blend", a.blend, "--scale-consensus", a.scale_consensus,
               "--consensus" if a.consensus else "--no-consensus"]
        if a.limit is not None: cmd += ["--limit", a.limit]
        if a.no_graphics: cmd += ["--no-graphics"]
        if a.no_video: cmd += ["--no-video"]
        run(cmd)
    calibration_elapsed = time.perf_counter()-t
    with np.load(cal/"homographies.npz", allow_pickle=False) as data:
        names = [str(x) for x in data["frame_names"]]
        H = data["Hc"]
    if not names or len(set(names)) != len(names) or H.shape != (len(names),3,3):
        raise RuntimeError("Invalid calibration manifest")
    if not set(names).issubset(by_name): raise RuntimeError("Calibration/RGB filenames do not match")
    if [frame_index(n) for n in names] != sorted(frame_index(n) for n in names):
        raise RuntimeError("Calibration frame order is not increasing")
    if any(not (cal/"homographies"/f"homography_{Path(n).stem}.mat").is_file() for n in names):
        raise RuntimeError("Missing exported homography file")
    selected = {frame_index(n) for n in names}
    keep = [r for r,k in zip(rows,box_frames) if k in selected]
    if not keep: raise RuntimeError("No detections in calibrated frame range")
    # Only link selected RGBs; copying is a portability fallback (Windows/cross-volume).
    # All rows for these frames are retained, including detections on invalid Hc.
    track_out = out/"minimap"
    t2 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="v9_tracker_",dir=out) as d:
        tmp = Path(d); rgb = tmp/"img1"; rgb.mkdir()
        for name in names:
            try: os.link(by_name[name],rgb/name)
            except OSError: shutil.copy2(by_name[name],rgb/name)
        selected_boxes = tmp/"boxes.txt"
        with selected_boxes.open("w",newline="") as f: csv.writer(f).writerows(keep)
        cmd = [sys.executable,here/"run_minimap.py",rgb,cal/"homographies",selected_boxes,track_out,
               "--fps",fps,"--max-gap-seconds",a.max_gap_seconds]
        if a.evaluate: cmd += ["--evaluate"]
        if a.team_labels: cmd += ["--team-labels",a.team_labels.resolve()]
        if a.no_video: cmd += ["--no-video"]
        run(cmd)
    report = {
        "clip":str(clip), "boxes":str(boxes), "calibration_source":str(cal),
        "reused_calibration":bool(a.reuse_calibration), "fps":fps,
        "frame_count":len(names),"frame_first":frame_index(names[0]),"frame_last":frame_index(names[-1]),
        "finite_homographies":int(np.isfinite(H).all(axis=(1,2)).sum()),
        "input_box_rows":len(rows),"selected_box_rows":len(keep),"excluded_box_rows":len(rows)-len(keep),
        "calibration_wall_s":calibration_elapsed,"tracker_wall_s":time.perf_counter()-t2,
        "wall_s":time.perf_counter()-t, "tracking":json.loads((track_out/"report.json").read_text())
    }
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
