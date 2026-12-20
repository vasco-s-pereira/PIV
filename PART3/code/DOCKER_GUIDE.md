# Running Part 3 (basketball minimap) with Docker

The container runs `run_end_to_end.py`: V9 calibration, then player tracking, then the minimap videos. It needs **no GPU**. Depth is read from cache, so MoGe is not run here.

## 1. What you need

- Docker.
- This folder (the `Dockerfile` sits next to the code and copies it into the image).
- A clip folder with the layout below. It is **not** in the repo, so get it from the group or the VisionIST box.

```text
clip6/
  img1/000001.jpg ...        RGB frames, 1280x720, numbered
  depth/000001.npy ...       one float (H,W) depth array per frame (camera-axis Z)
  intrinsics.json            "views": [{frame_index, intrinsic (3x3, pixels), depth_npy}]
  seqinfo.ini                [Sequence] frameRate=25
  gt/gt.txt                  MOT boxes: frame,id,x,y,w,h,...
```

Filenames and frame indices must match `intrinsics.json` exactly. The same format is described in this folder's `README.md`.

## 2. Build (once)

From this folder:

```bash
docker build -t piv-part3 .
```

## 3. Run

Replace `/path/to/clip6` with where the clip folder is on your machine. The output goes to `./out` on the host.

```bash
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" \
  -v /path/to/clip6:/data:ro \
  -v "$PWD/out:/out" \
  piv-part3 /data /out/clip6_v9 --workers 4
```

What each part does:

| Part | Meaning |
|---|---|
| `-v /path/to/clip6:/data:ro` | Your clip, read-only, visible inside the container as `/data` |
| `-v "$PWD/out:/out"` | Results folder, visible as `/out` and kept after the container exits |
| `--user "$(id -u):$(id -g)"` | Makes the output files yours instead of root's. **Linux only; leave it out on Docker Desktop (Mac/Windows).** |
| `piv-part3` | The image |
| `/data /out/clip6_v9` | The two arguments of `run_end_to_end.py`: clip folder and output folder |
| `--workers 4` | Number of CPU processes for calibration |

The output folder (`/out/clip6_v9`) must be **empty or not exist yet**. Use a new name for each run.

### Common options (appended after the output folder)

- `--consensus --blend 12` is the robustness configuration used in the report (V9+). Plain runs are the original V9.
- `--limit 151` runs only the first 151 frames.
- `--no-video` skips video rendering.
- `--boxes /boxes/gt.txt` uses a box file that is not at `clip/gt/gt.txt`. Mount it with an extra `-v /path/to/boxes:/boxes:ro`.
- `--evaluate` compares predicted IDs with the dataset IDs after inference.
- `--evaluate --team-labels /app/evaluation/visual_team_labels_clip6.json` also checks team clustering. This works only for the Golden State `clip6`; the file is already inside the image.
- `--reuse-calibration /out/clip6_v9/calibration` with a new output folder reruns only the tracker.

Full list: `docker run --rm piv-part3 --help`.

## 4. Results

In `out/clip6_v9/`:

- `minimap/minimap_only.mp4` is the clean court with players (the main deliverable).
- `minimap/minimap.mp4` is the combined view.
- `minimap/tracks.csv` and `minimap/mot_predictions.txt` hold the tracks.
- `report.json` has frame counts, how many homographies were valid, and timings.
- `calibration/` has diagnostics (floor masks, homographies, `court_overlay.mp4`).

Check `report.json`: `finite_homographies` should be close to `frame_count`.

## 5. Without Docker

```bash
python -m pip install -r requirements.txt "opencv-python<5"
python run_end_to_end.py /path/to/clip6 results_v9 --workers 4
```

The `opencv-python<5` pin matters: OpenCV 5 has no `cv2.HOGDescriptor`, and the tracker crashes with `AttributeError`.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Choose an empty output directory` | The output folder already has files. Use a new name. |
| `Permission denied` when deleting `out/` | An earlier run was started without `--user`. Delete with `docker run --rm -v "$PWD:/w" --entrypoint sh piv-part3 -c "rm -rf /w/out"`. |
| `module 'cv2' has no attribute 'HOGDescriptor'` | OpenCV 5 got installed. Rebuild with the Dockerfile as is, or pin `opencv-python<5`. |
| `Missing bounding boxes` | There is no `gt/gt.txt` in the clip. Pass `--boxes`. |
| `Frame filenames must exactly match intrinsics.json indices` | The JPG numbers and `frame_index` values differ (for example a truncated archive). Fix the dataset. |
| `No valid calibrated anchors` | Calibration found no court lines. The clip, depth or intrinsics are wrong, or the view has no court markings. |
| `No such file or directory: /data/...` | The `-v` path is wrong. It must be an absolute path to the folder that contains `img1/`. |

## 7. Limits

- The image was tested on x86 Linux with a synthetic clip, not on the real `clip6`.
- V9 calibration is experimental (see the team's Part 3 report (`../REPORT/part3.pdf`)). The depth maps still need the GPU box.
- `numpy`, `scipy` and `scikit-learn` are not version-pinned.
