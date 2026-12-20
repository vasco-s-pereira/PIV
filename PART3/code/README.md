# PIV 2026 Part III: metric minimap of basketball players (group 07)

Turns an NBA broadcast clip into a top-down minimap of the court in metres, with each
player at his floor position, coloured by team and with a persistent ID. The method and
all results are in `part3.pdf`.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
# original pipeline (V9)
python run_end_to_end.py path/to/clip results --workers 2

# with the robustness options used in the report (V9+)
python run_end_to_end.py path/to/clip results --workers 2 --consensus --blend 12
```

Input folder (SportsMOT layout): `img1/` (frames), `depth/` (cached MoGe depth),
`intrinsics.json` (pixel intrinsics), `seqinfo.ini` and `gt/gt.txt` (player boxes;
another box file can be given with `--boxes`). MoGe is run beforehand on the course
server, so no GPU is needed here. The output folder must be empty.

Main outputs:

- `results/minimap/minimap.mp4` and `minimap_only.mp4`: broadcast with the court and the minimap
- `results/minimap/tracks.csv`: court position, team and ID of every player in every frame
- `results/calibration/homographies/`: one image-to-court homography per frame
- `results/report.json`: calibration and tracking summary

Options:

- `--consensus`: drop anchors that disagree with their neighbours and add long-range links
- `--blend N`: spread each anchor change over 2N+1 frames instead of a one-frame jump
- `--reuse-calibration results/calibration`: rerun only the tracker
- `--limit N`: use only the first N frames
- `--no-video`: skip the videos
- `--evaluate [--team-labels evaluation/visual_team_labels_clip6.json]`: compare with the annotation IDs
  (and team labels) after inference; they are never read before

## Files

The pipeline files stay in one folder because they import each other.

Pipeline:

| File | What it does |
|---|---|
| `run_end_to_end.py` | entry point: calibration, then tracking |
| `run_v9.py` | calibration of every frame (image to court homography) |
| `geometry.py` | back-projection, 3D floor plane, rectification, projection |
| `graphics.py` | finds static broadcast graphics (score box, logos) |
| `register.py` | floor-only SIFT/RootSIFT matching and RANSAC homographies, held-out errors |
| `calibration.py` | court model, line-family court fit and its score |
| `local.py` | anchor calibration on the rectified floor |
| `propagate.py` | links to anchors, anchor consensus, Viterbi path, blending, gap bridging |
| `io_utils.py` | reading clips, exporting homographies and videos |
| `run_minimap.py`, `minimap_tracker.py` | foot points on the court, teams (HSV + k-means), Kalman + Hungarian tracking, offline linking, minimap video |
| `courtmodel.mat` | NBA court model (28.65 m x 15.24 m) |

Evaluation and tests (`evaluation/`, not used to compute the minimap; commands in
`evaluation/README.md`):

| File | What it does |
|---|---|
| `evaluate_markings.py` | error of the court overlay on hand-labelled clip6 points and lines |
| `landmarks_clip6.csv`, `boundary_labels.csv` | the hand labels |
| `visual_team_labels_clip6.json` | team of each annotated player in clip6 |
| `physical_checks.py` | feet outside the court and one-frame jumps, without labels |
| `per_view.py` | results by camera view (left basket, centre court, right basket) |
| `degrade_boxes.py` | missed boxes, occlusion gaps and box noise for the tracker test |
| `shuffle_ids.py` | shuffles the annotation IDs to check they are not used in inference |
