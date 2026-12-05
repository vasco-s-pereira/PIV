# V9 end-to-end basketball analytics

Final product: a clean metric basketball minimap with automatically separated teams and persistent predicted player IDs. V9 calibration is experimental; V8 unrestricted remains the accuracy baseline. Read `handoff.md` for the whole project, references and team task list, and `V9_End_to_End_Report.md` for the fresh integration test.

## Install / run
```bash
python -m pip install -r requirements.txt
python run_end_to_end.py "datasets/clip6" "results_v9" --workers 4
```
Use paths appropriate for your working directory. Input: `img1/`, `depth/`, `intrinsics.json`, `seqinfo.ini`, `gt/gt.txt` (or `--boxes path/to/gt.txt`). Cached depth and pixel-coordinate intrinsics required. No GPU/MoGe inference needed. Empty output directory required.

- `--evaluate`: compare predicted identities with supplied IDs only after inference.
- `--evaluate --team-labels visual_team_labels_clip6.json`: optional evaluation-only labels for the matching Golden State clip, not other games.
- `--limit N`: calibrate and track exactly the first N available frames.
- `--reuse-calibration path/to/calibration`: rerun tracker on compatible exported Hc, without running calibration.
- `--no-video`: skip video rendering.

Main deliverables: `results_v9/minimap/minimap_only.mp4`, `results_v9/minimap/minimap.mp4`, `results_v9/minimap/tracks.csv`, `results_v9/report.json`. Calibration diagnostics are in `results_v9/calibration/`.

Fresh test: recovered 151 frames, 1,163 projected detections, 10 identities (5 per team), IDF1 100%, 0 switches, 100% team agreement on prior visual labels. Randomized annotation IDs and row order produced byte-identical predictions. V9 still has reference-switch calibration jumps and is not full-clip validated. No input dataset is bundled.
