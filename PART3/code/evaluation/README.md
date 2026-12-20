# Evaluation and tests used in the report (Sec. 4 of part3.pdf)

Run from this folder after running the pipeline once with and once without the V9+ options:

```bash
python ../run_end_to_end.py CLIP out_v9 --workers 2 --evaluate
python ../run_end_to_end.py CLIP out_v9plus --workers 2 --evaluate --consensus --blend 12
```

| Test | Command |
|---|---|
| feet outside the court, one-frame jumps | `python physical_checks.py CLIP out_v9plus/calibration` |
| results by camera view (Table 5, Fig. 6) | `python per_view.py CLIP out_v9/calibration out_v9plus/calibration --figure steps.png` |
| hand-labelled points (clip6) | `python evaluate_markings.py out_v9plus/calibration/homographies.npz` |
| imperfect detections (Table 6) | `python degrade_boxes.py CLIP/gt/gt.txt drop30.txt drop 0.3 1` then `python ../run_end_to_end.py CLIP out_drop30 --boxes drop30.txt --reuse-calibration out_v9plus/calibration --evaluate --no-video` |
| no label leakage | `python shuffle_ids.py CLIP/gt/gt.txt shuffled.txt`, run the tracker on both box files with `--reuse-calibration` and compare `minimap/mot_predictions.txt` |

`degrade_boxes.py` kinds used in the report: `drop 0.1`, `drop 0.3`, `gap 2`, `jitter 0.05`, `jitter 0.1`, all with seed 1.
