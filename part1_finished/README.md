# PIV Part 1

Submit only main1.py and part1.py. They contain the complete homography
pipeline. The tests, annotation tool and overlay renderers are separate.

Install the dependencies with `python -m pip install -r requirements.txt`.
The optional player-dot renderer also needs torch and torchvision and
downloads pretrained detector weights on first use. Manual clicking requires
an interactive Matplotlib backend such as TkAgg.

## Automatic calibration

Run these commands from this folder. The automatic path reads templateimg.jpg
and courtmodel.mat. The bundled references also contain manual landmarks and
IoU annotations for reproducing the manual evaluation below.

```powershell
$clip = "rally_01"
$ref = "ref/$clip"
$images = "datasets/$clip"
$run = "runs/${clip}_automatic"
python main1.py $ref $images "$run/features" "$run/results"
python tests/test_report.py --results "$run/results" --images $images --features "$run/features" --ref $ref --out "$run/report" --anchor-frame 0
python tests/make_overlay_video.py --results "$run/results" --images $images --ref $ref --out "$run/overlay.mp4" --minimap --fps 25
```

The report saves summary.json, per_frame.csv, court_metrics.png and
temporal_smoothness.png. Frame 0000 is excluded from reported IoU.

## Reproduce the manual-reference experiments

Use the same commands with the following changes.

- Set `$run = "runs/${clip}_manual"` and append `--manual-anchor` to the
  main1.py command. It reads the saved manual court landmarks.
- For the middle-cut clip, set `$clip = "rally_middle_cut"` before assigning
  the paths and use `--fps 30` for the overlay.
- The rally_01 IoU polygons were already in the project. The middle-cut
  polygons are the manual clicks collected for that experiment.

To recollect clicks, run the annotation tool against a copy of the reference
folder. Pass `--anchor-frame 0` and `--frames` with the evaluation frame
numbers. Click the four outside doubles corners in clockwise order from the
top-left. The mouse wheel zooms around the cursor.

For a player-dot overlay, run
`python minimap.py <frames> <results> <ref> <out.mp4> --fps 25`.
