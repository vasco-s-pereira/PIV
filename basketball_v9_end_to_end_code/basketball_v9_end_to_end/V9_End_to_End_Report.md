# V9 end-to-end integration — test report

## Scope and reproducibility

Executed `python run_end_to_end.py /mnt/data/v9_integration_input /mnt/data/v9_end_to_end_results --workers 4 --evaluate --team-labels visual_team_labels_clip6.json` using the released V9 calibration implementation plus the unchanged existing tracker algorithms. Integration adds a one-command wrapper and a clean minimap-only video. No new calibration corrections, smoothing, player-box masking or tracking model changes.

The original `clip6.zip` is truncated and has no readable central directory. Recovered and CRC-checked 151 complete pairs (frames 1–151, 1280×720) from ZIP local entries; every RGB file was byte-identical to the corresponding original `run.zip` frame. Intrinsics restored from the saved V8 cache by reversing the 0.5 image scale. FPS 25 from the prior experiment. The matching original `gt.txt` contains 5,715 rows for 651 frames; the runner filtered it to exactly the 1,163 rows in the selected frame range. No predictions for unrecovered frames. Source data not bundled; obtain the complete dataset from the group.

## Fresh calibration results

All 151 frames have finite absolute homographies. 11/11 candidate references fitted; 1,021 direct links; selected anchors 1, 91 and 121 with switches at frames 45 and 103. All newly generated Hc matrices were numerically identical to the previous V9 direct result (max element difference 0).

| Metric (640×360 evaluation coordinates) | Result |
|---|---:|
| Approximate landmark median / mean / max (8 observations) | 4.74 / 7.51 / 18.50 px |
| Right baseline median (5 observations) | 3.55 px |
| Far sideline median (7 observations) | 2.74 px |
| Common held-out SIFT median / P95 (6,820 correspondences, 43 pairs) | 0.359 / 10.91 px |
| Runner's own held-out median / P95 (7,877 correspondences, 48 pairs) | 0.355 / 8.51 px |

Do not compare the two P95 values as if they were measured on the same observations. These are development labels and correspondence-consistency proxies, not independent metric ground truth.

## Minimap and tracking

| Metric | Result |
|---|---:|
| Projected observations | 1,163 / 1,163 |
| Predicted persistent identities | 10 |
| Initial tracklets / final tracks | 10 / 10 |
| IDF1 (supplied-box association) | 100% |
| ID switches | 0 |
| Team A / Team B identities | 5 / 5 |
| Team A / Team B observations | 659 / 504 |
| Unclassified observations | 0 |
| Team agreement (previous visual reference labels, best cluster permutation) | 100% |
| Positions outside nominal rectangle | 7 / 1,163 (0.60%) |

The team names are arbitrary clusters (dark/light uniforms), not inferred club identities. Existing tracker uses HSV for jersey appearance, not floor segmentation; its background-colour estimate is used only within crop re-identification descriptors. No annotated IDs or team labels used in inference. The selected ground-truth IDs are read after predictions only if `--evaluate` is requested.

**Leakage test:** replaced every input ID independently with a random integer and shuffled the annotation rows; reran tracking via `--reuse-calibration --no-video` without evaluation. Both `tracks.csv` and `mot_predictions.txt` are byte-identical to original inference outputs. Same calibration and RGB data. This tests ID independence, not detector robustness.

The 10 tracks are already correct before offline tracklet linking (no links selected); this short clip does not establish long-occlusion re-identification quality. Referees are not annotated by these player-only boxes.

## Calibration effects on projected positions

Same-ID consecutive-frame projected displacements: median 0.078 m, P95 0.283 m, max 1.619 m. At reference switches:
| Frame | Shared tracks | Median displacement | Maximum displacement |
|---|---:|---:|---:|
| 45 | 6 | 0.691 m | 1.619 m |
| 103 | 10 | 0.447 m | 1.174 m |

These are measured changes in predicted coordinates, not ground-truth position errors (real player motion and bounding-box variation contribute too). Abrupt jumps at reference transitions remain a weakness of V9. The 7 outside-court positions were not clamped; may be genuine positions beyond markings or projection errors. No metric player-position ground truth is available.

## Time and output verification

| Stage | Time |
|---|---:|
| Calibration subprocess including startup and videos | 44.30 s |
| Tracker subprocess and input staging including videos | 10.50 s |
| Total one-command wall clock | 54.81 s |

Internal tracker measured 2.54 s feature extraction, 0.28 s association and 2.23 s render. These times exclude cached MoGe inference; subprocess startup overhead includes this environment's unrelated runtime initialization. No GPU was used.

All four exported videos opened and reported 151 frames at 25 FPS, including the clean minimap (800×450) and combined view (1600×450). Sampled montage inspected: team colours and identity labels present. Court alignment remains imperfect, especially midcourt and switches; the previous V8 unrestricted fitter is still the accuracy baseline. The integration does not make V9 calibration more accurate.

## Files
- `calibration/`: fresh unrestricted masks, overlay, Hc .mat files, reports, anchor diagnostics.
- `minimap/`: `minimap.mp4` (combined view), `minimap_only.mp4` (clean court), montage, tracks CSV, MOT predictions, tracking report.
- `evaluation_summary.json`: common-set calibration, player association, position diagnostics and leakage test.
- `identity_invariance_report.json`: randomized-ID run summary.
- `common_heldout.npz`: existing 179-frame held-out observations; select only pairs inside available range.

Full-clip / second-arena 3D validation, robust midcourt calibration, reference-transition consistency and long occlusions remain outstanding.
