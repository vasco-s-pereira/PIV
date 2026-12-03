# Offline V6 — geometry-driven NBA court calibration

Classical offline calibration. Produces full-resolution image-to-court `Hc` in metres and Part-1-compatible relative `H`. No player boxes, manual anchors, neural weights, optical-flow propagation, interpolated homographies or independent per-frame pose corrections. The standard metric court model is included. This is a tested development version, **not a guarantee of correct calibration on arbitrary broadcasts**.

## Run (Python 3.10+; from PIV repository root)

Extract the code archive into `part3-basket/offline_v6`. Install dependencies:

```powershell
python -m pip install -r part3-basket/offline_v6/requirements.txt
```

Existing numbered JPG frames:

```powershell
$run = "part3-basket/runs/game2_clip6"
$frames = "datasets/basket-bounding-box/game2/clip6/img1"
python part3-basket/offline_v6/run_offline.py $frames "$run/results_offline_v6" --fps 30
```

Video file input (extract first; use reported source/output FPS):

```powershell
python part3-basket/offline_v6/extract_frames.py "datasets/1.mp4" "datasets/detroit/frames"
python part3-basket/offline_v6/run_offline.py "datasets/detroit/frames" "part3-basket/runs/detroit_v6" --fps 60
```

`--stride 2` on extraction gives 30 FPS for a 60 FPS source. Use `--fps 30` for that output. `video_info.json` records actual decoded frame count and FPS. No GT boxes needed. A different arena needs its own fresh result directory and freshly estimated homographies.

Options: `--baseline path/to/previous/homographies` makes a three-panel comparison, `--no-video`, `--threads 3`, `--single-shot`, `--feature-width auto|640|960`, `--calibration-mode auto|full|partial|silhouette|reference`. Default auto first uses efficient 640-pixel SIFT and the softer floor-confidence matching rule. If geometry fails, finite coverage is <95%, or a visible-half directional score is <0.5, it retains failed diagnostics in `attempt_640` and tries the more selective 960-pixel configuration. These are alternative whole-shot estimates, never mixed or interpolated. The quality thresholds are engineering heuristics developed on these clips; finite matrices and high scores are not ground-truth accuracy. Forcing a feature width bypasses this scale-selection gate.

`--resume-from mosaic|calibration|joint|export` requires the exact same frames, trusted local caches and consistent settings in a specific shot folder. It checks filenames, not content hashes. Do not mix earlier versions' caches. Multi-shot outputs use `shot_001`, etc. with separate `homographies/` and videos. Single-shot failure raises an error; failed multi-shot sections are recorded in `shot_report.json` rather than fabricated. Nonregistered frames in a successful shot are exported as NaN. The geometric orientation convention is far sideline y=0 and screen-left basket x=0; a symmetric partial view may need an external orientation cue if global team direction matters.

## Architecture

1. `shots.py`: abrupt appearance/histogram changes plus geometric verification; short bracketed flash bursts are distinguished from cuts.
2. `floor_model.py`, `motion.py`: lower-central, warm hardwood weighted CrCb histogram; spatial floor envelope; flash-aware masks; SIFT/RootSIFT reciprocal KNN/RANSAC with confidence from local floor chroma; detect stable ticker bands; graph with long-range connections and one robust relative solve. No player boxes. 640-pixel processing coordinates throughout, even with 960-pixel feature extraction. All frames are registered directly in the graph. Every-fourth-frame offset-two edges are held out of fitting for relative evaluation. More selective high-detail features can lose connections: hence not the default.
3. `mosaic_court.py`: median colour and marking consensus of registered keyframes in common reference coordinates.
4. `calibrate.py`, `partial_geometry.py`, `silhouette.py`, `reference_bank.py`, `template_fit.py`: alternative initializers based on two lanes, one lane plus boundary and arc evidence, optional same-court reference bank, or full hardwood quadrangle with internal line evidence. Directional LAB stripe evidence balances the visible named line/arc groups; its local hypotheses are observation seeds, not exported poses. No arena-specific template. The silhouette initializer is heuristic and assumes a complete court; strong visible internal markings are necessary.
5. `semantic.py`, `joint_calibration.py`: semantic line and arc associations (including boundary hardwood support), one joint solve of relative SIFT and metric court constraints. Reject projective poles inside floor masks. `export.py`: exports `H`, `Hc`, `H_motion` and `Hc_global`; green overlay from inverse Hc and optional baseline in yellow. The minimap tracker can consume the same `homographies/` directory, independently.

The `--reference-bank` / `--save-reference` options from V5 remain. Banks must come from a verified calibration of the SAME court and camera-side convention, not a different arena. Only full-court initializer currently exports banks. No current-clip player labels are calibration inputs.

## Reproducible development evaluation

`evaluate_geometry.py RESULTS --clip gold|no|det --out errors.json` evaluates the approximate visual observations included in `evaluation/`. Gold: 20 image points with known metric locations. NO and Detroit: 39 labelled image points each; distance to the finite projected marking (three-point arc includes straight corner sections). All errors are at 640x360 for these 1280x720 inputs. `--frame-stride 2` evaluates the Detroit labels on the original 60 FPS sequence instead of the 30 FPS subsample. These labels are approximate, not professional ground truth; they were not supplied to the optimizer, but all clips influenced development. Do not compare the two different metrics across clips as if identical.

`quality_check.py IMAGES RESULTS --baseline BASELINE_RESULTS --samples 20` compares directional marking support on sampled frames not used for absolute line observations. Uses the same current floor mask for both solutions. Support is an image evidence proxy, not true calibration error; can be fooled by unrelated markings and occlusions. This diagnostic is not an extra correction stage.

The V6 tests compared the existing V5 Golden State baseline (651 frames), the patched V5 New Orleans floor/silhouette baseline (875 frames), and V5-style Detroit partial baseline (278 frames subsampled from 555 at 60 FPS). Unmodified V5 failed absolute calibration on New Orleans and registered only 548 frames. With the new floor model, soft registration and directional template fitting, the two full courts register 651/651 and 875/875; Detroit uses the high-detail alternative and registers 278/278. The same geometry settings are used, not arena-specific calibration inputs. On the approximate visual sample, mean errors (baseline → V6): Gold 7.639 → 7.600 px; NO 12.712 → 4.932 px; Detroit 11.884 → 5.313 px. Maximum errors remain 24.322, 23.875 and 33.677 px respectively. Gold's small change is essentially neutral. The higher-detail estimator alone lost 134 NO frames and gave a poor Gold fit; rejected as universal default. The fixed-centre PTZ constraint and wider stripe searches worsened some test results and were removed from the released code. See accompanying results for matrices, evaluation reports and diagnostics.

Limitations: 3 development courts do not establish generalization. Dominant-colour learning still uses a warm hardwood prior and may fail on unusually coloured floors. Camera cuts, very short shots, close-ups, changing score graphics, severe blur, extreme viewpoints, lens distortion, low-texture floors and ambiguous partial views remain possible failure cases. Near sideline and straight corner three-point sections are not explicitly optimized in the retained per-view marking solver; these remain areas for improvement. Approximate landmark labels and held-out relative correspondence errors cannot certify player position accuracy. Windows execution not independently tested. Tracking algorithm unchanged in this iteration.

## Research basis (inspiration rather than reproductions)

- Wen et al., *Court Reconstruction for Camera Calibration in Broadcast Basketball Videos*, IEEE TVCG, 2016, https://doi.org/10.1109/TVCG.2015.2440236 — multi-frame reconstruction, quadrangle initialization, partial coverage and known internal marking limitations.
- Brown & Lowe, *Automatic Panoramic Image Stitching using Invariant Features*, IJCV 2007, https://doi.org/10.1007/s11263-006-0002-3 — feature graph and global registration.
- Farin et al., *Robust camera calibration for sport videos using court models*, 2004, https://www.dirk-farin.net/publications/data/Farin2004b.pdf — local line evidence, court-model hypotheses.
- Theiner & Ewerth, *TVCalib: Camera Calibration for Sports Field Registration in Soccer*, WACV 2023, https://mm4spa.github.io/tvcalib/ — segment reprojection objective; our observations are classical, not neural.
- Sha et al., *End-to-End Camera Calibration for Broadcast Videos*, CVPR 2020, https://openaccess.thecvf.com/content_CVPR_2020/html/Sha_End-to-End_Camera_Calibration_for_Broadcast_Videos_CVPR_2020_paper.html — variations in basketball court appearance and camera geometry.
- Abdulhussain et al., *Methods and Challenges in Shot Boundary Detection: A Review*, 2018, https://doi.org/10.3390/e20040214 — appearance-based cut detection limitations under flashes and motion.

Native Detroit 60 FPS test: before flash-burst handling, 551/555 connected; after the fix, 555/555. Native approximate evaluation (same 39 points at corresponding times): median 3.299 px, mean 5.365 px, maximum 33.876 px. Automatic 640→960 retry was exercised end-to-end on the 278-frame version. The native run explicitly used 960. The new burst rule was checked to produce identical flash indices on the three earlier sequences. Shot detection returned one continuous shot on all four sequences; original 60 FPS flash pairs 361–362 and 547–548 handled. The full-court runs used the accepted 640 configuration, with their scores above the automatic acceptance threshold; their exports were then re-rendered with baseline comparisons. The code archive includes only retained methods, not rejected experimental modules.
