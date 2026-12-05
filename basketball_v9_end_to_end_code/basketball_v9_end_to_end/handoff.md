# PIV Part 3 — 3D basketball analytics: team handoff

**Status:** 5 December 2026 | **Working calibration baseline:** V8 with unrestricted 3D RANSAC | **Integrated experimental version:** V9 end-to-end | **Final deliverable:** player minimap, not the court overlay.

## 1. Objective and agreed scope

Given a broadcast basketball video, cached monocular depth and intrinsics, and the dataset's player bounding boxes, produce a 2D metric basketball minimap with positions, automatically separated teams and persistent player identities. The project is offline, so future frames may be used. The existing Part 1 SIFT/KNN/RANSAC registration is the basis of the approach. Use 3D geometry to select the floor plane instead of colour-based segmentation. The goal is reliable, simple software, not a series of corrections that make a faulty calibration look stable.

**Important:** V9 is now integrated end to end using `run_end_to_end.py`. Its calibration module exports homographies, and its player module consumes the supplied dataset boxes to render `minimap.mp4` (combined view) and `minimap_only.mp4` (clean court). The overlay is a diagnostic only. Integration was freshly tested on 151 recoverable RGB/depth frames and 1,163 matching boxes; see Section 7 and `V9_End_to_End_Report.md`. V8 unrestricted remains the accuracy comparison baseline, not the version delivered in this ZIP.

Constraints:
- No manually clicked court points or arena-specific reference photographs in inference.
- Use the supplied detection boxes; do not train a player detector for the core deliverable.
- Never use ground-truth player identities or team labels to assign predictions. They may be read only for evaluation.
- Do not use player boxes to mask SIFT features. 3D geometry handles this separately.
- No global or local mosaic in the current inference pipeline; no global homography optimization, temporal smoothing or corrective transforms to conceal wrong fits.
- Keep the court model generic (NBA dimensions for the current dataset). Document the orientation convention and resolve ambiguity before connecting independent references.

## 2. What to obtain from the group

Share these packages (already produced in the project conversation; filenames below are handoff references, not promises that they are already committed to Git):

| Package | Purpose |
|---|---|
| `basketball_offline_v8_unrestricted_code.zip` | Recommended calibration baseline; geometry-only plane mask, original V8 fitter |
| `basketball_v9_end_to_end_code.zip` | Complete integrated V9: calibration, tracking, one-command runner, handoff and reports (this package) |
| `basketball_v9_end_to_end_results.zip` | Fresh V9 end-to-end results including both minimap videos |
| `basketball_v9_results.zip` | Both versions' outputs, comparison videos, ablation metrics and diagnostics |
| `V9_Test_Report.md` | Detailed reproducibility notes and limitations |
| `basketball_player_minimap_code.zip` | Standalone player projection, team clustering, tracking and rendering |
| `basketball_player_minimap_results.zip` | Earlier tracker experiments (not V9 results) |
| `clip6.zip` or a fresh complete copy | RGB/depth/intrinsics input; obtain the matching MOT annotations separately if missing |

Project repo: https://github.com/vasco-s-pereira/PIV (ask the group for the current branch/folder layout; latest package commit status has not been checked).

Suggested layout after extracting the archives (adapt to actual repository paths):
```text
PIV/
  part3-basket/
    basketball_offline_v8_unrestricted_code/
    basketball_v9_end_to_end/
      run_end_to_end.py
      run_v9.py
      run_minimap.py
      minimap_tracker.py
      handoff.md
  datasets/
    clip6/
      img1/000001.jpg ...
      depth/...
      intrinsics.json
      seqinfo.ini
      gt/gt.txt
  runs/
```
`gt.txt` is a suggested location for the matching annotation file; do not assume the depth archive contains it. Preserve filenames, frame indices, original image sizes and actual FPS. Do not commit raw footage, large depth files or generated results unnecessarily.

## 3. Dataset and cached MoGe geometry

The supplied clip6 subset originally contained 179 consecutive 1280×720 Golden State frames at 25 FPS, identical to the beginning of the original 651-frame clip. In the latest experiment, the local ZIP was truncated: only frames 1–151 (6.04 seconds) could be recovered with their depth arrays, and intrinsics were reused from the saved V8 cache. No new masks were generated for 152–179. Obtain a fresh full archive before testing the entire clip. Earlier Golden State, New Orleans and Detroit colour-based experiments are not evidence of full-video 3D generalization.

The professors' VisionIST box `moge` (fleet port 9067) provides per-image depth, point maps, intrinsics, normals and validity mask. MoGe-3 requires CUDA. The model accepts a list of images rather than a temporally joint video; batch processing does not guarantee temporal consistency. Run inference once and cache outputs. The calibration and tracking modules then run on CPU, without PyTorch, Docker, the box or a GPU.

**Data contract used by current calibration code:**
- `intrinsics.json`: `views` list containing `frame_index`, `intrinsic` (3×3 **pixel-coordinate** camera matrix at original RGB resolution), and `depth_npy` (relative file path); optional `frames_dir` (default `img1`) and `image_shape_hw`.
- One floating-point depth array `(H,W)` per RGB frame. The implementation uses camera-axis Z, not Euclidean ray distance; check this when exporting another model.
- `seqinfo.ini`: sequence frame rate (fallback 25). The JSON indices must exactly match all JPG filenames, even when using `--limit`.
- The native MoGe API returns normalized intrinsics; convert them to the corresponding pixel convention once at export. Do not multiply by width/height a second time if already converted.
- The existing pipeline resizes to 640×360; it scales K by the same image scaling matrix and downsamples the depth with nearest-neighbour interpolation. Current runner requires 16:9 images of at least 640 pixels width.
- If the team's cached format is per-frame `.npz`, convert to the current `.npy`/JSON schema or implement a small loader, rather than rewriting the geometric pipeline. Preserve invalid depth as nonfinite/zero values and ensure the RGB/depth grids coincide.

VisionIST entry points: [course README](https://github.com/pivist/VisionIST-PIV), [box documentation](https://github.com/sipg-isr/VisionIST_Library/tree/main/boxes/moge), [MoGe model](https://github.com/microsoft/MoGe). Remote box availability and server address must be checked with PIVHUB/course instructions.

## 4. Current architecture

```text
RGB frames + cached depth + intrinsics
                 |
       3D RANSAC + SVD floor mask
                 |
        +--------+---------+
        |                  |
  SIFT + RootSIFT     Independently rectify/calibrate
  reciprocal KNN      candidate reference frames
  2D RANSAC           using NBA model + markings
        |                  |
        +--------+---------+
                 |
   Propagate Hc via direct relative homographies
   Select consistent reference sequence (Viterbi)
                 |
        full-resolution Hc per frame
                 |
     Dataset boxes + RGB appearance
                 |
      Metric foot positions + team clustering
       + Kalman/Hungarian + offline ReID
                 |
          2D minimap with IDs/teams
```

### 4.1 Geometry-only masking (implemented, successful on available clip)

`geometry.py:floor_plane`:
1. Back-project each valid depth pixel: `P = Z * K^{-1} [u,v,1]^T` (implemented with zero-skew pinhole intrinsics).
2. Uniformly sample up to 5,000 valid points from the entire image. No spatial crop or normal-direction prior.
3. Generate 256 random three-point plane hypotheses; reject degenerate triplets; choose maximum inlier support under 0.22 estimated metres. Require at least 15% sampled support and at least 100 valid points.
4. Fit the best inliers using SVD, normalize the plane normal and compute its offset.
5. The final mask is `valid & (abs(n·P - d) < tolerance)` over all pixels. A sign convention for the normal is not an orientation filter.

`graphics.py` independently excludes static broadcast graphics; it is not part of plane selection. Keep the distinction between the raw `plane_masks` and effective `masks` exported in `floor_masks.npz`.

The plane includes real court lines, painted regions, logos and coplanar out-of-bounds hardwood; it is not a segmentation of the official playable rectangle. It usually excludes the elevated players and stands but errors can remain. MoGe scale/shape are estimates; 0.22 m is a tolerance in predicted coordinates, not a certified physical distance. No HSV/CrCb court segmentation, morphological envelope or player-box masks.

### 4.2 Independent absolute reference calibration

`local.py` rectifies each candidate RGB frame using the plane and K. For a known plane `n·P=d`, ray-plane intersection and a basis on the plane give approximately top-down metric coordinates. The remaining registration to the standard court is not guaranteed to be a similarity because MoGe K/plane estimates are imperfect. V7.1 tests found similarity and affine fits insufficient; full projective mapping was retained.

`courtmodel.mat` contains metric polylines, not a photograph: NBA court 94×50 ft (28.6512×15.24 m), including boundaries, midcourt, lanes, circles and three-point markings. Use the same model for tracker and calibration. The court's symmetry can produce equally plausible flipped solutions; never assume that an independently detected lane identifies a unique end without additional evidence.

**V8 unrestricted (baseline):** `calibration.py` uses Canny directional distance fields, LSD segments, coarse scale/rotation and translation hypotheses and local Powell optimization of similarity/affine/projective candidates. It scores visible model markings with orientation and balanced marking evidence. Partial visibility is supported; both free-throw fronts are not required. This is the most expensive and complicated module.

**V9 direct (experimental):** use LSD to group line families, pair spacing compatibility with known court geometry, intersect two lines from each family, generate four-point homographies (`cv2.getPerspectiveTransform`), and select using directional marking scores. No scale/rotation grid or Powell. This is a direct four-point solve, not RANSAC over named absolute landmarks. RANSAC is still used in relative registration. Arcs are scored indirectly, not detected as named landmarks. V9 is faster but has worse baseline and temporal errors. The next goal is more reliable semantic correspondences, not post-fit correction.

### 4.3 Relative registration and reference selection

`register.py` is close to Part 1: masked SIFT (up to 2,000 features at 640×360), RootSIFT, brute-force KNN k=2, Lowe ratio 0.8, reciprocal matching, OpenCV RANSAC (2 px, 1,000 iterations, confidence .995). Require 15 inliers, ratio ≥0.35 and spread/plausibility checks.

`run_v8.py`/`run_v9.py` attempt anchors every 15 frames plus the last. `propagate.py` tests direct matches to calibrated anchors within 60 frames. If direct matching fails, one adjacent-frame composition is allowed. No long sequential chain. If anchor `r` has image-to-court matrix `Hc_r` and `H_t_to_r` maps frame t to r:
```text
Hc_t = Hc_r @ H_t_to_r
```
Viterbi chooses a sequence of existing candidate matrices using directional marking support (median score in a ±7-frame neighbourhood) and consecutive SIFT reprojection consistency. It never changes or smooths the selected matrices. No global optimization. If no consecutive registration or connected path exists, code raises an error; split separate shots before running. Automatic camera-cut handling is not implemented.

`io_utils.py` exports `Hc_full = Hc_small @ S` so original-resolution bounding boxes can be projected directly. Each `homography_XXXXXX.mat` has `Hc`, `H` (relative to first valid frame's selected absolute calibration) and `anchor_index`. Use `Hc` for the minimap. Do not invert it or rescale the bounding boxes to 640×360. Use inverse `Hc` only to draw world geometry on the original camera image.

## 5. Final player minimap (integrated into V9)

The player code is included in this package as `run_minimap.py` and `minimap_tracker.py`. Both V8 and V9 write the exact `.mat` filename/key convention it expects. `run_end_to_end.py` orchestrates both modules; the tracking algorithms are unchanged. The renderer additionally writes a clean minimap-only MP4. The tracker estimates a colour background for crop re-identification descriptors only; this has no effect on the geometry-only SIFT mask.

1. Parse MOT rows `frame,id,x,y,w,h,...`. Only frame and geometry columns are used for inference. The implementation sorts geometrically and shuffles deterministically to avoid dependence on supplied ID ordering. IDs are read after inference only with `--evaluate`.
2. Calculate foot contact proxy `(x+w/2, y+h)` in original image coordinates and apply `Hc` with homogeneous division. This approximates the player's location on the floor; jumping, truncation and occlusion can cause error.
3. Extract torso and shorts HSV histograms, including achromatic/value bins for white and black uniforms. K-means separates two teams automatically; track-level weighted consensus stabilizes labels. Team A/B names are arbitrary and not identified clubs. Low affinity is labelled unknown. Colour is appropriate for jerseys, even though court masking is geometry-only.
4. Kalman state `[x,y,vx,vy]` predicts motion in metric coordinates. Hungarian assignment combines box IoU, predicted displacement, appearance and soft team compatibility; maximum age approximately 0.4 seconds.
5. Offline one-to-one linking of nonoverlapping tracklets up to six seconds apart using region-wise HSV + torso HOG appearance galleries, team agreement and distance/speed gating. Leave uncertain links unmatched; do not force ten identities.
6. Render observed positions on a clean metric court, coloured by team and labelled by predicted track ID. Labels may move for readability; player positions are not clamped or smoothed by default. Missing observations are not fabricated.

**Referees:** supplied SportsMOT player boxes do not annotate referees. Do not claim referee tracking from these inputs. The tracker has an experimental three-group mode (`--groups 3`) for genuine person boxes that include referees; it needs separate detection and validation and is not the core two-team task. Player-only boxes should use the default two groups.

## 6. Reproduction and integration

Extract the complete V9 ZIP, open a terminal in `basketball_v9_end_to_end/`, and install the single requirements file:
```bash
python -m pip install -r requirements.txt
```

Run the whole pipeline:
```bash
python run_end_to_end.py "datasets/clip6" "runs/clip6_v9" --workers 4
```
Paths are examples relative to the current working directory. Supply `--boxes "path/to/gt.txt"` if boxes are not in `clip6/gt/gt.txt`. The input folder must contain `img1/`, `depth/`, `intrinsics.json`, `seqinfo.ini` (25 FPS for this test). For other formats adapt the loader, not the calibration. `--evaluate` is optional and reads dataset IDs only after inference. For the matching Golden State clip, `--evaluate --team-labels visual_team_labels_clip6.json` additionally evaluates the two team clusters against prior visual team labels. Do not reuse this file for another clip.

The wrapper runs V9 calibration, reads `homographies.npz` to obtain the exact exported frame list, filters the bounding-box rows to the same frame indices and stages exactly the corresponding RGB files using hard links (copy fallback). It reads FPS from `seqinfo.ini`, invokes the player tracker and writes a combined run report. No renumbering. An annotation file can include the entire source clip; extra rows outside the selected frames are excluded and counted. `--limit 151` applies to a fresh calibration and automatically limits tracking and video outputs to the same frame list. It cannot repair a truncated dataset: extract or obtain valid files and matching metadata first. Use an empty output directory.

To rerun only tracking:
```bash
python run_end_to_end.py "datasets/clip6" "runs/clip6_tracking_ablation" --reuse-calibration "runs/clip6_v9/calibration" --evaluate
```
This also supports V8's compatible exported homographies as a comparison; ensure source frames are genuinely identical (the wrapper checks filenames, not pixel content for reused calibration). `--no-video` skips both calibration and minimap videos. `--anchor-step 30`, `--radius 60`, `--tolerance .22`, `--no-graphics` are experimental controls. `--max-gap-seconds 6` controls offline tracklet linking. No smoothing option is passed by the end-to-end wrapper.

The original standalone modules are still available:
```bash
python run_v9.py "datasets/clip6" "runs/calibration" --workers 4
python run_minimap.py "datasets/clip6/img1" "runs/calibration/homographies" "datasets/clip6/gt/gt.txt" "runs/minimap" --fps 25 --evaluate
```
With standalone modules and truncated/subset calibration, manually match the tracker RGB and MOT inputs to the exported frames, or preferably use the wrapper. Linux tested; Windows compatibility is not independently established.

Expected outputs under `runs/clip6_v9/`:
- `calibration/`: `homographies/`, `homographies.npz`, `floor_masks.npz`, `masks/`, `plane_stats.csv`, `graphics.png`, `anchors/`, `anchor_report.json`, `report.json`, `court_overlay.mp4`, `mask_video.mp4`, `overlay_montage.jpg`.
- `minimap/`: `minimap.mp4` (broadcast panel + clean court panel), `minimap_only.mp4` (clean court only), `minimap_montage.jpg`, `tracks.csv`, `mot_predictions.txt`, `report.json`.
- `report.json`: combined run report, frame/detection counts, reused calibration status, timings and tracking metrics.

## 7. Measured evidence and what is not proven

### Latest 3D masking (151 frames)
- 151/151 masks generated.
- Mean IoU agreement with spatial-prior masks: 98.59%; minimum 97.59%.
- Mean mask coverage 47.02% vs 46.49%; mean sampled plane inlier fraction 47.55%; max plane normal difference 0.81°.
- This validates removal of the prior on this clip, not absolute segmentation accuracy. No independently labelled pixel masks, no 3D full-clip or unseen-arena validation.

### Calibration comparison (all pixel errors at 640×360)

| Method | Finite frames | Median point | Mean point | Right baseline median | Far sideline median | Relative P95 |
|---|---:|---:|---:|---:|---:|---:|
| Original V8* | 151/151 | 3.87 | 6.99 | 0.53 | 2.46 | 6.58 |
| V8 unrestricted | 151/151 | 4.93 | 7.10 | 1.10 | 2.51 | 6.58 |
| V9 direct | 151/151 | 4.74 | 7.51 | 3.55 | 2.74 | 10.91 |

*Saved original V8 used 179-frame context; evaluate first 151 only. All other runs used 151. Evaluation includes eight approximate point labels, five right-baseline observations, seven far-sideline observations and 6,820 common held-out SIFT inliers in 43 pairs. These are development diagnostics, not independent ground truth. Finite matrices do not prove accurate calibration.

V9 anchor fitting averaged 0.90 s vs 8.10 s for V8 unrestricted on the same machine (11 anchors, concurrent worker elapsed time; not total wall time). Calibration module shrank from 194 to 139 physical Python lines. The faster variant is not the accuracy baseline. The screenshot regression at midcourt frames 31/91 remains imperfect; the near sideline has not been independently labelled.

Rejected or insufficient experiments: global mosaic distorted boundaries; local mosaics did not solve transitions; similarity/affine only lacked accuracy; more anchors did not solve V9 transitions; original-image ranking reduced temporal error but worsened absolute alignment; no-Powell grid and pooled intersections were worse (pooled baseline 39.18 px). Extra line-consensus RANSAC did not change the selected sequence. Do not reintroduce those mechanisms without a specific hypothesis and controlled evaluation.

### Fresh V9 end-to-end results (151 frames, 6.04 seconds)

| Metric | Result |
|---|---:|
| Finite Hc | 151/151 |
| Observations projected | 1,163/1,163 |
| Persistent identities | 10 |
| IDF1 / ID switches | 100% / 0 |
| Identities per team | 5 / 5 |
| Observations per team | 659 / 504 |
| Unclassified observations | 0 |
| Team agreement (previous visually assigned reference labels, best cluster permutation) | 100% |
| Outside nominal court rectangle | 7/1,163 (0.60%) |
| Wall time (calibration + tracking, with video output, without MoGe) | 54.81 s |

Fresh calibration reproduced the previous V9 Hc exactly. All four videos verified at 151 frames, 25 FPS. Replacing every annotation ID independently with a random integer and shuffling rows yielded byte-identical `tracks.csv` and `mot_predictions.txt` with the same Hc and RGBs. Identity/teams are independent of input identities. Both team names are arbitrary, not club recognition.

Reference switches at frames 45 and 103 remain visible in predicted positions. Median same-ID step overall 0.078 m; P95 0.283 m; maximum 1.619 m. At the two switches, median step 0.691 m and 0.447 m. These are predicted position changes, not independent position errors. The 7 outside-court observations are reported, not clamped. No metric player-position ground truth exists. The short subset needed no offline linking; tracking score is not evidence of full-game robustness. `V9_End_to_End_Report.md` provides full diagnostics and reproduction details.

### Historical tracking results for context (different runs)
- Optimized V7 3D calibration + unchanged tracker: first 179 frames, 1,443 boxes projected, ten predicted identities, IDF1 100%, zero switches. This is a short development subset with supplied boxes.
- Earlier colour-based full Golden State test: 651 frames, 5,715 boxes, 15 initial tracklets → 10 final identities, IDF1 100%, zero switches, visually checked team agreement 100%. Randomizing annotation IDs and shuffling rows gave identical predictions.
- Earlier New Orleans test: 875 frames, 6,791 boxes, 25 initial tracklets → 11 final, IDF1 ~84.76%, eight switches after linking; teams ~99.96% in earlier visual checks. Longer occlusions remain difficult.
- No independent metric player-position ground truth; IDF1 here measures association on supplied boxes, not detector recall/precision. No cross-shot persistent identity validation. Do not mix these earlier scores with the fresh V9 subset results.

## 8. Parallel work plan

| Priority | Workstream | Task and acceptance criteria |
|---|---|---|
| P0 | Data / 3D | Obtain complete depth for all 651 frames and a second arena. Validate RGB/depth/K/box indices, FPS, invalid values. Rerun unrestricted plane masks and inspect all failure cases. No prior unless a documented geometric ambiguity demands a principled solution. |
| P0 | Calibration | Improve semantic court-line associations. Start with two line families, lane dimensions, midcourt-circle relations and three-point arc/straight-line geometry. Use several correctly identified, distributed point/line correspondences with direct homography or RANSAC; reject ambiguous fits rather than add smoothing. Compare to V8 on identical inputs. |
| P0 | Tracking / minimap | V9 integration, team/ID evaluation and randomized-ID invariance passed on 151 frames. Compare V8 unrestricted with V9 using identical boxes, then validate full clips and second arena; inspect reference-switch effects on metric positions. Deliver both minimap videos and tracks/metrics. |
| P0 | Evaluation | Label independent baseline/sideline/intersection observations on a few new frames, especially midcourt frames 31/91, near sideline and partial views. Keep labels separate from inference. Evaluate common held-out matches, coverage, absolute errors, anchor switches and out-of-court player positions. |
| P1 | Generalization | Test another arena, partial visibility, strong flashes and shot boundaries. Handle true cuts as separate shots; don't assume MoGe makes flashes impossible. If necessary, improve failure detection rather than fake a continuous homography. |
| P1 | Tracking robustness | Inspect long occlusions and same-colour players; compare IoU-only, motion, appearance and offline linking. Only add complexity when measured improvements justify it. |
| P2 | Presentation | Export clean minimap-only video, a side-by-side diagnostic, and a concise report comparing V6, V8 unrestricted and V9. Referees only if suitable additional boxes are supplied. |

Calibration and tracking can be developed in parallel using the `.mat` interface. Keep an unchanged baseline run for comparison. For each experiment, save config, input frame range, runtime (separate MoGe preprocessing), code revision, metrics and video. Do not use the test labels to tune a single bad frame and then call it independent validation. Suggested acceptance: outperform or match baseline absolute and temporal errors on common evaluation frames while reducing complexity; require credible visual alignment at boundaries, correct team separation, no new major jumps, and report any rejected/unprojected frames. Full-clip and second-arena results matter more than small gains on this subset.

## 9. Related research and open projects

These links are starting points, not claims that another system implements our exact 3D pipeline. The key distinction is our use of cached monocular geometry for plane masking, classical automatic court calibration and supplied boxes for tracking.

### Court calibration and 3D
- **Wen et al., Court Reconstruction for Camera Calibration in Broadcast Basketball Videos (IEEE TVCG 2016).** [DOI](https://doi.org/10.1109/TVCG.2015.2440236) · [Author-hosted paper](https://people.cs.nycu.edu.tw/~yushuen/data/BasketballVideo15.pdf). Earlier inspiration for multi-frame panoramic calibration; useful background on court marking extraction and limited visibility. We deliberately dropped the global panorama after experiments; this is not our current method.
- **Maglo et al., KaliCalib: A Framework for Basketball Court Registration (2022).** [Paper](https://arxiv.org/abs/2209.07795) · [Code](https://github.com/CEA-LIST/KaliCalib). Especially relevant to semantic landmark identification and image-to-model correspondences. It uses learned keypoint detection; read for landmark definitions/evaluation, not necessarily to replace our classical pipeline.
- **Sha et al., End-to-End Camera Calibration for Broadcast Videos (CVPR 2020).** [Paper and supplementary materials](https://openaccess.thecvf.com/content_CVPR_2020/html/Sha_End-to-End_Camera_Calibration_for_Broadcast_Videos_CVPR_2020_paper.html). Learned broadcast-camera calibration; useful for comparing court/field-marking-based initialization and homography prediction. Check its dataset and assumptions before applying to basketball.
- **Theiner et al., TVCalib (WACV 2023).** [Project and code links](https://mm4spa.github.io/tvcalib/). Soccer, not basketball; uses semantic field segments to constrain camera calibration. Useful for how known line/curve geometry replaces ambiguous raw-edge matching.
- **Kong et al., MoGe-3: Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric Refinement (2026).** [Paper/project](https://qft-333.github.io/moge3page/) · [Microsoft research page](https://www.microsoft.com/en-us/research/publication/moge-3-fine-detail-monocular-geometry-estimation-with-self-guided-sparse-volumetric-refinement/) · [Source](https://github.com/microsoft/MoGe). Our cached depth source. Study output conventions, depth discontinuities and limitations; no guarantee of exact metric plane calibration.
- **Fischler & Bolles, RANSAC (1981).** [DOI](https://doi.org/10.1145/358669.358692). Basis for robust plane and relative homography estimation.
- **OpenCV:** [Feature matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html), [Homography from feature matching](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html). Practical baseline for Part 1-style registration.

### Similar basketball systems
- **NBA Vision** — [Project](https://guney.ac/projects/nba-vision.html). Broadcast video to 2D player positions, Hough-line geometry and homography. Useful for geometric landmark rules and detecting failed mapping. Not an identical 3D approach.
- **BALL_VISION** — [GitHub](https://github.com/WesleyJuraschek/BALL_VISION). Basketball analytics with jersey colour clustering, known court keypoints, RANSAC homography and a tactical map. Useful for final output and interfaces; verify licensing/assumptions before copying code.
- **NBA_OpenCV_ML** — [GitHub](https://github.com/cheri0oo/NBA_OpenCV_ML). Includes player tracking, team assignment and bottom-centre projection to a mini court. Useful as an implementation comparison, not independent evidence that our method works.

### Tracking and team assignment
- **Cui et al., SportsMOT (ICCV 2023).** [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.html). Player tracking dataset and sports-specific association challenges.
- **Bewley et al., SORT (2016).** [Paper](https://arxiv.org/abs/1602.00763). Kalman prediction + Hungarian assignment.
- **Wojke et al., DeepSORT (2017).** [Paper](https://arxiv.org/abs/1703.07402). Appearance-assisted tracking; our tracker uses classical appearance descriptors instead of learned embeddings.
- **Du et al., StrongSORT (2023).** [Paper](https://arxiv.org/abs/2202.13514). Offline track linking and re-identification ideas. Our implementation is not StrongSORT.
- **Dalal & Triggs, HOG (CVPR 2005).** [DOI](https://doi.org/10.1109/CVPR.2005.177). Classical appearance descriptor used in the existing tracker.

## 10. Definition of done

The project is complete when a new full-length input sequence with cached geometry and supplied boxes can be processed automatically into a reliable player minimap, with correctly calibrated metric positions, separated teams, persistent predicted IDs and documented uncertainty/failures. Deliver the code, reproduction commands, minimap video, calibration/mask diagnostics, association metrics and independent validation. A convincing green court overlay by itself is not sufficient.

**Immediate recommendation:** use this integrated V9 package to run the entire project; retain V8 unrestricted as the accuracy comparison baseline. The main open task is semantic calibration and reducing reference-switch position jumps, not adding tracking corrections. Obtain full depth and a second arena for validation; tracking and calibration can be developed independently through the Hc interface.
