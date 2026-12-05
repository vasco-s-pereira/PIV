# V9 staged experiment: unrestricted 3D masking and direct calibration

## Scope and reproducibility
The local copy of clip6.zip was truncated, with no central directory. The first 151 RGB/depth pairs (frames 1–151, 6.04 seconds at 25 FPS) were recovered by reading intact ZIP local entries and decompressing them. Intrinsics were reused from the saved V8 cache, not estimated again. Frames 152–179 were not tested with new masks. The previous V8 solution is evaluated on the same first 151 frames but originally had access to 179 frames. All new experiments use only the 151 recovered frames. Approximate evaluation labels: 8 points, 5 right-baseline observations, 7 far-sideline observations; relative errors use 6,820 common held-out SIFT inliers in 43 pairs. No labels are used during inference. All pixel errors at 640x360. Mask overlap is agreement, not accuracy.

## 3D mask
Uniform sampling of up to 5,000 valid 3D points over entire frame; 256 RANSAC hypotheses, 0.22 estimated metre tolerance, SVD plane fit. No central/lower crop or normal-direction rejection; sign convention only. Select maximum support. Graphics mask retained independently.
- 151/151 masks generated; mean overlap IoU 98.59%, minimum 97.59%.
- Mean mask coverage 47.02% vs 46.49%.
- Mean sampled inlier fraction 47.55%, minimum 44.5%.
- Maximum normal difference from old plane 0.81 degrees.
- Total recovered-depth decompression + masking 6.72 s (not an isolated CPU mask timing).
- No independent pixel ground truth or unseen arenas; a different dominant plane is still possible.

## Calibration experiments
Direct geometric hypotheses: rectify using K and plane, LSD two line families, pair spacing compatibility with known model, four intersections, cv2.getPerspectiveTransform (direct four-point solve), screen by directional marking distance and select. No scale/rotation grid or nonlinear optimizer. Curves contribute to marking evidence but are not independently detected as named landmarks. Still uses broad metric geometry bounds and a discrete hypothesis search. Propagation and Viterbi unchanged.
Additional line consensus with RANSAC produced the same selected sequence as direct; omitted.

| Variant | Point median | Point mean | Baseline median | Far sideline median | Relative P95 |
|---|---:|---:|---:|---:|---:|
| Saved V8 (179-frame context) | 3.87 | 6.99 | 0.53 | 2.46 | 6.58 |
| direct | 4.74 | 7.51 | 3.55 | 2.74 | 10.91 |
| direct_dense | 5.56 | 7.00 | 3.55 | 2.02 | 14.11 |
| direct_image_score | 6.41 | 8.94 | 3.54 | 3.76 | 6.20 |
| no_powell_grid | 5.83 | 7.49 | 3.55 | 2.21 | 15.14 |
| pooled | 16.67 | 15.14 | 39.18 | 4.04 | 4.37 |
| v8_unrestricted | 4.93 | 7.10 | 1.10 | 2.51 | 6.58 |

All variants exported finite homographies for 151/151 frames. Finite does not imply accurate.
Direct fitter: 139 physical Python lines vs 194 in original calibration.py; mean worker elapsed per anchor 0.90 s vs 8.10 s for unchanged V8 fitter (11 anchors, same machine and mask, concurrent workers; not total wall time). Propagation/export stages: 27.72 s vs 27.58 s, respectively, including SIFT and evaluation. No MoGe inference.
More frequent anchors, line-consensus, original-image ranking, previous coarse-search/no-Powell and pooled landmark fitting were tested; none justified replacing V8 on accuracy. The pooled method used 22 observed intersections from 9 frames, 12 RANSAC inliers from 6 frames. Single-reference mapping reduced relative P95 but produced incorrect absolute baseline.
## Screenshot regression
Approximate midcourt line points from raw images, diagnostic only:
- Frame 31: (431,150), (423,276)
- Frame 91: (150,140), (148,170)

- old_v8: frame 31 errors 0.72, 2.57 px; frame 91 1.43, 1.12 px.
- direct: frame 31 errors 0.04, 5.20 px; frame 91 2.14, 1.57 px.
- v8_unrestricted: frame 31 errors 1.26, 8.41 px; frame 91 2.92, 2.62 px.

The problematic centre-court views remain imperfect. In particular, neither simplified fit nor the mask-only control improves these few midcourt diagnostic points uniformly. Near sideline not independently labeled; cannot claim its alignment is fixed. No temporal smoothing or corrective transforms added.
## Release decision
Adopt unrestricted masking for further validation. Keep original V8 absolute fitter for now; direct V9 is a separate experimental implementation, not an accuracy upgrade. Results include all 151 new masks and overlay videos for both. Rejected experiments are documented in metrics.json and not included in inference code. No camera cuts tested.
