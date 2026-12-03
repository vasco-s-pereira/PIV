# PIV Part 3 — Basketball analytics: group handoff

**Baseline:** offline V6 calibration + existing standalone player minimap  
**Date:** 3 December 2026  
**Companion:** [Technical pipeline walkthrough](PIV_Basketball_Pipeline.md)

## 1. Current state and what the group should do next

We have a self-contained classical computer vision pipeline which automatically estimates camera-to-court homographies from continuous broadcast footage and renders a metric player minimap when detections are available. It extends the mathematical approach of Part 1 (SIFT, KNN, RANSAC and homography composition), using fast OpenCV methods. The main contribution is recovering court geometry from multiple views, rather than requiring a manually selected reference or a single frame with the entire court visible.

**Priority is absolute court reprojection and generalization, not adding more tracking or recovery mechanisms.** The current version has complete finite homography coverage on three development clips, with substantial accuracy improvements on the two harder courts. It is not yet universally robust. Do not equate complete coverage or low feature residuals with correct court calibration. Do not tune against only one arena. Preserve a frozen V6 baseline and evaluate each change on multiple clips.

### Constraints to preserve

- Offline, automatic calibration. No manual landmarks at inference; manual labels are welcome for evaluation only.
- Keep OpenCV SIFT/KNN/RANSAC; do not revert to the slower custom Part 1 code merely for code reuse.
- **Do not mask out whole player bounding boxes during calibration.** Large overlapping boxes can erase most useful static floor features. Use robust floor-aware matching and geometric consensus instead.
- Do not use dataset player IDs for prediction, linking, sorting, feature learning or role assignment. Ground truth IDs are solely for post-inference evaluation.
- Avoid introducing independent per-frame correction stages. Improve the underlying colour evidence, geometric associations and joint objective instead.
- No neural model/weights in the current solution; learned methods are useful comparisons and possible future options if permitted, not requirements.

## 2. What to share and where to start

Distribute these previously produced archives alongside the two Markdown files (they are separate from this handoff):

| Archive | Contents |
|---|---|
| `basketball_offline_v6_code.zip` | Latest calibration release, court model, evaluation annotations and README |
| `basketball_offline_v6_results.zip` | Homographies and reports from the three development courts, comparisons and diagnostics |
| `basketball_player_minimap_code.zip` | Standalone player tracking, team classifier, minimap and evaluation scripts |
| `basketball_player_minimap_results.zip` | Initial Golden State tracking and role ablation results |

Extract code into `part3-basket/offline_v6/` and `part3-basket/player_minimap/`. Keep older versions in their own directories for comparison. No changes were made to these archives while preparing this handoff.

### Run calibration (PowerShell from PIV repository root)

```powershell
python -m pip install -r part3-basket/offline_v6/requirements.txt
python -m pip install -r part3-basket/player_minimap/requirements.txt
$run = "part3-basket/runs/game2_clip6"
$frames = "datasets/basket-bounding-box/game2/clip6/img1"
$boxes = "datasets/basket-bounding-box/game2/clip6/gt/gt.txt"
python part3-basket/offline_v6/run_offline.py $frames "$run/results_offline_v6" --fps 30
```

Use the actual dataset paths and FPS. New Orleans clip4 has 875 frames at 25 FPS. For the third, native video (adjust video path):

```powershell
python part3-basket/offline_v6/extract_frames.py "datasets/1.mp4" "datasets/detroit/frames"
python part3-basket/offline_v6/run_offline.py "datasets/detroit/frames" "part3-basket/runs/detroit_v6" --fps 60
```

`--feature-width auto|640|960` controls the feature scale. Auto tries the faster 640 and then 960 if the first fails its geometry/coverage gate. Native Detroit was tested explicitly at 960. `--no-video` saves rendering time during experiments. `--baseline` expects the previous `homographies/` directory, not the parent results folder. `--calibration-mode auto|full|partial|silhouette|reference` permits controlled initializer ablations. `--reference-bank` requires a verified same-court bank; `--save-reference` is currently supported after the full initializer only.

Fresh runs require empty output folders. Resume with `--resume-from mosaic|calibration|joint|export` on the exact same shot and settings. The runner verifies filenames, not file-content hashes. Never load an untrusted `edges.pkl` or reuse V5 caches. Multi-shot results reside in `shot_001/`, etc.; failed shots are reported instead of fabricated.

### Run minimap without recalibration

```powershell
python part3-basket/player_minimap/run_minimap.py $frames "$run/results_offline_v6/homographies" $boxes "$run/results_minimap_v6" --fps 30 --evaluate
```

`--evaluate` is only for ground-truth inputs. Remove it for ordinary detections. `--team-labels` is an optional evaluation-only mapping from GT ID to manually verified team, specific to the clip. Never reuse a previous game's label file. Run individual shot directories separately if needed; cross-shot identity persistence is not implemented. Detroit has no detection annotations, so evaluate its court overlay, not its player tracking.

## 3. What is working, with evidence

### Calibration

The following comes from `v6_tests/v6_summary.csv` and the associated motion/joint reports in the V6 development results. Error units are processing-image pixels (640 × 360 for these tests). Gold has 20 manually identified metric point correspondences; New Orleans and Detroit each have 39 image-to-marking observations. They are approximate labels, not supplied to the optimizer. Do not directly rank arenas with these different absolute metrics.

| Clip | Frames with finite Hc | Baseline mean error | V6 median | V6 mean | V6 maximum | V6 relative median |
|---|---:|---:|---:|---:|---:|---:|
| Golden State | 651/651 | 7.64 | 4.12 | 7.60 | 24.32 | 0.416 |
| New Orleans | 875/875 | 12.71 | 3.44 | 4.93 | 23.87 | 0.382 |
| Detroit 30 FPS sample | 278/278 | 11.88 | 3.19 | 5.31 | 33.68 | 0.308 |
| Detroit native 60 FPS | 555/555 | Not measured | 3.30 | 5.36 | 33.88 | 0.349 |

The baselines differ: V5 for Gold; patched V5 with corrected floor estimate and silhouette initializer for New Orleans; V5-style partial solution for subsampled Detroit. Unmodified V5 failed absolute calibration on New Orleans and only connected 548/875 frames. Do not describe the 12.71 px New Orleans baseline as an unmodified successful V5 run.

Total unique native-sequence coverage is 2,081/2,081 frames. Detroit's 278 sampled frames are not an additional independent sequence. Relative errors are measured on graph pairs held out of both optimizations; they assess image alignment, not absolute player location. New Orleans mean error improved about 61%, Detroit sampled about 55%; Gold was essentially unchanged. Max errors remain substantial. All three are development data and not a blind benchmark.

| Component | Evidence and conclusion |
|---|---|
| Adaptive floor model | New Orleans 548 -> 875 connected frames after floor estimate was fixed. Keep it; warm prior still limits unusual floors. |
| Global registration graph | Earlier clean-version ablation: held-out P95 error 83.69 px short-range, 5.18 px with long-range links, 1.85 px after joint relative optimization on Gold. Keep graph and one relative solve. |
| All-frame SIFT | Earlier clean version reached all 651 frames after correcting flash masks, without KLT or missing-frame interpolation. |
| Multi-frame mosaic | Both ends of the court reconstructed in Gold and New Orleans; partial Detroit can also be calibrated. |
| Joint absolute optimization | Earlier clean version preserved held-out relative consistency (median 0.378 px vs V3 locally corrected 0.915 px). V6 uses the same principle. |
| Directional template / semantic observations | Large improvement for New Orleans and Detroit; slight/neutral effect on Gold. Keep and improve associations. |
| Higher-detail feature option | Detroit needed 960 for valid geometry. Forcing it everywhere lost 134 New Orleans frames. Keep as an alternative, not universal default. |
| Flash handling | Native Detroit went from 551/555 to 555/555 after extending flash handling to short bursts; earlier flash indices preserved. |
| Cut/partial support | V5 detected 3/3 constructed cuts with no false cuts on Gold; four partial shots calibrated 120/120 frames. V6 continuous-shot tests produced no spurious cuts. Real close-ups/replays remain unverified. |

Partial-view consistency in V5: two independent 81-frame Gold segments were within median 5.4 cm / 3.7 cm of the full-clip solution; an optional same-court bank improved this to 2.3 cm / 1.3 cm. These are agreement checks, not absolute ground truth. The bank calibration used the full clip, though query intervals were excluded from reference images.

### Player tracking and team classification

| Metric | Golden State | New Orleans |
|---|---:|---:|
| Supplied/projected boxes | 5,715 | 6,791 |
| Initial tracklets | 15 | 25 |
| Final predicted identities | 10 | 11 |
| GT player identities | 10 | 10 |
| IDF1 before linking | 81.15% | 67.83% |
| IDF1 after linking | 100% | 84.76% |
| ID switches | 0 | 8 |
| Team classification (previous visual evaluation) | 100% | 99.96% |

V6 reruns preserve the IDF1/ID switches. The final reports contain three unknown team detections on New Orleans; team figures come from the earlier visual label evaluations, not a new independent test. All New Orleans switches occur after a gap, not between consecutive visible frames. A problematic absence lasts about 7.6 seconds, exceeding the current 6 s linking limit. Increasing that limit without better same-team ReID risks false merges.

The final Gold tracker was checked by randomizing the dataset IDs and shuffling rows: predictions were identical. Synthetic dropout tests (one seed) gave 100% IDF1 with about 10% removed and 99.72% with about 25% removed, measured only on retained boxes. These tests are not detection recall benchmarks. The tracker uses supplied GT boxes, so real detection errors and false positives are not yet evaluated.

Referee classification is experimental: SportsMOT excludes referees, so full referee detection/tracking was never tested. On a small development sample (13 referee, 76 player crops), HSV plus upper/lower uniform contrast achieved 11/13 referee recall and 11/14 precision. This is insufficient to guarantee correct roles. Do not force three clusters on player-only detections.

## 4. Debugging guide: identify the failing stage before changing code

| Symptom | Inspect | Likely issue / next check |
|---|---|---|
| Missing features, many disconnected frames | `floor_center.npy`, `floor_masks.npz`, `graphics.png`, `motion_report.json` | Wrong dominant colour, overexposure, overly strict mask, graphics leakage |
| Many inliers but bad overlay or distorted panorama | `motion_graph.npz`, `edges.pkl`, `court_mosaic.jpg` | Matches on crowd/players/ticker or repeated logos; inspect inlier spatial support and long-range cycles |
| Good mosaic, wrong court size/orientation | `calibration_mode.json`, `court_model_overlay.jpg`, `template_report.json` | Incorrect initializer, symmetric ambiguity or wrong semantic geometry |
| Model lines offset in some frames | `directional_ridges.jpg`, `joint_report.json`, `overlay_montage.jpg`; compare `Hc_global` and final `Hc` | Incorrect marking association, biased boundary evidence, weak local visibility |
| Sudden failure at a new camera | `shot_report.json`, per-shot diagnostics | Missed cut or shot too short/close-up to calibrate |
| Minimap positions wrong but IDs stable | Actual green court overlay, `tracks.csv`, bounding-box bottom centre | Calibration or foot-point error, not tracker |
| IDs change when players return | `report.json`, `tracks.csv`, crop gallery and tracklet links | Long-term ReID ambiguity; short-term IoU may already be correct |

`H_motion` describes only relative motion. `Hc_global` is the initial global calibration. `Hc` is the final joint metric calibration. Comparing them isolates whether an error originates in registration, the initializer, or the absolute solve. Do not use the polished video alone to diagnose it.

## 5. Prioritized continuation plan

### P0 — Absolute calibration and unbiased validation

**P0.1 Freeze the baseline and build a test protocol.** Keep the three development clips and add unseen arenas, lighting/jersey combinations, camera angles, unusual painted floors, short half-court sequences and actual cuts/replays. Do not alter parameters after seeing the held-out results; create a separate development split if tuning is necessary. Record exact code version, FPS, resolution, settings and input IDs. Annotate named court landmarks and points on curves only for evaluation; include hard frames and both court ends. Use a fixed common set for comparisons. Evaluate pixel error at a stated resolution, metric error (where ground truth exists), visible court IoU, calibration success/rejection rate and relative alignment. A coverage-only metric is inadequate.

**P0.2 Improve semantic boundary and arc associations.** Main remaining failure: outer baselines/sidelines and some arc offsets. Inspect wrong correspondences before optimization, especially Golden State frames 500 and 651 and the worst New Orleans/Detroit points. Compare finite segment support, paired marking edges/centreline, one-sided hardwood evidence, intersections and line/arc ordering. Add the currently omitted near sideline and corner three-point straight sections only if they have reliable semantics and independent support. Use named line/arc groups rather than all-edge distance transform. Prefer improved observations over larger optimizer weights. Farin, Alemán-Flores and TVCalib are the first reading references.

**P0.3 Improve initializer selection and quality checks.** Current auto stops at first accepted mode and only retries the feature scale on rejection. False high scores are possible if logos mimic markings or the court is symmetric. Compare initializer hypotheses with common visible marking support, independent landmark-group diversity, physically reasonable projected region and geometric conditioning. Validate that the observed image region is truly the playing court. Consider robust cross-validation of marking groups or selecting between full/partial/silhouette candidates with one common criterion. Do not force a full-court solution if only one lane is visible. Reject truly ambiguous views rather than output confident but wrong poses.

**P0.4 Improve floor selection across unfamiliar venues.** The lower-central warm colour prior fixed the tested arenas, but may fail on blue/black floors, unusual lighting or tight crops. Test adaptive multi-modal colour learning and spatial continuity, with geometry supporting selection. Retain logos/painted regions for SIFT while suppressing irrelevant edges for model calibration. Compare masks against a small manually labelled evaluation set, not just retained area. Explicitly test flashes and scoreboard changes. No full player-box exclusion.

### P1 — Robustness and tracking

| Task | Recommended approach | Acceptance criterion |
|---|---|---|
| Partial views and orientation | More combinations of known line/circle geometry; verified same-court reference bank if insufficient evidence; resolve symmetry using an explicit orientation cue | Good calibration or explicit rejection on independently sampled half-court/close-up views |
| Actual broadcast cuts | Real cuts, replays and zooms; evaluate shot-boundary precision/recall and calibration coverage separately | No false cuts on pans/flashes; no graph edges across genuine cuts |
| Long-term ReID | Evaluate gallery links on missed detections and longer gaps; improve discriminative local appearance (e.g. jersey numbers when visible), conservative matching and ambiguity rejection | Higher IDF1 on New Orleans and unseen games without degrading Gold |
| Real detections | Integrate a detector or external MOT boxes, report precision/recall and tracking metrics separately | No hidden dependency on GT IDs; robust to jitter, false positives and misses |
| Referees | Obtain person boxes including officials, evaluate role classifier with held-out visual labels | Reliable precision/recall, not just successful clustering |
| Team colours | Estimate representative jersey colour per cluster and display it, retain unknown group | Consistent colours and labels across the clip |

### P2 — Performance and engineering

Profile end-to-end before optimizing. Pair matching increases with clip length; long-range anchor pairs are quadratic in the number of selected anchors. Consider appearance retrieval to shortlist loop closures, sparse graph initialization and chunked mosaic accumulation for long videos. Cache features/masks with a version and content hash; current resume only checks filenames. Add Windows smoke tests, deterministic regression fixtures, proper shot manifests and clearer confidence reporting. Calibration and minimap runtimes must be measured independently and on the same hardware/settings. Do not compare the earlier ~22/28 s minimap runs to later V6 regression timings as if measured in identical conditions.

## 6. Research reading list — papers

The current pipeline is inspired by the following works, not an exact reimplementation. Start with the first four for court calibration. The links are portable; no ChatGPT conversation access is required.

| Paper | Why it matters for this project |
|---|---|
| [Wen et al., Court Reconstruction for Camera Calibration in Broadcast Basketball Videos, IEEE TVCG 2016](https://doi.org/10.1109/TVCG.2015.2440236) · [Open author PDF](https://people.cs.nycu.edu.tw/~yushuen/data/BasketballVideo15.pdf) | Main architectural reference: multi-frame reconstruction, dominant colour, quadrangle, partial-shot registration and limitations of internal marking alignment. Their mesh warp is not retained in our single-homography approach. The old NCTU URL used in tutorials was broken; use the NYCU address/DOI. |
| [Brown & Lowe, Automatic Panoramic Image Stitching using Invariant Features, IJCV 2007](https://doi.org/10.1007/s11263-006-0002-3) · [Author project](https://mattabrown.github.io/autostitch.html) | Feature matching graph and global alignment; explains why pairwise chaining drifts. We optimize planar transforms rather than their camera parameterization. |
| [Farin et al., Robust Camera Calibration for Sport Videos using Court Models, 2004](https://www.dirk-farin.net/publications/data/Farin2004b.pdf) | Detect line candidates from colour/texture evidence, establish correspondences to known model, then refine. Very relevant to semantic initialization and false edges. |
| [Alemán-Flores et al., Camera calibration in sport event scenarios, Pattern Recognition 2014](https://doi.org/10.1016/j.patcog.2013.05.011) | Uses lines and circles; addresses few visible primitives, shading and lens distortion. Relevant to partial views and arcs. |
| [Theiner & Ewerth, TVCalib, WACV 2023](https://mm4spa.github.io/tvcalib/) | Segment-based reprojection objective for sports field calibration. Useful for semantic associations and robust optimization; soccer and learned segment input, not a direct basketball solution. |
| [Sha et al., End-to-End Camera Calibration for Broadcast Videos, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Sha_End-to-End_Camera_Calibration_for_Broadcast_Videos_CVPR_2020_paper.html) | Learned court-area segmentation and camera/homography estimation; basketball appearance and viewpoint variability; useful evaluation/IoU comparison. |
| [Maglo et al., KaliCalib, 2022](https://arxiv.org/abs/2209.07795) | Basketball-specific learned landmark estimation and homography; useful for comparing partial-view robustness and metric calibration errors. |
| [Abdulhussain et al., Methods and Challenges in Shot Boundary Detection: A Review, 2018](https://doi.org/10.3390/e20040214) | Shot-boundary challenges including flashes and camera motion. |
| [Bewley et al., SORT, 2016](https://arxiv.org/abs/1602.00763) | Kalman prediction, IoU, Hungarian assignment: core short-term tracking ideas. |
| [Wojke et al., DeepSORT, 2017](https://arxiv.org/abs/1703.07402) | Appearance-based association through occlusion; our appearance features are classical. |
| [Cui et al., SportsMOT, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.html) · [Dataset/project](https://github.com/MCG-NJU/SportsMOT) | Our player annotation source; motion + appearance tracking, MixSort, similar-player ambiguity. Referees excluded by annotation policy. |
| [Du et al., StrongSORT](https://arxiv.org/abs/2202.13514) | Offline global tracklet linking motivates our long-gap association. |
| [Dalal & Triggs, Histograms of Oriented Gradients, CVPR 2005](https://doi.org/10.1109/CVPR.2005.177) | HOG texture/shape representation used in the ReID gallery. |
| [Automated player identification and indexing, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10282031/) | Jersey-region colour histograms for player/team appearance. |

## 7. Research reading list — student projects and public code

| Project | What to inspect / caveat |
|---|---|
| [Guney Coban, NBA Vision](https://guney.ac/projects/nba-vision.html) | Read the court mapping and evaluation sections and the full report linked on the site. Hough, grouped lines, intersections, optical-flow propagation, BoT-SORT, team colour consensus. The report's early calibration success was 22% on 50 plays; this is a useful warning about single-game tuning. Their team colours were manually specified. |
| [Embiricos & Poon, Stanford CS231A: Single-view 3D reconstruction of basketball scenes](https://web.stanford.edu/class/cs231a/prev_projects_2015/basketball.pdf) | Adaptive CbCr colour histogram, court boundary, lane geometry and evaluation. Classical reference particularly relevant to silhouette detection. |
| [Cheshire, Halasz & Perin, Stanford EE368: Player Tracking and Analysis of Basketball Plays](https://web.stanford.edu/class/ee368/Project_Spring_1415/Reports/Cheshire_Halasz_Perin.pdf) | HSV, morphology, Canny, Hough, player tracking and team colours. Check its assumptions about visible markings before adopting methods. |
| [Stephan Janssen, basketballVideoAnalysis](https://github.com/stephanj/basketballVideoAnalysis) · [court_detection1.py](https://github.com/stephanj/basketballVideoAnalysis/blob/master/court-detection/court_detection1.py) · [Explanatory article](https://dev.to/stephan007/open-source-sports-video-analysis-using-maching-learning-2ag4) | Useful basic HSV/Hough demonstration. Hardcoded court colour and Canny on original grayscale rather than a properly masked marking map; do not assume the script implements Wen's full paper. The mapping example uses manually specified correspondences. |
| [Alternate basketball mapping/player tracking repository](https://github.com/sketscripter/Computer-vision-basketball-court-mapping-and-player-tracking) | Previously investigated related example; inspect for practical visualization ideas, not a validated general calibration solution. |

Published and student-project results use different data, image resolutions, success criteria, and sometimes learned models. Do not claim to outperform state of the art from the V6 development-set pixel errors alone. For report comparisons, use the same test protocol wherever feasible; otherwise clearly identify the metrics and limitations.

## 8. Experiments already tried — avoid repeating without evidence

| Method | Outcome / reason not default |
|---|---|
| Fixed HSV, largest component only | Loses hardwood around logos and flashes. The relaxed mask recovered some matches but could include spectators. |
| Unrestricted convex hull | Included stands and unrelated regions; poor floor-plane discrimination. |
| Unfiltered Hough or Harris intersections | Letters and logos generate real edges/corners too. Harris can validate existence of a corner, not its court identity. Diagnostic only. |
| Adjacent-only registration | Can reach every frame after flash fix but vulnerable to accumulated drift; global graph retained. |
| KLT propagation + separate gap recovery | Removed in favour of all-frame SIFT; earlier same-clip runtime comparable, fewer correction mechanisms. |
| Independent local lane/marking refinements | Can degrade relative feature consistency; replaced with one joint absolute solve. |
| Yellow painted-lane threshold | Not portable across arenas; replaced by geometric alternatives. |
| Wider independent stripe searches | Added false marking associations and degraded some accuracy. |
| Fixed-centre PTZ camera model | Degraded held-out alignment on all three development clips, especially Detroit; rejected. |
| Stronger 960-pixel features everywhere | Helped Detroit but disconnected many New Orleans frames; retain conditional whole-shot alternative. |
| Three HSV groups on player-only detections | Incorrectly splits players; referee samples require actual referee boxes. |
| Court-space Kalman-dominant tracker | Worse IDF1 than IoU-based short-term association. Keep IoU-dominant hybrid and work on ReID. |

## 9. Reproducible evaluation and suggested team division

Run `evaluate_geometry.py` on V6 results with the included development labels:

```powershell
python part3-basket/offline_v6/evaluate_geometry.py "$run/results_offline_v6" --clip gold --out "$run/geometry_v6.json"
python part3-basket/offline_v6/quality_check.py $frames "$run/results_offline_v6" --baseline "$run/results_offline_v5" --samples 20
```

Use `--clip no` for New Orleans, `--clip det` for subsampled Detroit and `--frame-stride 2` for native Detroit. Those labels correspond to the particular development footage and must not be used on another video. `quality_check.py` is a directional marking support proxy, not a ground-truth metric. For tracker evaluation see `evaluate_ablation.py`, `evaluate_roles.py` and the minimap README; use the actual FPS and clip-specific evaluation labels. Keep failed runs and record failure cases, not just successful videos.

Suggested division of work (not assigned to specific people):

| Workstream | Deliverable |
|---|---|
| Geometry/initialization | Better semantic boundary and arc observations, calibration hypothesis checks, ablation table |
| Generalization/evaluation | Unseen clips with independent geometry annotations, baseline/final comparisons, failure montages |
| Tracking and role classification | Improved conservative long-gap linking and evaluation with real detections; team/referee handling |
| Integration/report | Reproducible runner, Windows smoke test, versioned artifacts, runtime profiling, figures and related-work section |

Agree on a shared frozen baseline before parallel changes. Each change should state its hypothesis, module, parameters, test inputs, coverage, absolute/relative errors, runtime and rejected cases. Never silently change evaluation labels or skip failed frames. Keep V6 output conventions so the minimap can consume improvements without rewriting it.

## 10. Definition of done and limitations

A reasonable next milestone is accurate, temporally stable overlays on **unseen** courts with documented failure/rejection behaviour, and a player minimap whose positions are not visibly shifted off actual markings. Provisional targets (engineering goals, not published standards): median <=5 px and mean <=8 px at 1280 × 720, visible-court IoU >=90%, median metric error <=25 cm where proper point GT exists, and correct (not merely finite) calibration coverage >=95% on a diverse test set. Re-evaluate these thresholds for the course report. V6 measurements in section 3 are at half resolution and cannot be compared directly to these full-resolution targets without scaling.

Windows execution has not been independently tested. Full native Detroit used explicit 960; automatic retry was exercised end-to-end on the 278-frame sample. The final flash modification was regression-checked against the other sequences but the complete packaged default runner was not independently rerun on Windows. The reference bank and real multi-camera orientation remain limitations. The supplied boxes simplify tracking, and no full referee detector exists. No professional position ground truth is available. The project is strong enough for further development, but not a universally solved court calibration system.

**Bottom line:** protect the simple architecture (one relative graph, one metric joint solve, independent minimap). Improve geometric evidence and test genuinely new footage before adding new algorithms.
