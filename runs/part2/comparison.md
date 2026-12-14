# Part 2 registration: simplified pipeline vs the committed baseline

**Decision: the simpler pipeline is ready to submit.** On a fixed ORB pair list it matches the re-run of commit `4af5033` on façade and improves Streetview, including the first-to-last overlap. Every frame gets a pose. The output contract holds.

The published handoff numbers used another pair list, so they are quoted below and are not subtracted from these scores. Under this list the re-run baseline itself scores 1.44 / 2.25 px on façade, not the published 1.15 / 1.44.

## Same inputs, same pairs

Both runs used `datasets/part2/{streetview,facade}` (first view as reference, frames in numeric order: yaw 0–15, then DSC order). Poses were scored with `tools/eval_part2_orb.py`: ORB matches, not the SIFT matches used to register. Consecutive pairs, pairs two views apart, and Streetview’s first view against its last. A pair needs 15 reprojected points; façade views 0 and 2 had 14 and were left out of both methods. Typical is the median of the pair medians. Worst is the maximum.

| Method | Streetview typical (px) | Streetview worst (px) | Façade typical (px) | Façade worst (px) | Direct / sequential / failed | Wall time |
|---|---:|---:|---:|---:|---|---:|
| Simplified pipeline | **3.65** | **11.10** (views 13–15) | 1.44 | **2.23** (views 4–6) | Streetview 3 / 13 / 0; façade 2 / 6 / 0 | 9 s, 4 s |
| Commit `4af5033`, re-run | 4.33 | 29.10 (views 0–15) | 1.44 | 2.25 (views 4–6) | Streetview 2 ref / 14 neighbour / 0 failed; façade 2 ref / 6 neighbour / 0 failed | 12 s, 7 s |
| Published committed (`4af5033`) | 4.02 | 62.84 | 1.15 | 1.44 | every frame | — |
| Published peer pipeline | 2.25 | 41.16 | 1.25 | 2.40 | — | — |
| Published reference-first experiment | 4.07 | 37.15 | 1.17 | 1.44 | — | — |
| Published strongest-match + point-to-plane | 2.71 | 35.00 | 1.17 | 1.33 | — | — |
| Published + joint pose refinement | 2.91 | 12.86 | 1.09 | 1.23 | joint refinement stays out of this pipeline | — |

Streetview’s loop pair (view 0 against view 15) is 1.50 px with the simplified poses and 29.10 px with the baseline. Rotation against the VGGT frame-to-reference poses: Streetview median 4.24° (max 7.92°) versus 4.04° (max 8.00°); façade median 0.79° (max 1.09°) versus 0.78° (max 0.96°).

## What the clouds show

Façade windows and ledges sit on one surface in both fused clouds (`runs/part2/figs_facade_simple/cloud_reference.png`). Appendix A surface thickness is 9.2 mm standard deviation versus 9.3 mm for the baseline. All 8 frames contribute (592,806 points).

Streetview’s reference view now shows one street light (`runs/part2/figs_streetview_simple/cloud_reference.png`). The remaining seam is views 13–15 at 11.1 px, where the chain meets the re-anchored last view. The baseline’s seam is the loop, a doubled arch in `figs_streetview_4af5033/cloud_reference.png`. All 16 frames contribute (1,085,979 points). Both clouds are under 5 million points, MAT and PLY agree, and every `R` has determinant +1.

## Why only the first frame is “direct”

A reference match needs at least 30 inliers, a 3D residual under 5% of the median depth (the size of a correct match on these sequences; 1% sat below the depth noise), and the kept pose must put at least 45% of the frame on the reference surface. That last check rejects a repeated patch that matches in 3D but does not land on the reference cloud. Streetview views 0, 1 and 15 register direct; the rest follow the previous frame. Façade views 0 and 1 register direct.

ICP is kept only when `feature RMS after <= 1.25 × max(feature RMS before, one ICP voxel)`, overlap is at least 0.30, and half of the RANSAC inliers stay inside the RANSAC threshold. The voxel term covers a residual that is already that small, and it does not stack on top of the 25%, so a slide along a wall is rejected. Joint pose refinement is not in this pipeline.
