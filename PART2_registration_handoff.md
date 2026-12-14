# PIV Part 2 — simplify the registration code

## Goal for this revision

**Our priority is to simplify the Part 2 code while keeping the required outputs and checking alignment on Streetview and façade.** The pipeline should have one forward pass. Try the original reference first, fall back to the last successfully registered frame, and run ICP against the chosen anchor. Accept the ICP update when it preserves feature alignment, then fuse using the final poses.

Remove the best-seed search, bidirectional traversal, anchor voting, keyframe search, keyframe map, and motion prediction from the simplified candidate. Reuse the existing matching, RANSAC, ICP, and fusion code. Keep joint pose refinement as an experiment outside the submission pipeline.

Review the final diff alongside the benchmarks. A successful simplification makes the registration path easier for the whole group to explain, preserves the output contract and frame coverage, and checks both typical alignment and the worst visible seams.

## Benchmark results

Both methods were evaluated on the same RGB-D inputs, with the first view as the reference and the frames in numeric order. Streetview has 16 views and façade has 8. The metric uses independent ORB correspondences, separate from the SIFT matches used for registration. For each tested image pair, we compute the median pixel reprojection error. “Typical” is the median across those pairs and “worst” is their maximum. Streetview includes the overlap between the first and last views.

| Method | Streetview typical (px) | Streetview worst (px) | Façade typical (px) | Façade worst (px) |
|---|---:|---:|---:|---:|
| Our committed pipeline (4af5033) | 4.02 | 62.84 | 1.15 | 1.44 |
| Other group's pipeline | **2.25** | 41.16 | 1.25 | 2.40 |
| Our reference-first selection experiment | 4.07 | 37.15 | 1.17 | 1.44 |
| Strongest-match anchors with point-to-plane ICP | 2.71 | 35.00 | 1.17 | 1.33 |
| Strongest-match anchors and ICP, followed by joint pose refinement | 2.91 | **12.86** | **1.09** | **1.23** |

The committed and peer baselines registered every frame on both sequences. In Streetview, the committed version chained every view from yaw 2 through yaw 15 to the previous frame. It rejected usable direct estimates at yaw 13–15 because they disagreed with the chain. At yaw 15, the rejected estimate had 236 inliers. Prioritising eligible direct matches reduced the final rotation discrepancy against VGGT from 11.24° to 1.31°, while the typical reprojection error barely changed. VGGT poses are model estimates, so use the independent image metric alongside them.

## What the other group does well

- **Re-anchors directly when it can.** It tries the original template before falling back to the last registered frame. On Streetview, 7 views registered directly and 9 sequentially. This interrupts drift when the camera revisits the reference.
- **Checks whether ICP preserves feature alignment.** It measures the residual on the original RANSAC inliers before and after ICP and checks the refined pose still has enough feature support. Dense surface overlap alone can accept a pose that slides along a wall.
- **Keeps the control flow small.** Two anchor choices and refinement against the chosen target make the pipeline easier to trace. Their code uses an adaptive RANSAC budget with a 10,000-iteration minimum and a 100,000 cap. In our Streetview experiment, lowering the cap to 2,000 and removing the high minimum still registered every view and gave essentially the same median rotation discrepancy against VGGT (1.44° versus 1.50°).

## What we do well

- Our self-contained pipeline already has working RootSIFT matching, back-projection, Procrustes, adaptive RANSAC, point-to-plane ICP, and voxel fusion. The three-directory command runs the complete pipeline.
- The committed method performed well on façade, with 1.15 px typical and 1.44 px worst reprojection error. Keep it as the regression baseline while simplifying.
- The output path writes a transform per frame, preserves readable frames with valid depth when a fallback pose is available, and exports coloured MAT and PLY clouds. Preserve that behaviour. In the peer implementation, a frame that fails registration is skipped.
- The joint refinement experiment reduced Streetview's worst pair error to 12.86 px and produced fused clouds for both sequences. The peer pipeline still had better typical Streetview alignment. This makes joint refinement a useful comparison when evaluating the cost of a visible seam.

## Work to delegate

| Work | Scope | Deliverable |
|---|---|---|
| Anchor selection | Try the reference first. Accept a direct estimate with enough distributed inliers and low 3D residual. On failure, try the last successfully registered frame and compose its pose with the pairwise transform. Remove anchor voting, keyframe search, seed selection, and the bidirectional traversal from the candidate. | A short forward registration loop with logs for direct, sequential, and failed registrations. |
| ICP acceptance | Refine against the selected anchor's cloud. Compare RMS on the same RANSAC inliers before and after ICP, in the same coordinate system. Keep the initial estimate if the update worsens feature alignment beyond the chosen tolerance or fails the overlap check. Record the tolerance and rationale. | A single accept-or-reject decision with before/after feature RMS and overlap. |
| Fusion and delivery | Exercise the standard three-directory command. Check transform count and shapes, failed-frame fallback, valid depth handling, and coloured MAT/PLY outputs. Remove the keyframe map once the candidate uses pairwise ICP. | Verified output contract and frame contribution counts for both datasets. |
| Benchmark and integration | Run the exact simplified pipeline against the committed baseline and peer results. Keep inputs, frame order, and ORB evaluation pairs fixed. Report typical and worst error, direct/sequential/fallback counts, wall time, and matched-view cloud screenshots. | One comparison table and a decision on whether the simpler candidate is ready to submit. |

The exact combination of reference-first registration, last-successful fallback, and feature-checked pairwise ICP still needs an end-to-end benchmark. The table reports earlier variants. Review the failing pairs and the cloud screenshots before accepting a tradeoff between typical error and a visible seam.

Streetview also fits a fixed-centre panorama with a shared focal length near 259 px. That diagnostic reached 0.79 px typical and 0.84 px worst when evaluated with the fitted intrinsics. Façade requires translation, so this is a dataset-specific experiment. Use the supplied intrinsics for the general pipeline and the comparisons above.
