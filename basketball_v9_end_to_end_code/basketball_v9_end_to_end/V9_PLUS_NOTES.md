# V9+ : full-clip tests and three robustness changes (Sofia, 6 Dec; consensus fixed 8 Dec)

This folder is Luís's V9 (repo commit 93ada61) with the V9+ propagation changes.
`--consensus` is now the default: on the 8 Dec measurements it is what fixes clip4
(held-out P95 22 px to 7 px, same-ID jumps 60 to 32) and it does not change the clip6 path.
`--no-consensus` restores the original V9 path. `--blend` stays off (0). It is temporal
smoothing, and handoff.md says not to hide a wrong fit that way.
`court_overlay.mp4` is not in this checkout, so this default follows those measurements
rather than a new viewing of the overlay. `v9_improvements.patch` shows the earlier diff against V9.

## 1. What the full clips showed (original V9)

V9 had only been run on the first 151 frames of clip6. I ran it end to end on both complete clips
(`--workers 2 --evaluate`, cached MoGe depth from the Drive clips, supplied gt boxes).

* **clip6 (Golden State, 651 frames):** works. 651/651 frames calibrated, 42/45 anchors, IDF1 100 %, 0 ID switches,
  team accuracy 100 %. Reference switches still move players by 0.5–0.6 m at frames 55, 386, 411 and 430.
* **clip4 (New Orleans, 875 frames):** many anchor fits are wrong. In centre-court views the fit puts a key or a
  shrunken court on the "NEW ORLEANS" centre logo (for example anchors 1–76, 361, 376 and 811–856).
  The path then switches between right and wrong references, giving 21–25 m jumps in the minimap
  (frames 662, 757), 7.7 % of tracked positions outside the court lines, held-out P95 22 px and IDF1 83 %.
* **Depth scale:** comparing each accepted anchor with the depth plane, MoGe is metric only up to a bias:
  the trusted anchors give about 0.81 depth-m per court-m along the court length and 0.65 along its width (clip6; clip4 0.72 / 0.63).
  A scale band alone did not fix clip4, because the wrong centre-court fits have a plausible scale
  (they are translated, not rescaled). So the fix below uses consistency between frames instead.

## 2. Changes

| Flag | File | What it does |
|---|---|---|
| `--consensus` | `propagate.py` (`anchor_disagreement`, `trusted_anchors`, `long_links`) | **Multi-frame anchor consensus.** Two anchors are compared on the frames where both have a direct hypothesis (median court distance of an image grid). An anchor that agrees (< 1.5 m) with fewer than half of its comparable neighbours is dropped, worst first; a kept anchor must agree with at least two others. Frames left without a trusted hypothesis get **long-range direct links**: first to trusted anchors up to 300 frames away, then to already solved keyframes at any distance (a late centre view matches an early centre view). Direct links avoid chaining hundreds of homographies. **8 Dec fix:** the first version used 1 m, which on clip6 removed the correct anchors 1 and 16 in a chain of removals and put frames 1–30 60–80 px off (found with `evaluate_markings.py`). 1.5 m keeps them and gives the same result on clip4. |
| `--blend N` | `propagate.py` (`blend_path`) | **Cross-fade at reference switches.** Around each switch, the court positions of an image grid are averaged between the old and new reference over 2N+1 frames and a homography is refitted, so the disagreement is spread instead of appearing as a one-frame jump. Frames far from a switch are unchanged. Used with N = 12 (≈1 s). |
| (always) | `propagate.py` (`bridge_gaps`) | If some frames have no hypothesis at all, V9 used to stop with "No connected calibration". Now the Viterbi runs on each connected stretch and the gap is bridged from both sides by consecutive registrations. Only changes runs that previously crashed. |
| (report) | `register.py` (`court_errors`) | Held-out consistency **in metres** on the court (offset-7 pairs, same as V9's pixel metric), overall and for pairs that cross a reference switch. |
| `--scale-consensus T` | `calibration.py`, `local.py`, `run_v9.py` | Experimental, **not recommended**: second anchor pass with the line-pair scale limited to ±T around the clip's depth/court scale mode. It removed too many correct anchors. The per-anchor scale `depth_per_court_m` is still a useful diagnostic. |

`--dump` saves every hypothesis (`hypotheses.npz`) for offline experiments.

## 3. Results (same machine, 2 workers)

Command: `python run_end_to_end.py <clip> <out> --workers 2 --evaluate [--team-labels visual_team_labels_clip6.json] --blend 12 --consensus`

| | clip6 V9 | clip6 V9+ | clip4 V9 | clip4 V9+ |
|---|---|---|---|---|
| Anchors accepted / trusted | 42 / – | 42 / 28 | 46 / – | 46 / 11 |
| Reference switches | 13 | 13 | 14 | 11 |
| Held-out image error, median / P95 (px) | 0.35 / 6.60 | 0.50 / 5.69 | 0.29 / 21.96 | 0.39 / 7.06 |
| Held-out court error, median / P95 (m) | 0.018 / 0.27 | 0.025 / 0.22 | 0.016 / 0.93 | 0.022 / 0.27 |
| Same, pairs across a switch, median / P95 (m) | 0.20 / 0.97 | 0.07 / 0.37 | 0.80 / 22.45 | 0.15 / 3.84 |
| clip6 labelled points (`evaluate_markings.py`), median / max (px) | 4.80 / 17.6 | 4.31 / 17.2 | – | – |
| clip6 boundary labels, median (px) | 3.38 | 3.09 | – | – |
| Annotated feet > 1 m outside the court | 0.0 % | 0.0 % | 4.5 % | 2.2 % |
| Same-ID steps > 1 m in one frame (count) | 7 | 4 | 60 | 32 |
| Largest same-ID step (m) | 1.83 | 1.38 | 25.1 | 4.4 |
| IDF1 / ID switches | 100 % / 0 | 100 % / 0 | 83.1 % / 9 | 85.2 % / 8 |
| Team accuracy | 100 % | 100 % | – | – |
| Calibration time per frame (s) | 0.22 | 0.20 | 0.20 | 0.23 |

Ablation (same anchors and links, offline):

| | clip6 labelled points med/max (px) | clip6 jumps | clip4 outside | clip4 jumps |
|---|---|---|---|---|
| V9 | 4.80 / 17.6 | 7 | 4.5 % | 60 |
| + blend | 4.31 / 17.2 | 4 | 4.5 % | 57 |
| + consensus | 4.80 / 17.6 | 7 | 2.3 % | 36 |
| + both | 4.31 / 17.2 | 4 | 2.2 % | 32 |

The consensus is what fixes clip4; on clip6 it removes 14 anchors that the path never used, so it changes nothing there. The blend gives the small gain on clip6.

Notes on the measures:

* The pixel and metre held-out errors use the offset-7 SIFT pairs that V9 never uses for linking. They measure temporal consistency, not absolute accuracy.
* "Outside the court" and "steps > 1 m" use the annotated foot points, and the annotated IDs for steps. They are plausibility checks (a player cannot move 1 m in 40 ms), not metric ground truth.
* The clip6 labels were used to find the 1 m problem above, so they are not an independent test of the final V9+.
* `--blend` is temporal smoothing at switches. handoff.md says not to hide wrong fits with smoothing: the blend does not make a wrong anchor right (it hardly helps clip4 on its own), so keep it as a display/tracking option and always look at the held-out errors.
* For clip4 the remaining problems are at frames 800–875, a centre-court view at the end of the clip. There the trusted solution comes only from long links, and the overlay is still about 1–3 m off along the court.

## 4. Suggested next steps

1. Done (13 Dec): `--consensus` is the default and `--blend` stays off. Pass `--no-consensus` to reproduce original V9.
2. Centre-court anchors: `calibration.py` now detects the centre circle (full circle crossed by the midcourt line, radius consistent with the sideline spacing) and drops hypotheses that miss it. A key-shaped logo at midcourt is no longer a legal anchor. Checked on synthetic rectified frames (`test_centre_circle.py`), not yet on clip4, because that clip is not in this checkout.
3. Still open: label 10–20 landmark points on clip4, including centre court and frames 800–875, in the same columns as `landmarks_clip6.csv`. Do not invent them, and do not feed them into the fitter. Score with `evaluate_markings.py` once `homographies.npz` exists.
