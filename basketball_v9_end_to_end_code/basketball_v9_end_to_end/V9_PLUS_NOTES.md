# V9+ : full-clip tests and three robustness changes (Sofia, 6 Dec)

This folder is Luís's V9 (repo commit 93ada61) with small, **opt-in** changes. Without the new flags
it reproduces V9 exactly (checked: identical anchors, path and held-out errors on clip4 and clip6).
`v9_improvements.patch` shows every changed line against V9.

## 1. What the full clips showed (original V9)

V9 had only been run on the first 151 frames of clip6. I ran it end to end on both complete clips
(`--workers 2 --evaluate`, cached MoGe depth from the Drive clips, supplied gt boxes).

* **clip6 (Golden State, 651 frames):** works. 651/651 frames calibrated, 42/45 anchors, IDF1 100 %, 0 ID switches,
  team accuracy 100 %. Reference switches still move players by 0.5–0.6 m at frames 55, 386, 411 and 430.
* **clip4 (New Orleans, 875 frames):** many anchor fits are wrong. In centre-court views the fit puts a key or a
  shrunken court on the "NEW ORLEANS" centre logo (for example anchors 1–76, 361, 376 and 811–856).
  The path then switches between right and wrong references, giving 21–25 m jumps in the minimap
  (frames 662, 757), 7.7 % of positions outside the court, held-out P95 22 px and IDF1 83 %.
* **Depth scale:** comparing each accepted anchor with the depth plane, MoGe-2 is metric only up to a bias:
  about 0.81 depth-m per court-m along the court length and 0.64 along its width (clip6; clip4 0.71 / 0.62).
  A scale band alone did not fix clip4, because the wrong centre-court fits have a plausible scale
  (they are translated, not rescaled). So the fix below uses consistency between frames instead.

## 2. Changes

| Flag | File | What it does |
|---|---|---|
| `--consensus` | `propagate.py` (`trusted_anchors`, `long_links`) | **Multi-frame anchor consensus.** Two anchors are compared on the frames where both have a direct hypothesis (median court distance of an image grid). An anchor that agrees (< 1 m) with fewer than half of its comparable neighbours is dropped, worst first; an anchor is kept only if it agrees with at least two others. Frames left without a trusted hypothesis get **long-range direct links**: first to trusted anchors up to 300 frames away, then to already solved keyframes at any distance (a late centre view matches an early centre view). Direct links avoid chaining hundreds of homographies. |
| `--blend N` | `propagate.py` (`blend_path`) | **Cross-fade at reference switches.** Around each switch, the court positions of an image grid are averaged between the old and new reference over 2N+1 frames and a homography is refitted, so the disagreement is spread instead of appearing as a one-frame jump. Frames far from a switch are unchanged. Used with N = 12 (≈1 s). |
| (always) | `propagate.py` (`bridge_gaps`) | If some frames have no hypothesis at all, V9 used to stop with "No connected calibration". Now the Viterbi runs on each connected stretch and the gap is bridged from both sides by consecutive registrations. Only changes runs that previously crashed. |
| (report) | `register.py` (`court_errors`) | Held-out consistency **in metres** on the court (offset-7 pairs, same as V9's pixel metric), overall and for pairs that cross a reference switch. |
| `--scale-consensus T` | `calibration.py`, `local.py`, `run_v9.py` | Experimental, **not recommended**: second anchor pass with the line-pair scale limited to ±T around the clip's depth/court scale mode. It removed too many correct anchors. The per-anchor scale `depth_per_court_m` is still a useful diagnostic. |

`--dump` saves every hypothesis (`hypotheses.npz`) for offline experiments.

## 3. Results (same machine, 2 workers)

Command: `python run_end_to_end.py <clip> <out> --workers 2 --evaluate [--team-labels visual_team_labels_clip6.json] --blend 12 --consensus`

| | clip6 V9 | clip6 V9+ | clip4 V9 | clip4 V9+ |
|---|---|---|---|---|
| Anchors accepted / trusted | 42 / – | 42 / 25 | 46 / – | 46 / 11 |
| Reference switches | 13 | 11 | 14 | 11 |
| Held-out image error, median / P95 (px) | 0.35 / 6.60 | 0.50 / 5.10 | 0.29 / 21.96 | 0.39 / 7.06 |
| Held-out court error, median / P95 (m) | 0.018 / 0.27 | 0.025 / 0.20 | 0.016 / 0.93 | 0.022 / 0.27 |
| Same, pairs across a switch, median / P95 (m) | 0.20 / 0.97 | 0.065 / 0.97 | 0.80 / 22.45 | 0.15 / 3.84 |
| Annotated feet > 1 m outside the court | 0.0 % | 0.1 % | 4.5 % | 2.2 % |
| Same-ID steps > 1 m in one frame (count) | 7 | 5 | 60 | 32 |
| Largest same-ID step (m) | 1.83 | 1.38 | 25.1 | 4.4 |
| IDF1 / ID switches | 100 % / 0 | 100 % / 0 | 83.1 % / 9 | 85.2 % / 8 |
| Team accuracy | 100 % | 100 % | – | – |
| Calibration time per frame (s) | 0.215 | 0.219 | 0.198 | 0.245 |

Notes on the measures:

* The pixel and metre held-out errors use the offset-7 SIFT pairs that V9 never uses for linking. They measure temporal consistency, not absolute accuracy.
* "Outside the court" and "steps > 1 m" use the annotated foot points, and the annotated IDs for steps. They are plausibility checks: a player cannot move 1 m in 40 ms. They are not metric ground truth.
* For clip4 the remaining problems are at frames 800–875, a centre-court view at the end of the clip. There the trusted solution comes only from long links, and the overlay is still about 2–3 m off along the court.

## 4. Suggested next steps

1. Make `--consensus --blend 12` the default once Luís and Vasco have checked the overlays (clip4 `court_overlay.mp4`).
2. Centre-court calibration is still the weak point: a centre-circle/midline-specific hypothesis, or a score that ignores painted logos, would let centre views produce correct anchors of their own.
3. Label 10–20 landmark points on clip4 (as `landmarks_clip6.csv` does for clip6) to get an absolute error instead of plausibility checks.
