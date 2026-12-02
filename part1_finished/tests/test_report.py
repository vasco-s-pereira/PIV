"""Run the six Appendix A tennis checks on saved Part 1 results."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import evaluate_court as court
import evaluate_sanity as sanity
from main1 import opencv_knn


class UnmaskedPairs:
    """Independent pair estimates for the decoupled tracker."""

    def __init__(self, tracker, features, frames, size):
        self.features = [tracker.try_load(str(features / f"{stem}.mat")) for _, _, stem in frames]
        reference, _ = tracker.try_load(str(features / "templateimg.mat"))
        self.w, self.h, self.extent = tracker.frame_geometry(reference, size)
        self.tracker = tracker
        self.cache = {}

    def H(self, i, j):
        if (i, j) not in self.cache:
            self.cache[i, j], _ = self.tracker.estimate_pair(
                self.features[i], self.features[j], self.extent, self.tracker.MIN_INLIERS_SEQ
            )
        return self.cache[i, j]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "images", "features", "ref", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--anchor-frame", type=int, required=True)
    parser.add_argument("--step-m", type=float, default=0.05)
    args = parser.parse_args()
    tracker = sanity.part1
    tracker.descriptor_knn = opencv_knn
    court.cv2.setNumThreads(2)

    _, summary = court.evaluate(args, exclude_iou_frame=args.anchor_frame)
    summary.pop("reference_landmark_residual_cm", None)
    summary.pop("reference_landmark_residual_detail_cm", None)
    frames = tracker.list_frames(args.images)
    matrices = [loadmat(args.results / f"homography_{n}.mat") for _, n, _ in frames]
    h, hc = ([m[key] for m in matrices] for key in ("H", "Hc"))
    nums = [n for n, _, _ in frames]
    estimator = UnmaskedPairs(tracker, args.features, frames,
                              tracker.image_size(court.list_images(args.images)[0]))
    summary["frames_with_valid_H"] = sum(bool(np.isfinite(m).all()) for m in h)
    summary["frames_with_valid_Hc"] = sum(bool(np.isfinite(m).all()) for m in hc)
    summary["cycle_by_baseline"] = sanity.compute_cycle_consistency(estimator, h)
    drift = sanity.compute_forward_backward(estimator, h, hc, max_len=len(h))
    if drift and drift["start"] != drift["end"]:
        for key in ("start", "end"):
            drift[key] = nums[drift[key]]
    else:
        drift = None
    summary["forward_backward"] = drift
    velocity = np.asarray(sanity.compute_temporal_smoothness(hc)["velocities"])
    finite = velocity[np.isfinite(velocity)]
    summary["corner_velocity_px_per_frame"] = (
        {"median": float(np.median(finite)), "p90": float(np.percentile(finite, 90))}
        if finite.size else None
    )
    summary["anchor_frame_excluded_from_iou"] = args.anchor_frame
    log = json.loads((args.results / "tracking_log.json").read_text())
    cuts = [e["frame"] for i, e in enumerate(log)
            if e.get("reason") == "cut" and (i == 0 or log[i-1].get("reason") != "cut")]
    summary["cut_frames"] = cuts
    fig, ax = court.plt.subplots(figsize=(10, 4))
    ax.plot(nums[1:], velocity)
    for i, cut in enumerate(cuts):
        ax.axvline(cut, color="tab:red", alpha=0.6, label="Detected cut" if i == 0 else None)
    if cuts:
        ax.legend()
    ax.set(xlabel="Frame", ylabel="Corner velocity (px/frame)", title="Temporal smoothness")
    fig.tight_layout()
    with (args.out / "temporal_smoothness.png").open("wb") as stream:
        fig.savefig(stream, format="png")
    court.plt.close(fig)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Appendix A report: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
