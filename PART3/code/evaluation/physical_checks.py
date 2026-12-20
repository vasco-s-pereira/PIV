"""Label-free checks of a calibration: annotated feet outside the court and one-frame jumps.

usage: python physical_checks.py CLIP CALIBRATION
  CLIP         clip folder with gt/gt.txt
  CALIBRATION  results/calibration folder (homographies.npz)
"""
import sys, json
import numpy as np
from pathlib import Path

L, W = 28.6512, 15.24  # NBA court in metres

clip, cal = Path(sys.argv[1]), Path(sys.argv[2])
Hc = np.load(cal/'homographies.npz')['Hc']
gt = np.loadtxt(clip/'gt/gt.txt', delimiter=',', usecols=(0, 1, 2, 3, 4, 5), ndmin=2)
f = gt[:, 0].astype(int)-1
foot = np.c_[gt[:, 2]+gt[:, 4]/2, gt[:, 3]+gt[:, 5], np.ones(len(gt))]
q = np.einsum('nij,nj->ni', Hc[f], foot)
xy = q[:, :2]/q[:, 2:]

# distance outside the court lines (0 inside)
out = np.maximum.reduce([-xy[:, 0], xy[:, 0]-L, -xy[:, 1], xy[:, 1]-W, np.zeros(len(xy))])

# steps of the same player between consecutive frames
order = np.lexsort((f, gt[:, 1]))
steps = np.array([np.linalg.norm(xy[b]-xy[a]) for a, b in zip(order[:-1], order[1:])
                  if gt[a, 1] == gt[b, 1] and f[b]-f[a] == 1])

print(json.dumps(dict(feet_outside_1m_pct=round(100*float((out > 1).mean()), 2),
                      jumps_over_1m=int((steps > 1).sum()),
                      step_p99_m=round(float(np.percentile(steps, 99)), 2),
                      largest_step_m=round(float(steps.max()), 2)), indent=1))
