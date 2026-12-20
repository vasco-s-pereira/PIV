"""Imperfect detections made from the annotation, to test the tracker.

usage: python degrade_boxes.py GT_IN GT_OUT KIND VALUE SEED
  drop    VALUE = fraction of boxes removed at random (e.g. 0.3)
  gap     VALUE = seconds each player loses, once every 10 s (e.g. 2)
  jitter  VALUE = Gaussian noise on x, y, w, h as a fraction of the box height (e.g. 0.05)
"""
import sys, numpy as np
src, dst, kind, val, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(seed)
rows = [l.rstrip('\n') for l in open(src) if l.strip()]
a = np.array([[float(x) for x in r.split(',')] for r in rows])
keep = np.ones(len(a), bool)
if kind == 'drop':
    keep = rng.random(len(a)) >= val
elif kind == 'gap':
    # each player loses val-second blocks, one per 10 s of presence
    fps = 25; blk = int(val*fps)
    for pid in np.unique(a[:, 1]):
        idx = np.where(a[:, 1] == pid)[0]; idx = idx[np.argsort(a[idx, 0])]
        for s in range(0, len(idx), 10*fps):
            if len(idx)-s <= blk: break
            st = s+rng.integers(0, max(1, min(10*fps, len(idx)-s)-blk)); keep[idx[st:st+blk]] = False
elif kind == 'jitter':
    h = a[:, 5]; n = rng.normal(0, val, (len(a), 4))*h[:, None]
    a[:, 2:6] += n; a[:, 4] = np.maximum(a[:, 4], 4); a[:, 5] = np.maximum(a[:, 5], 4)
with open(dst, 'w') as f:
    for r, k in zip(a, keep):
        if k: f.write(','.join([str(int(r[0])), str(int(r[1]))]+[f'{v:.1f}' for v in r[2:6]]+[str(int(v)) for v in r[6:]])+'\n')
print(dst, int(keep.sum()), 'of', len(a))
