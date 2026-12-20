"""Shuffle the annotation IDs, to check that inference never reads them.

usage: python shuffle_ids.py GT_IN GT_OUT [SEED]
Run the tracker on both files; mot_predictions.txt must be identical.
"""
import sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
rows = [[x.strip() for x in l.split(',')] for l in open(src) if l.strip()]
ids = sorted({int(r[1]) for r in rows})
new = dict(zip(ids, np.random.default_rng(seed).permutation(np.array(ids)+100)))
with open(dst, 'w') as f:
    for r in rows:
        r[1] = str(int(new[int(r[1])]))
        f.write(','.join(r)+'\n')
