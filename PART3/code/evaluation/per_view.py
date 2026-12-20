"""Results by camera view: left-basket, centre-court and right-basket frames.

usage: python per_view.py CLIP CAL_V9 CAL_V9PLUS [--figure steps.png]
  The view of a frame is where the image point (640, 540) lands on the court
  with the V9+ calibration: left, middle or right third of the court length.
"""
import argparse, json
import numpy as np
from pathlib import Path

L, W = 28.6512, 15.24
VIEWS = ['left', 'centre', 'right']


def to_court(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2]/q[:, 2:]


def errors(Hc, gt, view):
    # feet outside the court and same-player jumps, per view
    f = gt[:, 0].astype(int)-1
    foot = np.c_[gt[:, 2]+gt[:, 4]/2, gt[:, 3]+gt[:, 5]]
    xy = np.zeros((len(gt), 2))
    for t in np.unique(f):
        m = f == t
        xy[m] = to_court(Hc[t], foot[m])
    out = np.maximum.reduce([-xy[:, 0], xy[:, 0]-L, -xy[:, 1], xy[:, 1]-W, np.zeros(len(xy))])
    order = np.lexsort((f, gt[:, 1]))
    steps, sf = [], []
    for a, b in zip(order[:-1], order[1:]):
        if gt[a, 1] == gt[b, 1] and f[b]-f[a] == 1:
            steps.append(np.linalg.norm(xy[b]-xy[a]))
            sf.append(f[b])
    steps, sf = np.array(steps), np.array(sf)
    res = {}
    for v in VIEWS:
        fm, sm = view[f] == v, view[sf] == v
        res[v] = dict(outside_pct=round(100*float((out[fm] > 1).mean()), 2) if fm.any() else None,
                      jumps=int((steps[sm] > 1).sum()))
    largest = np.zeros(len(Hc))
    for s, t in zip(steps, sf):
        largest[t] = max(largest[t], s)
    return res, largest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('clip', type=Path)
    p.add_argument('cal_v9', type=Path)
    p.add_argument('cal_v9plus', type=Path)
    p.add_argument('--figure', type=Path)
    a = p.parse_args()

    gt = np.loadtxt(a.clip/'gt/gt.txt', delimiter=',', usecols=(0, 1, 2, 3, 4, 5), ndmin=2)
    H9 = np.load(a.cal_v9/'homographies.npz')['Hc']
    Hp = np.load(a.cal_v9plus/'homographies.npz')['Hc']
    x = np.array([to_court(H, np.array([[640., 540.]]))[0, 0] for H in Hp])
    view = np.where(x < L/3, 'left', np.where(x > 2*L/3, 'right', 'centre'))

    # anchors tried / accepted / kept by the consensus, by the view of the anchor frame
    anc = json.loads((a.cal_v9plus/'anchor_report.json').read_text())
    kept = set(json.loads((a.cal_v9plus/'report.json').read_text()).get('path', {}).get('trusted_anchors', []))
    anchors = {v: [0, 0, 0] for v in VIEWS}
    for k, r in anc.items():
        v = view[int(k)-1]
        anchors[v][0] += 1
        anchors[v][1] += 'error' not in r
        anchors[v][2] += int(k) in kept

    e9, s9 = errors(H9, gt, view)
    ep, sp = errors(Hp, gt, view)
    print(f"{'view':8}{'frames':>7}{'anchors':>12}{'jumps V9/V9+':>15}{'out % V9/V9+':>16}")
    for v in VIEWS:
        an = '/'.join(map(str, anchors[v]))
        print(f"{v:8}{int((view == v).sum()):>7}{an:>12}{e9[v]['jumps']:>8} /{ep[v]['jumps']:>3}"
              f"{e9[v]['outside_pct']:>9} /{ep[v]['outside_pct']:>5}")

    if a.figure:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        colour = {'left': '#e8f1fb', 'centre': '#fdf0d5', 'right': '#e9f6ec'}
        fig, ax = plt.subplots(figsize=(7.2, 2.2))
        s = 0
        for i in range(1, len(view)+1):
            if i == len(view) or view[i] != view[s]:
                ax.axvspan(s+0.5, i+0.5, color=colour[view[s]], lw=0)
                s = i
        t = np.arange(1, len(view)+1)
        ax.plot(t, np.maximum(s9, 1e-3), color='#c0392b', lw=0.9, label='V9')
        ax.plot(t, np.maximum(sp, 1e-3), color='#1f4e8c', lw=1.1, label='V9+')
        ax.axhline(1, color='k', ls='--', lw=0.8)
        ax.set_yscale('log')
        ax.set_ylim(0.01, 40)
        ax.set_xlabel('frame')
        ax.set_ylabel('largest step (m)')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.figure, dpi=200)


if __name__ == '__main__':
    main()
