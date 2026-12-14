"""Per-patch comparison of the SAM workflow and CystAnalyser at each minimum object size.

For each minimum equivalent radius (0, 3, 5, 7.5, 10, 15 px; diameters 0-60 um at 2.008 um/px),
objects below the minimum are removed from both predictions and from the ground truth, and per
patch we compute the F1 score (one-to-one matching, optimal assignment, IoU > 0.5) and difCAP
(|CAP_gt - CAP_pred|, CAP over the patch area). The two methods are compared with the Wilcoxon
signed-rank test (scipy defaults: zero differences dropped).

usage: python per_patch_by_size.py <Data for SAM comparison dir> [output csv]
"""
import glob, os, sys
import numpy as np, tifffile as tif
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
UM_PER_PX = 2.008


def load(p):
    m = np.asarray(tif.imread(p))
    return (m[..., 0] if m.ndim == 3 else m).astype(np.int64)


def size_filter(m, rmin):
    if rmin <= 0:
        return m
    ids, areas = np.unique(m[m > 0], return_counts=True)
    return np.where(np.isin(m, ids[areas < np.pi * rmin ** 2]), 0, m)


def f1(gt, pr, thr=0.5):
    g, p = np.unique(gt[gt > 0]), np.unique(pr[pr > 0])
    if len(g) == 0 or len(p) == 0:
        return 0.0
    gi = {v: k for k, v in enumerate(g)}; pi = {v: k for k, v in enumerate(p)}
    inter = np.zeros((len(g), len(p)))
    both = (gt > 0) & (pr > 0)
    pairs, cnt = np.unique(np.stack([gt[both], pr[both]]), axis=1, return_counts=True)
    for (a, b), c in zip(pairs.T, cnt):
        inter[gi[a], pi[b]] = c
    ga = np.array([(gt == v).sum() for v in g]); pa = np.array([(pr == v).sum() for v in p])
    iou = inter / (ga[:, None] + pa[None, :] - inter)
    r, c = linear_sum_assignment(-iou)
    tp = int((iou[r, c] > thr).sum())
    return 2 * tp / (len(g) + len(p))


rows = []
files = sorted(glob.glob(os.path.join(ROOT, "Ground Truth", "*.tif")))
for rmin in [0, 3, 5, 7.5, 10, 15]:
    res = {k: {"f1": [], "dif": []} for k in ("SAM", "CA")}
    for f in files:
        b = os.path.basename(f)
        g = size_filter(load(f), rmin)
        for k, pre in [("SAM", "cystsMask-"), ("CA", "cystanalyser-")]:
            p = size_filter(load(os.path.join(ROOT, "Cystanalyser and SAM Segmentations", pre + b)), rmin)
            res[k]["f1"].append(f1(g, p))
            res[k]["dif"].append(abs((g > 0).mean() - (p > 0).mean()))
    s, c = {k: np.array(v["f1"]) for k, v in res.items()}.values()
    ds, dc = {k: np.array(v["dif"]) for k, v in res.items()}.values()
    row = dict(min_diameter_um=round(2 * rmin * UM_PER_PX, 1),
               f1_SAM_better=int((s > c).sum()), f1_p=wilcoxon(s, c).pvalue,
               difCAP_SAM=ds.mean(), difCAP_SAM_sd=ds.std(), difCAP_CA=dc.mean(), difCAP_CA_sd=dc.std(),
               difCAP_SAM_lower=int((ds < dc).sum()), difCAP_p=wilcoxon(ds, dc).pvalue)
    rows.append(row)
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
if OUT:
    import csv
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
