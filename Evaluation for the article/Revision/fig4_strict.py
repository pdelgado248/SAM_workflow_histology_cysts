"""Figure 4 redrawn with strict one-to-one matching (optimal assignment, IoU > 0.5), for all
objects as run and after removing objects smaller than 40 um (equivalent diameter) from both
methods and the ground truth (removed objects in grey).

Same layout and colour code as the submitted figure: top row, original patch and each
method's mask (TP green, FP red); bottom row, ground truth with one colour per cyst and the
ground truth as seen by each method (TP green, FN yellow).

usage: python fig4_strict.py <Data for SAM comparison dir> <patch base name> <output png>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from matplotlib.patches import Rectangle
from scipy.optimize import linear_sum_assignment

ROOT, BASE, OUT = sys.argv[1:4]
GREEN, RED, YELLOW = (0, 1, 0), (1, 0, 0), (1, 1, 0)


def load(p):
    m = np.asarray(tif.imread(p))
    return (m[..., 0] if m.ndim == 3 else m).astype(np.int64)


def match(gt, pr, thr=0.5):
    """Return the sets of matched GT and prediction labels (same rule as reevaluate_comparison.py)."""
    g_ids, p_ids = np.unique(gt[gt > 0]), np.unique(pr[pr > 0])
    gi = {v: k for k, v in enumerate(g_ids)}
    pi = {v: k for k, v in enumerate(p_ids)}
    inter = np.zeros((len(g_ids), len(p_ids)))
    both = (gt > 0) & (pr > 0)
    pairs, counts = np.unique(np.stack([gt[both], pr[both]]), axis=1, return_counts=True)
    for (g, p), c in zip(pairs.T, counts):
        inter[gi[g], pi[p]] = c
    ga = np.array([(gt == g).sum() for g in g_ids])
    pa = np.array([(pr == p).sum() for p in p_ids])
    iou = inter / (ga[:, None] + pa[None, :] - inter)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] > thr
    return set(g_ids[r[ok]]), set(p_ids[c[ok]]), len(g_ids), len(p_ids)


def paint(m, matched, col_hit, col_miss):
    out = np.zeros(m.shape + (3,))
    hit = np.isin(m, list(matched)) & (m > 0)
    out[hit] = col_hit
    out[(m > 0) & ~hit] = col_miss
    return out


img = tif.imread(os.path.join(ROOT, "Original patches", BASE))[..., :3]
gt = load(os.path.join(ROOT, "Ground Truth", BASE))
rng = np.random.default_rng(3)
lut = np.vstack([[0, 0, 0], rng.uniform(0.15, 1, (gt.max() + 1, 3))])
gt_col = lut[np.where(gt > 0, gt + 1, 0)]
GREY = (0.45, 0.45, 0.45)
RMIN = 10  # px, equivalent radius; 2 x 10 px x 2.008 um/px = 40 um diameter


def small(m, rmin):
    """Labels of objects with equivalent radius < rmin (same rule as reevaluate_comparison.py)."""
    ids, areas = np.unique(m[m > 0], return_counts=True)
    return set(ids[areas < np.pi * rmin ** 2])


fig, ax = plt.subplots(2, 6, figsize=(19, 6.9), gridspec_kw=dict(width_ratios=[0.3, 1, 1, 1, 1, 1]))
for a in ax.ravel():
    a.axis("off")
ax[0, 1].imshow(img)
ax[1, 1].imshow(gt_col)
ax[0, 1].set_title("Original patch", fontsize=14)
ax[1, 0].text(0.5, 0.5, "Ground\nTruth", ha="center", va="center", fontsize=14)
cols = [("SAM workflow", "cystsMask-", 0), ("CystAnalyser", "cystanalyser-", 0),
        ("SAM workflow", "cystsMask-", RMIN), ("CystAnalyser", "cystanalyser-", RMIN)]
for k, (name, pre, rmin) in enumerate(cols):
    pr = load(os.path.join(ROOT, "Cystanalyser and SAM Segmentations", pre + BASE))
    sp, sg = (small(pr, rmin), small(gt, rmin)) if rmin else (set(), set())
    pr_f = np.where(np.isin(pr, list(sp)), 0, pr)
    gt_f = np.where(np.isin(gt, list(sg)), 0, gt)
    mg, mp, nG, nP = match(gt_f, pr_f)
    tp = len(mp)
    print(f"{name} rmin={rmin}px: TP={tp} FP={nP - tp} FN={nG - tp}  F1={2*tp/(2*tp+nP-tp+nG-tp):.3f}")
    top, bot = paint(pr_f, mp, GREEN, RED), paint(gt_f, mg, GREEN, YELLOW)
    top[np.isin(pr, list(sp)) & (pr > 0)] = GREY
    bot[np.isin(gt, list(sg)) & (gt > 0)] = GREY
    ax[0, 2 + k].imshow(top)
    ax[1, 2 + k].imshow(bot)
    ax[0, 2 + k].set_title(name, fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.93))
for k0, txt in [(2, "All objects (as run)"), (4, "Objects smaller than 40 \u00b5m removed")]:
    a0, a1 = ax[0, k0].get_position(), ax[0, k0 + 1].get_position()
    fig.text((a0.x0 + a1.x1) / 2, 0.965, txt, ha="center", va="center", fontsize=15, weight="bold")
    fig.add_artist(plt.Line2D([a0.x0, a1.x1], [0.94, 0.94], transform=fig.transFigure, color="k", lw=1))
b0, b1 = ax[1, 0].get_position(), ax[1, 5].get_position()
fig.patches.append(Rectangle((b0.x0, b1.y0 - 0.01), b1.x1 - b0.x0 + 0.005, b1.height + 0.02,
                             transform=fig.transFigure, fill=False, ls="--", lw=1, color="k"))
fig.savefig(OUT, dpi=200)
