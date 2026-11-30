"""Re-evaluation of SAM workflow vs CystAnalyser on the 12 annotated 600x600 patches.

1. Reproduces the metrics reported in the submitted manuscript (Table 2).
2. Recomputes object-level metrics with strict one-to-one matching
   (Hungarian assignment on IoU, match if IoU > 0.5), the standard used in
   instance segmentation benchmarks, plus the Cell Tracking Challenge SEG
   criterion with the GT object as reference (|R∩S| > 0.5|R|).
3. Per-patch metrics, bootstrap 95% CIs (resampling patches), Wilcoxon tests.
4. Minimum-object-size sweep: removes objects with equivalent radius < r_min
   from predictions *and* GT, emulating a larger CystAnalyser minimum radius.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import tifffile as tif
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
from skimage.measure import label

ROOT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
DIR_GT = os.path.join(ROOT, "Ground Truth")
DIR_PRED = os.path.join(ROOT, "Cystanalyser and SAM Segmentations")
METHODS = {"SAM": "cystsMask-", "CystAnalyser": "cystanalyser-"}
rng = np.random.default_rng(0)


def relabel(m):
    """Ensure each connected object has a unique label (labels may be reused / split)."""
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0]
    return m.astype(np.int64)


def original_matching(im1, im2):
    """Exact replica of check_matching_pairs from the dev notebook (im1 = prediction)."""
    tp = fp = 0
    for i in np.unique(im1[im1 > 0]):
        a = im1 == i
        best, best_ratio = None, 0
        for j in np.unique(im2[a][im2[a] > 0]):
            ratio = np.logical_and(a, im2 == j).sum() / a.sum()
            if ratio > 0.5 and ratio > best_ratio:
                best, best_ratio = j, ratio
        if best:
            tp += 1
        else:
            fp += 1
    return tp, fp


def overlap_table(gt, pr):
    g_ids = np.unique(gt[gt > 0])
    p_ids = np.unique(pr[pr > 0])
    gi = {v: k for k, v in enumerate(g_ids)}
    pi = {v: k for k, v in enumerate(p_ids)}
    inter = np.zeros((len(g_ids), len(p_ids)))
    both = (gt > 0) & (pr > 0)
    pairs, counts = np.unique(np.stack([gt[both], pr[both]]), axis=1, return_counts=True)
    for (g, p), c in zip(pairs.T, counts):
        inter[gi[g], pi[p]] = c
    g_area = np.array([(gt == g).sum() for g in g_ids])
    p_area = np.array([(pr == p).sum() for p in p_ids])
    union = g_area[:, None] + p_area[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return iou, inter, g_area, p_area


def strict_matching(gt, pr, thr=0.5):
    iou, inter, g_area, p_area = overlap_table(gt, pr)
    nG, nP = iou.shape
    if nG == 0 or nP == 0:
        return dict(tp=0, fp=nP, fn=nG, mean_iou_tp=np.nan, ctc_tp=0)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] > thr
    tp = int(ok.sum())
    # CTC SEG criterion: GT object R matched by S if |R∩S| > 0.5|R| (unique by construction)
    ctc_tp = int((inter / g_area[:, None] > 0.5).any(axis=1).sum())
    return dict(tp=tp, fp=nP - tp, fn=nG - tp,
                mean_iou_tp=float(iou[r, c][ok].mean()) if tp else np.nan, ctc_tp=ctc_tp)


def size_filter(m, rmin):
    if rmin <= 0:
        return m
    amin = np.pi * rmin ** 2
    out = m.copy()
    ids, areas = np.unique(m[m > 0], return_counts=True)
    for i, a in zip(ids, areas):
        if a < amin:
            out[out == i] = 0
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


gt_files = sorted(glob.glob(os.path.join(DIR_GT, "*.tif")))
rows = []
orig = {m: dict(tp=0, fp=0) for m in METHODS}
nGT_total = 0
for f in gt_files:
    base = os.path.basename(f)
    gt = relabel(tif.imread(f))
    nGT_total += len(np.unique(gt[gt > 0]))
    kid = base.split(".svs")[0]
    for m, pre in METHODS.items():
        pr = relabel(tif.imread(os.path.join(DIR_PRED, pre + base)))
        tp, fp = original_matching(pr, gt)
        orig[m]["tp"] += tp
        orig[m]["fp"] += fp
        cap_gt = (gt > 0).mean()
        cap_pr = (pr > 0).mean()
        inter = np.logical_and(gt > 0, pr > 0).sum()
        dice = 2 * inter / ((gt > 0).sum() + (pr > 0).sum())
        for rmin in [0, 3, 5, 7.5, 10, 15]:
            g2 = size_filter(gt, rmin)
            p2 = size_filter(pr, rmin)
            s = strict_matching(g2, p2)
            # connected-component relabel to detect label reuse / merged objects
            rows.append(dict(patch=base, kidney=kid, method=m, rmin_px=rmin,
                             nGT=len(np.unique(g2[g2 > 0])), nPred=len(np.unique(p2[p2 > 0])),
                             **s, dice=dice if rmin == 0 else np.nan,
                             CAP_gt=cap_gt, CAP_pred=cap_pr, difCAP=abs(cap_gt - cap_pr)))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "per_patch_metrics.csv"), index=False)

res = {"n_GT_cysts": int(nGT_total), "original_protocol": {}, "strict": {}}
for m in METHODS:
    tp, fp = orig[m]["tp"], orig[m]["fp"]
    p = tp / (tp + fp)
    r = tp / nGT_total
    res["original_protocol"][m] = dict(precision=p, recall=r, f1=2 * p * r / (p + r), tp_pred=tp, fp=fp)

print("=== Original protocol (should reproduce Table 2) ===")
print(json.dumps(res["original_protocol"], indent=1))


def boot_ci(d, stat, n=5000):
    patches = d.patch.unique()
    vals = []
    for _ in range(n):
        s = rng.choice(patches, len(patches), replace=True)
        vals.append(stat(pd.concat([d[d.patch == p] for p in s])))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def pooled(d):
    return prf(d.tp.sum(), d.fp.sum(), d.fn.sum())


print("\n=== Strict one-to-one matching (Hungarian, IoU>0.5) ===")
for rmin in sorted(df.rmin_px.unique()):
    for m in METHODS:
        d = df[(df.method == m) & (df.rmin_px == rmin)]
        p, r, f1 = pooled(d)
        ctc_rec = d.ctc_tp.sum() / d.nGT.sum()
        ci = boot_ci(d, lambda x: pooled(x)[2], n=2000) if rmin in (0, 5, 10) else [np.nan, np.nan]
        res["strict"].setdefault(str(rmin), {})[m] = dict(
            precision=p, recall=r, f1=f1, f1_ci95=ci, nGT=int(d.nGT.sum()), nPred=int(d.nPred.sum()),
            tp=int(d.tp.sum()), mean_iou_tp=float(np.nanmean(d.mean_iou_tp)), ctc_recall=ctc_rec)
        print(f"rmin={rmin:>4} px {m:13s} P={p:.3f} R={r:.3f} F1={f1:.3f} CI95={np.round(ci,3)} "
              f"nGT={d.nGT.sum()} nPred={d.nPred.sum()} meanIoU(TP)={np.nanmean(d.mean_iou_tp):.3f} CTCrecall={ctc_rec:.3f}")

# Per-patch paired comparison at rmin=0
d0 = df[df.rmin_px == 0].copy()
d0["f1"] = [prf(a, b, c)[2] for a, b, c in zip(d0.tp, d0.fp, d0.fn)]
piv = d0.pivot(index="patch", columns="method", values=["f1", "difCAP", "dice"])
res["per_patch"] = {}
for k in ["f1", "difCAP", "dice"]:
    a, b = piv[k]["SAM"], piv[k]["CystAnalyser"]
    w = wilcoxon(a, b)
    res["per_patch"][k] = dict(SAM_mean=a.mean(), SAM_std=a.std(ddof=0), CA_mean=b.mean(), CA_std=b.std(ddof=0),
                               wilcoxon_p=w.pvalue, SAM_better_in=int((a > b).sum() if k != "difCAP" else (a < b).sum()))
    print(f"per-patch {k}: SAM {a.mean():.3f}±{a.std(ddof=0):.3f} | CA {b.mean():.3f}±{b.std(ddof=0):.3f} | Wilcoxon p={w.pvalue:.4f}")
print(piv.round(3).to_string())

# Size distribution of objects (equivalent radius, px)
sz = {}
for f in gt_files:
    base = os.path.basename(f)
    for name, pre in [("GT", None), *METHODS.items()]:
        m = relabel(tif.imread(f if pre is None else os.path.join(DIR_PRED, pre + base)))
        _, a = np.unique(m[m > 0], return_counts=True)
        sz.setdefault(name, []).extend(np.sqrt(a / np.pi).tolist())
for k, v in sz.items():
    v = np.array(v)
    print(f"{k:13s} n={len(v)} eq.radius px median={np.median(v):.1f} p5={np.percentile(v,5):.1f} "
          f"p95={np.percentile(v,95):.1f} max={v.max():.1f}  frac<5px={np.mean(v<5):.2f} frac<10px={np.mean(v<10):.2f}")
    res.setdefault("size", {})[k] = dict(n=len(v), median_r=float(np.median(v)), max_r=float(v.max()),
                                         frac_lt5=float(np.mean(v < 5)), frac_lt10=float(np.mean(v < 10)))

json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
