"""Evaluate SAM-workflow predictions on CystImagesDB against the expert-supervised XML annotations.

usage: python eval_cystimagesdb.py <Kidney dir> <pred dir> <out csv>
Reports both the manuscript's original object-matching protocol and strict one-to-one
matching (Hungarian, IoU > 0.5), plus difCAP and Dice, pooled and per severity class.
"""
import glob
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

KID, PRED, OUTCSV = sys.argv[1:4]


def gt_from_xml(path):
    r = ET.parse(path).getroot()
    H, Wd = int(r.attrib["height"]), int(r.attrib["width"])
    m = np.zeros((H, Wd), np.int32)
    k = 0
    for fh in r.findall(".//FreeHand"):
        if fh.attrib.get("DELETED") == "1":
            continue
        pts = np.array([(int(p.attrib["x"]), int(p.attrib["y"])) for p in fh.findall(".//FPoint")], np.int32)
        if len(pts) < 3:
            continue
        k += 1
        cv2.fillPoly(m, [pts], k)
    return m


def overlap(gt, pr):
    g_ids, g_area = np.unique(gt[gt > 0], return_counts=True)
    p_ids, p_area = np.unique(pr[pr > 0], return_counts=True)
    gi = {v: i for i, v in enumerate(g_ids)}
    pi = {v: i for i, v in enumerate(p_ids)}
    inter = np.zeros((len(g_ids), len(p_ids)))
    both = (gt > 0) & (pr > 0)
    pairs, cnt = np.unique(np.stack([gt[both], pr[both]]), axis=1, return_counts=True)
    for (g, p), c in zip(pairs.T, cnt):
        inter[gi[g], pi[p]] = c
    union = g_area[:, None] + p_area[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return iou, inter, g_area, p_area


rows = []
for f in sorted(glob.glob(os.path.join(PRED, "*.npz"))):
    name = os.path.basename(f)[:-4]
    cat, stem = name.split("__")
    gt = gt_from_xml(os.path.join(KID, "XML", cat, stem + ".xml"))
    pr = np.load(f)["mask"]
    iou, inter, ga, pa = overlap(gt, pr)
    nG, nP = iou.shape
    if nG and nP:
        r, c = linear_sum_assignment(-iou)
        tp = int((iou[r, c] > 0.5).sum())
        # original protocol: prediction A is TP if some GT B covers > 50% of A
        orig_tp = int((inter / pa[None, :] > 0.5).any(axis=0).sum())
    else:
        tp = orig_tp = 0
    g, p = gt > 0, pr > 0
    rows.append(dict(image=name, severity=cat, nGT=nG, nPred=nP, tp=tp, fp=nP - tp, fn=nG - tp,
                     orig_tp=orig_tp, orig_fp=nP - orig_tp,
                     dice=2 * (g & p).sum() / max(1, g.sum() + p.sum()),
                     CAP_gt=g.mean(), CAP_pred=p.mean(), difCAP=abs(g.mean() - p.mean())))

df = pd.DataFrame(rows)
df.to_csv(OUTCSV, index=False)


def summ(d):
    P = d.tp.sum() / max(1, d.tp.sum() + d.fp.sum())
    R = d.tp.sum() / max(1, d.nGT.sum())
    oP = d.orig_tp.sum() / max(1, d.nPred.sum())
    oR = d.orig_tp.sum() / max(1, d.nGT.sum())
    return pd.Series(dict(n_images=len(d), nGT=d.nGT.sum(), nPred=d.nPred.sum(),
                          strict_P=P, strict_R=R, strict_F1=2 * P * R / max(1e-9, P + R),
                          orig_P=oP, orig_R=oR, orig_F1=2 * oP * oR / max(1e-9, oP + oR),
                          dice_mean=d.dice.mean(), difCAP_mean=d.difCAP.mean(), difCAP_std=d.difCAP.std(ddof=0),
                          CAP_gt_mean=d.CAP_gt.mean(), CAP_pred_mean=d.CAP_pred.mean(),
                          CAP_corr=np.corrcoef(d.CAP_gt, d.CAP_pred)[0, 1] if len(d) > 2 else np.nan))


out = pd.concat([df.groupby("severity").apply(summ), summ(df).to_frame("ALL").T])
print(out.round(3).to_string())
out.to_csv(OUTCSV.replace(".csv", "_summary.csv"))
