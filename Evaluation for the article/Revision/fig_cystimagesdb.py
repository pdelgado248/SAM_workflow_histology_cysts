"""Example figure for CystImagesDB (resolution-matched config): for the image with the median
strict F1 in each severity class, show the image, the expert annotation, and the SAM-workflow
mask coloured by one-to-one matching (TP green, FP red, FN yellow).

usage: python fig_cystimagesdb.py <Kidney dir> <pred dir> <per-image csv> <out png>
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval_helpers import gt_from_xml, overlap  # noqa: E402

KID, PRED, CSV, OUT = sys.argv[1:5]
df = pd.read_csv(CSV)
df["f1"] = 2 * df.tp / (2 * df.tp + df.fp + df.fn)
order = ["MildCystic", "Cystic", "SeverelyCystic"]
names = {"MildCystic": "Mildly cystic", "Cystic": "Cystic", "SeverelyCystic": "Severely cystic"}
fig, ax = plt.subplots(3, 3, figsize=(15, 11.5))
for i, sev in enumerate(order):
    d = df[df.severity == sev].sort_values("f1").reset_index(drop=True)
    row = d.iloc[len(d) // 2]
    cat, stem = row.image.split("__")
    im = np.array(Image.open(os.path.join(KID, "Images", cat, stem + ".jpg")).convert("RGB"))
    gt = gt_from_xml(os.path.join(KID, "XML", cat, stem + ".xml"))
    pr = np.load(os.path.join(PRED, row.image + ".npz"))["mask"]
    iou, _, _, _ = overlap(gt, pr)
    g_ids = np.unique(gt[gt > 0]); p_ids = np.unique(pr[pr > 0])
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] > 0.5
    tp_g, tp_p = set(g_ids[r[ok]]), set(p_ids[c[ok]])
    gt_rgb = np.zeros(im.shape, np.uint8); pr_rgb = np.zeros(im.shape, np.uint8)
    gt_rgb[np.isin(gt, list(tp_g))] = (40, 180, 70)
    gt_rgb[(gt > 0) & ~np.isin(gt, list(tp_g))] = (240, 200, 0)
    pr_rgb[np.isin(pr, list(tp_p))] = (40, 180, 70)
    pr_rgb[(pr > 0) & ~np.isin(pr, list(tp_p))] = (220, 40, 40)
    for j, (img, t) in enumerate([(im, "Image"), (gt_rgb, "Expert annotation (TP green, FN yellow)"),
                                  (pr_rgb, "SAM workflow (TP green, FP red)")]):
        ax[i, j].imshow(img); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(t, fontsize=12)
    ax[i, 0].set_ylabel(f"{names[sev]}\n{stem} (F1 = {row.f1:.2f})", fontsize=12)
plt.tight_layout()
plt.savefig(OUT, dpi=250)
print("saved", OUT)
