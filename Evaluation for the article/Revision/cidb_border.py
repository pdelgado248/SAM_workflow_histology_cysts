"""CystImagesDB: are the large cysts missed by the workflow located at the image border?

For the resolution-matched predictions (configuration B), counts the large annotated cysts
(equivalent diameter >= 200 um, pixel size 0.416 um) that are missed (no one-to-one match with
IoU > 0.5) and how many of them have their bounding box within 10 px (native resolution) of the
image edge, compared with all large annotated cysts.

usage: python cidb_border.py <Kidney dir> <prediction dir (npz files)>
"""
import glob, os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from eval_helpers import gt_from_xml, overlap

KID, PR = sys.argv[1:3]
UM, DMIN, EDGE = 0.416, 200.0, 10
n = dict(large=0, large_edge=0, missed_large=0, missed_large_edge=0)
for f in sorted(glob.glob(os.path.join(PR, "*.npz"))):
    cat, stem = os.path.basename(f)[:-4].split("__")
    gt = gt_from_xml(os.path.join(KID, "XML", cat, stem + ".xml"))
    pr = np.load(f)["mask"]
    iou, _, ga, _ = overlap(gt, pr)
    g_ids = np.unique(gt[gt > 0])
    matched = np.zeros(len(g_ids), bool)
    if iou.size:
        r, c = linear_sum_assignment(-iou)
        matched[r[iou[r, c] > 0.5]] = True
    H, W = gt.shape
    sl = ndi.find_objects(gt)
    for k, g in enumerate(g_ids):
        if 2 * np.sqrt(ga[k] / np.pi) * UM < DMIN:
            continue
        s = sl[g - 1]
        edge = min(s[0].start, s[1].start, H - s[0].stop, W - s[1].stop) <= EDGE
        n["large"] += 1; n["large_edge"] += edge
        if not matched[k]:
            n["missed_large"] += 1; n["missed_large_edge"] += edge
print(n)
print(f"missed large cysts at the edge: {n['missed_large_edge']}/{n['missed_large']} = "
      f"{n['missed_large_edge'] / n['missed_large']:.1%}; all large cysts at the edge: "
      f"{n['large_edge']}/{n['large']} = {n['large_edge'] / n['large']:.1%}")
