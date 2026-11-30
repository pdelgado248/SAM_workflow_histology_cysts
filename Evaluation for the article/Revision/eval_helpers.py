import xml.etree.ElementTree as ET
import cv2
import numpy as np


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


