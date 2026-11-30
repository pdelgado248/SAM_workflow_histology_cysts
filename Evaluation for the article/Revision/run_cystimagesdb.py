"""Apply the published SAM workflow to the public CystImagesDB kidney subset.

usage: python run_cystimagesdb.py <Kidney dir> <out dir> <config: A|B> [stride]

Config A ("out-of-the-box"): native resolution (~0.416 um/px), all default parameters.
Config B ("resolution-matched"): images resampled to 2.008 um/px (the pixel size of our
    dataset) and the size-filter threshold set to the same physical size used for our
    whole-slide images (~117k px at 2.008 um/px). Images are smaller than one patch of our
    data, so they are processed as a single patch (winProportion=1).
In both configs the kidney mask is replaced by an all-ones mask: CystImagesDB images are
fields of view acquired inside the tissue, so there is no background to separate.
Masks are saved per image (resumable).
"""
import glob
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

# Workflow with the fast post-processing (fast-postprocessing branch; same masks as the original)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import SAM_cyst_workflow as W  # noqa: E402

# Load the SAM weights once instead of once per image (same model, same outputs)
_cache = {}
_orig_registry = W.sam_model_registry


class _Cached(dict):
    def __getitem__(self, k):
        def load(ckpt):
            if (k, ckpt) not in _cache:
                _cache[(k, ckpt)] = _orig_registry[k](ckpt)
            return _cache[(k, ckpt)]
        return load


W.sam_model_registry = _Cached()

KID, OUT, CFG = sys.argv[1], sys.argv[2], sys.argv[3]
STRIDE = int(sys.argv[4]) if len(sys.argv) > 4 else 1
CKPT = os.environ.get("SAM_CHECKPOINT", "sam_vit_h_4b8939.pth")
PX_DB, PX_OURS = 0.416, 2.008
os.makedirs(OUT, exist_ok=True)

if CFG == "A":
    wf = W.SAM_cyst_workflow(checkpointPath=CKPT, save=False, args=None)
    scale = 1.0
else:
    scale = PX_DB / PX_OURS
    # our WSIs: width ~7649 px -> patch 1529 px -> largeThres = 1529^2/20 ~ 116.9k px
    wf = W.SAM_cyst_workflow(checkpointPath=CKPT, save=False, args=None, winProportion=1)

files = sorted(glob.glob(os.path.join(KID, "Images", "*", "*.jpg")))[::STRIDE]
log = open(os.path.join(OUT, "timing.csv"), "a")
for f in files:
    cat = f.split(os.sep)[-2]
    name = f"{cat}__{os.path.splitext(os.path.basename(f))[0]}"
    dst = os.path.join(OUT, name + ".npz")
    if os.path.exists(dst):
        continue
    im = np.array(Image.open(f).convert("RGB"))
    H, Wd = im.shape[:2]
    if scale != 1.0:
        im = cv2.resize(im, (round(Wd * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
        win = im.shape[1]
        wf.largeThresProportion = max(1, int(round(win ** 2 / 116_900)))
    t0 = time.perf_counter()
    m = wf.applySAMHistoSeg(im)
    m = wf.correctPatchBorders(m)
    m = wf.refineMaskFast(im, m, np.ones(m.shape, dtype=int))
    dt = time.perf_counter() - t0
    if scale != 1.0:
        m = cv2.resize(m.astype(np.float32), (Wd, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    np.savez_compressed(dst, mask=m.astype(np.int32))
    log.write(f"{name},{im.shape[0]},{im.shape[1]},{dt:.2f}\n")
    log.flush()
    print(name, f"{dt:.1f}s", flush=True)
