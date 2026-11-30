"""Reference outputs for verifying the optimised post-processing.

For one whole-slide image: runs SAM + patch-border correction once (published code) and
saves that intermediate mask, then runs the ORIGINAL kidney-mask and refinement steps on it
and saves their outputs and timings. The optimised code is later run on the same saved
intermediate mask, so any difference can only come from the post-processing.

usage: python make_reference.py <image.tif> <out_dir> <published repo dir>
"""
import json
import os
import sys
import time

import numpy as np
import torch

img, out, repo = sys.argv[1:4]
sys.path.insert(0, repo)
import SAM_cyst_workflow as W  # noqa: E402

os.makedirs(out, exist_ok=True)
stem = os.path.basename(img).split(".svs")[0]
ckpt = os.environ.get("SAM_CHECKPOINT", "sam_vit_h_4b8939.pth")
wf = W.SAM_cyst_workflow(imName=img, checkpointPath=ckpt, save=False, args=None)
im = wf.load_im(img)

T = {}
pre = os.path.join(out, f"{stem}_sam_bordercorrected.npy")
if not os.path.exists(pre):
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); m = wf.applySAMHistoSeg(im); T["sam_patches"] = time.perf_counter() - t
    t = time.perf_counter(); m = wf.correctPatchBorders(m); T["border_correction"] = time.perf_counter() - t
    T["peak_gpu_mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
    np.save(pre, m)
m = np.load(pre)

t = time.perf_counter(); km = wf.getFullKidneyMask(im); T["kidney_mask_original"] = time.perf_counter() - t
np.save(os.path.join(out, f"{stem}_kidney_original.npy"), km)
t = time.perf_counter(); r = wf.refineMask(im, m.copy(), km); T["refinement_original"] = time.perf_counter() - t
np.save(os.path.join(out, f"{stem}_final_original.npy"), r)

T.update(shape=list(im.shape), n_labels_in=int(len(np.unique(m)) - 1), n_labels_out=int(len(np.unique(r)) - 1))
json.dump(T, open(os.path.join(out, f"{stem}_reference_timing.json"), "w"), indent=1)
print(json.dumps(T, indent=1))
