"""End-to-end timing of the workflow with the fast post-processing (as runFullProcess runs it).

usage: python time_fast_end_to_end.py <repo dir> <out json> <image.tif> [<image.tif> ...]
"""
import json
import os
import sys
import time

import numpy as np
import torch

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import SAM_cyst_workflow as W  # noqa: E402

ckpt = os.environ.get("SAM_CHECKPOINT", "sam_vit_h_4b8939.pth")
def n_windows(length, win):
    """Number of patches along one dimension, as in applySAMHistoSeg: a strip shorter
    than a patch at the end is joined to the last patch."""
    n, start = 1, 0
    while length >= start + 2 * win:
        n, start = n + 1, start + win
    return n


res = []
for img in sys.argv[3:]:
    wf = W.SAM_cyst_workflow(imName=img, checkpointPath=ckpt, save=False, args=None)
    T = {}
    t0 = time.perf_counter()
    im = wf.load_im(img)
    T["load"] = time.perf_counter() - t0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); m = wf.applySAMHistoSeg(im); T["sam_patches"] = time.perf_counter() - t
    t = time.perf_counter(); m = wf.correctPatchBorders(m); T["border_correction"] = time.perf_counter() - t
    t = time.perf_counter(); km = wf.getFullKidneyMaskFast(im); T["kidney_mask"] = time.perf_counter() - t
    t = time.perf_counter(); m = wf.refineMaskFast(im, m, km); T["refinement"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t0
    win = int(np.floor(im.shape[1] / wf.winProportion))
    res.append(dict(image=os.path.basename(img), shape=list(im.shape), patch_size_px=win,
                    n_patches=n_windows(im.shape[0], win) * n_windows(im.shape[1], win),
                    n_cysts=int(len(np.unique(m)) - 1),
                    device="cuda" if torch.cuda.is_available() else "cpu", torch_threads=torch.get_num_threads(),
                    peak_gpu_mem_GB=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
                    times_s=T))
    print(json.dumps(res[-1]), flush=True)
    del wf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
json.dump(res, open(out, "w"), indent=1)
