"""Check that the fast post-processing gives exactly the same masks as the original code.

usage:
  python verify_fast_postprocessing.py synthetic <repo dir>
  python verify_fast_postprocessing.py slide <repo dir> <image.tif> <reference dir>

synthetic: random label images with edge cases (one-pixel objects, one-row objects, objects
           sharing a label in disconnected places, rectangles with straight borders, textured
           objects, no background) and synthetic slides for the kidney mask.
slide:     runs the fast kidney mask and refinement on the saved SAM output of a real slide and
           compares with the outputs of the original code saved by make_reference.py.
"""
import json
import os
import sys
import time

import numpy as np

mode, repo = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import SAM_cyst_workflow as W  # noqa: E402

wf = W.SAM_cyst_workflow(save=False, args=None)


def random_case(rng, H, W_, n_obj, with_background=True):
    im = rng.integers(150, 256, size=(H, W_, 3)).astype(np.uint8)
    mask = np.zeros((H, W_), dtype=int) if with_background else rng.integers(1, 4, size=(H, W_))
    for k in range(n_obj):
        lab = int(rng.integers(5, 10 * n_obj))  # labels can repeat -> disconnected objects
        kind = rng.integers(0, 5)
        r, c = rng.integers(0, H), rng.integers(0, W_)
        if kind == 0:  # rectangle with straight borders, sometimes large
            h, w = rng.integers(1, 260), rng.integers(1, 260)
            mask[r:r + h, c:c + w] = lab
        elif kind == 1:  # ellipse
            a, b = rng.integers(2, 120), rng.integers(2, 120)
            yy, xx = np.ogrid[:H, :W_]
            mask[((yy - r) / a) ** 2 + ((xx - c) / b) ** 2 <= 1] = lab
        elif kind == 2:  # single pixel
            mask[r, c] = lab
        elif kind == 3:  # one row / one column
            if rng.random() < 0.5:
                mask[r, c:c + rng.integers(1, 200)] = lab
            else:
                mask[r:r + rng.integers(1, 200), c] = lab
        else:  # textured object (high grey-level std)
            h, w = rng.integers(10, 150), rng.integers(10, 150)
            mask[r:r + h, c:c + w] = lab
            im[r:r + h, c:c + w] = rng.integers(0, 256, size=im[r:r + h, c:c + w].shape)
    # uniform brightish interior for some objects so they pass the homogeneity test
    for lab in np.unique(mask)[::2]:
        if lab:
            im[mask == lab] = rng.integers(180, 230)
    return im, mask


def synthetic_kidney(rng, H, W_):
    im = np.full((H, W_, 3), 235, np.uint8)
    yy, xx = np.ogrid[:H, :W_]
    for _ in range(rng.integers(1, 6)):
        r, c = rng.integers(0, H), rng.integers(0, W_)
        a, b = rng.integers(10, H // 2), rng.integers(10, W_ // 2)
        im[((yy - r) / a) ** 2 + ((xx - c) / b) ** 2 <= 1] = rng.integers(60, 160)
    for _ in range(300):  # dark specks
        r, c = rng.integers(0, H), rng.integers(0, W_)
        im[r:r + rng.integers(1, 6), c:c + rng.integers(1, 6)] = 50
    holes = rng.random((H, W_)) < 0.02
    im[holes] = 240
    return im


if mode == "synthetic":
    rng = np.random.default_rng(1)
    fails = 0
    n = 0
    for it in range(60):
        H, W_ = int(rng.integers(150, 700)), int(rng.integers(150, 700))
        im, mask = random_case(rng, H, W_, int(rng.integers(1, 40)), with_background=(it % 10 != 0))
        km = (rng.random((H, W_)) > 0.05).astype(int) if it % 3 == 0 else np.ones((H, W_), int)
        for winProp in (1, 3, 5):
            wf.winProportion = winProp
            a = wf.refineMask(im, mask.copy(), km)
            b = wf.refineMaskFast(im, mask.copy(), km)
            n += 1
            if not (np.array_equal(a, b) and a.dtype == b.dtype):
                fails += 1
                print("REFINE MISMATCH case", it, winProp, np.sum(a != b))
    wf.winProportion = 5
    for it in range(30):
        im = synthetic_kidney(rng, int(rng.integers(200, 900)), int(rng.integers(200, 900)))
        for pieces in (1, 3, 4):
            wf.maxNumKidneyPieces = pieces
            a = wf.getFullKidneyMask(im)
            b = wf.getFullKidneyMaskFast(im)
            n += 1
            if not (np.array_equal(a, b) and a.dtype == b.dtype):
                fails += 1
                print("KIDNEY MISMATCH case", it, pieces, np.sum(a != b))
    wf.maxNumKidneyPieces = 3
    print(f"synthetic comparisons: {n}, mismatches: {fails}")

else:
    img, ref = sys.argv[3], sys.argv[4]
    stem = os.path.basename(img).split(".svs")[0]
    im = wf.load_im(img)
    m = np.load(os.path.join(ref, f"{stem}_sam_bordercorrected.npy"))
    T = {}
    t = time.perf_counter(); km = wf.getFullKidneyMaskFast(im); T["kidney_mask_fast"] = time.perf_counter() - t
    t = time.perf_counter(); r = wf.refineMaskFast(im, m.copy(), km); T["refinement_fast"] = time.perf_counter() - t
    km_ref = np.load(os.path.join(ref, f"{stem}_kidney_original.npy"))
    r_ref = np.load(os.path.join(ref, f"{stem}_final_original.npy"))
    T["kidney_identical"] = bool(np.array_equal(km, km_ref) and km.dtype == km_ref.dtype)
    T["final_identical"] = bool(np.array_equal(r, r_ref) and r.dtype == r_ref.dtype)
    T["pixels_different_final"] = int(np.sum(r != r_ref))
    T["n_cysts_fast"] = int(len(np.unique(r)) - 1)
    T["n_cysts_original"] = int(len(np.unique(r_ref)) - 1)
    T.update(json.load(open(os.path.join(ref, f"{stem}_reference_timing.json"))))
    json.dump(T, open(os.path.join(ref, f"{stem}_verification.json"), "w"), indent=1)
    print(json.dumps(T, indent=1))
