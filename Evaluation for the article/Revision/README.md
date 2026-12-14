# Additional analyses (manuscript revision)

Scripts used for the analyses added to the revised manuscript. They use the same Python environment as the workflow (`requirements.txt`). Scripts that run SAM read the checkpoint path from the `SAM_CHECKPOINT` environment variable (default: `sam_vit_h_4b8939.pth` in the working directory).

## Comparison with CystAnalyser on the 12 annotated patches

`reevaluate_comparison.py <Data for SAM comparison dir> <output dir>`

- Reproduces the precision, recall and F1 score of the original comparison.
- Recomputes them with strict one-to-one matching (optimal assignment, IoU > 0.5), with bootstrap 95% confidence intervals over patches and paired Wilcoxon tests.
- Repeats the evaluation after removing objects below a minimum size (equivalent radius 3 to 15 px) from both predictions and the ground truth.

The input folder contains `Ground Truth/` and `Cystanalyser and SAM Segmentations/`.

`fig4_strict.py <Data for SAM comparison dir> <patch file name> <output png>` draws Figure 4 of the revised manuscript: one patch with the masks of both methods, matched one to one, with all objects and after removing objects smaller than 40 µm in equivalent diameter.

## Evaluation on CystImagesDB

Public dataset: https://gitlab.citius.gal/analyser/cystimagesdb (kidney subset, `Kidney.zip`).

1. `run_cystimagesdb.py <Kidney dir> <output dir> <A|B> [stride]` runs the workflow on every image.
   - `A`: native resolution, default parameters.
   - `B`: images resampled to 2.008 µm/pixel, the pixel size of our data.

   In both configurations the kidney mask is replaced by the whole image, because the dataset images are fields of view inside the tissue.
2. `eval_cystimagesdb.py <Kidney dir> <prediction dir> <output csv>` evaluates the predictions against the XML annotations, per severity class and overall.
3. `fig_cystimagesdb.py <Kidney dir> <prediction dir> <per-image csv> <output png>` shows the image with the median F1 score in each severity class.

`eval_helpers.py` holds the functions shared by these scripts.

## Fast post-processing: verification and timing

`SAM_cyst_workflow.py` includes faster versions of the kidney mask and of the refinement steps (`getFullKidneyMaskFast`, `refineMaskFast`), used by default. The original functions are kept and can be selected with `fastPostprocessing=False` or `--originalPostprocessing`.

1. `make_reference.py <image.tif> <output dir> <repository dir>` runs SAM on a whole-slide image, saves its output, then runs the original post-processing and saves the resulting masks and timings.
2. `verify_fast_postprocessing.py synthetic <repository dir>` compares the original and fast functions on synthetic label images with edge cases.
3. `verify_fast_postprocessing.py slide <repository dir> <image.tif> <output dir>` runs the fast post-processing on the saved SAM output and checks that the masks are identical, pixel by pixel, to those of the original code.
4. `time_fast_end_to_end.py <repository dir> <output json> <image.tif> [...]` times each step of the complete workflow. Set `CUDA_VISIBLE_DEVICES=""` to measure on the CPU only.
