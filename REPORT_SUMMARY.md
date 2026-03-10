# GMSR Experiments — End-to-end Summary

Date: 2025-12-26

This document summarises the work performed on the GMSR repository from initial inference runs through dataset fixes, model augmentation (DASC), finetuning and calibration export. It describes experiments, problems found, code changes, commands run, results (good and bad), root causes, and suggested next steps.

## Short summary
- Goal: run inference and dataset-adaptive calibration for the GMSR model, diagnose poor external-dataset metrics (HyperLeaf, Harvard), implement a compact per-dataset calibration (DASC), and run a scale-only finetune on HyperLeaf calibration data.
- Outcome: DASC implemented and verified; dataset loader and NPZ creation made robust to band/count mismatches; numerical NaN bug in `SpatialAttention` fixed; 30-epoch scale-only finetune produced `net_30epoch.pth` and `calibration.npz`; inference on a 25-image finetune validation sample set produced mean MRAE 1.7480, RMSE 0.1137, PSNR 18.8934.

## Contents of this file
1. Timeline & experiments
2. Problems and diagnosis
3. Code changes and scripts added
4. Representative commands used
5. Key results and produced artifacts
6. Root-cause breakdown and fixes (why each change)
7. Remaining issues and recommended next steps
8. Quick actionable checklist
9. Closing summary

---

## 1) Timeline & experiments (what we ran and why)
- Initial inference with `net_119epoch.pth` on three 25-image sets (finetune val, HyperLeaf, Harvard). Observed very large MRAE on HyperLeaf and poor Harvard results.
- Diagnosed axis/order, dtype and band-count mismatches; normalized HyperLeaf GTs and created NPZ calibration dataset.
- Implemented Dataset-Adaptive Spectral Calibration (DASC) in `architecture/GMSR.py` as per-band learnable `scale` and `bias` with save/load helpers.
- Added finetune modes in `main.py`: `scale_only` (authoritative freeze) and `scale_plus_lastblock`.
- Launched scale-only finetune on a prepared HyperLeaf NPZ dataset (30-epoch target).
- Resolved NaN validation metrics by fixing a divide-by-zero in `SpatialAttention`.
- Exported learned calibration to `results/GMSR/finetune_hyperleaf_scale_only_30/calibration.npz` and ran inference on the 25-image finetune validation sample set.

## 2) Problems found and diagnosis evidence
- Mixed spectral band counts in NPZs (some with 352 bands while the model expects 31).
  - Evidence: `scripts/check_val_npz.py` reported multiple `band_mismatch` entries.
- Axis-order and dtype mismatches (H,W,B vs C,H,W; uint16 vs float32) across external GTs.
- NaN validation metrics during finetune despite decreasing training loss
  - Root cause: division by zero in `SpatialAttention` normalization when `max == min`, producing NaN outputs for some validation samples.
- Disk-space (`ENOSPC`) encountered when attempting to write many fixed GT/pred files to disk.

## 3) Code changes and scripts added (high level)
- architecture/GMSR.py
  - Added DASC parameters `scale` and `bias` (registered parameters).
  - Applied calibration in forward: `c = c * scale + bias`.
  - Added `save_calibration` and `load_calibration` helpers.
  - Fixed numeric stability in `SpatialAttention.forward` via denom clamp: `(max_val - min_val).clamp(min=1e-8)`.
- main.py
  - Added CLI flags: `--finetune_mode` (none|scale_only|scale_plus_lastblock) and `--data_root`.
  - Implemented authoritative freeze for `scale_only` (freeze all -> explicitly unfreeze `model.scale` & `model.bias`).
  - Create optimizer only over `p.requires_grad == True` parameters.
- dataset2.py
  - Added on-load spectral resampling to TARGET_BANDS=31 when NPZs have mismatched channel counts.
- run_infer_external.py
  - Auto-load calibration files adjacent to checkpoints; robust GT resampling prior to metric computation.

Scripts added under `scripts/` (diagnostics and helpers)
- `check_val_npz.py` — scan raw NPZs for dtype/shape/min/max/NaN/Inf.
- `check_val_loader.py` — instantiate `HyperDatasetValid` and validate returned tensors (ensures loader resampling works).
- `test_forward_val.py` — run model forward on val items and check for NaN/Inf in outputs.
- `create_npz_from_hyperleaf_norm.py` — create NPZ dataset from normalized HyperLeaf `.npy` (now resamples to 31 bands).
- `export_calibration.py` — extract learned `scale`/`bias` from checkpoint and save `.npz`.
- `smoke_test_dasc.py` — verify authoritative freeze results in `scale`/`bias` gradients only.

## 4) Representative commands executed
- Inspect NPZs:
  - `python scripts/check_val_npz.py results/GMSR/hyperleaf_calib_data/val_npz`
- Check loader behaviour:
  - `export PYTHONPATH=.; export HYPER_DATA_ROOT=$(pwd)/results/GMSR/hyperleaf_calib_data; python scripts/check_val_loader.py`
- Forward-check the model (detect NaNs):
  - `export PYTHONPATH=.; export HYPER_DATA_ROOT=$(pwd)/results/GMSR/hyperleaf_calib_data; python scripts/test_forward_val.py`
- Export calibration from checkpoint:
  - `conda run -n RhythmMamba bash -lc "export PYTHONPATH=. ; python scripts/export_calibration.py results/GMSR/finetune_hyperleaf_scale_only_30/net_30epoch.pth"`
- Run inference on 25-image finetune validation sample set (auto-loads calibration):
  - `conda run -n RhythmMamba bash -lc "export PYTHONPATH=. ; python run_infer_external.py --checkpoint results/GMSR/finetune_hyperleaf_scale_only_30/net_30epoch.pth --rgb_dir results/GMSR/finetune_val_sample_rgb --mat_dir results/GMSR/finetune_val_sample_mat --out_dir results/GMSR/finetune_hyperleaf_scale_only_30/infer_finetune_val_with_cal --device cuda"`

## 5) Key results & artifacts produced
- Checkpoint (finetune): `results/GMSR/finetune_hyperleaf_scale_only_30/net_30epoch.pth`.
- Calibration exported: `results/GMSR/finetune_hyperleaf_scale_only_30/calibration.npz` (arrays `scale` and `bias`, each shape (31,)).
- Inference outputs + metrics: `results/GMSR/finetune_hyperleaf_scale_only_30/infer_finetune_val_with_cal` with per-image outputs and `metrics.csv`.
- Aggregate metrics (25-image finetune validation sample set after scale-only finetune):
  - Mean MRAE = 1.7479984760284424
  - Mean RMSE = 0.11368042349815369
  - Mean PSNR = 18.89340806266879

## 6) Root-cause breakdown & why each fix
1. Large HyperLeaf MRAE
   - Cause: different spectral sampling, axis order and scale of HyperLeaf GTs.
   - Fix: normalize GTs and resample spectral axis to model's 31 bands at NPZ creation and on-load.

2. NaN validation metrics during finetune
   - Cause: division-by-zero in `SpatialAttention` normalization (when gradient map constant).
   - Fix: clamp denom `(max - min)` with small epsilon (1e-8) to prevent NaNs.

3. Unintentional trainable parameters when freezing
   - Cause: naive substring matching matched other bias-like tensors.
   - Fix: authoritative freeze: freeze all params, then unfreeze `model.scale` and `model.bias` explicitly.

4. Shape mismatch crashes (31 vs 352)
   - Cause: NPZs created before resampling fix left legacy 352-band files.
   - Fix: resample at NPZ creation; add loader resiliency to resample on-the-fly.

## 7) Remaining issues and recommended next steps (prioritised)
1. Run ablation Cases A/B/C on the target HyperLeaf 25-sample set:
   - A: baseline (no calibration) using original checkpoint
   - B: scale-only calibration (current checkpoint + calibration.npz)
   - C: scale + last-block finetune (requires training with `--finetune_mode scale_plus_lastblock`)

2. If you want exact HyperLeaf samples evaluated, provide local paths for RGBs and GT mats, or allow me to generate temporary RGBs and mats from NPZs in `results/GMSR/hyperleaf_calib_data`.

3. Regenerate NPZs to be fully consistent on-disk (overwrite) with 31 bands to remove runtime resampling overhead.

4. Optional: add automatic `model.save_calibration(...)` to training loop when saving the best checkpoint so calibration always accompanies a checkpoint.

5. Disk housekeeping: remove or convert large intermediate fixed files (convert to float16) if more disk space is required.

## 8) Quick actionable checklist (commands)
- Recreate consistent NPZs (overwrite):
  - `python scripts/create_npz_from_hyperleaf_norm.py --out_root results/GMSR/hyperleaf_calib_data --overwrite`
- Run full Cases A/B/C evaluation (skeleton):
  - Case A: baseline
    - `python run_infer_external.py --checkpoint results/GMSR/net_119epoch.pth --rgb_dir <rgb_folder> --mat_dir <gt_folder> --out_dir results/GMSR/caseA`
  - Case B: scale-only
    - `python run_infer_external.py --checkpoint results/GMSR/finetune_hyperleaf_scale_only_30/net_30epoch.pth --rgb_dir <rgb_folder> --mat_dir <gt_folder> --out_dir results/GMSR/caseB`
  - Case C: requires finetune with `--finetune_mode scale_plus_lastblock` then run inference as above.

## 9) Closing summary
- We implemented a low-risk calibration (DASC), made the dataset and loader robust to band mismatches, fixed a numerical bug that produced NaNs, and produced a working scale-only calibration with measurable metrics on local finetune samples. The next value-added steps are to run the ablation (A/B/C) on the exact HyperLeaf samples you care about and to regenerate the on-disk NPZs for consistency.

If you want, I can now:
- Run inference on the HyperLeaf 25-sample set (I can prepare data from NPZs or use your local paths).
- Run Cases A/B/C and produce a short comparison table and a worst-5 images gallery.
- Regenerate NPZs to be fully consistent on-disk.

Pick one and I'll proceed.
