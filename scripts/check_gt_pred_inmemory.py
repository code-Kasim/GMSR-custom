"""In-memory GT / prediction checker.
Scans a prediction directory (expects .mat/.npy/.npz outputs saved by inference script) and a GT directory
and for each matching base filename checks:
 - loads pred and GT (supports .mat via hdf5storage/hdf5, .npy/.npz, .tif/.tiff via tifffile if available)
 - prints dtype, min, max, mean, shape for both
 - attempts to align layout to (H, W, B) for both (transpose heuristics)
 - if band counts differ, performs simple linear spectral interpolation (np.interp) in-memory to match pred bands
 - checks for NaN/Inf and reports pass/fail
This script intentionally performs no large disk writes (all fixes are in-memory).
"""
from __future__ import annotations
import os
import glob
import numpy as np
import sys
from typing import Optional

try:
    import tifffile
except Exception:
    tifffile = None

try:
    import hdf5storage as hdf5
except Exception:
    hdf5 = None

try:
    import h5py
except Exception:
    h5py = None


def try_load(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.npy',):
        return np.load(path)
    if ext in ('.npz',):
        with np.load(path) as d:
            # heuristics: pick first array that looks like HxWxB or BxHxW
            for k in d.files:
                arr = d[k]
                if arr.ndim == 3:
                    return arr
            # fallback to first
            return d[d.files[0]]
    if ext in ('.tif', '.tiff') and tifffile is not None:
        return tifffile.imread(path)
    if ext in ('.mat',) and hdf5 is not None:
        try:
            d = hdf5.loadmat(path)
            for k in ('cube', 'rad', 'data', 'ref'):
                if k in d and isinstance(d[k], np.ndarray):
                    return np.array(d[k])
            # otherwise choose first ndarray value
            for v in d.values():
                if isinstance(v, np.ndarray):
                    return np.array(v)
        except Exception:
            pass
    if ext in ('.mat',) and h5py is not None:
        try:
            with h5py.File(path, 'r') as f:
                # find first dataset
                for k in f.keys():
                    try:
                        arr = np.array(f[k])
                        if arr.ndim >= 2:
                            return arr
                    except Exception:
                        continue
        except Exception:
            pass
    # fallback: try np.load with allow_pickle
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None


def to_HW_B(arr: np.ndarray) -> np.ndarray:
    """Return an array shaped (H, W, B).
    Heuristics: if arr.ndim != 3 -> raise.
    If arr shape matches (H, W, B) or (H, B, W) or (B, H, W) or (W, H, B) etc, try to detect.
    """
    if arr is None:
        return None
    if arr.ndim != 3:
        # try to squeeze
        arr = np.squeeze(arr)
        if arr.ndim != 3:
            return None
    h, w, b = arr.shape
    # If last dim looks like bands (<=320) and first two big -> treat as H,W,B
    if b <= 512 and h > 10 and w > 10:
        return arr
    # If first dim small -> likely B,H,W
    if h <= 512 and w > 10 and b > 10 and h <= 512 and h < min(w, b):
        # arr is (B,H,W) -> transpose
        return np.transpose(arr, (1, 2, 0))
    # If shape is (B,W,H)
    if h <= 512 and b <= 512 and w > 10 and b < w:
        # (B,W,H) -> (H,W,B)
        return np.transpose(arr, (2, 1, 0))
    # try other permutations and pick one where last dim looks like bands (<=512)
    for perm in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]:
        a = np.transpose(arr, perm)
        H,W,B = a.shape
        if B <= 512 and H > 10 and W > 10:
            return a
    # fallback: return arr as-is
    return arr


def resample_spectral(gt: np.ndarray, target_bands: int) -> np.ndarray:
    """Simple linear interpolation along spectral axis. gt shape expected HxWxB.
    """
    H,W,B = gt.shape
    if B == target_bands:
        return gt
    x = np.linspace(0.0, 1.0, B)
    xp = np.linspace(0.0, 1.0, target_bands)
    flat = gt.reshape(-1, B)
    new_flat = np.empty((flat.shape[0], target_bands), dtype=np.float32)
    for i in range(flat.shape[0]):
        new_flat[i, :] = np.interp(xp, x, flat[i, :])
    return new_flat.reshape(H, W, target_bands)


def safe_stats(arr: np.ndarray):
    if arr is None:
        return None
    return (str(arr.dtype), float(np.nanmin(arr)), float(np.nanmax(arr)), float(np.nanmean(arr)), arr.shape, np.any(np.isnan(arr)), np.any(np.isinf(arr)))


def check_pair(pred_dir: str, gt_dirs: list[str], verbose: bool=True):
    """For each prediction file in pred_dir, try to find matching GT in gt_dirs by basename and run checks.
    Prints a summary and returns a list of dicts with details.
    """
    preds = sorted(glob.glob(os.path.join(pred_dir, '*')))
    imgs = [p for p in preds if os.path.splitext(p)[1].lower() in ('.mat', '.npy', '.npz', '.tif', '.tiff')]
    results = []
    if verbose:
        print(f'Found {len(imgs)} candidate prediction files in {pred_dir}')
    for p in imgs:
        base = os.path.splitext(os.path.basename(p))[0]
        pred = try_load(p)
        pred_stats = safe_stats(pred)
        # find GT candidate
        gt_path = None
        for d in gt_dirs:
            if d is None:
                continue
            candidate = None
            for ext in ('.mat', '.npy', '.npz', '.tif', '.tiff'):
                c = os.path.join(d, base + ext)
                if os.path.exists(c):
                    candidate = c
                    break
            if candidate:
                gt_path = candidate
                break
        if gt_path is None:
            # try any file in gt_dirs that contains base as substring
            for d in gt_dirs:
                if d is None: continue
                files = glob.glob(os.path.join(d, '*'))
                for f in files:
                    if base in os.path.basename(f):
                        gt_path = f
                        break
                if gt_path:
                    break
        gt = try_load(gt_path) if gt_path else None
        gt_stats = safe_stats(gt)
        # Attempt to align
        pred_hw = to_HW_B(pred) if pred is not None else None
        gt_hw = to_HW_B(gt) if gt is not None else None
        aligned = False
        notes = []
        if pred_hw is None:
            notes.append('pred_load_failed_or_not_3d')
        if gt_hw is None:
            notes.append('gt_load_failed_or_not_3d')
        if pred_hw is not None and gt_hw is not None:
            # ensure float32
            pred_f = pred_hw.astype(np.float32)
            gt_f = gt_hw.astype(np.float32)
            # resample spectral if needed
            if pred_f.shape[2] != gt_f.shape[2]:
                try:
                    gt_rs = resample_spectral(gt_f, pred_f.shape[2])
                    notes.append(f'gt_resampled_{gt_f.shape[2]}to{pred_f.shape[2]}')
                    gt_f = gt_rs
                except Exception as e:
                    notes.append('resample_failed')
            # normalize GT if large dynamic range
            gmax = np.nanmax(gt_f) if gt_f.size>0 else 1.0
            if gmax > 1.5:
                gt_f = gt_f / gmax
                notes.append('gt_normalized_by_max')
            pmax = np.nanmax(pred_f) if pred_f.size>0 else 1.0
            if pmax > 1.5:
                pred_f = pred_f / pmax
                notes.append('pred_normalized_by_max')
            # crop to same size
            hmin = min(gt_f.shape[0], pred_f.shape[0])
            wmin = min(gt_f.shape[1], pred_f.shape[1])
            gt_crop = gt_f[:hmin, :wmin, :]
            pred_crop = pred_f[:hmin, :wmin, :]
            # compute basic checks
            nan_gt = np.any(np.isnan(gt_crop))
            nan_pred = np.any(np.isnan(pred_crop))
            inf_gt = np.any(np.isinf(gt_crop))
            inf_pred = np.any(np.isinf(pred_crop))
            shapes_equal = gt_crop.shape == pred_crop.shape
            dtypes_ok = (gt_crop.dtype == np.float32) and (pred_crop.dtype == np.float32)
            aligned = shapes_equal and not nan_gt and not nan_pred and not inf_gt and not inf_pred and dtypes_ok
            res = dict(name=base, pred_path=p, gt_path=gt_path, pred_stats=pred_stats, gt_stats=gt_stats, aligned=aligned, notes=notes, shapes=(pred_crop.shape, gt_crop.shape), nan=(nan_pred, nan_gt), inf=(inf_pred, inf_gt))
        else:
            res = dict(name=base, pred_path=p, gt_path=gt_path, pred_stats=pred_stats, gt_stats=gt_stats, aligned=False, notes=notes)
        results.append(res)
        if verbose:
            print('---', base)
            print('pred:', pred_stats)
            print('gt  :', gt_stats, 'found at', gt_path)
            print('notes:', notes)
            print('aligned:', res.get('aligned', False))
    # summary
    total = len(results)
    ok = sum(1 for r in results if r.get('aligned'))
    print(f'SUMMARY for {pred_dir} vs {gt_dirs}: {ok}/{total} aligned')
    return results


if __name__ == '__main__':
    # simple CLI: pred_dir gt_dir1 [gt_dir2 ...]
    if len(sys.argv) < 3:
        print('Usage: python check_gt_pred_inmemory.py <pred_dir> <gt_dir1> [gt_dir2 ...]')
        sys.exit(1)
    pred_dir = sys.argv[1]
    gt_dirs = sys.argv[2:]
    check_pair(pred_dir, gt_dirs)
