#!/usr/bin/env python3
import os
import numpy as np
import h5py
from scipy.io import loadmat
import tifffile as tiff


def load_any(path):
    if not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == '.mat':
            # try h5py for v7.3
            try:
                f = h5py.File(path, 'r')
                keys = list(f.keys())
                if not keys:
                    f.close()
                    return None
                ds = f[keys[0]][()]
                f.close()
                return np.array(ds)
            except Exception:
                d = loadmat(path)
                keys = [k for k in d.keys() if not k.startswith('__')]
                if not keys:
                    return None
                arr = d[keys[0]]
                return np.array(arr)
        elif ext == '.npy':
            return np.load(path, allow_pickle=False)
        elif ext in ('.tif', '.tiff'):
            return tiff.imread(path).astype(np.float32)
        else:
            try:
                return np.load(path)
            except Exception:
                return None
    except Exception as e:
        print(' load_any error for', path, e)
        return None


cases = [
    (
        'ARAD',
        'results/GMSR/test_outputs',
        'data/ARAD_1K/val_mat',
        ['.mat'],
    ),
    (
        'HyperLeaf',
        'results/GMSR/HyperLeaf_net119_outputs',
        '/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/HyperLeaf2024/images',
        ['.tif', '.tiff', '.npy', '.mat'],
    ),
    (
        'Harvard',
        'results/GMSR/Harvard_net119_outputs',
        '/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/harvard/CZ_hsdb',
        ['.mat', '.npy', '.tif'],
    ),
]


def info_arr(tag, arr):
    if arr is None:
        print(f"  {tag}: MISSING")
        return
    arr = np.array(arr)
    print(f"  {tag} dtype", arr.dtype)
    try:
        mn = float(np.nanmin(arr))
        mx = float(np.nanmax(arr))
        mean = float(np.nanmean(arr))
    except Exception:
        mn = mx = mean = 'err'
    print('   min', mn, 'max', mx, 'mean', mean)
    print('   shape', getattr(arr, 'shape', None))
    print('   has_nan', bool(np.isnan(arr).any()))
    print('   has_inf', bool(np.isinf(arr).any()))


for name, out_root, gt_root, exts in cases:
    print('\n=== CASE', name, '===')
    if not os.path.isdir(out_root):
        print(' out_root missing:', out_root)
        continue
    mats = [f for f in os.listdir(out_root) if f.endswith('.mat')]
    mats = sorted(mats)[:5]
    if not mats:
        print(' no .mat preds in', out_root)
        continue
    for m in mats:
        base = os.path.splitext(m)[0]
        pred_path = os.path.join(out_root, m)
        # find GT candidate
        gt_path = None
        for e in exts:
            candidate = os.path.join(gt_root, base + e)
            if os.path.exists(candidate):
                gt_path = candidate
                break
        if gt_path is None and os.path.isdir(gt_root):
            for f in os.listdir(gt_root):
                if os.path.splitext(f)[0] == base:
                    gt_path = os.path.join(gt_root, f)
                    break
        print('\n--', base)
        print(' pred:', pred_path)
        print(' gt :', gt_path)
        pred = load_any(pred_path)
        gt = None
        if gt_path:
            gt = load_any(gt_path)
        info_arr('GT', gt)
        info_arr('PRED', pred)
        ok = True
        if gt is None:
            print(' CHECK: GT missing -> FAIL')
            ok = False
        else:
            if gt.dtype != np.float32:
                print(' CHECK: GT dtype != float32 -> FAIL')
                ok = False
        if pred is None:
            print(' CHECK: PRED missing -> FAIL')
            ok = False
        else:
            if pred.dtype != np.float32:
                print(' CHECK: PRED dtype != float32 -> FAIL')
                ok = False
        if gt is not None and pred is not None:
            if getattr(gt, 'shape', None) != getattr(pred, 'shape', None):
                print(' CHECK: shape mismatch ->', getattr(gt, 'shape', None), 'vs', getattr(pred, 'shape', None))
                ok = False
            else:
                print(' CHECK: shapes match')
            if np.isnan(gt).any() or np.isinf(gt).any():
                print(' CHECK: GT has NaN/Inf -> FAIL')
                ok = False
            if np.isnan(pred).any() or np.isinf(pred).any():
                print(' CHECK: PRED has NaN/Inf -> FAIL')
                ok = False
        print(' RESULT OK?', ok)
