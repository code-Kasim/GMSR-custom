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
                    f.close(); return None
                ds = f[keys[0]][()]
                f.close(); return np.array(ds)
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


def ensure_hw_b(arr):
    # Convert array to shape (H,W,B) float32
    a = np.array(arr)
    # common shapes: (B,H,W), (B,W,H), (H,W,B), (H,B,W?)
    if a.ndim != 3:
        raise ValueError('unexpected ndim %s' % (a.ndim,))
    b,h,w = None,None,None
    # Try to detect band-first vs band-last
    # If first dim <= 100 (likely bands) and last two dims >100 (spatial), assume band-first
    if a.shape[0] <= 512 and a.shape[1] > 32 and a.shape[2] > 32:
        # shape (B,H,W) or (B,W,H)
        B,H,W = a.shape
        # Heuristic: if H < W and a shape indicates maybe swapped; but we want to match typical sizes
        # We'll assume model output often has B~31 and spatial dims ~ hundreds
        # Detect if last two dims match typical (H,W) by seeing if H matches other GTs? Simpler: if B in (31, 204) treat as band-first
        # To convert to (H,W,B), we need to know whether current is (B,H,W) or (B,W,H).
        # For safety, if H >= W assume (B,H,W), else (B,W,H)
        if a.shape[1] >= a.shape[2]:
            # (B,H,W)
            out = a.transpose(1,2,0)
        else:
            # (B,W,H) -> transpose to (B,H,W) then to (H,W,B)
            out = a.transpose(0,2,1).transpose(1,2,0)
        return out.astype(np.float32)
    else:
        # if first dim large (spatial), likely (H,W,B)
        if a.shape[2] <= 512:
            # assume (H,W,B)
            return a.astype(np.float32)
        # fallback: try to move band axis to last
        # if last dim small, assume (H,W,B)
        if a.shape[2] <= 512:
            return a.astype(np.float32)
        # otherwise try transpose
        return a.transpose(1,2,0).astype(np.float32)


cases = [
    ('ARAD', 'results/GMSR/test_outputs', 'data/ARAD_1K/val_mat'),
    ('HyperLeaf', 'results/GMSR/HyperLeaf_net119_outputs', '/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/HyperLeaf2024/images'),
    ('Harvard', 'results/GMSR/Harvard_net119_outputs', '/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/harvard/CZ_hsdb'),
]

for name, out_root, gt_root in cases:
    print('\n=== FIXING CASE', name, '===')
    if not os.path.isdir(out_root):
        print(' out_root missing:', out_root); continue
    fixed_out = out_root + '_fixed'
    fixed_gt = os.path.join('results','GMSR', name + '_gt_fixed')
    os.makedirs(fixed_out, exist_ok=True)
    os.makedirs(fixed_gt, exist_ok=True)
    mats = [f for f in os.listdir(out_root) if f.endswith('.mat')]
    mats = sorted(mats)
    print(' will process', len(mats), 'pred files')
    for m in mats:
        base = os.path.splitext(m)[0]
        pred_path = os.path.join(out_root, m)
        gt_candidate = None
        # search for gt with same base in gt_root
        if os.path.isdir(gt_root):
            for ext in ('.mat','.npy','.tif','.tiff'):
                p = os.path.join(gt_root, base + ext)
                if os.path.exists(p):
                    gt_candidate = p; break
            if gt_candidate is None:
                # look for matching basename ignoring extension
                for f in os.listdir(gt_root):
                    if os.path.splitext(f)[0] == base:
                        gt_candidate = os.path.join(gt_root,f); break
        try:
            pred = load_any(pred_path)
            if pred is None:
                print(' skip pred read fail', pred_path); continue
            pred_hw = ensure_hw_b(pred)
            # save fixed pred
            out_p = os.path.join(fixed_out, base + '_pred.npy')
            np.save(out_p, pred_hw.astype(np.float32))
            # process GT
            if gt_candidate:
                gt = load_any(gt_candidate)
                if gt is None:
                    print(' skip gt read fail', gt_candidate)
                else:
                    gt_hw = ensure_hw_b(gt)
                    # cast to float32
                    gt_hw = gt_hw.astype(np.float32)
                    out_g = os.path.join(fixed_gt, base + '_gt.npy')
                    np.save(out_g, gt_hw)
            else:
                print(' no gt candidate for', base)
        except Exception as e:
            print(' error processing', base, e)

print('\nDone fixing. Now re-checking using the new check script:')
# run check using existing script but point to fixed folders
from subprocess import Popen, PIPE
cmd = 'python scripts/check_gt_pred.py'
print('running:',cmd)
p = Popen(cmd, shell=True)
p.communicate()
