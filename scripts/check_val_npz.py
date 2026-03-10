#!/usr/bin/env python3
"""Scan validation NPZs and report dtype/shape/min/max/mean and any NaN/Inf.

Usage: python scripts/check_val_npz.py [path_to_val_npz_dir]
"""
import sys
import numpy as np
import glob
import os

def scan(dirpath):
    files = sorted(glob.glob(os.path.join(dirpath, '*.npz')))
    print('Scanning', dirpath, 'found', len(files), 'files')
    bad = []
    for f in files:
        try:
            with np.load(f) as d:
                if 'rad' not in d:
                    bad.append((f, 'missing_rad'))
                    print(f, 'MISSING rad key')
                    continue
                rad = d['rad']
        except Exception as e:
            bad.append((f, 'load_err', str(e)))
            print('ERROR loading', f, e)
            continue

        has_nan = bool(np.isnan(rad).any())
        has_inf = bool(np.isinf(rad).any())
        try:
            mn = float(np.nanmin(rad))
            mx = float(np.nanmax(rad))
            mean = float(np.nanmean(rad))
        except Exception as e:
            mn = mx = mean = None
            bad.append((f, 'stat_err', str(e)))

        print(f, 'dtype=', rad.dtype, 'shape=', rad.shape, 'min=', mn, 'max=', mx, 'mean=', mean, 'has_nan=', has_nan, 'has_inf=', has_inf)

        if has_nan or has_inf:
            bad.append((f, 'nan_or_inf'))
        if rad.shape[0] != 31:
            bad.append((f, 'band_mismatch', rad.shape[0]))

    print('\nSummary bad files:', len(bad))
    for b in bad:
        print(b)

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'results/GMSR/hyperleaf_calib_data/val_npz'
    if not os.path.isdir(path):
        print('Directory not found:', path)
        sys.exit(2)
    scan(path)
