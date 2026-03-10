#!/usr/bin/env python3
"""Force-resample all .npz files under a directory to TARGET_BANDS and overwrite them.
Usage: python scripts/force_resample_npz.py /path/to/dir [TARGET_BANDS]
"""
import sys
import os
import glob
import numpy as np


def resample_rad(rad, target_bands=31):
    # rad expected shape: (C, H, W)
    if not isinstance(rad, np.ndarray) or rad.ndim != 3:
        raise ValueError('rad must be a 3D numpy array, got: %s' % (getattr(rad, 'shape', None),))
    C, H, W = rad.shape
    if C == target_bands:
        return rad.astype(np.float32)
    # perform linear interpolation along spectral axis per-pixel
    flat = rad.reshape(C, -1).transpose(1, 0)  # (H*W, C)
    x = np.linspace(0.0, 1.0, C)
    xp = np.linspace(0.0, 1.0, target_bands)
    new_flat = np.empty((flat.shape[0], target_bands), dtype=np.float32)
    for i in range(flat.shape[0]):
        new_flat[i, :] = np.interp(xp, x, flat[i, :])
    new = new_flat.reshape(H, W, target_bands)
    return np.transpose(new, (2, 0, 1)).astype(np.float32)


def process_dir(dirpath, target_bands=31):
    files = sorted(glob.glob(os.path.join(dirpath, '*.npz')))
    print('Found', len(files), 'npz files in', dirpath)
    for f in files:
        try:
            with np.load(f) as d:
                if 'rad' not in d:
                    print('Skipping (no rad):', f)
                    continue
                rad = d['rad']
                rgb = d.get('rgb', None)
        except Exception as e:
            print('Error loading', f, e)
            continue
        try:
            new_rad = resample_rad(rad, target_bands=target_bands)
        except Exception as e:
            print('Resample failed for', f, 'err:', e)
            continue
        # preserve rgb if present, else attempt to make a pseudo-rgb
        if rgb is None:
            # create pseudo-rgb from new_rad bands
            C = new_rad.shape[0]
            bands = [0, C // 2, C - 1]
            rgb = np.transpose(new_rad[:, :, bands], (1, 2, 0)) if new_rad.ndim == 3 else None
        # save overwrite
        try:
            np.savez(f, rad=new_rad, rgb=rgb)
        except Exception as e:
            print('Failed to write', f, e)
            continue
        print('Resampled and overwrote', f, '-> shape', new_rad.shape)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python scripts/force_resample_npz.py /path/to/dir [TARGET_BANDS]')
        sys.exit(2)
    d = sys.argv[1]
    t = int(sys.argv[2]) if len(sys.argv) > 2 else 31
    if not os.path.isdir(d):
        print('Not a directory:', d)
        sys.exit(3)
    process_dir(d, target_bands=t)
