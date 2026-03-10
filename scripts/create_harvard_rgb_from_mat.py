#!/usr/bin/env python3
"""Create pseudo-RGB PNGs from Harvard .mat hyperspectral files for sampling/inference.
Saves up to 25 images into results/GMSR/Harvard_sample_net100_rgb.
"""
import os, glob, random, numpy as np
try:
    import hdf5storage as hdf5
except Exception:
    hdf5 = None
from scipy.io import loadmat
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MATDIR = os.path.expanduser('/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/harvard/CZ_hsdb')
OUT = os.path.join(ROOT, 'results', 'GMSR', 'Harvard_sample_net100_rgb')
os.makedirs(OUT, exist_ok=True)

mats = sorted(glob.glob(os.path.join(MATDIR, '*.mat')))
print('Found', len(mats), 'mat files in', MATDIR)
if len(mats) == 0:
    raise SystemExit('No mats found')
N = min(25, len(mats))
sel = random.sample(mats, N)

for p in sel:
    name = os.path.splitext(os.path.basename(p))[0]
    outp = os.path.join(OUT, name + '.png')
    if os.path.exists(outp):
        continue
    arr = None
    # try hdf5storage first for v7.3 mats
    if hdf5 is not None:
        try:
            d = hdf5.loadmat(p)
            # find likely array
            for k in ('ref','cube','rad','data'):
                if k in d and isinstance(d[k], np.ndarray):
                    arr = d[k]; break
            if arr is None:
                for v in d.values():
                    if isinstance(v, np.ndarray):
                        arr = v; break
        except Exception:
            arr = None
    if arr is None:
        try:
            d = loadmat(p)
            for k in ('ref','cube','rad','data'):
                if k in d and isinstance(d[k], np.ndarray):
                    arr = d[k]; break
            if arr is None:
                for v in d.values():
                    if isinstance(v, np.ndarray):
                        arr = v; break
        except Exception as e:
            print('failed to load', p, e)
            continue
    if arr is None:
        print('no array found in', p)
        continue
    hsi = np.array(arr)
    # canonicalize to H x W x B
    if hsi.ndim == 3 and hsi.shape[0] == hsi.shape[2]:
        # ambiguous; try to detect
        if hsi.shape[2] == 31:
            pass
    if hsi.ndim == 3 and hsi.shape[2] < hsi.shape[0]:
        # might be B x H x W
        if hsi.shape[0] <= 200:
            hsi = np.transpose(hsi, (1,2,0))
    if hsi.ndim != 3:
        print('unexpected shape', hsi.shape, 'for', p)
        continue
    B = hsi.shape[2]
    bands = [0, B//2, B-1]
    rgb = hsi[:,:,bands].astype(np.float32)
    # normalize per-image
    rgb = rgb - np.min(rgb)
    mx = np.max(rgb)
    if mx > 0:
        rgb = rgb / mx
    rgb = np.clip(rgb, 0.0, 1.0)
    img8 = (rgb*255.0).astype(np.uint8)
    # cv2 expects BGR
    img_bgr = cv2.cvtColor(img8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(outp, img_bgr)
    print('Wrote', outp)

print('Finished; sample dir:', OUT)
