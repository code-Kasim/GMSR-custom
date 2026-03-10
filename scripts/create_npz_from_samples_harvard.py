#!/usr/bin/env python3
"""Create train_npz and val_npz from sample PNGs and Harvard .mat cubes.
The script matches PNG basenames to MAT files in the Harvard CZ_hsdb folder, normalizes GT to [0,1],
creates patches (128x128, stride 64) and writes .npz files with keys 'rad' and 'rgb'.
"""
import os, glob, random, numpy as np
from scipy.io import loadmat
try:
    import hdf5storage as hdf5
except Exception:
    hdf5 = None
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PNG_DIR = os.path.join(ROOT, 'results', 'GMSR', 'Harvard_sample_net100_rgb')
MAT_DIR = os.path.expanduser('/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/harvard/CZ_hsdb')
OUT_ROOT = os.path.join(ROOT, 'results', 'GMSR', 'finetune_harvard_data')
TRAIN_DIR = os.path.join(OUT_ROOT, 'train_npz')
VAL_DIR = os.path.join(OUT_ROOT, 'val_npz')
PATCH_SIZE = 128
STRIDE = 64

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

pngs = sorted([p for p in glob.glob(os.path.join(PNG_DIR, '*')) if p.lower().endswith(('.png','.jpg','.jpeg'))])
print('Found', len(pngs), 'pngs in', PNG_DIR)
if len(pngs) == 0:
    raise SystemExit('No PNGs found in sample dir')

pairs = []
for p in pngs:
    name = os.path.splitext(os.path.basename(p))[0]
    # possible mat names: name + .mat
    matp = os.path.join(MAT_DIR, name + '.mat')
    if os.path.exists(matp):
        pairs.append((p, matp))
    else:
        print('Warning: MAT not found for', name)

print('Matched', len(pairs), 'pairs')
if len(pairs) == 0:
    raise SystemExit('No matching MAT files')

# split
random.shuffle(pairs)
nt = int(len(pairs) * 0.8)
train_pairs = pairs[:nt]
val_pairs = pairs[nt:]
print('Train pairs', len(train_pairs), 'Val pairs', len(val_pairs))

# helper im2patch (expects H x W x C for hyper and C x H x W for rgb? We'll follow dataset format in repo: rad and rgb are C x H x W?)

def im2patch_hyper(hsi, win, stride):
    # hsi: H x W x B
    H, W, B = hsi.shape
    patches = []
    for i in range(0, H - win + 1, stride):
        for j in range(0, W - win + 1, stride):
            sub = hsi[i:i+win, j:j+win, :]
            # repo expects rad shape: C x H x W
            patches.append(np.transpose(sub, [2, 0, 1]).astype(np.float32))
    return patches


def im2patch_rgb(rgbf, win, stride):
    # rgbf: H x W x 3 (0-1)
    H, W, C = rgbf.shape
    patches = []
    for i in range(0, H - win + 1, stride):
        for j in range(0, W - win + 1, stride):
            sub = rgbf[i:i+win, j:j+win, :]
            patches.append(np.transpose(sub, [2, 0, 1]).astype(np.float32))
    return patches

count = 0
# write function to process list into target dir

def process_list(pairs_list, out_dir, start_idx=1):
    idx = start_idx
    for pngp, matp in pairs_list:
        # load rgb
        rgb = cv2.imread(pngp)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgbf = rgb.astype(np.float32) / 255.0
        # load mat
        hsi = None
        if hdf5 is not None:
            try:
                d = hdf5.loadmat(matp)
            except Exception:
                d = None
        else:
            try:
                d = loadmat(matp)
            except Exception:
                d = None
        if d is None:
            print('Failed to load mat', matp); continue
        # find array
        arr = None
        for k in ('ref','cube','rad','data'):
            if k in d and isinstance(d[k], np.ndarray):
                arr = np.array(d[k])
                break
        if arr is None:
            # fallback pick first ndarray
            for v in d.values():
                if isinstance(v, np.ndarray):
                    arr = np.array(v); break
        if arr is None:
            print('No array in', matp); continue
        # canonicalize to H x W x B
        a = arr
        if a.ndim == 3:
            if a.shape[0] <= 50 and a.shape[1] > 50:
                # B x H x W
                a = np.transpose(a, [1,2,0])
            elif a.shape[2] <= 50 and a.shape[0] > 50:
                # H x W x B already
                pass
            else:
                # try to detect
                if a.shape[0] < a.shape[2]:
                    a = np.transpose(a, [1,2,0])
        else:
            print('unexpected arr shape', a.shape, 'in', matp); continue
        # normalize per-image
        a = a.astype(np.float32)
        mx = a.max()
        if mx <= 0:
            print('zero max in', matp); continue
        a = a / mx
        # create patches
        ph = im2patch_hyper(a, PATCH_SIZE, STRIDE)
        pr = im2patch_rgb(rgbf, PATCH_SIZE, STRIDE)
        if len(ph) == 0 or len(pr) == 0:
            # try center crop / resize fallback
            H,W,B = a.shape
            if H < PATCH_SIZE or W < PATCH_SIZE:
                # resize both to PATCH_SIZE using top-level cv2
                a_res = cv2.resize(np.transpose(a,[2,0,1]), (PATCH_SIZE, PATCH_SIZE)).transpose([1,2,0])
                rgb_res = cv2.resize(rgbf, (PATCH_SIZE, PATCH_SIZE))
                ph = [np.transpose(a_res,[2,0,1]).astype(np.float32)]
                pr = [np.transpose(rgb_res,[2,0,1]).astype(np.float32)]
            else:
                print('no patches for', pngp); continue
        # pair patches and save
        n = min(len(ph), len(pr))
        for k in range(n):
            outp = os.path.join(out_dir, 'train' + str(idx) + '.npz')
            np.savez(outp, rad=ph[k], rgb=pr[k])
            idx += 1
    return idx

start = 1
next_idx = process_list(train_pairs, TRAIN_DIR, start)
_ = process_list(val_pairs, VAL_DIR, next_idx)
print('Wrote npz files to', TRAIN_DIR, 'and', VAL_DIR)
