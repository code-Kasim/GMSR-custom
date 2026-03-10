"""Create NPZ dataset from normalized HyperLeaf .npy cubes.
Reads HxW or BxHxW .npy files from results/GMSR/HyperLeaf_norm_mat, builds a dataset with 'rad' (C x H x W) and 'rgb' (3 x H x W) and writes NPZs into a temporary HYPER_DATA_ROOT structure under results/GMSR/hyperleaf_calib_data.
This script resizes images to PATCH_SIZE (default 128) when necessary.
"""
import os, glob, random
import numpy as np
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC = os.path.join(ROOT, 'results', 'GMSR', 'HyperLeaf_norm_mat')
OUT_ROOT = os.path.join(ROOT, 'results', 'GMSR', 'hyperleaf_calib_data')
TRAIN_DIR = os.path.join(OUT_ROOT, 'train_npz')
VAL_DIR = os.path.join(OUT_ROOT, 'val_npz')
PATCH_SIZE = 128

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

files = sorted(glob.glob(os.path.join(SRC, '*.npy')))
if len(files) == 0:
    raise SystemExit('No files in ' + SRC)

# choose subset (100 images max as requested)
n_select = min(100, len(files))
selected = random.sample(files, n_select)
random.shuffle(selected)
nt = int(len(selected) * 0.8)
train_files = selected[:nt]
val_files = selected[nt:]

print('Selected', len(selected), 'files for dataset; train', len(train_files), 'val', len(val_files))

idx = 1

def process_list(file_list, out_dir, start_idx=1):
    idx = start_idx
    for p in file_list:
        name = os.path.splitext(os.path.basename(p))[0]
        a = np.load(p)
        # canonicalize to H x W x B using heuristics
        if a.ndim == 3:
            # common layouts: (H, W, B), (B, H, W), (H, B, W), etc.
            H0, W0, B0 = a.shape
            # If it looks like (B, H, W) where middle dim is much smaller than last dim (common for leaf scans),
            # transpose to H, W, B
            if a.shape[1] < a.shape[2] and a.shape[0] > a.shape[1]:
                # (B, H, W) -> (H, W, B)
                a = np.transpose(a, (1, 2, 0))
            # If last dim is small (likely bands), assume already H x W x B
            elif a.shape[2] <= 200 and a.shape[0] > 50 and a.shape[1] > 10:
                # assume H x W x B already
                pass
            else:
                # try sensible permutation: pick permutation where last dim (bands) is >= 10 and <= 400
                perms = [(0,1,2),(1,2,0),(2,0,1)]
                chosen = None
                for perm in perms:
                    aa = np.transpose(a, perm)
                    Hc,Wc,Bc = aa.shape
                    if 8 < Bc <= 512 and Hc >= 8 and Wc >= 8:
                        chosen = aa
                        break
                if chosen is not None:
                    a = chosen
        else:
            print('Skipping non-3D file', p); continue
        a = a.astype(np.float32)
        H,W,B = a.shape
        # resample spectral axis to model output (31 bands)
        TARGET_BANDS = 31
        if B != TARGET_BANDS:
            x = np.linspace(0.0, 1.0, B)
            xp = np.linspace(0.0, 1.0, TARGET_BANDS)
            flat = a.reshape(-1, B)
            new_flat = np.empty((flat.shape[0], TARGET_BANDS), dtype=np.float32)
            for i in range(flat.shape[0]):
                new_flat[i, :] = np.interp(xp, x, flat[i, :])
            a = new_flat.reshape(H, W, TARGET_BANDS)
            B = TARGET_BANDS
        # create pseudo-RGB by picking bands [0, mid, last]
        bands = [0, B//2, B-1]
        rgb = a[:, :, bands]
        # normalize rgb to 0-1 (a is already normalized in HyperLeaf_norm_mat)
        # resize if needed to PATCH_SIZE
        if H != PATCH_SIZE or W != PATCH_SIZE:
            # resize each band separately
            rgb_res = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.float32)
            rad_res = np.zeros((PATCH_SIZE, PATCH_SIZE, B), dtype=np.float32)
            for b in range(3):
                rgb_res[:,:,b] = cv2.resize(rgb[:,:,b], (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
            for bb in range(B):
                rad_res[:,:,bb] = cv2.resize(a[:,:,bb], (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
            rgb = rgb_res
            a = rad_res
            H,W = PATCH_SIZE, PATCH_SIZE
        # format for repo: rad should be C x H x W (C=B), rgb should be C x H x W (C=3)
        rad_out = np.transpose(a, (2,0,1)).astype(np.float32)
        rgb_out = np.transpose(rgb, (2,0,1)).astype(np.float32)
        outp = os.path.join(out_dir, name + '.npz')
        np.savez(outp, rad=rad_out, rgb=rgb_out)
        idx += 1
    return idx

_ = process_list(train_files, TRAIN_DIR, 1)
_ = process_list(val_files, VAL_DIR, 1)
print('Wrote NPZs to', TRAIN_DIR, 'and', VAL_DIR)
print('Set HYPER_DATA_ROOT to', OUT_ROOT)
