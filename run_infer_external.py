#!/usr/bin/env python3
"""Inference helper for external dataset paths.
Usage examples (run from repo root):
  conda run -n RhythmMamba bash -lc "python run_infer_external.py \
    --checkpoint results/GMSR/net_55epoch.pth \
    --rgb_dir /full/path/to/dataset/images \
    --mat_dir /full/path/to/dataset/mats \
    --out_dir results/GMSR/HyperLeaf_infer"

If --mat_dir is omitted or empty, the script will run inference only and skip numeric metrics.
The script accepts TIFF (including multi-band) and common image formats. For multi-band TIFFs used as RGB input,
it will select three bands (first, middle, last) to form an RGB input if necessary.
"""
import argparse
import os
import glob
import sys
import numpy as np
import cv2
import torch
from architecture.GMSR import GMSR
from utilsfold.utils import reconstruction_patch_image_gpu, save_matv73

try:
    import hdf5storage as hdf5
except Exception:
    hdf5 = None

try:
    import tifffile
except Exception:
    tifffile = None


def read_image_any(path):
    # try cv2 first (reads 3-channel or grayscale)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        # try tifffile
        if tifffile is not None:
            try:
                arr = tifffile.imread(path)
                return arr
            except Exception:
                pass
        raise RuntimeError(f'Could not read image: {path}')
    # cv2 returns HxWxC in BGR order for color images
    if img.ndim == 3:
        # convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def to_rgb_input(arr):
    """Convert array to a 3-channel float RGB in [0,1]. If arr has >3 bands, pick bands [0, mid, -1]."""
    a = np.array(arr)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[2] >= 3:
        if a.shape[2] == 3:
            rgb = a
        else:
            c = a.shape[2]
            bands = [0, c // 2, c - 1]
            rgb = a[:, :, bands]
    else:
        raise RuntimeError('Unsupported image shape for RGB conversion: ' + str(a.shape))
    # normalize to 0-1 if needed
    if rgb.dtype.kind == 'f':
        rgbf = rgb.copy()
    else:
        # assume integer image; scale to [0,1] using dtype max
        info = np.iinfo(rgb.dtype) if np.issubdtype(rgb.dtype, np.integer) else None
        if info is not None:
            rgbf = rgb.astype(np.float32) / float(info.max)
        else:
            rgbf = rgb.astype(np.float32)
            rgbf = rgbf / (rgbf.max() if rgbf.max() > 0 else 1.0)
    # clip
    rgbf = np.clip(rgbf, 0.0, 1.0)
    return rgbf


def try_load_mat(path):
    # supports .mat via hdf5storage and multi-band TIFF via tifffile
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.tif', '.tiff') and tifffile is not None:
        try:
            arr = tifffile.imread(path)
            return arr
        except Exception:
            return None
    if ext in ('.mat',) and hdf5 is not None:
        try:
            d = hdf5.loadmat(path)
        except Exception:
            return None
        for k in ('ref', 'cube', 'rad', 'data'):
            if k in d and isinstance(d[k], np.ndarray):
                return d[k]
        for v in d.values():
            if isinstance(v, np.ndarray):
                return v
    # support simple numpy formats directly (.npy, .npz)
    if ext in ('.npy', '.npz'):
        try:
            ld = np.load(path, allow_pickle=True)
            # if it's an .npz with named arrays, try common keys
            if isinstance(ld, np.lib.npyio.NpzFile):
                for k in ('cube', 'rad', 'data'):
                    if k in ld:
                        return ld[k]
                # else return the first array
                keys = list(ld.keys())
                if len(keys) > 0:
                    return ld[keys[0]]
                return None
            else:
                return ld
        except Exception:
            return None

    return None


def infer_on_folder(checkpoint, rgb_dir, mat_dir, out_dir, device='cuda'):
    os.makedirs(out_dir, exist_ok=True)
    # load model
    model = GMSR(3, 31)
    ck = torch.load(checkpoint, map_location='cpu')
    if 'state_dict' in ck:
        ck = ck['state_dict']
    # try direct load
    try:
        model.load_state_dict(ck)
    except Exception:
        # try mapping keys
        sd = model.state_dict()
        model_dict = {}
        # conservative matching: copy any tensors from checkpoint whose key (after stripping 'module.' prefix)
        # matches a key in current model and shapes match. This helps when checkpoints and model constructors differ slightly.
        ck_keys = list(ck.keys())
        for k in sd:
            # prefer exact match
            if k in ck and ck[k].shape == sd[k].shape:
                model_dict[k] = ck[k]
                continue
            # try stripping module. prefix from checkpoint keys
            k_strip = 'module.' + k
            if k_strip in ck and ck[k_strip].shape == sd[k].shape:
                model_dict[k] = ck[k_strip]
                continue
            # try to find any ck key that endswith the model key and matches shape
            found = False
            for ck_k in ck_keys:
                if ck_k.endswith(k) and ck[ck_k].shape == sd[k].shape:
                    model_dict[k] = ck[ck_k]
                    found = True
                    break
        # load what we can
        model.load_state_dict(model_dict, strict=False)

    model = model.to(device)
    # Try to auto-load calibration file if present next to checkpoint
    try:
        ck_dir = os.path.dirname(checkpoint)
        base = os.path.splitext(os.path.basename(checkpoint))[0]
        cal_paths = [os.path.join(ck_dir, 'calibration.npz'), checkpoint + '.cal.npz', os.path.join(ck_dir, base + '_cal.npz')]
        for cpath in cal_paths:
            if os.path.exists(cpath):
                try:
                    loaded = model.load_calibration(cpath, strict=False)
                    if loaded:
                        print('Loaded calibration from', cpath)
                        break
                except Exception:
                    pass
    except Exception:
        pass
    model.eval()

    files = sorted(glob.glob(os.path.join(rgb_dir, '*')))
    imgs = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))]
    print('Found', len(imgs), 'images in', rgb_dir)

    metrics = []
    for i, p in enumerate(imgs, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        print(f'[{i}/{len(imgs)}] {name}')
        arr = read_image_any(p)
        rgbf = to_rgb_input(arr)
        rgb_input = np.expand_dims(np.transpose(rgbf, [2, 0, 1]), axis=0).copy()
        # run reconstruction
        _, rec = reconstruction_patch_image_gpu(rgb_input, model, 128, 128)

        # save reconstructed mat
        out_mat = os.path.join(out_dir, name + '.mat')
        try:
            save_matv73(out_mat, 'cube', rec)
        except Exception:
            # fallback: np.save
            np.save(os.path.join(out_dir, name + '.npy'), rec)

        # save pseudo RGBs (handle NaNs and clip safely)
        C = rec.shape[2]
        bands = [0, C // 2, C - 1]
        rec_rgb = rec[:, :, bands]
        # replace NaNs and clip
        rec_rgb = np.nan_to_num(rec_rgb, nan=0.0, posinf=1.0, neginf=0.0)
        rec_rgb = np.clip(rec_rgb, 0.0, 1.0)
        in_rgb_path = os.path.join(out_dir, name + '_input.png')
        gt_rgb_path = os.path.join(out_dir, name + '_gt.png')
        rec_rgb_path = os.path.join(out_dir, name + '_rec.png')
        cv2.imwrite(in_rgb_path, cv2.cvtColor((rgbf * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(rec_rgb_path, cv2.cvtColor((rec_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

        # if GT exists in mat_dir (support .mat, .tif, .tiff, .npy, .npz), compute metrics
        if mat_dir:
            # search for possible GT files with several extensions
            candidates = [os.path.join(mat_dir, name + ext) for ext in ('.mat', '.tif', '.tiff', '.npy', '.npz')]
            gt = None
            for gt_path in candidates:
                if os.path.exists(gt_path):
                    gt = try_load_mat(gt_path)
                    if gt is not None:
                        break
            if gt is not None:
                gt_h = np.array(gt)
                # normalize/transpose if needed (try common layouts)
                if gt_h.ndim == 3 and gt_h.shape[2] == rec.shape[2]:
                    gt_hsi = gt_h
                elif gt_h.ndim == 3 and gt_h.shape[0] == rec.shape[2]:
                    gt_hsi = np.transpose(gt_h, [1, 2, 0])
                else:
                    gt_hsi = np.squeeze(gt_h)
                # if GT has different number of spectral bands, resample spectrally to match reconstructed C
                if gt_hsi.ndim == 3 and gt_hsi.shape[2] != rec.shape[2]:
                    try:
                        B_gt = gt_hsi.shape[2]
                        C_rec = rec.shape[2]
                        x = np.linspace(0.0, 1.0, B_gt)
                        xp = np.linspace(0.0, 1.0, C_rec)
                        flat = gt_hsi.reshape(-1, B_gt)
                        new_flat = np.empty((flat.shape[0], C_rec), dtype=np.float32)
                        # interpolate per-pixel along spectral axis
                        for ii in range(flat.shape[0]):
                            new_flat[ii, :] = np.interp(xp, x, flat[ii, :])
                        gt_hsi = new_flat.reshape(gt_hsi.shape[0], gt_hsi.shape[1], C_rec)
                    except Exception:
                        # if resampling fails, fall back to taking/padding bands (best-effort)
                        if gt_hsi.shape[2] > rec.shape[2]:
                            gt_hsi = gt_hsi[:, :, :rec.shape[2]]
                        else:
                            pad = rec.shape[2] - gt_hsi.shape[2]
                            gt_hsi = np.pad(gt_hsi, ((0, 0), (0, 0), (0, pad)), 'constant')
                # ensure float32
                gt_hsi = gt_hsi.astype(np.float32)
                rec = rec.astype(np.float32)
                # Normalize GT to [0,1] if its dynamic range suggests integer/raw radiance (common in TIFF/uint16 mats)
                gt_max = float(np.max(gt_hsi)) if gt_hsi.size > 0 else 1.0
                if gt_max > 1.5:
                    gt_hsi = gt_hsi / gt_max
                # make prediction safe (clip/nan)
                rec = np.nan_to_num(rec, nan=0.0, posinf=1.0, neginf=0.0)
                rec_max = float(np.max(rec)) if rec.size > 0 else 1.0
                # if reconstruction is not in [0,1], try to scale to similar range as GT
                if rec_max > 1.5:
                    rec = rec / rec_max
                rec = np.clip(rec, 0.0, 1.0)
                # align sizes (crop to same size)
                hmin = min(gt_hsi.shape[0], rec.shape[0])
                wmin = min(gt_hsi.shape[1], rec.shape[1])
                gt_hsi = gt_hsi[:hmin, :wmin, :]
                rec_c = rec[:hmin, :wmin, :]
                # compute metrics with robust denominators
                epsilon = 1e-6
                mrae = np.mean(np.abs(rec_c - gt_hsi) / (gt_hsi + epsilon))
                rmse = float(np.sqrt(np.mean((rec_c - gt_hsi) ** 2)))
                # compute PSNR using normalized range (we normalized GT to [0,1], so MAX=1)
                ref = np.transpose(gt_hsi, [2, 1, 0]).reshape(gt_hsi.shape[2], -1)
                tar = np.transpose(rec_c, [2, 1, 0]).reshape(rec_c.shape[2], -1)
                msr = np.mean((ref - tar) ** 2, 1)
                mse = float(np.mean(msr))
                max_val = 1.0
                psnr = float(10 * np.log10((max_val ** 2) / (mse + 1e-12)))
                metrics.append((name, mrae, rmse, psnr))
                # save GT pseudo-rgb
                gt_rgb = gt_hsi[:, :, bands]
                cv2.imwrite(gt_rgb_path, cv2.cvtColor((np.clip(gt_rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                metrics.append((name, mrae, rmse, psnr))
                # save GT pseudo-rgb
                gt_rgb = gt_hsi[:, :, bands]
                cv2.imwrite(gt_rgb_path, cv2.cvtColor((np.clip(gt_rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    # save metrics CSV
    if metrics:
        import csv
        csv_path = os.path.join(out_dir, 'metrics.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['name', 'MRAE', 'RMSE', 'PSNR'])
            for row in metrics:
                w.writerow(row)
        mean_mrae = sum(r[1] for r in metrics) / len(metrics)
        mean_rmse = sum(r[2] for r in metrics) / len(metrics)
        mean_psnr = sum(r[3] for r in metrics) / len(metrics)
        print('MEAN MRAE', mean_mrae, 'MEAN RMSE', mean_rmse, 'MEAN PSNR', mean_psnr)
    else:
        print('No GT metrics (mat_dir missing or GT mats not found). Outputs saved to', out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--rgb_dir', required=True)
    ap.add_argument('--mat_dir', default='')
    ap.add_argument('--out_dir', default='results/GMSR/external_test_outputs')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    infer_on_folder(args.checkpoint, args.rgb_dir, args.mat_dir or None, args.out_dir, device=args.device)


if __name__ == '__main__':
    main()
