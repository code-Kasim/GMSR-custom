import os
import glob
import cv2
import numpy as np
import torch
import hdf5storage as hdf5
from architecture.GMSR import GMSR
from utilsfold.utils import reconstruction_patch_image_gpu, save_matv73


def try_load_mat(path):
    d = hdf5.loadmat(path)
    # try common keys
    for key in ('ref', 'cube', 'rad', 'data'):
        if key in d:
            return d[key]
    # fallback: return first array-like value
    for v in d.values():
        if isinstance(v, np.ndarray):
            return v
    raise KeyError('no-array-found')


def compute_MRAE(gt, rec):
    error = np.abs(rec - gt) / (gt + 0.001)
    return float(np.mean(error.reshape(-1)))


def compute_RMSE(gt, rec):
    error = np.power(gt - rec, 2)
    return float(np.sqrt(np.mean(error)))


def compute_psnr(label, output):
    img_c, img_w, img_h = label.shape
    ref = label.reshape(img_c, -1)
    tar = output.reshape(img_c, -1)
    msr = np.mean((ref - tar) ** 2, 1)
    max1 = np.max(ref, 1)
    psnrall = 10 * np.log10(max1 ** 2 / msr)
    return float(np.mean(psnrall))


def pseudo_rgb_from_hsi(hsi):
    # hsi: H x W x C (C=31). pick 3 bands spaced across the spectrum
    C = hsi.shape[2]
    bands = [0, C//2, C-1]
    rgb = hsi[:, :, bands]
    # normalize to 0-1 per image
    rgb = np.clip(rgb, 0, 1)
    # scale to 0-255
    rgb8 = (rgb * 255.0).astype(np.uint8)
    return rgb8


def main(checkpoint='results/GMSR/net_55epoch.pth', data_root='data/ARAD_1K', out_root='results/GMSR/test_outputs', limit=None):
    os.makedirs(out_root, exist_ok=True)
    val_rgb_dir = os.path.join(data_root, 'val_rgb')
    val_mat_dir = os.path.join(data_root, 'val_mat')

    rgb_paths = sorted(glob.glob(os.path.join(val_rgb_dir, '*')))
    mat_paths = sorted(glob.glob(os.path.join(val_mat_dir, '*.mat')))

    if limit:
        rgb_paths = rgb_paths[:limit]
        mat_paths = mat_paths[:limit]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device', device)

    model = GMSR(3, 31)
    ck = torch.load(checkpoint, map_location='cpu')
    # map keys if checkpoint saved with state_dict different ordering
    if 'state_dict' in ck:
        ck = ck['state_dict']
    # build model state dict mapping (if needed)
    model_dict = {}
    sd = model.state_dict()
    # if keys match length directly
    if len(sd) == len(ck):
        for k1, k2 in zip(sd, ck):
            model_dict[k1] = ck[k2]
    else:
        # try direct load (best-effort)
        try:
            model.load_state_dict(ck)
            model = model.to(device)
        except Exception:
            for k in sd:
                if k in ck:
                    model_dict[k] = ck[k]
    if model_dict:
        model.load_state_dict(model_dict)
    model = model.to(device)
    model.eval()

    metrics = []
    for i,(rpath, mpath) in enumerate(zip(rgb_paths, mat_paths)):
        name = os.path.splitext(os.path.basename(rpath))[0]
        print(f'[{i+1}/{len(rgb_paths)}] {name}')
        rgb = cv2.imread(rpath)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgbf = np.float32(rgb) / 255.0
        rgb_input = np.expand_dims(np.transpose(rgbf, [2,0,1]), axis=0).copy()

        _, rec = reconstruction_patch_image_gpu(rgb_input, model, 128, 128)

        # load gt
        try:
            gt = try_load_mat(mpath)
        except Exception as e:
            print('failed to load', mpath, e)
            continue

        # ensure shapes: gt is HxWxC or CxHxW
        if gt.ndim == 3 and gt.shape[2] == 31:
            gt_hsi = gt
        elif gt.ndim == 3 and gt.shape[2] != 31 and gt.shape[0] == 31:
            gt_hsi = np.transpose(gt, [1,2,0])
        elif gt.ndim == 3 and gt.shape[0] == 31:
            gt_hsi = np.transpose(gt, [1,2,0])
        else:
            # try squeeze
            gt_hsi = np.squeeze(gt)

        # compute metrics
        try:
            mrae = compute_MRAE(gt_hsi, rec)
            rmse = compute_RMSE(gt_hsi, rec)
            # psnr expects CxWxH
            psnr = compute_psnr(np.transpose(gt_hsi,[2,1,0]), np.transpose(rec,[2,1,0]))
        except Exception as e:
            print('metric error for', name, e)
            continue

        metrics.append((name, mrae, rmse, psnr))

        # save mat
        out_mat = os.path.join(out_root, name + '.mat')
        save_matv73(out_mat, 'cube', rec)

        # save qualitative images (original RGB, gt pseudo-RGB, recon pseudo-RGB)
        recon_rgb = pseudo_rgb_from_hsi(rec)
        try:
            if gt_hsi.shape[2] >= 3:
                gt_rgb = pseudo_rgb_from_hsi(gt_hsi)
            else:
                gt_rgb = (np.transpose(gt_hsi,[2,0,1])*255).astype(np.uint8)
        except Exception:
            gt_rgb = recon_rgb

        cv2.imwrite(os.path.join(out_root, name + '_input.png'), cv2.cvtColor((rgbf*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_root, name + '_gt.png'), cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_root, name + '_rec.png'), cv2.cvtColor(recon_rgb, cv2.COLOR_RGB2BGR))

    # save metrics
    if metrics:
        import csv
        csv_path = os.path.join(out_root, 'metrics.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['name','MRAE','RMSE','PSNR'])
            for row in metrics:
                w.writerow(row)
        mean_mrae = sum(r[1] for r in metrics)/len(metrics)
        mean_rmse = sum(r[2] for r in metrics)/len(metrics)
        mean_psnr = sum(r[3] for r in metrics)/len(metrics)
        print('MEAN MRAE', mean_mrae, 'MEAN RMSE', mean_rmse, 'MEAN PSNR', mean_psnr)


if __name__ == '__main__':
    # default checkpoint chosen as best-by-PSNR previously found
    main()
