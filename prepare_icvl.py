"""Prepare ICVL (or other) hyperspectral dataset for GMSR training.

- Scans a directory with .mat hyperspectral cubes (any common key: 'ref','rad','cube','data').
- Splits files into train/val (random, configurable ratio) or uses provided train/val dirs.
- Writes .mat files with key 'ref' into out_root/{train_mat,val_mat}/
- Generates RGB PNGs using provided spectral response filters and writes to out_root/{train_rgb,val_rgb}/

Usage examples:
python prepare_icvl.py --raw_dir /path/to/icvl_raw_mat --out_root ./data/ICVL --val_ratio 0.1

"""
import os
import argparse
import glob
import random
import numpy as np
import cv2
try:
    import hdf5storage
    has_hdf5 = True
    hdf5_loader = lambda p: hdf5storage.loadmat(p)
except Exception:
    try:
        import h5py
        has_h5py = True
    except Exception:
        has_h5py = False
    import scipy.io as sio
    has_hdf5 = False
    # loader fallback: prefer h5py for v7.3, otherwise scipy.io.loadmat
    def hdf5_loader(p):
        if has_h5py:
            f = h5py.File(p, 'r')
            # convert to dict-like mapping of arrays
            out = {}
            def recurse(name, obj):
                if isinstance(obj, h5py.Dataset):
                    try:
                        out[name] = obj[()]
                    except Exception:
                        out[name] = None
            f.visititems(recurse)
            f.close()
            return out
        else:
            return sio.loadmat(p)
import scipy.io as sio


def extract_cube(mat):
    # mat: dict-like from loadmat
    if 'ref' in mat:
        return np.array(mat['ref'])
    if 'rad' in mat:
        return np.array(mat['rad'])
    if 'cube' in mat:
        return np.array(mat['cube'])
    if 'data' in mat:
        return np.array(mat['data'])
    # fallback: pick the first ndarray-like with >=3 dims
    for k, v in mat.items():
        try:
            arr = np.array(v)
            if arr.ndim >= 3:
                return arr
        except Exception:
            continue
    raise KeyError('No hyperspectral cube found in mat')


def make_dirs(base):
    for d in ['train_mat', 'train_rgb', 'val_mat', 'val_rgb', 'train_npz', 'val_npz']:
        p = os.path.join(base, d)
        os.makedirs(p, exist_ok=True)


def load_filters(filters_path):
    # Accept .npz or .mat
    if filters_path.endswith('.npz'):
        data = np.load(filters_path)
        keys = list(data.keys())
        # try common key names
        for k in ['filters', 'SRF', 'srfs']:
            if k in data:
                return np.array(data[k])
        # fallback to first array
        return np.array(data[keys[0]])
    else:
        mat = sio.loadmat(filters_path)
        for k in ['filters', 'SRF', 'srfs']:
            if k in mat:
                return np.array(mat[k])
        # fallback
        for k, v in mat.items():
            try:
                arr = np.array(v)
                if arr.ndim == 2:
                    return arr
            except Exception:
                continue
        raise KeyError('Cannot find filters in ' + filters_path)


def cube_to_rgb(cube, filters):
    # cube: H x W x B or B x H x W
    arr = np.array(cube)
    if arr.ndim != 3:
        raise ValueError('cube must be 3D')
    # ensure H x W x B
    if arr.shape[0] <= 50 and arr.shape[2] > 50:
        # likely B x H x W
        arr = np.transpose(arr, (1, 2, 0))
    H, W, B = arr.shape
    # filters expected shape (B, 3) or (3, B)
    if filters.shape[0] == B and (filters.shape[1] == 3 or filters.shape[1] == 1):
        filt = filters
    elif filters.shape[1] == B and (filters.shape[0] == 3 or filters.shape[0] == 1):
        filt = filters.T
    else:
        # try to reshape
        filt = filters.reshape((B, -1))
        if filt.shape[1] < 3:
            raise ValueError('filters does not look like (B,3)')
    # perform per-pixel multiplication
    rgb = arr.reshape(-1, B).dot(filt)
    rgb = rgb.reshape(H, W, filt.shape[1])
    # normalize to 0-255
    mn = rgb.min()
    mx = rgb.max()
    if mx - mn > 0:
        rgb = (rgb - mn) / (mx - mn)
    rgb = (rgb * 255).astype(np.uint8)
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', type=str, required=True, help='Folder containing .mat hyperspectral files')
    parser.add_argument('--out_root', type=str, default='./data/ICVL', help='Output dataset root')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Fraction to use for validation')
    parser.add_argument('--filters', type=str, default='./data/SRF/cie_1964_w_gain.npz', help='Path to SRF filters (.npz or .mat)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    make_dirs(args.out_root)
    mat_files = sorted([p for p in glob.glob(os.path.join(args.raw_dir, '*.mat'))])
    random.seed(args.seed)
    random.shuffle(mat_files)

    nval = max(1, int(len(mat_files) * args.val_ratio))
    val_files = set(mat_files[:nval])

    filters = load_filters(args.filters)

    for p in mat_files:
        # load .mat using hdf5_loader (hdf5storage, h5py or scipy fallback)
        try:
            mat = hdf5_loader(p)
        except Exception as e:
            print(f"Warning: failed to load {p}: {e}. Skipping.")
            continue
        cube = extract_cube(mat)
        # normalize cube to [0,1]
        cube = cube.astype(np.float32)
        mx = cube.max()
        if mx > 0:
            cube = cube / mx
        base = os.path.basename(p)
        name = os.path.splitext(base)[0]
        if p in val_files:
            mat_out_dir = os.path.join(args.out_root, 'val_mat')
            rgb_out_dir = os.path.join(args.out_root, 'val_rgb')
        else:
            mat_out_dir = os.path.join(args.out_root, 'train_mat')
            rgb_out_dir = os.path.join(args.out_root, 'train_rgb')
        out_mat_path = os.path.join(mat_out_dir, name + '.mat')
        # save cube under key 'ref' to be compatible with preprocessing scripts
        try:
            # prefer hdf5storage.savemat when available
            if has_hdf5:
                hdf5storage.savemat(out_mat_path, {'ref': cube}, format='7.3', store_python_metadata=True)
            else:
                # scipy.io.savemat cannot write v7.3; it will write v7.2 or earlier but is often sufficient
                sio.savemat(out_mat_path, {'ref': cube})
        except Exception as e:
            print(f'Warning: failed to save mat for {p}: {e}')
        # generate rgb
        try:
            rgb = cube_to_rgb(cube, filters)
            out_rgb_path = os.path.join(rgb_out_dir, name + '.png')
            # BGR for cv2
            cv2.imwrite(out_rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print(f'Warning: failed to build RGB for {p}: {e}')
            # continue; RGB not critical for downstream .npz creation if only HSI is needed
            pass

    print('Prepared dataset under', os.path.abspath(args.out_root))


if __name__ == '__main__':
    main()
