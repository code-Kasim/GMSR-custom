import random
import h5py
import numpy as np
import torch
import torch.utils.data as udata
import glob
import os
import cv2


class HyperDatasetValid(udata.Dataset):
    def __init__(self, mode='valid'):
        if mode != 'valid':
            raise Exception("Invalid mode!", mode)
        # Try environment var, otherwise fall back to repo-local data/CAVE/val_npz for compatibility
        root = os.environ.get('HYPER_DATA_ROOT', None)
        if root is None:
            data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'CAVE', 'val_npz')
            data_path = os.path.abspath(data_path)
        else:
            data_path = os.path.join(root, 'val_npz')
        data_names = glob.glob(os.path.join(data_path, '*.npz'))
        self.keys = data_names
        self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        # mat = h5py.File(self.keys[index], 'r')
        # hyper = np.float32(np.array(mat['rad']))
        # hyper = np.transpose(hyper, [2, 1, 0])
        # hyper = torch.Tensor(hyper)
        # rgb = np.float32(np.array(mat['rgb']))
        #
        # rgb = np.transpose(rgb, [2, 1, 0])
        # rgb = torch.Tensor(rgb)
        # mat.close()
        # return rgb, hyper
        loaded_data = np.load(self.keys[index])
        try:
            hyper, rgb = loaded_data['rad'], loaded_data['rgb']
        except:
            import random
            index = random.randint(0, len(self.keys)-1)
            loaded_data = np.load(self.keys[index])
            hyper, rgb = loaded_data['rad'], loaded_data['rgb']
        # Ensure spectral dimension matches model expectation (31 bands). If not, resample spectral axis.
        try:
            TARGET_BANDS = 31
            if isinstance(hyper, np.ndarray) and hyper.ndim == 3 and hyper.shape[0] != TARGET_BANDS:
                # hyper is C x H x W -> reshape to H x W x C for interpolation
                C, H, W = hyper.shape
                flat = hyper.reshape(C, -1).transpose(1, 0)  # (H*W, C)
                x = np.linspace(0.0, 1.0, C)
                xp = np.linspace(0.0, 1.0, TARGET_BANDS)
                new_flat = np.empty((flat.shape[0], TARGET_BANDS), dtype=np.float32)
                for i in range(flat.shape[0]):
                    new_flat[i, :] = np.interp(xp, x, flat[i, :])
                new = new_flat.reshape(H, W, TARGET_BANDS)
                hyper = np.transpose(new, (2, 0, 1)).astype(np.float32)
        except Exception:
            # if anything fails, fall back to raw hyper
            pass
        # hyper = loaded_data['rad']
        # hyper = np.transpose(hyper, [2, 1, 0])
        hyper = torch.Tensor(hyper)
        rgb = torch.Tensor(rgb)
        return rgb, hyper


class HyperDatasetTrain1(udata.Dataset):
    def __init__(self, mode='train'):
        if mode != 'train':
            raise Exception("Invalid mode!", mode)
        # Try environment var, otherwise fall back to repo-local data/CAVE/train_npz for compatibility
        root = os.environ.get('HYPER_DATA_ROOT', None)
        if root is None:
            data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'CAVE', 'train_npz')
            data_path = os.path.abspath(data_path)
        else:
            data_path = os.path.join(root, 'train_npz')
        data_names = glob.glob(os.path.join(data_path, '*.npz'))

        self.keys = data_names
        random.shuffle(self.keys)
        # self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):

        loaded_data = np.load(self.keys[index])
        try:
            hyper, rgb = loaded_data['rad'], loaded_data['rgb']
        except:
            import random
            index = random.randint(0, len(self.keys)-1)
            loaded_data = np.load(self.keys[index])
            hyper, rgb = loaded_data['rad'], loaded_data['rgb']
        # Ensure spectral dimension matches model expectation (31 bands). If not, resample spectral axis.
        try:
            TARGET_BANDS = 31
            if isinstance(hyper, np.ndarray) and hyper.ndim == 3 and hyper.shape[0] != TARGET_BANDS:
                C, H, W = hyper.shape
                flat = hyper.reshape(C, -1).transpose(1, 0)  # (H*W, C)
                x = np.linspace(0.0, 1.0, C)
                xp = np.linspace(0.0, 1.0, TARGET_BANDS)
                new_flat = np.empty((flat.shape[0], TARGET_BANDS), dtype=np.float32)
                for i in range(flat.shape[0]):
                    new_flat[i, :] = np.interp(xp, x, flat[i, :])
                new = new_flat.reshape(H, W, TARGET_BANDS)
                hyper = np.transpose(new, (2, 0, 1)).astype(np.float32)
        except Exception:
            pass

        hyper = torch.Tensor(hyper)
        rgb = torch.Tensor(rgb)
        return rgb, hyper

        # #mat = h5py.File(self.keys[index], 'r')
        # hyper = np.float32(np.array(mat['rad']))
        # hyper = np.transpose(hyper, [2, 1, 0])
        # hyper = torch.Tensor(hyper)
        # rgb = np.float32(np.array(mat['rgb']))
        # rgb = np.transpose(rgb, [2, 1, 0])
        # rgb = torch.Tensor(rgb)
        # mat.close()
        # return rgb, hyper


