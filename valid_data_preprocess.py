import os
import os.path
import h5py
from scipy.io import loadmat
import cv2
import glob
import numpy as np
import argparse
try:
    import hdf5storage as hdf5
except Exception:
    # fallback to scipy for environments without hdf5storage
    import scipy.io as hdf5


parser = argparse.ArgumentParser(description="SpectralSR")
parser.add_argument("--data_path", type=str, default='/share/wangxinying/dataset/Harvard/', help="data path")
parser.add_argument("--patch_size", type=int, default=128, help="data patch size")
parser.add_argument("--stride", type=int, default=64, help="data patch stride")
parser.add_argument("--valid_data_path", type=str, default='/share/wangxinying/dataset/Harvard/val_npz/', help="preprocess_data_path")

opt = parser.parse_args()


def main():
    if not os.path.exists(opt.valid_data_path):
        os.makedirs(opt.valid_data_path)

    process_data(patch_size=opt.patch_size, stride=opt.stride, mode='valid')


def normalize(data, max_val, min_val):
    return (data-min_val)/(max_val-min_val)


def Im2Patch(img, win, stride=1):
    k = 0
    endc = img.shape[0]
    endw = img.shape[1]
    endh = img.shape[2]
    patch = img[:, 0:endw-win+0+1:stride, 0:endh-win+0+1:stride]
    TotalPatNum = patch.shape[1] * patch.shape[2]
    Y = np.zeros([endc, win*win,TotalPatNum], np.float32)
    for i in range(win):
        for j in range(win):
            patch = img[:,i:endw-win+i+1:stride,j:endh-win+j+1:stride]
            Y[:,k,:] = np.array(patch[:]).reshape(endc, TotalPatNum)
            k = k + 1
    return Y.reshape([endc, win, win, TotalPatNum])


def process_data(patch_size, stride, mode):
    if mode == 'valid':
        print("\nprocess valid set ...\n")
        patch_num = 1
        filenames_hyper = glob.glob(os.path.join(opt.data_path, 'val_mat', '*.mat'))
        filenames_rgb = glob.glob(os.path.join(opt.data_path, 'val_rgb', '*.png'))
        filenames_hyper.sort()
        filenames_rgb.sort()
        for k in range(len(filenames_hyper)):
            print([filenames_hyper[k], filenames_rgb[k]])
            mat = hdf5.loadmat(filenames_hyper[k])
            # accept common .mat keys used by different datasets
            if 'ref' in mat:
                hyper = np.array(mat['ref'], dtype=np.float32)
            elif 'rad' in mat:
                hyper = np.array(mat['rad'], dtype=np.float32)
            elif 'cube' in mat:
                hyper = np.array(mat['cube'], dtype=np.float32)
            elif 'data' in mat:
                hyper = np.array(mat['data'], dtype=np.float32)
            else:
                found = False
                for kkey, v in mat.items():
                    try:
                        arr = np.array(v)
                        if arr.ndim >= 3:
                            hyper = np.float32(arr)
                            found = True
                            break
                    except Exception:
                        continue
                if not found:
                    raise KeyError(f"Cannot find hyperspectral cube key in {filenames_hyper[k]}. Keys: {list(mat.keys())}")
            # normalize shape: support both (H,W,B) and (B,H,W)
            if hyper.ndim == 3:
                if hyper.shape[0] <= 50:
                    pass
                elif hyper.shape[2] <= 50:
                    hyper = np.transpose(hyper, [2,0,1])
                else:
                    if hyper.shape[2] > hyper.shape[0]:
                        hyper = np.transpose(hyper, [2,0,1])
            hyper = hyper.astype(np.float32)
            hyper = normalize(hyper, max_val=1., min_val=0.)
            # load rgb image
            rgb = cv2.imread(filenames_rgb[k])  # imread -> BGR model
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            rgb = np.transpose(rgb, [2, 0, 1])
            # print(rgb.shape)
            rgb = normalize(np.float32(rgb), max_val=255., min_val=0.)
            # creat patches
            patches_hyper = Im2Patch(hyper, win=patch_size, stride=stride)
            patches_rgb = Im2Patch(rgb, win=patch_size, stride=stride)
            for j in range(patches_hyper.shape[3]):
                print("generate valid sample #%d" % patch_num)
                sub_hyper = patches_hyper[:, :, :, j]
                sub_rgb = patches_rgb[:, :, :, j]

                valid_data_path = os.path.join(opt.valid_data_path, 'valid'+str(patch_num)+'.npz')
                # hdf5.savemat(valid_data_path, {'rad': sub_hyper}, format='7.3')
                # hdf5.savemat(valid_data_path, {'rgb': sub_rgb}, format='7.3')
                np.savez(valid_data_path, rad=sub_hyper, rgb=sub_rgb)
                patch_num += 1

        print("\nvaliding set: # samples %d\n" % (patch_num-1))


if __name__ == '__main__':
    main()

