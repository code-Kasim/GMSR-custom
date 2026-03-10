import numpy as np, glob
files=sorted(glob.glob('results/GMSR/hyperleaf_calib_data/train_npz/*.npz'))
print('Found', len(files))
for f in files[:10]:
    d = np.load(f)
    rad = d['rad']
    rgb = d['rgb']
    print(f, 'rad.shape', rad.shape, 'rgb.shape', rgb.shape, 'rad.dtype', rad.dtype)
