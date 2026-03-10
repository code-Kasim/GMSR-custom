import numpy as np, glob
files=sorted(glob.glob('results/GMSR/HyperLeaf_norm_mat/*.npy'))
print('found', len(files))
for f in files[:10]:
    a=np.load(f)
    print(f, a.dtype, a.shape, float(np.nanmin(a)), float(np.nanmax(a)))
