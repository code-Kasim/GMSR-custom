import os
os.environ['HYPER_DATA_ROOT']=os.path.join(os.path.dirname(__file__),'..','results','GMSR','hyperleaf_calib_data')
from dataset2 import HyperDatasetTrain1
d=HyperDatasetTrain1(mode='train')
print('len', len(d))
for i in range(10):
    r,g = d[i]
    print(i, 'rgb', r.shape, 'rad', g.shape, 'dtype', g.dtype)
