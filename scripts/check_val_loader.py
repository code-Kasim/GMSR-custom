#!/usr/bin/env python3
"""Instantiate HyperDatasetValid and check returned tensors for NaN/Inf and shape/dtype.
"""
import os
import torch
from dataset2 import HyperDatasetValid

def main():
    # honor HYPER_DATA_ROOT env var if set
    d = HyperDatasetValid(mode='valid')
    print('Dataset length:', len(d))
    bad = []
    for i in range(len(d)):
        try:
            rgb, hyper = d[i]
        except Exception as e:
            bad.append((i, 'load_exc', str(e)))
            print('Item', i, 'load exception', e)
            continue
        # rgb, hyper are torch.Tensor per dataset2
        if not isinstance(hyper, torch.Tensor):
            bad.append((i, 'not_tensor'))
            print('Item', i, 'hyper not tensor', type(hyper))
            continue
        arr = hyper.numpy()
        has_nan = bool(np.isnan(arr).any()) if 'np' in globals() else bool((arr!=arr).any())
        has_inf = bool(np.isinf(arr).any()) if 'np' in globals() else False
        print('Item', i, 'dtype=', hyper.dtype, 'shape=', hyper.shape, 'min=', arr.min(), 'max=', arr.max(), 'mean=', arr.mean(), 'has_nan=', has_nan, 'has_inf=', has_inf)
        if has_nan or has_inf:
            bad.append((i, 'nan_or_inf'))
        if hyper.shape[0] != 31:
            bad.append((i, 'band_mismatch', int(hyper.shape[0])))

    print('Summary bad count:', len(bad))
    for b in bad:
        print(b)

if __name__ == '__main__':
    import numpy as np
    main()
