#!/usr/bin/env python3
"""Run a forward pass of GMSR on validation items and check for NaN/Inf in outputs.
"""
import os
import torch
from dataset2 import HyperDatasetValid
from architecture.GMSR import GMSR
import numpy as np

def main():
    root = os.environ.get('HYPER_DATA_ROOT', None)
    print('HYPER_DATA_ROOT=', root)
    d = HyperDatasetValid(mode='valid')
    print('Dataset len', len(d))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device', device)
    model = GMSR(decoder=True).to(device)
    model.eval()
    bad = []
    for i in range(len(d)):
        rgb, hyper = d[i]
        inp = rgb.unsqueeze(0).to(device)
        try:
            with torch.no_grad():
                out = model(inp)
        except Exception as e:
            bad.append((i, 'forward_exc', str(e)))
            print('Item', i, 'forward exception', e)
            continue
        out_np = out.cpu().numpy()
        has_nan = np.isnan(out_np).any()
        has_inf = np.isinf(out_np).any()
        print('Item', i, 'out shape', out.shape, 'has_nan=', has_nan, 'has_inf=', has_inf, 'min=', out_np.min(), 'max=', out_np.max())
        if has_nan or has_inf:
            bad.append((i, 'nan_or_inf'))

    print('Bad count', len(bad))
    for b in bad:
        print(b)

if __name__ == '__main__':
    main()
