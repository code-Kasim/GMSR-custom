#!/usr/bin/env python3
"""Export learned DASC calibration (scale, bias) from a checkpoint to a .npz file.

Usage: python scripts/export_calibration.py [checkpoint_path] [out_npz]
If checkpoint_path omitted, defaults to results/GMSR/finetune_hyperleaf_scale_only_30/net_30epoch.pth
"""
import sys
import os
import torch
import numpy as np


def find_scale_bias_from_state_dict(state_dict):
    # Try common key names (with or without module. prefix)
    keys = list(state_dict.keys())
    scale_key = None
    bias_key = None
    for k in keys:
        lname = k.lower()
        if lname.endswith('.scale') or lname == 'scale':
            scale_key = k
        if lname.endswith('.bias') or lname == 'bias':
            bias_key = k
    # If we found them, return tensors
    sc = state_dict.get(scale_key, None) if scale_key else None
    bs = state_dict.get(bias_key, None) if bias_key else None
    return sc, bs, scale_key, bias_key


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'results/GMSR/finetune_hyperleaf_scale_only_30/net_30epoch.pth'
    outnpz = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(ckpt), 'calibration.npz')
    if not os.path.isfile(ckpt):
        print('Checkpoint not found:', ckpt)
        sys.exit(2)
    print('Loading checkpoint', ckpt)
    data = torch.load(ckpt, map_location='cpu')
    if isinstance(data, dict) and 'state_dict' in data:
        sd = data['state_dict']
    else:
        sd = data

    sc, bs, sk, bk = find_scale_bias_from_state_dict(sd)
    if sc is None or bs is None:
        print('Could not find scale/bias in checkpoint state_dict keys. Keys sample:')
        for k in list(sd.keys())[:50]:
            print(' ', k)
        # Try to be smart: look for any 1D tensors of length 31
        cand_sc = None
        cand_bs = None
        for k, v in sd.items():
            if hasattr(v, 'shape') and len(v.shape) == 1 and v.shape[0] in (31,):
                if cand_sc is None:
                    cand_sc = (k, v)
                elif cand_bs is None:
                    cand_bs = (k, v)
        if cand_sc and cand_bs:
            print('Using heuristic picks:', cand_sc[0], cand_bs[0])
            sc = cand_sc[1]
            bs = cand_bs[1]
        else:
            print('No suitable calibration vectors found in checkpoint. Aborting.')
            sys.exit(3)

    sc_arr = sc.cpu().numpy() if hasattr(sc, 'cpu') else np.array(sc)
    bs_arr = bs.cpu().numpy() if hasattr(bs, 'cpu') else np.array(bs)
    np.savez(outnpz, scale=sc_arr, bias=bs_arr)
    print('Wrote calibration to', outnpz)
    print('scale.shape=', sc_arr.shape, 'bias.shape=', bs_arr.shape)


if __name__ == '__main__':
    main()
