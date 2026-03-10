"""Smoke test for Dataset-Adaptive Spectral Calibration (DASC).
Runs a single forward/backward and reports which parameters receive gradients when freezing all params except scale/bias.
"""
import os
import sys
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import torch
from architecture.GMSR import GMSR

model = GMSR(decoder=True)
# Authoritative freeze: freeze everything, then unfreeze only model.scale and model.bias
for p in model.parameters():
    p.requires_grad = False
try:
    model.scale.requires_grad = True
    model.bias.requires_grad = True
except Exception:
    # fallback: unfreeze params that exactly end with '.scale' or '.bias'
    for name, p in model.named_parameters():
        if name.endswith('.scale') or name.endswith('.bias') or name == 'scale' or name == 'bias':
            p.requires_grad = True

print('Trainable parameters (requires_grad=True):')
for name, p in model.named_parameters():
    if p.requires_grad:
        print('  ', name, p.shape)

opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3)

inp = torch.randn(2, 3, 64, 64)
tgt = torch.randn(2, 31, 64, 64)

# Move to GPU if available (some submodules require CUDA kernels)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
inp = inp.to(device)
tgt = tgt.to(device)

model.train()
out = model(inp)
loss = torch.nn.functional.l1_loss(out, tgt)
opt.zero_grad()
loss.backward()
opt.step()

print('\nParameters that have non-None grads after one backward:')
for name, p in model.named_parameters():
    if p.grad is not None:
        print('  ', name, ' grad_norm=', float(p.grad.norm().item()))

scale_bias_grads = [name for name, p in model.named_parameters() if (('scale' in name or 'bias' in name) and p.grad is not None)]
other_grads = [name for name, p in model.named_parameters() if (not ('scale' in name or 'bias' in name) and p.grad is not None)]
print('\nscale/bias grads:', scale_bias_grads)
print('other grads (should be empty):', other_grads)

# Exit code 0
