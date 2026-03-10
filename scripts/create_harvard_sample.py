#!/usr/bin/env python3
import os, random, glob, shutil
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Update this path if your Harvard images are stored elsewhere
SRC = os.path.expanduser('/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/datasets/harvard')
SAMPDIR = os.path.join(ROOT, 'results', 'GMSR', 'Harvard_sample_net100_rgb')

os.makedirs(SAMPDIR, exist_ok=True)
files = [p for p in glob.glob(os.path.join(SRC, '*')) if p.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))]
files = sorted(files)
print('Found', len(files), 'images in', SRC)
if len(files) == 0:
    raise SystemExit('No images found in ' + SRC)
sample_count = min(25, len(files))
selected = random.sample(files, sample_count)
for p in selected:
    bn = os.path.basename(p)
    dst = os.path.join(SAMPDIR, bn)
    try:
        if not os.path.exists(dst):
            os.symlink(p, dst)
    except Exception:
        if not os.path.exists(dst):
            shutil.copy(p, dst)
print('Created sample dir with', len(os.listdir(SAMPDIR)), 'items at', SAMPDIR)
print('\n'.join(sorted(os.listdir(SAMPDIR))))
