#!/usr/bin/env python3
"""
Generate cross-dataset visualization comparisons.
Shows how different models perform on different datasets.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import glob
from pathlib import Path
import scipy.io as sio
import cv2
import h5py

# Metrics computation
def compute_metrics(pred, gt):
    """Compute PSNR, MRAE, SAM"""
    # PSNR
    mse = np.mean((pred - gt) ** 2)
    if mse == 0:
        psnr = 100
    else:
        psnr = 10 * np.log10(1.0 / mse)
    
    # MRAE
    mrae = np.mean(np.abs(pred - gt) / (gt + 1e-8))
    
    # SAM
    pred_norm = pred / (np.linalg.norm(pred, axis=2, keepdims=True) + 1e-8)
    gt_norm = gt / (np.linalg.norm(gt, axis=2, keepdims=True) + 1e-8)
    dot_product = np.sum(pred_norm * gt_norm, axis=2)
    dot_product = np.clip(dot_product, -1, 1)
    sam = np.mean(np.arccos(dot_product)) * 180 / np.pi
    
    return psnr, mrae, sam


def hsi_to_rgb(hsi, bands=[15, 10, 5]):
    """Convert HSI to RGB using specific bands"""
    rgb = hsi[:, :, bands]
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    return np.clip(rgb, 0, 1)


def create_comparison_figure(samples, output_path):
    """Create a grid figure comparing multiple samples"""
    n_samples = len(samples)
    fig = plt.figure(figsize=(18, 4.5*n_samples))
    
    for idx, sample in enumerate(samples):
        # Create 4 subplots: RGB input, GT, Prediction, Error map
        gs = GridSpec(1, 4, figure=fig, 
                     left=0.05, right=0.95, 
                     top=0.95 - idx*1.0/n_samples, 
                     bottom=0.95 - (idx+1)*1.0/n_samples + 0.02,
                     hspace=0.05, wspace=0.1)
        
        # RGB Input
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(sample['rgb'])
        ax1.set_title(f"RGB Input\n{sample['name']}", fontsize=10, fontweight='bold')
        ax1.axis('off')
        
        # Ground Truth
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(sample['gt_rgb'])
        ax2.set_title('Ground Truth', fontsize=10, fontweight='bold')
        ax2.axis('off')
        
        # Prediction
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(sample['pred_rgb'])
        metrics_text = f"PSNR: {sample['psnr']:.2f} dB\nMRAE: {sample['mrae']:.4f}\nSAM: {sample['sam']:.2f}°"
        ax3.set_title(f"Prediction\n{metrics_text}", fontsize=10, fontweight='bold')
        ax3.axis('off')
        
        # Error Map
        ax4 = fig.add_subplot(gs[0, 3])
        error = np.abs(sample['gt'] - sample['pred']).mean(axis=2)
        im = ax4.imshow(error, cmap='hot', vmin=0, vmax=error.max())
        ax4.set_title('Mean Absolute Error', fontsize=10, fontweight='bold')
        ax4.axis('off')
        plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_path}")


def main():
    base_dir = Path("/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/GMSR/results/GMSR")
    output_dir = base_dir / "cross_dataset_comparisons"
    output_dir.mkdir(exist_ok=True)
    
    # Define scenarios
    scenarios = [
        {
            'name': 'ARAD_Model_on_HyperLeaf',
            'model_desc': 'ARAD-trained (Epoch 100)',
            'gt_dir': base_dir / "HyperLeaf_gt_fixed",
            'pred_dir': base_dir / "HyperLeaf_net100_sample_outputs",
            'output_file': output_dir / "01_arad_on_hyperleaf.png"
        },
        {
            'name': 'Harvard_Model_on_HyperLeaf',
            'model_desc': 'Harvard-finetuned (36.84 dB)',
            'gt_dir': base_dir / "HyperLeaf_gt_fixed",
            'pred_dir': base_dir / "HyperLeaf_net119_outputs",
            'output_file': output_dir / "02_harvard_on_hyperleaf.png"
        },
        {
            'name': 'ARAD_Model_on_Harvard',
            'model_desc': 'ARAD-trained (Epoch 100)',
            'gt_dir': base_dir / "Harvard_gt_fixed",
            'pred_dir': base_dir / "Harvard_net100_sample_outputs",
            'output_file': output_dir / "03_arad_on_harvard.png"
        },
        {
            'name': 'Harvard_Model_on_Harvard',
            'model_desc': 'Harvard-finetuned (36.84 dB)',
            'gt_dir': base_dir / "Harvard_gt_fixed",
            'pred_dir': base_dir / "Harvard_net119_outputs",
            'output_file': output_dir / "04_harvard_on_harvard.png"
        },
    ]
    
    for scenario in scenarios:
        print(f"\n{'='*60}")
        print(f"Processing: {scenario['name']}")
        print(f"Model: {scenario['model_desc']}")
        print(f"{'='*60}")
        
        gt_dir = scenario['gt_dir']
        pred_dir = scenario['pred_dir']
        
        if not gt_dir.exists() or not pred_dir.exists():
            print(f"⚠ Skipping - directories not found:")
            print(f"  GT: {gt_dir.exists()} - {gt_dir}")
            print(f"  Pred: {pred_dir.exists()} - {pred_dir}")
            continue
        
        # Find matching files
        gt_files = sorted(gt_dir.glob("*_gt.npy"))[:5]  # Take first 5
        
        if len(gt_files) == 0:
            print(f"⚠ No GT files found in {gt_dir}")
            continue
        
        samples = []
        for gt_file in gt_files:
            # Get base name
            base_name = gt_file.stem.replace('_gt', '')
            
            # Try different file formats for predictions
            pred_file = pred_dir / f"{base_name}.mat"
            if not pred_file.exists():
                pred_file = pred_dir / f"{base_name}_pred.npy"
            if not pred_file.exists():
                pred_file = pred_dir / f"{base_name}.npy"
            
            if not pred_file.exists():
                print(f"⚠ Prediction not found: {base_name}")
                continue
            
            # Load data
            gt = np.load(gt_file)
            
            # Load prediction (handle .mat or .npy)
            if pred_file.suffix == '.mat':
                try:
                    # Try scipy first
                    mat_data = sio.loadmat(str(pred_file))
                    # Try common keys
                    for key in ['cube', 'data', 'hsi', 'hyperspectral']:
                        if key in mat_data:
                            pred = mat_data[key]
                            break
                    else:
                        # Get first non-metadata key
                        pred = mat_data[[k for k in mat_data.keys() if not k.startswith('__')][0]]
                except NotImplementedError:
                    # Try h5py for v7.3 files
                    with h5py.File(str(pred_file), 'r') as f:
                        # Try common keys
                        for key in ['cube', 'data', 'hsi', 'hyperspectral']:
                            if key in f:
                                pred = np.array(f[key])
                                break
                        else:
                            # Get first key
                            pred = np.array(f[list(f.keys())[0]])
                        # h5py transposes, so fix it
                        if pred.ndim == 3 and pred.shape[0] == 31:
                            pred = np.transpose(pred, (2, 1, 0))
            else:
                pred = np.load(pred_file)
            
            # Ensure same shape
            if gt.shape != pred.shape:
                print(f"⚠ Shape mismatch for {base_name}: GT {gt.shape} vs Pred {pred.shape}")
                continue
            
            # Compute metrics
            psnr, mrae, sam = compute_metrics(pred, gt)
            
            # Load RGB input if available
            rgb_input_file = pred_dir / f"{base_name}_input.png"
            if rgb_input_file.exists():
                rgb_input = cv2.imread(str(rgb_input_file))
                rgb_input = cv2.cvtColor(rgb_input, cv2.COLOR_BGR2RGB) / 255.0
            else:
                rgb_input = hsi_to_rgb(gt)
            
            # Convert to RGB for visualization
            gt_rgb = hsi_to_rgb(gt)
            pred_rgb = hsi_to_rgb(pred)
            
            # Convert to RGB for visualization
            gt_rgb = hsi_to_rgb(gt)
            pred_rgb = hsi_to_rgb(pred)
            
            # Use GT RGB as input RGB (since we don't have separate RGB inputs saved)
            rgb_input = gt_rgb
            
            samples.append({
                'name': base_name,
                'rgb': rgb_input,
                'gt': gt,
                'gt_rgb': gt_rgb,
                'pred': pred,
                'pred_rgb': pred_rgb,
                'psnr': psnr,
                'mrae': mrae,
                'sam': sam
            })
            
            print(f"  ✓ {base_name}: PSNR={psnr:.2f} dB, MRAE={mrae:.4f}, SAM={sam:.2f}°")
        
        if len(samples) == 0:
            print(f"⚠ No valid samples found for {scenario['name']}")
            continue
        
        # Create visualization
        create_comparison_figure(samples, scenario['output_file'])
        
        # Compute average metrics
        avg_psnr = np.mean([s['psnr'] for s in samples])
        avg_mrae = np.mean([s['mrae'] for s in samples])
        avg_sam = np.mean([s['sam'] for s in samples])
        
        print(f"\n📊 Average Metrics ({len(samples)} samples):")
        print(f"  PSNR: {avg_psnr:.2f} dB")
        print(f"  MRAE: {avg_mrae:.4f}")
        print(f"  SAM: {avg_sam:.2f}°")
    
    print(f"\n{'='*60}")
    print(f"✅ All visualizations saved to:")
    print(f"   {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
