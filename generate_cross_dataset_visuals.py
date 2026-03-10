#!/usr/bin/env python3
"""
Generate cross-dataset predictions and visualizations.
Run models on different datasets to show generalization.
"""
import torch
import numpy as np
import cv2
from pathlib import Path
from architecture.GMSR import GMSR
from utilsfold.utils import reconstruction_patch_image_gpu
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import h5py


def load_model(checkpoint_path, device='cuda'):
    """Load GMSR model from checkpoint"""
    model = GMSR().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Load with strict=False to handle DASC parameters
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def load_hsi_from_mat(mat_path):
    """Load HSI from .mat file"""
    try:
        with h5py.File(str(mat_path), 'r') as f:
            # Try common keys
            for key in ['cube', 'data', 'hsi', 'rad']:
                if key in f:
                    hsi = np.array(f[key])
                    if hsi.ndim == 3 and hsi.shape[0] == 31:
                        hsi = np.transpose(hsi, (2, 1, 0))
                    return hsi
    except:
        pass
    return None


def compute_metrics(pred, gt):
    """Compute PSNR, MRAE, SAM"""
    mse = np.mean((pred - gt) ** 2)
    psnr = 10 * np.log10(1.0 / (mse + 1e-10))
    
    mrae = np.mean(np.abs(pred - gt) / (gt + 1e-8))
    
    pred_norm = pred / (np.linalg.norm(pred, axis=2, keepdims=True) + 1e-8)
    gt_norm = gt / (np.linalg.norm(gt, axis=2, keepdims=True) + 1e-8)
    dot_product = np.sum(pred_norm * gt_norm, axis=2)
    dot_product = np.clip(dot_product, -1, 1)
    sam = np.mean(np.arccos(dot_product)) * 180 / np.pi
    
    return psnr, mrae, sam


def hsi_to_rgb(hsi, bands=[15, 10, 5]):
    """Convert HSI to RGB"""
    rgb = hsi[:, :, bands]
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    return np.clip(rgb, 0, 1)


def create_visualization(samples, title, output_path):
    """Create comparison figure"""
    n_samples = len(samples)
    fig = plt.figure(figsize=(18, 4.5*n_samples))
    
    for idx, sample in enumerate(samples):
        gs = GridSpec(1, 4, figure=fig,
                     left=0.05, right=0.95,
                     top=0.95 - idx*1.0/n_samples,
                     bottom=0.95 - (idx+1)*1.0/n_samples + 0.02,
                     hspace=0.05, wspace=0.1)
        
        # RGB Input
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(sample['rgb'])
        ax1.set_title(f"RGB Input\n{sample['name']}", fontsize=11, fontweight='bold')
        ax1.axis('off')
        
        # Ground Truth
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(sample['gt_rgb'])
        ax2.set_title('Ground Truth', fontsize=11, fontweight='bold')
        ax2.axis('off')
        
        # Prediction
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(sample['pred_rgb'])
        metrics_text = f"PSNR: {sample['psnr']:.2f} dB\nMRAE: {sample['mrae']:.4f}\nSAM: {sample['sam']:.2f}°"
        ax3.set_title(f"Prediction\n{metrics_text}", fontsize=11, fontweight='bold')
        ax3.axis('off')
        
        # Error Map
        ax4 = fig.add_subplot(gs[0, 3])
        error = np.abs(sample['gt'] - sample['pred']).mean(axis=2)
        im = ax4.imshow(error, cmap='hot', vmin=0, vmax=error.max())
        ax4.set_title('Mean Absolute Error', fontsize=11, fontweight='bold')
        ax4.axis('off')
        plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_path}")


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base_dir = Path("/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/GMSR")
    results_dir = base_dir / "results" / "GMSR"
    output_dir = results_dir / "cross_dataset_visual"
    output_dir.mkdir(exist_ok=True)
    
    # Find test files
    arad_val_dir = base_dir / "data/ARAD_1K/val_npz"
    harvard_gt_dir = results_dir / "Harvard_gt_fixed"
    
    # Models to test
    models = [
        {
            'name': 'ARAD-trained (32.32 dB)',
            'checkpoint': results_dir / "net_100epoch.pth",
            'short_name': 'arad'
        },
        {
            'name': 'Harvard-finetuned (36.84 dB)',
            'checkpoint': results_dir / "finetune_harvard_net100/net_120epoch.pth",
            'short_name': 'harvard'
        },
        {
            'name': 'HyperLeaf Case C (32.50 dB, SAM 5.11°)',
            'checkpoint': base_dir / "results/GMSR_caseC/net_best_mrae.pth",
            'short_name': 'caseC'
        },
    ]
    
    # Test datasets
    datasets = [
        {'name': 'ARAD', 'data_dir': arad_val_dir, 'type': 'npz', 'max_samples': 5},
        {'name': 'Harvard', 'data_dir': harvard_gt_dir, 'type': 'npy', 'max_samples': 5},
    ]
    
    for model_info in models:
        if not model_info['checkpoint'].exists():
            print(f"⚠ Checkpoint not found: {model_info['checkpoint']}")
            continue
        
        print(f"\n{'='*70}")
        print(f"Loading model: {model_info['name']}")
        print(f"{'='*70}")
        model = load_model(model_info['checkpoint'], device)
        
        for dataset in datasets:
            print(f"\n Testing on: {dataset['name']}")
            print(f"  Data directory: {dataset['data_dir']}")
            
            if dataset['type'] == 'npz':
                # Load from ARAD .npz files
                data_files = sorted(dataset['data_dir'].glob("*.npz"))[:dataset['max_samples']]
                
                if len(data_files) == 0:
                    print(f"  ⚠ No files found")
                    continue
                
                samples = []
                
                for data_file in data_files:
                    data = np.load(data_file)
                    gt = data['rad'].transpose(1, 2, 0)  # Convert from (31, H, W) to (H, W, 31)
                    rgb_input = data['rgb'].transpose(1, 2, 0)  # Convert from (3, H, W) to (H, W, 3)
                    
                    # Create RGB input for model
                    rgb_np = np.expand_dims(data['rgb'], 0)  # (1, 3, H, W)
                    
                    # Run inference
                    with torch.no_grad():
                        _, pred = reconstruction_patch_image_gpu(rgb_np, model, 128, 64)
                    
                    # Compute metrics
                    psnr, mrae, sam = compute_metrics(pred, gt)
                    
                    samples.append({
                        'name': data_file.stem,
                        'rgb': rgb_input,
                        'gt': gt,
                        'gt_rgb': hsi_to_rgb(gt),
                        'pred': pred,
                        'pred_rgb': hsi_to_rgb(pred),
                        'psnr': psnr,
                        'mrae': mrae,
                        'sam': sam
                    })
                    
                    print(f"    ✓ {data_file.stem}: PSNR={psnr:.2f} dB, MRAE={mrae:.4f}, SAM={sam:.2f}°")
            
            else:
                # Load from GT .npy files
                gt_files = sorted(dataset['data_dir'].glob("*_gt.npy"))[:dataset['max_samples']]
                
                if len(gt_files) == 0:
                    print(f"  ⚠ No files found")
                    continue
                
                samples = []
                
                for gt_file in gt_files:
                    base_name = gt_file.stem.replace('_gt', '')
                    gt = np.load(gt_file)
                    
                    # Create RGB input
                    rgb = hsi_to_rgb(gt)
                    rgb_np = np.expand_dims(rgb.transpose(2, 0, 1), 0)  # Convert to (1, 3, H, W)
                    
                    # Run inference
                    with torch.no_grad():
                        _, pred = reconstruction_patch_image_gpu(rgb_np, model, 128, 64)
                    
                    # Ensure matching dimensions
                    if pred.shape != gt.shape:
                        print(f"    ⚠ Shape mismatch {base_name}: {pred.shape} vs {gt.shape}")
                        continue
                    
                    # Compute metrics
                    psnr, mrae, sam = compute_metrics(pred, gt)
                    
                    samples.append({
                        'name': base_name,
                        'rgb': rgb,
                        'gt': gt,
                        'gt_rgb': hsi_to_rgb(gt),
                        'pred': pred,
                        'pred_rgb': hsi_to_rgb(pred),
                        'psnr': psnr,
                        'mrae': mrae,
                        'sam': sam
                    })
                    
                    print(f"    ✓ {base_name}: PSNR={psnr:.2f} dB, MRAE={mrae:.4f}, SAM={sam:.2f}°")
            
            if len(samples) > 0:
                # Create visualization
                title = f"{model_info['name']} tested on {dataset['name']}"
                output_file = output_dir / f"{model_info['short_name']}_on_{dataset['name'].lower()}.png"
                create_visualization(samples, title, output_file)
                
                # Print average metrics
                avg_psnr = np.mean([s['psnr'] for s in samples])
                avg_mrae = np.mean([s['mrae'] for s in samples])
                avg_sam = np.mean([s['sam'] for s in samples])
                
                print(f"\n  📊 Average ({len(samples)} samples):")
                print(f"     PSNR: {avg_psnr:.2f} dB")
                print(f"     MRAE: {avg_mrae:.4f}")
                print(f"     SAM: {avg_sam:.2f}°")
    
    print(f"\n{'='*70}")
    print(f"✅ All visualizations saved to:")
    print(f"   {output_dir}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
