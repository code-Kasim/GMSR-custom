#!/usr/bin/env python3
"""
📊 COMPREHENSIVE EVALUATION SCRIPT
====================================

Evaluates trained models with ALL metrics:
- PSNR (Peak Signal-to-Noise Ratio)
- RMSE (Root Mean Square Error)
- MRAE (Mean Relative Absolute Error)
- SAM (Spectral Angle Mapper) - CRITICAL for vegetation
- ERGAS (Erreur Relative Globale Adimensionnelle de Synthèse)

Generates publication-ready tables comparing:
✓ Calibrated vs Uncalibrated
✓ Different training stages
✓ Baseline vs Finetuned

USAGE:
------
# Evaluate on HyperLeaf with calibration
python evaluate_comprehensive.py \
    --model_path results/GMSR_caseC/net_50epoch.pth \
    --data_root data/HyperLeaf \
    --output_dir results/GMSR_caseC/evaluation \
    --calibrated

# Evaluate on ARAD validation
python evaluate_comprehensive.py \
    --model_path results/GMSR/net_100epoch.pth \
    --data_root data/ARAD_1K \
    --output_dir results/GMSR/evaluation

# Compare multiple models
python evaluate_comprehensive.py \
    --compare \
    --model_paths results/GMSR/net_100epoch.pth results/GMSR_caseC/net_50epoch.pth \
    --labels "Baseline" "Case-C-Finetuned" \
    --data_root data/HyperLeaf
"""

import torch
import torch.nn as nn
import argparse
import os
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from datetime import datetime
from architecture.GMSR import GMSR
from dataset2 import HyperDatasetValid
from utils import Loss_PSNR, Loss_RMSE, Loss_MRAE, Loss_SAM, Loss_ERGAS, AverageMeter
import matplotlib.pyplot as plt
import seaborn as sns

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_env


def load_model(model_path):
    """Load model from checkpoint"""
    model = GMSR()
    
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Handle DataParallel wrapper
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    model.eval()
    
    if torch.cuda.is_available():
        model = model.cuda()
    
    print("✓ Model loaded successfully")
    return model


def evaluate_model(model, dataloader, calibrated=False):
    """
    Evaluate model on dataset with all metrics
    
    Args:
        model: GMSR model
        dataloader: validation dataloader
        calibrated: whether to report as calibrated (for labeling)
    
    Returns:
        dict: all computed metrics
    """
    # Initialize metrics
    criterion_psnr = Loss_PSNR()
    criterion_rmse = Loss_RMSE()
    criterion_mrae = Loss_MRAE()
    criterion_sam = Loss_SAM()
    criterion_ergas = Loss_ERGAS()
    
    if torch.cuda.is_available():
        criterion_psnr = criterion_psnr.cuda()
        criterion_rmse = criterion_rmse.cuda()
        criterion_mrae = criterion_mrae.cuda()
        criterion_sam = criterion_sam.cuda()
        criterion_ergas = criterion_ergas.cuda()
    
    # Meters for averaging
    psnr_meter = AverageMeter()
    rmse_meter = AverageMeter()
    mrae_meter = AverageMeter()
    sam_meter = AverageMeter()
    ergas_meter = AverageMeter()
    
    # Per-sample metrics for statistics
    psnr_samples = []
    mrae_samples = []
    sam_samples = []
    
    print("\nEvaluating...")
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Processing"):
            if torch.cuda.is_available():
                images = images.cuda()
                labels = labels.cuda()
            
            # Forward pass
            outputs = model(images)
            
            # Compute metrics
            psnr = criterion_psnr(outputs, labels).item()
            rmse = criterion_rmse(outputs, labels).item()
            mrae = criterion_mrae(outputs, labels).item()
            sam = criterion_sam(outputs, labels).item()
            ergas = criterion_ergas(outputs, labels).item()
            
            # Update meters
            psnr_meter.update(psnr)
            rmse_meter.update(rmse)
            mrae_meter.update(mrae)
            sam_meter.update(sam)
            ergas_meter.update(ergas)
            
            # Store per-sample
            psnr_samples.append(psnr)
            mrae_samples.append(mrae)
            sam_samples.append(sam)
    
    # Compute statistics
    results = {
        'calibrated': calibrated,
        'num_samples': len(dataloader),
        'psnr_mean': psnr_meter.avg,
        'psnr_std': np.std(psnr_samples),
        'psnr_min': np.min(psnr_samples),
        'psnr_max': np.max(psnr_samples),
        'rmse_mean': rmse_meter.avg,
        'mrae_mean': mrae_meter.avg,
        'mrae_std': np.std(mrae_samples),
        'mrae_min': np.min(mrae_samples),
        'mrae_max': np.max(mrae_samples),
        'sam_mean': sam_meter.avg,
        'sam_std': np.std(sam_samples),
        'sam_min': np.min(sam_samples),
        'sam_max': np.max(sam_samples),
        'ergas_mean': ergas_meter.avg,
    }
    
    return results


def print_results_table(results_dict):
    """Print publication-ready results table"""
    print('\n' + '=' * 100)
    print('📊 COMPREHENSIVE EVALUATION RESULTS')
    print('=' * 100)
    print(f'{"Model":<30s} {"Calib":<8s} {"PSNR↑":<12s} {"MRAE↓":<12s} {"SAM↓":<12s} {"ERGAS↓":<10s} {"RMSE↓":<10s}')
    print('-' * 100)
    
    for model_name, results in results_dict.items():
        calib_str = '✓' if results['calibrated'] else '✗'
        print(f'{model_name:<30s} {calib_str:<8s} '
              f'{results["psnr_mean"]:>6.2f}±{results["psnr_std"]:<4.2f} '
              f'{results["mrae_mean"]:>6.4f}±{results["mrae_std"]:<5.4f} '
              f'{results["sam_mean"]:>5.2f}°±{results["sam_std"]:<4.2f} '
              f'{results["ergas_mean"]:>8.2f}  '
              f'{results["rmse_mean"]:>8.4f}')
    
    print('=' * 100)
    print('Legend: ↑ higher is better, ↓ lower is better')
    print('        Excellent SAM: <5°, Good SAM: 5-10°')
    print('        Excellent ERGAS: <3, Good ERGAS: 3-5')
    print('=' * 100)


def print_detailed_stats(results):
    """Print detailed statistics for a single model"""
    print('\n' + '=' * 80)
    print('📈 DETAILED STATISTICS')
    print('=' * 80)
    print(f'Samples: {results["num_samples"]}')
    print(f'Calibrated: {"Yes" if results["calibrated"] else "No"}')
    print()
    print(f'PSNR:  {results["psnr_mean"]:.2f} ± {results["psnr_std"]:.2f} dB  '
          f'[{results["psnr_min"]:.2f}, {results["psnr_max"]:.2f}]')
    print(f'MRAE:  {results["mrae_mean"]:.4f} ± {results["mrae_std"]:.4f}  '
          f'[{results["mrae_min"]:.4f}, {results["mrae_max"]:.4f}]')
    print(f'SAM:   {results["sam_mean"]:.2f}° ± {results["sam_std"]:.2f}°  '
          f'[{results["sam_min"]:.2f}°, {results["sam_max"]:.2f}°]')
    print(f'ERGAS: {results["ergas_mean"]:.2f}')
    print(f'RMSE:  {results["rmse_mean"]:.4f}')
    print('=' * 80)


def save_results_json(results_dict, output_path):
    """Save results to JSON file"""
    # Convert numpy types to Python native types
    def convert_types(obj):
        if isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        else:
            return obj
    
    results_dict = convert_types(results_dict)
    results_dict['timestamp'] = datetime.now().isoformat()
    
    with open(output_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print(f'\n✓ Results saved to: {output_path}')


def save_latex_table(results_dict, output_path):
    """Generate LaTeX table for paper"""
    with open(output_path, 'w') as f:
        f.write('\\begin{table}[h]\n')
        f.write('\\centering\n')
        f.write('\\caption{Comprehensive Evaluation Results}\n')
        f.write('\\begin{tabular}{lcccccc}\n')
        f.write('\\hline\n')
        f.write('Model & Calib & PSNR$\\uparrow$ & MRAE$\\downarrow$ & SAM$\\downarrow$ & ERGAS$\\downarrow$ & RMSE$\\downarrow$ \\\\\n')
        f.write('\\hline\n')
        
        for model_name, results in results_dict.items():
            calib = 'Yes' if results['calibrated'] else 'No'
            f.write(f'{model_name} & {calib} & '
                   f'{results["psnr_mean"]:.2f}$\\pm${results["psnr_std"]:.2f} & '
                   f'{results["mrae_mean"]:.4f}$\\pm${results["mrae_std"]:.4f} & '
                   f'{results["sam_mean"]:.2f}$\\pm${results["sam_std"]:.2f} & '
                   f'{results["ergas_mean"]:.2f} & '
                   f'{results["rmse_mean"]:.4f} \\\\\n')
        
        f.write('\\hline\n')
        f.write('\\end{tabular}\n')
        f.write('\\label{tab:evaluation}\n')
        f.write('\\end{table}\n')
    
    print(f'✓ LaTeX table saved to: {output_path}')


def plot_comparison(results_dict, output_dir):
    """Create comparison plots"""
    if len(results_dict) < 2:
        return
    
    metrics = ['psnr_mean', 'mrae_mean', 'sam_mean', 'ergas_mean']
    metric_names = ['PSNR (dB)↑', 'MRAE↓', 'SAM (°)↓', 'ERGAS↓']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx]
        
        models = list(results_dict.keys())
        values = [results_dict[m][metric] for m in models]
        
        bars = ax.bar(range(len(models)), values, color=['#2ecc71', '#3498db', '#e74c3c'][:len(models)])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'comparison_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'✓ Comparison plot saved to: {output_path}')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Comprehensive Model Evaluation")
    parser.add_argument("--model_path", type=str, help="path to model checkpoint")
    parser.add_argument("--model_paths", nargs='+', help="paths to multiple models for comparison")
    parser.add_argument("--labels", nargs='+', help="labels for each model (for comparison mode)")
    parser.add_argument("--data_root", type=str, required=True, help="dataset root path")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="output directory")
    parser.add_argument("--calibrated", action='store_true', help="mark results as calibrated")
    parser.add_argument("--compare", action='store_true', help="comparison mode")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size for evaluation")
    opt = parser.parse_args()
    
    # Create output directory
    os.makedirs(opt.output_dir, exist_ok=True)
    
    # Set data root
    os.environ['HYPER_DATA_ROOT'] = opt.data_root
    
    # Load dataset
    print(f"\n📂 Loading dataset from: {opt.data_root}")
    val_data = HyperDatasetValid(mode='valid')
    print(f"   Validation samples: {len(val_data)}")
    val_loader = DataLoader(val_data, batch_size=opt.batch_size, shuffle=False, num_workers=2)
    
    results_dict = {}
    
    if opt.compare:
        # Comparison mode: evaluate multiple models
        if not opt.model_paths:
            raise ValueError("--model_paths required for comparison mode")
        
        labels = opt.labels if opt.labels else [f"Model-{i+1}" for i in range(len(opt.model_paths))]
        
        for model_path, label in zip(opt.model_paths, labels):
            print(f'\n{"=" * 80}')
            print(f'Evaluating: {label}')
            print(f'{"=" * 80}')
            
            model = load_model(model_path)
            results = evaluate_model(model, val_loader, calibrated=opt.calibrated)
            results_dict[label] = results
        
        # Print comparison table
        print_results_table(results_dict)
        
        # Save results
        json_path = os.path.join(opt.output_dir, 'comparison_results.json')
        save_results_json(results_dict, json_path)
        
        latex_path = os.path.join(opt.output_dir, 'comparison_table.tex')
        save_latex_table(results_dict, latex_path)
        
        # Plot comparison
        plot_comparison(results_dict, opt.output_dir)
        
    else:
        # Single model evaluation
        if not opt.model_path:
            raise ValueError("--model_path required for single model evaluation")
        
        model = load_model(opt.model_path)
        results = evaluate_model(model, val_loader, calibrated=opt.calibrated)
        
        # Print detailed stats
        print_detailed_stats(results)
        
        # Save results
        model_name = os.path.basename(opt.model_path).replace('.pth', '')
        results_dict[model_name] = results
        
        json_path = os.path.join(opt.output_dir, f'{model_name}_results.json')
        save_results_json({model_name: results}, json_path)
    
    print(f'\n✅ Evaluation complete! Results saved to: {opt.output_dir}')


if __name__ == '__main__':
    main()
