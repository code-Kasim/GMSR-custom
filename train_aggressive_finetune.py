#!/usr/bin/env python3
"""
🚀 AGGRESSIVE FINETUNING FOR 35+ dB PSNR
==========================================

Improvements over Case C:
1. ✅ Unfreezes TWO blocks (VSS2 + VSS3) instead of one
2. ✅ Spectral loss: L = L1 + λ·SAM (helps vegetation spectra)
3. ✅ Lower LR (1e-5) for fine adjustments
4. ✅ Early stopping (patience=5) to prevent overfitting
5. ✅ 30 epochs max

USAGE:
------
python train_aggressive_finetune.py \
    --pretrained_model results/GMSR_caseC/net_41epoch.pth \
    --data_root data/ARAD_1K \
    --outf results/GMSR_aggressive \
    --end_epoch 30 \
    --init_lr 1e-5 \
    --sam_weight 0.1
"""

import torch
import torch.nn as nn
import argparse
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import os
import time
from dataset2 import HyperDatasetValid, HyperDatasetTrain1
from architecture.GMSR import GMSR
from utils import (AverageMeter, initialize_logger, save_checkpoint, 
                   Loss_RMSE, Loss_PSNR, Loss_MRAE, Loss_SAM, Loss_ERGAS, Loss_train3)
import numpy as np

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_env

parser = argparse.ArgumentParser(description="GMSR Aggressive Finetuning")
parser.add_argument("--batchSize", type=int, default=20, help="batch size")
parser.add_argument("--end_epoch", type=int, default=30, help="number of epochs")
parser.add_argument("--init_lr", type=float, default=1e-5, help="initial learning rate")
parser.add_argument("--decay_power", type=float, default=1.5, help="decay power")
parser.add_argument("--outf", type=str, default="results/GMSR_aggressive", help='output folder')
parser.add_argument("--pretrained_model", type=str, required=True, help='path to pretrained model')
parser.add_argument("--data_root", type=str, required=True, help='dataset root path')
parser.add_argument("--sam_weight", type=float, default=0.1, help='weight for SAM loss (λ)')
parser.add_argument("--patience", type=int, default=5, help='early stopping patience')
opt = parser.parse_args()


def freeze_all_except_aggressive(model):
    """
    AGGRESSIVE MODE: Unfreeze TWO blocks instead of one
    - scale, bias (DASC)
    - VSS2 + spectral_attention2 + conv2 (second block)
    - VSS3 + spectral_attention3 + conv3 (last block)
    - output3
    
    This increases capacity while still maintaining pretrained features
    """
    print('=' * 80)
    print('🔥 AGGRESSIVE MODE: Unfreezing TWO blocks')
    print('=' * 80)
    
    for p in model.parameters():
        p.requires_grad = False
    
    trainable_count = 0
    trainable_params = []
    trainable_names = []
    
    print('\n✅ UNFREEZING: scale, bias, VSS2, VSS3, and last two blocks...')
    for name, p in model.named_parameters():
        # Unfreeze if matches any of these patterns
        if any(key in name for key in ['scale', 'bias', 'VSS2', 'VSS3', 'conv2', 'conv3', 
                                        'output2', 'output3', 'spectral_attention2', 'spectral_attention3']):
            p.requires_grad = True
            trainable_count += p.numel()
            trainable_params.append(p)
            trainable_names.append(name)
            print(f'  ✓ {name:40s} {tuple(p.shape)}')
    
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    
    print('=' * 80)
    print(f'📊 PARAMETER SUMMARY:')
    print(f'   Trainable:  {trainable_count:,} ({100*trainable_count/total_count:.2f}%)')
    print(f'   Frozen:     {frozen_count:,} ({100*frozen_count/total_count:.2f}%)')
    print(f'   Total:      {total_count:,}')
    print(f'   🔥 More capacity than Case C!')
    print('=' * 80)
    
    return trainable_params


def train(model, train_loader, optimizer, criterion_l1, criterion_sam, sam_weight, epoch, logger):
    """Training with spectral loss: L = L1 + λ·SAM"""
    model.train()
    losses = AverageMeter()
    l1_losses = AverageMeter()
    sam_losses = AverageMeter()
    psnr_meter = AverageMeter()
    mrae_meter = AverageMeter()
    
    criterion_psnr = Loss_PSNR().cuda()
    criterion_mrae = Loss_MRAE().cuda()
    
    for i, (images, labels) in enumerate(train_loader):
        images = images.cuda()
        labels = labels.cuda()
        
        # Forward pass
        outputs = model(images)
        
        # Compute losses
        l1_loss = criterion_l1(outputs, labels)
        sam_loss = criterion_sam(outputs, labels)
        
        # Combined loss: L = L1 + λ·SAM
        loss = l1_loss + sam_weight * sam_loss
        
        # Compute metrics
        with torch.no_grad():
            psnr = criterion_psnr(outputs, labels)
            mrae = criterion_mrae(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Update meters
        losses.update(loss.item())
        l1_losses.update(l1_loss.item())
        sam_losses.update(sam_loss.item())
        psnr_meter.update(psnr.item())
        mrae_meter.update(mrae.item())
        
        if i % 10 == 0:
            print(f'Epoch [{epoch}][{i}/{len(train_loader)}] '
                  f'Loss: {losses.avg:.4f} (L1: {l1_losses.avg:.4f} + λSAM: {sam_losses.avg:.4f}) | '
                  f'PSNR: {psnr_meter.avg:.2f} | MRAE: {mrae_meter.avg:.4f}')
    
    logger.info(f'Epoch {epoch} - Train Loss: {losses.avg:.4f} (L1: {l1_losses.avg:.4f}, SAM: {sam_losses.avg:.4f}), '
                f'PSNR: {psnr_meter.avg:.2f}, MRAE: {mrae_meter.avg:.4f}')
    
    return losses.avg, psnr_meter.avg, mrae_meter.avg


def validate(model, val_loader, epoch, logger):
    """Validation with comprehensive metrics"""
    model.eval()
    psnr_meter = AverageMeter()
    rmse_meter = AverageMeter()
    mrae_meter = AverageMeter()
    sam_meter = AverageMeter()
    ergas_meter = AverageMeter()
    
    criterion_psnr = Loss_PSNR().cuda()
    criterion_rmse = Loss_RMSE().cuda()
    criterion_mrae = Loss_MRAE().cuda()
    criterion_sam = Loss_SAM().cuda()
    criterion_ergas = Loss_ERGAS().cuda()
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(val_loader):
            images = images.cuda()
            labels = labels.cuda()
            
            outputs = model(images)
            
            # Compute all metrics
            psnr = criterion_psnr(outputs, labels)
            rmse = criterion_rmse(outputs, labels)
            mrae = criterion_mrae(outputs, labels)
            sam = criterion_sam(outputs, labels)
            ergas = criterion_ergas(outputs, labels)
            
            psnr_meter.update(psnr.item())
            rmse_meter.update(rmse.item())
            mrae_meter.update(mrae.item())
            sam_meter.update(sam.item())
            ergas_meter.update(ergas.item())
    
    print('=' * 80)
    print(f'📊 VALIDATION RESULTS - Epoch {epoch}:')
    print(f'   PSNR:  {psnr_meter.avg:.2f} dB')
    print(f'   RMSE:  {rmse_meter.avg:.4f}')
    print(f'   MRAE:  {mrae_meter.avg:.4f}')
    print(f'   SAM:   {sam_meter.avg:.2f}°')
    print(f'   ERGAS: {ergas_meter.avg:.2f}')
    print('=' * 80)
    
    logger.info(f'Val Epoch {epoch} - PSNR: {psnr_meter.avg:.2f}, RMSE: {rmse_meter.avg:.4f}, '
                f'MRAE: {mrae_meter.avg:.4f}, SAM: {sam_meter.avg:.2f}, ERGAS: {ergas_meter.avg:.2f}')
    
    return psnr_meter.avg, rmse_meter.avg, mrae_meter.avg, sam_meter.avg, ergas_meter.avg


def main():
    print('=' * 80)
    print('🔥 AGGRESSIVE FINETUNING FOR 35+ dB PSNR')
    print(f'   Pretrained: {opt.pretrained_model}')
    print(f'   Data: {opt.data_root}')
    print(f'   Learning Rate: {opt.init_lr}')
    print(f'   SAM Weight (λ): {opt.sam_weight}')
    print(f'   Early Stop Patience: {opt.patience}')
    print('=' * 80)
    
    cudnn.benchmark = True
    
    # Set data root
    os.environ['HYPER_DATA_ROOT'] = opt.data_root
    
    # Load datasets
    print("\n📂 Loading dataset...")
    train_data = HyperDatasetTrain1(mode='train')
    val_data = HyperDatasetValid(mode='valid')
    print(f"   Train samples: {len(train_data)}")
    print(f"   Val samples: {len(val_data)}")
    
    train_loader = DataLoader(train_data, batch_size=opt.batchSize, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=2)
    
    # Create model
    model = GMSR()
    
    # Load pretrained weights
    print(f"\n📥 Loading pretrained model: {opt.pretrained_model}")
    checkpoint = torch.load(opt.pretrained_model)
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    else:
        state_dict = checkpoint
    
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f"   ℹ️  Missing keys: {missing_keys}")
    print("   ✓ Pretrained weights loaded successfully")
    
    # Move to GPU
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Configure aggressive parameter freezing
    trainable_params = freeze_all_except_aggressive(model)
    
    # Wrap model AFTER configuring requires_grad
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    
    # Loss functions
    criterion_l1 = Loss_train3().cuda()
    criterion_sam = Loss_SAM().cuda()
    
    # Optimizer with lower LR
    optimizer = optim.Adam(trainable_params, lr=opt.init_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)
    
    # Setup output directory
    os.makedirs(opt.outf, exist_ok=True)
    loss_csv = open(os.path.join(opt.outf, 'loss_aggressive.csv'), 'w')
    loss_csv.write('epoch,iter,time,lr,train_loss,val_mrae,val_rmse,val_psnr,val_sam,val_ergas\n')
    log_dir = os.path.join(opt.outf, 'train_aggressive.log')
    logger = initialize_logger(log_dir)
    
    # Training loop with early stopping
    best_psnr = 0
    best_mrae = float('inf')
    best_epoch = 0
    no_improve_count = 0
    
    print(f'\n🏁 Starting training with early stopping (patience={opt.patience})...\n')
    
    for epoch in range(1, opt.end_epoch + 1):
        start_time = time.time()
        
        # Adjust learning rate (polynomial decay)
        lr = opt.init_lr * (1 - epoch / opt.end_epoch) ** opt.decay_power
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Train
        train_loss, train_psnr, train_mrae = train(
            model, train_loader, optimizer, criterion_l1, criterion_sam, opt.sam_weight, epoch, logger)
        
        # Validate
        val_psnr, val_rmse, val_mrae, val_sam, val_ergas = validate(
            model, val_loader, epoch, logger)
        
        epoch_time = time.time() - start_time
        
        # Save checkpoint
        model_to_save = model.module if hasattr(model, 'module') else model
        
        # Check for improvement
        improved = False
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_epoch = epoch
            improved = True
            save_checkpoint(opt.outf, epoch, 0, model_to_save, optimizer)
            print(f'✨ NEW BEST PSNR: {best_psnr:.2f} dB (saved as net_{epoch}epoch.pth)')
        
        if val_mrae < best_mrae:
            best_mrae = val_mrae
            if not improved:
                best_epoch = epoch
                improved = True
            best_model_path = os.path.join(opt.outf, f'net_best_mrae.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': model_to_save.state_dict(),
                'optimizer': optimizer.state_dict(),
                'psnr': val_psnr,
                'mrae': val_mrae,
            }, best_model_path)
            print(f'✨ NEW BEST MRAE: {best_mrae:.4f} (saved)')
        
        # Early stopping logic
        if improved:
            no_improve_count = 0
        else:
            no_improve_count += 1
            print(f'⚠️  No improvement for {no_improve_count}/{opt.patience} epochs')
        
        if no_improve_count >= opt.patience:
            print(f'\n🛑 EARLY STOPPING after {epoch} epochs')
            print(f'   Best PSNR: {best_psnr:.2f} dB at epoch {best_epoch}')
            print(f'   Best MRAE: {best_mrae:.4f} at epoch {best_epoch}')
            break
        
        # Record metrics
        loss_csv.write(f'{epoch},0,{epoch_time:.2f},{lr:.6f},{train_loss:.4f},'
                      f'{val_mrae:.4f},{val_rmse:.4f},{val_psnr:.2f},'
                      f'{val_sam:.2f},{val_ergas:.2f}\n')
        loss_csv.flush()
        
        print(f'\n⏱️  Epoch {epoch} completed in {epoch_time:.1f}s')
        print(f'   Best PSNR so far: {best_psnr:.2f} dB (epoch {best_epoch})')
        print(f'   Best MRAE so far: {best_mrae:.4f} (epoch {best_epoch})')
        print(f'   No improvement count: {no_improve_count}/{opt.patience}\n')
    
    loss_csv.close()
    print('=' * 80)
    print('✅ TRAINING COMPLETED!')
    print(f'   Best PSNR: {best_psnr:.2f} dB (epoch {best_epoch})')
    print(f'   Best MRAE: {best_mrae:.4f} (epoch {best_epoch})')
    print(f'   Models saved to: {opt.outf}')
    print('=' * 80)


if __name__ == '__main__':
    main()
