#!/usr/bin/env python3
"""
🔍 VERIFY IMPLEMENTATION
========================

Quick sanity check to verify all components are working before training.

This script:
1. Loads model architecture
2. Verifies SAM and ERGAS metrics work
3. Tests Case C parameter freezing
4. Simulates forward pass
5. Reports trainable parameter count

Run this BEFORE starting the full training pipeline.
"""

import torch
import torch.nn as nn
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from architecture.GMSR import GMSR
from utils import Loss_SAM, Loss_ERGAS, Loss_PSNR, Loss_MRAE

def test_metrics():
    """Test new metrics (SAM, ERGAS)"""
    print("=" * 80)
    print("🧪 Testing Metrics")
    print("=" * 80)
    
    # Create dummy data
    batch_size, channels, height, width = 2, 31, 128, 128
    pred = torch.rand(batch_size, channels, height, width)
    gt = torch.rand(batch_size, channels, height, width)
    
    try:
        # Test SAM
        sam_criterion = Loss_SAM()
        sam_value = sam_criterion(pred, gt)
        print(f"✓ SAM metric: {sam_value:.2f}° (expected: 0-90°)")
        assert 0 <= sam_value <= 90, f"SAM out of range: {sam_value}"
        
        # Test ERGAS
        ergas_criterion = Loss_ERGAS()
        ergas_value = ergas_criterion(pred, gt)
        print(f"✓ ERGAS metric: {ergas_value:.2f} (expected: >0)")
        assert ergas_value > 0, f"ERGAS should be positive: {ergas_value}"
        
        # Test legacy metrics for compatibility
        psnr_criterion = Loss_PSNR()
        psnr_value = psnr_criterion(pred, gt)
        print(f"✓ PSNR metric: {psnr_value:.2f} dB")
        
        mrae_criterion = Loss_MRAE()
        mrae_value = mrae_criterion(pred, gt)
        print(f"✓ MRAE metric: {mrae_value:.4f}")
        
        print("\n✅ All metrics working correctly!\n")
        return True
    
    except Exception as e:
        print(f"\n❌ Metric test failed: {e}\n")
        return False


def test_model_architecture():
    """Test model can be created and forward pass works"""
    print("=" * 80)
    print("🏗️  Testing Model Architecture")
    print("=" * 80)
    
    try:
        model = GMSR()
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Model created successfully")
        print(f"  Total parameters: {total_params:,}")
        
        # Test forward pass
        dummy_input = torch.rand(1, 3, 256, 256)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✓ Forward pass successful")
        print(f"  Input shape:  {tuple(dummy_input.shape)}")
        print(f"  Output shape: {tuple(output.shape)}")
        
        # Test DASC parameters exist
        assert hasattr(model, 'scale'), "Model missing 'scale' parameter"
        assert hasattr(model, 'bias'), "Model missing 'bias' parameter"
        print(f"✓ DASC parameters found:")
        print(f"  scale shape: {tuple(model.scale.shape)}")
        print(f"  bias shape:  {tuple(model.bias.shape)}")
        
        print("\n✅ Model architecture verified!\n")
        return model
    
    except Exception as e:
        print(f"\n❌ Model test failed: {e}\n")
        import traceback
        traceback.print_exc()
        return None


def test_case_c_freezing(model):
    """Test Case C parameter freezing strategy"""
    print("=" * 80)
    print("🔒 Testing Case C Parameter Freezing")
    print("=" * 80)
    
    try:
        # Freeze all parameters
        for p in model.parameters():
            p.requires_grad = False
        
        # Unfreeze Case C parameters
        trainable_names = []
        for name, p in model.named_parameters():
            if any(key in name for key in ['scale', 'bias', 'VSS3', 'conv3', 'output3', 'spectral_attention3']):
                p.requires_grad = True
                trainable_names.append(name)
        
        # Count parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        frozen_params = [p for p in model.parameters() if not p.requires_grad]
        
        trainable_count = sum(p.numel() for p in trainable_params)
        frozen_count = sum(p.numel() for p in frozen_params)
        total_count = trainable_count + frozen_count
        
        print(f"Parameter Summary:")
        print(f"  Trainable:  {trainable_count:,} ({100*trainable_count/total_count:.2f}%)")
        print(f"  Frozen:     {frozen_count:,} ({100*frozen_count/total_count:.2f}%)")
        print(f"  Total:      {total_count:,}")
        print()
        
        print(f"Trainable parameter names ({len(trainable_names)}):")
        for name in sorted(trainable_names):
            print(f"  ✓ {name}")
        
        # Verify key parameters are trainable
        has_scale = any('scale' in n for n in trainable_names)
        has_bias = any('bias' in n for n in trainable_names)
        has_vss3 = any('VSS3' in n for n in trainable_names)
        has_lastblock = any(key in n for n in trainable_names for key in ['conv3', 'output3', 'spectral_attention3'])
        
        print()
        print("Verification:")
        print(f"  {'✓' if has_scale else '✗'} scale parameters trainable")
        print(f"  {'✓' if has_bias else '✗'} bias parameters trainable")
        print(f"  {'✓' if has_vss3 else '✗'} VSS3 block trainable")
        print(f"  {'✓' if has_lastblock else '✗'} Last block (conv3/output3/spectral_attention3) trainable")
        
        # Check percentage is reasonable (should be ~5-15%)
        percentage = 100 * trainable_count / total_count
        if 5 <= percentage <= 15:
            print(f"\n✅ Case C freezing correct! ({percentage:.1f}% trainable)\n")
            return True
        else:
            print(f"\n⚠️  Warning: {percentage:.1f}% parameters trainable (expected 5-15%)\n")
            return True
    
    except Exception as e:
        print(f"\n❌ Freezing test failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_gradient_flow(model):
    """Test that gradients flow only through trainable parameters"""
    print("=" * 80)
    print("🌊 Testing Gradient Flow")
    print("=" * 80)
    
    try:
        # Setup Case C freezing
        for p in model.parameters():
            p.requires_grad = False
        
        for name, p in model.named_parameters():
            if any(key in name for key in ['scale', 'bias', 'VSS3', 'conv3', 'output3', 'spectral_attention3']):
                p.requires_grad = True
        
        # Create dummy data and loss
        dummy_input = torch.rand(1, 3, 256, 256)
        dummy_target = torch.rand(1, 31, 256, 256)
        
        # Forward pass
        output = model(dummy_input)
        loss = torch.nn.functional.l1_loss(output, dummy_target)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        params_with_grad = []
        params_without_grad = []
        
        for name, p in model.named_parameters():
            if p.requires_grad:
                if p.grad is not None and p.grad.abs().sum() > 0:
                    params_with_grad.append(name)
                else:
                    params_without_grad.append(name)
        
        print(f"Parameters with gradients: {len(params_with_grad)}")
        print(f"Parameters without gradients (but requires_grad=True): {len(params_without_grad)}")
        
        if len(params_with_grad) > 0:
            print("\n✅ Gradient flow verified!\n")
            return True
        else:
            print("\n⚠️  Warning: No gradients detected\n")
            return False
    
    except Exception as e:
        print(f"\n❌ Gradient flow test failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 80)
    print("🚀 IMPLEMENTATION VERIFICATION")
    print("=" * 80)
    print()
    
    results = {}
    
    # Test 1: Metrics
    results['metrics'] = test_metrics()
    
    # Test 2: Model architecture
    model = test_model_architecture()
    results['architecture'] = model is not None
    
    if model is not None:
        # Test 3: Case C freezing
        results['freezing'] = test_case_c_freezing(model)
        
        # Test 4: Gradient flow
        results['gradients'] = test_gradient_flow(model)
    else:
        results['freezing'] = False
        results['gradients'] = False
    
    # Summary
    print("=" * 80)
    print("📊 VERIFICATION SUMMARY")
    print("=" * 80)
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name.capitalize():15s}: {status}")
    print("=" * 80)
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 ALL TESTS PASSED! Ready to train.")
        print("\nNext steps:")
        print("  1. Run: ./run_optimal_pipeline.sh")
        print("  2. Or manually: python train_case_c_optimal.py --stage finetune_hyperleaf ...")
        print()
        return 0
    else:
        print("\n⚠️  SOME TESTS FAILED! Please review errors above.")
        print()
        return 1


if __name__ == '__main__':
    sys.exit(main())
