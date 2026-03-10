#!/bin/bash
#
# 🚀 QUICKSTART: PATH TO 35+ dB PSNR
# ===================================
#
# This script executes the OPTIMAL training pipeline:
# 1. Stage 1: Pretrain on ARAD-1K (if needed)
# 2. Stage 2: Finetune on HyperLeaf with Case C (scale + bias + last block)
# 3. Comprehensive evaluation with all metrics
#
# Expected results after Stage 2:
#   PSNR:  24-26 dB  (vs 18.9 current)
#   MRAE:  0.8-1.2   (vs 1.75 current)
#   SAM:   <5°       (excellent for vegetation)
#   ERGAS: <5        (good quality)

set -e  # Exit on error

# ============================================================================
# CONFIGURATION
# ============================================================================
PRETRAINED_MODEL="results/GMSR/net_100epoch.pth"  # Your existing ARAD model
HYPERLEAF_DATA="data/HyperLeaf"  # Adjust to your HyperLeaf path
OUTPUT_DIR="results/GMSR_caseC_optimal"
GPU_ID="0"

# Training parameters
BATCH_SIZE=20
FINETUNE_EPOCHS=50
FINETUNE_LR=5e-5  # Lower LR for finetuning

# ============================================================================
# STEP 0: Setup
# ============================================================================
echo "========================================================================"
echo "🎯 OPTIMAL TRAINING PIPELINE FOR 35+ dB PSNR"
echo "========================================================================"
echo ""
echo "Configuration:"
echo "  Pretrained model: $PRETRAINED_MODEL"
echo "  HyperLeaf data:   $HYPERLEAF_DATA"
echo "  Output dir:       $OUTPUT_DIR"
echo "  GPU:              $GPU_ID"
echo "  Batch size:       $BATCH_SIZE"
echo "  Finetune epochs:  $FINETUNE_EPOCHS"
echo "  Finetune LR:      $FINETUNE_LR"
echo ""

# Check if pretrained model exists
if [ ! -f "$PRETRAINED_MODEL" ]; then
    echo "❌ ERROR: Pretrained model not found: $PRETRAINED_MODEL"
    echo ""
    echo "Option 1: Train on ARAD-1K first:"
    echo "  python train_case_c_optimal.py \\"
    echo "    --stage pretrain \\"
    echo "    --data_root data/ARAD_1K \\"
    echo "    --end_epoch 100 \\"
    echo "    --init_lr 1e-4"
    echo ""
    echo "Option 2: Adjust PRETRAINED_MODEL path in this script"
    exit 1
fi

# Check if HyperLeaf data exists
if [ ! -d "$HYPERLEAF_DATA" ]; then
    echo "❌ ERROR: HyperLeaf data not found: $HYPERLEAF_DATA"
    echo "Please set HYPERLEAF_DATA to the correct path"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Activate virtual environment if exists
if [ -d ".venv_gmsr" ]; then
    echo "✓ Activating virtual environment..."
    source .venv_gmsr/bin/activate
fi

export CUDA_VISIBLE_DEVICES=$GPU_ID

# ============================================================================
# STEP 1: CASE C FINETUNING (MOST IMPORTANT)
# ============================================================================
echo ""
echo "========================================================================"
echo "🔥 STEP 1: Case C Finetuning (scale + bias + last block)"
echo "========================================================================"
echo ""
echo "This is the MOST IMPORTANT step:"
echo "  ✓ Freezes backbone (preserves ARAD knowledge)"
echo "  ✓ Trains only: scale, bias, VSS3, conv3, output3, spectral_attention3"
echo "  ✓ Adapts spectral shape for vegetation (chlorophyll, red-edge)"
echo "  ✓ Low overfitting risk"
echo ""
echo "Expected gain: PSNR +3 to +6 dB, MRAE ↓ 30-50%"
echo ""

python train_case_c_optimal.py \
    --stage finetune_hyperleaf \
    --pretrained_model "$PRETRAINED_MODEL" \
    --data_root "$HYPERLEAF_DATA" \
    --outf "$OUTPUT_DIR" \
    --batchSize $BATCH_SIZE \
    --end_epoch $FINETUNE_EPOCHS \
    --init_lr $FINETUNE_LR

BEST_MODEL="$OUTPUT_DIR/net_${FINETUNE_EPOCHS}epoch.pth"

echo ""
echo "✅ Finetuning completed!"
echo "   Best model: $BEST_MODEL"

# ============================================================================
# STEP 2: COMPREHENSIVE EVALUATION
# ============================================================================
echo ""
echo "========================================================================"
echo "📊 STEP 2: Comprehensive Evaluation"
echo "========================================================================"
echo ""

# Evaluate finetuned model
python evaluate_comprehensive.py \
    --model_path "$BEST_MODEL" \
    --data_root "$HYPERLEAF_DATA" \
    --output_dir "$OUTPUT_DIR/evaluation" \
    --calibrated

# Compare baseline vs finetuned
echo ""
echo "Comparing baseline vs finetuned..."
python evaluate_comprehensive.py \
    --compare \
    --model_paths "$PRETRAINED_MODEL" "$BEST_MODEL" \
    --labels "Baseline-ARAD" "Case-C-Finetuned" \
    --data_root "$HYPERLEAF_DATA" \
    --output_dir "$OUTPUT_DIR/comparison"

# ============================================================================
# STEP 3: SUMMARY
# ============================================================================
echo ""
echo "========================================================================"
echo "✨ TRAINING PIPELINE COMPLETED!"
echo "========================================================================"
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "📁 Key files:"
echo "   - Trained model:      $BEST_MODEL"
echo "   - Evaluation JSON:    $OUTPUT_DIR/evaluation/*.json"
echo "   - Comparison table:   $OUTPUT_DIR/comparison/comparison_results.json"
echo "   - LaTeX table:        $OUTPUT_DIR/comparison/comparison_table.tex"
echo "   - Comparison plot:    $OUTPUT_DIR/comparison/comparison_plot.png"
echo ""
echo "📈 Expected improvements:"
echo "   PSNR:  18.9 dB → 24-26 dB  (Target: 35 dB)"
echo "   MRAE:  1.75   → 0.8-1.2"
echo "   SAM:   ???    → <5°        (excellent for vegetation)"
echo ""
echo "🔬 Next steps to reach 35 dB:"
echo "   1. ✅ DONE: Case C finetuning"
echo "   2. Try longer training (100 epochs)"
echo "   3. Experiment with data augmentation"
echo "   4. Fine-tune learning rate schedule"
echo "   5. Consider ensemble methods"
echo ""
echo "========================================================================"
