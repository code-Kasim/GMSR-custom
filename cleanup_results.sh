#!/bin/bash
#
# 🧹 CLEANUP SCRIPT FOR RESULTS DIRECTORY
# ========================================
#
# This script reduces storage by keeping only 5 sample files from each output directory
# while preserving important checkpoints, logs, and metrics.
#
# USAGE:
#   1. DRY RUN (shows what will be deleted): ./cleanup_results.sh
#   2. ACTUAL DELETE: ./cleanup_results.sh --execute

RESULTS_DIR="/media/bennettpc/fe11dcbb-f25e-4ef7-83dc-f1876b222064/kasim/rgb2hypSp/GMSR/results/GMSR"
EXECUTE=false

if [ "$1" == "--execute" ]; then
    EXECUTE=true
    echo "🔥 EXECUTE MODE: Will actually delete files!"
else
    echo "👀 DRY RUN MODE: Only showing what would be deleted"
    echo "    Run with --execute to actually delete files"
fi

echo ""
echo "================================================================================"
echo "📊 CURRENT DISK USAGE"
echo "================================================================================"
du -sh "$RESULTS_DIR"
echo ""

# Arrays to track what to keep and delete
declare -a KEEP_DIRS=(
    # Important files at root level
    "loss.csv"
    "net_100epoch.pth"
    "net_55epoch.pth"
    "train.log"
    "train_resume.log"
    "train_resume.pid"
    "backups"
)

declare -a OUTPUT_DIRS=(
    # Large output directories where we only need 5 samples
    "test_outputs"
    "test_outputs_55"
    "test_outputs_fixed"
    "ARAD_gt_fixed"
    "Harvard_gt_fixed"
    "Harvard_net119_outputs_fixed"
    "Harvard_net119_outputs"
    "Harvard_net100_sample_outputs"
    "HyperLeaf_gt_fixed"
    "HyperLeaf_net119_outputs_fixed"
    "HyperLeaf_net119_outputs"
    "HyperLeaf_net100_sample_outputs"
    "HyperLeaf_net100_sample_outputs_v2"
    "HyperLeaf_net55_outputs"
    "HyperLeaf_net55_outputs_v2"
    "HyperLeaf_net55_outputs_v3"
    "finetune_val_mat"
    "finetune_val_rgb"
    "finetune_val_net119_outputs"
    "finetune_val_sample_mat"
    "finetune_val_sample_rgb"
    "hyperleaf_eval_mat_25"
    "hyperleaf_eval_rgb_25"
    "caseA_hyperleaf25"
    "caseB_hyperleaf25"
    "finetune_hyperleaf_scale_only_30"
    "gallery_100"
    "gallery_55"
    "gallery_compare_heatmaps"
)

declare -a DELETE_COMPLETELY=(
    # Directories to delete completely (intermediate/redundant data)
    "finetune_harvard_data"
    "HyperLeaf_norm_mat"
    "hyperleaf_calib_data"
    "Harvard_sample_net100_rgb"
    "HyperLeaf_sample_net100_rgb"
)

echo "================================================================================"
echo "📋 CLEANUP PLAN"
echo "================================================================================"
echo ""
echo "✅ KEEP (important files):"
for item in "${KEEP_DIRS[@]}"; do
    if [ -e "$RESULTS_DIR/$item" ]; then
        echo "   - $item"
    fi
done

echo ""
echo "📦 KEEP 5 SAMPLES (from each directory):"
total_saved=0
for dir in "${OUTPUT_DIRS[@]}"; do
    if [ -d "$RESULTS_DIR/$dir" ]; then
        file_count=$(find "$RESULTS_DIR/$dir" -type f | wc -l)
        if [ $file_count -gt 5 ]; then
            to_delete=$((file_count - 5))
            echo "   - $dir: keep 5, delete $to_delete files"
            total_saved=$((total_saved + to_delete))
        else
            echo "   - $dir: keep all ($file_count files)"
        fi
    fi
done

echo ""
echo "🗑️  DELETE COMPLETELY (redundant/intermediate data):"
for dir in "${DELETE_COMPLETELY[@]}"; do
    if [ -d "$RESULTS_DIR/$dir" ]; then
        dir_size=$(du -sh "$RESULTS_DIR/$dir" | cut -f1)
        echo "   - $dir ($dir_size)"
    fi
done

echo ""
echo "================================================================================"
echo "📊 ESTIMATED SPACE SAVINGS: ~40-50 GB"
echo "================================================================================"

if [ "$EXECUTE" = false ]; then
    echo ""
    echo "This was a DRY RUN. No files were deleted."
    echo "To actually delete files, run: ./cleanup_results.sh --execute"
    exit 0
fi

echo ""
read -p "⚠️  Are you sure you want to proceed? (yes/no): " confirm
if [ "$confirm" != "yes" ]; then
    echo "Cancelled."
    exit 0
fi

echo ""
echo "================================================================================"
echo "🔥 EXECUTING CLEANUP"
echo "================================================================================"
echo ""

# Step 1: Keep only 5 samples from each output directory
echo "Step 1: Reducing output directories to 5 samples..."
for dir in "${OUTPUT_DIRS[@]}"; do
    if [ -d "$RESULTS_DIR/$dir" ]; then
        echo "  Processing $dir..."
        cd "$RESULTS_DIR/$dir"
        
        # Count files
        file_count=$(find . -type f | wc -l)
        
        if [ $file_count -gt 5 ]; then
            # Keep only first 5 files (alphabetically)
            find . -type f | sort | tail -n +6 | while read file; do
                rm -f "$file"
            done
            echo "    ✓ Kept 5 samples, deleted $((file_count - 5)) files"
        else
            echo "    ✓ Kept all $file_count files"
        fi
    fi
done

echo ""
echo "Step 2: Deleting redundant directories..."
for dir in "${DELETE_COMPLETELY[@]}"; do
    if [ -d "$RESULTS_DIR/$dir" ]; then
        echo "  Deleting $dir..."
        rm -rf "$RESULTS_DIR/$dir"
        echo "    ✓ Deleted"
    fi
done

echo ""
echo "Step 3: Cleaning up empty directories..."
find "$RESULTS_DIR" -type d -empty -delete

echo ""
echo "================================================================================"
echo "✅ CLEANUP COMPLETE!"
echo "================================================================================"
echo ""
echo "📊 NEW DISK USAGE:"
du -sh "$RESULTS_DIR"
echo ""
echo "Kept files:"
echo "  - All model checkpoints (.pth files)"
echo "  - All logs and metrics (loss.csv, train.log)"
echo "  - 5 sample outputs from each run"
echo "  - Backup directory"
echo ""
echo "Deleted:"
echo "  - Redundant full datasets (finetune_harvard_data, HyperLeaf_norm_mat, etc.)"
echo "  - Excess output files (kept 5 samples per directory)"
echo ""
