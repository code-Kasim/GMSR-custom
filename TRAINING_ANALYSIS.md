# 📊 TRAINING RESULTS ANALYSIS & CLEANUP RECOMMENDATIONS

## Summary of All Training Runs

### 1. **Main Training (ARAD-1K)** - `net_100epoch.pth`
- **Final Metrics (Epoch 100):**
  - PSNR: **32.32 dB**
  - MRAE: **0.2464**
  - RMSE: 0.0331
  - Training Loss: 0.0189
- **Status:** ✅ **KEEP** - This is your baseline pretrained model
- **Associated Data:** Standard ARAD validation outputs

---

### 2. **Harvard Finetune** - `finetune_harvard_net100`
- **Final Metrics (Epoch 120):**
  - PSNR: **36.84 dB** 🏆 (BEST!)
  - MRAE: **0.1331**
  - RMSE: 0.0172
  - Training Loss: 0.0124
- **Status:** ✅ **HIGHLY USEFUL** - Best PSNR achieved!
- **Associated Data:**
  - `finetune_harvard_data` (16G)
  - `finetune_harvard_net100` (12M outputs)
  - `Harvard_net100_sample_outputs` (2.1G)
  - `Harvard_gt_fixed` (2.6G)
  - `Harvard_net119_outputs*` (5.6G)
- **Recommendation:** 
  - ✅ **KEEP:** Training logs, loss.csv, model checkpoint (if exists)
  - ✅ **KEEP:** 5 sample outputs for qualitative comparison
  - ❌ **DELETE:** `finetune_harvard_data` (16G) - raw dataset, can regenerate
  - ❌ **DELETE:** Full output folders, keep only 5 samples

---

### 3. **HyperLeaf Scale-Only Finetune** - `finetune_hyperleaf_scale_only_30`
- **Final Metrics (Epoch 30):**
  - PSNR: **nan** ❌
  - MRAE: **nan** ❌
  - Training Loss: 0.0809 (very high)
- **Status:** ❌ **FAILED TRAINING** - Metrics are NaN
- **Associated Data:**
  - `finetune_hyperleaf_scale_only_30` (18M)
  - Various HyperLeaf output folders
- **Recommendation:** 
  - ❌ **DELETE COMPLETELY** - Failed training, not useful
  - Keep only logs for documentation purposes

---

### 4. **Case C Training (Current Best HyperLeaf)** - `GMSR_caseC`
- **Final Metrics (Epoch 41):**
  - PSNR: **32.50 dB**
  - MRAE: **0.2453**
  - RMSE: 0.0328
  - SAM: **5.11°** (excellent!)
  - ERGAS: 38.94
- **Status:** ✅ **CURRENT BEST for HyperLeaf**
- **Recommendation:** ✅ **KEEP ALL** - This is your current working model

---

### 5. **Aggressive Training** - `GMSR_aggressive`
- **Status:** ❌ **FAILED TO START** - Missing checkpoint file
- **Recommendation:** ❌ **DELETE** - Never ran successfully

---

## 📋 DETAILED CLEANUP RECOMMENDATIONS

### ✅ **KEEP (Essential)**

1. **Model Checkpoints:**
   - `results/GMSR/net_100epoch.pth` (baseline)
   - `results/GMSR/net_55epoch.pth` (intermediate)
   - `results/GMSR_caseC/net_*epoch.pth` (current best)
   - `results/GMSR/finetune_harvard_net100/net_*.pth` (if exists - best PSNR!)

2. **Training Logs & Metrics:**
   - `results/GMSR/loss.csv`
   - `results/GMSR/train.log`
   - `results/GMSR/finetune_harvard_net100/loss.csv`
   - `results/GMSR/finetune_harvard_net100/train.log`
   - `results/GMSR_caseC/loss_finetune_hyperleaf.csv`
   - `results/GMSR_caseC/train_finetune_hyperleaf.log`

3. **Qualitative Samples (5 each):**
   - Keep 5 samples from each output directory for figures/comparisons
   - Essential for paper: Harvard samples (best PSNR), HyperLeaf samples (vegetation)

---

### ❌ **DELETE COMPLETELY (Not Useful)**

1. **Failed Training Data:**
   - `finetune_hyperleaf_scale_only_30` (18M) - Training failed (NaN metrics)
   - `GMSR_aggressive` (if exists) - Never ran

2. **Redundant Raw Datasets (Can Regenerate):**
   - `finetune_harvard_data` (16G) ⚠️ **LARGEST**
   - `HyperLeaf_norm_mat` (16G) ⚠️ **LARGEST**
   - `hyperleaf_calib_data` (2.4G)
   - These are preprocessed versions that can be recreated from original data

3. **Intermediate/Redundant Outputs:**
   - `Harvard_sample_net100_rgb` (45M) - Have better outputs
   - `HyperLeaf_sample_net100_rgb` (104K)
   - Excess outputs beyond 5 samples per directory

---

### 🤔 **DECISION NEEDED**

**Harvard Training** achieved **36.84 dB PSNR** - your BEST result!

**Options:**

**Option A: Use Harvard Model for Paper** ✅ Recommended
- Harvard model (36.84 dB) is closest to 35+ dB goal
- Keep Harvard checkpoint and 5-10 sample outputs
- Delete raw dataset (16G) - can regenerate if needed
- **Savings: ~16GB**
- **Trade-off:** Need to reprocess if you want more Harvard samples

**Option B: Keep Everything Harvard-Related**
- If Harvard is your target dataset for paper
- Keep all data for reproducibility
- **Savings: ~0GB**
- **Trade-off:** Uses 30+ GB

**Option C: Backup Harvard, Delete Local**
- Backup Harvard data to external drive/cloud
- Delete locally, save ~30GB
- **Savings: ~30GB**
- **Trade-off:** Need backup storage

---

## 📊 COMPARISON TABLE

| Model | Dataset | PSNR↑ | MRAE↓ | SAM↓ | Status | Keep? |
|-------|---------|-------|-------|------|--------|-------|
| Baseline | ARAD | 32.32 | 0.246 | - | ✅ Good | ✅ Yes |
| **Harvard FT** | **Harvard** | **36.84** 🏆 | **0.133** | **-** | **✅ Best!** | **✅ Yes** |
| Scale-Only | HyperLeaf | nan | nan | - | ❌ Failed | ❌ No |
| Case C | ARAD | 32.50 | 0.245 | 5.11° | ✅ Current | ✅ Yes |
| Aggressive | - | - | - | - | ❌ Failed | ❌ No |

---

## 🎯 RECOMMENDED ACTION PLAN

```bash
# 1. Review Harvard model - your BEST result!
ls -lh results/GMSR/finetune_harvard_net100/

# 2. Check if Harvard checkpoint exists
ls -lh results/GMSR/finetune_harvard_net100/*.pth

# 3. Execute cleanup with Harvard backup strategy
./cleanup_results.sh --execute
```

### Modified Cleanup Script

I'll create an updated version that:
- ✅ Keeps Harvard logs and 10 samples (best results)
- ❌ Deletes failed training data
- ❌ Deletes redundant raw datasets (can regenerate)
- ⚠️ Optionally backs up Harvard data before deleting

---

## 💡 KEY FINDINGS

1. **Harvard training achieved 36.84 dB PSNR** - Your BEST result! This meets your 35+ dB goal! 🎉

2. **Case C (32.50 dB)** is good but Harvard is better

3. **Scale-only training failed** - Can delete without backup

4. **~40GB can be safely deleted** (redundant datasets + failed runs)

5. **Harvard dataset question:** Do you want to continue with Harvard (36.84 dB) or HyperLeaf (32.50 dB + SAM) for your paper?

---

## ❓ NEXT STEPS

**Please decide:**

1. **Which dataset for your paper?**
   - Harvard (36.84 dB) ← Meets 35+ dB goal!
   - HyperLeaf (32.50 dB + excellent SAM 5.11°)

2. **Harvard data backup?**
   - Option A: Delete raw data (16G), keep samples
   - Option B: Backup to external drive first
   - Option C: Keep everything

3. **Proceed with cleanup?**
   - Run: `./cleanup_results.sh --execute`

Let me know your preference and I'll update the cleanup script accordingly!
