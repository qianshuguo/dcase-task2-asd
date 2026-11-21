#!/usr/bin/env bash
# reproduce_final_from_raw_data.sh
#
# Reproduction script for DCASE 2026 Task 2 valid system (Omega 0.6277).
# Runs the full pipeline from raw audio to final submission CSVs.
#
# Prerequisites:
#   - Python env: any environment with the required packages; override with PYTHON=/path/to/python if needed
#     (or any env with torch, torchaudio, transformers, scikit-learn, numpy, scipy)
#   - DCASE 2026 Task 2 dataset at: data/dcase2026t2/
#   - BEATs weights: BEATs_iter3_plus.pt at project root
#   - EAT weights: auto-downloaded from HuggingFace on first run
#     (worstchan/EAT-base_epoch30_finetune_AS2M)
#   - GPU with at least 6 GB VRAM for extraction steps
#
# Usage (from project root):
#   bash scripts/reproduce_final_from_raw_data.sh
#
# Expected runtime:
#   Step 1 (BEATs+Wiener extract):    ~25-35 min (GPU)
#   Step 2 (BEATs+Wiener v3 score):   ~2 min (CPU)
#   Step 3 (EAT-diff extract):        ~3 min (GPU)
#   Step 4 (EAT-diff v3 score):       ~1 min (CPU)
#   Step 5 (Fusion search):           ~15-20 min (CPU, LOMO grid)
#   Total:                            ~50-60 min

set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_ROOT="./data/dcase2026t2"
CACHE_DIR="./valid_recon_emb_cache"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== DCASE 2026 Task 2 Reproduction ==="
echo "Python: $PYTHON"
echo "Data:   $DATA_ROOT"
echo "Cache:  $CACHE_DIR"
echo "GPU:    $GPU"
echo ""

# Sanity checks
if [ ! -d "$DATA_ROOT" ]; then
  echo "ERROR: Dataset not found at $DATA_ROOT"
  echo "  Place the DCASE 2026 Task 2 dev data there and re-run."
  exit 1
fi

if [ ! -f "BEATs_iter3_plus.pt" ]; then
  echo "ERROR: BEATs_iter3_plus.pt not found at project root."
  exit 1
fi

mkdir -p "$CACHE_DIR"

# --------------------------------------------------------------------------
# Step 1: Extract BEATs + Wiener embeddings (GPU)
# --------------------------------------------------------------------------
echo "--- Step 1: Extract BEATs+Wiener embeddings ---"
if ls ${CACHE_DIR}/beats_wiener_*_train.npz 2>/dev/null | wc -l | grep -q "^7$"; then
  echo "  Already cached (7 train files found). Skipping."
else
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 $PYTHON src/valid_old_branch_reconstruction.py \
      --data-root "$DATA_ROOT" \
      --encoder beats \
      --use-wiener \
      --cache-dir "$CACHE_DIR" \
      --output-dir submission_beats_wiener_extract \
      --batch-size 8 \
      2>&1 | tee extract_beats_wiener.log
  echo "  BEATs+Wiener extraction done."
fi

# --------------------------------------------------------------------------
# Step 2: BEATs+Wiener v3 scoring (LDKNN + shiftall) — CPU
# --------------------------------------------------------------------------
echo "--- Step 2: BEATs+Wiener v3 scoring ---"
PYTHONUNBUFFERED=1 $PYTHON src/score_ldknn_target_robust.py \
  --cache-tag beats_wiener \
  --cache-dir "$CACHE_DIR" \
  --out-dir submission_beats_wiener_v3_best \
  2>&1 | tee score_beats_wiener_v3.log
echo "  BEATs+Wiener v3 scoring done."

# --------------------------------------------------------------------------
# Step 3: Extract EAT raw-diff embeddings (GPU)
# --------------------------------------------------------------------------
echo "--- Step 3: Extract EAT diff embeddings ---"
if ls ${CACHE_DIR}/eat_diff_*_train.npz 2>/dev/null | wc -l | grep -q "^7$"; then
  echo "  Already cached (7 train files found). Skipping."
else
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 $PYTHON src/extract_eat_views.py \
      --data-root "$DATA_ROOT" \
      --cache-dir "$CACHE_DIR" \
      --views diff \
      --batch-size 8 \
      2>&1 | tee extract_eat_views.log
  echo "  EAT diff extraction done."
fi

# --------------------------------------------------------------------------
# Step 4: EAT-diff v3 scoring (LDKNN + shiftall) — CPU
# --------------------------------------------------------------------------
echo "--- Step 4: EAT-diff v3 scoring ---"
PYTHONUNBUFFERED=1 $PYTHON src/score_eat_wiener_v3.py \
  --encoder-tag eat_diff \
  --cache-dir "$CACHE_DIR" \
  --out-dir submission_eat_diff_v3_best \
  2>&1 | tee score_eat_diff_v3.log
echo "  EAT-diff v3 scoring done."

# --------------------------------------------------------------------------
# Step 5: Fine-grid constrained fusion search — CPU
# --------------------------------------------------------------------------
echo "--- Step 5: Fusion search (fine grid, step=0.02, cap=0.25) ---"
echo "  Note: Also requires submission_eat_diff/ and submission_valid_recon_beats_wiener_k3pca256/"
echo "  Make sure those exist (from earlier runs or copied from submissions/)."
PYTHONUNBUFFERED=1 $PYTHON src/search_fusion_eat_diff_v3_fine.py \
  2>&1 | tee fusion_eat_diff_v3_fine.log
echo "  Fusion search done."

# --------------------------------------------------------------------------
# Step 6: Verify output
# --------------------------------------------------------------------------
echo ""
echo "--- Step 6: Verify final submission ---"
bash scripts/verify_submission_files.sh submission_fusion_eat_diff_v3_best

echo ""
echo "=== Reproduction complete ==="
echo ""
echo "Expected final score: Omega = 0.6277"
echo "  LOMO avg HM: 0.6229"
echo "  LOMO worst HM: 0.5640 (fan held-out)"
echo ""
echo "Final submission CSVs: submission_fusion_eat_diff_v3_best/"
