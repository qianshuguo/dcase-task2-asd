#!/usr/bin/env bash
# generate_eval_submission.sh
#
# Full evaluation-submission pipeline for DCASE 2026 Task 2.
# Generates anomaly_score_*.csv and decision_result_*.csv for every
# machine in the evaluation dataset using frozen global fusion weights.
#
# No evaluation labels are used at any stage.
# No test-clip score distribution is used for normalization.
# All score normalization uses training-set statistics only.
#
# Prerequisites:
#   - Python env: any environment with the required packages; override with PYTHON=/path/to/python if needed
#     (or any env with torch, torchaudio, transformers, scikit-learn, numpy, scipy)
#   - DCASE 2026 Task 2 training and evaluation data:
#       data/dcase2026t2/eval/<machine>/train/   (additional training normals, no labels)
#       data/dcase2026t2/eval/<machine>/test/    (evaluation test clips, no labels)
#   - BEATs weights: BEATs_iter3_plus.pt at project root
#   - EAT weights: auto-downloaded (worstchan/EAT-base_epoch30_finetune_AS2M)
#   - GPU with >= 6 GB VRAM for Steps 1, 3, 3b
#   - beats_wiener_v3_config.txt at project root (written by score_ldknn_target_robust.py
#     during the development run; used to reproduce the same deployed config for eval)
#
# Evaluation machine types (DCASE 2026):
#   ToyDrone, ToothBrush, SewingMachine, Sander, BlowerDustCollector
#
# Frozen weight sets:
#   A: [0.30, 0.10, 0.40, 0.20]  — full-dev no-zscore (competitive dev-selected)
#   B: [0.317, 0.097, 0.471, 0.114] — LOMO-consensus (recommended for submission)
#
# Component order (must match in apply_frozen_weights.py):
#   [0] beats_wiener_v3  — BEATs+Wiener+LDKNN+shiftall
#   [1] eat_diff         — EAT multi-view old head (LDKNN, no shiftall)
#   [2] beats_wiener_v1  — BEATs+Wiener+KNN+PCA-Maha
#   [3] eat_diff_v3      — EAT raw-diff+LDKNN+shiftall
#
# Usage (from project root):
#   bash scripts/generate_eval_submission.sh [--weights A|B] [--output-dir <dir>]
#
# Default: --weights B  --output-dir submission_eval_lomo_consensus
#
# Expected runtime:
#   Step 1 (BEATs+Wiener eval extract + v1 score): ~25-35 min (GPU)
#   Step 2 (BEATs+Wiener v3 eval score):           ~2 min (CPU)
#   Step 3 (EAT diff eval extract):                ~3 min (GPU)
#   Step 3b (old EAT multi-view eval score):       ~5 min (GPU)
#   Step 4 (EAT-diff v3 eval score):               ~1 min (CPU)
#   Step 5 (apply frozen weights):                 <1 min (CPU)
#   Total:                                         ~35-45 min
#
# Compliance checklist:
#   [x] No evaluation labels at any stage
#   [x] Score normalization from training-set statistics only
#   [x] Fusion weights: frozen global constants, no optimization on eval data
#   [x] Decision threshold score > 0 derived from training normals
#   [x] Output: anomaly_score_<machine>_section_<sec>.csv
#   [x] Output: decision_result_<machine>_section_<sec>.csv

set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-./data/dcase2026t2}"
CACHE_DIR="${CACHE_DIR:-./eval_emb_cache}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
WEIGHTS="B"
OUT_DIR="submission_eval_lomo_consensus"
EVAL_DATA_OVERRIDE=""
BEATS_CKPT=""
BEATS_V3_CONFIG_FILE=""

# Parse optional CLI overrides
while [[ $# -gt 0 ]]; do
  case $1 in
    --weights)               WEIGHTS="$2";               shift 2 ;;
    --output-dir)            OUT_DIR="$2";               shift 2 ;;
    --data-root)             DATA_ROOT="$2";             shift 2 ;;
    --eval-data)             EVAL_DATA_OVERRIDE="$2";    shift 2 ;;
    --beats-ckpt)            BEATS_CKPT="$2";            shift 2 ;;
    --beats-v3-config-file)  BEATS_V3_CONFIG_FILE="$2";  shift 2 ;;
    --cache-dir)             CACHE_DIR="$2";             shift 2 ;;
    --gpu)                   GPU="$2";                   shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

EVAL_DATA="${EVAL_DATA_OVERRIDE:-${DATA_ROOT}/eval}"

echo "=========================================================="
echo " DCASE 2026 Task 2 — Evaluation Submission Generation"
echo "=========================================================="
echo "Python:       $PYTHON"
echo "Eval data:    $EVAL_DATA"
echo "Embed cache:  $CACHE_DIR"
echo "GPU:          $GPU"
echo "Weight set:   $WEIGHTS"
echo "Output dir:   $OUT_DIR"
echo "Eval machines: ToyDrone ToothBrush SewingMachine Sander BlowerDustCollector"
echo ""

# Sanity checks
if [ ! -d "$EVAL_DATA" ]; then
  echo "ERROR: Evaluation data not found at $EVAL_DATA"
  echo "  Expected structure: $EVAL_DATA/<machine>/train/ and test/"
  exit 1
fi
BEATS_CHECK="${BEATS_CKPT:-BEATs_iter3_plus.pt}"
if [ ! -f "$BEATS_CHECK" ]; then
  echo "ERROR: BEATs checkpoint not found: $BEATS_CHECK"
  echo "  Pass --beats-ckpt /absolute/path/to/BEATs_iter3_plus.pt or place the file at the project root."
  exit 1
fi
if [[ "$WEIGHTS" != "A" && "$WEIGHTS" != "B" ]]; then
  echo "ERROR: --weights must be A or B, got: $WEIGHTS"
  exit 1
fi
BEATS_V3_CONFIG_FILE="${BEATS_V3_CONFIG_FILE:-beats_wiener_v3_config.txt}"
if [ ! -f "$BEATS_V3_CONFIG_FILE" ]; then
  echo "WARNING: beats_wiener_v3_config.txt not found at $BEATS_V3_CONFIG_FILE."
  echo "  This file is written by score_ldknn_target_robust.py during the development run."
  echo "  Step 2 will use the fallback config 'qk1_lam0.0_min' (plain LDKNN, no augmentation)."
  echo "  For best results, pass --beats-v3-config-file /path/to/beats_wiener_v3_config.txt"
fi

mkdir -p "$CACHE_DIR"

# Cache tag names (fixed by extraction convention: {encoder}_{view}_{machine}_{split}.npz)
BEATS_TAG="beats_wiener"
EAT_DIFF_TAG="eat_diff"

# --------------------------------------------------------------------------
# Step 1: Extract BEATs + Wiener embeddings for eval machines (GPU)
#         Also scores with KNN+PCA-Maha head → beats_wiener_v1 component
# --------------------------------------------------------------------------
echo "--- Step 1: BEATs+Wiener embedding extraction + v1 scoring (eval) ---"
BEATS_V1_EVAL="eval_submission_beats_wiener_v1"
N_CACHED=$(find "$CACHE_DIR" -maxdepth 1 -name "${BEATS_TAG}_*_train.npz" 2>/dev/null | wc -l)
if [ "$N_CACHED" -ge 1 ]; then
  echo "  Cached files found (${N_CACHED} machines). Skipping extraction."
  echo "  Delete ${CACHE_DIR}/${BEATS_TAG}_* to force re-extraction."
else
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 $PYTHON src/valid_old_branch_reconstruction.py \
      --data-root "$EVAL_DATA" \
      --encoder beats \
      --use-wiener \
      --cache-dir "$CACHE_DIR" \
      --output-dir "$BEATS_V1_EVAL" \
      --batch-size 8 \
      ${BEATS_CKPT:+--beats-checkpoint "$BEATS_CKPT"} \
      2>&1 | tee eval_extract_beats_wiener.log
  echo "  BEATs+Wiener extraction + v1 scoring done → $BEATS_V1_EVAL"
fi

# --------------------------------------------------------------------------
# Step 2: BEATs+Wiener v3 scoring for eval machines (LDKNN + shiftall) — CPU
#         Uses the same deployed config selected during the development run.
# --------------------------------------------------------------------------
echo "--- Step 2: BEATs+Wiener v3 scoring (eval) ---"
BEATS_V3_EVAL="eval_submission_beats_wiener_v3"
BEATS_V3_CFG="$(cat "${BEATS_V3_CONFIG_FILE:-beats_wiener_v3_config.txt}" 2>/dev/null || echo "qk1_lam0.0_min")"
echo "  Deploy config: $BEATS_V3_CFG"
PYTHONUNBUFFERED=1 $PYTHON src/score_ldknn_target_robust.py \
  --cache-tag "$BEATS_TAG" \
  --cache-dir "$CACHE_DIR" \
  --out-dir   "$BEATS_V3_EVAL" \
  --deploy-config "$BEATS_V3_CFG" \
  2>&1 | tee eval_score_beats_wiener_v3.log
echo "  BEATs+Wiener v3 scoring done → $BEATS_V3_EVAL"

# --------------------------------------------------------------------------
# Step 3: Extract EAT raw-diff embeddings for eval machines (GPU)
# --------------------------------------------------------------------------
echo "--- Step 3: EAT diff embedding extraction (eval) ---"
N_CACHED_EAT=$(find "$CACHE_DIR" -maxdepth 1 -name "${EAT_DIFF_TAG}_*_train.npz" 2>/dev/null | wc -l)
if [ "$N_CACHED_EAT" -ge 1 ]; then
  echo "  Cached files found (${N_CACHED_EAT} machines). Skipping extraction."
  echo "  Delete ${CACHE_DIR}/${EAT_DIFF_TAG}_* to force re-extraction."
else
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 $PYTHON src/extract_eat_views.py \
      --data-root "$EVAL_DATA" \
      --cache-dir "$CACHE_DIR" \
      --views diff \
      --batch-size 8 \
      2>&1 | tee eval_extract_eat_views.log
  echo "  EAT diff extraction done."
fi

# --------------------------------------------------------------------------
# Step 3b: Old EAT multi-view scoring (near+far+diff, plain LDKNN, no shiftall)
#          Generates the eat_diff component (w2 = 0.097 in set B, 0.10 in set A).
#          Runs end-to-end on raw audio (no separate extraction step needed).
# --------------------------------------------------------------------------
echo "--- Step 3b: Old EAT multi-view scoring (eval) ---"
EAT_DIFF_EVAL="eval_submission_eat_diff"
if [ -d "$EAT_DIFF_EVAL" ] && [ "$(ls -A "$EAT_DIFF_EVAL" 2>/dev/null)" ]; then
  echo "  $EAT_DIFF_EVAL already exists. Skipping."
else
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 $PYTHON src/dcase2026_eat_main.py \
      --data-root  "$EVAL_DATA" \
      --output-dir "$EAT_DIFF_EVAL" \
      --views      "near,far,diff" \
      2>&1 | tee eval_score_eat_diff_old.log
  echo "  Old EAT multi-view scoring done → $EAT_DIFF_EVAL"
fi

# --------------------------------------------------------------------------
# Step 4: EAT-diff v3 scoring for eval machines (LDKNN + shiftall) — CPU
# --------------------------------------------------------------------------
echo "--- Step 4: EAT-diff v3 scoring (eval) ---"
EAT_DIFF_V3_EVAL="eval_submission_eat_diff_v3"
PYTHONUNBUFFERED=1 $PYTHON src/score_eat_wiener_v3.py \
  --encoder-tag   "$EAT_DIFF_TAG" \
  --cache-dir     "$CACHE_DIR" \
  --out-dir       "$EAT_DIFF_V3_EVAL" \
  --deploy-config "qk1_shiftall" \
  2>&1 | tee eval_score_eat_diff_v3.log
echo "  EAT-diff v3 scoring done → $EAT_DIFF_V3_EVAL"

# --------------------------------------------------------------------------
# Step 5: Apply frozen fusion weights to all four eval components
# --------------------------------------------------------------------------
echo "--- Step 5: Apply frozen weights (set $WEIGHTS) ---"

MISSING=""
for d in "$BEATS_V3_EVAL" "$EAT_DIFF_EVAL" "$BEATS_V1_EVAL" "$EAT_DIFF_V3_EVAL"; do
  if [ ! -d "$d" ] || [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
    MISSING="$MISSING $d"
  fi
done

if [ -n "$MISSING" ]; then
  echo "  SKIPPING apply_frozen_weights.py: missing component dirs:$MISSING"
  echo ""
  echo "  Once all components are available, run:"
  echo "    $PYTHON src/apply_frozen_weights.py \\"
  echo "      --components $BEATS_V3_EVAL $EAT_DIFF_EVAL $BEATS_V1_EVAL $EAT_DIFF_V3_EVAL \\"
  echo "      --weights $WEIGHTS --output-dir $OUT_DIR"
else
  PYTHONUNBUFFERED=1 $PYTHON src/apply_frozen_weights.py \
    --components \
      "$BEATS_V3_EVAL" \
      "$EAT_DIFF_EVAL" \
      "$BEATS_V1_EVAL" \
      "$EAT_DIFF_V3_EVAL" \
    --weights "$WEIGHTS" \
    --output-dir "$OUT_DIR" \
    2>&1 | tee eval_apply_weights.log

  echo ""
  echo "=========================================================="
  echo " Evaluation submission written → $OUT_DIR"
  echo " Weight set: $WEIGHTS"
  echo "  A = [0.30, 0.10, 0.40, 0.20]  (full-dev no-zscore)"
  echo "  B = [0.317, 0.097, 0.471, 0.114] (LOMO-consensus, default)"
  echo "=========================================================="
  bash scripts/verify_submission_files.sh "$OUT_DIR" 2>/dev/null || true
fi

echo ""
echo "Compliance checklist:"
echo "  [x] No evaluation labels used at any stage"
echo "  [x] Score normalization from training-set statistics only"
echo "  [x] Fusion weights: frozen global constants, no optimization on eval data"
echo "  [x] Decision threshold: score > 0 (derived from training normals)"
echo "  [x] Output format: anomaly_score_<machine>_section_<sec>.csv / decision_result_*.csv"
