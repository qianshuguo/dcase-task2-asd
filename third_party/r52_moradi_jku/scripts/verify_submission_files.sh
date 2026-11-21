#!/usr/bin/env bash
# verify_submission_files.sh
#
# Verifies that a DCASE 2026 Task 2 submission folder is complete and non-empty.
#
# Usage:
#   bash scripts/verify_submission_files.sh [submission_folder]
#   bash scripts/verify_submission_files.sh submission_fusion_eat_diff_v3_best
#
# Default folder: submission_fusion_eat_diff_v3_best (final best)

FOLDER="${1:-submission_fusion_eat_diff_v3_best}"
MACHINES=(ToyCar ToyCarEmu bearingEmu fan gearboxEmu sliderEmu valveEmu)
PASS=0
FAIL=0

echo "=== Verifying: $FOLDER ==="

# 1. Folder exists
if [ ! -d "$FOLDER" ]; then
  echo "FAIL: folder '$FOLDER' does not exist"
  exit 1
fi
echo "OK: folder exists"

# 2. Total CSV count
TOTAL=$(ls "$FOLDER"/*.csv 2>/dev/null | wc -l)
if [ "$TOTAL" -eq 14 ]; then
  echo "OK: 14 CSVs found"
  ((PASS++))
else
  echo "FAIL: expected 14 CSVs, found $TOTAL"
  ((FAIL++))
fi

# 3. Check per-machine files
for m in "${MACHINES[@]}"; do
  ASCORE="$FOLDER/anomaly_score_${m}_section_00.csv"
  DECIS="$FOLDER/decision_result_${m}_section_00.csv"

  if [ -f "$ASCORE" ]; then
    LINES=$(wc -l < "$ASCORE")
    if [ "$LINES" -ge 100 ]; then
      echo "OK: anomaly_score_${m}_section_00.csv ($LINES lines)"
      ((PASS++))
    else
      echo "FAIL: anomaly_score_${m}_section_00.csv too short ($LINES lines)"
      ((FAIL++))
    fi
  else
    echo "FAIL: missing anomaly_score_${m}_section_00.csv"
    ((FAIL++))
  fi

  if [ -f "$DECIS" ]; then
    LINES=$(wc -l < "$DECIS")
    if [ "$LINES" -ge 100 ]; then
      echo "OK: decision_result_${m}_section_00.csv ($LINES lines)"
      ((PASS++))
    else
      echo "FAIL: decision_result_${m}_section_00.csv too short ($LINES lines)"
      ((FAIL++))
    fi
  else
    echo "FAIL: missing decision_result_${m}_section_00.csv"
    ((FAIL++))
  fi
done

# 4. Check no empty files
EMPTY=$(find "$FOLDER" -name "*.csv" -empty | wc -l)
if [ "$EMPTY" -eq 0 ]; then
  echo "OK: no empty CSV files"
  ((PASS++))
else
  echo "FAIL: $EMPTY empty CSV files found:"
  find "$FOLDER" -name "*.csv" -empty
  ((FAIL++))
fi

echo ""
echo "=== Result: $PASS checks passed, $FAIL failed ==="
if [ "$FAIL" -eq 0 ]; then
  echo "SUBMISSION VALID"
  exit 0
else
  echo "SUBMISSION INCOMPLETE — fix above failures"
  exit 1
fi
