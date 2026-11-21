# Strict Validity Notes — DCASE 2026 Task 2

This document describes the compliance review performed on the submission system,
the issues found, the fixes applied, and the two-tier result reporting.

---

## Two-tier result reporting

| Tier | Metric | Value | Description |
|---|---|---|---|
| Full-dev (label-optimised) | Omega | **0.6256** | Weight selected using all 7 dev machine labels; for comparison only |
| Full-dev (label-optimised, w/ z-score) | Omega | 0.6277 | Same but with transductive z-scoring; kept as historical record |
| Strict OOF avg HM | — | **0.6147** | Per-fold held-out HM; strict development estimate |
| Strict OOF worst HM | — | **0.5604** | Worst per-fold held-out HM |
| Consensus dev Omega (secondary/reference) | Omega | 0.6235 | Full-dev under LOMO-consensus weight; NOT out-of-fold |

**Primary strict estimate**: OOF avg HM = 0.6147, OOF worst HM = 0.5604.

**Development labels** (anomaly/normal) may be used for development reporting under the
DCASE rules. Evaluation labels are unavailable and must not be used.

---

## Issues found and fixes applied

### Issue 1 — Transductive z-scoring in `load_data()` (fixed)

**File**: `search_fusion_with_valid_recon.py`, line ~81

```python
# Original (transductive):
s = df["score"].values
df["score"] = (s - s.mean()) / (s.std() + 1e-12)
```

Each anomaly-score CSV was z-scored using the mean and standard deviation of that
CSV's test-clip score distribution. The test set includes both normal and anomalous
clips; the z-score therefore depends on the anomaly score distribution, which is
unavailable at evaluation time.

**Fix**: `load_data_raw()` in `search_fusion_eat_diff_v3_strict_lomo.py` omits this
step. Scores from the scoring scripts (`score_ldknn_target_robust.py`,
`score_eat_wiener_v3.py`) are already train-normalised z-scores, making each
run's scores comparable without a second normalisation pass.

**Effect on full-dev Omega**: −0.0021 (0.6277 → 0.6256).
**Effect on OOF avg HM**: −0.0082 (0.6229 → 0.6147).

The full-dev optimal weight also shifted: `[0.46, 0.08, 0.22, 0.24]` →
`[0.30, 0.10, 0.40, 0.20]`. Removing z-scoring makes the v1
(BEATs+Wiener+PCA-Maha, submission_valid_recon_beats_wiener_k3pca256) component
more competitive since its train-normalised scores are on a compatible scale with
the LDKNN z-scores.

---

### Issue 2 — Full-dev weight selection presented as LOMO (fixed in labelling)

**File**: `search_fusion_eat_diff_v3_fine.py`, `best_constrained()`

`best_constrained()` maximises `eval_omega()` over all 7 development machine
labels. This is valid for development comparison but should NOT be presented as a
LOMO or out-of-fold estimate.

**Fix**: `search_fusion_eat_diff_v3_strict_lomo.py` clearly separates:
- **Tier 1 (full-dev)**: weight from `best_constrained_fulldev()` — labeled
  "label-optimised, for comparison only"
- **Tier 2 (strict LOMO)**: per-fold weight from held-in machines only — labeled
  "strict development estimate"

The submission `submission_fusion_eat_diff_v3_lomo_strict_dev/` is written with
the LOMO-consensus weight, not the full-dev weight.

---

### Issue 3 — All-machine HM tie-break in scoring scripts (fixed)

**Files**: `score_ldknn_target_robust.py` line 234, `score_eat_wiener_v3.py` line 122

```python
# Original (used all-machine HM including held-out machines as tie-break):
deploy = max(cfgs, key=lambda c: (chosen.get(c.name, 0),
                                  float(np.nanmean([rep[c.name][m]["hm"] for m in MACHINES]))))

# Fixed (deterministic config-order tie-break):
deploy = max(cfgs, key=lambda c: (chosen.get(c.name, 0), -cfgs.index(c)))
```

The primary sort key (`chosen` count = how many LOMO folds selected this config)
is unchanged. The tie-break now uses config order (earlier config preferred on tie)
rather than all-machine mean HM. This does not change the already-written
submission folders; it only affects future runs of those scoring scripts.

---

## LOMO-consensus global weight

The consensus weight is the mean of the 7 per-fold best weight vectors, clipped
to ≥ 0 and renormalised:

```
consensus_w = mean([fold_w_ToyCar, ..., fold_w_valveEmu])
            = [0.317, 0.097, 0.471, 0.114]
            ≈  0.32×beats_v3 + 0.10×eat_diff + 0.47×v1 + 0.11×eat_diff_v3
```

**Derivation**: each per-fold weight was selected using held-in development
labels only (the held-out machine's labels were never seen during selection).
The consensus is derived from these per-fold selections.

**Caution**: the full-dev Omega reported under this consensus weight (0.6235) is
NOT out-of-fold. It is a secondary/reference metric on the full development set.
Development labels were used indirectly (via per-fold held-in selection) to derive
the consensus weight. Do not interpret 0.6235 as a held-out estimate.

**Per-fold held-out HMs** (OOF, the strict estimate):

| Held-out | Fold weights | HM |
|---|---|---|
| ToyCar | [0.62, 0.22, 0.00, 0.16] | 0.6231 |
| ToyCarEmu | [0.14, 0.04, 0.72, 0.10] | 0.5890 |
| bearingEmu | [0.14, 0.04, 0.72, 0.10] | 0.6229 |
| fan | [0.66, 0.24, 0.10, 0.00] | 0.5604 ← worst |
| gearboxEmu | [0.14, 0.04, 0.72, 0.10] | 0.5757 |
| sliderEmu | [0.14, 0.04, 0.72, 0.10] | 0.5831 |
| valveEmu | [0.38, 0.06, 0.32, 0.24] | 0.7485 |
| **OOF avg** | — | **0.6147** |
| **OOF worst** | — | **0.5604** |

Note the high variance in fold weights: most folds prefer heavy v1
(PCA-Maha, 0.72), while ToyCar and fan folds prefer heavy beats_v3 (0.62/0.66).
This means no single global weight generalises uniformly; the consensus is a
reasonable compromise but the OOF avg HM (0.6147) reflects this variability.

---

## Submission folders

| Folder | Weight source | Dev Omega | Description |
|---|---|---|---|
| `submission_fusion_eat_diff_v3_best/` | Full-dev optimised (with z-score) | 0.6277 | Current best; historical record |
| `submission_fusion_eat_diff_v3_lomo_strict_dev/` | LOMO-consensus | 0.6235 | Strict compliance candidate |

The `submission_fusion_eat_diff_v3_best/` folder is **not modified**. It remains
the highest full-dev Omega result for development comparison.

For official evaluation submission, use frozen global weights applied to the
evaluation dataset embeddings — do not use evaluation score distributions
to determine any threshold, normalisation, or weight.

---

## Leakage grep commands

```bash
# Verify no per-machine tuning, ACP, or test-label use in the strict script:
grep -n "MACHINE_HPARAMS\|acp\|test_label\|y_true\|per_machine" \
    src/search_fusion_eat_diff_v3_strict_lomo.py
# Expected: 0 matches

# Verify LOMO firewall assertion present:
grep -n "assert.*heldout\|heldout not in" \
    src/search_fusion_eat_diff_v3_strict_lomo.py
# Expected: 1 match

# Verify z-score line absent from load_data_raw:
grep -n "s\.mean\|s\.std\|z-score" \
    src/search_fusion_eat_diff_v3_strict_lomo.py
# Expected: 0 matches (the function comment mentions z-score but no code uses it)
```
