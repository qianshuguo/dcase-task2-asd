# Validity Notes — DCASE 2026 Task 2

This document explains why the system is first-shot-valid under the DCASE 2026
Task 2 evaluation protocol, and clarifies the distinction between development
reporting and evaluation submission.

---

## Train/test separation

- All memory banks (source and target) are built **exclusively from training audio**
  (the `train/` split of each machine directory)
- Test audio is only passed through the frozen encoder forward pass to obtain
  embeddings, then scored against the training banks — no training statistics are
  updated at test time
- **Score normalization**: the per-clip scoring scripts (`score_ldknn_target_robust.py`,
  `score_eat_wiener_v3.py`) compute z-score statistics from **training-set scores
  only** — test clip scores are normalized using train mean and std, not the test
  distribution
- The historical dev-best fusion script (`search_fusion_eat_diff_v3_fine.py`) also
  applied a second z-score per CSV at load time using the test clip distribution.
  This is transductive and was removed in the strict version
  (`search_fusion_eat_diff_v3_strict_lomo.py`). The evaluation submission pipeline
  uses the strict version.

---

## Label usage policy

Labels (anomaly/normal) are used **only** in two contexts:
1. **LOMO held-out evaluation** — computing AUC/pAUC/HM on the held-out machine
   after the weight selection step is complete; the held-out machine's labels are
   never seen by the selector
2. **Development metric reporting** — computing Omega / per-machine HM on the full
   development set for result tables

Labels are **never** used inside:
- Any scoring function or normalization
- The LOMO weight selector (`lomo_validate` asserts `heldout not in heldin`)
- The LDKNN scoring or `shiftall` augmentation
- Any hyperparameter selection loop
- The evaluation submission generation pipeline (`apply_frozen_weights.py`)

---

## Frozen fusion weights

Two frozen global weight sets are provided:

**Weight set A — full-dev no-zscore (competitive dev-selected)**
```
[0.30, 0.10, 0.40, 0.20]
= 0.30×beats_wiener_v3 + 0.10×eat_diff + 0.40×beats_wiener_v1 + 0.20×eat_diff_v3
```
Selected by maximising Omega over all 7 development machine labels (no transductive
z-score). Valid for reporting; the weight selection did use full development labels.

**Weight set B — LOMO-consensus (frozen evaluation candidate)**
```
[0.317, 0.097, 0.471, 0.114]
= 0.317×beats_wiener_v3 + 0.097×eat_diff + 0.471×beats_wiener_v1 + 0.114×eat_diff_v3
```
Derived from 7 per-fold LOMO best weights averaged and renormalised. Each fold's
weight was selected using held-in development machine labels only (never the
held-out machine's labels). The consensus itself was never exposed to any single
machine's labels as a held-out target.

Both weight sets are single global constants — identical for every machine type,
no per-machine branching.

---

## Development result tiers

| Tier | Value | Description |
|---|---|---|
| Historical dev-best | Omega 0.6277 | `search_fusion_eat_diff_v3_fine.py`; used transductive z-score; kept as record |
| Full-dev no-zscore | Omega 0.6256 | Weight A; no transductive normalization; selected with full dev labels |
| **Strict LOMO OOF avg HM** | **0.6147** | Per-fold held-out HM; strict dev generalization estimate |
| Strict LOMO OOF worst HM | 0.5604 | Fan held-out fold |
| LOMO-consensus dev Omega | 0.6235 | Weight B on full dev set; secondary reference, not OOF |

The strict LOMO out-of-fold (OOF) estimate (0.6147 avg / 0.5604 worst) is the
most honest development performance estimate. The LOMO-consensus dev Omega (0.6235)
is a secondary reference only — it is computed on the full development set using a
weight derived from development labels, so it is not out-of-fold.

---

## LOMO validation (firewall)

Leave-one-machine-type-out validation:
1. Hold out one machine type (e.g., fan)
2. Select the weight vector maximizing average HM on the **remaining 6 machines only**
3. Evaluate on the held-out machine — this evaluation is strictly one-directional
4. Repeat for each of the 7 machines; report avg and worst held-out HM

The firewall assertion in `search_fusion_with_valid_recon.py::lomo_validate` and
`search_fusion_eat_diff_v3_strict_lomo.py::lomo_strict`:
```python
assert heldout not in heldin
```
prevents any held-out signal from influencing weight selection.

---

## shiftall augmentation validity

The `shiftall` source→target mean-shift uses only:
- Training-set source embeddings (990 per machine)
- Training-set target embeddings (10 per machine)
- No labels (normal/anomaly labels are not read during augmentation)

The shift vector `target_mean − source_mean` is computed from training normals only
(all training clips are normal under the DCASE protocol).

---

## Leakage grep commands

Run these from the project root to verify zero label-leakage:

```bash
# No per-machine hyperparameter dicts
grep -rn "MACHINE_HPARAMS\|machine_hparams\|per_machine" \
    src/score_ldknn_target_robust.py src/score_eat_wiener_v3.py \
    src/search_fusion_eat_diff_v3_strict_lomo.py src/apply_frozen_weights.py

# No ACP or test-label optimization
grep -rn "acp\|acp_weight\|test_label\|y_true" \
    src/score_ldknn_target_robust.py src/score_eat_wiener_v3.py \
    src/search_fusion_eat_diff_v3_strict_lomo.py src/apply_frozen_weights.py

# No transductive z-score in eval pipeline
grep -n "s\.mean\|s\.std\|z-score\|zscore" src/apply_frozen_weights.py

# LOMO firewall assertion present
grep -n "assert.*heldout\|heldout not in" src/search_fusion_eat_diff_v3_strict_lomo.py

# roc_auc_score only in reporting/held-out eval (never in selector/scorer)
grep -n "roc_auc_score" src/search_fusion_with_valid_recon.py
```

All commands above the firewall check should return **zero matches**.

---

## Submission verification

```bash
# Historical dev-best (uses transductive z-score via SF.load_data):
python -c "
import search_fusion_with_valid_recon as SF
import numpy as np
d = SF.load_data(['submissions/submission_fusion_eat_diff_v3_best'])
print('Historical dev-best Omega:', SF.eval_omega(d, np.array([1.0])))
"  # Expected: 0.6277

# LOMO-consensus candidate (raw scores, no z-score):
python -c "
import search_fusion_eat_diff_v3_strict_lomo as SL
import search_fusion_with_valid_recon as SF
import numpy as np
d = SL.load_data_raw(['submissions/submission_fusion_eat_diff_v3_lomo_strict_dev'])
print('Consensus candidate Omega:', SF.eval_omega(d, np.array([1.0])))
"  # Expected: 0.6235
```

---

## What would make this invalid (not present here)

| Invalid pattern | Why invalid |
|---|---|
| `MACHINE_HPARAMS` dict with per-machine k/pca | per-machine tuning from dev/test performance |
| `acp_weight_optimization(..., y_true, ...)` | hill-climbs fusion weight on test labels |
| Per-machine ACP with `m_labels` | per-machine fusion fit on test labels |
| Min-max normalization over the test set | test-distribution-dependent |
| Per-CSV z-score at fusion load time (eval) | transductive; removed in strict pipeline |

None of these appear in the evaluation submission pipeline.
