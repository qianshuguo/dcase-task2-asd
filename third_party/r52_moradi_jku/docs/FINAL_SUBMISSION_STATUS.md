# Final Submission Status — DCASE 2026 Task 2

**Generated**: 2026-06-06

---

## Primary official submission

**File**: `submissions/eval_lomo_consensus_B.zip`
**Weight set B** (LOMO-consensus, frozen evaluation candidate):
```
[0.317, 0.097, 0.471, 0.114]
= 0.317 × beats_wiener_v3  +  0.097 × eat_diff  +  0.471 × beats_wiener_v1  +  0.114 × eat_diff_v3
```
Dev Omega (full-dev, not OOF): 0.6235
Strict LOMO OOF avg HM: 0.6147 | worst HM: 0.5604

## Backup submission

**File**: `submissions/eval_fulldev_nozscore_A.zip`
**Weight set A** (full-dev no-zscore, competitive dev-selected):
```
[0.30, 0.10, 0.40, 0.20]
= 0.30 × beats_wiener_v3  +  0.10 × eat_diff  +  0.40 × beats_wiener_v1  +  0.20 × eat_diff_v3
```
Dev Omega (full-dev): 0.6256

---

## Evaluation machines

| Machine | anomaly_score CSV | decision_result CSV | Rows |
|---|---|---|---|
| ToyDrone | anomaly_score_ToyDrone_section_00.csv | decision_result_ToyDrone_section_00.csv | 200 |
| ToothBrush | anomaly_score_ToothBrush_section_00.csv | decision_result_ToothBrush_section_00.csv | 200 |
| SewingMachine | anomaly_score_SewingMachine_section_00.csv | decision_result_SewingMachine_section_00.csv | 200 |
| Sander | anomaly_score_Sander_section_00.csv | decision_result_Sander_section_00.csv | 200 |
| BlowerDustCollector | anomaly_score_BlowerDustCollector_section_00.csv | decision_result_BlowerDustCollector_section_00.csv | 200 |

**Total per submission**: 5 anomaly_score CSVs + 5 decision_result CSVs = 10 files, 200 rows each.

---

## Development result tiers (for context)

| Tier | Value | Notes |
|---|---|---|
| Historical dev-best | Omega 0.6277 | `submission_fusion_eat_diff_v3_best`; **uses transductive z-score; not strict-clean** |
| Full-dev no-zscore | Omega 0.6256 | Weight A; no transductive norm; selected with all 7 dev labels |
| **Strict LOMO OOF avg HM** | **0.6147** | Per-fold held-out HM; strict development estimate |
| Strict LOMO OOF worst HM | 0.5604 | Fan held-out fold |
| LOMO-consensus dev Omega | 0.6235 | Weight B on full dev; secondary/reference, **not OOF** |

---

## Evaluation pipeline compliance

| Check | Status |
|---|---|
| No evaluation labels used at any stage | ✓ |
| No evaluation test score distribution used for normalization | ✓ |
| Score normalization from training-set statistics only | ✓ |
| Fusion weights are frozen global constants | ✓ |
| No per-machine tuning, no MACHINE_HPARAMS | ✓ |
| No label-based gating | ✓ |
| Decision threshold = score > 0 (train-derived) | ✓ |
| No per-CSV z-score in apply_frozen_weights.py | ✓ |
| Train-only memory banks and shiftall augmentation | ✓ |
| LOMO firewall (assert heldout not in heldin) | ✓ |

---

## Four-component fusion

Scores are loaded from per-component CSVs, weighted and summed, then thresholded:

| Component | Script | Method |
|---|---|---|
| beats_wiener_v3 | `score_ldknn_target_robust.py` | BEATs + Wiener + LDKNN + shiftall |
| eat_diff | `dcase2026_eat_main.py` | EAT multi-view (near+far+diff), plain LDKNN |
| beats_wiener_v1 | `valid_old_branch_reconstruction.py` | BEATs + Wiener + KNN + PCA-Maha |
| eat_diff_v3 | `score_eat_wiener_v3.py` | EAT raw-diff + LDKNN + shiftall |

Final fusion step: `src/apply_frozen_weights.py`
No z-score normalization at fusion time — each component uses train-only z-scores internally.

---

## What is NOT in this package

- Raw DCASE 2026 Task 2 audio data (download from DCASE website / Zenodo)
- Pretrained encoder weights (`BEATs_iter3_plus.pt`, EAT HuggingFace checkpoint)
- Embedding caches (`.npz` files)
- Large intermediate experiment outputs
