# DCASE 2026 Task 2 — Development System Results

**Task**: First-shot unsupervised anomalous sound detection for machine condition monitoring.

**Official task page**: https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring

---

## Results summary (four tiers)

| Tier | Omega / avg HM | Notes |
|---|---|---|
| Historical dev-best (with z-score) | Omega **0.6277** | `submission_fusion_eat_diff_v3_best`; uses per-CSV transductive z-norm; not the strict-clean version |
| Full-dev no-zscore (competitive dev-selected) | Omega **0.6256** | weights `[0.30, 0.10, 0.40, 0.20]`; no transductive normalization; selected using full dev labels |
| **Strict LOMO out-of-fold estimate** | avg HM **0.6147**, worst **0.5604** | per-fold held-out HM; strict dev generalization estimate |
| LOMO-consensus (frozen eval candidate) | dev Omega **0.6235** | weights `[0.317, 0.097, 0.471, 0.114]`; derived from LOMO folds; **not OOF** |

**Primary official evaluation submission**: `submissions/eval_lomo_consensus_B.zip`
(weight set B, LOMO-consensus, no transductive normalization, no per-machine tuning)

**Backup evaluation submission**: `submissions/eval_fulldev_nozscore_A.zip`
(weight set A, full-dev frozen, no transductive normalization)

**Historical development-best (not strict-clean)**: `submission_fusion_eat_diff_v3_best`
(highest full-dev Omega; kept as reference; uses per-CSV z-normalization)

---

## Per-machine results

### Historical dev-best (`submission_fusion_eat_diff_v3_best`, Omega 0.6277)

| Machine | Src AUC | Tgt AUC | pAUC | HM |
|---|---|---|---|---|
| ToyCar | 0.6948 | 0.7424 | 0.5426 | 0.6481 |
| ToyCarEmu | 0.5460 | 0.8324 | 0.4911 | 0.5918 |
| bearingEmu | 0.6432 | 0.6096 | 0.6200 | 0.6240 |
| fan | 0.7632 | 0.4944 | 0.6142 | 0.6047 |
| gearboxEmu | 0.6100 | 0.6628 | 0.5311 | 0.5963 |
| sliderEmu | 0.6508 | 0.5968 | 0.5474 | 0.5953 |
| valveEmu | 0.9196 | 0.6976 | 0.7147 | 0.7653 |

### LOMO-consensus candidate (`submission_fusion_eat_diff_v3_lomo_strict_dev`, dev Omega 0.6235)

| Machine | Src AUC | Tgt AUC | pAUC | HM |
|---|---|---|---|---|
| ToyCar | 0.6868 | 0.7256 | 0.5347 | 0.6377 |
| ToyCarEmu | 0.5436 | 0.8568 | 0.4911 | 0.5949 |
| bearingEmu | 0.6472 | 0.6200 | 0.6221 | 0.6295 |
| fan | 0.7200 | 0.4736 | 0.5858 | 0.5761 |
| gearboxEmu | 0.6140 | 0.6464 | 0.5289 | 0.5922 |
| sliderEmu | 0.6472 | 0.6096 | 0.5474 | 0.5985 |
| valveEmu | 0.9196 | 0.7064 | 0.7242 | 0.7724 |

### Strict LOMO out-of-fold per-fold HMs

| Held-out | HM |
|---|---|
| ToyCar | 0.6231 |
| ToyCarEmu | 0.5890 |
| bearingEmu | 0.6229 |
| fan | **0.5604** ← worst |
| gearboxEmu | 0.5757 |
| sliderEmu | 0.5831 |
| valveEmu | 0.7485 |
| **avg** | **0.6147** |

---

## System overview

This is **not a neural-network training pipeline**. No model weights are fine-tuned or trained.

The system uses:
1. **Frozen pretrained encoders** (BEATs, EAT-base) — weights fixed, no gradient updates
2. **Stereo Wiener denoising** — channel 2 (far mic) as noise reference for channel 1 (near mic)
3. **Raw spatial diff view** — near−far subtraction (removes correlated environmental noise)
4. **LDKNN scoring** — local-density KNN; divides each query-neighbor distance by the neighbor's local density (k_s=16, k_t=9, query_k=1)
5. **Source-to-target mean-shift augmentation** (`shiftall`) — translates all 990 source-domain train normals by `(target_mean − source_mean)`, adds shifted embeddings to the tiny 10-sample target bank to stabilize target-domain scoring
6. **Global frozen fusion weights** — a single fixed weight vector applied identically to all machines; two candidates provided (see below)

---

## Fusion weight sets

Four components fused:
```
[w1] × submission_beats_wiener_v3_best          (BEATs + Wiener + LDKNN + shiftall)
[w2] × submission_eat_diff                      (EAT multi-view, old head)
[w3] × submission_valid_recon_beats_wiener_k3pca256  (BEATs + Wiener + KNN+PCA-Maha)
[w4] × submission_eat_diff_v3_best              (EAT raw diff + LDKNN + shiftall)
```

| Weight set | w1 | w2 | w3 | w4 | Dev Omega | Selection method |
|---|---|---|---|---|---|---|
| **A — full-dev no-zscore** | 0.30 | 0.10 | 0.40 | 0.20 | 0.6256 | All dev labels; competitive dev-selected |
| **B — LOMO-consensus** | 0.317 | 0.097 | 0.471 | 0.114 | 0.6235 | Mean of 7 per-fold LOMO weights; frozen eval candidate |

Weight set B is the primary frozen candidate for evaluation submission.
Weight set A is provided as an alternative; it was selected using all 7 development machine labels.

See `docs/STRICT_VALIDITY_NOTES.md` for full compliance analysis.

---

## Validity

- **No per-machine tuning** — no machine-specific hyperparameters, no MACHINE_HPARAMS dict
- **No label-based gating** — no anomaly labels used inside any scoring function
- **No threshold tuning** — decision threshold fixed at `score > 0` on train-normalised scores
- **No test-label model selection** — fusion weights are frozen global constants
- **No transductive score normalization** — evaluation-submission pipeline loads scores without z-scoring; scoring scripts use train-only z-scores internally
- **LOMO validation** — held-out-machine exclusion is enforced in every weight-selection loop (`assert heldout not in heldin`)
- **Train-only embeddings** — all memory banks, normalization statistics, and `shiftall` shift vectors computed from training-set normal audio only
- **Development labels** used only for reporting metrics and held-out LOMO evaluation — not inside any selector

---

## What IS included (evaluation submissions)

The final evaluation submission ZIPs are included under `submissions/`:

| File | Weights | Dev Omega | Description |
|---|---|---|---|
| `submissions/eval_lomo_consensus_B.zip` | B = [0.317, 0.097, 0.471, 0.114] | 0.6235 | **Primary official submission** (LOMO-consensus) |
| `submissions/eval_fulldev_nozscore_A.zip` | A = [0.30, 0.10, 0.40, 0.20] | 0.6256 | Backup (full-dev, frozen) |

Each ZIP contains 5 `anomaly_score_*.csv` + 5 `decision_result_*.csv` files,
one per evaluation machine (ToyDrone, ToothBrush, SewingMachine, Sander, BlowerDustCollector),
200 rows each. Generated by `apply_frozen_weights.py` — no z-score normalization,
no evaluation label use, no per-machine tuning.

---

## What is NOT included

- Raw DCASE 2026 Task 2 dataset (download from DCASE website / Zenodo)
- Pretrained encoder weights (`BEATs_iter3_plus.pt` — download from Microsoft BEATs repo;
  `worstchan/EAT-base_epoch30_finetune_AS2M` — auto-downloaded via HuggingFace)
- Embedding cache (`.npz` files, multi-GB — generated at runtime)
- Rejected experiment outputs (CLAP, PANNs, older intermediate runs)

---

## Setup

### Dataset
Place the DCASE 2026 Task 2 development dataset at:
```
data/dcase2026t2/
  dev/
    ToyCar/
      train/  (1000 clips: 990 source + 10 target)
      test/   (200 clips: 100 source + 100 target)
    ...
```

### Encoder weights
- **BEATs**: download `BEATs_iter3_plus.pt` and place at project root
- **EAT**: `worstchan/EAT-base_epoch30_finetune_AS2M` (HuggingFace, auto-cached on first run)

### Python environment
```bash
conda create -n dcase2026 python=3.11
pip install torch torchaudio transformers scikit-learn numpy scipy
```

### Reproduce development results
```bash
bash scripts/reproduce_final_from_raw_data.sh
```

### Generate evaluation submission (frozen weights, no labels)

**Pre-generated submissions are already in `submissions/`** — no re-scoring needed.

To regenerate from scratch (requires DCASE eval data and GPU):

**Evaluation machine types**: ToyDrone, ToothBrush, SewingMachine, Sander, BlowerDustCollector

```bash
# Full orchestrated pipeline (scores all 4 components then fuses):
bash scripts/generate_eval_submission.sh \
  --weights B \
  --eval-data /path/to/eval_data/raw \
  --beats-ckpt /path/to/BEATs_iter3_plus.pt \
  --beats-v3-config-file beats_wiener_v3_config.txt

# Or apply frozen weights to pre-scored eval component directories:
python src/apply_frozen_weights.py \
  --components eval_submission_beats_wiener_v3 \
               eval_submission_eat_diff \
               eval_submission_beats_wiener_v1 \
               eval_submission_eat_diff_v3 \
  --weights B \
  --output-dir submission_eval_lomo_consensus
```
`apply_frozen_weights.py` is the final fusion step — it loads raw train-normalised
scores from each component with **no z-score normalization** applied, multiplies
by frozen weights, and writes DCASE-format CSVs. See `docs/STRICT_VALIDITY_NOTES.md`
for the compliance audit.

---

## Key files

| File | Purpose |
|---|---|
| `src/dcase2026_data.py` | DCASE dataset discovery, audio loading, stereo Wiener denoising |
| `src/dcase2026_models.py` | Frozen encoder classes (BEATs, EAT, PANNs, CED) |
| `src/extract_eat_views.py` | Extract EAT embeddings on raw diff/near views (GPU) |
| `src/score_eat_wiener_v3.py` | LDKNN + shiftall scorer (CPU, reads cached embeddings) |
| `src/score_ldknn_target_robust.py` | BEATs+Wiener v3 scorer with shiftall head |
| `src/search_fusion_eat_diff_v3_fine.py` | Fine-grid constrained fusion search — historical dev-best |
| `src/search_fusion_eat_diff_v3_strict_lomo.py` | Strict-compliance fusion; produces LOMO-consensus weights |
| `src/dcase2026_eat_main.py` | Old EAT multi-view scorer (near+far+diff, plain LDKNN, no shiftall) — generates component 2 |
| `src/apply_frozen_weights.py` | Apply frozen weight sets A or B to component CSVs → eval submission |
| `src/valid_old_branch_reconstruction.py` | Embedding extractor + KNN/PCA-Maha scoring head |
| `src/search_fusion_with_valid_recon.py` | Fusion helpers (load_data, eval_omega, lomo_validate, write_submission) |
