# Current DCASE 2026 Task 2 Status

Official task:
https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring

## Task summary

- Noise-aware unsupervised anomalous sound detection.
- Train only on normal machine sounds.
- Handle source/target domain shift.
- Generalize to unseen machine types.
- No hyperparameter, threshold, fusion-weight, or model-selection tuning using anomalous test labels.
- Two-channel audio:
  - near mic: stronger target machine sound,
  - far mic: relatively stronger environmental noise and weaker direct machine sound.

## Current valid best fixed system

submission_fusion_5way_eat_views_refined_best

Omega = 0.57489

## Current robust/global leave-one policy

Omega approximately 0.5836

## Current oracle over candidate pool

Omega approximately 0.5992

This is not valid as final because it chooses the best config using dev labels.

## Old high-score branch

Old score: around 0.6249

Not valid as final because old_main.py used:
- MACHINE_HPARAMS,
- ACP fusion with test_labels,
- per-machine selection using dev test labels.

## Valid reusable old ideas

- Wiener/channel-2 denoising.
- BEATs/PANNs frozen encoders.
- KNN scoring.
- PCA-Mahalanobis scoring.
- Train-only score normalization.

## Invalid old ideas

- MACHINE_HPARAMS.
- ACP fusion optimized using test_labels.
- Per-machine weights selected from dev test labels.
- Threshold tuning using anomalous labels.

## Weak machines

Main weak machines:
- sliderEmu
- fan
- ToyCarEmu

Best candidate per weak machine:
- sliderEmu: submission_density_target3
- fan: submission_eat_diff
- ToyCarEmu: submission_density_target3

## Experiments already tried

- EAT-base: useful.
- EAT-large: worse.
- Adaptive channel view: improved EAT view but did not improve final fusion.
- Clean Wiener views: worse.
- Targeted 3-way fusion: no gain.
- 6/7-way adaptive fusion: no gain.
- More global fusion appears saturated.

## Current interpretation

Selection/fusion alone is likely saturated. The next useful direction should create a new candidate family:
- valid reconstruction of old Wiener + KNN/PCA-Mahalanobis branch,
- pseudo-anomaly calibration,
- source/target train-only calibration,
- supervised/metric fine-tuning using allowed labels only,
- better two-channel noise-reference processing.

## New valid best after Claude reconstruction

New best fixed dev system:
- submission_valid_recon_beats_wiener_k3pca256
- Omega = 0.5876

Improvement over previous best:
- previous: submission_fusion_5way_eat_views_refined_best, Omega = 0.57489
- gain: +0.0127

Method:
- BEATs encoder
- stereo Wiener/channel-2 noise-reference denoising
- cosine-KNN + PCA-Mahalanobis
- source/target separate banks
- score = min over domains
- train-only normalization
- global k = 3
- global pca_dims = 256

Validation:
- LOMO selected k=3, pca=256
- avg held-out HM = 0.5941
- worst held-out HM = 0.5338

Validity:
- no MACHINE_HPARAMS
- no ACP with test_labels
- no per-machine hyperparameter/fusion tuning
- labels only used for reporting metrics

## New valid best after LDKNN scoring-head ablation

Current main valid system:
- `submission_fusion_ldknn_best`
- Omega = 0.6043

Fusion:
- 0.40 × `submission_beats_wiener_v2_best`
- 0.42 × `submission_eat_diff`
- 0.18 × `submission_valid_recon_beats_wiener_k3pca256` / beats_wiener_v1

Why this works:
- LDKNN scoring on the cached BEATs+Wiener embeddings fixes the target-domain collapse caused by PCA-Mahalanobis on tiny 10-sample target banks.
- `submission_beats_wiener_v2_best` / LDKNN rescues sliderEmu.
- `submission_eat_diff` covers fan, where standalone LDKNN regressed.
- beats_wiener_v1 stabilizes the global fusion.

Important results:
- Phase 2 system: 0.60 × beats_wiener + 0.40 × eat_diff, Omega = 0.5931
- Phase 3 system: 0.50 × beats_wiener + 0.38 × eat_diff + 0.12 × density_target3, Omega = 0.5938
- LDKNN standalone: Omega = 0.5935, LOMO avg HM = 0.6023, but fan regression
- LDKNN 3-way fusion: Omega = 0.6043, LOMO avg HM = 0.5998, LOMO worst HM = 0.5009

Per-machine highlights:
- sliderEmu HM improved strongly with LDKNN: 0.5333 → 0.5774 standalone LDKNN
- LDKNN standalone hurt fan, so final system keeps EAT diff in the fusion
- final fusion balances sliderEmu, fan, and valveEmu better than previous systems

Validity:
- All weights are global constants.
- No per-machine tuning.
- No label-based gating.
- No threshold tuning with anomalous labels.
- No per-machine candidate selection using test labels.
- LOMO firewall asserted.
- Labels are used only for reporting or held-out evaluation.
- Leakage greps clean.

New files/folders:
- `score_ablation_beats_wiener.py`
- `search_fusion_ldknn.py`
- `submission_beats_wiener_v2_best/`
- `submission_fusion_ldknn_best/`

Current interpretation:
- Broad fusion over existing candidates is saturated.
- The real new mechanism was replacing the fragile PCA-Mahalanobis target-bank head with LDKNN.
- Next rational direction is not more broad fusion, but either:
  1. target-domain augmentation/balancing in embedding space,
  2. fan/worst-fold floor improvement,
  3. new backbone such as M2D/M2D-CLAP/SSLAM/Dasheng/HuBERT,
  4. pseudo-anomaly or synthetic anomaly calibration.

## New valid best after Phase 5: target-shift LDKNN v3

Current main valid system:
- `submission_fusion_ldknn_v3_best`
- Omega = 0.6214
- LOMO avg HM = 0.6210
- LOMO worst HM = 0.5599

Fusion:
- 0.64 × `submission_beats_wiener_v3_best`
- 0.14 × `submission_eat_diff`
- 0.22 × `submission_valid_recon_beats_wiener_k3pca256` / beats_wiener_v1

Previous valid best:
- `submission_fusion_ldknn_best`
- Omega = 0.6043

Gain:
- +0.0171 Omega over previous best
- LOMO worst improved from 0.5009 to 0.5599

Key mechanism:
- Source-to-target mean-shift augmentation in embedding space.
- Compute `target_mean - source_mean` using train-normal embeddings only.
- Translate all 990 source-domain normal embeddings by this shift.
- Renormalize shifted source embeddings.
- Add shifted source embeddings to the 10-sample target memory bank.
- Score with LDKNN.

Why it works:
- Fixes the tiny 10-sample target-bank instability.
- Rescues target-domain collapse, especially sliderEmu and ToyCarEmu.
- `submission_eat_diff` remains useful for fan.
- beats_wiener_v1 stabilizes the final global fusion.

Important results:
- shiftall standalone: Omega = 0.6108
- final v3 fusion: Omega = 0.6214
- LOMO avg HM ≈ full-dev Omega, suggesting low overfit gap
- every machine HM is now at least approximately 0.56

Validity:
- train-normal embeddings only
- no test labels
- no per-machine tuning
- no label-based gating
- no threshold tuning with anomalous labels
- global constants only
- LOMO firewall asserted
- leakage greps clean
- final score verified from on-disk submission CSV artifacts

Bug lesson:
- Always verify written submission CSVs independently.
- A previous guard `n_aug <= 0` silently skipped shiftall augmentation and caused a mislabeled result.
- Final v3 standalone and fusion scores were re-generated and verified from written CSVs.

New files/folders:
- `score_ldknn_target_robust.py`
- `search_fusion_ldknn_v3.py`
- `submission_beats_wiener_v3_best/`
- `submission_fusion_ldknn_v3_best/`

Current interpretation:
- Broad fusion over current candidates is saturated again.
- The biggest remaining bottleneck is likely representation-level, especially fan.
- Next rational direction is Plan C: new frozen backbone feasibility audit, for example M2D, M2D-CLAP, SSLAM, Dasheng, HuBERT, or EAT+Wiener+LDKNN v3.

## New valid best after EAT-diff-v3 constrained fusion

Current main valid system:
- `submission_fusion_eat_diff_v3_best`
- Omega = 0.6277
- LOMO avg HM = 0.6229
- LOMO worst HM = 0.5640

Fusion:
- 0.46 × `submission_beats_wiener_v3_best`
- 0.08 × `submission_eat_diff`
- 0.22 × `submission_valid_recon_beats_wiener_k3pca256` / beats_wiener_v1
- 0.24 × `submission_eat_diff_v3_best`

Previous valid best:
- `submission_fusion_ldknn_v3_best`
- Omega = 0.6214
- LOMO avg HM = 0.6210
- LOMO worst HM = 0.5599

Why this is kept:
- Full-dev Omega improved by +0.0063.
- LOMO avg improved by +0.0019.
- LOMO worst improved by +0.0041.
- All three gates passed.
- Fan HM improved from 0.5604 to 0.6047.
- Fan is no longer the bottleneck.

Important lesson:
- EAT diff-v3 is the first standalone branch with reasonable fan source and target AUC.
- Near-far diff plus shiftall LDKNN is a genuinely useful complementary signal.
- Broad CLAP/PANNs fusion was rejected.
- Only constrained fusion with a proven fan-improving branch was accepted.

Validity:
- global weights only
- no per-machine tuning
- no label-based gating
- no threshold tuning with anomalous labels
- no test-label-based model selection
- verified from written CSV artifacts
- leakage grep clean

## New valid best after EAT-diff-v3 constrained fusion

Current main valid system:
- `submission_fusion_eat_diff_v3_best`
- Omega = 0.6277
- LOMO avg HM = 0.6229
- LOMO worst HM = 0.5640

Fusion:
- 0.46 × `submission_beats_wiener_v3_best`
- 0.08 × `submission_eat_diff`
- 0.22 × `submission_valid_recon_beats_wiener_k3pca256` / beats_wiener_v1
- 0.24 × `submission_eat_diff_v3_best`

Previous valid best:
- `submission_fusion_ldknn_v3_best`
- Omega = 0.6214
- LOMO avg HM = 0.6210
- LOMO worst HM = 0.5599

Why this is kept:
- Full-dev Omega improved by +0.0063.
- LOMO avg improved by +0.0019.
- LOMO worst improved by +0.0041.
- All three gates passed.
- Fan HM improved from 0.5604 to 0.6047.
- Fan is no longer the bottleneck.

Important lesson:
- EAT diff-v3 is the first standalone branch with reasonable fan source and target AUC.
- Near-far diff plus shiftall LDKNN is a genuinely useful complementary signal.
- Broad CLAP/PANNs fusion was rejected.
- Only constrained fusion with a proven fan-improving branch was accepted.

Validity:
- global weights only
- no per-machine tuning
- no label-based gating
- no threshold tuning with anomalous labels
- no test-label-based model selection
- verified from written CSV artifacts
- leakage grep clean
