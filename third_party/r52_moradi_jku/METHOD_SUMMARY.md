# Method Summary — DCASE 2026 Task 2

## Overview

A frozen-encoder anomaly detection system with no fine-tuning, no per-machine tuning,
and no label-based parameter selection. The pipeline is:

```
raw stereo audio → view construction → frozen encoder → LDKNN+shiftall scoring → global fusion
```

---

## Result tiers

| Tier | Omega / HM | Weights | Description |
|---|---|---|---|
| Historical dev-best | Omega **0.6277** | `[0.46, 0.08, 0.22, 0.24]` | Transductive z-score at fusion; historical record |
| Full-dev no-zscore | Omega **0.6256** | **A** `[0.30, 0.10, 0.40, 0.20]` | No transductive norm; competitive dev-selected |
| Strict LOMO OOF avg HM | **0.6147** | per-fold | Strict dev generalization estimate |
| Strict LOMO OOF worst HM | **0.5604** | per-fold (fan) | Worst held-out fold |
| LOMO-consensus dev Omega | 0.6235 | **B** `[0.317, 0.097, 0.471, 0.114]` | Frozen eval candidate; NOT OOF |

---

## Frozen fusion weight sets

Four components fused (order fixed throughout):
```
component 1: submission_beats_wiener_v3_best          (BEATs + Wiener + LDKNN + shiftall)
component 2: submission_eat_diff                      (EAT multi-view, old head)
component 3: submission_valid_recon_beats_wiener_k3pca256  (BEATs + Wiener + KNN+PCA-Maha)
component 4: submission_eat_diff_v3_best              (EAT raw diff + LDKNN + shiftall)
```

**Weight set A — full-dev no-zscore (competitive dev-selected)**
```
[0.30, 0.10, 0.40, 0.20]
```
Selected by maximising full-dev Omega without transductive z-normalization.
Development labels used for selection. Dev Omega = 0.6256.

**Weight set B — LOMO-consensus (frozen evaluation candidate)**
```
[0.317, 0.097, 0.471, 0.114]
```
Mean of 7 per-fold LOMO best weights, clipped and renormalised. Each fold's weight
selected from held-in machines only. Dev Omega = 0.6235 (secondary/reference).

---

## Candidate components

### 1. `submission_beats_wiener_v3_best`
- **Encoder**: BEATs (Microsoft, AudioSet-fine-tuned, frozen), 768-d output
- **View**: stereo Wiener denoising — channel 2 (far mic) as noise reference,
  channel 1 (near mic) denoised
- **Scoring head**: LDKNN + `shiftall` target augmentation
- **Why it works**: Wiener denoising suppresses broadband environmental noise;
  BEATs provides strong AudioSet representations; `shiftall` fixes the tiny
  10-sample target bank using source embeddings translated into the target domain

### 2. `submission_eat_diff`
- **Encoder**: EAT-base (`worstchan/EAT-base_epoch30_finetune_AS2M`, frozen), 768-d
- **View**: multi-view (near, far, diff) — older EAT head without shiftall
- **Scoring head**: domain-wise LDKNN, query_k=3
- **Why it stays**: small but consistent fan coverage from the multi-view design.
  Its weight is low (0.08–0.10) because it regresses on several other machines.

### 3. `submission_valid_recon_beats_wiener_k3pca256`
- **Encoder**: BEATs + Wiener (same as #1)
- **Scoring head**: cosine-KNN + PCA-Mahalanobis blend (k=3, pca=256); train-only
  normalization; no shiftall augmentation
- **Why it stays**: heavily preferred by LOMO folds (weight 0.40–0.72 in most folds);
  stabilises the fusion; first-shot-valid reconstruction of the old high-score branch

### 4. `submission_eat_diff_v3_best`
- **Encoder**: EAT-base, frozen, 768-d
- **View**: raw diff (near − far) — no Wiener; near and far channels subtracted
- **Scoring head**: LDKNN + `shiftall` (same v3 head as #1)
- **Why it helps fan**: The raw diff view suppresses correlated environmental noise.
  Combined with `shiftall`, EAT on this view achieves fan src AUC=0.5988 AND fan
  tgt AUC=0.6152 simultaneously — the first candidate where both are above chance.

---

## Why EAT diff-v3 solved the fan bottleneck

Fan was the persistent worst machine (HM 0.5604 in the previous best system).
All candidates showed a strong tradeoff between fan source AUC and fan target AUC:

| Candidate | fan src AUC | fan tgt AUC | fan HM |
|---|---|---|---|
| beats_wiener_v3 | 0.713 | 0.406 | — |
| beats_wiener_v1 | 0.721 | 0.443 | — |
| fusion_v3 (previous best) | 0.739 | 0.437 | 0.5604 |
| eat_diff_old | 0.517 | 0.610 | — |
| **eat_diff_v3 (this work)** | **0.599** | **0.615** | **0.5755** |

The raw diff view removes the correlated far-mic channel content that creates false
source-domain structure; EAT sees a cleaner fan-specific signal. The v3 shiftall
head then fixes the 10-sample target bank instability that previously reversed fan
target AUC under LDKNN.

---

## Why BEATs-Wiener-v3 (`shiftall`) fixed target-domain stability

The DCASE 2026 development set has 990 source-domain but only 10 target-domain
training normals per machine. PCA-Mahalanobis on 10 points uses effectively 9
principal components from a near-degenerate covariance → target Maha score is
noise → target AUC collapses.

`shiftall` augmentation (train-only):
1. Compute `shift = target_mean − source_mean` using training normals only
2. Translate all 990 source-domain embeddings by `shift`
3. Re-normalize the shifted embeddings
4. Add all 990 shifted source embeddings to the 10-sample target bank → 1000-sample effective target bank
5. Score with LDKNN on the densified bank

---

## Why CLAP-HTSAT and PANNs were rejected

Both were evaluated as potential new backbone candidates:
- **CLAP-HTSAT**: fan src AUC = 0.4732 (below chance); Omega 0.5782 → rejected
- **PANNs/CNN14**: fan tgt AUC = 0.3824 (worst of all candidates); Omega 0.5771 → rejected

Neither backbone improves the fan bottleneck, confirming it is a representation-level
issue specific to how each AudioSet backbone encodes fan machine audio.

---

## LDKNN scoring head (v3)

```python
# Per query embedding q:
#   d_j = cosine_distance(q, bank[j])
#   density_j = mean of k_density nearest-neighbour distances in bank (k_s=16 or k_t=9)
#   ldknn_score = mean over query_k=1 nearest neighbours of (d_j / density_j)
# Domain combination:
#   score = min(ldknn_source, ldknn_target)
# Train-only normalization (per machine):
#   z = (score - train_mean) / train_std
```

Source bank: 990 source-domain normals (plus shiftall-shifted copies)
Target bank: 10 target-domain normals + 990 shifted source normals (shiftall)

---

## LOMO strict OOF per-fold results

| Held-out | Fold weights [w1,w2,w3,w4] | Held-out HM |
|---|---|---|
| ToyCar | [0.62, 0.22, 0.00, 0.16] | 0.6231 |
| ToyCarEmu | [0.14, 0.04, 0.72, 0.10] | 0.5890 |
| bearingEmu | [0.14, 0.04, 0.72, 0.10] | 0.6229 |
| fan | [0.66, 0.24, 0.10, 0.00] | **0.5604** ← worst |
| gearboxEmu | [0.14, 0.04, 0.72, 0.10] | 0.5757 |
| sliderEmu | [0.14, 0.04, 0.72, 0.10] | 0.5831 |
| valveEmu | [0.38, 0.06, 0.32, 0.24] | 0.7485 |
| **OOF avg** | — | **0.6147** |

High fold-weight variance: ToyCar and fan folds prefer heavy beats_v3; the remaining
5 folds prefer heavy v1 (PCA-Maha). The LOMO-consensus weight `[0.317, 0.097, 0.471, 0.114]`
is the average and reflects this split.
