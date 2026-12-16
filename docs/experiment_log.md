# Experiment log (DCASE 2026 Task 2, development set)

All numbers are on the **dev TEST set** (7 machines x 200 clips = 1,400 clips; 100 normal / 100 anomalous per machine,
half source / half target). Nothing from the test set is used for training or for the memory banks.
Single seed (0) everywhere unless stated. The numbers come from the result CSVs in `runs/` (not in git).

## How the numbers are computed

- **Embedding**: either raw SSLAM features (frozen, layer 12; time-averaged, 8 bands kept, L2 per view, views concatenated)
  or the fusion head output.
- **Memory bank** per machine: the 1,000 normal train clips (990 source + 10 target), optionally augmented
  (memmix = Kim_LUDO; shiftall = Shokriazar et al. Eq. 4). Score = cosine distance to the nearest bank entry (1-NN).
- **Quick test** (`quick_test.py`, plain bank): AUC per machine on all 200 test clips; "source"/"target" = AUC using only
  that domain's test clips. Mean = average over the 7 machines.
- **Official** (`score.py`): AUC-source = source normals + all anomalies, AUC-target = target normals + all anomalies,
  pAUC (FPR <= 0.1) on all clips; official score = harmonic mean over all machines' (AUC-source, AUC-target, pAUC).
- **Validation** (used only to pick the best epoch of the head): pseudo-fault vs normal kNN AUC on a held-out split of
  train clips (`head_split == val`), never test clips.

References (dev set, official score): DCASE baseline MAHALA 57.66; Kim_LUDO residual view without PRPS 62.4;
Kim_LUDO System 1 (residual + PRPS) 63.24 (from the Kim et al. technical report).

## Main results: leave-one-machine-out

Any choice made by looking at test scores (view subset, memory bank, head training setting) is data leakage
if the same test scores are then reported. So every choice is made inside leave-one-machine-out (LOMO,
`3_fusion head/lomo.py`): for each machine, the choice is made on the other 6 machines and the held-out machine
is scored with it; the 7 held-out results give the official score below.
The tables in Steps 1-3 below show every option on all 7 machines. Picking the best row from them
(e.g. 63.8 for wiener + near_perc) uses the test labels, so those are not results, only the raw data for LOMO.

| system | what LOMO chooses | official | AUC-src | AUC-tgt | pAUC |
|---|---|---|---|---|---|
| raw, 7 views, plain bank | nothing (fixed) | 59.1 | 67.7 | 60.4 | 54.2 |
| raw, 7 views | bank | 59.4 | 66.3 | 62.2 | 54.5 |
| head, 7 views, plain bank | training setting (9 runs) | 59.6 | 68.0 | 59.9 | 56.6 |
| head, 7 views | training setting x bank (36) | 58.1 | 65.9 | 57.5 | 55.4 |
| raw, plain bank | view subset (255, incl. residual) | 63.1 | 72.7 | 65.9 | 57.4 |
| raw | view subset x bank (1020) | 62.8 | 70.3 | 67.5 | 57.0 |

- Head, 7 views, plain: every fold picks lam0, per_view, lr 1e-5.
- Raw, views, plain: 6/7 folds pick wiener + near_perc, the sliderEmu fold picks near_perc.
- Raw, views x bank: folds pick wiener + near_perc or near_perc, mostly with the "both" bank; choosing the bank as well
  lowers the held-out score (62.8 < 63.1), so the bank choice does not carry over to unseen machines.
- Head on LOMO-selected views (each fold uses the head trained on the views its fold picked: wiener + near_perc
  head for 6 folds, near_perc-only head `np_448_lam0_pv_lr1e-5` for the sliderEmu fold), plain bank:
  raw 63.1 (AUC-src 72.7, AUC-tgt 65.9, pAUC 57.4) vs head 62.2 (71.1 / 63.0 / 58.8).
  Per machine hmean raw -> head: ToyCar 73.5 -> 69.0, ToyCarEmu 65.3 -> 72.9, bearingEmu 61.7 -> 60.5,
  fan 52.3 -> 52.4, gearboxEmu 59.1 -> 56.7, sliderEmu 58.4 -> 55.6, valveEmu 79.5 -> 76.9.
  near_perc alone (all machines, fixed): raw 63.2, head 62.6.

## Step 1. Fusion head training settings (all 7 views, 448 tokens)
Head: TokenPrep (view/time/band tags) -> 1-layer Transformer -> pooling. Loss = CE(machine) + lam * BCE(pseudo fault).
| run | pool | lam | CE classes | lr | best epoch | val AUC (best / untrained) |
|---|---|---|---|---|---|---|
| v7_448_lam1 | all | 1 | machine | 1e-4 | 10 | 0.9841 / 0.9373 |
| v7_448_lam0 | all | 0 | machine | 1e-4 | 1 | 0.9004 / 0.9373 |
| v7_448_lam1_md | all | 1 | machine x domain (+8 target/batch) | 1e-4 | 22 | 0.9814 / 0.9373 |
| v7_448_lam0_md | all | 0 | machine x domain (+8 target/batch) | 1e-4 | 1 | 0.8905 / 0.9373 |
| v7_448_lam0_pv | per_view | 0 | machine | 1e-4 | 1 | 0.9255 / 0.9499 |
| v7_448_lam1_pv | per_view | 1 | machine | 1e-4 | 7 | 0.9820 / 0.9499 |
| v7_448_lam0_pv_lr1e-5 | per_view | 0 | machine | 1e-5 | 1 | 0.9387 / 0.9499 |
| v7_448_lam0_pv_lr1e-5_md | per_view | 0 | machine x domain (+8 target/batch) | 1e-5 | 1 | 0.9351 / 0.9499 |
| v7_448_lam0_pv_lr1e-6 | per_view | 0 | machine | 1e-6 | 1 | 0.9500 / 0.9499 |

**Test, quick AUC (%)**

| run | mean | source | target | ToyCar | ToyCarEmu | bearingEmu | fan | gearboxEmu | sliderEmu | valveEmu |
|---|---|---|---|---|---|---|---|---|---|---|
| v7_448_lam1 | 58.5 | 63.3 | 56.5 | 56.7 | 63.0 | 53.4 | 59.6 | 61.6 | 56.6 | 58.7 |
| v7_448_lam0 | 61.2 | 62.7 | 61.4 | 62.5 | 70.9 | 56.3 | 57.1 | 59.6 | 56.1 | 66.2 |
| v7_448_lam1_md | 59.7 | 64.7 | 56.5 | 59.0 | 66.2 | 51.3 | 66.8 | 61.5 | 55.3 | 58.0 |
| v7_448_lam0_md | 59.3 | 64.1 | 58.0 | 58.7 | 61.9 | 58.1 | 56.3 | 58.4 | 51.8 | 70.1 |
| v7_448_lam0_pv | 63.4 | 65.8 | 63.9 | 68.6 | 77.8 | 57.9 | 51.5 | 58.0 | 54.3 | 75.3 |
| v7_448_lam1_pv | 59.7 | 61.1 | 59.3 | 53.8 | 65.1 | 51.2 | 58.6 | 60.7 | 55.6 | 72.7 |
| v7_448_lam0_pv_lr1e-5 | 64.0 | 64.6 | 65.4 | 71.4 | 76.8 | 60.5 | 48.5 | 57.8 | 57.5 | 75.4 |
| v7_448_lam0_pv_lr1e-5_md | 63.7 | 64.9 | 64.4 | 69.9 | 78.0 | 58.9 | 48.4 | 58.4 | 56.1 | 75.9 |
| v7_448_lam0_pv_lr1e-6 | 61.7 | 62.4 | 62.9 | 69.6 | 60.6 | 57.8 | 50.7 | 60.2 | 57.7 | 75.0 |

**Test, official score (%) by memory bank**

| run | plain | memmix | shiftall | both |
|---|---|---|---|---|
| v7_448_lam1 | 55.1 | 56.2 | 56.0 | 56.5 |
| v7_448_lam0 | 56.8 | 56.9 | 57.0 | 57.0 |
| v7_448_lam1_md | 55.1 | 56.0 | 55.4 | 56.1 |
| v7_448_lam0_md | 53.8 | 54.7 | 54.1 | 54.9 |
| v7_448_lam0_pv | 58.4 | 58.8 | 58.2 | 58.9 |
| v7_448_lam1_pv | 55.5 | 56.4 | 56.3 | 56.9 |
| v7_448_lam0_pv_lr1e-5 | 59.6 | 59.5 | 59.7 | 59.6 |
| v7_448_lam0_pv_lr1e-5_md | 59.2 | 59.1 | 59.3 | 59.2 |
| v7_448_lam0_pv_lr1e-6 | 58.1 | 58.3 | 57.9 | 58.1 |

## Step 2. Which views (raw features, no head)

### 2a. Baselines and wiener vs residual

**Test, quick AUC (%)**

| run | embedding | mean | source | target | ToyCar | ToyCarEmu | bearingEmu | fan | gearboxEmu | sliderEmu | valveEmu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_concat | 7 views, bands kept (43,008-d) | 64.1 | 66.1 | 63.8 | 74.9 | 66.7 | 59.6 | 48.9 | 59.5 | 62.3 | 76.6 |
| raw_concat_bandavg | 7 views, bands averaged (5,376-d) | 62.0 | 62.9 | 63.0 | 69.6 | 61.1 | 58.3 | 51.3 | 60.0 | 58.3 | 75.5 |
| raw_wiener | wiener only | 69.5 | 72.2 | 68.3 | 78.1 | 72.6 | 65.0 | 54.4 | 64.9 | 70.2 | 81.7 |
| raw_residual | Kim residual: near - 0.5 far (embedding level) | 68.1 | 69.4 | 67.7 | 78.8 | 69.2 | 62.3 | 48.5 | 62.5 | 72.9 | 82.3 |
| raw_wiener_res | wiener + residual | 68.7 | 70.3 | 68.0 | 78.6 | 70.3 | 63.4 | 50.5 | 62.9 | 72.6 | 82.9 |
| raw_7v_res | 7 views + residual | 65.5 | 67.2 | 65.1 | 75.8 | 67.4 | 60.7 | 50.7 | 60.1 | 65.3 | 78.6 |

**Test, official score (%) by memory bank**

| run | embedding | plain | memmix | shiftall | both |
|---|---|---|---|---|---|
| raw_concat | 7 views, bands kept (43,008-d) | 59.1 | 59.1 | 59.5 | 59.6 |
| raw_concat_bandavg | 7 views, bands averaged (5,376-d) | 58.3 | 58.5 | 58.2 | 58.3 |
| raw_wiener | wiener only | 63.1 | - | 63.3 | 63.8 |
| raw_residual | Kim residual: near - 0.5 far (embedding level) | 62.4 | - | 62.4 | 62.4 |
| raw_wiener_res | wiener + residual | 62.7 | - | 62.8 | 62.9 |
| raw_7v_res | 7 views + residual | 60.4 | - | 60.5 | 60.7 |

mean cosine similarity between the wiener and residual embeddings: 0.92 (near vs wiener 0.986).

### 2b. All view subsets (`select_views.py`, plain bank)

**Single views (official %)**

| view | official | AUC-src | AUC-tgt | pAUC |
|---|---|---|---|---|
| near_perc | 63.2 | 73.2 | 66.2 | 56.9 |
| wiener | 63.1 | 73.5 | 65.5 | 56.8 |
| residual | 62.4 | 69.8 | 66.4 | 57.2 |
| near | 60.9 | 68.4 | 64.0 | 55.8 |
| near_harm | 59.1 | 65.8 | 62.0 | 54.1 |
| far | 53.1 | 59.2 | 49.8 | 53.1 |
| far_perc | 52.9 | 60.6 | 48.3 | 52.8 |
| far_harm | 52.3 | 57.5 | 49.4 | 52.3 |

**Top 15 of 255 subsets (7 views + residual)**

| subset | official | AUC-src | AUC-tgt | pAUC |
|---|---|---|---|---|
| wiener+near_perc | 63.8 | 73.6 | 66.7 | 57.8 |
| near_perc | 63.2 | 73.2 | 66.2 | 56.9 |
| wiener | 63.1 | 73.5 | 65.5 | 56.8 |
| wiener+near_perc+residual | 63.1 | 71.8 | 66.8 | 57.4 |
| near_perc+residual | 63.0 | 71.3 | 66.8 | 57.6 |
| near+wiener+near_perc | 62.9 | 72.0 | 65.7 | 57.2 |
| near+wiener+near_perc+residual | 62.8 | 71.3 | 66.3 | 57.2 |
| wiener+near_harm+near_perc+residual | 62.8 | 71.0 | 66.5 | 57.1 |
| wiener+residual | 62.8 | 71.0 | 66.5 | 57.0 |
| near+near_perc+residual | 62.6 | 70.7 | 66.2 | 57.3 |
| near_harm+near_perc+residual | 62.5 | 70.3 | 66.4 | 57.0 |
| near+wiener+near_harm+near_perc+residual | 62.5 | 70.6 | 66.1 | 56.9 |
| near+wiener+residual | 62.5 | 70.3 | 66.1 | 57.1 |
| residual | 62.4 | 69.8 | 66.4 | 57.2 |
| near+residual | 62.3 | 69.6 | 66.1 | 57.0 |

All 7 views: 59.1; all 7 + residual: 60.4.

**Leave-one-machine-out** (pick the best subset on 6 machines, score the 7th):

| held-out machine | subset picked on the other 6 | held-out hmean |
|---|---|---|
| ToyCar | wiener+near_perc | 73.5 |
| ToyCarEmu | wiener+near_perc | 65.3 |
| bearingEmu | wiener+near_perc | 61.7 |
| fan | wiener+near_perc | 52.3 |
| gearboxEmu | wiener+near_perc | 59.1 |
| sliderEmu | near_perc | 58.4 |
| valveEmu | wiener+near_perc | 79.5 |

LOMO official score: 63.1, the same with or without residual as a candidate.

## Step 3. Fusion head on the chosen views

Same head settings as the best 7-view run (lam 0, per_view, lr 1e-5, CE on machine type), but only the selected views.
Each head is compared with the raw (no-head) features of the same views.

| run | views | best epoch | val AUC (best / untrained) | embedding dim |
|---|---|---|---|---|
| wp_448_lam0_pv_lr1e-5 | wiener, near_perc | 1 | 0.9650 / 0.9668 | 1,536 |
| near4_448_lam0_pv_lr1e-5 | near, wiener, near_harm, near_perc | 1 | 0.9571 / 0.9620 | 3,072 |

**Test, quick AUC (%)**

| run | mean | source | target | ToyCar | ToyCarEmu | bearingEmu | fan | gearboxEmu | sliderEmu | valveEmu |
|---|---|---|---|---|---|---|---|---|---|---|
| raw_wp (no head) | 70.1 | 72.7 | 69.0 | 80.5 | 75.3 | 63.1 | 55.3 | 64.3 | 69.6 | 82.9 |
| wp_448_lam0_pv_lr1e-5 | 67.4 | 69.8 | 67.5 | 75.3 | 81.2 | 60.7 | 53.8 | 61.6 | 60.6 | 78.9 |
| raw_near4 (no head) | 67.7 | 69.6 | 66.7 | 79.1 | 72.9 | 61.6 | 51.3 | 61.2 | 67.3 | 80.6 |
| near4_448_lam0_pv_lr1e-5 | 66.5 | 68.2 | 66.6 | 74.1 | 81.9 | 60.8 | 50.0 | 60.1 | 61.7 | 77.0 |

**Test, official score (%)**

| run | official plain | shiftall | both | AUC-src (plain) | AUC-tgt (plain) | pAUC (plain) |
|---|---|---|---|---|---|---|
| raw_wp (no head) | 63.8 | 64.2 | 64.3 | 73.6 | 66.7 | 57.8 |
| wp_448_lam0_pv_lr1e-5 | 62.7 | 62.7 | 63.0 | 71.5 | 63.4 | 59.2 |
| raw_near4 (no head) | 61.9 | 62.2 | 62.5 | 70.4 | 65.1 | 56.5 |
| near4_448_lam0_pv_lr1e-5 | 61.7 | 61.5 | 61.6 | 70.3 | 62.7 | 58.3 |

**Per machine, plain bank (%)**: AUC-source / AUC-target / pAUC

| run | ToyCar | ToyCarEmu | bearingEmu | fan | gearboxEmu | sliderEmu | valveEmu |
|---|---|---|---|---|---|---|---|
| raw_wp | 87.8 / 73.2 / 63.5 | 67.1 / 83.4 / 52.5 | 64.1 / 62.0 / 59.1 | 64.4 / 46.1 / 49.6 | 74.8 / 53.7 / 53.3 | 76.8 / 62.4 / 53.4 | 80.2 / 85.7 / 73.5 |
| wp head | 88.2 / 62.4 / 62.1 | 77.3 / 85.2 / 60.6 | 60.8 / 60.6 / 60.0 | 60.5 / 47.0 / 51.3 | 73.6 / 49.6 / 52.1 | 64.8 / 56.3 / 54.8 | 75.4 / 82.4 / 73.4 |
| raw_near4 | 86.8 / 71.5 / 62.8 | 63.4 / 82.5 / 50.9 | 62.4 / 60.7 / 58.6 | 58.1 / 44.5 / 49.7 | 71.2 / 51.3 / 52.7 | 73.9 / 60.7 / 53.6 | 77.0 / 84.3 / 67.3 |
| near4 head | 88.1 / 60.1 / 59.0 | 76.3 / 87.5 / 62.7 | 61.7 / 59.8 / 58.0 | 53.7 / 46.3 / 51.1 | 70.2 / 50.0 / 52.6 | 68.7 / 54.7 / 54.2 | 73.2 / 80.8 / 70.2 |

Result to report (LOMO, see the top of this file): raw wiener + near_perc 63.1, fusion head on the same views 62.2.

## Step 3b. One-layer classifier heads (2026-12-13)

Same as step 3, but the machine classifier and the fault head are a single linear layer
(`--head_layers 1`: z -> 7 and z -> 1) instead of an MLP with a hidden layer (z -> 256 -> 7, z -> 128 -> 1).
Runs: wp_448_lam0_pv_lr1e-5_h1, np_448_lam0_pv_lr1e-5_h1. Both best at epoch 1 (val AUC 0.9645 / 0.9630).
Each held-out machine uses the views its fold picked in step 2 (sliderEmu: near_perc, others: wiener + near_perc), plain bank.

| system | official | AUC-src | AUC-tgt | pAUC | ToyCar | ToyCarEmu | bearingEmu | fan | gearboxEmu | sliderEmu | valveEmu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no head | 63.1 | 72.7 | 65.9 | 57.4 | 73.5 | 65.3 | 61.7 | 52.3 | 59.1 | 58.4 | 79.5 |
| head, 2-layer classifier | 62.2 | 71.1 | 63.0 | 58.8 | 69.0 | 72.9 | 60.5 | 52.4 | 56.7 | 55.6 | 76.9 |
| head, 1-layer classifier | 62.8 | 73.4 | 62.6 | 59.1 | 65.6 | 76.4 | 61.0 | 53.8 | 57.4 | 56.4 | 77.4 |

The one-layer classifier is 0.6 above the two-layer one but still 0.3 below no head; AUC-target still drops (65.9 -> 62.6).
Single seed, so the 0.6 gap may be noise.

## Step 4b. Bank chosen after the views (2026-12-14)

LOMO in two stages from `runs/select_views_res_{plain,memmix,shiftall,both}.csv`: each fold first picks the view
subset on the other 6 machines with the plain bank (same picks as the 63.1 run), then picks the bank for that subset
on the same 6 machines. Done inline in Python (no script yet).

| selection | official | AUC-src | AUC-tgt | pAUC |
|---|---|---|---|---|
| views only, plain bank | 63.1 | 72.7 | 65.9 | 57.4 |
| views, then bank | 63.3 | 71.2 | 68.1 | 56.9 |
| views and bank together | 62.8 | 70.3 | 67.5 | 57.0 |

- Views, then bank: 6 folds pick both, ToyCar picks shiftall. Held-out: ToyCar 71.9, ToyCarEmu 64.6, bearingEmu 61.6,
  fan 53.3, gearboxEmu 60.2, sliderEmu 59.1, valveEmu 79.5.
- The bank effect is -0.3 to +0.2 depending on how it is selected, within single-seed noise: no reliable gain.

## Step 3b-bank. Head vs no head with the step-2 bank (2026-12-14)

No retraining: the bank only changes scoring. `score.py runs/raw_np runs/np_448_lam0_pv_lr1e-5 --out runs/score_np_allbanks.csv`
added the other banks for the near_perc runs. Each fold uses the views and bank picked in step 4b
(wiener + near_perc with both; ToyCar fold shiftall; sliderEmu fold near_perc with both).

| system | official | AUC-src | AUC-tgt | pAUC |
|---|---|---|---|---|
| no head, step-2 bank | 63.3* | 71.2 | 68.1 | 57.0 |
| head, step-2 bank | 62.5 | 70.4 | 64.6 | 58.4 |

*63.35 from score.py vs 63.34 from select_views.py (float differences); reported as 63.3.
Per machine, head: ToyCar 69.2, ToyCarEmu 72.1, bearingEmu 60.7, fan 52.9, gearboxEmu 57.4, sliderEmu 56.0, valveEmu 76.5.
Same picture as with the plain bank (63.1 vs 62.2): the head lowers AUC-target and raises pAUC.
