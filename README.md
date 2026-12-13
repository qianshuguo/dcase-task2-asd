# DCASE 2026 Task 2: Noise-aware Unsupervised Anomalous Sound Detection

Final project for **CS-GY 6933 Machine Listening** (NYU).

We work on [DCASE 2026 Challenge Task 2](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring). The goal is to detect anomalous machine sounds when only normal recordings are available for training, under domain shift and background noise. New in 2026, every clip has **two channels**: a near-field microphone (ch0) next to the machine and a far-field microphone (ch1) that mostly records ambient noise.

The project changes one existing system, **Kim_LUDO (rank 53)**, in two ways:

1. **Input representation (Mod 1).** Each stereo clip becomes 7 mono views before the frozen SSLAM encoder.
2. **Learnable component (Mod 2).** A fusion head (a small Transformer) is trained on top of the frozen SSLAM tokens.

## Task at a glance

| | |
|---|---|
| Setting | Unsupervised: train on normal clips only, then score test clips for anomaly |
| Audio | 2 channels (near mic / far mic), 16 kHz, 10 s |
| Dev set machine types | ToyCar, ToyCarEmu, bearingEmu, fan, gearboxEmu, sliderEmu, valveEmu |
| Domain shift | Per machine, 990 *source* and 10 *target* normal training clips |
| Test (dev set) | Per machine, 200 clips: 100 normal and 100 anomalous, half source and half target |
| Metric | AUC-source, AUC-target and pAUC (FPR ≤ 0.1) per machine; the official score is the harmonic mean of all of them |

## Results (dev set, official score)

Every choice we made by looking at test scores (which views, which head settings, which memory bank) was made with **leave-one-machine-out (LOMO)**. For each machine, the choice is picked using the other 6 machines only, then that machine is scored with it. So no machine's test labels are used to pick its own setup.

| System | Official | AUC-source | AUC-target | pAUC |
|---|---|---|---|---|
| DCASE baseline (MAHALA) | 57.66 | | | |
| Kim_LUDO residual view, no PRPS (our reproduction) | 62.4 | 69.8 | 66.4 | 57.2 |
| Kim_LUDO System 1 (their report, with PRPS) | 63.24 | | | |
| **Ours: raw SSLAM, views picked by LOMO, no head** | **63.1** | 72.7 | 65.9 | 57.4 |
| Ours: fusion head on the same views (LOMO) | 62.2 | 71.1 | 63.0 | 58.8 |

What we found, in three steps:

1. **Head settings (all 7 views).** Pseudo-fault training (λ > 0) lowers the test score, even though it raises the validation AUC to 0.98. The best head uses λ = 0, per-view output and lr 1e-5 (59.6).
2. **Which views (no head).** Single views near_perc (63.2) and wiener (63.1) beat all 7 views together (59.1). The far-mic views are close to chance. LOMO picks wiener + near_perc in 6 of 7 folds.
3. **Head on the chosen views.** The head raises pAUC but lowers AUC-target, so it ends up 0.9 points below the raw features. Memory-bank augmentation (MemMix, shiftall) did not help under LOMO.

All numbers, per machine and per run, are in [`docs/experiment_log.md`](docs/experiment_log.md). Results are single-seed (seed 0).

## Repository layout

```
.
├── README.md
├── requirements.txt
├── 1_pseudo_fault/            # stage 1: build pseudo faults from FSD50K sounds
│   ├── select_fsd50k.py       #   pick FSD50K clips (train groups A/B, val group C)
│   ├── build_pseudo_dataset.py#   mix them into normal train clips (near vs far mic)
│   └── make_final_data.py     #   one folder with all clips + metadata.csv
├── 2_multiview/               # stage 2-3: Mod 1 + frozen encoder
│   ├── views.py               #   7 views: near, far, wiener, near/far HPSS harmonic + percussive
│   └── extract_sslam.py       #   SSLAM layer 12 (rank 53's code) -> (7, 8 time, 8 bands, 768) per clip
├── 3_fusion head/             # stage 4-5: Mod 2, scoring and selection
│   ├── token_prep.py          #   LayerNorm + view / time / band tags on the 448 tokens
│   ├── fusion_head.py         #   1-layer Transformer, pooling (all or per view), CE / BCE heads
│   ├── train.py               #   train the head, write emb.npy for every clip
│   ├── make_raw_concat.py     #   no-head baseline: raw SSLAM features of chosen views
│   ├── quick_test.py          #   quick AUC check (not the official metric)
│   ├── score.py               #   official metric, 4 memory banks (plain / memmix / shiftall / both)
│   ├── select_views.py        #   try every view subset on raw features
│   ├── lomo.py                #   leave-one-machine-out selection over any set of results
│   └── attention_fusion.ipynb #   prototype notebook (method 3), kept for reference
├── data/
│   └── metadata.csv           # one row per clip (15,400): split, label, how each pseudo clip was made
├── docs/
│   └── experiment_log.md      # every result we report
└── third_party/               # upstream systems, kept unmodified
```

Not in git (too large, see `.gitignore`):

- `embeddings/`: SSLAM features of all 15,400 clips (`feats.npy`, about 11 GB).
- `runs/`: one folder per experiment (`emb.npy`, `model.pt`, logs) plus the result CSVs.
- `../final data/`: the audio (DCASE dev set + pseudo clips, about 10 GB). Its `metadata.csv` is the same file as `data/metadata.csv`.

## How to run

Install the packages with `pip install -r requirements.txt`, then run all commands from `dcase-task2-asd/`. Scripts default to `embeddings/` and `../final data/metadata.csv`.

### 1. Pseudo faults

```bash
python 1_pseudo_fault/select_fsd50k.py --fsd_root ../FSD50Kdata --out ../FSD50Kdata/selected
python 1_pseudo_fault/build_pseudo_dataset.py --dcase_root "../final data/dcase2026_dev" \
    --fsd_selected ../FSD50Kdata/selected --out pseudo_dataset
python 1_pseudo_fault/make_final_data.py --data "../final data" --pseudo pseudo_dataset
```

Per machine this gives 450 pseudo faults and 450 room events for training, plus 100 held-out pseudo faults (unseen sound classes) for validation. DCASE test clips are never touched. `make_final_data.py` copies the pseudo clips next to the DCASE dev set and writes `metadata.csv`; with the same inputs it gives exactly `data/metadata.csv`.

### 2. Views and SSLAM features

```bash
python 2_multiview/extract_sslam.py --root "../final data" --sslam_dir /path/to/sslam \
    --out embeddings --device mps
```

`--sslam_dir` must contain `SSLAM_pretrain/`, laid out the same way rank 53 expects. Use `--device cuda` on a GPU machine. A MacBook GPU takes about 37 minutes for all 15,400 clips.

### 3. Fusion head (Step 1 and Step 3)

```bash
# best setting from step 1, on all 7 views
python "3_fusion head/train.py" --lam 0 --pool per_view --lr 1e-5 --out runs/v7_448_lam0_pv_lr1e-5
# same setting on the views chosen in step 2
python "3_fusion head/train.py" --names wiener near_perc --lam 0 --pool per_view --lr 1e-5 \
    --out runs/wp_448_lam0_pv_lr1e-5
```

Main options: `--lam` (weight of the pseudo-fault loss), `--pool all|per_view`, `--lr`, `--cls machine|machine_domain`, `--names` (which views). Each run writes `emb.npy` for all clips, which the scoring scripts read.

### 4. Raw features without a head (Step 2)

```bash
python "3_fusion head/select_views.py" --out runs/select_views_plain.csv
python "3_fusion head/make_raw_concat.py" --names wiener near_perc --out runs/raw_wp
```

`select_views.py` scores every view subset and prints the LOMO result. `make_raw_concat.py` writes the raw features of one subset as a run folder, so it can be scored like a trained head.

### 5. Scoring and LOMO

```bash
python "3_fusion head/score.py" runs/raw_wp runs/wp_448_lam0_pv_lr1e-5 --banks plain shiftall both \
    --out runs/score_step3.csv
python "3_fusion head/lomo.py" runs/score_results.csv --runs 'v7_448_*'
```

`score.py` builds a memory bank from each machine's 1,000 normal train clips and scores each test clip by its cosine distance to the nearest entry (1-NN). `lomo.py` takes any of these CSVs and reports the leave-one-machine-out score.

## Systems we build on

All of these are vendored, unmodified, under [`third_party/`](third_party/). Directories are named `r<rank>_<surname>_<affiliation>`, where the rank is each team's best system on the official 2026 leaderboard (about 175 systems).

| Role | Directory | Authors | Source | Official rank / score |
|---|---|---|---|---|
| Baseline | [`r68_baseline_ae`](third_party/r68_baseline_ae) | Nishida et al. (task organizers; code by NTT CS Labs) | [nttcslab/dcase2023_task2_baseline_ae](https://github.com/nttcslab/dcase2023_task2_baseline_ae) v5.3.0 | 68 / 59.80 (MSE mode) |
| **System we modify** | [`r53_kim_ludo`](third_party/r53_kim_ludo) | JeongSik Kim, JongWoo Sung, HyeonJun Bae, BoRyeon Kim, JiAn Lee (LUDO Lab, South Korea) | [UTurtle/residual_view_dcase2026_task2](https://github.com/UTurtle/residual_view_dcase2026_task2) | 53 / 60.73 (task2_3) |
| Proposal stage (dropped) | [`r27_huang_qws`](third_party/r27_huang_qws) | Kaixing Ding, Da Huang, Aoyu Liu (Quectel Wireless Solutions, China) | [huangda0217/dcase](https://github.com/huangda0217/dcase) | 27 / 62.04 |
| Reference | [`r19_krag_aau`](third_party/r19_krag_aau) | Carl-Emil F. Krag, Christian Rhod, Emil Rosenlund, Simon Bøgh Bræck (Aalborg University, Denmark) | [EmilRosenlund/DCASE_2026_AAU_CE_8_822](https://github.com/EmilRosenlund/DCASE_2026_AAU_CE_8_822) | 19 / 62.59 |
| Reference | [`r47_zhang_jaist`](third_party/r47_zhang_jaist) | Zhang Cheng, Masashi Unoki (JAIST, Japan) | [infolence/DCASE2026_Task2](https://github.com/infolence/DCASE2026_Task2) | 47 / 61.03 |
| Reference (shiftall bank) | [`r52_moradi_jku`](third_party/r52_moradi_jku) | Yasaman Shokriazar, Arian Moradi, Felix Leber, Alfiia Ziganshina (JKU Linz, Austria) | [ArianCodeM/dcase2026-task2-noise-aware-uasd](https://github.com/ArianCodeM/dcase2026-task2-noise-aware-uasd) | 52 / 60.80 |

- **Kim_LUDO (what we change).** Frozen SSLAM embeddings of the near and far channels are combined into a "residual view" in embedding space (near − 0.5 · far). The memory bank of normal clips is augmented with MemMix (λ = 0.9) and reduced by PRPS prototype selection; the anomaly score is the 1-NN distance. Our code reuses its SSLAM feature extractor, so the encoder, layer and mel settings are the same.
- **Huang_QWS** was our first choice at the proposal stage. We dropped it after instructor feedback and moved to Kim_LUDO.
- **Moradi_JKU** is where the shiftall memory bank comes from (Eq. 4 in their report). We tested it in `score.py`.

## Licenses

Code under `third_party/` keeps its original license:

- Baseline: NTT license, see `LICENSEv2.1.pdf` in that folder.
- Kim_LUDO: MIT.
- Zhang_JAIST: MIT.
- Huang_QWS, Krag_AAU, Moradi_JKU: **no license file.** Used for coursework only, not redistributed outside this course.

## References

- [DCASE 2026 Task 2 task page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) and [results](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results)
- Nishida et al., *Description and Discussion on DCASE 2026 Challenge Task 2*, [arXiv:2606.01578](https://arxiv.org/abs/2606.01578)
- Moradi_JKU technical report: [DCASE2026_Moradi_97_t2.pdf](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Moradi_97_t2.pdf)
- Zhang_JAIST technical report: [DCASE2026_Zhang_40_t2.pdf](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Zhang_40_t2.pdf)
- Fonseca et al., *FSD50K: An Open Dataset of Human-Labeled Sound Events*, IEEE/ACM TASLP, 2022
