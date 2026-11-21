# DCASE 2026 Task 2 — Noise-aware Unsupervised Anomalous Sound Detection

Final project for **CS-GY 6933 Machine Listening** (NYU).

We study [DCASE 2026 Challenge Task 2](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring): detecting anomalous machine sounds when only normal recordings are available for training, under domain shift and background noise. New in 2026, every clip is **two-channel**: a near-field microphone (left) next to the machine and a far-field microphone (right) that captures mostly ambient noise.

The project has two stages:

1. **Proposal:** review the task, data, metrics, the official baseline and two submitted systems.
2. **Final:** implement and evaluate two modifications to one of those systems, namely
   - a change to the **input representation** (signal-processing front end or pre-trained encoder), and
   - a change to a **learnable network component**, retrained end to end.

## Task at a glance

| | |
|---|---|
| Setting | Unsupervised: train on normal clips only; score test clips for anomaly |
| Audio | 2-channel (near mic / far mic) |
| Dev set machine types | fan, gearboxEmu, bearingEmu, sliderEmu, ToyCarEmu, ToyCar, valveEmu |
| Eval set machine types | ToyDrone, ToothBrush, SewingMachine, Sander, BlowerDustCollector (unseen during development) |
| Domain shift | Each section has ~990 *source*-domain and ~10 *target*-domain normal training clips |
| Metrics | AUC per domain (source / target) and pAUC (p = 0.1); the official score is their harmonic mean over machine types |

## Systems we build on

All three are vendored, unmodified, under [`third_party/`](third_party/). Ranks are each team's best system on the official 2026 leaderboard (about 175 systems).

| Role | Directory | Authors | Source | Official rank / score |
|---|---|---|---|---|
| Baseline | [`r68_baseline_ae`](third_party/r68_baseline_ae) | Nishida et al. (task organizers; code by NTT CS Labs) | [nttcslab/dcase2023_task2_baseline_ae](https://github.com/nttcslab/dcase2023_task2_baseline_ae) v5.3.0 | 68 / 59.80 (MSE mode) |
| SOTA method A | [`r47_zhang_jaist`](third_party/r47_zhang_jaist) | Zhang Cheng, Masashi Unoki (JAIST, Japan) | [infolence/DCASE2026_Task2](https://github.com/infolence/DCASE2026_Task2) — Zhang_JAIST | 47 / 61.03 |
| SOTA method B | [`r52_moradi_jku`](third_party/r52_moradi_jku) | Yasaman Shokriazar, Arian Moradi, Felix Leber, Alfiia Ziganshina (JKU Linz, Austria) | [ArianCodeM/dcase2026-task2-noise-aware-uasd](https://github.com/ArianCodeM/dcase2026-task2-noise-aware-uasd) — Moradi_JKU | 52 / 60.80 |

- **Baseline (autoencoder).** 128-band log-mel energies with 5 stacked frames (640-dim input) feed a dense autoencoder with an 8-unit bottleneck. Anomaly score: MSE reconstruction error, or Mahalanobis distance in "selective Mahalanobis" mode. It uses only the near-mic channel.
- **Method A (Zhang_JAIST).** Frozen pre-trained BEATs embeddings with per-channel branches, a graph-refined memory bank and kNN distance scoring, then score-level fusion across channels and systems. See the `run_*_dcase2026.py` scripts and `make_dcase2026_submission.py`.
- **Method B (Moradi_JKU).** Frozen BEATs and EAT encoders on several "views" of the stereo signal, including Wiener denoising with the far mic as the noise reference. Scoring uses LDKNN, followed by a global weighted fusion of four components. See [`METHOD_SUMMARY.md`](third_party/r52_moradi_jku/METHOD_SUMMARY.md) and the included technical report.

## Planned modifications

> TODO: fill in once the proposal is finalized.

| # | Type | Applied to | Description | Hyperparameters to sweep |
|---|---|---|---|---|
| 1 | Input representation | | | |
| 2 | Learnable component | | | |

## Repository layout

```
.
├── README.md
└── third_party/           # upstream code, kept unmodified
    ├── r47_zhang_jaist/   # Zhang_JAIST system
    ├── r52_moradi_jku/    # Moradi_JKU system
    └── r68_baseline_ae/   # official baseline + data download scripts
```

Our own code (modifications, experiment configs, result tables) will live outside `third_party/`, so that upstream code stays diff-able against the original releases.

## Getting started

### 1. Data

The baseline repository ships download scripts for every 2026 split:

```bash
cd third_party/r68_baseline_ae
bash data_download_2026dev.sh    # development set (train + test with labels)
bash data_download_2026add.sh    # additional training set (eval machine types, normal only)
bash data_download_2026eval.sh   # evaluation set (unlabeled test clips)
```

Data goes into `data/dcase2026t2/` inside that folder. The two SOTA repos expect their own paths (`datasets/dcase2026_task2/...` for method A, configured in its `data_config.yaml` and script arguments); symlink or adjust paths rather than downloading twice.

### 2. Baseline

```bash
cd third_party/r68_baseline_ae
pip install -r requirements.txt
bash 01_train_2026t2.sh -d       # train on dev set
bash 02a_test_2026t2.sh -d       # test, simple AE (MSE) mode
bash 02b_test_2026t2.sh -d       # test, selective Mahalanobis mode
bash 03_summarize_results.sh DCASE2026T2 -d
```

### 3. SOTA systems

Both need pre-trained checkpoints downloaded separately: BEATs (`BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt` from [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats)) and, for method B, EAT ([cwx-worst-one/EAT](https://github.com/cwx-worst-one/EAT)). Each repo has its own `requirements*.txt`; use a separate virtual environment per system, since the pinned versions differ.

- Method A: `pip install -r requirements.txt` (torch 2.1.2); entry points are the `run_*_dcase2026.py` scripts.
- Method B: `pip install -r requirements_minimal.txt`; the end-to-end entry point is `scripts/reproduce_final_from_raw_data.sh`.

> Reproduction status: **not yet verified** for either SOTA system. Update this line once each run reproduces the reported dev-set score.

## Evaluation

We report the official DCASE 2026 Task 2 metric for each machine type: AUC (source), AUC (target) and pAUC, plus their harmonic mean. We use the official evaluator ([nttcslab/dcase2026_task2_evaluator](https://github.com/nttcslab/dcase2026_task2_evaluator)). All comparisons are on the development set, against both the baseline and the unmodified SOTA system.

## Team

| Name | Responsibilities |
|---|---|
| | |
| | |
| | |

## Licenses

Code under `third_party/` keeps its original license:

- Baseline: NTT license, see `LICENSEv2.1.pdf` in that folder.
- Zhang_JAIST: MIT.
- Moradi_JKU: **no license file in the upstream repository.** We use it for coursework only and do not redistribute it outside this course.

## References

- [DCASE 2026 Task 2 task page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) and [results](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results)
- Nishida et al., *Description and Discussion on DCASE 2026 Challenge Task 2*, [arXiv:2606.01578](https://arxiv.org/abs/2606.01578)
- Zhang_JAIST technical report: [DCASE2026_Zhang_40_t2.pdf](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Zhang_40_t2.pdf)
- Moradi_JKU technical report: [DCASE2026_Moradi_97_t2.pdf](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Moradi_97_t2.pdf)
