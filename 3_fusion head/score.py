"""Official-style DCASE Task 2 scoring of saved embeddings, with four memory banks.

For every run folder (emb.npy + files.csv) and every machine:
    1. L2-normalise all embeddings (same as quick_test.py).
    2. Build a memory bank from the 1,000 normal train clips (990 source + 10 target):
         plain     the 1,000 clips as they are                          (= quick_test.py)
         memmix    + mixes of every target clip with every source clip    (Kim_LUDO, Sec. MemMix)
                     m = L2norm(0.9 * target + 0.1 * source)              -> 10 x 990 extra
         shiftall  + every source clip moved to the target centre         (Shokriazar et al., Eq. 4)
                     delta = mean(target) - mean(source)
                     s~    = L2norm(source + delta)                       -> 990 extra
         both      memmix + shiftall
    3. Anomaly score = cosine distance to the nearest bank entry (1-NN).
       The paper keeps a source bank and a target bank and takes min(d_src, d_tgt);
       with 1-NN that is the same as one bank holding both, so one bank is used here.
    4. Metrics (same masks as Kim_LUDO's eval code):
         AUC-source  source normals + all anomalies
         AUC-target  target normals + all anomalies
         pAUC        all test clips, max FPR 0.1
       Official score = harmonic mean over all machines' (AUC-source, AUC-target, pAUC).

Only train clips go into the banks; test clips are only queried.

Usage (from dcase-task2-asd/):
    python "3_fusion head/score.py" runs/raw_concat runs/v7_448_lam0_pv
    python "3_fusion head/score.py" runs/* --banks plain shiftall --out runs/score_results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
METADATA = HERE.parent.parent / "final data" / "metadata.csv"
BANKS = ["plain", "memmix", "shiftall", "both"]
MEMMIX_ALPHA = 0.9  # Kim_LUDO config: memmix_alpha 0.9, n_mix_support 990 (all source clips)


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def build_bank(src: np.ndarray, tgt: np.ndarray, kind: str) -> np.ndarray:
    parts = [src, tgt]
    if kind in ("memmix", "both"):
        mixed = MEMMIX_ALPHA * tgt[:, None, :] + (1 - MEMMIX_ALPHA) * src[None, :, :]
        parts.append(l2(mixed.reshape(-1, src.shape[1])))
    if kind in ("shiftall", "both"):
        delta = tgt.mean(0) - src.mean(0)
        parts.append(l2(src + delta))
    return np.concatenate(parts).astype(np.float32)


def machine_metrics(labels: np.ndarray, domains: np.ndarray, scores: np.ndarray) -> dict:
    anomaly = labels == 1
    src_mask = (domains == "source") | anomaly
    tgt_mask = (domains == "target") | anomaly
    return {
        "auc_source": roc_auc_score(labels[src_mask], scores[src_mask]),
        "auc_target": roc_auc_score(labels[tgt_mask], scores[tgt_mask]),
        "pauc": roc_auc_score(labels, scores, max_fpr=0.1),
        "auc": roc_auc_score(labels, scores),
    }


def score_run(run: Path, meta: pd.DataFrame, banks: list[str]) -> pd.DataFrame:
    emb = l2(np.load(run / "emb.npy").astype(np.float32))
    m = pd.read_csv(run / "files.csv").merge(meta, on="file", validate="one_to_one")
    rows = []
    for mac in sorted(m.machine.unique()):
        normal = m[(m.machine == mac) & (m.set == "train") & (m.kind == "normal")]
        src = emb[normal.loc[normal.domain == "source", "index"].to_numpy()]
        tgt = emb[normal.loc[normal.domain == "target", "index"].to_numpy()]
        te = m[(m.machine == mac) & (m.set == "test")]
        q = emb[te["index"].to_numpy()]
        for kind in banks:
            bank = build_bank(src, tgt, kind)
            scores = 1 - (q @ bank.T).max(1)
            r = machine_metrics(te.label.to_numpy(), te.domain.to_numpy(), scores)
            r.update(run=run.name, bank=kind, machine=mac,
                     hmean=hmean([r["auc_source"], r["auc_target"], r["pauc"]]))
            rows.append(r)
    return pd.DataFrame(rows)


def summarise(per_machine: pd.DataFrame) -> pd.DataFrame:
    def one(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "official": hmean(g[["auc_source", "auc_target", "pauc"]].to_numpy().ravel()),
            "auc_source": g.auc_source.mean(),
            "auc_target": g.auc_target.mean(),
            "pauc": g.pauc.mean(),
            "auc": g.auc.mean(),
        })
    return per_machine.groupby(["run", "bank"], sort=False).apply(one, include_groups=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders with emb.npy + files.csv")
    ap.add_argument("--banks", nargs="+", default=BANKS, choices=BANKS)
    ap.add_argument("--out", type=Path, default=None, help="save per-machine results as CSV")
    args = ap.parse_args()

    meta = pd.read_csv(METADATA)
    per_machine = pd.concat([score_run(r, meta, args.banks) for r in args.runs], ignore_index=True)
    if args.out:
        per_machine.to_csv(args.out, index=False)
        print(f"saved {args.out}")
    print("Summary (%): official = hmean of all machines' AUC-source, AUC-target, pAUC")
    print((summarise(per_machine) * 100).round(1).to_string())


if __name__ == "__main__":
    main()
