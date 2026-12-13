"""DCASE Task 2 official metric for saved embeddings, with 4 kinds of memory bank.

Bank per machine = the 1,000 normal train clips (990 source + 10 target), plus:
    memmix    L2norm(0.9 * target + 0.1 * source) for every target/source pair (Kim_LUDO)
    shiftall  every source clip moved by mean(target) - mean(source) (Shokriazar et al., Eq. 4)
    both      memmix + shiftall
Score = cosine distance to the nearest bank entry. (The paper uses separate source and
target banks and takes the min, which is the same as one bank for 1-NN.)

AUC-source = source normals + all anomalies, AUC-target = target normals + all anomalies,
pAUC at FPR 0.1 on all clips. Official score = harmonic mean of all machines' three values.

    python "3_fusion head/score.py" runs/raw_wp runs/wp_448_lam0_pv_lr1e-5 --banks plain both --out runs/score_wp.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

METADATA = Path(__file__).resolve().parent.parent.parent / "final data" / "metadata.csv"
BANKS = ["plain", "memmix", "shiftall", "both"]
MEMMIX_ALPHA = 0.9   # Kim_LUDO setting


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def build_bank(src, tgt, kind):
    parts = [src, tgt]
    if kind in ("memmix", "both"):
        mixed = MEMMIX_ALPHA * tgt[:, None, :] + (1 - MEMMIX_ALPHA) * src[None, :, :]
        parts.append(l2(mixed.reshape(-1, src.shape[1])))
    if kind in ("shiftall", "both"):
        parts.append(l2(src + tgt.mean(0) - src.mean(0)))
    return np.concatenate(parts).astype(np.float32)


def machine_metrics(labels, domains, scores):
    anomaly = labels == 1
    s = (domains == "source") | anomaly
    t = (domains == "target") | anomaly
    return {"auc_source": roc_auc_score(labels[s], scores[s]),
            "auc_target": roc_auc_score(labels[t], scores[t]),
            "pauc": roc_auc_score(labels, scores, max_fpr=0.1),
            "auc": roc_auc_score(labels, scores)}


def score_run(run, meta, banks):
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
            scores = 1 - (q @ build_bank(src, tgt, kind).T).max(1)
            r = machine_metrics(te.label.to_numpy(), te.domain.to_numpy(), scores)
            r.update(run=run.name, bank=kind, machine=mac,
                     hmean=hmean([r["auc_source"], r["auc_target"], r["pauc"]]))
            rows.append(r)
    return pd.DataFrame(rows)


def summarise(df):
    def one(g):
        return pd.Series({"official": hmean(g[["auc_source", "auc_target", "pauc"]].to_numpy().ravel()),
                          "auc_source": g.auc_source.mean(), "auc_target": g.auc_target.mean(),
                          "pauc": g.pauc.mean(), "auc": g.auc.mean()})
    return df.groupby(["run", "bank"], sort=False).apply(one, include_groups=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run folders with emb.npy + files.csv")
    ap.add_argument("--banks", nargs="+", default=BANKS, choices=BANKS)
    ap.add_argument("--out", type=Path, default=None, help="save per-machine results")
    args = ap.parse_args()

    meta = pd.read_csv(METADATA)
    df = pd.concat([score_run(r, meta, args.banks) for r in args.runs], ignore_index=True)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"saved {args.out}")
    print("official = hmean of all machines' AUC-source, AUC-target, pAUC (%)")
    print((summarise(df) * 100).round(1).to_string())


if __name__ == "__main__":
    main()
