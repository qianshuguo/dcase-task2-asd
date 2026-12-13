"""Quick AUC check of run folders (not the official metric, see score.py for that).

Bank = all 1,000 normal train clips of the machine, score = 1 - max cosine similarity,
AUC on all 200 test clips plus source-only / target-only AUC.

    python "3_fusion head/quick_test.py" runs/v7_448_lam1 runs/v7_448_lam0
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METADATA = Path(__file__).resolve().parent.parent.parent / "final data" / "metadata.csv"


def score_run(run, meta):
    emb = np.load(run / "emb.npy")
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    m = pd.read_csv(run / "files.csv").merge(meta, on="file", validate="one_to_one")
    out, src, tgt = {}, [], []
    machines = sorted(m.machine.unique())
    for mac in machines:
        bank = m.loc[(m.machine == mac) & (m.set == "train") & (m.kind == "normal"), "index"]
        te = m[(m.machine == mac) & (m.set == "test")]
        s = 1 - (emb[te["index"].to_numpy()] @ emb[bank.to_numpy()].T).max(1)
        out[mac] = roc_auc_score(te.label, s)
        for d, acc in (("source", src), ("target", tgt)):
            k = (te.domain == d).to_numpy()
            acc.append(roc_auc_score(te.label[k], s[k]))
    out["mean"] = np.mean([out[k] for k in machines])
    out["source"] = np.mean(src)
    out["target"] = np.mean(tgt)
    return out


def main():
    runs = [Path(p) for p in sys.argv[1:]]
    if not runs:
        raise SystemExit(__doc__)
    meta = pd.read_csv(METADATA)
    df = pd.DataFrame({run.name: score_run(run, meta) for run in runs}).T
    cols = ["mean", "source", "target"] + [c for c in df.columns if c not in ("mean", "source", "target")]
    print((df[cols] * 100).round(1).to_string())


if __name__ == "__main__":
    main()
