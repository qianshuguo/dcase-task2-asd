"""Quick test-set check of one or more training runs (NOT the official metric).

For every run folder, reads emb.npy + files.csv and scores the DCASE test clips:
    bank  = all 1,000 normal train clips of the machine
    score = 1 - max cosine similarity to the bank (plain 1-NN, no shiftall)
    AUC   per machine, plus source-only and target-only AUC

Usage (from dcase-task2-asd/):
    python "3_fusion head/quick_test.py" runs/v7_448_lam1 runs/v7_448_lam0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
METADATA = HERE.parent.parent / "final data" / "metadata.csv"


def score_run(run: Path, meta: pd.DataFrame) -> dict:
    emb = np.load(run / "emb.npy")
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    m = pd.read_csv(run / "files.csv").merge(meta, on="file", validate="one_to_one")
    out = {}
    src, tgt = [], []
    for mac in sorted(m.machine.unique()):
        bank = m.loc[(m.machine == mac) & (m.set == "train") & (m.kind == "normal"), "index"]
        te = m[(m.machine == mac) & (m.set == "test")]
        s = 1 - (emb[te["index"].to_numpy()] @ emb[bank.to_numpy()].T).max(1)
        out[mac] = roc_auc_score(te.label, s)
        for d, acc in (("source", src), ("target", tgt)):
            k = (te.domain == d).to_numpy()
            acc.append(roc_auc_score(te.label[k], s[k]))
    out["mean"] = float(np.mean([out[k] for k in sorted(m.machine.unique())]))
    out["source"] = float(np.mean(src))
    out["target"] = float(np.mean(tgt))
    return out


def main() -> None:
    runs = [Path(p) for p in sys.argv[1:]]
    if not runs:
        raise SystemExit(__doc__)
    meta = pd.read_csv(METADATA)
    rows = {run.name: score_run(run, meta) for run in runs}
    df = pd.DataFrame(rows).T
    cols = ["mean", "source", "target"] + [c for c in df.columns
                                            if c not in ("mean", "source", "target")]
    print((df[cols] * 100).round(1).to_string())


if __name__ == "__main__":
    main()
