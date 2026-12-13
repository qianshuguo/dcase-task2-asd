"""Leave-one-machine-out selection over saved results.

A candidate is one (run, bank) pair from score.py, or one view subset from select_views.py
(the bank is then taken from the file name, e.g. select_views_res_shiftall.csv).
For each machine, the candidate with the best official score on the other 6 machines
is used to score that machine. The 7 held-out results give the score we report.

    python "3_fusion head/lomo.py" runs/select_views_res_{plain,memmix,shiftall,both}.csv
    python "3_fusion head/lomo.py" runs/score_results.csv runs/score_lr1e-6.csv --runs 'v7_448_*'
"""

import argparse
import fnmatch
from pathlib import Path

import pandas as pd
from scipy.stats import hmean

METRICS = ["auc_source", "auc_target", "pauc"]


def official(g):
    return hmean(g[METRICS].to_numpy().ravel()) * 100


def load(paths):
    parts = []
    for p in paths:
        d = pd.read_csv(p)
        if "subset" in d.columns and "bank" not in d.columns:   # from select_views.py
            d["bank"] = p.stem.rsplit("_", 1)[-1]
            d["run"] = "raw:" + d["subset"]
        parts.append(d[["run", "bank", "machine"] + METRICS])
    return pd.concat(parts).drop_duplicates(["run", "bank", "machine"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--runs", nargs="+", default=None, help="only keep runs matching these patterns")
    ap.add_argument("--banks", nargs="+", default=None)
    args = ap.parse_args()

    df = load(args.csvs)
    if args.runs:
        df = df[df.run.apply(lambda r: any(fnmatch.fnmatch(r, p) for p in args.runs))]
    if args.banks:
        df = df[df.bank.isin(args.banks)]
    df["cand"] = df.run + " | " + df.bank
    machines = sorted(df.machine.unique())
    assert (df.groupby("cand").machine.nunique() == len(machines)).all(), "a candidate misses machines"
    print(f"{df.cand.nunique()} candidates x {len(machines)} machines")

    held = []
    for m in machines:
        pick = df[df.machine != m].groupby("cand").apply(official, include_groups=False).idxmax()
        r = df[(df.machine == m) & (df.cand == pick)]
        held.append(r)
        print(f"  {m:11s} picked {pick:55s} held-out hmean {official(r):.1f}")
    held = pd.concat(held)
    print(f"LOMO official: {official(held):.1f}  (AUC-src {held.auc_source.mean() * 100:.1f}, "
          f"AUC-tgt {held.auc_target.mean() * 100:.1f}, pAUC {held.pauc.mean() * 100:.1f})")


if __name__ == "__main__":
    main()
