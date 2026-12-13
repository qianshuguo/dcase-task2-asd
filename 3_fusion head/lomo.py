"""Leave-one-machine-out (LOMO) selection over any set of candidate systems.

Every design choice made by looking at test scores (view subset, memory bank, head
training settings) is made here inside LOMO instead: for each machine m, the candidate
with the best official score on the other 6 machines is chosen, and m is scored with it.
The 7 held-out results give the reported official score, so no machine's test labels
are used to pick its own system.

Input: per-machine result CSVs with columns machine, auc_source, auc_target, pauc plus
the columns that name a candidate (e.g. run + bank from score.py, subset from
select_views.py; the bank of a select_views.py CSV comes from its file name).

Usage (from dcase-task2-asd/):
    # views x bank on raw features
    python "3_fusion head/lomo.py" runs/select_views_res_{plain,memmix,shiftall,both}.csv
    # head training settings x bank (score.py outputs), only some runs
    python "3_fusion head/lomo.py" runs/score_results.csv runs/score_lr1e-6.csv --runs 'v7_448_*'
"""

from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path

import pandas as pd
from scipy.stats import hmean

METRICS = ["auc_source", "auc_target", "pauc"]


def load(paths: list[Path]) -> pd.DataFrame:
    parts = []
    for p in paths:
        d = pd.read_csv(p)
        if "subset" in d.columns and "bank" not in d.columns:          # select_views.py output
            d["bank"] = p.stem.rsplit("_", 1)[-1]
            d["run"] = "raw:" + d["subset"]
        parts.append(d[["run", "bank", "machine"] + METRICS])
    return pd.concat(parts).drop_duplicates(["run", "bank", "machine"])


def official(g: pd.DataFrame) -> float:
    return hmean(g[METRICS].to_numpy().ravel()) * 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--runs", nargs="+", default=None, help="glob patterns of run names to keep")
    ap.add_argument("--banks", nargs="+", default=None, help="restrict to these banks")
    args = ap.parse_args()

    df = load(args.csvs)
    if args.runs:
        df = df[df.run.apply(lambda r: any(fnmatch.fnmatch(r, p) for p in args.runs))]
    if args.banks:
        df = df[df.bank.isin(args.banks)]
    df["cand"] = df.run + " | " + df.bank
    machines = sorted(df.machine.unique())
    n_cand = df.cand.nunique()
    assert (df.groupby("cand").machine.nunique() == len(machines)).all(), "a candidate misses machines"
    print(f"{n_cand} candidates x {len(machines)} machines")

    held = []
    for m in machines:
        pick = df[df.machine != m].groupby("cand").apply(official, include_groups=False).idxmax()
        r = df[(df.machine == m) & (df.cand == pick)]
        held.append(r)
        print(f"  {m:11s} picked {pick:55s} held-out hmean {official(r):.1f}")
    held = pd.concat(held)
    print(f"LOMO official: {official(held):.1f}  "
          f"(AUC-src {held.auc_source.mean() * 100:.1f}, AUC-tgt {held.auc_target.mean() * 100:.1f}, "
          f"pAUC {held.pauc.mean() * 100:.1f})")


if __name__ == "__main__":
    main()
