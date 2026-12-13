"""Score every view subset on the raw SSLAM features (no head) and pick one with LOMO.

Features are the same as make_raw_concat.py (time average, 8 bands kept, L2 per view).
Cosine similarity of concatenated L2-normalised views = mean of the per-view cosine
similarities, so we compute one similarity matrix per view and average them per subset.
That gives the same numbers as make_raw_concat.py + score.py, much faster.

LOMO: for each machine, pick the subset with the best official score on the other 6
machines and score the held-out machine with it.

    python "3_fusion head/select_views.py" --out runs/select_views_plain.csv
    python "3_fusion head/select_views.py" --residual --bank shiftall --out runs/select_views_res_shiftall.csv
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

from score import METADATA, build_bank, l2


def official(g):
    return hmean(g[["auc_source", "auc_target", "pauc"]].to_numpy().ravel())


def load_views(emb_dir, rows, residual, alpha):
    names = json.loads((emb_dir / "meta.json").read_text())["views"]
    feats = np.load(emb_dir / "feats.npy", mmap_mode="r")
    out = np.empty((len(rows), len(names) + residual, 8 * 768), np.float32)
    for s in range(0, len(rows), 500):
        x = np.asarray(feats[rows[s:s + 500]], np.float32).mean(2)
        x = x.reshape(len(x), x.shape[1], -1)
        if residual:
            r = x[:, names.index("near")] - alpha * x[:, names.index("far")]
            x = np.concatenate([x, r[:, None]], 1)
        out[s:s + 500] = l2(x)
    return names + (["residual"] if residual else []), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", type=Path, default=Path(__file__).resolve().parent.parent / "embeddings")
    ap.add_argument("--bank", default="plain", choices=["plain", "memmix", "shiftall", "both"])
    ap.add_argument("--residual", action="store_true", help="add near - alpha*far as an 8th view")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    m = pd.read_csv(args.emb_dir / "files.csv").merge(pd.read_csv(METADATA), on="file", validate="one_to_one")
    m = m[((m.set == "train") & (m.kind == "normal")) | (m.set == "test")].reset_index(drop=True)
    names, X = load_views(args.emb_dir, m["index"].to_numpy(), args.residual, args.alpha)
    V = len(names)
    machines = sorted(m.machine.unique())
    subsets = [c for k in range(1, V + 1) for c in itertools.combinations(range(V), k)]
    print(f"views {names}, bank {args.bank}, {len(subsets)} subsets")

    rows = []
    for mac in machines:
        tr = m[(m.machine == mac) & (m.set == "train")]
        te = m[(m.machine == mac) & (m.set == "test")]
        src = tr.index[tr.domain == "source"].to_numpy()
        tgt = tr.index[tr.domain == "target"].to_numpy()
        labels, domains = te.label.to_numpy(), te.domain.to_numpy()
        anom = labels == 1
        s_mask, t_mask = (domains == "source") | anom, (domains == "target") | anom
        sims = np.stack([X[te.index, v] @ build_bank(X[src, v], X[tgt, v], args.bank).T
                         for v in range(V)])              # (V, n_test, n_bank)
        for sub in subsets:
            score = 1 - sims[list(sub)].mean(0).max(1)
            rows.append({"subset": "+".join(names[v] for v in sub), "n_views": len(sub), "machine": mac,
                         "auc_source": roc_auc_score(labels[s_mask], score[s_mask]),
                         "auc_target": roc_auc_score(labels[t_mask], score[t_mask]),
                         "pauc": roc_auc_score(labels, score, max_fpr=0.1)})
    df = pd.DataFrame(rows)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"saved {args.out}")

    # scores on all 7 machines: only for looking at, not a result (picked on the test labels)
    summ = df.groupby("subset", sort=False).apply(
        lambda g: pd.Series({"official": official(g), "auc_source": g.auc_source.mean(),
                             "auc_target": g.auc_target.mean(), "pauc": g.pauc.mean(),
                             "n_views": g.n_views.iloc[0]}), include_groups=False)
    summ = summ.sort_values("official", ascending=False)
    pct = lambda d: (d * 100).round(1).assign(n_views=d.n_views.astype(int))
    print(f"\ntop {args.top} subsets on all 7 machines (%):")
    print(pct(summ.head(args.top)).to_string())
    print("\nsingle views and all views (%):")
    print(pct(summ[(summ.n_views == 1) | (summ.n_views == V)]).to_string())

    print("\nleave-one-machine-out:")
    held = []
    for mac in machines:
        pick = df[df.machine != mac].groupby("subset").apply(official, include_groups=False).idxmax()
        r = df[(df.machine == mac) & (df.subset == pick)]
        held.append(r)
        print(f"  {mac:11s} picked {pick:45s} held-out hmean {official(r) * 100:.1f}")
    print(f"LOMO official: {official(pd.concat(held)) * 100:.1f}")


if __name__ == "__main__":
    main()
