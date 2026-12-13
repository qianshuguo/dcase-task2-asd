"""Pick the best view subset on raw SSLAM features (no head, no training),
and check the choice honestly with leave-one-machine-out (LOMO).

Features per view: time-averaged SSLAM layer 12, 8 bands kept (8 x 768), L2 per view
(same as make_raw_concat.py). Optional extra view "residual" = near - 0.5 * far (Kim_LUDO).

Concatenating L2-normalised views and taking cosine similarity is the same as averaging
the per-view cosine similarities, so each subset is scored by averaging per-view
similarity matrices (fast; identical to make_raw_concat.py + score.py for the plain bank).

Bank per machine: train normals (plain), optionally + shiftall / memmix entries built per view.
Metrics as in score.py: AUC-source, AUC-target, pAUC; official = harmonic mean over machines.

LOMO: for each machine m, choose the subset with the best official score on the other
6 machines, then score m with that subset. The 7 held-out results together give an
honest estimate of "pick views on known machines, apply to a new machine".

Usage (from dcase-task2-asd/):
    python "3_fusion head/select_views.py"
    python "3_fusion head/select_views.py" --bank shiftall --residual --out runs/select_views_shiftall.csv
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
METADATA = HERE.parent.parent / "final data" / "metadata.csv"
MEMMIX_ALPHA = 0.9


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load_views(emb_dir: Path, rows: np.ndarray, residual: bool, alpha: float):
    """-> names, array (len(rows), V, 6144) float32, L2 per view."""
    names = json.loads((emb_dir / "meta.json").read_text())["views"]
    feats = np.load(emb_dir / "feats.npy", mmap_mode="r")      # (N, 7, 8, 8, 768) float16
    out = np.empty((len(rows), len(names) + residual, 8 * feats.shape[-1]), np.float32)
    for s in range(0, len(rows), 500):
        x = np.asarray(feats[rows[s:s + 500]], np.float32).mean(2)       # (b, 7, 8, 768)
        x = x.reshape(len(x), x.shape[1], -1)
        if residual:
            r = x[:, names.index("near")] - alpha * x[:, names.index("far")]
            x = np.concatenate([x, r[:, None]], 1)
        out[s:s + 500] = l2(x)
    return names + (["residual"] if residual else []), out


def bank_for_view(src: np.ndarray, tgt: np.ndarray, kind: str) -> np.ndarray:
    parts = [src, tgt]
    if kind in ("memmix", "both"):
        mixed = MEMMIX_ALPHA * tgt[:, None] + (1 - MEMMIX_ALPHA) * src[None]
        parts.append(l2(mixed.reshape(-1, src.shape[1])))
    if kind in ("shiftall", "both"):
        parts.append(l2(src + (tgt.mean(0) - src.mean(0))))
    return np.concatenate(parts)


def metrics(labels, domains, scores) -> tuple[float, float, float]:
    anom = labels == 1
    s, t = (domains == "source") | anom, (domains == "target") | anom
    return (roc_auc_score(labels[s], scores[s]), roc_auc_score(labels[t], scores[t]),
            roc_auc_score(labels, scores, max_fpr=0.1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb_dir", type=Path, default=Path("embeddings"))
    ap.add_argument("--bank", default="plain", choices=["plain", "memmix", "shiftall", "both"])
    ap.add_argument("--residual", action="store_true", help="add near - alpha*far as an 8th view")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=15, help="how many subsets to print")
    ap.add_argument("--out", type=Path, default=None, help="save all subsets x machines as CSV")
    args = ap.parse_args()

    files = pd.read_csv(args.emb_dir / "files.csv")
    m = files.merge(pd.read_csv(METADATA), on="file", validate="one_to_one")
    m = m[((m.set == "train") & (m.kind == "normal")) | (m.set == "test")].reset_index(drop=True)
    print(f"loading {len(m)} clips (train normals + test) ...")
    names, X = load_views(args.emb_dir, m["index"].to_numpy(), args.residual, args.alpha)
    V = len(names)
    machines = sorted(m.machine.unique())
    subsets = [c for k in range(1, V + 1) for c in itertools.combinations(range(V), k)]
    print(f"views {names}\nbank {args.bank}, {len(subsets)} subsets x {len(machines)} machines")

    rows = []
    for mac in machines:
        tr = m[(m.machine == mac) & (m.set == "train")]
        te = m[(m.machine == mac) & (m.set == "test")]
        src_i = tr.index[tr.domain == "source"].to_numpy()
        tgt_i = tr.index[tr.domain == "target"].to_numpy()
        labels, domains = te.label.to_numpy(), te.domain.to_numpy()
        # per-view similarity of every test clip to every bank entry
        sims = np.stack([X[te.index, v] @ bank_for_view(X[src_i, v], X[tgt_i, v], args.bank).T
                         for v in range(V)])                       # (V, n_test, n_bank)
        for sub in subsets:
            score = 1 - sims[list(sub)].mean(0).max(1)
            a_s, a_t, p = metrics(labels, domains, score)
            rows.append({"subset": "+".join(names[v] for v in sub), "n_views": len(sub),
                         "machine": mac, "auc_source": a_s, "auc_target": a_t, "pauc": p})
    df = pd.DataFrame(rows)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"saved {args.out}")

    def official(g: pd.DataFrame) -> float:
        return hmean(g[["auc_source", "auc_target", "pauc"]].to_numpy().ravel())

    # ---- all 7 machines (picking on the same machines you report = optimistic)
    summ = df.groupby("subset", sort=False).apply(
        lambda g: pd.Series({"official": official(g), "auc_source": g.auc_source.mean(),
                             "auc_target": g.auc_target.mean(), "pauc": g.pauc.mean(),
                             "n_views": g.n_views.iloc[0]}), include_groups=False)
    summ = summ.sort_values("official", ascending=False)
    pct = lambda d: (d * 100).round(1).assign(n_views=d.n_views.astype(int))
    print(f"\nTop {args.top} subsets, all 7 machines (%):")
    print(pct(summ.head(args.top)).to_string())
    print("\nSingle views and all views (%):")
    print(pct(summ[(summ.n_views == 1) | (summ.n_views == V)]).to_string())

    # ---- leave-one-machine-out
    print("\nLeave-one-machine-out (pick on 6 machines, score the 7th):")
    held = []
    for mac in machines:
        others = df[df.machine != mac]
        pick = others.groupby("subset").apply(official, include_groups=False).idxmax()
        r = df[(df.machine == mac) & (df.subset == pick)]
        held.append(r)
        print(f"  {mac:11s} picked {pick:45s} held-out hmean "
              f"{hmean(r[['auc_source', 'auc_target', 'pauc']].to_numpy().ravel()) * 100:.1f}")
    held = pd.concat(held)
    best = summ.index[0]
    print(f"\nLOMO official (honest):          {official(held) * 100:.1f}")
    print(f"best subset on all 7 (optimistic): {summ.official.iloc[0] * 100:.1f}  ({best})")
    print(f"all {V} views:                      {summ.loc['+'.join(names), 'official'] * 100:.1f}")


if __name__ == "__main__":
    main()
