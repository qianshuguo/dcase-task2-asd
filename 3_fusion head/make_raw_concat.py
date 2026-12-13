"""Baseline without a head. Per view: average over time (keep the 8 bands, 8 x 768),
or with --band_avg also over bands (768); L2 each view, then concatenate the chosen views.
Default (bands kept, 7 views -> 43,008-d) is the "raw concat 64.1" baseline;
--band_avg (7 views -> 5,376-d) has the same size as the per_view head output.

--residual adds Kim_LUDO's Residual View as one extra block:
    residual = near - alpha * far      (on the time-averaged SSLAM features, alpha 0.5)
--names picks views by name instead of --views; "residual" is allowed as a name.
Saves emb.npy + files.csv so score.py / quick_test.py can read it.

Usage (from dcase-task2-asd/):
    python "3_fusion head/make_raw_concat.py" --views 7 --out runs/raw_concat
    python "3_fusion head/make_raw_concat.py" --views 7 --band_avg --out runs/raw_concat_bandavg
    python "3_fusion head/make_raw_concat.py" --views 7 --residual --out runs/raw_7v_res
    python "3_fusion head/make_raw_concat.py" --names wiener residual --out runs/raw_wiener_res
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

VIEW_SETS = {2: [0, 1], 3: [0, 1, 2], 7: list(range(7))}  # same order as token_prep / meta.json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", type=Path, default=Path("embeddings"))
    ap.add_argument("--views", type=int, default=7, choices=sorted(VIEW_SETS))
    ap.add_argument("--names", nargs="+", default=None, help="view names, overrides --views")
    ap.add_argument("--residual", action="store_true", help="append near - alpha * far")
    ap.add_argument("--alpha", type=float, default=0.5, help="residual coefficient (Kim: 0.5)")
    ap.add_argument("--band_avg", action="store_true", help="also average the 8 bands")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    all_names = json.loads((args.emb_dir / "meta.json").read_text())["views"]
    names = args.names or [all_names[i] for i in VIEW_SETS[args.views]]
    if args.residual and "residual" not in names:
        names = names + ["residual"]
    bad = set(names) - set(all_names) - {"residual"}
    if bad:
        raise SystemExit(f"unknown views: {sorted(bad)}")
    near, far = all_names.index("near"), all_names.index("far")

    feats = np.load(args.emb_dir / "feats.npy", mmap_mode="r")  # (N, 7, 8, 8, 768) float16
    per_view = feats.shape[-1] * (1 if args.band_avg else feats.shape[3])
    out = np.empty((feats.shape[0], len(names) * per_view), dtype=np.float32)
    for start in range(0, feats.shape[0], 500):
        x = np.asarray(feats[start:start + 500], dtype=np.float32).mean(2)  # (b, 7, 8, 768)
        blocks = [x[:, near] - args.alpha * x[:, far] if n == "residual" else x[:, all_names.index(n)]
                  for n in names]
        x = np.stack(blocks, 1)                                               # (b, V, 8, 768)
        x = x.mean(2) if args.band_avg else x.reshape(len(x), len(names), -1)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        out[start:start + 500] = x.reshape(len(x), -1)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "emb.npy", out)
    shutil.copy(args.emb_dir / "files.csv", args.out / "files.csv")
    (args.out / "config.json").write_text(json.dumps(
        {"head": "none", "views": names, "residual_alpha": args.alpha if "residual" in names else None,
         "band_avg": args.band_avg, "emb_shape": list(out.shape)}, indent=2))
    print(f"saved {args.out / 'emb.npy'} {out.shape}  views {names}")


if __name__ == "__main__":
    main()
