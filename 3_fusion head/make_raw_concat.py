"""No-head baseline: raw SSLAM features of the chosen views, saved like a training run.

Per view: average the 8 time segments (keep 8 bands x 768), L2-normalise, then concatenate.
--band_avg also averages the bands (768 per view).
"residual" can be used as a view name: near - alpha * far (Kim_LUDO's residual view).

    python "3_fusion head/make_raw_concat.py" --out runs/raw_concat
    python "3_fusion head/make_raw_concat.py" --names wiener near_perc --out runs/raw_wp
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", type=Path, default=Path(__file__).resolve().parent.parent / "embeddings")
    ap.add_argument("--names", nargs="+", default=None, help="views to use (default: all 7)")
    ap.add_argument("--residual", action="store_true", help="add the residual view")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--band_avg", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    stored = json.loads((args.emb_dir / "meta.json").read_text())["views"]
    names = list(args.names or stored)
    if args.residual and "residual" not in names:
        names.append("residual")
    bad = set(names) - set(stored) - {"residual"}
    if bad:
        raise SystemExit(f"unknown views: {sorted(bad)}")
    near, far = stored.index("near"), stored.index("far")

    feats = np.load(args.emb_dir / "feats.npy", mmap_mode="r")   # (N, 7, 8, 8, 768) float16
    per_view = 768 if args.band_avg else 8 * 768
    out = np.empty((len(feats), len(names) * per_view), dtype=np.float32)
    for s in range(0, len(feats), 500):
        x = np.asarray(feats[s:s + 500], dtype=np.float32).mean(2)   # time average
        x = np.stack([x[:, near] - args.alpha * x[:, far] if n == "residual" else x[:, stored.index(n)]
                      for n in names], 1)
        x = x.mean(2) if args.band_avg else x.reshape(len(x), len(names), -1)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        out[s:s + 500] = x.reshape(len(x), -1)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "emb.npy", out)
    shutil.copy(args.emb_dir / "files.csv", args.out / "files.csv")
    (args.out / "config.json").write_text(json.dumps(
        {"head": "none", "views": names, "alpha": args.alpha, "band_avg": args.band_avg}, indent=2))
    print(f"saved {args.out / 'emb.npy'} {out.shape}, views {names}")


if __name__ == "__main__":
    main()
