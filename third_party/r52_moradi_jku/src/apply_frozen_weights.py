"""Apply frozen global fusion weights to pre-computed component anomaly-score CSVs.

This script is the evaluation submission generation step. It:
  1. Loads component anomaly-score CSVs WITHOUT any z-score normalization.
  2. Applies a frozen weight vector (set A or B — global constants, no optimization).
  3. Writes anomaly_score_*.csv and decision_result_*.csv in DCASE format.

No evaluation labels are required. No test-set score distribution is used for
normalization. The decision threshold is score > 0, derived from train-normalised
scores produced by the upstream scoring scripts.

Frozen weight sets
------------------
A  full-dev no-zscore (competitive dev-selected):
     [0.30, 0.10, 0.40, 0.20]
     = beats_wiener_v3 + eat_diff + beats_wiener_v1 + eat_diff_v3
     Selected using all 7 development machine labels; no transductive z-norm.
     Development Omega = 0.6256.

B  LOMO-consensus (frozen evaluation candidate):
     [0.317, 0.097, 0.471, 0.114]
     Derived from 7 per-fold LOMO best weights averaged and renormalised. Each
     fold's weight was selected from held-in machines only. Development Omega
     = 0.6235 (secondary/reference, not out-of-fold).
     Recommended for official evaluation submission.

Component order (must match across all three arguments)
--------------------------------------------------------
  component 1: beats_wiener_v3   (submission_beats_wiener_v3_best)
  component 2: eat_diff          (submission_eat_diff)
  component 3: beats_wiener_v1   (submission_valid_recon_beats_wiener_k3pca256)
  component 4: eat_diff_v3       (submission_eat_diff_v3_best)

Usage
-----
  python apply_frozen_weights.py \\
      --components <dir1> <dir2> <dir3> <dir4> \\
      --weights {A|B} \\
      --output-dir <out>

  python apply_frozen_weights.py \\
      --components submission_beats_wiener_v3_best \\
                   submission_eat_diff \\
                   submission_valid_recon_beats_wiener_k3pca256 \\
                   submission_eat_diff_v3_best \\
      --weights B \\
      --output-dir submission_eval_lomo_consensus

Custom weights
--------------
  python apply_frozen_weights.py --components ... --custom-weights 0.30 0.10 0.40 0.20 ...
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Frozen weight sets (global constants — never optimised from evaluation data)
# ---------------------------------------------------------------------------
WEIGHT_SETS: Dict[str, np.ndarray] = {
    "A": np.array([0.30, 0.10, 0.40, 0.20]),   # full-dev no-zscore, competitive dev-selected
    "B": np.array([0.317, 0.097, 0.471, 0.114]),  # LOMO-consensus, frozen evaluation candidate
}

WEIGHT_DESCRIPTIONS = {
    "A": "full-dev no-zscore, competitive dev-selected  [0.30, 0.10, 0.40, 0.20]  dev Omega 0.6256",
    "B": "LOMO-consensus, frozen evaluation candidate  [0.317, 0.097, 0.471, 0.114]  dev Omega 0.6235",
}


# ---------------------------------------------------------------------------
def load_scores_no_zscore(component_dirs: List[str]) -> Dict[str, Dict]:
    """Load component anomaly-score CSVs WITHOUT any z-score normalization.

    Each score is used exactly as written by the upstream scoring script
    (score_ldknn_target_robust.py / score_eat_wiener_v3.py), which already
    applies train-only z-score normalization internally. A second z-score
    using the test-clip score distribution would be transductive and is
    deliberately omitted here.
    """
    per_key: Dict[str, Dict[str, pd.DataFrame]] = {}
    for cdir in component_dirs:
        root = Path(cdir)
        if not root.exists():
            raise FileNotFoundError(f"Component directory not found: {root}")
        found = list(root.glob("anomaly_score_*_section_*.csv"))
        if not found:
            raise FileNotFoundError(f"No anomaly_score_*.csv files in: {root}")
        for p in sorted(found):
            key = p.name
            df = pd.read_csv(p, header=None).iloc[:, :2]
            df.columns = ["filename", "score"]
            df["score"] = df["score"].astype(float)
            # NO z-score normalisation — scores are already train-normalised.
            per_key.setdefault(key, {})[cdir] = df

    common = sorted(k for k, d in per_key.items() if all(c in d for c in component_dirs))
    if not common:
        raise ValueError("No CSV keys are common across all component directories.")

    data: Dict[str, Dict] = {}
    for key in common:
        base = per_key[key][component_dirs[0]][["filename"]].copy()
        S_cols = []
        for cdir in component_dirs:
            df = per_key[key][cdir]
            if not base["filename"].equals(df["filename"]):
                df = df.set_index("filename").reindex(base["filename"]).reset_index()
            S_cols.append(df["score"].values.astype(float))
        S = np.stack(S_cols, axis=1)  # [N, num_components]
        parts = key.replace("anomaly_score_", "").replace(".csv", "").rsplit("_section_", 1)
        data[key] = {
            "filename": base["filename"].values,
            "S": S,
            "machine": parts[0],
            "section": parts[1] if len(parts) > 1 else "00",
        }
    return data


def write_submission(data: Dict[str, Dict], w: np.ndarray, out_dir: Path) -> int:
    """Write fused anomaly-score and decision-result CSVs in DCASE format.

    Decision threshold is score > 0. This threshold is valid because the
    upstream scoring scripts produce train-normalised z-scores where 0
    corresponds to the mean training-set score.

    Returns the number of CSV pairs written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_written = 0
    for key, item in sorted(data.items()):
        fused = item["S"] @ w
        filenames = item["filename"]

        score_path   = out_dir / key
        decision_key = key.replace("anomaly_score_", "decision_result_")
        decision_path = out_dir / decision_key

        with score_path.open("w", newline="") as f:
            wr = csv.writer(f)
            for fname, score in zip(filenames, fused):
                wr.writerow([fname, float(score)])
        with decision_path.open("w", newline="") as f:
            wr = csv.writer(f)
            for fname, score in zip(filenames, fused):
                wr.writerow([fname, int(score > 0)])
        pairs_written += 1

    return pairs_written


def verify_output(out_dir: Path, machines: List[str]) -> bool:
    """Check that every expected machine has anomaly-score and decision-result CSVs."""
    ok = True
    for m in machines:
        ascore  = out_dir / f"anomaly_score_{m}_section_00.csv"
        decis   = out_dir / f"decision_result_{m}_section_00.csv"
        for p in (ascore, decis):
            if not p.exists():
                print(f"  MISSING: {p.name}")
                ok = False
            elif p.stat().st_size == 0:
                print(f"  EMPTY:   {p.name}")
                ok = False
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--components", nargs="+", required=True,
        help="Paths to component anomaly-score directories (order must be fixed: "
             "beats_v3, eat_diff, beats_v1, eat_diff_v3)",
    )
    ap.add_argument(
        "--weights", choices=list(WEIGHT_SETS.keys()), default="B",
        help="Frozen weight set: A=full-dev no-zscore, B=LOMO-consensus (default: B)",
    )
    ap.add_argument(
        "--custom-weights", nargs="+", type=float, default=None,
        help="Override with custom weight values (must sum to ~1, one per component)",
    )
    ap.add_argument(
        "--output-dir", required=True,
        help="Output directory for fused DCASE submission CSVs",
    )
    args = ap.parse_args()

    # -----------------------------------------------------------------------
    # Weight selection — frozen constants only, no optimization
    # -----------------------------------------------------------------------
    if args.custom_weights is not None:
        w = np.array(args.custom_weights, dtype=float)
        if len(w) != len(args.components):
            ap.error(f"--custom-weights: got {len(w)} values but {len(args.components)} components")
        w_sum = w.sum()
        if abs(w_sum - 1.0) > 0.01:
            print(f"  WARNING: weights sum to {w_sum:.4f}, not 1.0; renormalising.")
            w /= w_sum
        weight_label = f"custom  {np.round(w, 4)}"
    else:
        w = WEIGHT_SETS[args.weights].copy()
        if len(w) != len(args.components):
            ap.error(
                f"Weight set {args.weights} has {len(w)} weights but "
                f"{len(args.components)} components were provided."
            )
        weight_label = f"{args.weights}  {WEIGHT_DESCRIPTIONS[args.weights]}"

    out_dir = Path(args.output_dir)

    print("=" * 70)
    print("apply_frozen_weights.py — evaluation submission generation")
    print("=" * 70)
    print(f"Components ({len(args.components)}):")
    for i, c in enumerate(args.components):
        print(f"  [{i}] {c}  (w={w[i]:.4f})")
    print(f"Weight set: {weight_label}")
    print(f"Output dir: {out_dir}")
    print()

    # -----------------------------------------------------------------------
    # Load — no z-score normalization
    # -----------------------------------------------------------------------
    print("Loading component scores (no z-score normalization)...")
    data = load_scores_no_zscore(args.components)
    machines = sorted({v["machine"] for v in data.values()})
    print(f"  {len(data)} CSVs loaded  |  machines: {machines}")
    print()

    # -----------------------------------------------------------------------
    # Fuse and write
    # -----------------------------------------------------------------------
    pairs = write_submission(data, w, out_dir)
    print(f"Wrote {pairs} anomaly-score + {pairs} decision-result CSVs → {out_dir}")
    print()

    # -----------------------------------------------------------------------
    # Verify output
    # -----------------------------------------------------------------------
    print("Verifying output...")
    ok = verify_output(out_dir, machines)
    total_csvs = len(list(out_dir.glob("*.csv")))
    print(f"  Total CSVs: {total_csvs}  (expected {2 * len(machines)})")
    if ok:
        print("  All files present and non-empty.")
    else:
        print("  WARNING: some files are missing or empty.")

    print()
    print("Compliance checklist:")
    print("  [x] No evaluation labels used")
    print("  [x] No test-score distribution used for normalization")
    print("  [x] Weights are frozen global constants (no optimization)")
    print("  [x] Decision threshold = score > 0 (train-derived)")
    print("  [x] Output: anomaly_score_<machine>_section_<sec>.csv")
    print("  [x] Output: decision_result_<machine>_section_<sec>.csv")


if __name__ == "__main__":
    main()
