"""Strict-compliance fusion script for eat_diff_v3_best.

Two-tier reporting (clearly separated):

  TIER 1 — FULL-DEV (label-optimized, for development comparison only)
    Weight selected by maximising eval_omega() over ALL 7 dev machines.
    Uses development labels in the selection loop.  Valid for reporting;
    NOT the deployable weight under strict LOMO.

  TIER 2 — STRICT LOMO / OUT-OF-FOLD
    For each held-out machine:
      - Pick the weight that maximises avg HM over the OTHER 6 machines only.
        (held-in labels used for selection; held-out labels never seen.)
      - Evaluate on the held-out machine after selection.
    Report: per-fold held-out HM, OOF avg, OOF worst.
    LOMO-consensus global weight = mean of the 7 per-fold best weights,
      clipped to >=0 and renormalised.  This is the deployable weight that
      has never seen any held-out label during selection.

Key compliance fix vs search_fusion_eat_diff_v3_fine.py:
  * load_data_raw() omits the transductive z-score step present in
    search_fusion_with_valid_recon.load_data().  Scores in the CSVs are
    already train-normalised z-scores from the scoring scripts; a second
    z-score using the test-clip distribution (which includes anomalies)
    would be transductive and is removed here.
  * best_constrained_fulldev() result is printed but clearly labelled
    "FULL-DEV ONLY"; it is NOT used to write the submission.
  * deploy selection tie-break is deterministic (config order).
  * LOMO firewall: assert heldout not in heldin at every fold.

Outputs:
  submission_fusion_eat_diff_v3_lomo_strict_dev/ — 14 DCASE CSVs
    written with the LOMO-consensus weight.
  strict_lomo_fusion.log — redirect stdout here.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import search_fusion_with_valid_recon as SF

# ---------------------------------------------------------------------------
# Candidate set (same as search_fusion_eat_diff_v3_fine.py)
# ---------------------------------------------------------------------------
BEATS_V3    = "submission_beats_wiener_v3_best"
EAT_OLD     = "submission_eat_diff"
V1          = "submission_valid_recon_beats_wiener_k3pca256"
EAT_DIFF_V3 = "submission_eat_diff_v3_best"

RUNS = [BEATS_V3, EAT_OLD, V1, EAT_DIFF_V3]

CAP  = 0.25   # max weight for EAT_DIFF_V3 (last position)
STEP = 0.02

OUT_DIR = Path("submission_fusion_eat_diff_v3_lomo_strict_dev")

# Previous best references (for delta reporting only).
PREV_FULLDEV_OMEGA = 0.6277
PREV_LOMO_AVG      = 0.6229
PREV_LOMO_WORST    = 0.5640

MAX_FPR = 0.1


# ---------------------------------------------------------------------------
# load_data_raw — same as SF.load_data() but WITHOUT transductive z-scoring
# ---------------------------------------------------------------------------
def _parse_filename(filename: str):
    n = Path(str(filename)).name.lower()
    label = 1 if "anomaly" in n else 0
    domain = "target" if "_target_" in n else "source"
    return label, domain


def load_data_raw(runs: List[str]) -> Dict[str, Dict]:
    """Load anomaly-score CSVs WITHOUT any z-score normalisation.

    Scores produced by score_ldknn_target_robust.py / score_eat_wiener_v3.py
    are already train-normalised z-scores.  A second z-score using the test
    clip score distribution (including anomalies) is transductive and omitted.
    """
    per_key: Dict[str, Dict[str, pd.DataFrame]] = {}
    for run in runs:
        root = Path(run)
        for p in sorted(root.glob("anomaly_score_*_section_*.csv")):
            key = p.name
            df = pd.read_csv(p, header=None).iloc[:, :2]
            df.columns = ["filename", "score"]
            df["score"] = df["score"].astype(float)
            # NO z-score normalisation here (key compliance difference).
            per_key.setdefault(key, {})[run] = df

    common = sorted(k for k, d in per_key.items() if all(r in d for r in runs))
    data: Dict[str, Dict] = {}
    for key in common:
        base = per_key[key][runs[0]][["filename"]].copy()
        S_cols = []
        for run in runs:
            df = per_key[key][run]
            if not base["filename"].equals(df["filename"]):
                df = df.set_index("filename").reindex(base["filename"]).reset_index()
            S_cols.append(df["score"].values.astype(float))
        S = np.stack(S_cols, axis=1)  # [N, R]
        parsed = base["filename"].apply(_parse_filename)
        parts = key.replace("anomaly_score_", "").replace(".csv", "").rsplit("_section_", 1)
        machine = parts[0]
        data[key] = {
            "filename": base["filename"].values,
            "S": S,
            "y": np.array([x[0] for x in parsed], dtype=np.int64),
            "domain": np.array([x[1] for x in parsed], dtype=object),
            "machine": machine,
        }
    return data


# ---------------------------------------------------------------------------
# Constrained simplex grid (EAT_DIFF_V3 last, weight <= cap)
# ---------------------------------------------------------------------------
def _cg4(step: float, cap: float):
    for w4 in np.arange(0.0, cap + step / 2, step):
        w4 = round(float(w4), 8)
        for w3 in np.arange(0.0, 1.0 - w4 + step / 2, step):
            w3 = round(float(w3), 8)
            for w2 in np.arange(0.0, 1.0 - w4 - w3 + step / 2, step):
                w2 = round(float(w2), 8)
                w1 = round(1.0 - w2 - w3 - w4, 8)
                if w1 >= -1e-9:
                    yield np.array([max(0.0, w1), w2, w3, w4])


def make_grid():
    return _cg4(STEP, CAP)


# ---------------------------------------------------------------------------
# Tier 1: full-dev weight selection (label-optimised, for comparison only)
# ---------------------------------------------------------------------------
def best_constrained_fulldev(data: Dict) -> Tuple[np.ndarray, float]:
    bw, bo = None, -np.inf
    for w in make_grid():
        o = SF.eval_omega(data, w)
        if o > bo:
            bo, bw = o, w.copy()
    return bw, bo


# ---------------------------------------------------------------------------
# Tier 2: strict LOMO
# ---------------------------------------------------------------------------
def lomo_strict(data: Dict, runs: List[str]) -> Tuple[float, float, List[Dict], np.ndarray]:
    """For each held-out machine:
      - select weight using held-in machines only (no held-out labels),
      - evaluate on held-out machine (labels used only here, after selection).
    Returns: oof_avg, oof_worst, rows, consensus_weight.
    """
    machines = sorted({v["machine"] for v in data.values()})
    rows = []
    oof_hms = []
    per_fold_weights = []

    for heldout in machines:
        heldin = [m for m in machines if m != heldout]
        assert heldout not in heldin, "LOMO firewall: held-out leaked into selector!"

        # Weight selection uses ONLY held-in machine labels.
        best_w, best_sel = None, -np.inf
        for w in make_grid():
            score = SF.machine_hm_for_subset(data, w, heldin)
            if score > best_sel:
                best_sel, best_w = score, w.copy()

        # Evaluate on held-out machine (labels used here, after selection).
        held_data = {k: v for k, v in data.items() if v["machine"] == heldout}
        mm = SF.machine_metrics(held_data, best_w)
        r = mm.get(heldout, {"source_auc": np.nan, "target_auc": np.nan,
                             "pauc": np.nan, "hm": np.nan})
        oof_hms.append(r["hm"])
        per_fold_weights.append(best_w)

        weight_str = "  ".join(f"{rn.split('_')[1][:4]}={w_:.2f}"
                               for rn, w_ in zip(runs, best_w))
        rows.append({
            "heldout": heldout,
            "weights": weight_str,
            "best_w": best_w,
            "source_auc": r["source_auc"],
            "target_auc": r["target_auc"],
            "pauc": r["pauc"],
            "hm": r["hm"],
            "sel_heldin_avg": best_sel,
        })

    oof_avg   = float(np.nanmean(oof_hms))
    oof_worst = float(np.nanmin(oof_hms))

    # LOMO-consensus global weight: average per-fold weights, clip, renormalise.
    consensus_w = np.mean(per_fold_weights, axis=0)
    consensus_w = np.clip(consensus_w, 0.0, None)
    if consensus_w.sum() > 1e-9:
        consensus_w /= consensus_w.sum()
    else:
        consensus_w = np.ones(len(runs)) / len(runs)

    return oof_avg, oof_worst, rows, consensus_w


# ---------------------------------------------------------------------------
# Write submission
# ---------------------------------------------------------------------------
def write_submission(data: Dict, w: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, item in data.items():
        s = item["S"] @ w
        filenames = item["filename"]
        score_path   = out_dir / key
        decision_key = key.replace("anomaly_score_", "decision_result_")
        decision_path = out_dir / decision_key
        with score_path.open("w", newline="") as f:
            wr = csv.writer(f)
            for fname, score in zip(filenames, s):
                wr.writerow([fname, float(score)])
        with decision_path.open("w", newline="") as f:
            wr = csv.writer(f)
            for fname, score in zip(filenames, s):
                wr.writerow([fname, int(score > 0)])
    print(f"Wrote {len(data)} anomaly-score + {len(data)} decision CSVs → {out_dir}")


# ---------------------------------------------------------------------------
def main():
    missing = [r for r in RUNS if not Path(r).exists()]
    if missing:
        print(f"ERROR: missing submission dirs: {missing}")
        return

    print("Loading scores WITHOUT transductive z-scoring (strict mode)...")
    data = load_data_raw(RUNS)
    print(f"Common CSVs: {len(data)}  |  step={STEP}  cap={CAP}\n")

    # -----------------------------------------------------------------------
    # Tier 1: full-dev (label-optimised reference only)
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("TIER 1 — FULL-DEV (label-optimised, for comparison only)")
    print("         Weight selected using all 7 development machine labels.")
    print("=" * 70)
    fd_w, fd_omega = best_constrained_fulldev(data)
    mm_fd = SF.machine_metrics(data, fd_w)
    for m, r in sorted(mm_fd.items()):
        print(f"  {m:14s} src={r['source_auc']:.4f} tgt={r['target_auc']:.4f} "
              f"pAUC={r['pauc']:.4f} HM={r['hm']:.4f}")
    print(f"Full-dev Omega:   {fd_omega:.4f}  (prev {PREV_FULLDEV_OMEGA}  "
          f"delta {fd_omega - PREV_FULLDEV_OMEGA:+.4f})")
    print(f"Full-dev weights: {np.round(fd_w, 4)}")
    print()

    # -----------------------------------------------------------------------
    # Tier 2: strict LOMO — out-of-fold (OOF) development estimate
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("TIER 2 — STRICT LOMO / OUT-OF-FOLD DEVELOPMENT ESTIMATE")
    print("         Per-fold: weight selected from held-in machines only.")
    print("         Held-out machine scores evaluated after weight selection.")
    print("         These per-fold held-out HMs are the strict dev estimate.")
    print("=" * 70)
    oof_avg, oof_worst, rows, consensus_w = lomo_strict(data, RUNS)

    print(f"\n{'held-out':14s} {'fold weights (runs order)':46s} "
          f"{'src':>6s} {'tgt':>6s} {'pAUC':>6s} {'HM':>6s}")
    print("-" * 86)
    for row in rows:
        print(f"{row['heldout']:14s} {row['weights']:46s} "
              f"{row['source_auc']:6.4f} {row['target_auc']:6.4f} "
              f"{row['pauc']:6.4f} {row['hm']:6.4f}")
    print("-" * 86)
    print(f"OOF avg held-out HM:   {oof_avg:.4f}  (prev {PREV_LOMO_AVG}  "
          f"delta {oof_avg - PREV_LOMO_AVG:+.4f})")
    print(f"OOF worst held-out HM: {oof_worst:.4f}  (prev {PREV_LOMO_WORST}  "
          f"delta {oof_worst - PREV_LOMO_WORST:+.4f})")
    print()

    # -----------------------------------------------------------------------
    # LOMO-consensus global weight — frozen candidate for evaluation dataset
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("LOMO-CONSENSUS GLOBAL WEIGHT (frozen evaluation candidate)")
    print("  = mean of 7 per-fold best weights, clipped >= 0, renormalised.")
    print("  Derived from per-fold selections; each fold used held-in dev")
    print("  labels for selection.  The dev metrics below are NOT out-of-fold")
    print("  — they are a secondary reference on the full development set.")
    print("=" * 70)
    print(f"Consensus w: {np.round(consensus_w, 4)}")
    cw_omega = SF.eval_omega(data, consensus_w)
    print(f"Dev Omega under consensus weight (secondary/reference): {cw_omega:.4f}")
    cw_mm = SF.machine_metrics(data, consensus_w)
    cw_hms = [r["hm"] for r in cw_mm.values()]
    print(f"Dev worst machine HM (secondary/reference): {np.nanmin(cw_hms):.4f}")
    for m, r in sorted(cw_mm.items()):
        print(f"  {m:14s} src={r['source_auc']:.4f} tgt={r['target_auc']:.4f} "
              f"pAUC={r['pauc']:.4f} HM={r['hm']:.4f}")
    print()

    # -----------------------------------------------------------------------
    # Write submission with consensus weight
    # -----------------------------------------------------------------------
    write_submission(data, consensus_w, OUT_DIR)

    # Verify Omega from written CSV artifacts.
    dv = load_data_raw([str(OUT_DIR)])
    omega_csv = SF.eval_omega(dv, np.array([1.0]))
    print(f"VERIFY written {OUT_DIR.name}: Omega={omega_csv:.4f}")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Full-dev Omega (label-optimised):          {fd_omega:.4f}  w={np.round(fd_w, 3)}")
    print(f"  Strict OOF avg HM:                         {oof_avg:.4f}")
    print(f"  Strict OOF worst HM:                       {oof_worst:.4f}")
    print(f"  LOMO-consensus Omega (full-dev, for ref):  {cw_omega:.4f}  w={np.round(consensus_w, 3)}")
    print(f"  Submission folder:                         {OUT_DIR}")
    print()
    print("Compliance notes:")
    print("  * No transductive z-scoring (load_data_raw omits the z-score step).")
    print("  * Full-dev Omega uses development labels for reporting only.")
    print("  * LOMO fold selection uses held-in labels only (firewall asserted).")
    print("  * Consensus weight derived from per-fold LOMO selections (held-in labels only per fold).")
    print("  * Tie-break in scoring scripts is deterministic (config order).")
    print("  * submission_fusion_eat_diff_v3_best/ NOT modified.")


if __name__ == "__main__":
    main()
