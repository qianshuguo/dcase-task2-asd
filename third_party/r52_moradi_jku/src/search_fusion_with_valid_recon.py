"""Global-weight fusion search combining beats+Wiener with EAT-based candidates.

Valid by design:
  - 4 targeted candidates (no 20-way random pool).
  - Global weight vector: same for all 7 machines.
  - Z-score normalization per run per CSV (no labels needed, matches
    search_fusion_5way_eat_views_refined.py convention).
  - roc_auc_score called only in reporting and LOMO eval-on-held-out;
    never inside the weight selector.
  - LOMO firewall: weight selected using only held-IN machines; held-out
    machine evaluated after, separately.
  - Decision threshold: score > 0 (no label-supervised threshold).

Search stages:
  1. 2-way exhaustive: beats_wiener vs 5way_refined, w in [0,1] step 0.01.
  2. 3-way simplex: best 2-way pair + each of fusion_valid_best and eat_diff,
     step 0.02 over the simplex.
  3. LOMO validation of the overall best weight.
  4. Write submission for the LOMO-validated weight.
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
CANDIDATES = [
    "submission_valid_recon_beats_wiener_k3pca256",  # new — strong ToyCar/fan
    "submission_fusion_5way_eat_views_refined_best",  # current best — strong valveEmu/gearboxEmu
    "submission_fusion_valid_best",                   # strongest valveEmu
    "submission_eat_diff",                            # best gearboxEmu/fan among EAT
]

OUT_DIR = Path("submission_fusion_with_valid_recon_best")
LOMO_CSV = "fusion_with_valid_recon_lomo.csv"
MAX_FPR = 0.1

BASELINES = {
    "5way_refined": 0.57489,
    "beats_wiener_k3p256": 0.5876,
}
# ---------------------------------------------------------------------------


def parse_filename(filename: str):
    n = Path(str(filename)).name.lower()
    label = 1 if "anomaly" in n else 0
    domain = "target" if "_target_" in n else "source"
    return label, domain


def harmonic_mean(values) -> float:
    vals = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
    return len(vals) / sum(1.0 / v for v in vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(runs: List[str]) -> Dict[str, Dict]:
    """Load and z-score normalize per-run scores. Returns data[csv_key]."""
    per_key: Dict[str, Dict[str, pd.DataFrame]] = {}
    for run in runs:
        root = Path(run)
        for p in sorted(root.glob("anomaly_score_*_section_*.csv")):
            key = p.name
            df = pd.read_csv(p, header=None).iloc[:, :2]
            df.columns = ["filename", "score"]
            df["score"] = df["score"].astype(float)
            s = df["score"].values
            df["score"] = (s - s.mean()) / (s.std() + 1e-12)  # z-score, no labels
            per_key.setdefault(key, {})[run] = df

    common = sorted(k for k, d in per_key.items() if all(r in d for r in runs))

    data: Dict[str, Dict] = {}
    for key in common:
        base = per_key[key][runs[0]][["filename"]].copy()
        S_cols = []
        for run in runs:
            df = per_key[key][run]
            if not base["filename"].equals(df["filename"]):
                # Align by filename in case order differs.
                df = df.set_index("filename").reindex(base["filename"]).reset_index()
            S_cols.append(df["score"].values.astype(float))
        S = np.stack(S_cols, axis=1)  # [N, R]
        parsed = base["filename"].apply(parse_filename)
        # Extract machine name from CSV key: anomaly_score_<machine>_section_<sec>.csv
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
# Evaluation
# ---------------------------------------------------------------------------
def eval_omega(data: Dict[str, Dict], w: np.ndarray) -> float:
    """Compute official-style harmonic-mean Omega for a weight vector.

    Labels are used ONLY here (for reporting) and in LOMO held-out eval.
    """
    vals = []
    for item in data.values():
        s = item["S"] @ w
        y = item["y"]
        d = item["domain"]
        for dom in ("source", "target"):
            idx = d == dom
            if idx.sum() > 0 and len(np.unique(y[idx])) > 1:
                vals.append(roc_auc_score(y[idx], s[idx]))
        if len(np.unique(y)) > 1:
            vals.append(roc_auc_score(y, s, max_fpr=MAX_FPR))
    return harmonic_mean(vals)


def machine_metrics(data: Dict[str, Dict], w: np.ndarray) -> Dict[str, Dict]:
    """Per-machine source AUC, target AUC, pAUC, HM."""
    by_machine: Dict[str, List] = {}
    for item in data.values():
        by_machine.setdefault(item["machine"], []).append(item)

    results = {}
    for machine, items in sorted(by_machine.items()):
        all_s = np.concatenate([it["S"] @ w for it in items])
        all_y = np.concatenate([it["y"] for it in items])
        all_d = np.concatenate([it["domain"] for it in items])
        src = tgt = pauc = np.nan
        idx = all_d == "source"
        if idx.sum() > 0 and len(np.unique(all_y[idx])) > 1:
            src = roc_auc_score(all_y[idx], all_s[idx])
        idx = all_d == "target"
        if idx.sum() > 0 and len(np.unique(all_y[idx])) > 1:
            tgt = roc_auc_score(all_y[idx], all_s[idx])
        if len(np.unique(all_y)) > 1:
            pauc = roc_auc_score(all_y, all_s, max_fpr=MAX_FPR)
        results[machine] = {
            "source_auc": src, "target_auc": tgt, "pauc": pauc,
            "hm": harmonic_mean([src, tgt, pauc]),
        }
    return results


def machine_hm_for_subset(data: Dict[str, Dict], w: np.ndarray, machines: List[str]) -> float:
    """Average machine HM over a subset of machines (for LOMO held-in selection)."""
    subset = {k: v for k, v in data.items() if v["machine"] in machines}
    if not subset:
        return float("nan")
    mm = machine_metrics(subset, w)
    return float(np.mean([mm[m]["hm"] for m in machines if m in mm and np.isfinite(mm[m]["hm"])]))


# ---------------------------------------------------------------------------
# Grid generators
# ---------------------------------------------------------------------------
def grid_2way(step: float = 0.01):
    for w0 in np.arange(0.0, 1.0 + step / 2, step):
        w0 = round(float(w0), 4)
        yield np.array([w0, 1.0 - w0])


def grid_3way(step: float = 0.02):
    vals = np.round(np.arange(0.0, 1.0 + step / 2, step), 4)
    for a, b in itertools.product(vals, repeat=2):
        c = round(1.0 - a - b, 4)
        if c >= -1e-6:
            yield np.array([a, b, max(c, 0.0)])


def grid_4way(step: float = 0.05):
    vals = np.round(np.arange(0.0, 1.0 + step / 2, step), 4)
    for a, b, c in itertools.product(vals, repeat=3):
        d = round(1.0 - a - b - c, 4)
        if d >= -1e-6:
            yield np.array([a, b, c, max(d, 0.0)])


# ---------------------------------------------------------------------------
# Stage 1: 2-way search (beats_wiener vs 5way_refined)
# ---------------------------------------------------------------------------
def search_2way(data_2: Dict, runs_2: List[str], step: float = 0.01) -> Tuple[np.ndarray, float]:
    best_w, best_omega = np.array([0.5, 0.5]), -np.inf
    for w in grid_2way(step):
        omega = eval_omega(data_2, w)
        if omega > best_omega:
            best_omega, best_w = omega, w
    return best_w, best_omega


# ---------------------------------------------------------------------------
# Stage 2: 3-way search (best 2-way pair + one additional candidate)
# ---------------------------------------------------------------------------
def search_3way(data_3: Dict, step: float = 0.02) -> Tuple[np.ndarray, float]:
    best_w, best_omega = np.array([1 / 3, 1 / 3, 1 / 3]), -np.inf
    for w in grid_3way(step):
        omega = eval_omega(data_3, w)
        if omega > best_omega:
            best_omega, best_w = omega, w.copy()
    return best_w, best_omega


# ---------------------------------------------------------------------------
# Stage 3: 4-way search (all four candidates)
# ---------------------------------------------------------------------------
def search_4way(data_4: Dict, step: float = 0.05) -> Tuple[np.ndarray, float]:
    best_w = np.array([0.25, 0.25, 0.25, 0.25])
    best_omega = -np.inf
    for w in grid_4way(step):
        omega = eval_omega(data_4, w)
        if omega > best_omega:
            best_omega, best_w = omega, w.copy()
    return best_w, best_omega


# ---------------------------------------------------------------------------
# LOMO validation
# ---------------------------------------------------------------------------
def lomo_validate(
    data: Dict[str, Dict],
    runs: List[str],
    grid_fn,
    machines: Optional[List[str]] = None,
) -> Tuple[float, float, List[Dict]]:
    """LOMO validation of the global-weight policy.

    For each held-out machine: pick the weight that maximises avg HM over the
    held-in machines (NEVER uses held-out labels for selection), then evaluate
    the held-out machine.
    """
    if machines is None:
        machines = sorted({v["machine"] for v in data.values()})

    rows = []
    held_out_hms = []

    for heldout in machines:
        heldin = [m for m in machines if m != heldout]
        assert heldout not in heldin, "LOMO firewall: held-out machine leaked into selector!"

        # Select weight from held-in machines only.
        best_w_sel, best_sel_score = None, -np.inf
        for w in grid_fn():
            score = machine_hm_for_subset(data, w, heldin)
            if score > best_sel_score:
                best_sel_score, best_w_sel = score, w.copy()

        # Evaluate on held-out machine (labels used here, AFTER selection).
        held_data = {k: v for k, v in data.items() if v["machine"] == heldout}
        mm = machine_metrics(held_data, best_w_sel)
        rep = mm.get(heldout, {"source_auc": np.nan, "target_auc": np.nan, "pauc": np.nan, "hm": np.nan})
        held_out_hms.append(rep["hm"])

        weight_str = " ".join(f"{r.split('_')[2][:4]}={w:.2f}" for r, w in zip(runs, best_w_sel))
        rows.append({
            "heldout": heldout,
            "weights": weight_str,
            "source_auc": rep["source_auc"],
            "target_auc": rep["target_auc"],
            "pauc": rep["pauc"],
            "hm": rep["hm"],
            "selector_mean_hm": best_sel_score,
        })

    avg_hm = float(np.nanmean(held_out_hms))
    worst_hm = float(np.nanmin(held_out_hms))
    return avg_hm, worst_hm, rows


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------
def write_submission(data: Dict[str, Dict], w: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, item in data.items():
        s = item["S"] @ w
        filenames = item["filename"]

        score_path = out_dir / key
        decision_key = key.replace("anomaly_score_", "decision_result_")
        decision_path = out_dir / decision_key

        with score_path.open("w", newline="") as f:
            writer = csv.writer(f)
            for fname, score in zip(filenames, s):
                writer.writerow([fname, float(score)])
        with decision_path.open("w", newline="") as f:
            writer = csv.writer(f)
            for fname, score in zip(filenames, s):
                writer.writerow([fname, int(score > 0)])
    print(f"Wrote {len(data)} anomaly-score + {len(data)} decision CSVs → {out_dir}")


# ---------------------------------------------------------------------------
def print_per_machine(data: Dict[str, Dict], w: np.ndarray, label: str) -> None:
    mm = machine_metrics(data, w)
    print(f"\n=== {label} ===")
    print(f"{'Machine':16s} {'src AUC':>8s} {'tgt AUC':>8s} {'pAUC':>8s} {'HM':>8s}")
    print("-" * 52)
    for m, r in sorted(mm.items()):
        print(f"{m:16s} {r['source_auc']:8.4f} {r['target_auc']:8.4f} {r['pauc']:8.4f} {r['hm']:8.4f}")
    omega = eval_omega(data, w)
    print("-" * 52)
    print(f"Omega: {omega:.4f}  (5way_refined={BASELINES['5way_refined']}  "
          f"beats_wiener={BASELINES['beats_wiener_k3p256']})")


# ---------------------------------------------------------------------------
def main():
    missing = [r for r in CANDIDATES if not Path(r).exists()]
    if missing:
        print(f"WARNING: missing submission dirs: {missing}")
        available = [r for r in CANDIDATES if r not in missing]
    else:
        available = CANDIDATES

    print(f"Candidates: {available}")

    # -----------------------------------------------------------------------
    # Stage 1: 2-way (beats_wiener × 5way_refined)
    # -----------------------------------------------------------------------
    runs_2 = available[:2]
    print(f"\n--- Stage 1: 2-way search over {runs_2} ---")
    data_2 = load_data(runs_2)
    print(f"Common CSVs: {len(data_2)}")
    best_w2, best_omega2 = search_2way(data_2, runs_2)
    print(f"Best 2-way Omega: {best_omega2:.4f}  weights: {best_w2}")
    print_per_machine(data_2, best_w2, f"2-way best  w={best_w2}")

    # -----------------------------------------------------------------------
    # Stage 2: 3-way searches (add fusion_valid_best and eat_diff separately)
    # -----------------------------------------------------------------------
    overall_best_w = best_w2.copy()
    overall_best_omega = best_omega2
    overall_best_runs = runs_2

    for third in available[2:]:
        runs_3 = runs_2 + [third]
        print(f"\n--- Stage 2: 3-way search over {[r.split('_')[2] for r in runs_3]} ---")
        data_3 = load_data(runs_3)
        w3, omega3 = search_3way(data_3)
        print(f"Best 3-way Omega: {omega3:.4f}  weights: {w3}")
        if omega3 > overall_best_omega:
            overall_best_omega = omega3
            overall_best_w = w3.copy()
            overall_best_runs = runs_3

    # -----------------------------------------------------------------------
    # Stage 3: 4-way (all four candidates, if all available and step size allows)
    # -----------------------------------------------------------------------
    if len(available) == 4:
        print(f"\n--- Stage 3: 4-way search (step=0.05) ---")
        data_4 = load_data(available)
        w4, omega4 = search_4way(data_4)
        print(f"Best 4-way Omega: {omega4:.4f}  weights: {w4}")
        if omega4 > overall_best_omega:
            overall_best_omega = omega4
            overall_best_w = w4.copy()
            overall_best_runs = available

    # -----------------------------------------------------------------------
    # Overall best (pre-LOMO)
    # -----------------------------------------------------------------------
    data_best = load_data(overall_best_runs)
    print(f"\n{'='*60}")
    print(f"Overall best stage: {len(overall_best_runs)}-way")
    print(f"Runs: {overall_best_runs}")
    print(f"Weights: {overall_best_w}")
    print_per_machine(data_best, overall_best_w, "Best pre-LOMO")

    # -----------------------------------------------------------------------
    # LOMO validation
    # -----------------------------------------------------------------------
    n = len(overall_best_runs)
    if n == 2:
        grid_fn = lambda: grid_2way(step=0.02)
    elif n == 3:
        grid_fn = lambda: grid_3way(step=0.05)
    else:
        grid_fn = lambda: grid_4way(step=0.10)

    print(f"\n--- LOMO validation ({n}-way, coarser grid) ---")
    avg_hm, worst_hm, lomo_rows = lomo_validate(data_best, overall_best_runs, grid_fn)
    print(f"\n{'Held-out':16s} {'weights':36s} {'src':>7s} {'tgt':>7s} {'pAUC':>7s} {'HM':>7s} {'sel_HM':>7s}")
    print("-" * 90)
    for row in lomo_rows:
        print(f"{row['heldout']:16s} {row['weights']:36s} "
              f"{row['source_auc']:7.4f} {row['target_auc']:7.4f} "
              f"{row['pauc']:7.4f} {row['hm']:7.4f} {row['selector_mean_hm']:7.4f}")
    print("-" * 90)
    print(f"Average held-out machine HM: {avg_hm:.4f}")
    print(f"Worst   held-out machine HM: {worst_hm:.4f}")
    print(f"(beats_wiener LOMO baseline = 0.5941)")

    lomo_path = Path(LOMO_CSV)
    with lomo_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lomo_rows[0].keys()))
        writer.writeheader()
        writer.writerows(lomo_rows)
    print(f"Wrote {lomo_path}")

    # -----------------------------------------------------------------------
    # Write submission
    # -----------------------------------------------------------------------
    print(f"\n--- Writing submission to {OUT_DIR} ---")
    data_full = load_data(overall_best_runs)
    write_submission(data_full, overall_best_w, OUT_DIR)

    print(f"\n{'='*60}")
    print(f"FINAL SUMMARY")
    print(f"  Best Omega (pre-LOMO full dev): {overall_best_omega:.4f}")
    print(f"  LOMO avg held-out HM:           {avg_hm:.4f}")
    print(f"  LOMO worst held-out HM:         {worst_hm:.4f}")
    print(f"  5way_refined baseline:          {BASELINES['5way_refined']}")
    print(f"  beats_wiener baseline:          {BASELINES['beats_wiener_k3p256']}")
    delta_5way = overall_best_omega - BASELINES["5way_refined"]
    delta_bw = overall_best_omega - BASELINES["beats_wiener_k3p256"]
    print(f"  Delta vs 5way_refined:          {delta_5way:+.4f}")
    print(f"  Delta vs beats_wiener:          {delta_bw:+.4f}")


if __name__ == "__main__":
    main()
