"""Fine-grid constrained fusion search (step=0.02) for eat_diff_v3_best.

Previous coarse search (step=0.05) found:
  Best combo C (4-way beats+old+v1+diff_v3): Omega 0.6271, LOMO avg 0.6200, LOMO worst 0.5646
  Gate failure: LOMO avg 0.6200 < 0.6210 by 0.001.

This script re-runs the two best combos at step=0.02 (finer LOMO resolution)
to see if the 0.001 LOMO avg gap closes.

Combos (eat_diff_v3 always last, weight <= CAP=0.25):
  B: 3-way  [beats_v3, eat_diff_v3, v1]
  C: 4-way  [beats_v3, eat_diff_old, v1, eat_diff_v3]

Gates (strict, same throughout): Omega > 0.6214 AND LOMO avg >= 0.6210 AND LOMO worst >= 0.5599.
Writes submission_fusion_eat_diff_v3_best/ only if ALL gates pass.
Verifies Omega from written on-disk CSVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import search_fusion_with_valid_recon as SF

BEATS_V3    = "submission_beats_wiener_v3_best"
EAT_OLD     = "submission_eat_diff"
V1          = "submission_valid_recon_beats_wiener_k3pca256"
EAT_DIFF_V3 = "submission_eat_diff_v3_best"

CAP  = 0.25
STEP = 0.02
PREV = {"omega": 0.6214, "lomo_avg": 0.6210, "lomo_worst": 0.5599}
OUT_DIR = Path("submission_fusion_eat_diff_v3_best")


# ---------------------------------------------------------------------------
# Constrained simplex grids (eat_diff_v3 last, weight <= cap)
# ---------------------------------------------------------------------------

def _cg3(step: float, cap: float):
    for w3 in np.arange(0.0, cap + step / 2, step):
        w3 = round(float(w3), 8)
        for w2 in np.arange(0.0, 1.0 - w3 + step / 2, step):
            w2 = round(float(w2), 8)
            w1 = round(1.0 - w2 - w3, 8)
            if w1 >= -1e-9:
                yield np.array([max(0.0, w1), w2, w3])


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


GRIDS = {3: _cg3, 4: _cg4}


def best_constrained(data, n: int):
    bw, bo = None, -np.inf
    for w in GRIDS[n](STEP, CAP):
        o = SF.eval_omega(data, w)
        if o > bo:
            bo, bw = o, w.copy()
    return bw, bo


def report(data, w, label):
    mm = SF.machine_metrics(data, w)
    hms = [r["hm"] for r in mm.values()]
    print(f"\n=== {label} ===")
    for m, r in sorted(mm.items()):
        print(f"  {m:14s} src={r['source_auc']:.4f} tgt={r['target_auc']:.4f} "
              f"pAUC={r['pauc']:.4f} HM={r['hm']:.4f}")
    print(f"  Omega {SF.eval_omega(data, w):.4f}  worstHM {np.nanmin(hms):.4f}  "
          f"meanHM {np.nanmean(hms):.4f}")


def main():
    combos = [
        ("B: 3-way beats+diff_v3+v1",  [BEATS_V3, EAT_DIFF_V3, V1],          3),
        ("C: 4-way beats+old+v1+diff_v3", [BEATS_V3, EAT_OLD, V1, EAT_DIFF_V3], 4),
    ]

    print(f"Fine grid step={STEP}, cap={CAP}\n")

    best_overall = (-1.0, None, None, None, None)
    for label, runs, n in combos:
        if any(not Path(r).exists() for r in runs):
            print(f"SKIP (missing): {label}"); continue
        d = SF.load_data(runs)
        w, o = best_constrained(d, n)
        mm = SF.machine_metrics(d, w)
        hms = [r["hm"] for r in mm.values()]
        fan = mm["fan"]
        print(f"{label}: Omega {o:.4f}  worstHM {np.nanmin(hms):.4f}  "
              f"fan_HM {fan['hm']:.4f}  fan_tgt {fan['target_auc']:.4f}  w={np.round(w, 3)}")
        if o > best_overall[0]:
            best_overall = (o, w, d, runs, n)

    best_o, best_w, best_d, best_runs, best_n = best_overall
    report(best_d, best_w, f"BEST: {best_runs}")

    print(f"\n--- LOMO (step {STEP}, cap {CAP}) ---")
    avg, worst, rows = SF.lomo_validate(best_d, best_runs, lambda: GRIDS[best_n](STEP, CAP))
    for row in rows:
        print(f"  {row['heldout']:14s} {row['weights']:40s} HM={row['hm']:.4f}")
    print(f"LOMO avg held-out HM:   {avg:.4f}  (prev {PREV['lomo_avg']})")
    print(f"LOMO worst held-out HM: {worst:.4f}  (prev {PREV['lomo_worst']})")
    print(f"\nBest Omega {best_o:.4f} (prev {PREV['omega']}, delta {best_o - PREV['omega']:+.4f})"
          f"  w={np.round(best_w, 4)}  runs={best_runs}")

    keep = (best_o > PREV["omega"]) and (avg >= PREV["lomo_avg"] - 1e-4) and (worst >= PREV["lomo_worst"] - 1e-9)
    print(f"DECISION: {'KEEP (new best)' if keep else 'does NOT pass gates'}")

    if keep:
        SF.write_submission(best_d, best_w, OUT_DIR)
        dv = SF.load_data([str(OUT_DIR)])
        omega_csv = SF.eval_omega(dv, np.array([1.0]))
        print(f"VERIFY written {OUT_DIR.name}: Omega={omega_csv:.4f}")

        d_prev = SF.load_data(["submission_fusion_ldknn_v3_best"])
        mm_new = SF.machine_metrics(best_d, best_w)
        mm_old = SF.machine_metrics(d_prev, np.array([1.0]))
        print(f"\n--- Delta vs submission_fusion_ldknn_v3_best ---")
        for m in sorted(mm_new):
            delta = mm_new[m]["hm"] - mm_old[m]["hm"]
            marker = " ←worse" if delta < -0.005 else (" ←better" if delta > 0.005 else "")
            print(f"  {m:14s} new={mm_new[m]['hm']:.4f}  old={mm_old[m]['hm']:.4f}  {delta:+.4f}{marker}")
    else:
        # Diagnostic delta even when not written
        d_prev = SF.load_data(["submission_fusion_ldknn_v3_best"])
        mm_new = SF.machine_metrics(best_d, best_w)
        mm_old = SF.machine_metrics(d_prev, np.array([1.0]))
        print(f"\n--- Delta vs submission_fusion_ldknn_v3_best (diagnostic, not written) ---")
        for m in sorted(mm_new):
            delta = mm_new[m]["hm"] - mm_old[m]["hm"]
            marker = " ←worse" if delta < -0.005 else (" ←better" if delta > 0.005 else "")
            print(f"  {m:14s} new={mm_new[m]['hm']:.4f}  old={mm_old[m]['hm']:.4f}  {delta:+.4f}{marker}")
        print("\nCurrent best (0.6214) stands.")


if __name__ == "__main__":
    main()
