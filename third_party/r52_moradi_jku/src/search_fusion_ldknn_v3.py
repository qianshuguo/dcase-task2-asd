"""Re-fuse the target-robust v3 candidate (source->target mean-shift augmented
LDKNN) with the complementary fan-strong eat_diff and the original beats_wiener_v1.

v3 (submission_beats_wiener_v3_best) lifts slider/ToyCarEmu target AUC and raises
worst-machine to 0.5096, but fan remains an embedding-level weakness; eat_diff
covers fan. Global weights only; LOMO-validated. Reuses validated helpers.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import search_fusion_with_valid_recon as SF

V3 = "submission_beats_wiener_v3_best"
V2 = "submission_beats_wiener_v2_best"
EAT_DIFF = "submission_eat_diff"
V1 = "submission_valid_recon_beats_wiener_k3pca256"

PREV = {"fusion_omega": 0.6043, "fusion_lomo_avg": 0.5998, "fusion_lomo_worst": 0.5009}
OUT_DIR = Path("submission_fusion_ldknn_v3_best")


def report(data, w, label):
    mm = SF.machine_metrics(data, w)
    print(f"\n=== {label} ===")
    print(f"{'Machine':16s} {'src':>8s} {'tgt':>8s} {'pAUC':>8s} {'HM':>8s}")
    print("-" * 52)
    for m, r in sorted(mm.items()):
        print(f"{m:16s} {r['source_auc']:8.4f} {r['target_auc']:8.4f} {r['pauc']:8.4f} {r['hm']:8.4f}")
    hms = [r["hm"] for r in mm.values()]
    print("-" * 52)
    print(f"Omega {SF.eval_omega(data, w):.4f}  worstHM {np.nanmin(hms):.4f}  meanHM {np.nanmean(hms):.4f}")


def run(runs, grid3=True):
    d = SF.load_data(runs)
    if len(runs) == 2:
        w, o = SF.search_2way(d, runs, step=0.01)
    else:
        w, o = SF.search_3way(d, step=0.02)
    print(f"{[r.split('_')[1] for r in runs]}: best Omega {o:.4f}  w={w}")
    return d, w, o


def main():
    best = (-1.0, None, None)

    for runs in ([V3, EAT_DIFF], [V3, EAT_DIFF, V1], [V3, EAT_DIFF, V2]):
        d, w, o = run(runs)
        report(d, w, f"{len(runs)}-way {[r.split('_')[1] for r in runs]} w={w}")
        if o > best[0]:
            best = (o, w, runs)

    best_o, best_w, best_runs = best
    d_best = SF.load_data(best_runs)
    n = len(best_runs)
    grid = (lambda: SF.grid_2way(0.02)) if n == 2 else (lambda: SF.grid_3way(0.05))
    print(f"\n--- LOMO ({n}-way {[r.split('_')[1] for r in best_runs]}) ---")
    avg, worst, rows = SF.lomo_validate(d_best, best_runs, grid)
    print(f"{'held-out':14s} {'weights':30s} {'HM':>7s} {'sel':>7s}")
    print("-" * 64)
    for row in rows:
        print(f"{row['heldout']:14s} {row['weights']:30s} {row['hm']:7.4f} {row['selector_mean_hm']:7.4f}")
    print("-" * 64)
    print(f"LOMO avg held-out HM:   {avg:.4f}  (prev fusion {PREV['fusion_lomo_avg']})")
    print(f"LOMO worst held-out HM: {worst:.4f}  (prev fusion {PREV['fusion_lomo_worst']})")

    print(f"\n{'='*60}")
    print(f"Best fusion: {n}-way {best_runs}  w={best_w}")
    print(f"  Omega {best_o:.4f}  (prev best {PREV['fusion_omega']}, delta {best_o-PREV['fusion_omega']:+.4f})")

    keep = (best_o > PREV["fusion_omega"]) and (avg >= PREV["fusion_lomo_avg"] - 1e-4) and (worst >= PREV["fusion_lomo_worst"] - 1e-9)
    print(f"  DECISION: {'KEEP (new best)' if keep else 'does not pass all gates'}")
    if keep:
        print(f"\nWriting → {OUT_DIR}")
        SF.write_submission(d_best, best_w, OUT_DIR)
    else:
        print("\nNot written; review gates above.")


if __name__ == "__main__":
    main()
