"""Apply the v3 LDKNN + shiftall scoring head to any cached per-clip embedding
tag (default eat_wiener). Generic, reproducible, valid-by-design.

Reuses the validated scoring head from score_ldknn_target_robust.py (RCfg,
score_machine_robust, machine_report, harmonic_mean) — imported, not modified.
Writes a NEW submission folder (unique --out-dir). Verifies the deployed
candidate's Omega from the written CSVs.

Valid: all knobs global; shiftall augmentation uses train-normal embeddings only;
LOMO firewall; labels only for reporting/held-out eval; threshold > 0.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from score_ldknn_target_robust import (
    RCfg, score_machine_robust, machine_report, harmonic_mean, MACHINES,
)


def load_cache(tag: str, cache_dir: Path):
    """Load embeddings for any machines found in cache_dir matching {tag}_*_train.npz.

    Returns (emb, machines). Machine list is discovered from cache files so the
    same script works for both development machines and evaluation machines.
    """
    files = sorted(cache_dir.glob(f"{tag}_*_train.npz"))
    if not files:
        raise FileNotFoundError(
            f"No cache files found: {cache_dir}/{tag}_*_train.npz\n"
            f"Run the embedding extraction script first."
        )
    prefix, suffix = f"{tag}_", "_train"
    machines = [
        p.stem[len(prefix):-len(suffix)] for p in files
        if p.stem.startswith(prefix) and p.stem.endswith(suffix)
    ]
    emb: Dict[str, Dict] = {}
    for m in machines:
        e = {}
        for split in ("train", "test"):
            p = cache_dir / f"{tag}_{m}_{split}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing cache: {p}. Run extraction first.")
            d = np.load(p, allow_pickle=True)
            e[split] = {"X": d["X"], "domain": d["domain"], "label": d["label"].astype(int),
                        "section": d["section"], "filename": d["filename"]}
        emb[m] = e
    return emb, machines


def build_configs() -> List[RCfg]:
    return [
        RCfg("qk1_none", query_k=1, lam=0.0, combine="min", oversample="none"),
        RCfg("qk1_shiftall", query_k=1, lam=0.0, combine="min", oversample="shiftall"),
        RCfg("qk2_shiftall", query_k=2, lam=0.0, combine="min", oversample="shiftall"),
        RCfg("qk3_shiftall", query_k=3, lam=0.0, combine="min", oversample="shiftall"),
    ]


def write_submission(emb, cfg: RCfg, machines: List[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in machines:
        train, test = emb[m]["train"], emb[m]["test"]
        ts = score_machine_robust(train, test, cfg)
        tr_as_te = {"X": train["X"], "domain": train["domain"], "label": train["label"], "section": train["section"]}
        thr = float(np.mean(score_machine_robust(train, tr_as_te, cfg)))
        fn, secs = test["filename"], test["section"]
        for section in np.unique(secs):
            idx = np.where(secs == section)[0]
            with (out_dir / f"anomaly_score_{m}_section_{section}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                for i in idx:
                    w.writerow([fn[i], float(ts[i])])
            with (out_dir / f"decision_result_{m}_section_{section}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                for i in idx:
                    w.writerow([fn[i], int(ts[i] > thr)])
    print(f"Wrote DCASE CSVs → {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-tag",    type=str, default="eat_wiener")
    p.add_argument("--cache-dir",      type=str, default="./valid_recon_emb_cache")
    p.add_argument("--out-dir",        type=str, default="./submission_eat_wiener_v3_best")
    p.add_argument("--deploy-config",  type=str, default=None,
                   help="Skip LOMO; score directly with this config name. "
                        "Use for evaluation data where labels are unavailable. "
                        "Typical value: 'qk1_shiftall'.")
    args = p.parse_args()

    emb, machines = load_cache(args.encoder_tag, Path(args.cache_dir))
    cfgs = build_configs()
    out_dir = Path(args.out_dir)
    print(f"tag={args.encoder_tag}: {len(machines)} machines {machines}, {len(cfgs)} configs")

    if args.deploy_config:
        # Eval mode: skip ablation and LOMO; use the specified fixed config.
        matching = [c for c in cfgs if c.name == args.deploy_config]
        if not matching:
            raise ValueError(
                f"Unknown --deploy-config '{args.deploy_config}'.\n"
                f"Available configs: {[c.name for c in cfgs]}"
            )
        deploy = matching[0]
        print(f"Eval mode: fixed config '{deploy.name}'; skipping ablation and LOMO.")
        print(f"Writing → {out_dir}")
        write_submission(emb, deploy, machines, out_dir)
        return

    # Dev mode: full config ablation + LOMO config-selection (uses labels).
    rep: Dict[str, Dict[str, Dict]] = {}
    omega: Dict[str, float] = {}
    for cfg in cfgs:
        rep[cfg.name] = {}
        vals = []
        for m in machines:
            s = score_machine_robust(emb[m]["train"], emb[m]["test"], cfg)
            r = machine_report(emb[m]["test"], s)
            rep[cfg.name][m] = r
            vals += [r["source_auc"], r["target_auc"], r["pauc"]]
        omega[cfg.name] = harmonic_mean(vals)

    hdr = f"{'config':16s} {'Omega':>7s} {'meanHM':>7s} {'worstHM':>7s} {'fan_HM':>7s} {'slid_HM':>7s} {'fan_tgt':>8s}"
    print(hdr); print("-" * len(hdr))
    for cfg in cfgs:
        hms = [rep[cfg.name][m]["hm"] for m in machines]
        fan  = rep[cfg.name].get("fan", {})
        slid = rep[cfg.name].get("sliderEmu", {})
        print(f"{cfg.name:16s} {omega[cfg.name]:7.4f} {np.nanmean(hms):7.4f} {np.nanmin(hms):7.4f} "
              f"{fan.get('hm', float('nan')):7.4f} {slid.get('hm', float('nan')):7.4f} "
              f"{fan.get('target_auc', float('nan')):8.4f}")

    # LOMO config-selection (firewall).
    print("\n--- LOMO config-selection ---")
    heldout_hms = []
    chosen: Dict[str, int] = {}
    for heldout in machines:
        heldin = [m for m in machines if m != heldout]
        assert heldout not in heldin, "LOMO firewall: held-out leaked into selector!"
        best_cfg, best_sel = None, -np.inf
        for cfg in cfgs:
            mh = float(np.nanmean([rep[cfg.name][m]["hm"] for m in heldin]))
            if mh > best_sel:
                best_sel, best_cfg = mh, cfg.name
        r = rep[best_cfg][heldout]
        heldout_hms.append(r["hm"])
        chosen[best_cfg] = chosen.get(best_cfg, 0) + 1
        print(f"  {heldout:14s} -> {best_cfg:16s} HM={r['hm']:.4f} (sel {best_sel:.4f})")
    print(f"LOMO avg held-out HM:   {np.nanmean(heldout_hms):.4f}")
    print(f"LOMO worst held-out HM: {np.nanmin(heldout_hms):.4f}")

    deploy = max(cfgs, key=lambda c: (chosen.get(c.name, 0), -cfgs.index(c)))
    print(f"\nDeployable: {deploy.name}  (full-dev Omega {omega[deploy.name]:.4f})")
    for m in machines:
        r = rep[deploy.name][m]
        print(f"  {m:14s} src={r['source_auc']:.4f} tgt={r['target_auc']:.4f} pAUC={r['pauc']:.4f} HM={r['hm']:.4f}")

    write_submission(emb, deploy, machines, out_dir)

    # Verify from written CSVs (Phase-5 lesson).
    import search_fusion_with_valid_recon as SF
    d = SF.load_data([str(out_dir)]); w = np.array([1.0])
    print(f"\nVERIFY written {out_dir.name}: Omega={SF.eval_omega(d, w):.4f}")


if __name__ == "__main__":
    main()
