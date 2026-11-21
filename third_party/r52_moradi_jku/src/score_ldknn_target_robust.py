"""Phase 5 Plan A: target-bank-robust LDKNN on cached BEATs+Wiener embeddings.

The Phase 4 LDKNN head rescued sliderEmu but collapsed fan (target AUC 0.338 <
chance) because the local-density normalization is estimated on the 10-sample
target bank and is unstable. This script makes the SAME head robust with one
global parameter:

  density_target' = (1 - lam) * density_j + lam * D_ref      (per target bank pt)

where D_ref = median of the SOURCE bank's per-point densities (a stable
990-sample estimate). lam=0 == current LDKNN (slider-strong, fan-broken);
lam=1 == constant target density == plain KNN on target (fan-safe). A single
global intermediate lam should hold both.

Optional (A2): densify the 10 target normals in embedding space (SMOTE / jitter /
source->target mean-shift) before estimating density — train-only, global rule.

Valid by design: all knobs are single global constants; D_ref / augmentation use
only train (normal) embeddings; LOMO firewall; labels only for reporting and
held-out evaluation; no per-machine anything; threshold stays >0.

Reuses primitives from score_ablation_beats_wiener.py.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from score_ablation_beats_wiener import (
    _cos_dist, _density, harmonic_mean, machine_report, MACHINES,
)

K_S = 16          # source density neighborhood (SOTA)
K_T = 9           # target density neighborhood (SOTA)
SEED = 0

# Reference baselines.
LDKNN_STANDALONE_OMEGA = 0.5935
LDKNN_STANDALONE_LOMO_AVG = 0.6023
FUSION_BEST_OMEGA = 0.6043
FUSION_LOMO_WORST = 0.5009

OUT_DIR = Path("submission_beats_wiener_v3_best")


@dataclass(frozen=True)
class RCfg:
    name: str
    query_k: int = 1
    lam: float = 0.0           # target density shrinkage toward source median
    combine: str = "min"       # 'min' | 'blend'
    blend_w: float = 0.5       # weight on source z in 'blend'
    oversample: str = "none"   # 'none' | 'smote' | 'jitter' | 'shift'
    n_aug: int = 0
    alpha: float = 0.5         # jitter scale (× source intra-dim std)


# ---------------------------------------------------------------------------
def _ldknn_norm_dist(q: torch.Tensor, bank: torch.Tensor, dens: torch.Tensor,
                     query_k: int, self_exclude: bool = False) -> torch.Tensor:
    d = _cos_dist(q, bank)
    if self_exclude:
        d = d.clone()
        d.fill_diagonal_(float("inf"))
    nd = d / dens.unsqueeze(0)
    kk = min(query_k, nd.shape[1] - (1 if self_exclude else 0))
    kk = max(1, kk)
    v, _ = torch.topk(nd, kk, largest=False, dim=1)
    return v.mean(dim=1)


def _augment_target(Xt: torch.Tensor, Xs: torch.Tensor, cfg: RCfg, rng: np.random.Generator) -> torch.Tensor:
    if cfg.oversample == "none":
        return Xt
    if cfg.oversample != "shiftall" and cfg.n_aug <= 0:
        return Xt
    nt = Xt.shape[0]
    syn = []
    if cfg.oversample == "smote":
        for _ in range(cfg.n_aug):
            i, j = rng.integers(0, nt), rng.integers(0, nt)
            a = float(rng.random())
            syn.append(a * Xt[i] + (1 - a) * Xt[j])
    elif cfg.oversample == "jitter":
        std = Xs.std(dim=0, keepdim=True)  # source per-dim std (train-only)
        for _ in range(cfg.n_aug):
            i = rng.integers(0, nt)
            noise = torch.from_numpy(rng.standard_normal(Xt.shape[1]).astype(np.float32))
            syn.append(Xt[i] + cfg.alpha * std.squeeze(0) * noise)
    elif cfg.oversample == "shift":
        shift = Xt.mean(dim=0) - Xs.mean(dim=0)  # source->target mean shift
        idx = rng.integers(0, Xs.shape[0], size=cfg.n_aug)
        for i in idx:
            syn.append(Xs[int(i)] + shift)
    elif cfg.oversample == "shiftall":
        # Deterministic: translate ALL source normals into the target region.
        shift = Xt.mean(dim=0) - Xs.mean(dim=0)
        S = torch.nn.functional.normalize(Xs + shift, p=2, dim=1)
        return torch.cat([Xt, S], dim=0)
    else:
        raise ValueError(cfg.oversample)
    S = torch.stack(syn, dim=0)
    S = torch.nn.functional.normalize(S, p=2, dim=1)
    return torch.cat([Xt, S], dim=0)


def _build_banks(Xtr, meta_tr, cfg: RCfg, rng):
    banks: Dict[Tuple[str, str], Dict] = {}
    for section in np.unique(meta_tr["section"]):
        sidx = (meta_tr["section"] == section) & (meta_tr["domain"] == "source")
        tidx = (meta_tr["section"] == section) & (meta_tr["domain"] == "target")
        Xs = Xtr[torch.from_numpy(np.where(sidx)[0])] if sidx.sum() else None
        Xt = Xtr[torch.from_numpy(np.where(tidx)[0])] if tidx.sum() else None

        if Xs is not None and Xs.shape[0] >= 3:
            dens_s = _density(Xs, K_S)
            banks[(str(section), "source")] = _finalize_bank(Xs, dens_s, cfg)
        if Xt is not None and Xt.shape[0] >= 3:
            Xt_aug = _augment_target(Xt, Xs if Xs is not None else Xt, cfg, rng)
            dens_t = _density(Xt_aug, K_T)
            d_ref = float(torch.median(dens_s)) if Xs is not None else float(torch.median(dens_t))
            dens_t = (1.0 - cfg.lam) * dens_t + cfg.lam * d_ref
            banks[(str(section), "target")] = _finalize_bank(Xt_aug, dens_t, cfg)
    return banks


def _finalize_bank(X, dens, cfg: RCfg) -> Dict:
    b = {"X": X, "dens": dens, "k": min(cfg.query_k, X.shape[0])}
    # Group standardization via leave-one-out self scores (self excluded).
    raw_tr = _ldknn_norm_dist(X, X, dens, b["k"], self_exclude=True)
    b["g_m"], b["g_s"] = float(raw_tr.mean()), float(raw_tr.std().clamp_min(1e-8))
    return b


def _z(bank: Dict, q: torch.Tensor) -> torch.Tensor:
    raw = _ldknn_norm_dist(q, bank["X"], bank["dens"], bank["k"], self_exclude=False)
    return (raw - bank["g_m"]) / bank["g_s"]


def score_machine_robust(train: Dict, test: Dict, cfg: RCfg) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    Xtr = torch.from_numpy(np.asarray(train["X"], np.float32))
    Xte = torch.from_numpy(np.asarray(test["X"], np.float32))
    banks = _build_banks(Xtr, train, cfg, rng)
    out = np.empty(Xte.shape[0], dtype=np.float64)
    for i in range(Xte.shape[0]):
        sec = str(test["section"][i])
        x = Xte[i : i + 1]
        zs = {d: _z(banks[(sec, d)], x).item() for d in ("source", "target") if (sec, d) in banks}
        if not zs:
            zs = {"any": min(_z(b, x).item() for b in banks.values())}
        if cfg.combine == "min":
            out[i] = min(zs.values())
        elif cfg.combine == "blend":
            if "source" in zs and "target" in zs:
                out[i] = cfg.blend_w * zs["source"] + (1 - cfg.blend_w) * zs["target"]
            else:
                out[i] = min(zs.values())
        else:
            raise ValueError(cfg.combine)
    return out


# ---------------------------------------------------------------------------
def build_configs() -> List[RCfg]:
    cfgs = []
    for qk in (1, 2):
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            cfgs.append(RCfg(f"qk{qk}_lam{lam}_min", query_k=qk, lam=lam, combine="min"))
        for lam in (0.25, 0.5, 0.75):
            cfgs.append(RCfg(f"qk{qk}_lam{lam}_blend.7", query_k=qk, lam=lam, combine="blend", blend_w=0.7))
    # A2 probes at a promising mid setting.
    for ov in ("smote", "jitter", "shift"):
        cfgs.append(RCfg(f"qk1_lam.5_{ov}100", query_k=1, lam=0.5, combine="min", oversample=ov, n_aug=100))
    # LOMO-selected v3 winner: deterministic mean-shift of all 990 source normals into target region.
    cfgs.append(RCfg("qk1_lam0_shiftall (deterministic)", query_k=1, lam=0.0, combine="min", oversample="shiftall"))
    return cfgs


def _load_cache_tag(tag: str, cache_dir: Path):
    """Load embeddings for any machines found in cache_dir matching {tag}_*_train.npz.

    Returns (emb, machines). Machines are discovered from cache files so the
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
                raise FileNotFoundError(f"Missing cache file: {p}")
            d = np.load(p, allow_pickle=True)
            e[split] = {
                "X": d["X"],
                "domain": d["domain"],
                "label": d["label"].astype(int),
                "section": d["section"],
                "filename": d["filename"],
            }
        emb[m] = e
    return emb, machines


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-tag",     default="beats_wiener",
                    help="Embedding cache tag prefix (default: beats_wiener)")
    ap.add_argument("--cache-dir",     default="./valid_recon_emb_cache",
                    help="Directory containing {tag}_{machine}_{split}.npz files")
    ap.add_argument("--out-dir",       default=str(OUT_DIR),
                    help="Output directory for DCASE submission CSVs")
    ap.add_argument("--deploy-config", default=None,
                    help="Skip LOMO; score directly with this config name. "
                         "Use for evaluation data where labels are unavailable. "
                         "The dev-selected config name is stored in beats_wiener_v3_config.txt.")
    args = ap.parse_args()
    OUT_DIR = Path(args.out_dir)

    emb, machines = _load_cache_tag(args.cache_tag, Path(args.cache_dir))
    cfgs = build_configs()
    print(f"Loaded {len(machines)} machines {machines}; {len(cfgs)} configs.")

    if args.deploy_config:
        # Eval mode: skip ablation and LOMO; use the specified fixed config.
        # Labels are unavailable for evaluation data so LOMO cannot run.
        matching = [c for c in cfgs if c.name == args.deploy_config]
        if not matching:
            raise ValueError(
                f"Unknown --deploy-config '{args.deploy_config}'.\n"
                f"Available configs: {[c.name for c in cfgs]}"
            )
        deploy = matching[0]
        print(f"Eval mode: fixed config '{deploy.name}'; skipping ablation and LOMO.")
        print(f"Writing → {OUT_DIR}")
        write_submission(emb, deploy, machines, OUT_DIR)
        Path("beats_wiener_v3_config.txt").write_text(deploy.name + "\n")
        return

    # Dev mode: full config ablation + LOMO config-selection (uses labels).
    rep: Dict[str, Dict[str, Dict]] = {}
    omega: Dict[str, float] = {}
    for cfg in cfgs:
        rep[cfg.name] = {}
        all_vals = []
        for m in machines:
            s = score_machine_robust(emb[m]["train"], emb[m]["test"], cfg)
            r = machine_report(emb[m]["test"], s)
            rep[cfg.name][m] = r
            all_vals += [r["source_auc"], r["target_auc"], r["pauc"]]
        omega[cfg.name] = harmonic_mean(all_vals)

    hdr = f"{'config':22s} {'Omega':>7s} {'meanHM':>7s} {'worstHM':>7s} {'fan_tgt':>8s} {'slid_tgt':>8s} {'fan_HM':>7s} {'slid_HM':>7s}"
    print(hdr); print("-" * len(hdr))
    for cfg in cfgs:
        hms = [rep[cfg.name][m]["hm"] for m in machines]
        fan = rep[cfg.name].get("fan", {})
        slid = rep[cfg.name].get("sliderEmu", {})
        print(f"{cfg.name:22s} {omega[cfg.name]:7.4f} {np.nanmean(hms):7.4f} {np.nanmin(hms):7.4f} "
              f"{fan.get('target_auc', float('nan')):8.4f} {slid.get('target_auc', float('nan')):8.4f} "
              f"{fan.get('hm', float('nan')):7.4f} {slid.get('hm', float('nan')):7.4f}")
    print(f"\n(LDKNN lam=0 baseline: Omega {LDKNN_STANDALONE_OMEGA}, LOMO avg {LDKNN_STANDALONE_LOMO_AVG}; "
          f"fan tgt 0.338, slider tgt 0.545)")

    # --- LOMO config-selection (firewall) ---
    print("\n--- LOMO config-selection ---")
    print(f"{'held-out':14s} {'chosen config':22s} {'tgt':>7s} {'HM':>7s} {'sel.meanHM':>10s}")
    print("-" * 66)
    heldout_hms = []
    chosen: Dict[str, int] = {}
    for heldout in machines:
        heldin = [m for m in machines if m != heldout]
        assert heldout not in heldin, "LOMO firewall: held-out leaked into selector!"
        best_cfg, best_sel = None, -np.inf
        for cfg in cfgs:
            mean_hm = float(np.nanmean([rep[cfg.name][m]["hm"] for m in heldin]))
            if mean_hm > best_sel:
                best_sel, best_cfg = mean_hm, cfg.name
        r = rep[best_cfg][heldout]
        heldout_hms.append(r["hm"])
        chosen[best_cfg] = chosen.get(best_cfg, 0) + 1
        print(f"{heldout:14s} {best_cfg:22s} {r['target_auc']:7.4f} {r['hm']:7.4f} {best_sel:10.4f}")
    lomo_avg, lomo_worst = float(np.nanmean(heldout_hms)), float(np.nanmin(heldout_hms))
    print("-" * 66)
    print(f"LOMO avg held-out HM:   {lomo_avg:.4f}  (LDKNN lam=0 {LDKNN_STANDALONE_LOMO_AVG})")
    print(f"LOMO worst held-out HM: {lomo_worst:.4f}  (fusion worst {FUSION_LOMO_WORST})")

    deploy = max(cfgs, key=lambda c: (chosen.get(c.name, 0), -cfgs.index(c)))
    print(f"\nDeployable (LOMO-chosen most often): {deploy.name}")
    print(f"{'Machine':16s} {'src':>8s} {'tgt':>8s} {'pAUC':>8s} {'HM':>8s}")
    print("-" * 52)
    for m in machines:
        r = rep[deploy.name][m]
        print(f"{m:16s} {r['source_auc']:8.4f} {r['target_auc']:8.4f} {r['pauc']:8.4f} {r['hm']:8.4f}")
    print("-" * 52)
    print(f"Deployable Omega: {omega[deploy.name]:.4f}")

    keep = (lomo_avg > LDKNN_STANDALONE_LOMO_AVG) and (lomo_worst >= FUSION_LOMO_WORST - 1e-9)
    print(f"\n{'='*60}\nDECISION: {'KEEP candidate' if keep else 'standalone does not pass; check fusion'}")
    print(f"  LOMO avg {lomo_avg:.4f} vs {LDKNN_STANDALONE_LOMO_AVG} ({lomo_avg-LDKNN_STANDALONE_LOMO_AVG:+.4f})")
    print(f"  LOMO worst {lomo_worst:.4f} vs {FUSION_LOMO_WORST} ({lomo_worst-FUSION_LOMO_WORST:+.4f})")

    # Always write the deployable candidate so fusion can test it (gating happens at fusion).
    print(f"\nWriting deployable candidate → {OUT_DIR}")
    write_submission(emb, deploy, machines, OUT_DIR)
    # Save chosen config name for the fusion driver.
    Path("beats_wiener_v3_config.txt").write_text(deploy.name + "\n")


def write_submission(emb: Dict, cfg: RCfg, machines: List[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in machines:
        train, test = emb[m]["train"], emb[m]["test"]
        ts = score_machine_robust(train, test, cfg)
        tr_as_te = {"X": train["X"], "domain": train["domain"], "label": train["label"], "section": train["section"]}
        thr = float(np.mean(score_machine_robust(train, tr_as_te, cfg)))
        fn, secs = test["filename"], test["section"]
        for section in np.unique(secs):
            idx = np.where(secs == section)[0]
            sp = out_dir / f"anomaly_score_{m}_section_{section}.csv"
            dp = out_dir / f"decision_result_{m}_section_{section}.csv"
            with sp.open("w", newline="") as f:
                w = csv.writer(f)
                for i in idx:
                    w.writerow([fn[i], float(ts[i])])
            with dp.open("w", newline="") as f:
                w = csv.writer(f)
                for i in idx:
                    w.writerow([fn[i], int(ts[i] > thr)])
    print(f"Wrote DCASE CSVs → {out_dir}")


if __name__ == "__main__":
    main()
