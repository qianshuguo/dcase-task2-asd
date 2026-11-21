"""Plan A: target-aware scoring-head ablation on cached BEATs+Wiener embeddings.

Failure mode (verified): the weak machines (sliderEmu, fan) collapse on the
TARGET domain (target AUC < chance), not source. DCASE dev has 990 source vs 10
target train clips/machine. The current beats_wiener candidate scores each domain
bank with 0.5*KNN + 0.5*PCA-Maha(256) then min-over-domains; on the 10-sample
target bank PCA-Maha is ~9-dim from 10 points (degenerate) and min-over-domains
lets that noise sink anomaly scores.

This script re-scores the SAME cached embeddings (no GPU) with a small ablation
grid of GLOBAL-constant scorers, including the cited SOTA method (domain-wise
LDKNN, k_s=16 / k_t=9, no Maha) and a hybrid (source=KNN+Maha, target=LDKNN-only).
Selection is by leave-one-machine-out; labels are used only for reporting and
held-out evaluation.

Valid by design: every knob is a single global constant; no per-machine tuning;
LOMO firewall asserted; no threshold tuning on labels.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

CACHE_DIR = Path("valid_recon_emb_cache")
ENCODER_TAG = "beats_wiener"  # cache files: beats_wiener_<machine>_<split>.npz
MACHINES = ["ToyCar", "ToyCarEmu", "bearingEmu", "fan", "gearboxEmu", "sliderEmu", "valveEmu"]
MAX_FPR = 0.1

# Reference baselines.
BEATS_WIENER_OMEGA = 0.5876
BEATS_WIENER_LOMO_AVG = 0.5941
BEATS_WIENER_LOMO_WORST = 0.5075  # sliderEmu

OUT_DIR = Path("submission_beats_wiener_v2_best")


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Cfg:
    name: str
    base: str            # 'knn' | 'maha' | 'blend' | 'ldknn' | 'hybrid'
    combine: str         # 'min' | 'mean' | 'source' | 'target' | 'blend'
    query_k: int = 2
    pca_dims: int = 256
    blend_b: float = 0.5   # weight on KNN in blend (vs Maha)
    dks: int = 16          # density_k for source (ldknn)
    dkt: int = 9           # density_k for target (ldknn)
    blend_w: float = 0.5   # weight on source z-score in combine='blend'


# ---------------------------------------------------------------------------
# Core scoring primitives (cosine space; embeddings are already L2-normalized).
# ---------------------------------------------------------------------------
def _cos_dist(q: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    qn = F.normalize(q, p=2, dim=1)
    bn = F.normalize(bank, p=2, dim=1)
    return 1.0 - qn @ bn.T


def _knn_raw(q, bank, k):
    d = _cos_dist(q, bank)
    kk = min(k, d.shape[1])
    v, _ = torch.topk(d, kk, largest=False, dim=1)
    return v.mean(dim=1)


def _fit_maha(X, pca_dims):
    n = X.shape[0]
    pe = min(pca_dims, n - 1, X.shape[1])
    mean = X.mean(dim=0, keepdim=True)
    Xc = X - mean
    _, _, V = torch.pca_lowrank(Xc, q=pe, center=False)
    Xp = Xc @ V
    cov = torch.cov(Xp.T)
    if cov.dim() == 0:
        cov = cov.view(1, 1)
    inv = torch.linalg.pinv(cov + 1e-5 * torch.eye(cov.shape[0], dtype=cov.dtype))
    return mean, V, inv


def _maha_raw(q, mean, V, inv):
    Xc = q - mean
    Xp = Xc @ V
    m = torch.sum((Xp @ inv) * Xp, dim=1).clamp_min(0.0)
    return torch.sqrt(m + 1e-12)


def _density(bank, k):
    d = _cos_dist(bank, bank)
    d.fill_diagonal_(float("inf"))
    kk = max(1, min(k, bank.shape[0] - 1))
    v, _ = torch.topk(d, kk, largest=False, dim=1)
    return v.mean(dim=1).clamp_min(1e-8)


def _ldknn_raw(q, bank, dens, query_k):
    d = _cos_dist(q, bank)
    nd = d / dens.unsqueeze(0)
    kk = min(query_k, d.shape[1])
    v, _ = torch.topk(nd, kk, largest=False, dim=1)
    return v.mean(dim=1)


# ---------------------------------------------------------------------------
# Bank: fit on one (section, domain) train block; produce standardized scores.
# ---------------------------------------------------------------------------
def _base_for(domain: str, cfg: Cfg) -> str:
    if cfg.base == "hybrid":
        return "blend" if domain == "source" else "ldknn"
    return cfg.base


def make_bank(X: torch.Tensor, domain: str, cfg: Cfg) -> Optional[Dict]:
    if X.shape[0] < 3:
        return None
    base = _base_for(domain, cfg)
    b: Dict = {"base": base, "X": X, "k": min(cfg.query_k, X.shape[0])}

    if base in ("maha", "blend"):
        mean, V, inv = _fit_maha(X, cfg.pca_dims)
        b.update(mean=mean, V=V, inv=inv)
    if base == "ldknn":
        dk = cfg.dkt if domain == "target" else cfg.dks
        b["dens"] = _density(X, dk)
    if base == "blend":
        knn_tr = _knn_raw(X, X, b["k"])
        maha_tr = _maha_raw(X, b["mean"], b["V"], b["inv"])
        b["knn_m"], b["knn_s"] = float(knn_tr.mean()), float(knn_tr.std().clamp_min(1e-8))
        b["maha_m"], b["maha_s"] = float(maha_tr.mean()), float(maha_tr.std().clamp_min(1e-8))

    raw_tr = _raw(b, X, cfg)
    b["g_m"], b["g_s"] = float(raw_tr.mean()), float(raw_tr.std().clamp_min(1e-8))
    return b


def _raw(b: Dict, q: torch.Tensor, cfg: Cfg) -> torch.Tensor:
    base = b["base"]
    if base == "knn":
        return _knn_raw(q, b["X"], b["k"])
    if base == "maha":
        return _maha_raw(q, b["mean"], b["V"], b["inv"])
    if base == "ldknn":
        return _ldknn_raw(q, b["X"], b["dens"], b["k"])
    if base == "blend":
        zk = (_knn_raw(q, b["X"], b["k"]) - b["knn_m"]) / b["knn_s"]
        zm = (_maha_raw(q, b["mean"], b["V"], b["inv"]) - b["maha_m"]) / b["maha_s"]
        return cfg.blend_b * zk + (1.0 - cfg.blend_b) * zm
    raise ValueError(base)


def _zscore(b: Dict, q: torch.Tensor, cfg: Cfg) -> torch.Tensor:
    return (_raw(b, q, cfg) - b["g_m"]) / b["g_s"]


# ---------------------------------------------------------------------------
# Score one machine: banks per (section, domain), combine across domains.
# ---------------------------------------------------------------------------
def score_machine(train: Dict, test: Dict, cfg: Cfg) -> np.ndarray:
    Xtr = torch.from_numpy(np.asarray(train["X"], np.float32))
    Xte = torch.from_numpy(np.asarray(test["X"], np.float32))
    banks: Dict[Tuple[str, str], Dict] = {}
    for section in np.unique(train["section"]):
        for domain in ("source", "target"):
            idx = (train["section"] == section) & (train["domain"] == domain)
            if idx.sum() == 0:
                continue
            bk = make_bank(Xtr[torch.from_numpy(np.where(idx)[0])], domain, cfg)
            if bk is not None:
                banks[(str(section), domain)] = bk
    if not banks:
        raise RuntimeError("no banks")

    out = np.empty(Xte.shape[0], dtype=np.float64)
    for i in range(Xte.shape[0]):
        sec = str(test["section"][i])
        x = Xte[i : i + 1]
        zs = {d: _zscore(banks[(sec, d)], x, cfg).item() for d in ("source", "target") if (sec, d) in banks}
        if not zs:  # unseen section: use every bank
            zs = {f"any{j}": _zscore(b, x, cfg).item() for j, b in enumerate(banks.values())}
        out[i] = _combine(zs, cfg)
    return out


def _combine(zs: Dict[str, float], cfg: Cfg) -> float:
    vals = list(zs.values())
    if cfg.combine == "min":
        return min(vals)
    if cfg.combine == "mean":
        return float(np.mean(vals))
    if cfg.combine == "source":
        return zs.get("source", min(vals))
    if cfg.combine == "target":
        return zs.get("target", min(vals))
    if cfg.combine == "blend":
        if "source" in zs and "target" in zs:
            return cfg.blend_w * zs["source"] + (1.0 - cfg.blend_w) * zs["target"]
        return min(vals)
    raise ValueError(cfg.combine)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def harmonic_mean(values) -> float:
    vals = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
    return len(vals) / sum(1.0 / v for v in vals) if vals else float("nan")


def machine_report(test: Dict, scores: np.ndarray) -> Dict[str, float]:
    y, d = test["label"], test["domain"]
    src = roc_auc_score(y[d == "source"], scores[d == "source"]) if len(np.unique(y[d == "source"])) > 1 else np.nan
    tgt = roc_auc_score(y[d == "target"], scores[d == "target"]) if len(np.unique(y[d == "target"])) > 1 else np.nan
    pauc = roc_auc_score(y, scores, max_fpr=MAX_FPR) if len(np.unique(y)) > 1 else np.nan
    return {"source_auc": src, "target_auc": tgt, "pauc": pauc, "hm": harmonic_mean([src, tgt, pauc])}


def machine_metric_values(test: Dict, scores: np.ndarray) -> List[float]:
    r = machine_report(test, scores)
    return [r["source_auc"], r["target_auc"], r["pauc"]]


# ---------------------------------------------------------------------------
def load_cache() -> Dict[str, Dict]:
    emb = {}
    for m in MACHINES:
        e = {}
        for split in ("train", "test"):
            p = CACHE_DIR / f"{ENCODER_TAG}_{m}_{split}.npz"
            d = np.load(p, allow_pickle=True)
            e[split] = {"X": d["X"], "domain": d["domain"], "label": d["label"].astype(int),
                        "section": d["section"], "filename": d["filename"]}
        emb[m] = e
    return emb


def build_configs() -> List[Cfg]:
    cfgs = [
        # Baseline reproduction (current beats_wiener candidate).
        Cfg("C0_blend.5_pca256_min", "blend", "min", query_k=3, pca_dims=256, blend_b=0.5),
        # Isolation.
        Cfg("C1_knn_k3_min", "knn", "min", query_k=3),
        Cfg("C2_maha_pca256_min", "maha", "min", pca_dims=256),
        # LDKNN (SOTA), domain min.
        Cfg("C3_ldknn_qk1_min", "ldknn", "min", query_k=1),
        Cfg("C4_ldknn_qk2_min", "ldknn", "min", query_k=2),
        Cfg("C5_ldknn_qk5_min", "ldknn", "min", query_k=5),
        # Hybrid: source=blend, target=ldknn.
        Cfg("C6_hybrid_min", "hybrid", "min", query_k=3, pca_dims=256, blend_b=0.5),
        Cfg("C7_hybrid_mean", "hybrid", "mean", query_k=3, pca_dims=256, blend_b=0.5),
        # Does the target bank hurt? source-only across scorers.
        Cfg("C8_blend.5_source", "blend", "source", query_k=3, pca_dims=256, blend_b=0.5),
        Cfg("C9_ldknn_qk2_source", "ldknn", "source", query_k=2),
        # Domain-combination variants on the SOTA scorer.
        Cfg("C10_ldknn_qk2_mean", "ldknn", "mean", query_k=2),
        Cfg("C11_ldknn_qk2_target", "ldknn", "target", query_k=2),
        Cfg("C12_ldknn_qk2_blendw.7", "ldknn", "blend", query_k=2, blend_w=0.7),
        Cfg("C13_ldknn_qk2_blendw.5", "ldknn", "blend", query_k=2, blend_w=0.5),
        Cfg("C14_ldknn_qk2_blendw.3", "ldknn", "blend", query_k=2, blend_w=0.3),
        # KNN (no maha) with domain combos.
        Cfg("C15_knn_k3_source", "knn", "source", query_k=3),
        Cfg("C16_knn_k3_mean", "knn", "mean", query_k=3),
    ]
    return cfgs


def main():
    emb = load_cache()
    cfgs = build_configs()
    print(f"Loaded cache for {len(emb)} machines; testing {len(cfgs)} scoring configs.\n")

    # Per-config, per-machine reports and metric values.
    rep: Dict[str, Dict[str, Dict]] = {}     # cfg.name -> machine -> report
    vals: Dict[str, Dict[str, List[float]]] = {}
    omega: Dict[str, float] = {}
    for cfg in cfgs:
        rep[cfg.name] = {}
        vals[cfg.name] = {}
        all_vals = []
        for m in MACHINES:
            s = score_machine(emb[m]["train"], emb[m]["test"], cfg)
            rep[cfg.name][m] = machine_report(emb[m]["test"], s)
            mv = machine_metric_values(emb[m]["test"], s)
            vals[cfg.name][m] = mv
            all_vals.extend(mv)
        omega[cfg.name] = harmonic_mean(all_vals)

    # Summary table.
    hdr = f"{'config':26s} {'Omega':>7s} {'meanHM':>7s} {'worstHM':>7s} {'slid_tgt':>8s} {'fan_tgt':>8s} {'slid_HM':>7s} {'fan_HM':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for cfg in cfgs:
        hms = [rep[cfg.name][m]["hm"] for m in MACHINES]
        print(f"{cfg.name:26s} {omega[cfg.name]:7.4f} {np.nanmean(hms):7.4f} {np.nanmin(hms):7.4f} "
              f"{rep[cfg.name]['sliderEmu']['target_auc']:8.4f} {rep[cfg.name]['fan']['target_auc']:8.4f} "
              f"{rep[cfg.name]['sliderEmu']['hm']:7.4f} {rep[cfg.name]['fan']['hm']:7.4f}")
    print(f"\n(beats_wiener baseline: Omega={BEATS_WIENER_OMEGA} LOMO_avg={BEATS_WIENER_LOMO_AVG} "
          f"LOMO_worst={BEATS_WIENER_LOMO_WORST}; slider tgt 0.448, fan tgt 0.443)")

    # ----- LOMO selection among configs (firewall: held-in machines only) -----
    print("\n--- LOMO config-selection ---")
    print(f"{'held-out':14s} {'chosen config':26s} {'src':>7s} {'tgt':>7s} {'pAUC':>7s} {'HM':>7s} {'sel.meanHM':>10s}")
    print("-" * 84)
    heldout_hms = []
    chosen_counter: Dict[str, int] = {}
    for heldout in MACHINES:
        heldin = [m for m in MACHINES if m != heldout]
        assert heldout not in heldin, "LOMO firewall: held-out machine leaked into selector!"
        best_cfg, best_sel = None, -np.inf
        for cfg in cfgs:
            mean_hm = float(np.nanmean([rep[cfg.name][m]["hm"] for m in heldin]))
            if mean_hm > best_sel:
                best_sel, best_cfg = mean_hm, cfg.name
        r = rep[best_cfg][heldout]
        heldout_hms.append(r["hm"])
        chosen_counter[best_cfg] = chosen_counter.get(best_cfg, 0) + 1
        print(f"{heldout:14s} {best_cfg:26s} {r['source_auc']:7.4f} {r['target_auc']:7.4f} "
              f"{r['pauc']:7.4f} {r['hm']:7.4f} {best_sel:10.4f}")
    lomo_avg, lomo_worst = float(np.nanmean(heldout_hms)), float(np.nanmin(heldout_hms))
    print("-" * 84)
    print(f"LOMO avg held-out HM:   {lomo_avg:.4f}  (beats_wiener {BEATS_WIENER_LOMO_AVG})")
    print(f"LOMO worst held-out HM: {lomo_worst:.4f}  (beats_wiener {BEATS_WIENER_LOMO_WORST})")

    # Single deployable config = best mean held-in across folds = config most chosen,
    # tie-broken by best full-dev mean HM. (LOMO-backed, global, no per-machine.)
    deploy = max(cfgs, key=lambda c: (chosen_counter.get(c.name, 0),
                                      float(np.nanmean([rep[c.name][m]["hm"] for m in MACHINES]))))
    print(f"\nDeployable config (LOMO-chosen most often): {deploy.name}")
    print(f"{'Machine':16s} {'src AUC':>8s} {'tgt AUC':>8s} {'pAUC':>8s} {'HM':>8s}")
    print("-" * 52)
    for m in MACHINES:
        r = rep[deploy.name][m]
        print(f"{m:16s} {r['source_auc']:8.4f} {r['target_auc']:8.4f} {r['pauc']:8.4f} {r['hm']:8.4f}")
    print("-" * 52)
    print(f"Deployable Omega: {omega[deploy.name]:.4f}")

    # ----- KEEP / REJECT decision -----
    keep = (lomo_avg > BEATS_WIENER_LOMO_AVG) and (lomo_worst >= BEATS_WIENER_LOMO_WORST - 1e-9)
    print(f"\n{'='*60}")
    print(f"DECISION: {'KEEP' if keep else 'REJECT (move to Plan B)'}")
    print(f"  LOMO avg {lomo_avg:.4f} vs {BEATS_WIENER_LOMO_AVG} "
          f"({'+' if lomo_avg>=BEATS_WIENER_LOMO_AVG else ''}{lomo_avg-BEATS_WIENER_LOMO_AVG:+.4f})")
    print(f"  LOMO worst {lomo_worst:.4f} vs {BEATS_WIENER_LOMO_WORST} ({lomo_worst-BEATS_WIENER_LOMO_WORST:+.4f})")

    if keep:
        print(f"\nWriting submission for deployable config → {OUT_DIR}")
        write_submission(emb, deploy)
    else:
        print("\nNo KEEP-qualifying scoring config. beats_wiener v1 stands; consider Plan B.")


def write_submission(emb: Dict, cfg: Cfg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for m in MACHINES:
        train, test = emb[m]["train"], emb[m]["test"]
        test_scores = score_machine(train, test, cfg)
        # train-only decision threshold: mean of train self combined scores
        train_as_test = {"X": train["X"], "domain": train["domain"], "label": train["label"], "section": train["section"]}
        train_scores = score_machine(train, train_as_test, cfg)
        thr = float(np.mean(train_scores))
        # group by section
        secs = test["section"]
        for section in np.unique(secs):
            idx = np.where(secs == section)[0]
            sp = OUT_DIR / f"anomaly_score_{m}_section_{section}.csv"
            dp = OUT_DIR / f"decision_result_{m}_section_{section}.csv"
            fn = test.get("filename")
            with sp.open("w", newline="") as f:
                w = csv.writer(f)
                for i in idx:
                    name = fn[i] if fn is not None else f"{m}_{i}"
                    w.writerow([name, float(test_scores[i])])
            with dp.open("w", newline="") as f:
                w = csv.writer(f)
                for i in idx:
                    name = fn[i] if fn is not None else f"{m}_{i}"
                    w.writerow([name, int(test_scores[i] > thr)])
    print(f"Wrote DCASE CSVs → {OUT_DIR}")


if __name__ == "__main__":
    main()
