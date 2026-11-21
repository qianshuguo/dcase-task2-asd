"""First-shot-VALID reconstruction of the old ~0.6249 branch for DCASE 2026 Task 2.

This keeps only the valid ideas from the old branch:
  - stereo Wiener denoising (far mic as noise reference),
  - frozen BEATs / PANNs embeddings (reused from dcase2026_models.py),
  - cosine-KNN scoring + PCA-Mahalanobis scoring,
  - train-only min-max score normalization.

It REMOVES every label-leaking part of the old branch:
  - NO MACHINE_HPARAMS (per-machine k/pca picked from dev),
  - NO acp_weight_optimization on test labels,
  - NO per-machine fusion weights from dev/test labels,
  - NO threshold tuning on anomalous labels.

Hyperparameters are GLOBAL (one k, one pca_dims, one optional fusion weight for
all machines). When chosen, they are chosen with leave-one-machine-type-out
validation that only ever sees held-in machines. Test labels are used ONLY to
report AUC/pAUC, never to fit banks, normalize, fuse, or select anything.

Banks are domain-split: a separate source / target normal memory bank per
(machine, section, domain); a clip's score is the min over the two domain banks.

Run modes:
  * fixed run (default): fit on all train, score all test, write DCASE CSVs,
    report Omega for given --k / --pca-dims / --encoder / --fusion / --input-view.
  * --leave-one-machine: diagnostic LOMO grid search over --k-grid / --pca-grid
    (and --weight-grid for --fusion global_weight). No CSVs are written.

Examples:
  python valid_old_branch_reconstruction.py --encoder both --fusion equal \
      --k 5 --pca-dims 128 --output-dir ./submission_valid_recon_both

  python valid_old_branch_reconstruction.py --leave-one-machine --encoder both \
      --fusion equal --k-grid 3,5,7,15 --pca-grid 32,64,128,256
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import librosa
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from dcase2026_data import DCASEClip, discover_dcase_clips, load_audio_stereo
from dcase2026_models import FrozenBEATsEncoder, FrozenPANNsEncoder

MAX_FPR = 0.1
CURRENT_VALID_FIXED_OMEGA = 0.57489  # baseline to beat (see CLAUDE.md)


# ---------------------------------------------------------------------------
# Mono signal construction (valid, no labels)
# ---------------------------------------------------------------------------
def wiener_denoise(near: np.ndarray, far: np.ndarray, n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    """Stereo Wiener filter: near=signal, far=noise reference. No labels used."""
    S1 = librosa.stft(near, n_fft=n_fft, hop_length=hop)
    S2 = librosa.stft(far, n_fft=n_fft, hop_length=hop)
    P1 = np.abs(S1) ** 2
    P2 = np.abs(S2) ** 2
    gain = np.maximum(0.0, (P1 - P2) / (P1 + 1e-10))
    y = librosa.istft(S1 * gain, hop_length=hop)
    return y.astype(np.float32)


def build_mono(stereo: np.ndarray, input_view: str, use_wiener: bool) -> np.ndarray:
    """Turn a [2, L] near/far recording into one mono signal."""
    near = stereo[0]
    far = stereo[1] if stereo.shape[0] > 1 else stereo[0]
    if use_wiener:
        return wiener_denoise(np.asarray(near, np.float32), np.asarray(far, np.float32))
    if input_view == "diff":
        return (near - far).astype(np.float32)
    if input_view == "near":
        return np.asarray(near, np.float32)
    raise ValueError(f"Unknown input_view: {input_view}")


def view_tag(input_view: str, use_wiener: bool) -> str:
    return "wiener" if use_wiener else input_view


# ---------------------------------------------------------------------------
# Embedding extraction (GPU, cached; independent of k/pca_dims)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def encode_signals(encoder, signals: List[np.ndarray], batch_size: int = 16) -> np.ndarray:
    """Encode mono signals; returns L2-normalized embeddings [N, D]."""
    out = []
    for i in range(0, len(signals), batch_size):
        chunk = signals[i : i + batch_size]
        max_len = max(len(s) for s in chunk)
        batch = torch.zeros(len(chunk), max_len, dtype=torch.float32)
        for j, s in enumerate(chunk):
            batch[j, : len(s)] = torch.from_numpy(np.asarray(s, dtype=np.float32))
        emb = encoder(batch).detach().cpu().float()
        out.append(emb)
    X = torch.cat(out, dim=0)
    X = F.normalize(X, p=2, dim=1)
    return X.numpy().astype(np.float32)


def _meta_arrays(clips: Sequence[DCASEClip]) -> Dict[str, np.ndarray]:
    return {
        "filename": np.array([c.filename for c in clips], dtype=object),
        "domain": np.array([c.domain or "source" for c in clips], dtype=object),
        "label": np.array([-1 if c.label is None else int(c.label) for c in clips], dtype=np.int64),
        "section": np.array([str(c.section) for c in clips], dtype=object),
    }


def extract_machine_split(
    encoder_names: List[str],
    encoders: Dict[str, object],
    machine: str,
    split: str,
    clips: Sequence[DCASEClip],
    input_view: str,
    use_wiener: bool,
    sample_rate: int,
    cache_dir: Path,
    batch_size: int,
) -> Dict[str, Dict]:
    """Return {enc_name: {"X": [N,D], "meta": {...}}} for one machine/split.

    Embeddings are cached per (encoder, view_tag, machine, split). The mono
    signals only depend on the view, so audio is loaded at most once per group.
    """
    vt = view_tag(input_view, use_wiener)
    result: Dict[str, Dict] = {}
    missing = []
    for name in encoder_names:
        cache = cache_dir / f"{name}_{vt}_{machine}_{split}.npz"
        if cache.exists():
            data = np.load(cache, allow_pickle=True)
            result[name] = {
                "X": data["X"],
                "meta": {k: data[k] for k in ("filename", "domain", "label", "section")},
            }
        else:
            missing.append(name)

    if missing:
        signals = [build_mono(load_audio_stereo(c.path, target_sr=sample_rate), input_view, use_wiener) for c in clips]
        meta = _meta_arrays(clips)
        for name in missing:
            t0 = time.time()
            X = encode_signals(encoders[name], signals, batch_size=batch_size)
            cache = cache_dir / f"{name}_{vt}_{machine}_{split}.npz"
            np.savez(cache, X=X, **meta)
            result[name] = {"X": X, "meta": meta}
            print(f"  [{name}] {machine}/{split}: {X.shape[0]} clips dim={X.shape[1]} ({time.time()-t0:.1f}s)")
    return result


# ---------------------------------------------------------------------------
# Scoring: cosine-KNN + PCA-Mahalanobis, train-only min-max scalers
# ---------------------------------------------------------------------------
def _knn_dists(query: torch.Tensor, bank: torch.Tensor, k: int) -> torch.Tensor:
    q = F.normalize(query, p=2, dim=1)
    b = F.normalize(bank, p=2, dim=1)
    sims = q @ b.T
    kk = min(k, sims.shape[1])
    top, _ = torch.topk(sims, kk, largest=True, dim=1)
    return (1.0 - top).mean(dim=1)


def _maha_dists(query: torch.Tensor, mean: torch.Tensor, V: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    Xc = query - mean
    Xp = Xc @ V
    m = torch.sum((Xp @ inv) * Xp, dim=1).clamp_min(0.0)
    return torch.sqrt(m + 1e-12)


def fit_bank(X: torch.Tensor, k: int, pca_dims: int, cov_eps: float = 1e-5) -> Optional[Dict]:
    """Fit one KNN+PCA-Maha bank on a normal train block. Train data only."""
    n = X.shape[0]
    if n < 3:
        return None
    pca_eff = min(pca_dims, n - 1, X.shape[1])
    mean = X.mean(dim=0, keepdim=True)
    Xc = X - mean
    _, _, V = torch.pca_lowrank(Xc, q=pca_eff, center=False)
    Xp = Xc @ V
    cov = torch.cov(Xp.T)
    if cov.dim() == 0:
        cov = cov.view(1, 1)
    inv = torch.linalg.pinv(cov + cov_eps * torch.eye(cov.shape[0], dtype=cov.dtype))
    knn = _knn_dists(X, X, k)
    maha = _maha_dists(X, mean, V, inv)
    return {
        "bank": X,
        "mean": mean,
        "V": V,
        "inv": inv,
        "k": k,
        "knn_min": float(knn.min()),
        "knn_max": float(knn.max()),
        "maha_min": float(maha.min()),
        "maha_max": float(maha.max()),
    }


def scaled_score(query: torch.Tensor, bank: Dict) -> torch.Tensor:
    """0.5*scaled_knn + 0.5*scaled_maha using TRAIN-only min-max scalers."""
    knn = _knn_dists(query, bank["bank"], bank["k"])
    maha = _maha_dists(query, bank["mean"], bank["V"], bank["inv"])
    knn_denom = max(bank["knn_max"] - bank["knn_min"], 1e-8)
    maha_denom = max(bank["maha_max"] - bank["maha_min"], 1e-8)
    sk = ((knn - bank["knn_min"]) / knn_denom).clamp_min(0.0)
    sm = ((maha - bank["maha_min"]) / maha_denom).clamp_min(0.0)
    return 0.5 * (sk + sm)


def score_one_encoder(train_X: np.ndarray, train_meta: Dict, test_X: np.ndarray, test_meta: Dict, k: int, pca_dims: int):
    """Score one machine for one encoder.

    Banks are split by (section, domain). A clip's score = min over the source
    and target banks of its section. Returns (test_scores, train_scores) where
    train_scores feed a train-only decision threshold.
    """
    Xtr = torch.from_numpy(np.asarray(train_X, np.float32))
    Xte = torch.from_numpy(np.asarray(test_X, np.float32))

    banks: Dict[Tuple[str, str], Dict] = {}
    for section in np.unique(train_meta["section"]):
        for domain in ("source", "target"):
            idx = (train_meta["section"] == section) & (train_meta["domain"] == domain)
            if idx.sum() == 0:
                continue
            bank = fit_bank(Xtr[torch.from_numpy(np.where(idx)[0])], k, pca_dims)
            if bank is not None:
                banks[(str(section), domain)] = bank

    if not banks:
        raise RuntimeError("No banks could be fit (train block too small).")

    def score_block(X: torch.Tensor, sections: np.ndarray) -> np.ndarray:
        scores = np.empty(X.shape[0], dtype=np.float64)
        for i in range(X.shape[0]):
            sec = str(sections[i])
            cands = [scaled_score(X[i : i + 1], banks[(sec, d)]).item() for d in ("source", "target") if (sec, d) in banks]
            if not cands:  # section unseen in train: fall back to all banks
                cands = [scaled_score(X[i : i + 1], b).item() for b in banks.values()]
            scores[i] = min(cands)
        return scores

    test_scores = score_block(Xte, test_meta["section"])
    train_scores = score_block(Xtr, train_meta["section"])
    return test_scores, train_scores


def fuse_encoder_scores(per_enc: Dict[str, np.ndarray], encoder_names: List[str], fusion: str, weight: Optional[float]) -> np.ndarray:
    """Combine per-encoder scores with a FIXED rule (no labels)."""
    if len(encoder_names) == 1:
        return per_enc[encoder_names[0]]
    if fusion == "equal":
        return np.mean([per_enc[n] for n in encoder_names], axis=0)
    if fusion == "global_weight":
        if len(encoder_names) != 2 or weight is None:
            raise ValueError("global_weight fusion needs exactly two encoders and a weight.")
        w = float(weight)
        return w * per_enc[encoder_names[0]] + (1.0 - w) * per_enc[encoder_names[1]]
    raise ValueError(f"Unknown fusion: {fusion}")


def score_machine(
    emb_train: Dict[str, Dict],
    emb_test: Dict[str, Dict],
    encoder_names: List[str],
    k: int,
    pca_dims: int,
    fusion: str,
    weight: Optional[float],
):
    """Return (test_scores, test_meta, decision_threshold) for one machine."""
    per_enc_test, per_enc_train = {}, {}
    for name in encoder_names:
        ts, tr = score_one_encoder(
            emb_train[name]["X"], emb_train[name]["meta"],
            emb_test[name]["X"], emb_test[name]["meta"], k, pca_dims,
        )
        per_enc_test[name] = ts
        per_enc_train[name] = tr
    fused_test = fuse_encoder_scores(per_enc_test, encoder_names, fusion, weight)
    fused_train = fuse_encoder_scores(per_enc_train, encoder_names, fusion, weight)
    threshold = float(np.mean(fused_train))  # train-only decision boundary, no labels
    return fused_test, emb_test[encoder_names[0]]["meta"], threshold


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def harmonic_mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
    return len(vals) / sum(1.0 / v for v in vals) if vals else float("nan")


def machine_metric_values(meta: Dict, scores: np.ndarray) -> List[float]:
    """Per (section): source AUC, target AUC, pAUC. Returns the flat list."""
    y = meta["label"]
    d = meta["domain"]
    sec = meta["section"]
    vals: List[float] = []
    for section in np.unique(sec):
        m = sec == section
        ys, ss, ds = y[m], scores[m], d[m]
        for dom in ("source", "target"):
            di = ds == dom
            if di.sum() > 0 and len(np.unique(ys[di])) > 1:
                vals.append(roc_auc_score(ys[di], ss[di]))
        if len(np.unique(ys)) > 1:
            vals.append(roc_auc_score(ys, ss, max_fpr=MAX_FPR))
    return vals


def machine_report(meta: Dict, scores: np.ndarray) -> Dict[str, float]:
    """Detailed source/target/pAUC + machine HM for one machine (section 00)."""
    y, d = meta["label"], meta["domain"]
    src = roc_auc_score(y[d == "source"], scores[d == "source"]) if (d == "source").sum() and len(np.unique(y[d == "source"])) > 1 else np.nan
    tgt = roc_auc_score(y[d == "target"], scores[d == "target"]) if (d == "target").sum() and len(np.unique(y[d == "target"])) > 1 else np.nan
    pauc = roc_auc_score(y, scores, max_fpr=MAX_FPR) if len(np.unique(y)) > 1 else np.nan
    return {"source_auc": src, "target_auc": tgt, "pauc": pauc, "hm": harmonic_mean([src, tgt, pauc])}


# ---------------------------------------------------------------------------
# DCASE CSV output
# ---------------------------------------------------------------------------
def write_submission(machine: str, meta: Dict, scores: np.ndarray, threshold: float, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_section: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(meta["section"]):
        by_section[str(s)].append(i)
    for section, idxs in by_section.items():
        sp = out_dir / f"anomaly_score_{machine}_section_{section}.csv"
        dp = out_dir / f"decision_result_{machine}_section_{section}.csv"
        with sp.open("w", newline="") as f:
            w = csv.writer(f)
            for i in idxs:
                w.writerow([meta["filename"][i], float(scores[i])])
        with dp.open("w", newline="") as f:
            w = csv.writer(f)
            for i in idxs:
                w.writerow([meta["filename"][i], int(scores[i] > threshold)])
        print(f"  wrote {sp.name} and {dp.name}")


# ---------------------------------------------------------------------------
# Data discovery / encoder building
# ---------------------------------------------------------------------------
def encoder_list(encoder_arg: str) -> List[str]:
    return {"beats": ["beats"], "panns": ["panns"], "both": ["beats", "panns"]}[encoder_arg]


def build_encoders(names: List[str], args, device) -> Dict[str, object]:
    encs: Dict[str, object] = {}
    for name in names:
        if name == "beats":
            encs[name] = FrozenBEATsEncoder(model_name=args.beats_checkpoint, device=device)
        elif name == "panns":
            encs[name] = FrozenPANNsEncoder(checkpoint_path=args.panns_checkpoint, input_sample_rate=args.sample_rate, device=device)
    return encs


def group_by_machine(clips: Sequence[DCASEClip]) -> Dict[str, List[DCASEClip]]:
    d: Dict[str, List[DCASEClip]] = defaultdict(list)
    for c in clips:
        d[c.machine_type].append(c)
    return d


def load_all_embeddings(args, encoder_names, device, machines_filter=None, smoke=False):
    """Discover clips and extract (cached) embeddings for all machines.

    Returns emb[machine] = {"train": {enc: {...}}, "test": {enc: {...}}}.
    """
    root = Path(args.data_root)
    train_clips = discover_dcase_clips(root, split="train", allow_unlabeled=True)   # normal-only by construction
    test_clips = discover_dcase_clips(root, split="test", allow_unlabeled=True)     # labeled dev or unlabeled eval
    train_by_m = group_by_machine(train_clips)
    test_by_m = group_by_machine(test_clips)
    machines = sorted(set(train_by_m) & set(test_by_m))
    if machines_filter:
        machines = [m for m in machines if m in machines_filter]
    if smoke:
        machines = machines[:2]

    # Decide whether any GPU work is needed (some cache missing).
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    vt = view_tag(args.input_view, args.use_wiener)
    need_gpu = any(
        not (cache_dir / f"{name}_{vt}_{m}_{split}.npz").exists()
        for m in machines for split in ("train", "test") for name in encoder_names
    )
    encoders = build_encoders(encoder_names, args, device) if need_gpu else {}

    emb: Dict[str, Dict] = {}
    for m in machines:
        tr_clips = train_by_m[m]
        te_clips = test_by_m[m]
        if smoke:
            tr_clips = tr_clips[:60]
            # Stratified test subset so both labels and domains are present.
            buckets: Dict[Tuple[Optional[str], Optional[int]], List[DCASEClip]] = defaultdict(list)
            for c in te_clips:
                buckets[(c.domain, c.label)].append(c)
            te_clips = [c for b in buckets.values() for c in b[:10]]
        emb[m] = {
            "train": extract_machine_split(encoder_names, encoders, m, "train", tr_clips, args.input_view, args.use_wiener, args.sample_rate, cache_dir, args.batch_size),
            "test": extract_machine_split(encoder_names, encoders, m, "test", te_clips, args.input_view, args.use_wiener, args.sample_rate, cache_dir, args.batch_size),
        }
    return machines, emb


# ---------------------------------------------------------------------------
# Mode 1: fixed run
# ---------------------------------------------------------------------------
def run_fixed(args, encoder_names, device):
    machines, emb = load_all_embeddings(args, encoder_names, device, smoke=args.smoke)
    out_dir = Path(args.output_dir)
    print(f"\nFixed run: encoder={args.encoder} view={view_tag(args.input_view, args.use_wiener)} "
          f"k={args.k} pca={args.pca_dims} fusion={args.fusion} weight={args.weight}")
    print(f"\n{'Machine':16s} {'src AUC':>8s} {'tgt AUC':>8s} {'pAUC':>8s} {'HM':>8s}")
    print("-" * 52)

    all_vals: List[float] = []
    for m in machines:
        scores, meta, thr = score_machine(emb[m]["train"], emb[m]["test"], encoder_names, args.k, args.pca_dims, args.fusion, args.weight)
        write_submission(m, meta, scores, thr, out_dir)
        rep = machine_report(meta, scores)
        all_vals.extend(machine_metric_values(meta, scores))
        print(f"{m:16s} {rep['source_auc']:8.4f} {rep['target_auc']:8.4f} {rep['pauc']:8.4f} {rep['hm']:8.4f}")

    omega = harmonic_mean(all_vals)
    print("-" * 52)
    print(f"Official-style Omega: {omega:.4f}   (current valid fixed = {CURRENT_VALID_FIXED_OMEGA})")
    print(f"Delta vs baseline: {omega - CURRENT_VALID_FIXED_OMEGA:+.4f}")
    print(f"Submissions written to {out_dir}")
    return omega


# ---------------------------------------------------------------------------
# Mode 2: leave-one-machine-type-out validation
# ---------------------------------------------------------------------------
def build_grid(args):
    ks = [int(x) for x in args.k_grid.split(",") if x.strip()]
    pcas = [int(x) for x in args.pca_grid.split(",") if x.strip()]
    if args.fusion == "global_weight":
        ws = [float(x) for x in args.weight_grid.split(",") if x.strip()]
    else:
        ws = [None]
    return list(itertools.product(ks, pcas, ws))


def select_config(heldin_machines: List[str], heldout: str, per_machine_hm: Dict[str, Dict], configs):
    """Pick the global config with the best MEAN HM over held-in machines.

    LEAKAGE FIREWALL: this function only receives held-in machine HMs. The
    held-out machine's metrics are never passed in and cannot influence the
    choice.
    """
    assert heldout not in heldin_machines, "Held-out machine leaked into selector!"
    best_cfg, best_score = None, -np.inf
    for cfg in configs:
        hms = [per_machine_hm[m][cfg] for m in heldin_machines if np.isfinite(per_machine_hm[m].get(cfg, np.nan))]
        if not hms:
            continue
        mean_hm = float(np.mean(hms))
        if mean_hm > best_score:
            best_cfg, best_score = cfg, mean_hm
    return best_cfg, best_score


def run_lomo(args, encoder_names, device):
    machines, emb = load_all_embeddings(args, encoder_names, device, smoke=args.smoke)
    configs = build_grid(args)
    print(f"\nLOMO validation: {len(machines)} machines x {len(configs)} configs "
          f"(encoder={args.encoder} view={view_tag(args.input_view, args.use_wiener)} fusion={args.fusion})")

    # Precompute each machine's HM and detailed report under every config.
    per_machine_hm: Dict[str, Dict] = {m: {} for m in machines}
    per_machine_rep: Dict[str, Dict] = {m: {} for m in machines}
    for m in machines:
        for (k, pca, w) in configs:
            scores, meta, _ = score_machine(emb[m]["train"], emb[m]["test"], encoder_names, k, pca, args.fusion, w)
            per_machine_hm[m][(k, pca, w)] = harmonic_mean(machine_metric_values(meta, scores))
            per_machine_rep[m][(k, pca, w)] = machine_report(meta, scores)
        print(f"  scored {m}: best-on-self HM={max(per_machine_hm[m].values()):.4f}")

    print("\n" + "-" * 96)
    print(f"{'Held-out':14s} {'chosen (k,pca,w)':22s} {'src':>7s} {'tgt':>7s} {'pAUC':>7s} {'HM':>8s} {'sel.meanHM':>10s}")
    print("-" * 96)

    rows, heldout_hms = [], []
    for heldout in machines:
        heldin = [m for m in machines if m != heldout]
        cfg, sel_score = select_config(heldin, heldout, per_machine_hm, configs)
        rep = per_machine_rep[heldout][cfg]      # evaluated AFTER selection, never used to choose
        heldout_hms.append(rep["hm"])
        rows.append({
            "heldout": heldout, "k": cfg[0], "pca_dims": cfg[1], "weight": cfg[2],
            "source_auc": rep["source_auc"], "target_auc": rep["target_auc"],
            "pauc": rep["pauc"], "hm": rep["hm"], "selector_mean_hm": sel_score,
        })
        print(f"{heldout:14s} {str(cfg):22s} {rep['source_auc']:7.4f} {rep['target_auc']:7.4f} "
              f"{rep['pauc']:7.4f} {rep['hm']:8.4f} {sel_score:10.4f}")

    avg_hm = float(np.nanmean(heldout_hms))
    worst_hm = float(np.nanmin(heldout_hms))
    print("-" * 96)
    print(f"Average held-out machine HM: {avg_hm:.4f}")
    print(f"Worst   held-out machine HM: {worst_hm:.4f}")
    print(f"(current valid fixed Omega = {CURRENT_VALID_FIXED_OMEGA})")

    out_csv = Path(f"valid_recon_lomo_{args.encoder}_{view_tag(args.input_view, args.use_wiener)}_{args.fusion}.csv")
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv}")
    return avg_hm, worst_hm


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="First-shot-valid reconstruction of the old branch.")
    p.add_argument("--data-root", type=str, default="./data/dcase2026t2")
    p.add_argument("--encoder", choices=["beats", "panns", "both"], default="beats")
    p.add_argument("--use-wiener", action="store_true")
    p.add_argument("--input-view", choices=["diff", "near"], default="diff")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--pca-dims", type=int, default=128)
    p.add_argument("--fusion", choices=["equal", "global_weight"], default="equal")
    p.add_argument("--weight", type=float, default=0.5, help="weight on first encoder for global_weight fusion (fixed run)")
    p.add_argument("--output-dir", type=str, default="./submission_valid_recon")
    p.add_argument("--leave-one-machine", action="store_true")
    # LOMO grids
    p.add_argument("--k-grid", type=str, default="3,5,7,15")
    p.add_argument("--pca-grid", type=str, default="32,64,128,256")
    p.add_argument("--weight-grid", type=str, default="0.3,0.5,0.7")
    # infra
    p.add_argument("--beats-checkpoint", type=str, default="./BEATs_iter3_plus.pt")
    p.add_argument("--panns-checkpoint", type=str, default="./Cnn14_mAP=0.431.pth")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--cache-dir", type=str, default="./valid_recon_emb_cache")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="tiny subset (2 machines, 40 clips) for an end-to-end check")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    encoder_names = encoder_list(args.encoder)
    print(f"Device: {device} | encoders: {encoder_names}")

    if args.leave_one_machine:
        run_lomo(args, encoder_names, device)
    else:
        run_fixed(args, encoder_names, device)


if __name__ == "__main__":
    main()
