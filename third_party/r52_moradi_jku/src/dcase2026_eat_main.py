import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dcase2026_data import discover_dcase_clips
from dcase2026_models import (
    FrozenEATEncoder,
    SpatialMultiViewEncoder,
    DomainWiseLDKNNDetector,
)


def parse_label_domain(filename):
    name = Path(str(filename)).name.lower()
    label = 1 if "anomaly" in name else 0
    domain = "target" if "_target_" in name else "source"
    return label, domain


def harmonic_mean(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x) and x > 0]
    if not xs:
        return np.nan
    return len(xs) / sum(1.0 / x for x in xs)


def machine_metric(rows):
    df = pd.DataFrame(rows)
    y = df["label"].values
    s = df["score"].values
    d = df["domain"].values

    vals = []

    for domain in ["source", "target"]:
        idx = d == domain
        if idx.sum() > 0 and len(np.unique(y[idx])) > 1:
            vals.append(roc_auc_score(y[idx], s[idx]))

    if len(np.unique(y)) > 1:
        vals.append(roc_auc_score(y, s, max_fpr=0.1))

    return vals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data/dcase2026t2")
    parser.add_argument("--output-dir", type=str, default="./submission_eat_base")
    parser.add_argument("--eat-model-name", type=str, default="worstchan/EAT-base_epoch30_finetune_AS2M")
    parser.add_argument("--views", type=str, default="near,far,diff")
    parser.add_argument("--query-k", type=int, default=3)
    parser.add_argument("--density-k-source", type=int, default=16)
    parser.add_argument("--density-k-target", type=int, default=9)
    parser.add_argument("--metric", type=str, default="cosine")
    args = parser.parse_args()

    root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Discovering clips under {root}")
    train_clips = discover_dcase_clips(root, split="train", allow_unlabeled=True)
    test_clips = discover_dcase_clips(root, split="test", allow_unlabeled=True)     # labeled dev or unlabeled eval

    print(f"Found {len(train_clips)} train clips and {len(test_clips)} test clips")

    views = [v.strip() for v in args.views.split(",") if v.strip()]

    eat = FrozenEATEncoder(
        model_name=args.eat_model_name,
        device="cuda",
    )

    encoder = SpatialMultiViewEncoder(
        eat,
        views=views,
    )

    detector = DomainWiseLDKNNDetector(
        encoder,
        query_k=args.query_k,
        density_k_source=args.density_k_source,
        density_k_target=args.density_k_target,
        metric=args.metric,
    )

    print("\n=== Fitting EAT detector ===")
    detector.fit(train_clips)

    print("\n=== Scoring test clips ===")
    scores = detector.score_clips(test_clips, standardize=True)

    grouped = defaultdict(list)

    for clip, score in zip(test_clips, scores):
        filename = Path(clip.path).name if hasattr(clip, "path") else Path(clip.file_path).name
        label, domain = parse_label_domain(filename)

        row = {
            "filename": filename,
            "score": float(score),
            "label": label,
            "domain": domain,
            "machine": clip.machine_type,
            "section": clip.section,
        }
        grouped[(clip.machine_type, clip.section)].append(row)

    all_metric_values = []

    for (machine, section), rows in sorted(grouped.items()):
        score_path = out_dir / f"anomaly_score_{machine}_section_{section}.csv"
        decision_path = out_dir / f"decision_result_{machine}_section_{section}.csv"

        df = pd.DataFrame(rows)

        df[["filename", "score"]].to_csv(score_path, header=False, index=False)

        decision = df[["filename", "score"]].copy()
        decision["score"] = (decision["score"] > 0).astype(int)
        decision.to_csv(decision_path, header=False, index=False)

        print(f"Wrote {score_path} and {decision_path}")

    print()
    print(f"{'Machine':16s} {'Sec':>3s} {'AUC source':>10s} {'AUC target':>10s} {'pAUC':>10s}")
    print("-" * 58)

    for (machine, section), rows in sorted(grouped.items()):
        df = pd.DataFrame(rows)
        y = df["label"].values
        s = df["score"].values
        d = df["domain"].values

        source_auc = np.nan
        target_auc = np.nan
        pauc = np.nan

        idx = d == "source"
        if idx.sum() > 0 and len(np.unique(y[idx])) > 1:
            source_auc = roc_auc_score(y[idx], s[idx])
            all_metric_values.append(source_auc)

        idx = d == "target"
        if idx.sum() > 0 and len(np.unique(y[idx])) > 1:
            target_auc = roc_auc_score(y[idx], s[idx])
            all_metric_values.append(target_auc)

        if len(np.unique(y)) > 1:
            pauc = roc_auc_score(y, s, max_fpr=0.1)
            all_metric_values.append(pauc)

        print(f"{machine:16s} {section:>3s} {source_auc:10.4f} {target_auc:10.4f} {pauc:10.4f}")

    print("-" * 58)
    print(f"Official-style harmonic mean Î©: {harmonic_mean(all_metric_values):.4f}")


if __name__ == "__main__":
    main()
