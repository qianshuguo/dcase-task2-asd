"""Extract frozen EAT embeddings on RAW spatial mono views (diff / near) and
cache them in the per-clip format used by the v3 LDKNN+shiftall scoring head.

Motivation: `submission_eat_diff` is the ONLY candidate with a strong fan TARGET
signal (fan tgt AUC 0.6096), but it was produced by the older multi-view EAT head
WITHOUT the v3 `shiftall` target-robustness augmentation. EAT on the raw diff/near
views has never been combined with the winning v3 head. This extractor caches
those embeddings so `score_eat_wiener_v3.py --encoder-tag eat_diff` can score them
unchanged.

Writes: <cache-dir>/eat_<view>_<machine>_<split>.npz  (keys: X, filename, domain,
label, section) where <view> in {diff, near}. NEW cache files only; does not touch
beats_/panns_/eat_wiener_ caches.

Difference from extract_eat_wiener.py: use_wiener=False, so build_mono returns the
raw diff (near-far) or near view (view_tag = the view name, NOT "wiener").

Reuses extract_machine_split() + FrozenEATEncoder. GPU only for this one-time
extraction; scoring afterwards is CPU. No labels used (stored only as metadata).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dcase2026_data import discover_dcase_clips
from valid_old_branch_reconstruction import extract_machine_split, group_by_machine
from dcase2026_models import FrozenEATEncoder

MACHINES = ["ToyCar", "ToyCarEmu", "bearingEmu", "fan", "gearboxEmu", "sliderEmu", "valveEmu"]
SUPPORTED_VIEWS = ("diff", "near")  # build_mono (use_wiener=False) only supports these


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default="./data/dcase2026t2")
    p.add_argument("--cache-dir", type=str, default="./valid_recon_emb_cache")
    p.add_argument("--eat-model-name", type=str, default="worstchan/EAT-base_epoch30_finetune_AS2M")
    p.add_argument("--views", type=str, default="diff", help="comma list from {diff,near}")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="2 machines, few clips, throwaway cache")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    bad = [v for v in views if v not in SUPPORTED_VIEWS]
    if bad:
        raise ValueError(f"Unsupported view(s) {bad}; supported (use_wiener=False): {SUPPORTED_VIEWS}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    root = Path(args.data_root)
    train_by_m = group_by_machine(discover_dcase_clips(root, split="train", allow_unlabeled=True))
    test_by_m = group_by_machine(discover_dcase_clips(root, split="test", allow_unlabeled=True))
    machines = sorted(set(train_by_m) & set(test_by_m))  # filesystem-driven; works for eval machines too
    if args.smoke:
        machines = machines[:2]

    print(f"Device: {device} | views: {views} | machines: {machines} | cache: {cache_dir}")
    print(f"Loading frozen EAT: {args.eat_model_name}")
    encoder = FrozenEATEncoder(model_name=args.eat_model_name, sample_rate=args.sample_rate, device=device)
    encoders = {"eat": encoder}

    for view in views:
        for m in machines:
            tr = train_by_m[m]
            te = test_by_m[m]
            if args.smoke:
                # Keep both domains present in the smoke set.
                tr = [c for c in tr if c.domain == "source"][:4] + [c for c in tr if c.domain == "target"][:4]
                te = te[:8]
            for split, clips in (("train", tr), ("test", te)):
                extract_machine_split(
                    encoder_names=["eat"], encoders=encoders, machine=m, split=split, clips=clips,
                    input_view=view, use_wiener=False, sample_rate=args.sample_rate,
                    cache_dir=cache_dir, batch_size=args.batch_size,
                )
    print("EAT raw-view extraction complete.")


if __name__ == "__main__":
    main()
