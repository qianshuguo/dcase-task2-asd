"""Extract frozen SSLAM layer-12 embeddings for every view of every clip.

Pipeline per clip:
    stereo wav -> crop/pad to 10 s -> views.make_views (2 / 3 / 7 mono views)
    -> rank 53 SSLAM extractor, layer 12, CLS dropped -> (512, 768) per view
    -> patch grid (64 time, 8 bands, 768)
    -> mean over each block of 8 time steps -> (8 time, 8 bands, 768)

The SSLAM part reuses rank 53's own code
(third_party/r53_kim_ludo/src/encoders/feature_extractors.py,
EatFeatureExtractor._extract_patch_token_layers), so the mel settings,
normalisation and layer are exactly the same as in their system. We only skip
their pooling step and do our own.

Outputs in --out:
    feats.npy   float16 (N, V, 8, 8, 768)  views x time segments x bands x dim
    tmax.npy    float16 (N, V, 8, 768)     max over all 64 time steps per band
    files.csv   index,file                 file is relative to --root
    meta.json   views, shapes, layer, checkpoint, ...

Smaller inputs can be derived from feats.npy without running SSLAM again:
    448 tokens: feats.reshape(N, V*8*8, 768)
    56 tokens:  feats.mean(2)            -> (N, V, 8, 768)   (rank 53 pooling)
    7 tokens:   feats.mean((2, 3))       -> (N, V, 768)

Usage (from the repo root):
    # 1) pseudo dataset: train/ + val/ (normal, pseudo_fault, room_event), 14000 clips
    python multiview/extract_sslam.py \
        --root "/path/to/pseudo_dataset" \
        --sslam_dir ./transformer-ssl-asd/sslam \
        --out embeddings/pseudo_dataset --limit 16      # quick test first
    # then drop --limit for the full run

    # 2) DCASE dev test clips (7 machines x 200), for AUC / pAUC
    python multiview/extract_sslam.py \
        --root "/path/to/dcase2026_dev" --pattern "*/test/*.wav" \
        --sslam_dir ./transformer-ssl-asd/sslam --out embeddings/dcase_dev_test

files.csv paths match the "file" column of pseudo_dataset/all_samples.csv,
so labels (kind, machine, domain, ...) can be joined on it.

--sslam_dir must contain the folder SSLAM_pretrain/ (config.json,
model.safetensors, configuration_eat.py, model_core.py, eat_model.py,
modeling_eat.py), the same layout rank 53 expects.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
R53_DIR = HERE.parent / "third_party" / "r53_kim_ludo"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R53_DIR))

from views import SR, VIEW_SETS, load_stereo, make_views, stack_views  # noqa: E402

CLIP_SAMPLES = 10 * SR          # rank 53 crops/pads every clip to 10 s
LAYER = 12
GRID_T, GRID_F, DIM = 64, 8, 768
N_SEG = 8                       # time segments kept (64 / 8 = 8 steps each)


def fixed_10s(y: np.ndarray) -> np.ndarray:
    """Same as rank 53's fixed_10s_sample: cut or zero-pad to 10 s."""
    if len(y) >= CLIP_SAMPLES:
        return y[:CLIP_SAMPLES]
    return np.pad(y, (0, CLIP_SAMPLES - len(y)))


class ViewDataset(Dataset):
    def __init__(self, root: Path, files: list[str], view_names: list[str]):
        self.root, self.files, self.view_names = root, files, view_names

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        near, far = load_stereo(self.root / self.files[i])
        near, far = fixed_10s(near), fixed_10s(far)
        v = make_views(near, far, self.view_names)
        return torch.from_numpy(stack_views(v, self.view_names))   # (V, 160000)


def load_sslam(sslam_dir: str, device: torch.device):
    from src.encoders.feature_extractors import EatFeatureExtractor
    ext = EatFeatureExtractor("sslam", sslam_dir)
    ext.model.to(device).eval()
    return ext


@torch.no_grad()
def embed(ext, wavs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """wavs (B, V, n) -> feats (B, V, 8, 8, 768), tmax (B, V, 8, 768)."""
    B, V, n = wavs.shape
    tok = ext._extract_patch_token_layers(wavs.reshape(B * V, n), score_layer=LAYER)[0]
    if tok.shape[1:] != (GRID_T * GRID_F, DIM):
        raise RuntimeError(f"unexpected SSLAM output {tuple(tok.shape)}")
    grid = tok.reshape(B, V, GRID_T, GRID_F, DIM)                  # time first
    feats = grid.reshape(B, V, N_SEG, GRID_T // N_SEG, GRID_F, DIM).mean(3)
    tmax = grid.amax(2)
    return feats, tmax


def list_wavs(root: Path, pattern: str, skip: list[str],
              limit: int | None) -> list[str]:
    files = sorted(p.relative_to(root).as_posix() for p in root.glob(pattern)
                   if not set(p.relative_to(root).parts[:-1]) & set(skip))
    return files[:limit] if limit else files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True,
                    help="dataset folder; file paths are stored relative to it")
    ap.add_argument("--pattern", default="**/*.wav",
                    help='glob under --root, e.g. "*/test/*.wav" for DCASE test clips')
    ap.add_argument("--skip", nargs="*", default=["checks"],
                    help="folder names to ignore (default: checks)")
    ap.add_argument("--sslam_dir", required=True,
                    help="folder that contains SSLAM_pretrain/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--views", type=int, default=7, choices=sorted(VIEW_SETS))
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N files (for a quick test)")
    ap.add_argument("--batch_size", type=int, default=8, help="clips per batch")
    ap.add_argument("--workers", type=int, default=4,
                    help="CPU workers that build the views")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    view_names = VIEW_SETS[args.views]
    files = list_wavs(args.root, args.pattern, args.skip, args.limit)
    if not files:
        raise SystemExit(f"no files match {args.root}/{args.pattern}")
    N, V = len(files), len(view_names)
    device = torch.device(args.device)
    print(f"{N} files, {V} views {view_names}, device {device}")

    ext = load_sslam(args.sslam_dir, device)

    args.out.mkdir(parents=True, exist_ok=True)
    feats_mm = np.lib.format.open_memmap(args.out / "feats.npy", mode="w+",
                                         dtype=np.float16,
                                         shape=(N, V, N_SEG, GRID_F, DIM))
    tmax_mm = np.lib.format.open_memmap(args.out / "tmax.npy", mode="w+",
                                        dtype=np.float16, shape=(N, V, GRID_F, DIM))
    with open(args.out / "files.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file"])
        w.writerows(enumerate(files))

    loader = DataLoader(ViewDataset(args.root, files, view_names),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    i, t0 = 0, time.time()
    for wavs in loader:
        feats, tmax = embed(ext, wavs.to(device, non_blocking=True))
        b = feats.shape[0]
        feats_mm[i:i + b] = feats.half().cpu().numpy()
        tmax_mm[i:i + b] = tmax.half().cpu().numpy()
        i += b
        rate = i / (time.time() - t0)
        print(f"\r{i}/{N} clips  {rate:.1f} clips/s  "
              f"eta {(N - i) / rate / 60:.1f} min", end="", flush=True)
    print()
    feats_mm.flush()
    tmax_mm.flush()

    meta = {
        "root": str(args.root), "n_files": N, "views": view_names,
        "layer": LAYER, "clip_seconds": CLIP_SAMPLES / SR,
        "feats_shape": [N, V, N_SEG, GRID_F, DIM],
        "feats_axes": ["file", "view", "time_segment", "band", "dim"],
        "tmax_shape": [N, V, GRID_F, DIM],
        "tmax_axes": ["file", "view", "band", "dim"],
        "dtype": "float16", "checkpoint": str(ext.ckpt_path),
        "minutes": round((time.time() - t0) / 60, 2),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}/ (feats.npy, tmax.npy, files.csv, meta.json)")


if __name__ == "__main__":
    main()
