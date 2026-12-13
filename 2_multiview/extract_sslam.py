"""Run every clip through the frozen SSLAM encoder (layer 12), once per view.

We call rank 53's own extractor (third_party/r53_kim_ludo/src/encoders/feature_extractors.py),
so mel settings, normalisation and layer are the same as in their system. Their code averages
all patch tokens; we keep the (64 time x 8 band) patch grid and average every 8 time steps,
so each clip gives (7 views, 8 time, 8 bands, 768).

Output in --out: feats.npy (float16), files.csv (row -> wav path relative to --root), meta.json.

    python 2_multiview/extract_sslam.py --root "../final data" --sslam_dir /path/to/sslam \
        --out embeddings --device mps
--sslam_dir must contain SSLAM_pretrain/ in the layout rank 53 expects. Try --limit 16 first.
"""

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

from views import SR, VIEW_NAMES, load_stereo, make_views, stack_views  # noqa: E402

CLIP_SAMPLES = 10 * SR          # rank 53 crops/pads every clip to 10 s
LAYER = 12
GRID_T, GRID_F, DIM = 64, 8, 768
N_SEG = 8                       # time segments kept (64 / 8 = 8 steps each)


def fixed_10s(y):
    # same as rank 53's fixed_10s_sample
    if len(y) >= CLIP_SAMPLES:
        return y[:CLIP_SAMPLES]
    return np.pad(y, (0, CLIP_SAMPLES - len(y)))


class ViewDataset(Dataset):
    def __init__(self, root, files, view_names):
        self.root, self.files, self.view_names = root, files, view_names

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        near, far = load_stereo(self.root / self.files[i])
        near, far = fixed_10s(near), fixed_10s(far)
        v = make_views(near, far, self.view_names)
        return torch.from_numpy(stack_views(v, self.view_names))   # (V, 160000)


def load_sslam(sslam_dir, device):
    from src.encoders.feature_extractors import EatFeatureExtractor
    ext = EatFeatureExtractor("sslam", sslam_dir)
    ext.model.to(device).eval()
    return ext


@torch.no_grad()
def embed(ext, wavs):
    """(B, V, n) -> (B, V, 8, 8, 768)"""
    B, V, n = wavs.shape
    tok = ext._extract_patch_token_layers(wavs.reshape(B * V, n), score_layer=LAYER)[0]
    if tok.shape[1:] != (GRID_T * GRID_F, DIM):
        raise RuntimeError(f"unexpected SSLAM output {tuple(tok.shape)}")
    grid = tok.reshape(B, V, GRID_T, GRID_F, DIM)                  # time first
    return grid.reshape(B, V, N_SEG, GRID_T // N_SEG, GRID_F, DIM).mean(3)


def list_wavs(root, pattern, skip, limit):
    files = sorted(p.relative_to(root).as_posix() for p in root.glob(pattern)
                   if not set(p.relative_to(root).parts[:-1]) & set(skip))
    return files[:limit] if limit else files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="dataset folder; file paths are stored relative to it")
    ap.add_argument("--pattern", default="**/*.wav")
    ap.add_argument("--skip", nargs="*", default=["checks"], help="folder names to ignore")
    ap.add_argument("--sslam_dir", required=True,
                    help="folder that contains SSLAM_pretrain/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    files = list_wavs(args.root, args.pattern, args.skip, args.limit)
    if not files:
        raise SystemExit(f"no files match {args.root}/{args.pattern}")
    N, V = len(files), len(VIEW_NAMES)
    device = torch.device(args.device)
    print(f"{N} files, {V} views, device {device}")

    ext = load_sslam(args.sslam_dir, device)

    args.out.mkdir(parents=True, exist_ok=True)
    feats_mm = np.lib.format.open_memmap(args.out / "feats.npy", mode="w+",
                                         dtype=np.float16,
                                         shape=(N, V, N_SEG, GRID_F, DIM))
    with open(args.out / "files.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file"])
        w.writerows(enumerate(files))

    loader = DataLoader(ViewDataset(args.root, files, VIEW_NAMES),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    i, t0 = 0, time.time()
    for wavs in loader:
        feats = embed(ext, wavs.to(device, non_blocking=True))
        b = feats.shape[0]
        feats_mm[i:i + b] = feats.half().cpu().numpy()
        i += b
        rate = i / (time.time() - t0)
        print(f"\r{i}/{N} clips  {rate:.1f} clips/s  "
              f"eta {(N - i) / rate / 60:.1f} min", end="", flush=True)
    print()
    feats_mm.flush()

    meta = {
        "root": str(args.root), "n_files": N, "views": VIEW_NAMES,
        "layer": LAYER, "clip_seconds": CLIP_SAMPLES / SR,
        "feats_shape": [N, V, N_SEG, GRID_F, DIM],
        "feats_axes": ["file", "view", "time_segment", "band", "dim"],
        "dtype": "float16", "checkpoint": str(ext.ckpt_path),
        "minutes": round((time.time() - t0) / 60, 2),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}/ (feats.npy, files.csv, meta.json)")


if __name__ == "__main__":
    main()
