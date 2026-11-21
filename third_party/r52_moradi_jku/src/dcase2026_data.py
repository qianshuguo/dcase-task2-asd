"""
DCASE 2026 Task 2 data utilities.

Key design choice: keep the official two-channel signal.  Channel 0 is the
near microphone and channel 1 is the far microphone.  Do not denoise away the
far channel at loading time; create multiple mono views later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import re

import librosa
import numpy as np


@dataclass(frozen=True)
class DCASEClip:
    path: Path
    filename: str
    machine_type: str
    section: str
    split: str                 # train/test/unknown
    domain: Optional[str]       # source/target/None for evaluation test
    label: Optional[int]        # 0 normal, 1 anomaly, None for evaluation test
    attributes: str = ""


_SECTION_RE = re.compile(r"section[_-](\d+)", re.IGNORECASE)


def _find_machine_and_split(path: Path, raw_root: Path) -> Tuple[str, str]:
    """Infer machine type and split from a standard DCASE path.

    Expected examples:
      raw/fan/train/section_00_source_train_normal_0001_....wav
      raw/fan/test/section_00_source_test_anomaly_0001_....wav

    The function is intentionally permissive because the evaluation folder
    layout can differ slightly between local copies.
    """
    rel_parts = path.relative_to(raw_root).parts if raw_root in path.parents or path == raw_root else path.parts
    lower_parts = [p.lower() for p in rel_parts]

    split = "unknown"
    split_idx = None
    for candidate in ("train", "test"):
        if candidate in lower_parts:
            split = candidate
            split_idx = lower_parts.index(candidate)
            break

    if split_idx is not None and split_idx > 0:
        machine = rel_parts[split_idx - 1]
    elif len(rel_parts) >= 2:
        machine = rel_parts[-2]
    else:
        machine = path.parent.name

    return machine, split


def parse_dcase_filename(path: Path, raw_root: Optional[Path] = None) -> DCASEClip:
    raw_root = Path(raw_root) if raw_root is not None else _guess_raw_root(path)
    machine, split_from_dir = _find_machine_and_split(path, raw_root)

    stem = path.stem
    parts = stem.split("_")

    match = _SECTION_RE.search(stem)
    section = match.group(1) if match else "00"

    # DCASE filenames usually contain source/target and normal/anomaly.
    lower_parts = [p.lower() for p in parts]
    domain = None
    if "source" in lower_parts:
        domain = "source"
    elif "target" in lower_parts:
        domain = "target"

    label = None
    if "normal" in lower_parts:
        label = 0
    elif "anomaly" in lower_parts or "abnormal" in lower_parts:
        label = 1

    split = split_from_dir
    if "train" in lower_parts:
        split = "train"
    elif "test" in lower_parts:
        split = "test"

    # Attribute tokens begin after the numeric index in the usual naming style.
    # Keep as string for optional later grouping/classification.
    attr_start = None
    for i, p in enumerate(parts):
        if p.isdigit() and i >= 4:
            attr_start = i + 1
            break
    attributes = "_".join(parts[attr_start:]) if attr_start is not None and attr_start < len(parts) else ""

    return DCASEClip(
        path=path,
        filename=path.name,
        machine_type=machine,
        section=section,
        split=split,
        domain=domain,
        label=label,
        attributes=attributes,
    )


def _guess_raw_root(path: Path) -> Path:
    parts = list(path.resolve().parts)
    # Prefer the nearest directory named "raw".
    if "raw" in parts:
        idx = len(parts) - 1 - parts[::-1].index("raw")
        return Path(*parts[: idx + 1])
    return path.parent



def _has_train_test_wavs(root: Path) -> bool:
    """Quickly check whether a directory looks like a DCASE raw root."""
    if not root.exists() or not root.is_dir():
        return False
    seen_train = False
    seen_test = False
    seen_wav = False
    # Keep this bounded so a wrong large directory does not become painful.
    for i, wav in enumerate(root.rglob("*.wav")):
        if i > 5000:
            break
        seen_wav = True
        lower_parts = {part.lower() for part in wav.parts}
        if "train" in lower_parts:
            seen_train = True
        if "test" in lower_parts:
            seen_test = True
        if seen_wav and seen_train and seen_test:
            return True
    return False


def find_dcase_roots(search_root: str | Path = ".", max_candidates: int = 20) -> List[Path]:
    """Find likely DCASE dataset roots below search_root.

    This is intentionally conservative: it searches below the current project
    and returns directories that contain .wav files under both train/ and test/.
    It is meant to help when the user does not know whether the data was
    extracted as data/dcase2026t2/dev_data/raw, dev_data/raw, raw, or directly
    as machine/train/test folders.
    """
    base = Path(search_root).expanduser().resolve()
    if not base.exists():
        return []

    candidates = []
    seen = set()

    # First try obvious names without scanning the whole tree.
    obvious = [
        base,
        base / "raw",
        base / "dev_data" / "raw",
        base / "data" / "raw",
        base / "data" / "dev_data" / "raw",
        base / "data" / "dcase2026t2" / "dev_data" / "raw",
        base / "dcase2026t2" / "dev_data" / "raw",
    ]
    for cand in obvious:
        try:
            resolved = cand.resolve()
        except Exception:
            continue
        if resolved not in seen and _has_train_test_wavs(resolved):
            candidates.append(resolved)
            seen.add(resolved)
            if len(candidates) >= max_candidates:
                return candidates

    # Then scan from actual wav files and climb to useful ancestors.
    wav_count = 0
    for wav in base.rglob("*.wav"):
        wav_count += 1
        if wav_count > 20000:
            break
        parts_lower = [p.lower() for p in wav.parts]
        if "train" not in parts_lower and "test" not in parts_lower:
            continue
        for parent in wav.parents:
            if parent == base.parent:
                break
            name_lower = parent.name.lower()
            # Good roots are often named raw/dev_data/data or are the project root
            # containing machine_type/train and machine_type/test below it.
            if name_lower in {"raw", "dev_data", "data"} or parent == base:
                try:
                    resolved = parent.resolve()
                except Exception:
                    continue
                if resolved not in seen and _has_train_test_wavs(resolved):
                    candidates.append(resolved)
                    seen.add(resolved)
                    if len(candidates) >= max_candidates:
                        return candidates
    return candidates


def resolve_existing_data_root(root: str | Path, search_root: str | Path = ".") -> Path:
    """Return a usable dataset root or raise a helpful error with candidates."""
    requested = Path(root).expanduser()
    if requested.exists():
        return requested

    candidates = find_dcase_roots(search_root=search_root)
    msg = [f"Dataset path does not exist: {requested}"]
    if candidates:
        msg.append("\nI found these likely dataset roots instead:")
        for c in candidates[:10]:
            msg.append(f"  - {c}")
        msg.append("\nRe-run with one of them, for example:")
        msg.append(f"  python dcase2026_main.py --data-root {candidates[0]}")
    else:
        msg.append("\nI could not find any .wav dataset with both train/ and test/ folders under the current project.")
        msg.append("Run this to locate your extracted dataset:")
        msg.append("  find . -type f -name '*.wav' | head -20")
        msg.append("If it prints nothing, the DCASE 2026 dataset is not extracted in this folder yet.")
    raise FileNotFoundError("\n".join(msg))

def discover_dcase_clips(
    root: str | Path,
    split: Optional[str] = None,
    allow_unlabeled: bool = True,
) -> List[DCASEClip]:
    """Discover DCASE clips below a raw dataset root or any subdirectory.

    Parameters
    ----------
    root:
        Path such as ./data/dcase2026t2/dev_data/raw or a machine directory.
    split:
        Optional filter: "train", "test", or None.
    allow_unlabeled:
        Keep unlabeled evaluation clips. For development evaluation you can set
        this to False if you only want clips with normal/anomaly labels.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    raw_root = root if root.name == "raw" else _guess_raw_root(root)
    wav_files = sorted(root.rglob("*.wav"))
    clips: List[DCASEClip] = []
    for wav in wav_files:
        clip = parse_dcase_filename(wav, raw_root=raw_root)
        if split is not None and clip.split != split:
            continue
        if not allow_unlabeled and clip.label is None:
            continue
        # Training data should be normal-only for the official task.
        if clip.split == "train" and clip.label not in (0, None):
            continue
        clips.append(clip)
    return clips


def load_audio_stereo(path: str | Path, target_sr: int = 16000, mono_fallback: str = "duplicate") -> np.ndarray:
    """Load an audio file as float32 stereo array with shape [2, L].

    DCASE 2026 Task 2 is two-channel.  If a local file is accidentally mono,
    duplicate it instead of silently changing downstream shapes.
    """
    y, _ = librosa.load(str(path), sr=target_sr, mono=False)
    y = np.asarray(y, dtype=np.float32)

    if y.ndim == 1:
        if mono_fallback == "duplicate":
            y = np.stack([y, y], axis=0)
        elif mono_fallback == "zeros":
            y = np.stack([y, np.zeros_like(y)], axis=0)
        else:
            raise ValueError(f"Unsupported mono_fallback={mono_fallback}")
    elif y.ndim == 2:
        # librosa returns [channels, time]. Keep first two channels.
        if y.shape[0] == 1:
            y = np.concatenate([y, y], axis=0)
        elif y.shape[0] > 2:
            y = y[:2]
    else:
        raise ValueError(f"Unsupported audio shape {y.shape} for {path}")

    return y.astype(np.float32, copy=False)


def make_spatial_views(stereo: np.ndarray, views: Sequence[str] = ("near", "far", "diff", "sum")) -> List[np.ndarray]:
    """Create mono views from a [2, L] near/far recording.

    near: official channel 0, close to target machine
    far: official channel 1, farther from target machine
    diff: near - far, useful for suppressing common environmental noise
    sum: average of near and far, robust if one channel is weak
    """
    stereo = np.asarray(stereo, dtype=np.float32)
    if stereo.ndim == 1:
        near = far = stereo
    elif stereo.ndim == 2:
        near = stereo[0]
        far = stereo[1] if stereo.shape[0] > 1 else stereo[0]
    else:
        raise ValueError(f"Expected [2, L] or [L], got {stereo.shape}")

    out = []
    for view in views:
        if view == "near":
            out.append(near)
        elif view == "far":
            out.append(far)
        elif view == "diff":
            out.append(near - far)
        elif view == "sum":
            out.append(0.5 * (near + far))
        elif view == "adaptive":
            # Unsupervised two-channel cancellation:
            # estimate how much far-channel signal is present in near,
            # then subtract that projection. Uses no labels.
            denom = float(np.dot(far, far)) + 1e-8
            alpha = float(np.dot(near, far)) / denom
            out.append(near - alpha * far)
        elif view == "wiener":
            # Wiener-filtered near channel. Unsupervised denoising view.
            from scipy.signal import wiener
            out.append(wiener(near, mysize=801).astype(np.float32))
        elif view == "wiener_diff":
            # Wiener-filtered near-far difference.
            from scipy.signal import wiener
            out.append(wiener(near - far, mysize=801).astype(np.float32))
        elif view == "wiener_adaptive":
            # Adaptive residual, then Wiener-filtered.
            from scipy.signal import wiener
            denom = float(np.dot(far, far)) + 1e-8
            alpha = float(np.dot(near, far)) / denom
            residual = near - alpha * far
            out.append(wiener(residual, mysize=801).astype(np.float32))
        else:
            raise ValueError(f"Unknown spatial view: {view}")
    return out


def group_key(clip: DCASEClip) -> Tuple[str, str]:
    return str(clip.machine_type), str(clip.section)
