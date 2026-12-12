"""Mod 1: turn one stereo DCASE clip into 7 mono views for SSLAM.

Views (index: name):
    0 near          ch0, unchanged
    1 far           ch1, unchanged
    2 wiener        near denoised with far as the noise reference
    3 near_harm     HPSS harmonic part of near   (steady hum, tones)
    4 near_perc     HPSS percussive part of near (clicks, hits)
    5 far_harm      HPSS harmonic part of far
    6 far_perc      HPSS percussive part of far

Every view is float32, 16 kHz, same length as the input.

Wiener gain (as in rank 27 Huang_QWS; rank 52 JKU uses alpha=1, no sqrt):
    gain = sqrt(max(|N|^2 - alpha*|F|^2, 0) / (|N|^2 + eps)),  alpha = 0.5
HPSS: median filtering on the STFT magnitude (FitzGerald 2010, librosa),
soft masks, so harm + perc ~= the original signal.

Usage as a library:
    from views import load_stereo, make_views, VIEW_SETS
    near, far = load_stereo("clip.wav")
    v = make_views(near, far)            # dict name -> 1-D array
    x = stack_views(v, VIEW_SETS[7])     # (7, n_samples)

Quick check from the shell (writes one wav per view + a spectrogram png):
    python views.py clip1.wav [clip2.wav ...] --out view_checks
"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 16000
N_FFT = 1024
HOP = 256
WIENER_ALPHA = 0.5
HPSS_KERNEL = 31       # median filter length (frames for harm, bins for perc)
HPSS_MARGIN = 1.0      # 1.0 = soft split, harm + perc ~= input

VIEW_NAMES = ["near", "far", "wiener",
              "near_harm", "near_perc", "far_harm", "far_perc"]

# View combinations for the 2 / 3 / 7 experiments.
VIEW_SETS = {
    2: ["near", "far"],
    3: ["near", "far", "wiener"],
    7: VIEW_NAMES,
}


def load_stereo(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a 2-channel wav -> (near, far) float32 at 16 kHz."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    if x.shape[1] < 2:
        raise ValueError(f"{path}: expected 2 channels, got {x.shape[1]}")
    return x[:, 0].copy(), x[:, 1].copy()


def _stft(y: np.ndarray) -> np.ndarray:
    return librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann")


def _istft(S: np.ndarray, n: int) -> np.ndarray:
    return librosa.istft(S, hop_length=HOP, window="hann", length=n).astype(np.float32)


def wiener(S_near: np.ndarray, S_far: np.ndarray, n: int,
           alpha: float = WIENER_ALPHA) -> np.ndarray:
    """Near-mic STFT times a gain that removes what the far mic also hears."""
    p_near = np.abs(S_near) ** 2
    p_far = np.abs(S_far) ** 2
    gain = np.sqrt(np.maximum(p_near - alpha * p_far, 0.0) / (p_near + 1e-10))
    return _istft(S_near * gain, n)


def hpss(S: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Split one STFT into harmonic and percussive waveforms."""
    H, P = librosa.decompose.hpss(S, kernel_size=HPSS_KERNEL, margin=HPSS_MARGIN)
    return _istft(H, n), _istft(P, n)


def make_views(near: np.ndarray, far: np.ndarray,
               names: list[str] | None = None) -> dict[str, np.ndarray]:
    """Return the requested views (default: all 7) as name -> waveform."""
    names = VIEW_NAMES if names is None else names
    bad = set(names) - set(VIEW_NAMES)
    if bad:
        raise ValueError(f"unknown views: {sorted(bad)}")

    n = len(near)
    out: dict[str, np.ndarray] = {}
    if "near" in names:
        out["near"] = near.astype(np.float32)
    if "far" in names:
        out["far"] = far.astype(np.float32)

    need_near_stft = any(v in names for v in ("wiener", "near_harm", "near_perc"))
    need_far_stft = any(v in names for v in ("wiener", "far_harm", "far_perc"))
    S_near = _stft(near) if need_near_stft else None
    S_far = _stft(far) if need_far_stft else None

    if "wiener" in names:
        out["wiener"] = wiener(S_near, S_far, n)
    if "near_harm" in names or "near_perc" in names:
        out["near_harm"], out["near_perc"] = hpss(S_near, n)
    if "far_harm" in names or "far_perc" in names:
        out["far_harm"], out["far_perc"] = hpss(S_far, n)

    return {k: out[k] for k in names}


def stack_views(views: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    """(n_views, n_samples) array in the given order, ready for the encoder."""
    return np.stack([views[k] for k in names], axis=0)


# ---------------------------------------------------------------- checks --

def _rms_db(y: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)


def check_clip(path: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    near, far = load_stereo(path)
    v = make_views(near, far)
    stem = path.stem
    clip_dir = out_dir / stem
    clip_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{path.name}")
    for i, name in enumerate(VIEW_NAMES):
        y = v[name]
        sf.write(clip_dir / f"{i}_{name}.wav", y, SR, subtype="PCM_16")
        print(f"  {i} {name:<10} rms {_rms_db(y):6.1f} dBFS  peak {np.abs(y).max():.3f}")
    for ch in ("near", "far"):
        rec = v[f"{ch}_harm"] + v[f"{ch}_perc"]
        err = _rms_db(rec - v[ch]) - _rms_db(v[ch])
        print(f"  {ch}: harm+perc vs original, error {err:.1f} dB")

    fig, axes = plt.subplots(len(VIEW_NAMES), 1, figsize=(10, 2.0 * len(VIEW_NAMES)),
                             sharex=True)
    ref = np.abs(_stft(near)).max()
    for ax, name in zip(axes, VIEW_NAMES):
        D = librosa.amplitude_to_db(np.abs(_stft(v[name])), ref=ref, top_db=80)
        librosa.display.specshow(D, sr=SR, hop_length=HOP, x_axis="time",
                                 y_axis="log", ax=ax, vmin=-80, vmax=0)
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xlabel("")
    fig.suptitle(stem, fontsize=10)
    fig.tight_layout()
    fig.savefig(clip_dir / "views_spectrogram.png", dpi=110)
    plt.close(fig)


def main() -> None:
    import librosa.display  # noqa: F401  (needed by check_clip)

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wavs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("view_checks"))
    args = ap.parse_args()
    for p in args.wavs:
        check_clip(p, args.out)
    print(f"\nwrote {args.out}/")


if __name__ == "__main__":
    main()
