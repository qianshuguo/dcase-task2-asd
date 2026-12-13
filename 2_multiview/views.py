"""Mod 1: make 7 mono views from one stereo clip (ch0 = near mic, ch1 = far mic).

    near, far                 the two channels as they are
    wiener                    near with the far mic used as noise reference:
                              gain = sqrt(max(|N|^2 - 0.5 |F|^2, 0) / |N|^2)  (as in Huang_QWS)
    near_harm, near_perc      HPSS of near (librosa, soft masks: harm + perc ~ near)
    far_harm, far_perc        HPSS of far

To listen to / look at the views of some clips:
    python 2_multiview/views.py clip1.wav clip2.wav --out view_checks
"""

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


def load_stereo(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    if x.shape[1] < 2:
        raise ValueError(f"{path}: expected 2 channels, got {x.shape[1]}")
    return x[:, 0].copy(), x[:, 1].copy()


def _stft(y):
    return librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann")


def _istft(S, n):
    return librosa.istft(S, hop_length=HOP, window="hann", length=n).astype(np.float32)


def wiener(S_near, S_far, n, alpha=WIENER_ALPHA):
    p_near = np.abs(S_near) ** 2
    p_far = np.abs(S_far) ** 2
    gain = np.sqrt(np.maximum(p_near - alpha * p_far, 0.0) / (p_near + 1e-10))
    return _istft(S_near * gain, n)


def hpss(S, n):
    H, P = librosa.decompose.hpss(S, kernel_size=HPSS_KERNEL, margin=HPSS_MARGIN)
    return _istft(H, n), _istft(P, n)


def make_views(near, far, names=None):
    """-> dict view name -> waveform, for the requested views (default all 7)."""
    names = VIEW_NAMES if names is None else names
    bad = set(names) - set(VIEW_NAMES)
    if bad:
        raise ValueError(f"unknown views: {sorted(bad)}")

    n = len(near)
    out = {}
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


def stack_views(views, names):
    return np.stack([views[k] for k in names], axis=0)


def _rms_db(y):
    return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)


def check_clip(path, out_dir):
    # one wav per view + a spectrogram figure, to check the views by ear and eye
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


def main():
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
