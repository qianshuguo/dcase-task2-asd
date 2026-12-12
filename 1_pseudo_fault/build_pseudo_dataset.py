"""Build the train / val pseudo-fault dataset from the DCASE 2026 dev set.

Per machine type (1000 normal train clips: 990 source + 10 target):

  val/<machine>/
    normal/        100  held-out source clips, unchanged            label 0
    pseudo_fault/  100  same 100 clips + C-group (held-out) sounds  label 1
  train/<machine>/
    normal/        900  890 source + all 10 target, unchanged       label 0
    room_event/    450  sound louder in FAR, quiet/late copy in near label 0
    pseudo_fault/  450  fault at the machine: louder in NEAR         label 1

The 900 training clips are shuffled and split in half: 450 become pseudo
faults, the other 450 room events (disjoint). DCASE test clips are never read.

Fault methods (train, 450 per machine)
  A_impulsive 50% : short hit from a FSD50K A-group clip, repeated every 0.2-2 s
  B_friction  25% : 1-5 s segment of a FSD50K B-group clip
  mod         25% : change the near signal itself (am / band / clip / dropout)
Room events use A (2/3) and B (1/3) sounds only.
Val faults use the C group (Hammer, Ratchet_and_pawl -> impulsive; Sawing -> friction).

Every random choice is stored in the CSVs, so each file can be traced and
regenerated. Unchanged normal clips are hard links (no extra disk space).

Usage
  python build_pseudo_dataset.py --dcase_root <dcase2026_dev> \
      --fsd_selected <FSD50Kdata/selected> --out <output dir> [--machines fan]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16000
N_VAL = 100
SEED = 0
MACHINES = ["ToyCar", "ToyCarEmu", "bearingEmu", "fan",
            "gearboxEmu", "sliderEmu", "valveEmu"]

SNR_DB = (-15.0, 0.0)          # fault level vs. the receiving mic, active region only
ATTEN_DB = -20.0               # level of the copy at the other mic
DELAY_MS = (1.5, 3.0)          # arrival delay at the other mic
PERIOD_S = (0.2, 2.0)          # impulsive repeat period
HIT_S = (0.05, 0.5)            # impulsive hit length
FRICTION_S = (1.0, 5.0)        # friction segment length
FAULT_MIX = {"A_impulsive": 0.50, "B_friction": 0.25, "mod": 0.25}
ROOM_MIX = {"A_impulsive": 2 / 3, "B_friction": 1 / 3}
MOD_METHODS = ["am", "band", "clip", "dropout"]
C_STYLE = {"Hammer": "A_impulsive", "Ratchet_and_pawl": "A_impulsive",
           "Sawing": "B_friction"}

FIELDS = ["file", "source_file", "machine", "section", "domain", "attribute",
          "split", "kind", "label", "method", "fsd_group", "fsd_class",
          "fsd_fname", "snr_db", "delay_samples", "atten_db", "params", "seed"]


# ---------------------------------------------------------------- helpers
def parse_name(name: str) -> dict:
    m = re.match(r"section_(\d+)_(source|target)_train_normal_(\d{4})_?(.*)\.wav$", name)
    if not m:
        raise ValueError(f"unexpected file name {name}")
    return {"section": m.group(1), "domain": m.group(2),
            "attribute": m.group(4) or "noAttribute"}


def stratified_pick(files: list[str], n: int, rng) -> list[str]:
    """Pick n files with each attribute keeping its share of the total."""
    strata: dict[str, list[str]] = {}
    for f in files:
        strata.setdefault(parse_name(f)["attribute"], []).append(f)
    keys = sorted(strata)
    exact = {k: n * len(strata[k]) / len(files) for k in keys}
    take = {k: int(np.floor(exact[k])) for k in keys}
    rest = n - sum(take.values())
    for k in sorted(keys, key=lambda k: exact[k] - take[k], reverse=True)[:rest]:
        take[k] += 1
    picked = []
    for k in keys:
        pool = sorted(strata[k])
        picked += list(rng.choice(pool, size=take[k], replace=False))
    return sorted(picked)


def load_fsd(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def frame_rms(x: np.ndarray, hop: int = 160) -> np.ndarray:
    n = len(x) // hop
    if n == 0:
        return np.array([np.sqrt(np.mean(x ** 2) + 1e-12)])
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def fade(x: np.ndarray, ms: float = 5.0) -> np.ndarray:
    n = min(int(SR * ms / 1000), len(x) // 2)
    if n > 0:
        w = np.linspace(0, 1, n, dtype=np.float32)
        x = x.copy()
        x[:n] *= w
        x[-n:] *= w[::-1]
    return x


def delay(x: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([np.zeros(n, np.float32), x[: len(x) - n]])


def active_mask(f: np.ndarray, hop: int = 160, floor_db: float = -40.0) -> np.ndarray:
    r = frame_rms(f, hop)
    on = 20 * np.log10(r / r.max()) > floor_db
    mask = np.repeat(on, hop)
    return np.concatenate([mask, np.zeros(len(f) - len(mask), bool)])


def scale_to_snr(f: np.ndarray, ref: np.ndarray, snr_db: float) -> np.ndarray:
    m = active_mask(f)
    p_f = np.mean(f[m] ** 2) + 1e-12
    p_r = np.mean(ref[m] ** 2) + 1e-12
    return f * np.sqrt(p_r / p_f * 10 ** (snr_db / 10))


# ------------------------------------------------------- fault tracks
def impulsive_track(src: np.ndarray, n: int, rng) -> tuple[np.ndarray, dict]:
    r = frame_rms(src)
    peak = int(np.argmax(r)) * 160
    period = rng.uniform(*PERIOD_S)
    hit_len = min(rng.uniform(*HIT_S), 0.8 * period)
    start = max(0, peak - int(0.01 * SR))
    hit = src[start: start + int(hit_len * SR)]
    hit = fade(hit)
    track = np.zeros(n, np.float32)
    t = rng.uniform(0, period)
    n_hits = 0
    while t * SR < n:
        i = int(t * SR)
        g = 10 ** (rng.uniform(-3, 3) / 20)
        seg = hit[: n - i] * g
        track[i: i + len(seg)] += seg
        n_hits += 1
        t += period * rng.uniform(0.9, 1.1)
    return track, {"period_s": round(period, 3), "hit_s": round(len(hit) / SR, 3),
                   "n_hits": n_hits, "src_peak_s": round(peak / SR, 3)}


def friction_track(src: np.ndarray, n: int, rng) -> tuple[np.ndarray, dict]:
    dur = rng.uniform(*FRICTION_S)
    L = int(dur * SR)
    if len(src) < L:
        src = np.tile(src, int(np.ceil(L / len(src))))
    s0 = int(rng.integers(0, len(src) - L + 1))
    seg = fade(src[s0: s0 + L], ms=50)
    pos = int(rng.integers(0, n - L + 1))
    track = np.zeros(n, np.float32)
    track[pos: pos + L] = seg
    return track, {"dur_s": round(dur, 3), "start_s": round(pos / SR, 3),
                   "src_offset_s": round(s0 / SR, 3)}


def apply_mod(near: np.ndarray, method: str, rng) -> tuple[np.ndarray, dict]:
    n = len(near)
    if method == "am":
        f, m, ph = rng.uniform(1, 20), rng.uniform(0.2, 0.5), rng.uniform(0, 2 * np.pi)
        t = np.arange(n) / SR
        return (near * (1 + m * np.sin(2 * np.pi * f * t + ph))).astype(np.float32), \
            {"freq_hz": round(f, 2), "depth": round(m, 3)}
    if method == "band":
        fc = float(np.exp(rng.uniform(np.log(200), np.log(6000))))
        width_oct = rng.uniform(1 / 3, 1)
        lo, hi = fc * 2 ** (-width_oct / 2), min(fc * 2 ** (width_oct / 2), 7900)
        g_db = rng.choice([-1, 1]) * rng.uniform(6, 12)
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        band = sosfiltfilt(sos, near).astype(np.float32)
        return near + (10 ** (g_db / 20) - 1) * band, \
            {"fc_hz": round(fc, 1), "width_oct": round(width_oct, 3), "gain_db": round(g_db, 2)}
    if method == "clip":
        q = rng.uniform(0.90, 0.99)
        c = float(np.quantile(np.abs(near), q))
        return np.clip(near, -c, c), {"quantile": round(q, 3)}
    if method == "dropout":
        out = near.copy()
        k = int(rng.integers(1, 4))
        segs = []
        for _ in range(k):
            L = int(rng.uniform(0.05, 0.3) * SR)
            s = int(rng.integers(0, n - L))
            env = np.ones(L, np.float32) - 0.9 * fade(np.ones(L, np.float32))
            out[s: s + L] *= env
            segs.append([round(s / SR, 3), round(L / SR, 3)])
        return out, {"segments_s": segs}
    raise ValueError(method)


# ------------------------------------------------------------- builder
class FsdPool:
    """Draw clips without replacement, reshuffling when the pool runs out."""

    def __init__(self, rows: list[dict], rng):
        self.rows, self.rng, self.order = rows, rng, []

    def draw(self) -> dict:
        if not self.order:
            self.order = list(self.rng.permutation(len(self.rows)))
        return self.rows[self.order.pop()]


def make_sample(near, far, kind, method, fsd_row, fsd_root, rng):
    """Return (near, far, info) for one pseudo fault / room event."""
    n = len(near)
    info = {"fsd_group": "", "fsd_class": "", "fsd_fname": "", "snr_db": "",
            "delay_samples": "", "atten_db": "", "params": {}}
    if method in MOD_METHODS:
        near, p = apply_mod(near, method, rng)
        info["params"] = p
        return near, far, info

    src = load_fsd(fsd_root / fsd_row["path"])
    style = C_STYLE.get(fsd_row["class"], fsd_row["group"])
    if style == "A_impulsive":
        track, p = impulsive_track(src, n, rng)
    else:
        track, p = friction_track(src, n, rng)
    snr = rng.uniform(*SNR_DB)
    d = int(round(rng.uniform(*DELAY_MS) * SR / 1000))
    a = 10 ** (ATTEN_DB / 20)
    loud, quiet = (near, far) if kind == "pseudo_fault" else (far, near)
    track = scale_to_snr(track, loud, snr)
    # Keep the mix below full scale by turning down only the added sound, never
    # the background (a global rescale would make "quieter clip" a shortcut).
    for _ in range(60):
        if max(np.abs(loud + track).max(), np.abs(quiet + a * delay(track, d)).max()) <= 0.99:
            break
        track *= 10 ** (-0.5 / 20)
        snr -= 0.5
    loud, quiet = loud + track, quiet + a * delay(track, d)
    # pseudo fault: at the machine -> near loud, far quiet + late
    # room event:   in the room   -> far loud,  near quiet + late
    near, far = (loud, quiet) if kind == "pseudo_fault" else (quiet, loud)
    info.update(fsd_group=fsd_row["group"], fsd_class=fsd_row["class"],
                fsd_fname=fsd_row["fname"], snr_db=round(snr, 2),
                delay_samples=d, atten_db=ATTEN_DB, params=p)
    return near, far, info


def write_wav(path: Path, near: np.ndarray, far: np.ndarray) -> None:
    x = np.stack([near, far], axis=1)
    peak = np.abs(x).max()
    if peak > 0.99:
        x *= 0.99 / peak
    sf.write(path, x, SR, subtype="PCM_16")


def counts_from_mix(mix: dict, total: int) -> list[str]:
    keys = list(mix)
    c = {k: int(round(mix[k] * total)) for k in keys}
    c[keys[0]] += total - sum(c.values())
    return [k for k in keys for _ in range(c[k])]


def build_machine(machine: str, mi: int, args, fsd: dict) -> list[dict]:
    rng = np.random.default_rng([SEED, mi])
    train_dir = args.dcase_root / machine / "train"
    files = sorted(p.name for p in train_dir.glob("*.wav"))
    assert all("_train_normal_" in f for f in files)
    source = [f for f in files if parse_name(f)["domain"] == "source"]
    target = [f for f in files if parse_name(f)["domain"] == "target"]

    val_files = stratified_pick(source, N_VAL, rng)
    train_files = sorted(set(files) - set(val_files))
    shuffled = list(rng.permutation(train_files))
    fault_files = sorted(shuffled[: len(shuffled) // 2])
    room_files = sorted(shuffled[len(shuffled) // 2:])

    pools = {g: FsdPool(fsd[g], rng) for g in fsd}
    fault_methods = list(rng.permutation(counts_from_mix(FAULT_MIX, len(fault_files))))
    room_methods = list(rng.permutation(counts_from_mix(ROOM_MIX, len(room_files))))
    mod_cycle = list(rng.permutation(
        [MOD_METHODS[i % 4] for i in range(fault_methods.count("mod"))]))

    rows: list[dict] = []

    def emit(split, kind, label, src_name, method_group, out_name, seed_idx):
        meta = parse_name(src_name)
        out_dir = args.out / split / machine / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / out_name
        src_path = train_dir / src_name
        info = {"fsd_group": "", "fsd_class": "", "fsd_fname": "", "snr_db": "",
                "delay_samples": "", "atten_db": "", "params": {}}
        method = ""
        sample_seed = ""
        if kind == "normal":
            if out_path.exists():
                out_path.unlink()
            os.link(src_path, out_path)
        else:
            srng = np.random.default_rng([SEED, mi, seed_idx])
            sample_seed = f"{SEED}-{mi}-{seed_idx}"
            x, sr = sf.read(src_path, dtype="float32")
            assert sr == SR and x.shape[1] == 2
            near, far = x[:, 0].copy(), x[:, 1].copy()
            if method_group == "mod":
                method = mod_cycle.pop()
                fsd_row = None
            else:
                fsd_row = pools[method_group].draw()
                style = C_STYLE.get(fsd_row["class"], fsd_row["group"])
                method = "impulsive" if style == "A_impulsive" else "friction"
            near, far, info = make_sample(near, far, kind, method, fsd_row,
                                          args.fsd_selected, srng)
            write_wav(out_path, near, far)
        rows.append({
            "file": f"{split}/{machine}/{kind}/{out_name}",
            "source_file": f"{machine}/train/{src_name}",
            "machine": machine, "section": meta["section"], "domain": meta["domain"],
            "attribute": meta["attribute"], "split": split, "kind": kind,
            "label": label, "method": method, **{k: info[k] for k in
            ["fsd_group", "fsd_class", "fsd_fname", "snr_db", "delay_samples", "atten_db"]},
            "params": json.dumps(info["params"]) if info["params"] else "",
            "seed": sample_seed,
        })

    for i, f in enumerate(val_files):
        emit("val", "normal", 0, f, None, f, 0)
        emit("val", "pseudo_fault", 1, f, "C_validation",
             f.replace(".wav", "__fault.wav"), 10_000 + i)
    for f in train_files:
        emit("train", "normal", 0, f, None, f, 0)
    for i, f in enumerate(fault_files):
        emit("train", "pseudo_fault", 1, f, fault_methods[i],
             f.replace(".wav", "__fault.wav"), 20_000 + i)
    for i, f in enumerate(room_files):
        emit("train", "room_event", 0, f, room_methods[i],
             f.replace(".wav", "__room.wav"), 30_000 + i)

    for split in ("train", "val"):
        mrows = [r for r in rows if r["split"] == split]
        base = args.out / split / machine
        write_csv(base / f"{machine}_{split}_all.csv", mrows)
        for kind in sorted({r["kind"] for r in mrows}):
            write_csv(base / f"{kind}.csv", [r for r in mrows if r["kind"] == kind])
    print(f"{machine}: val {len(val_files)}+{len(val_files)}  "
          f"train normal {len(train_files)} (target {len(target)}), "
          f"fault {len(fault_files)}, room {len(room_files)}")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcase_root", required=True, type=Path)
    ap.add_argument("--fsd_selected", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--machines", nargs="*", default=MACHINES)
    args = ap.parse_args()

    fsd: dict[str, list[dict]] = {}
    for g in ("A_impulsive", "B_friction", "C_validation"):
        with open(args.fsd_selected / f"{g}.csv", newline="") as f:
            fsd[g] = list(csv.DictReader(f))

    all_rows = []
    for m in args.machines:
        all_rows += build_machine(m, MACHINES.index(m), args, fsd)
    if set(args.machines) == set(MACHINES):
        write_csv(args.out / "all_samples.csv", all_rows)
        split_rows = sorted({(r["source_file"], r["split"]) for r in all_rows
                             if r["kind"] == "normal"})
        with open(args.out / "split.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source_file", "split"])
            w.writerows(split_rows)


if __name__ == "__main__":
    main()
