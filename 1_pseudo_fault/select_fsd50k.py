"""Select FSD50K eval clips used as pseudo-fault sources.

Groups
  A_impulsive  : short hits, repeated periodically            (training)
  B_friction   : friction / continuous sounds                 (training)
  C_validation : held-out classes, never used for training    (validation)

Rules
  - A clip is dropped if it carries any EXCLUDE label (music, speech, engines, fans...).
  - A clip with any C label goes to C only, so no sound class is shared between
    training and validation.
  - Otherwise the first matching class in A, then B, decides the group.

Usage
  python select_fsd50k.py --fsd_root ../../FSD50Kdata --out ../../FSD50Kdata/selected
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import soundfile as sf

GROUPS = {
    "A_impulsive": ["Knock", "Tap", "Thump_and_thud", "Rattle",
                    "Chink_and_clink", "Crack", "Tick"],
    "B_friction": ["Squeak", "Crackle", "Hiss"],
    "C_validation": ["Hammer", "Ratchet_and_pawl", "Sawing"],
}

EXCLUDE = {
    "Music", "Speech", "Human_voice", "Animal", "Water", "Liquid",
    "Mechanical_fan", "Engine", "Motor_vehicle_(road)", "Vehicle",
}


def assign(labels: set[str]) -> tuple[str, str] | None:
    if labels & EXCLUDE:
        return None
    for cls in GROUPS["C_validation"]:          # C first: keep it fully held out
        if cls in labels:
            return "C_validation", cls
    for group in ("A_impulsive", "B_friction"):
        for cls in GROUPS[group]:
            if cls in labels:
                return group, cls
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsd_root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--audio_dir", default="FSD50K.eval_audio")
    args = ap.parse_args()

    gt = args.fsd_root / "FSD50K.ground_truth" / "eval.csv"
    audio_dir = args.fsd_root / args.audio_dir

    rows_by_group: dict[str, list[dict]] = {g: [] for g in GROUPS}
    with open(gt, newline="") as f:
        for row in csv.DictReader(f):
            labels = set(row["labels"].split(","))
            hit = assign(labels)
            if hit is None:
                continue
            group, cls = hit
            src = audio_dir / f"{row['fname']}.wav"
            info = sf.info(src)
            dst_dir = args.out / group / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / src.name)
            rows_by_group[group].append({
                "fname": row["fname"],
                "path": f"{group}/{cls}/{src.name}",
                "group": group,
                "class": cls,
                "split": "val" if group == "C_validation" else "train",
                "duration_s": round(info.duration, 3),
                "sample_rate": info.samplerate,
                "all_labels": row["labels"],
            })

    fields = ["fname", "path", "group", "class", "split",
              "duration_s", "sample_rate", "all_labels"]
    all_rows = []
    for group, rows in rows_by_group.items():
        rows.sort(key=lambda r: (r["class"], int(r["fname"])))
        with open(args.out / f"{group}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        all_rows += rows
    with open(args.out / "all_selected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    for group, rows in rows_by_group.items():
        print(group, len(rows))
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["class"]] = counts.get(r["class"], 0) + 1
        for cls in GROUPS[group]:
            print(f"   {cls:20s} {counts.get(cls, 0)}")


if __name__ == "__main__":
    main()
