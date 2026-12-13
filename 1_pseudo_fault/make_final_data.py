"""Put the DCASE dev set and the pseudo clips into one folder with one metadata.csv.

Input:
    <data>/dcase2026_dev/<machine>/{train,test}/*.wav   (the DCASE 2026 dev set)
    --pseudo  output folder of build_pseudo_dataset.py (all_samples.csv, split.csv, train/, val/)
Output:
    <data>/pseudo/<machine>/{pseudo_fault,room_event}/*.wav
    <data>/metadata.csv     one row per wav, used by all scripts in 3_fusion head/

head_split: train / val for the fusion head (from split.csv), test for DCASE test clips.

    python 1_pseudo_fault/make_final_data.py --data "../final data" --pseudo pseudo_dataset
Add --no_copy to only write metadata.csv.
"""

import argparse
import csv
import shutil
from pathlib import Path

COLS = ["file", "machine", "section", "domain", "attribute", "set", "head_split", "kind",
        "label", "source_file", "method", "fsd_group", "fsd_class", "fsd_fname", "snr_db",
        "delay_samples", "atten_db", "params", "seed"]


def parse_name(name):
    # section_00_source_train_normal_0001_<attribute>.wav
    p = name[:-4].split("_")
    return {"section": p[1], "domain": p[2], "attribute": "_".join(p[6:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with dcase2026_dev/")
    ap.add_argument("--pseudo", type=Path, required=True, help="build_pseudo_dataset.py output")
    ap.add_argument("--out", type=Path, default=None, help="where to write metadata.csv (default: --data)")
    ap.add_argument("--no_copy", action="store_true")
    args = ap.parse_args()

    samples = list(csv.DictReader(open(args.pseudo / "all_samples.csv")))
    head_split = {r["source_file"]: r["split"] for r in csv.DictReader(open(args.pseudo / "split.csv"))}

    rows = []
    # DCASE clips stay where they are
    for f in sorted((args.data / "dcase2026_dev").glob("*/*/*.wav")):
        machine, split, name = f.parts[-3:]
        r = dict.fromkeys(COLS, "")
        r.update(file=f"dcase2026_dev/{machine}/{split}/{name}", machine=machine, set=split,
                 **parse_name(name))
        if split == "train":
            r.update(head_split=head_split[f"{machine}/train/{name}"], kind="normal", label=0)
        else:
            r.update(head_split="test", kind="test", label=int("_anomaly_" in name))
        rows.append(r)

    # pseudo faults and room events go to pseudo/<machine>/<kind>/
    for s in samples:
        if s["kind"] == "normal":
            continue
        new = f"pseudo/{s['machine']}/{s['kind']}/{Path(s['file']).name}"
        if not args.no_copy:
            (args.data / new).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.pseudo / s["file"], args.data / new)
        r = {k: s.get(k, "") for k in COLS}
        r.update(file=new, set="train", head_split=s["split"],
                 source_file="dcase2026_dev/" + s["source_file"])
        rows.append(r)

    out = (args.out or args.data) / "metadata.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
