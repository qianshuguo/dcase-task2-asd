"""Train the fusion head on frozen SSLAM features.

Data (defaults; embeddings/ sits in the repo root, git-ignored):
    embeddings/feats.npy         (15400, 7, 8, 8, 768)  from 2_multiview/extract_sslam.py
    embeddings/files.csv         row index -> file
    ../final data/metadata.csv   labels and splits, joined on "file"

Splits used (head_split column of metadata.csv):
    train : normal + room_event + pseudo_fault   (12600 clips)
    val   : normal + pseudo_fault                (1400 clips, never trained on)
    test  : DCASE test clips, NOT used here (scored later from emb.npy)

Loss per batch:
    CE   class of the clip, only on non-fault clips (normal + room_event)
         --cls machine         7 classes  (machine type)
         --cls machine_domain  14 classes (machine type x source/target)
    BCE  pseudo fault vs not, on all clips
    loss = CE + lam * BCE          (lam = 0 -> pseudo faults have no effect)

Pooling (how the Transformer's tokens become one embedding):
    --pool all       mean over all tokens -> 768-d (original)
    --pool per_view  mean inside each view, concat the 7 views -> 5376-d
                     (same shape as the untrained raw concat baseline)

Batches: 48 non-fault + 16 pseudo-fault clips (3:1), machines mixed at random.
    --target_per_batch k : k of the 48 non-fault slots are always target-domain
    clips (drawn with replacement). Only 70 of 6300 normal train clips are
    target, so without this the target classes are almost never seen.

Model selection: after every epoch, kNN on val.
    per machine: bank = head-train normal clips (900), query = val clips
    score = 1 - max cosine similarity, AUC(pseudo fault vs normal), mean over machines
Best epoch is kept; stops after --patience epochs without improvement.

Outputs in --out:
    model.pt     best state_dict + config
    emb.npy      (15400, d) embeddings of ALL clips with the best model, rows = files.csv
    files.csv    copy of the embedding row order
    log.csv      per-epoch losses and val AUC
    config.json  arguments, best epoch, best val AUC

Usage (from dcase-task2-asd/):
    python "3_fusion head/train.py" --views 7 --mode 448 --lam 1.0 --out runs/v7_448_lam1
    python "3_fusion head/train.py" --views 7 --mode 448 --lam 1.0 --cls machine_domain \
        --target_per_batch 8 --out runs/v7_448_lam1_md
    python "3_fusion head/train.py" --views 7 --mode 448 --lam 0 --pool per_view \
        --out runs/v7_448_lam0_pv
    python "3_fusion head/train.py" --names wiener near_perc --lam 0 --pool per_view \
        --lr 1e-5 --out runs/wp_448_lam0_pv_lr1e-5     # views by name
    python "3_fusion head/train.py" --views 7 --mode 448 --lam 1.0 --out runs/smoke \
        --epochs 2 --max_batches 20          # quick test
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent                       # finalProject/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "2_multiview"))

from fusion_head import FusionHead, head_loss       # noqa: E402
from views import VIEW_SETS                         # noqa: E402

N_FAULT_PER_BATCH_FRAC = 0.25                       # 3:1 non-fault : pseudo fault


# ----------------------------------------------------------------------------- data
def load_table(emb_dir: Path, metadata: Path) -> pd.DataFrame:
    files = pd.read_csv(emb_dir / "files.csv")
    meta = pd.read_csv(metadata)
    m = files.merge(meta, on="file", how="left", validate="one_to_one")
    if m["machine"].isna().any():
        raise SystemExit("some files in files.csv are missing from metadata.csv")
    return m.sort_values("index").reset_index(drop=True)


def view_indices(emb_dir: Path, names: list[str]) -> list[int]:
    stored = json.loads((emb_dir / "meta.json").read_text())["views"]
    bad = [v for v in names if v not in stored]
    if bad:
        raise SystemExit(f"unknown views {bad}; stored views: {stored}")
    return [stored.index(v) for v in names]


def read_batch(feats: np.ndarray, rows: np.ndarray, views: list[int],
               device: torch.device) -> torch.Tensor:
    """Read clips from the memmap (sorted read, original order kept)."""
    order = np.argsort(rows)
    x = np.empty((len(rows),) + feats.shape[1:], dtype=feats.dtype)
    x[order] = feats[rows[order]]
    x = x[:, views] if len(views) < feats.shape[1] else x
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


def balanced_batches(nonfault: np.ndarray, fault: np.ndarray, batch_size: int,
                     rng: np.random.Generator, target_nonfault: np.ndarray | None = None,
                     target_per_batch: int = 0):
    """One epoch = every non-fault clip once; faults cycled to keep 3:1.

    With target_per_batch > 0, that many of the non-fault slots in every batch
    are filled with target-domain non-fault clips (sampled with replacement).
    """
    n_f = int(round(batch_size * N_FAULT_PER_BATCH_FRAC))
    n_nf = batch_size - n_f
    k_t = target_per_batch if target_nonfault is not None and len(target_nonfault) else 0
    n_rest = n_nf - k_t
    nf = rng.permutation(nonfault)
    n_batches = len(nf) // n_rest
    need = n_batches * n_f
    f = np.concatenate([rng.permutation(fault) for _ in range(need // len(fault) + 1)])[:need]
    for b in range(n_batches):
        parts = [nf[b * n_rest:(b + 1) * n_rest], f[b * n_f:(b + 1) * n_f]]
        if k_t:
            parts.append(rng.choice(target_nonfault, size=k_t, replace=True))
        yield rng.permutation(np.concatenate(parts))


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def embed_rows(model, feats, rows, views, device, chunk=128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), chunk):
        x = read_batch(feats, rows[i:i + chunk], views, device)
        out.append(model.embed(x).float().cpu().numpy())
    return np.concatenate(out)


def knn_auc(bank: np.ndarray, query: np.ndarray, labels: np.ndarray) -> float:
    bank = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    query = query / np.linalg.norm(query, axis=1, keepdims=True)
    score = 1.0 - (query @ bank.T).max(1)
    return float(roc_auc_score(labels, score))


def val_auc(model, feats, table, views, device) -> tuple[float, dict]:
    bank_mask = (table.head_split == "train") & (table.kind == "normal")
    val_mask = table.head_split == "val"
    rows = table.index[bank_mask | val_mask].to_numpy()
    emb = dict(zip(rows, embed_rows(model, feats, table.loc[rows, "index"].to_numpy(),
                                    views, device)))
    per = {}
    for mac in sorted(table.machine.unique()):
        b = table.index[bank_mask & (table.machine == mac)]
        q = table.index[val_mask & (table.machine == mac)]
        per[mac] = knn_auc(np.stack([emb[i] for i in b]), np.stack([emb[i] for i in q]),
                           table.loc[q, "label"].to_numpy())
    return float(np.mean(list(per.values()))), per


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb_dir", type=Path, default=HERE.parent / "embeddings")
    ap.add_argument("--metadata", type=Path, default=PROJECT / "final data" / "metadata.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--views", type=int, default=7, choices=sorted(VIEW_SETS))
    ap.add_argument("--names", nargs="+", default=None,
                    help="pick views by name (overrides --views), e.g. --names wiener near_perc")
    ap.add_argument("--mode", default="448", choices=["448", "56", "7"])
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the pseudo-fault BCE")
    ap.add_argument("--cls", default="machine", choices=["machine", "machine_domain"],
                    help="CE classes: machine type (7) or machine x domain (14)")
    ap.add_argument("--target_per_batch", type=int, default=0,
                    help="non-fault slots per batch reserved for target-domain clips")
    ap.add_argument("--pool", default="all", choices=["all", "per_view"],
                    help="all: mean over all tokens; per_view: mean per view, then concat")
    ap.add_argument("--proj_dim", type=int, default=None, help="optional 768 -> d projection")
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_batches", type=int, default=None, help="cap per epoch (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    table = load_table(args.emb_dir, args.metadata)
    feats = np.load(args.emb_dir / "feats.npy", mmap_mode="r")
    view_names = args.names or VIEW_SETS[args.views]
    views = view_indices(args.emb_dir, view_names)
    machines = sorted(table.machine.unique())
    mac_id = {m: i for i, m in enumerate(machines)}
    is_target = (table.domain == "target").to_numpy()
    if args.cls == "machine_domain":
        class_of = table.machine.map(mac_id).to_numpy() * 2 + is_target
        classes = [f"{m}_{d}" for m in machines for d in ("source", "target")]
    else:
        class_of = table.machine.map(mac_id).to_numpy()
        classes = machines
    class_of = class_of.astype(np.int64)
    fault_of = (table.kind == "pseudo_fault").to_numpy().astype(np.int64)

    tr = (table.head_split == "train").to_numpy()
    nf_mask = tr & (table.kind != "pseudo_fault").to_numpy()
    nonfault = table.loc[nf_mask, "index"].to_numpy()
    fault = table.loc[tr & (table.kind == "pseudo_fault").to_numpy(), "index"].to_numpy()
    target_nonfault = table.loc[nf_mask & is_target, "index"].to_numpy()
    print(f"views {view_names} -> stored idx {views}, mode {args.mode}, "
          f"lam {args.lam}, cls {args.cls} ({len(classes)} classes), "
          f"target_per_batch {args.target_per_batch}, pool {args.pool}, device {device}")
    print(f"head-train: {len(nonfault)} non-fault ({len(target_nonfault)} target) + "
          f"{len(fault)} pseudo fault | val: {(table.head_split == 'val').sum()}")

    model = FusionHead(n_views=len(view_names), mode=args.mode, n_machines=len(classes),
                       n_heads=args.n_heads, dropout=args.dropout,
                       proj_dim=args.proj_dim, pool=args.pool).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()):,}, embedding dim {model.emb_dim}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(machines=machines, classes=classes, view_names=view_names)

    auc0, _ = val_auc(model, feats, table, views, device)
    print(f"epoch 0 (untrained) val AUC {auc0:.4f}")
    log = [{"epoch": 0, "loss": None, "ce": None, "bce": None, "val_auc": auc0, "sec": 0}]
    best_auc, best_epoch, bad = -1.0, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, sums, n = time.time(), np.zeros(3), 0
        batches = balanced_batches(nonfault, fault, args.batch_size, rng,
                                   target_nonfault, args.target_per_batch)
        for b, rows in enumerate(batches):
            if args.max_batches and b >= args.max_batches:
                break
            x = read_batch(feats, rows, views, device)
            machine = torch.from_numpy(class_of[rows]).to(device)
            fault_y = torch.from_numpy(fault_of[rows]).to(device)

            logits, fault_logit, _ = model(x)
            keep = fault_y == 0                           # CE only on non-fault clips
            loss, ce, bce = head_loss(logits[keep], fault_logit, machine[keep], fault_y,
                                      args.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += [loss.item(), ce.item(), bce.item()]
            n += 1
            print(f"\repoch {epoch} batch {n}  loss {sums[0] / n:.4f}", end="", flush=True)

        auc, per = val_auc(model, feats, table, views, device)
        sec = time.time() - t0
        loss_m, ce_m, bce_m = sums / max(n, 1)
        print(f"\repoch {epoch}: loss {loss_m:.4f} (CE {ce_m:.4f}, BCE {bce_m:.4f})  "
              f"val AUC {auc:.4f}  [{sec:.0f}s]  "
              + " ".join(f"{m}:{v:.3f}" for m, v in per.items()))
        log.append({"epoch": epoch, "loss": loss_m, "ce": ce_m, "bce": bce_m,
                    "val_auc": auc, "sec": round(sec, 1), **{f"auc_{m}": v for m, v in per.items()}})
        pd.DataFrame(log).to_csv(args.out / "log.csv", index=False)

        if auc > best_auc:
            best_auc, best_epoch, bad = auc, epoch, 0
            torch.save({"state_dict": model.state_dict(), "config": config,
                        "epoch": epoch, "val_auc": auc}, args.out / "model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs")
                break

    print(f"best epoch {best_epoch}, val AUC {best_auc:.4f}; embedding all clips ...")
    model.load_state_dict(torch.load(args.out / "model.pt", map_location=device)["state_dict"])
    emb = embed_rows(model, feats, table["index"].to_numpy(), views, device)
    np.save(args.out / "emb.npy", emb.astype(np.float32))
    shutil.copy(args.emb_dir / "files.csv", args.out / "files.csv")
    config.update(best_epoch=best_epoch, best_val_auc=best_auc, untrained_val_auc=auc0,
                  emb_shape=list(emb.shape))
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {args.out}/ (model.pt, emb.npy {emb.shape}, log.csv, config.json)")


if __name__ == "__main__":
    main()
