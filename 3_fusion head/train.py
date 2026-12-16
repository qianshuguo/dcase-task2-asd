"""Train the fusion head on the frozen SSLAM features (embeddings/feats.npy).

Training data = head_split "train" in metadata.csv (normal + room events + pseudo faults),
val = head_split "val" (normal + held-out pseudo faults). DCASE test clips are not used here.

loss = CE(class) on non-fault clips + lam * BCE(pseudo fault) on all clips
Each batch is 3:1 non-fault : pseudo fault. After every epoch we compute a kNN AUC on val
(bank = head-train normals of the machine) and keep the best epoch.

At the end emb.npy is written for every clip, in the row order of files.csv, so
score.py / quick_test.py can score the test clips.

    python "3_fusion head/train.py" --lam 0 --pool per_view --lr 1e-5 --out runs/v7_448_lam0_pv_lr1e-5
    python "3_fusion head/train.py" --names wiener near_perc --lam 0 --pool per_view --lr 1e-5 \
        --out runs/wp_448_lam0_pv_lr1e-5
"""

import argparse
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
sys.path.insert(0, str(HERE))
from fusion_head import FusionHead, head_loss  # noqa: E402

FAULT_FRAC = 0.25   # 3:1


def load_table(emb_dir, metadata):
    files = pd.read_csv(emb_dir / "files.csv")
    m = files.merge(pd.read_csv(metadata), on="file", how="left", validate="one_to_one")
    if m["machine"].isna().any():
        raise SystemExit("some files in files.csv are missing from metadata.csv")
    return m.sort_values("index").reset_index(drop=True)


def read_batch(feats, rows, views, device):
    # memmap reads are much faster in sorted order
    order = np.argsort(rows)
    x = np.empty((len(rows),) + feats.shape[1:], dtype=feats.dtype)
    x[order] = feats[rows[order]]
    return torch.from_numpy(np.ascontiguousarray(x[:, views])).to(device)


def make_batches(nonfault, fault, batch_size, rng, target_nonfault=None, n_target=0):
    """One epoch = every non-fault clip once. Pseudo faults are reused to keep the 3:1 ratio.
    n_target > 0: that many slots per batch always get a target-domain clip (with replacement),
    because only ~1% of the normal clips are target."""
    n_f = round(batch_size * FAULT_FRAC)
    n_rest = batch_size - n_f - n_target
    nf = rng.permutation(nonfault)
    n_batches = len(nf) // n_rest
    need = n_batches * n_f
    f = np.concatenate([rng.permutation(fault) for _ in range(need // len(fault) + 1)])[:need]
    for b in range(n_batches):
        parts = [nf[b * n_rest:(b + 1) * n_rest], f[b * n_f:(b + 1) * n_f]]
        if n_target:
            parts.append(rng.choice(target_nonfault, size=n_target))
        yield rng.permutation(np.concatenate(parts))


@torch.no_grad()
def embed_rows(model, feats, rows, views, device, chunk=128):
    model.eval()
    out = [model.embed(read_batch(feats, rows[i:i + chunk], views, device)).cpu().numpy()
           for i in range(0, len(rows), chunk)]
    return np.concatenate(out)


def knn_auc(bank, query, labels):
    bank = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    query = query / np.linalg.norm(query, axis=1, keepdims=True)
    return roc_auc_score(labels, 1 - (query @ bank.T).max(1))


def val_auc(model, feats, table, views, device):
    bank_mask = (table.head_split == "train") & (table.kind == "normal")
    val_mask = table.head_split == "val"
    rows = table.index[bank_mask | val_mask].to_numpy()
    emb = dict(zip(rows, embed_rows(model, feats, table.loc[rows, "index"].to_numpy(), views, device)))
    per = {}
    for mac in sorted(table.machine.unique()):
        b = table.index[bank_mask & (table.machine == mac)]
        q = table.index[val_mask & (table.machine == mac)]
        per[mac] = knn_auc(np.stack([emb[i] for i in b]), np.stack([emb[i] for i in q]),
                           table.loc[q, "label"].to_numpy())
    return float(np.mean(list(per.values()))), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", type=Path, default=HERE.parent / "embeddings")
    ap.add_argument("--metadata", type=Path, default=HERE.parent.parent / "final data" / "metadata.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names", nargs="+", default=None, help="views to use (default: all 7)")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the pseudo-fault BCE")
    ap.add_argument("--cls", default="machine", choices=["machine", "machine_domain"],
                    help="CE classes: machine type (7) or machine x domain (14)")
    ap.add_argument("--target_per_batch", type=int, default=0)
    ap.add_argument("--pool", default="all", choices=["all", "per_view"])
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--head_layers", type=int, default=2, choices=[1, 2],
                    help="classifier / fault heads: 1 = one linear layer, 2 = MLP with a hidden layer")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_batches", type=int, default=None, help="for a quick test run")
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
    stored = json.loads((args.emb_dir / "meta.json").read_text())["views"]
    view_names = args.names or stored
    if set(view_names) - set(stored):
        raise SystemExit(f"unknown views {set(view_names) - set(stored)}, stored: {stored}")
    views = [stored.index(v) for v in view_names]

    machines = sorted(table.machine.unique())
    mac_id = table.machine.map({m: i for i, m in enumerate(machines)}).to_numpy()
    is_target = (table.domain == "target").to_numpy()
    if args.cls == "machine_domain":
        class_of = mac_id * 2 + is_target
        classes = [f"{m}_{d}" for m in machines for d in ("source", "target")]
    else:
        class_of = mac_id
        classes = machines
    class_of = class_of.astype(np.int64)
    fault_of = (table.kind == "pseudo_fault").to_numpy().astype(np.int64)

    tr = (table.head_split == "train").to_numpy()
    nf_mask = tr & (fault_of == 0)
    nonfault = table.loc[nf_mask, "index"].to_numpy()
    fault = table.loc[tr & (fault_of == 1), "index"].to_numpy()
    target_nonfault = table.loc[nf_mask & is_target, "index"].to_numpy()
    print(f"views {view_names}, lam {args.lam}, cls {args.cls}, pool {args.pool}, lr {args.lr}, device {device}")
    print(f"train: {len(nonfault)} non-fault ({len(target_nonfault)} target) + {len(fault)} pseudo fault")

    model = FusionHead(n_views=len(views), n_classes=len(classes), n_heads=args.n_heads,
                       dropout=args.dropout, pool=args.pool, head_layers=args.head_layers).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()):,}, embedding dim {model.emb_dim}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(machines=machines, classes=classes, view_names=view_names)

    auc0, _ = val_auc(model, feats, table, views, device)
    print(f"epoch 0 (untrained) val AUC {auc0:.4f}")
    log = [{"epoch": 0, "val_auc": auc0}]
    best_auc, best_epoch, bad = -1.0, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, sums, n = time.time(), np.zeros(3), 0
        for b, rows in enumerate(make_batches(nonfault, fault, args.batch_size, rng,
                                              target_nonfault, args.target_per_batch)):
            if args.max_batches and b >= args.max_batches:
                break
            x = read_batch(feats, rows, views, device)
            cls = torch.from_numpy(class_of[rows]).to(device)
            fault_y = torch.from_numpy(fault_of[rows]).to(device)
            logits, fault_logit, _ = model(x)
            keep = fault_y == 0          # no class label for pseudo faults
            loss, ce, bce = head_loss(logits[keep], fault_logit, cls[keep], fault_y, args.lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += [loss.item(), ce.item(), bce.item()]
            n += 1
            print(f"\repoch {epoch} batch {n}  loss {sums[0] / n:.4f}", end="", flush=True)

        auc, per = val_auc(model, feats, table, views, device)
        loss_m, ce_m, bce_m = sums / max(n, 1)
        sec = time.time() - t0
        print(f"\repoch {epoch}: loss {loss_m:.4f} (CE {ce_m:.4f}, BCE {bce_m:.4f})  val AUC {auc:.4f}  "
              f"[{sec:.0f}s]  " + " ".join(f"{m}:{v:.3f}" for m, v in per.items()))
        log.append({"epoch": epoch, "loss": loss_m, "ce": ce_m, "bce": bce_m, "val_auc": auc,
                    "sec": round(sec, 1), **{f"auc_{m}": v for m, v in per.items()}})
        pd.DataFrame(log).to_csv(args.out / "log.csv", index=False)

        if auc > best_auc:
            best_auc, best_epoch, bad = auc, epoch, 0
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch},
                       args.out / "model.pt")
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
    config.update(best_epoch=best_epoch, best_val_auc=best_auc, untrained_val_auc=auc0)
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {args.out}/  emb.npy {emb.shape}")


if __name__ == "__main__":
    main()
