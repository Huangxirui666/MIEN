#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the structure-only EGNN binding classifier."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn import metrics
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from dataset import MIENDataset
from feature_schema import EDGE_DIM, N_LIGAND_FEATURES, N_PROTEIN_FEATURES
from model import StructureOnlyEGNN, load_checkpoint
from result_log import log_metrics, new_run_id


def load_records(csv_path: Path, split_file: Path, split: str):
    df = pd.read_csv(csv_path)
    ids = set(Path(split_file).read_text().splitlines())
    if split == "protein":
        df = df[df["protein"].isin(ids)].reset_index(drop=True)
    else:
        df = df[df["file_name"].isin(ids)].reset_index(drop=True)
    return df.to_dict("records")


def evaluate(model, loader, device):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            ys.append(batch.y.cpu().numpy())
            preds.append(torch.sigmoid(logits).cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(preds)
    acc = float(((p > 0.5).astype(int) == y.astype(int)).mean())
    auc = metrics.roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    aupr = metrics.average_precision_score(y, p)
    mcc = (
        metrics.matthews_corrcoef(y, (p > 0.5).astype(int))
        if len(np.unique(y)) > 1
        else float("nan")
    )
    return acc, auc, aupr, mcc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/huang/桌面/project/data/pipeline")
    ap.add_argument("--pdb-dir", default="/media/huang/F盘/Desktop/Linux/pdb")
    ap.add_argument("--split", default="random", choices=["random", "protein"])
    ap.add_argument("--out-dir", default="/home/huang/桌面/project/out/model")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument(
        "--use-edge-attention", action="store_true",
        help="enable interaction edge attention",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument(
        "--resume", default=None,
        help="continue training from this checkpoint",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-epoch history is written incrementally: the terminal log scrolls
    # away and figures need the full curve, not just the best epoch.  An
    # earlier history from a different run in the same directory is kept
    # (renamed) rather than silently overwritten.
    history_path = out_dir / "history.csv"
    if history_path.exists():
        history_path.replace(out_dir / "history.prev.csv")
    history_columns = [
        "epoch", "lr", "loss",
        "train_acc", "train_auc", "train_aupr", "train_mcc",
        "val_acc", "val_auc", "val_aupr", "val_mcc",
        "is_best", "epoch_seconds", "elapsed_seconds",
    ]
    history_file = history_path.open("w", newline="")
    history_writer = csv.DictWriter(history_file, fieldnames=history_columns)
    history_writer.writeheader()
    history_file.flush()

    train_records = load_records(
        data_dir / "dataset.csv", data_dir / f"split_{args.split}_train.txt", args.split
    )
    val_records = load_records(
        data_dir / "dataset.csv", data_dir / f"split_{args.split}_val.txt", args.split
    )
    print(f"train={len(train_records)} val={len(val_records)}")

    cache = (
        Path(args.cache_dir)
        if args.cache_dir
        else (data_dir / "graphs" if args.use_cache else None)
    )
    train_ds = MIENDataset(train_records, args.pdb_dir, cache)
    val_ds = MIENDataset(val_records, args.pdb_dir, cache)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructureOnlyEGNN(
        hidden_dim=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        use_edge_attention=args.use_edge_attention,
    ).to(device)
    if args.resume:
        load_checkpoint(model, args.resume, map_location=device)
        print("Resumed from:", args.resume)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_mcc = -1.0
    best_state = None
    best_epoch = 0
    best_metrics = {}
    patience = 0
    run_start = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
            batch = batch.to(device)
            logits = model(batch)
            loss = F.binary_cross_entropy_with_logits(logits, batch.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        train_acc, train_auc, train_aupr, train_mcc = evaluate(
            model, train_loader, device
        )
        val_acc, val_auc, val_aupr, val_mcc = evaluate(
            model, val_loader, device
        )
        torch.cuda.empty_cache()
        tqdm.write(
            f"epoch {epoch:03d} loss={np.mean(losses):.4f} "
            f"train_acc={train_acc:.4f} train_auc={train_auc:.4f} "
            f"train_aupr={train_aupr:.4f} train_mcc={train_mcc:.4f} "
            f"val_acc={val_acc:.4f} val_auc={val_auc:.4f} "
            f"val_aupr={val_aupr:.4f} val_mcc={val_mcc:.4f}"
        )
        improved = val_mcc > best_mcc
        if improved:
            best_mcc = val_mcc
            best_epoch = epoch
            best_metrics = {
                "val_acc": val_acc,
                "val_auc": val_auc,
                "val_aupr": val_aupr,
                "val_mcc": val_mcc,
                "train_mcc": train_mcc,
                "loss": float(np.mean(losses)),
            }
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        history_writer.writerow({
            "epoch": epoch,
            "lr": args.lr,
            "loss": float(np.mean(losses)),
            "train_acc": train_acc,
            "train_auc": train_auc,
            "train_aupr": train_aupr,
            "train_mcc": train_mcc,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "val_aupr": val_aupr,
            "val_mcc": val_mcc,
            "is_best": int(improved),
            "epoch_seconds": round(time.time() - epoch_start, 3),
            "elapsed_seconds": round(time.time() - run_start, 3),
        })
        history_file.flush()

        if patience >= args.patience:
            print("Early stopping")
            break

    epochs_ran = epoch
    total_seconds = round(time.time() - run_start, 3)
    history_file.close()

    if best_state is None:
        best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
    torch.save(best_state, out_dir / "best.ckpt")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "best_val_mcc": best_mcc,
                "best_epoch": best_epoch,
                "epochs_ran": epochs_ran,
                "total_seconds": total_seconds,
                "history": "history.csv",
            },
            f,
            indent=2,
        )
    # Keep a record of what this checkpoint was trained on; without it the
    # holdout that a checkpoint used has to be guessed from the file path.
    run_info = {
        "data_dir": str(data_dir.resolve()),
        "cache_dir": str(cache.resolve()) if cache is not None else None,
        "pdb_dir": str(Path(args.pdb_dir).resolve()),
        "split": args.split,
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
        "use_edge_attention": bool(args.use_edge_attention),
        "resume": args.resume,
        "seed": args.seed,
        "best_val_mcc": best_mcc,
        "best_epoch": best_epoch,
        "epochs_ran": epochs_ran,
        "total_seconds": total_seconds,
        "history": "history.csv",
    }
    dataset_csv = data_dir / "dataset.csv"
    if dataset_csv.exists():
        run_info["dataset_rows"] = int(
            sum(1 for _ in dataset_csv.open(errors="ignore")) - 1
        )
    excluded = data_dir / "excluded_proteins.txt"
    if excluded.exists():
        run_info["excluded_proteins"] = len(excluded.read_text().split())
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)
    log_metrics(
        {
            **best_metrics,
            "best_val_mcc": best_mcc,
            "best_epoch": best_epoch,
            "epochs_ran": epochs_ran,
            "total_seconds": total_seconds,
            "train_rows": len(train_records),
            "val_rows": len(val_records),
            "protein_node_dim": N_PROTEIN_FEATURES,
            "ligand_node_dim": N_LIGAND_FEATURES,
            "edge_dim": EDGE_DIM,
        },
        stage="train",
        subject=out_dir.name,
        run_id=new_run_id("train"),
        ckpt=str((out_dir / "best.ckpt").resolve()),
        data_dir=str(data_dir.resolve()),
        cache_dir=str(cache.resolve()) if cache is not None else None,
        split=args.split,
        dataset_rows=run_info.get("dataset_rows"),
        config={
            "layers": args.layers,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "use_edge_attention": bool(args.use_edge_attention),
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "patience": args.patience,
            "seed": args.seed,
            "resume": args.resume,
        },
        note=f"best epoch of {epochs_ran} (history.csv in the run directory)",
    )
    print("Saved:", out_dir / "best.ckpt")


if __name__ == "__main__":
    main()
