#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predict binding probability on an external complex dataset.

The external CSV must contain at least:
  sample_id, complex_pdb
and optionally:
  label  (0/1)

The complex PDB must follow the same convention as training:
  protein atoms as ATOM, sugar/ligand atoms as HETATM (non-metal).

Usage:
  python src/predict_external.py \
    --csv external.csv \
    --ckpt out/model_noid/best.ckpt \
    --out external_predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn import metrics
from torch_geometric.loader import DataLoader

from features import build_graph
from model import StructureOnlyEGNN, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--pdb-dir", default=None,
                    help="prefix for relative complex_pdb paths")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="external_predictions.csv")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument(
        "--use-edge-attention", action="store_true",
        help="load model with edge attention layers",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype=str)
    required = {"sample_id", "complex_pdb"}
    if not required.issubset(df.columns):
        raise SystemExit(f"CSV must contain columns: {required}")
    has_label = "label" in df.columns

    records = []
    graphs = []
    for _, row in df.iterrows():
        path = Path(row["complex_pdb"])
        if not path.is_absolute() and args.pdb_dir:
            path = Path(args.pdb_dir) / path
        data = build_graph(path)
        if data is None:
            print(f"WARNING: could not build graph for {row['sample_id']}")
            continue
        if has_label:
            data.y = torch.tensor([float(row["label"])], dtype=torch.float)
        rec = {"sample_id": row["sample_id"], "complex_pdb": str(path)}
        if has_label:
            rec["label"] = float(row["label"])
        data.sample_id = row["sample_id"]
        records.append(rec)
        graphs.append(data)

    if not graphs:
        raise SystemExit("No valid complex graphs")

    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructureOnlyEGNN(
        hidden_dim=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        use_edge_attention=args.use_edge_attention,
    ).to(device)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.eval()

    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    prob = np.concatenate(probs)

    out_df = pd.DataFrame(records)
    out_df["probability"] = prob
    out_df["prediction"] = (prob >= 0.5).astype(int)
    if has_label:
        out_df["label"] = out_df["label"].astype(float)
    out_df.to_csv(args.out, index=False)
    print("Saved predictions:", args.out)

    if has_label:
        y = out_df["label"].values.astype(int)
        p = out_df["probability"].values
        acc = float(((p > 0.5).astype(int) == y).mean())
        auc = metrics.roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
        aupr = metrics.average_precision_score(y, p)
        print(f"External acc={acc:.4f} auc={auc:.4f} aupr={aupr:.4f} n={len(y)}")


if __name__ == "__main__":
    main()
