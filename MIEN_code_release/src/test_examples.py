#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a compact on-the-fly prediction test on a small example dataset.

The script reads a dataset.csv with file_name and label columns, builds each
graph directly from the PDB file, runs the trained model, writes the
per-sample table, and prints a summary table.  It does not run training or
input ablations.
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


def _resolve_pdb(path_value: str, pdb_dir: Path | None) -> Path:
    path = Path(path_value)
    if not path.is_absolute() and pdb_dir is not None:
        path = pdb_dir / path
    return path


def _format_summary_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _summary_row(name: str, value) -> dict:
    return {"Metric": name, "Value": _format_summary_value(value)}


def main():
    ap = argparse.ArgumentParser(
        description="Run a compact PDB-level prediction test and write tables."
    )
    ap.add_argument("--data-dir", default="examples/mini_test")
    ap.add_argument("--pdb-dir", default=None)
    ap.add_argument("--ckpt", default="checkpoints/best.ckpt")
    ap.add_argument("--out", default="examples/mini_test/test_predictions.csv")
    ap.add_argument(
        "--summary-out",
        default="examples/mini_test/test_summary.csv",
    )
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument(
        "--use-edge-attention",
        action="store_true",
        help="load a checkpoint trained with edge attention",
    )
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    pdb_dir = Path(args.pdb_dir) if args.pdb_dir else data_dir
    csv_path = data_dir / "dataset.csv"
    df = pd.read_csv(csv_path)

    if "file_name" in df.columns:
        pdb_column = "file_name"
    elif "complex_pdb" in df.columns:
        pdb_column = "complex_pdb"
    else:
        raise SystemExit("dataset.csv must contain file_name or complex_pdb")
    if "label" not in df.columns:
        raise SystemExit("dataset.csv must contain label")

    graphs = []
    table_rows = []
    for _, row in df.iterrows():
        pdb_path = _resolve_pdb(str(row[pdb_column]), pdb_dir)
        data = build_graph(pdb_path)
        if data is None:
            print(f"WARNING: could not build graph for {pdb_path}")
            continue
        data.y = torch.tensor([float(row["label"])], dtype=torch.float)
        data.sample_id = str(row.get("sample_id", pdb_path.stem))
        data.pdb_name = str(row[pdb_column])
        graphs.append(data)

    if not graphs:
        raise SystemExit("No valid example graphs")

    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = StructureOnlyEGNN(
        hidden_dim=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        use_edge_attention=args.use_edge_attention,
    ).to(device)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probs = torch.sigmoid(model(batch)).cpu().numpy()
            for sample_id, pdb_name, label, prob in zip(
                batch.sample_id,
                batch.pdb_name,
                batch.y.cpu().numpy(),
                probs,
            ):
                table_rows.append(
                    {
                        "PDB": pdb_name,
                        "Label": int(label),
                        "Score": float(prob),
                        "Prediction": int(prob >= args.threshold),
                    }
                )

    result = pd.DataFrame(table_rows)
    result.to_csv(args.out, index=False)

    y = result["Label"].to_numpy()
    p = result["Score"].to_numpy()
    pred = result["Prediction"].to_numpy()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    has_two_classes = len(np.unique(y)) > 1
    accuracy = float((pred == y).mean()) if len(y) else float("nan")
    auc = (
        float(metrics.roc_auc_score(y, p))
        if has_two_classes
        else float("nan")
    )
    aupr = (
        float(metrics.average_precision_score(y, p))
        if has_two_classes
        else float("nan")
    )
    summary = pd.DataFrame(
        [
            _summary_row("Samples", len(result)),
            _summary_row("Positive", n_pos),
            _summary_row("Negative", n_neg),
            _summary_row("Threshold", args.threshold),
            _summary_row("Accuracy", round(accuracy, 6)),
            _summary_row("AUC", round(auc, 6)),
            _summary_row("AUPR", round(aupr, 6)),
            _summary_row(
                "Mean score positive",
                round(float(p[y == 1].mean()), 6) if n_pos else float("nan"),
            ),
            _summary_row(
                "Mean score negative",
                round(float(p[y == 0].mean()), 6) if n_neg else float("nan"),
            ),
        ]
    )
    summary.to_csv(args.summary_out, index=False)

    print("\nPrediction table")
    print(result.to_string(index=False))
    print("\nSummary table")
    print(summary.to_string(index=False))
    print("\nSaved:", args.out)
    print("Saved:", args.summary_out)


if __name__ == "__main__":
    main()
