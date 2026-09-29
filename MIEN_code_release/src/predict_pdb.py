#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predict binding-like probability for one complex PDB.

Usage:
  python src/predict_pdb.py --pdb complex.pdb --ckpt model.ckpt
  python src/predict_pdb.py --receptor protein.pdb --ligand sugar.pdb \
      --ckpt model.ckpt
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from features import build_graph
from model import StructureOnlyEGNN, load_checkpoint


SOLVENT = {
    "HOH", "WAT", "GOL", "EDO", "ACT", "SO4", "PO4", "DMS", "FMT",
    "CIT", "TAR", "PEG", "URE", "MPD", "DMSO",
}


def _clean_lines(lines):
    out = []
    for line in lines:
        if line.startswith("HETATM"):
            resname = line[17:20].strip().upper()
            if resname in SOLVENT:
                continue
        out.append(line)
    return out


def _complex_path(pdb, receptor, ligand):
    if pdb is not None:
        lines = _clean_lines(Path(pdb).read_text(errors="ignore").splitlines())
        if not any(line.startswith("ATOM") for line in lines):
            raise SystemExit("Input PDB contains no ATOM records (protein not found).")
        if not any(line.startswith("HETATM") for line in lines):
            raise SystemExit(
                "Input PDB contains no HETATM records; sugar must use HETATM."
            )
        merged = lines + ["END"]
    else:
        if receptor is None or ligand is None:
            raise SystemExit(
                "Provide --pdb, or provide both --receptor and --ligand."
            )
        receptor_lines = _clean_lines(
            Path(receptor).read_text(errors="ignore").splitlines()
        )
        ligand_lines = _clean_lines(
            Path(ligand).read_text(errors="ignore").splitlines()
        )
        if not any(line.startswith("ATOM") for line in receptor_lines):
            raise SystemExit("Receptor PDB contains no ATOM records.")
        if not any(line.startswith("HETATM") for line in ligand_lines):
            raise SystemExit(
                "Ligand PDB contains no HETATM records; sugar must use HETATM."
            )
        merged = receptor_lines + ["TER"] + ligand_lines + ["END"]
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".pdb", delete=False, encoding="utf-8"
    )
    with tmp:
        tmp.write("\n".join(merged) + "\n")
    return Path(tmp.name), True


def main():
    ap = argparse.ArgumentParser(
        description="Score one protein-glycan complex PDB."
    )
    ap.add_argument("--pdb", help="complex PDB: protein ATOM + sugar HETATM")
    ap.add_argument("--receptor", help="protein PDB file")
    ap.add_argument("--ligand", help="sugar PDB file with HETATM records")
    ap.add_argument(
        "--ckpt",
        default="/media/huang/F盘/Desktop/Linux/out/balanced_contact_v2/best.ckpt",
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument(
        "--use-edge-attention", action="store_true",
        help="load model with edge attention layers",
    )
    args = ap.parse_args()

    path, is_tmp = _complex_path(args.pdb, args.receptor, args.ligand)
    source = args.pdb or f"{args.receptor} + {args.ligand}"
    data = build_graph(path)
    if data is None:
        if is_tmp:
            path.unlink(missing_ok=True)
        raise SystemExit(
            "Could not build a graph. Check that the PDB contains a protein "
            "(ATOM) and a sugar/ligand (HETATM) with valid coordinates."
        )

    loader = DataLoader([data], batch_size=args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructureOnlyEGNN(
        use_edge_attention=args.use_edge_attention
    ).to(device)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            prob = torch.sigmoid(logits).item()

    label = "positive (binding-like)" if prob >= args.threshold else "negative (non-binding-like)"
    print(f"PDB: {source}")
    print(f"probability: {prob:.6f}")
    print(f"prediction: {label} (threshold={args.threshold:.2f})")

    if is_tmp:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
