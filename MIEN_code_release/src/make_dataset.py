#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build glycan complex dataset records, splits and optional graph cache."""

from __future__ import annotations

import argparse
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from feature_schema import EDGE_DIM, N_LIGAND_FEATURES, N_PROTEIN_FEATURES
from features import build_graph


def _build_one(args):
    idx, file_name, pdb_dir, cache_dir = args
    out_file = Path(cache_dir) / f"{idx}.pt"
    if out_file.exists():
        try:
            old = torch.load(out_file, map_location="cpu", weights_only=False)
            dims_ok = (
                old.x_protein.size(1) == N_PROTEIN_FEATURES
                and old.x_ligand.size(1) == N_LIGAND_FEATURES
                and old.edge_attr.size(1) == EDGE_DIM
            )
        except Exception:
            dims_ok = False
        if dims_ok:
            return idx, True, ""
        out_file.unlink(missing_ok=True)
    try:
        data = build_graph(Path(pdb_dir) / file_name)
    except Exception as exc:
        return idx, False, f"{file_name}: {exc}"
    if data is None:
        return idx, False, file_name
    torch.save(data, out_file)
    return idx, True, ""


def _denovo_protein(file_name):
    match = re.search(r"_(\d+)n?\.pdb$", file_name)
    return "denovo_" + (match.group(1) if match else file_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpl", default="/media/huang/F盘/Desktop/Linux/CPL_PDBID.txt")
    ap.add_argument("--pdb-dir", default="/media/huang/F盘/Desktop/Linux/pdb")
    ap.add_argument("--out", default="/home/huang/桌面/project/data/pipeline")
    ap.add_argument("--cache", action="store_true", help="precompute graph cache")
    ap.add_argument("--cache-dir", default="/media/huang/F盘/Desktop/Linux/graph_cache")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir = Path(args.pdb_dir)

    df = pd.read_csv(args.cpl, sep="\t", dtype=str)
    df.columns = ["file_name", "pdb_id"]
    df["file_name"] = df["file_name"].astype(str).str.strip()
    df["pdb_id"] = df["pdb_id"].astype(str).str.strip()
    df["label"] = (~df["pdb_id"].str.lower().eq("de novo")).astype(int)
    df["exists"] = df["file_name"].apply(lambda f: (pdb_dir / f).exists())
    df = df[df["exists"]].copy()
    df["sugar"] = df["file_name"].str.split("_").str[0]
    balanced = df.groupby("sugar")["label"].transform(lambda s: s.nunique() > 1)
    df = df[balanced].copy()
    df = df.reset_index(drop=True)
    df["cache_idx"] = df.index
    df["protein"] = df.apply(
        lambda r: (
            r["pdb_id"].strip().upper()
            if r["pdb_id"].strip().lower() != "de novo"
            else _denovo_protein(r["file_name"])
        ),
        axis=1,
    )
    print(
        f"Balanced-sugar rows: {len(df)} "
        f"(positive={int((df['label']==1).sum())}, negative={int((df['label']==0).sum())}, "
        f"sugars={df['sugar'].nunique()})"
    )

    failed = []
    if args.cache:
        records = df.to_dict("records")
        cache_dir = Path(args.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tasks = [
            (i, rec["file_name"], str(pdb_dir), str(cache_dir))
            for i, rec in enumerate(records)
        ]
        step = max(1, len(tasks) // 100)
        failed = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _, ok, err in tqdm(
                pool.map(_build_one, tasks, chunksize=50),
                total=len(tasks),
                miniters=step,
            ):
                if not ok:
                    failed.append(err)
        print("Saved graph cache:", cache_dir)
    if failed:
        failed_names = [e.split(":")[0] for e in failed]
        df = df[~df["file_name"].isin(failed_names)].copy()
        print(f"Excluded {len(failed_names)} structures that could not build a graph:")
        for e in failed:
            print("  -", e)

    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df.to_csv(out_dir / "dataset.csv", index=False)

    rng = random.Random(args.seed)

    # random split by sample
    sample_ids = df["file_name"].tolist()
    rng.shuffle(sample_ids)
    n = len(sample_ids)
    random_split = {
        "train": sample_ids[: int(n * 0.8)],
        "val": sample_ids[int(n * 0.8): int(n * 0.9)],
        "test": sample_ids[int(n * 0.9):],
    }
    for name, ids in random_split.items():
        Path(out_dir / f"split_random_{name}.txt").write_text("\n".join(ids) + "\n")

    # split by protein group
    proteins = sorted(df["protein"].unique())
    rng.shuffle(proteins)
    n_p = len(proteins)
    protein_split = {
        "train": proteins[: int(n_p * 0.8)],
        "val": proteins[int(n_p * 0.8): int(n_p * 0.9)],
        "test": proteins[int(n_p * 0.9):],
    }
    for name, ids in protein_split.items():
        Path(out_dir / f"split_protein_{name}.txt").write_text("\n".join(ids) + "\n")

    print("Done. Output:", out_dir)


if __name__ == "__main__":
    main()
