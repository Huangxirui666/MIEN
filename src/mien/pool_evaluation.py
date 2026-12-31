#!/usr/bin/env python3
"""Score docking candidate pools with MIEN and compare same-pool baselines.

The command consumes pools written by :mod:`mien.docking`
(``<root>/<engine>/poses/<event>.npz``), builds the expanded interface graph
for every candidate, and evaluates MIEN, the docking score, interface-filtered
controls, rank fusion, and oracle ceilings on identical candidate sets.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

from .checkpoint import load_checkpoint
from .contact_geometry import ContactGeometry
from .evaluation import (
    SCORE_TIE_ATOL,
    add_full_cohort_metrics,
    summarize_predictions,
)
from .inference import score_graphs, tie_break_identifier
from .pocket import build_pocket
from .runtime import resolve_device
from .topology import build_candidate_graph, load_event_topology, minimal_interface_graph


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-csv", required=True)
    parser.add_argument("--docking-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH checkpoint")
    parser.add_argument("--engines", nargs="+", default=["vina", "vinacarb"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--graph-mode", choices=["expanded"], default="expanded")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fusion-weight", type=float, default=0.8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Parallel event workers (0 = automatic, up to 8; 1 = serial).",
    )
    return parser.parse_args()


def _parse_model_specs(specs: list[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected SEED=PATH checkpoint, got {spec!r}")
        seed, path = spec.split("=", 1)
        seed = seed.strip()
        if not seed or seed in seen:
            raise ValueError(f"Duplicate or empty seed in checkpoint list: {seed!r}")
        seen.add(seed)
        parsed.append((seed, path))
    return parsed


def _load_models(specs: list[str], device: torch.device) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for seed, path in _parse_model_specs(specs):
        model, metadata = load_checkpoint(None, path, map_location=device)
        model = model.to(device)
        model.eval()
        models[seed] = {"model": model, "path": str(Path(path).resolve()), "metadata": metadata}
    return models


_WORKER_STATE: dict[str, Any] = {}


def _init_scoring_worker(
    model_specs: list[str],
    device_name: str,
    docking_root: str,
    engines: tuple[str, ...],
    graph_mode: str,
    batch_size: int,
) -> None:
    """Load models once per process; each worker owns its CUDA context."""
    torch.set_num_threads(1)
    device = torch.device(device_name)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        models=_load_models(model_specs, device),
        device=device,
        docking_root=Path(docking_root),
        engines=tuple(engines),
        graph_mode=graph_mode,
        batch_size=int(batch_size),
    )


def _score_event_task(task: tuple[str, str, str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    event_id, complex_path, receptor_path, glycan_path = task
    state = _WORKER_STATE
    topology = load_event_topology(complex_path, receptor_path, glycan_path, event_id)
    records: list[dict[str, Any]] = []
    counts: list[dict[str, Any]] = []
    for engine in state["engines"]:
        npz_path = state["docking_root"] / engine / "poses" / f"{event_id}.npz"
        if not npz_path.exists():
            counts.append({
                "event_id": event_id,
                "engine": engine,
                "n_candidates": 0,
                "n_valid": 0,
                "n_interface_constructible": 0,
                "n_graph_scored": 0,
                "n_graph_failed": 0,
                "n_rejected": 0,
                "missing_pool": 1,
                "graph_errors": "",
            })
            continue
        event_records, event_counts = _score_event_engine(
            event_id=event_id,
            engine=engine,
            topology=topology,
            npz_path=npz_path,
            models=state["models"],
            device=state["device"],
            graph_mode=state["graph_mode"],
            batch_size=state["batch_size"],
        )
        records.extend(event_records)
        counts.append({**event_counts, "missing_pool": 0})
    return records, counts


def _rank_values(
    values: np.ndarray,
    candidate_ids: list[str],
    event_id: str,
    *,
    higher_is_better: bool,
) -> np.ndarray:
    """Return deterministic ordinal ranks (1 = best)."""
    n = len(values)
    sign = -1.0 if higher_is_better else 1.0
    order = sorted(
        range(n),
        key=lambda i: (sign * float(values[i]), tie_break_identifier(event_id, candidate_ids[i])),
    )
    ranks = np.empty(n, dtype=np.float64)
    for rank, idx in enumerate(order, start=1):
        ranks[idx] = float(rank)
    return ranks


def _method_records(
    base_rows: list[dict[str, Any]],
    *,
    score_key: str,
    restrict_interface: bool,
    engine_key: str = "engine_full",
    seed: str,
    engine: str,
) -> list[dict[str, Any]]:
    rows = [
        row for row in base_rows
        if (not restrict_interface) or int(row.get("semantic_contacts", 0)) > 0
    ]
    out: list[dict[str, Any]] = []
    for row in rows:
        copied = dict(row)
        copied["method"] = engine_key
        copied["engine"] = engine
        copied["seed"] = seed
        copied["predicted_quality"] = float(row[score_key])
        out.append(copied)
    return out


def _fusion_records(
    base_rows: list[dict[str, Any]],
    *,
    seed: str,
    engine: str,
    mien_weight: float,
    restrict_interface: bool,
    label: str,
) -> list[dict[str, Any]]:
    rows = [
        row for row in base_rows
        if (not restrict_interface) or int(row.get("semantic_contacts", 0)) > 0
    ]
    if not rows:
        return []
    engine_scores = np.asarray([-float(row["docking_score"]) for row in rows], dtype=np.float64)
    mien_scores = np.asarray([float(row["mien_quality"]) for row in rows], dtype=np.float64)
    cids = [str(row["candidate_id"]) for row in rows]
    event_id = str(rows[0]["event_id"])
    engine_rank = _rank_values(engine_scores, cids, event_id, higher_is_better=True)
    mien_rank = _rank_values(mien_scores, cids, event_id, higher_is_better=True)
    combined = (1.0 - float(mien_weight)) * engine_rank + float(mien_weight) * mien_rank
    out: list[dict[str, Any]] = []
    for row, rank in zip(rows, combined):
        copied = dict(row)
        copied["method"] = label
        copied["engine"] = engine
        copied["seed"] = seed
        copied["predicted_quality"] = -float(rank)
        copied["combined_rank"] = float(rank)
        out.append(copied)
    return out


def _cluster_bootstrap(
    frame: pd.DataFrame,
    *,
    value_col: str,
    cluster_col: str,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    clean = frame[[cluster_col, value_col]].copy()
    clean[value_col] = pd.to_numeric(clean[value_col], errors="coerce")
    clean = clean.dropna()
    if clean.empty:
        return {"events": 0, "clusters": 0, "mean": None, "ci_low": None, "ci_high": None, "p_two_sided": None}
    grouped = clean.groupby(cluster_col)[value_col].agg(["sum", "count"]).sort_index()
    sums = grouped["sum"].to_numpy(dtype=np.float64)
    counts = grouped["count"].to_numpy(dtype=np.float64)
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(int(reps), len(sums)))
    samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    if point >= 0:
        p_two = 2.0 * min(float(np.mean(samples <= 0.0)), float(np.mean(samples >= 0.0)))
    else:
        p_two = 2.0 * min(float(np.mean(samples >= 0.0)), float(np.mean(samples <= 0.0)))
    return {
        "events": int(counts.sum()),
        "clusters": int(len(sums)),
        "mean": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_two_sided": min(1.0, float(p_two)),
    }


def _paired_analysis(
    per_event: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    engine: str,
    seed: str,
    reps: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = metadata[["event_id", "homology_cluster", "glycan_key", "glycan_residue_count"]].copy()
    meta["event_id"] = meta["event_id"].astype(str)
    frame = per_event.copy()
    frame["event_id"] = frame["event_id"].astype(str)
    frame = frame.merge(meta, on="event_id", how="left", validate="many_to_one")
    baseline = frame[frame["method"] == "engine_full"].set_index("event_id")
    if baseline.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    metrics = [
        ("top1_heavy_atom_rmsd", "continuous"),
        ("top1_heavy_atom_rmsd_le_1A", "binary"),
        ("top1_heavy_atom_rmsd_le_2A", "binary"),
        ("top1_heavy_atom_rmsd_le_4A", "binary"),
        ("top1_carve_ge_0p8174", "binary"),
    ]
    for method, group in frame.groupby("method", sort=True):
        if method == "engine_full":
            continue
        current = group.set_index("event_id")
        common = sorted(set(current.index) & set(baseline.index))
        if not common:
            continue
        for metric, kind in metrics:
            if metric not in current.columns or metric not in baseline.columns:
                continue
            a = pd.to_numeric(current.loc[common, metric], errors="coerce")
            b = pd.to_numeric(baseline.loc[common, metric], errors="coerce")
            valid = a.notna() & b.notna()
            common_valid = [eid for eid, ok in zip(common, valid.tolist()) if ok]
            if not common_valid:
                continue
            a = a.loc[common_valid].astype(float)
            b = b.loc[common_valid].astype(float)
            delta = a - b
            work = pd.DataFrame({
                "event_id": common_valid,
                "delta": delta.to_numpy(),
                "homology_cluster": current.loc[common_valid, "homology_cluster"].astype(str).to_numpy(),
            })
            boot = _cluster_bootstrap(
                work,
                value_col="delta",
                cluster_col="homology_cluster",
                reps=reps,
                seed=bootstrap_seed,
            )
            row = {
                "engine": engine,
                "seed": seed,
                "method": method,
                "metric": metric,
                "kind": kind,
                "events": len(common_valid),
                "method_mean": float(a.mean()),
                "engine_mean": float(b.mean()),
                "mean_delta": float(delta.mean()),
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "p_two_sided": boot["p_two_sided"],
                "clusters": boot["clusters"],
            }
            if kind == "binary":
                ma = a.astype(bool)
                mb = b.astype(bool)
                row.update({
                    "gain_0_to_1": int((~mb & ma).sum()),
                    "loss_1_to_0": int((mb & ~ma).sum()),
                    "same_success": int((mb & ma).sum()),
                    "same_fail": int((~mb & ~ma).sum()),
                })
            else:
                row.update({
                    "cases_improved": int((delta < -1e-9).sum()),
                    "cases_worse": int((delta > 1e-9).sum()),
                    "cases_tied": int((delta.abs() <= 1e-9).sum()),
                })
            rows.append(row)
            cluster_rows.append({
                "engine": engine,
                "seed": seed,
                "method": method,
                "metric": metric,
                "kind": kind,
                "cluster": "all",
                **boot,
            })
    return pd.DataFrame(rows), pd.DataFrame(cluster_rows)


def _score_event_engine(
    *,
    event_id: str,
    engine: str,
    topology: Any,
    npz_path: Path,
    models: dict[str, Any],
    device: torch.device,
    graph_mode: str,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = np.load(npz_path, allow_pickle=False)
    coords = np.asarray(payload["coords"], dtype=np.float32)
    rows = json.loads(str(payload["rows"]))
    if len(rows) != len(coords):
        raise RuntimeError(f"{event_id}/{engine}: rows={len(rows)} coords={len(coords)}")

    geometry = ContactGeometry(topology) if any(m['model'].use_contact_geometry for m in models.values()) else None
    pocket = None
    if any(m['model'].pocket is not None for m in models.values()):
        if graph_mode != 'expanded' or any(r.get('origin') == 'reference' for r in rows):
            raise ValueError('Expected expanded docking pool without experimental reference')
        pocket = build_pocket(topology.protein_atoms, coords)
    graphs = []
    graph_errors: list[str] = []
    for idx, row in enumerate(rows):
        try:
            graph = build_candidate_graph(
                topology,
                coords[idx],
                event_id=event_id,
                candidate_id=str(row["candidate_id"]),
                neighborhood=graph_mode,
            )
            graphs.append(geometry.attach(graph) if geometry is not None else graph)
        except Exception as exc:  # keep the run moving and report rejected candidates
            graph_errors.append(f"{row.get('candidate_id')}: {type(exc).__name__}: {exc}")
            graphs.append(None)

    valid_graphs = [g for g in graphs if g is not None]
    minimal_graphs = None
    score_maps: dict[str, list[float | None]] = {}
    for seed, model_info in models.items():
        inputs = valid_graphs
        protocol = model_info['metadata'].get('protocol') or {}
        if protocol.get('graph_neighborhood') == 'minimal':
            if minimal_graphs is None:
                minimal_graphs = [minimal_interface_graph(g) for g in valid_graphs]
            inputs = minimal_graphs
        scored = score_graphs(model_info["model"], inputs, device=device, batch_size=batch_size, pocket=pocket)
        it = iter(scored)
        per_candidate: list[float | None] = []
        for graph in graphs:
            per_candidate.append(next(it) if graph is not None else None)
        score_maps[seed] = per_candidate

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        rec: dict[str, Any] = {
            "event_id": event_id,
            "engine": engine,
            "candidate_id": str(row["candidate_id"]),
            "candidate_index": int(row["candidate_index"]),
            "origin": str(row.get("origin", engine)),
            "rank_by_engine": int(row.get("rank_by_engine", idx + 1)),
            "docking_score": float(row["docking_score"]),
            "valid": int(row.get("valid", 0)),
            "semantic_contacts": int(row.get("semantic_contacts", 0)),
            "protein_atoms": int(row.get("protein_atoms", 0)),
            "min_receptor_vdw_ratio": float(row.get("min_receptor_vdw_ratio", float("nan"))),
            "target_quality": float(row["carve_score"]),
            "target_fnat": float(row["fnat"]),
            "target_ormsd": float(row["ormsd"]),
            "target_irmsd": float(row["irmsd"]),
            "target_heavy_atom_rmsd": float(row["heavy_atom_rmsd"]),
            "neg_target_heavy_atom_rmsd": -float(row["heavy_atom_rmsd"]),
            "target_class": int(row.get("class_index", 0)),
            "graph_scored": int(graphs[idx] is not None),
        }
        for seed, scores in score_maps.items():
            score = scores[idx]
            rec[f"mien_{seed}_quality"] = float("nan") if score is None else float(score)
        records.append(rec)

    counts = {
        "event_id": event_id,
        "engine": engine,
        "n_candidates": len(rows),
        "n_valid": int(sum(int(r.get("valid", 0)) for r in rows)),
        "n_interface_constructible": int(sum(int(r.get("semantic_contacts", 0)) > 0 for r in rows)),
        "n_graph_scored": int(sum(g is not None for g in graphs)),
        "n_graph_failed": int(len(graph_errors)),
        "n_rejected": int(sum(g is None for g in graphs)),
        "graph_errors": " | ".join(graph_errors),
    }
    return records, counts


def _evaluate_seed_engine(
    frame: pd.DataFrame,
    *,
    seed: str,
    engine: str,
    expected_events: int,
    out_dir: Path,
    fusion_weight: float,
    tie_atol: float,
) -> dict[str, Any]:
    frame = frame.copy()
    frame["mien_quality"] = frame[f"mien_{seed}_quality"]
    frame["engine_score"] = -pd.to_numeric(frame["docking_score"], errors="coerce")
    full_rows = frame.to_dict("records")
    scored = frame[
        (frame["graph_scored"].astype(int) == 1)
        & np.isfinite(pd.to_numeric(frame["mien_quality"], errors="coerce"))
    ].copy()
    scored_rows = scored.to_dict("records")
    methods: list[list[dict[str, Any]]] = []
    methods.append(_method_records(full_rows, score_key="engine_score", restrict_interface=False, engine_key="engine_full", seed=seed, engine=engine))
    methods.append(_method_records(full_rows, score_key="engine_score", restrict_interface=True, engine_key="interface_filter_only", seed=seed, engine=engine))
    methods.append(_method_records(scored_rows, score_key="mien_quality", restrict_interface=False, engine_key="mien_full", seed=seed, engine=engine))
    methods.append(_method_records(scored_rows, score_key="mien_quality", restrict_interface=True, engine_key="mien_scoreable", seed=seed, engine=engine))
    methods.append(_fusion_records(scored_rows, seed=seed, engine=engine, mien_weight=fusion_weight, restrict_interface=True, label=f"fusion_mien{fusion_weight:g}_scoreable"))
    methods.append(_fusion_records(scored_rows, seed=seed, engine=engine, mien_weight=0.5, restrict_interface=True, label="fusion_equal_scoreable"))
    methods.append(_method_records(full_rows, score_key="semantic_contacts", restrict_interface=False, engine_key="contact_count_rule", seed=seed, engine=engine))
    methods.append(_method_records(full_rows, score_key="min_receptor_vdw_ratio", restrict_interface=False, engine_key="vdw_clearance_rule", seed=seed, engine=engine))
    # Oracle ceilings: best target CARVE score and lowest target heavy-atom RMSD.
    oracle_full = _method_records(full_rows, score_key="target_quality", restrict_interface=False, engine_key="oracle_carve_full", seed=seed, engine=engine)
    oracle_subset = _method_records(full_rows, score_key="target_quality", restrict_interface=True, engine_key="oracle_carve_scoreable", seed=seed, engine=engine)
    oracle_rmsd_full = _method_records(full_rows, score_key="neg_target_heavy_atom_rmsd", restrict_interface=False, engine_key="oracle_rmsd_full", seed=seed, engine=engine)
    oracle_rmsd_subset = _method_records(full_rows, score_key="neg_target_heavy_atom_rmsd", restrict_interface=True, engine_key="oracle_rmsd_scoreable", seed=seed, engine=engine)
    methods.extend([oracle_full, oracle_subset, oracle_rmsd_full, oracle_rmsd_subset])

    per_event_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    for records in methods:
        if not records:
            continue
        method = records[0]["method"]
        summary = summarize_predictions(records, tie_atol=tie_atol)
        per_event = summary.pop("_per_event", [])
        add_full_cohort_metrics(summary, expected_events)
        metric_rows.append({"engine": engine, "seed": seed, "method": method, **{k: v for k, v in summary.items() if not isinstance(v, (dict, list))}})
        per_event_frames.append(pd.DataFrame(per_event).assign(engine=engine, seed=seed, method=method))

    per_event_all = pd.concat(per_event_frames, ignore_index=True) if per_event_frames else pd.DataFrame()
    metrics_df = pd.DataFrame(metric_rows)
    eval_dir = out_dir / "evaluation" / f"{engine}_{seed}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(eval_dir / "method_metrics.csv", index=False)
    per_event_all.to_csv(eval_dir / "per_event_by_method.csv", index=False)
    (eval_dir / "summary.json").write_text(json.dumps({
        "engine": engine,
        "seed": seed,
        "events_expected": expected_events,
        "metric_definitions": {
            "top1_heavy_atom_rmsd": "unmasked RMSD over all glycan heavy atoms, in Angstrom",
            "interface_filter_only": "engine score restricted to poses with at least one semantic contact",
            "mien_scoreable": "MIEN restricted to poses with at least one semantic contact",
        "fusion": "rank fusion: combined_rank=(1-w)*engine_rank + w*mien_rank; lower is better",
            "oracle_carve": "candidate with the highest target CARVE score in the same pool",
            "oracle_rmsd": "candidate with the lowest target heavy-atom RMSD in the same pool",
        },
        "methods": metrics_df.to_dict("records"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"per_event": per_event_all, "metrics": metrics_df}


def main() -> int:
    args = _parse_args()
    parsed_models = _parse_model_specs(args.ckpt)
    model_meta = {seed: {"path": str(Path(path).resolve())} for seed, path in parsed_models}
    prepared = pd.read_csv(args.prepared_csv, low_memory=False)
    prepared["event_id"] = prepared["event_id"].astype(str)
    test = prepared[prepared["split"].astype(str) == args.split].copy()
    test["event_id"] = test["event_id"].astype(str)
    test_ids = set(test["event_id"])
    meta = test[["event_id", "homology_cluster", "glycan_key", "glycan_residue_count", "multi_chain"]].copy()
    meta["homology_cluster"] = meta["homology_cluster"].astype(str)
    meta["glycan_key"] = meta["glycan_key"].astype(str)

    device = resolve_device(args.device)
    requested_workers = args.workers
    if requested_workers <= 0:
        workers = min(8, os.cpu_count() or 1)
    else:
        workers = max(1, min(int(requested_workers), os.cpu_count() or 1))
    workers = min(workers, len(test_ids))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    event_rows = test.set_index("event_id").to_dict("index")
    sorted_ids = sorted(test_ids)

    if workers > 1:
        tasks = [
            (event_id, event_rows[event_id]["complex_path"], event_rows[event_id]["receptor_path"],
             event_rows[event_id]["glycan_path"])
            for event_id in sorted_ids
        ]
        # Spawn avoids sharing a CUDA context created in the parent process.
        with mp.get_context("spawn").Pool(
            processes=workers,
            initializer=_init_scoring_worker,
            initargs=(args.ckpt, str(device), str(Path(args.docking_root).resolve()),
                      tuple(args.engines), args.graph_mode, args.batch_size),
        ) as pool:
            results = pool.imap(_score_event_task, tasks, chunksize=1)
            for records, counts in tqdm(results, total=len(tasks), desc=f"Events ({workers} workers)"):
                all_records.extend(records)
                count_rows.extend(counts)
    else:
        models = _load_models(args.ckpt, device)
        for event_id in tqdm(sorted_ids, desc="Events"):
            row = event_rows[event_id]
            topology = load_event_topology(
                row["complex_path"],
                row["receptor_path"],
                row["glycan_path"],
                event_id,
            )
            for engine in args.engines:
                npz_path = Path(args.docking_root) / engine / "poses" / f"{event_id}.npz"
                if not npz_path.exists():
                    count_rows.append({
                        "event_id": event_id,
                        "engine": engine,
                        "n_candidates": 0,
                        "n_valid": 0,
                        "n_interface_constructible": 0,
                        "n_graph_scored": 0,
                        "n_graph_failed": 0,
                        "n_rejected": 0,
                        "missing_pool": 1,
                        "graph_errors": "",
                    })
                    continue
                records, counts = _score_event_engine(
                    event_id=event_id,
                    engine=engine,
                    topology=topology,
                    npz_path=npz_path,
                    models=models,
                    device=device,
                    graph_mode=args.graph_mode,
                    batch_size=args.batch_size,
                )
                all_records.extend(records)
                count_rows.append({**counts, "missing_pool": 0})

    candidates = pd.DataFrame(all_records)
    counts = pd.DataFrame(count_rows)
    ensemble_cols = [f"mien_{seed}_quality" for seed in model_meta]
    for column in ensemble_cols:
        if column not in candidates.columns:
            candidates[column] = pd.Series(dtype=np.float64)
    if "engine" not in candidates.columns:
        candidates["engine"] = pd.Series(dtype=str)
    if "docking_score" not in candidates.columns:
        candidates["docking_score"] = pd.Series(dtype=np.float64)
    if len(model_meta) > 1:
        candidates["mien_ensemble_quality"] = (
            candidates[ensemble_cols]
            .apply(pd.to_numeric, errors="coerce")
            .mean(axis=1)
        )
    candidates.to_csv(out_dir / "candidate_predictions.csv", index=False)
    counts.to_csv(out_dir / "scoring_counts_by_event.csv", index=False)

    count_summary = []
    for engine in args.engines:
        sub = counts[counts["engine"] == engine]
        expected = len(test_ids)
        present = int((sub.get("missing_pool", 0) == 0).sum())
        count_summary.append({
            "engine": engine,
            "events_expected": expected,
            "events_with_pool": present,
            "events_missing_pool": int((sub.get("missing_pool", 0) == 1).sum()),
            "n_candidates": int(sub["n_candidates"].sum()),
            "n_valid": int(sub["n_valid"].sum()),
            "n_interface_constructible": int(sub["n_interface_constructible"].sum()),
            "n_graph_scored": int(sub["n_graph_scored"].sum()),
            "n_graph_failed": int(sub["n_graph_failed"].sum()),
            "n_rejected": int(sub["n_rejected"].sum()),
        })
    pd.DataFrame(count_summary).to_csv(out_dir / "scoring_counts_summary.csv", index=False)

    eval_results: dict[str, Any] = {}
    paired_frames: list[pd.DataFrame] = []
    bootstrap_frames: list[pd.DataFrame] = []
    evaluation_seeds = list(model_meta.keys())
    if len(model_meta) > 1:
        evaluation_seeds.append("ensemble")
    for seed in evaluation_seeds:
        for engine in args.engines:
            sub = candidates[candidates["engine"] == engine].copy()
            if sub.empty:
                continue
            result = _evaluate_seed_engine(
                sub,
                seed=seed,
                engine=engine,
                expected_events=len(test_ids),
                out_dir=out_dir,
                fusion_weight=float(args.fusion_weight),
                tie_atol=SCORE_TIE_ATOL,
            )
            eval_results[f"{engine}_{seed}"] = result["metrics"].to_dict("records")
            paired, boot = _paired_analysis(
                result["per_event"],
                meta,
                engine=engine,
                seed=seed,
                reps=int(args.bootstrap),
                bootstrap_seed=int(args.seed),
            )
            if not paired.empty:
                paired_frames.append(paired)
            if not boot.empty:
                bootstrap_frames.append(boot)

    if paired_frames:
        pd.concat(paired_frames, ignore_index=True).to_csv(out_dir / "paired_vs_engine.csv", index=False)
    if bootstrap_frames:
        pd.concat(bootstrap_frames, ignore_index=True).to_csv(out_dir / "cluster_bootstrap_paired.csv", index=False)

    (out_dir / "run_metadata.json").write_text(json.dumps({
        "prepared_csv": str(Path(args.prepared_csv).resolve()),
        "docking_root": str(Path(args.docking_root).resolve()),
        "engines": args.engines,
        "split": args.split,
        "events": len(test_ids),
        "graph_mode": args.graph_mode,
        "fusion_weight": float(args.fusion_weight),
        "models": {seed: info["path"] for seed, info in model_meta.items()},
        "ensemble_seeds": list(model_meta.keys()) if len(model_meta) > 1 else [],
        "ensemble_score": "unweighted mean of candidate-level predicted quality across checkpoints" if len(model_meta) > 1 else None,
        "device": str(device),
        "bootstrap_reps": int(args.bootstrap),
        "workers": int(workers),
    }, ensure_ascii=False, indent=2))

    print(json.dumps({
        "events": len(test_ids),
        "candidates": len(candidates),
        "counts": count_summary,
        "output": str(out_dir.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
