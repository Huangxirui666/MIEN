"""Parallel candidate generation, graph caching, and deterministic PDB export."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from .geometry import generate_event_candidates, load_event_candidates, save_event_candidates
from .graph_schema import GRAPH_CACHE_VERSION
from .stratified import generate_stratified
from .topology import build_candidate_graph, load_event_topology


def _quiet_cpu() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    torch.set_num_threads(1)


def generate_one(job: tuple[dict[str, Any], str, int, int, int, bool, str]) -> dict[str, Any]:
    row, pose_dir, target, trials, seed, resume, sampling_mode = job
    _quiet_cpu()
    event_id = str(row["event_id"])
    out = Path(pose_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / f"{event_id}.npz"
    meta_path = out / f"{event_id}.json"
    if resume and npz.exists() and meta_path.exists():
        try:
            result = load_event_candidates(npz)
            return {"event_id": event_id, "status": "existing", "n_candidates": len(result["rows"]), "classes": result["meta"].get("class_counts", {})}
        except Exception:
            pass
    try:
        topology = load_event_topology(
            row["complex_path"],
            row["receptor_path"],
            row["glycan_path"],
            event_id,
        )
        if sampling_mode == "stratified":
            result = generate_stratified(topology, trials=trials, seed=seed)
        else:
            result = generate_event_candidates(
                topology,
                target=target,
                trials=trials,
                seed=seed,
                dedup_rmsd=0.50,
            )
        save_event_candidates(result, out)
        return {
            "event_id": event_id,
            "status": "generated",
            "n_candidates": len(result["rows"]),
            "classes": result["meta"].get("class_counts", {}),
            "trial_failures": result["meta"].get("trial_failures", {}),
            "sampling_mode": sampling_mode,
        }
    except Exception as exc:
        return {"event_id": event_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def generate_poses(
    prepared_csv: str | Path,
    pose_dir: str | Path,
    *,
    split: str | None = None,
    events: int | None = None,
    target: int = 16,
    trials: int = 384,
    seed: int = 42,
    workers: int = 12,
    resume: bool = True,
    sampling_mode: str = "diverse",
) -> list[dict[str, Any]]:
    frame = pd.read_csv(prepared_csv)
    if split:
        frame = frame[frame["split"].astype(str) == split]
    if events is not None:
        frame = frame.head(int(events))
    jobs = [
        (row, str(pose_dir), int(target), int(trials), int(seed), bool(resume), str(sampling_mode))
        for row in frame.to_dict("records")
    ]
    results: list[dict[str, Any]] = []
    workers = max(1, min(int(workers), len(jobs) or 1))
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(generate_one, job) for job in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Generate poses"):
            results.append(fut.result())
    results.sort(key=lambda r: r["event_id"])
    out = Path(pose_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "generation_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def cache_one(job: tuple[dict[str, Any], str, str, bool, str]) -> dict[str, Any]:
    row, pose_dir, graph_dir, resume, neighborhood = job
    _quiet_cpu()
    event_id = str(row["event_id"])
    out_path = Path(graph_dir) / f"{event_id}.pt"
    if resume and out_path.exists():
        try:
            cached = torch.load(out_path, map_location="cpu")
            if (
                int(cached.get("schema_version", -1)) == GRAPH_CACHE_VERSION
                and str(cached.get("graph_neighborhood", "minimal")) == neighborhood
            ):
                return {"event_id": event_id, "status": "existing", "graphs": -1}
        except Exception:
            pass
    pose_path = Path(pose_dir) / f"{event_id}.npz"
    try:
        payload = load_event_candidates(pose_path)
        topology = load_event_topology(row["complex_path"], row["receptor_path"], row["glycan_path"], event_id)
        graphs = []
        for idx, (coords, candidate) in enumerate(zip(payload["coords"], payload["rows"])):
            finite_values = {
                "carve_score": float(candidate["carve_score"]),
                "fnat": float(candidate["fnat"]),
                "ormsd": float(candidate["ormsd"]),
                "irmsd": float(candidate["irmsd"]),
                "contact_ratio": float(candidate["contact_ratio"]),
            }
            nonfinite = [name for name, value in finite_values.items() if not math.isfinite(value)]
            if nonfinite:
                raise ValueError(
                    f"Non-finite candidate targets for {event_id} candidate {idx}: {', '.join(nonfinite)}"
                )
            targets = {
                "carve_score": finite_values["carve_score"],
                "carve_level": str(candidate["carve_level"]),
                "carve_score_class": str(candidate["carve_score_class"]),
                "class_index": int(candidate["class_index"]),
                "fnat": finite_values["fnat"],
                "log1p_ormsd": float(math.log1p(finite_values["ormsd"])),
                "log1p_irmsd": float(math.log1p(finite_values["irmsd"])),
                "origin": str(candidate["origin"]),
                "contact_ratio": finite_values["contact_ratio"],
            }
            graph = build_candidate_graph(
                topology,
                coords,
                event_id=event_id,
                candidate_id=str(candidate["candidate_id"]),
                targets=targets,
                neighborhood=neighborhood,
            )
            graph.split = str(row["split"])
            graph.homology_cluster = str(row["homology_cluster"])
            graph.entry_id = str(row["entry_id"])
            graphs.append(graph)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        staging_path = out_path.with_suffix(".pt.partial")
        torch.save({
            "event_id": event_id,
            "schema_version": GRAPH_CACHE_VERSION,
            "graphs": graphs,
            "rows": payload["rows"],
            "meta": payload["meta"],
            "graph_neighborhood": neighborhood,
        }, staging_path)
        staging_path.replace(out_path)
        return {"event_id": event_id, "status": "cached", "graphs": len(graphs)}
    except Exception as exc:
        return {"event_id": event_id, "status": "failed", "graphs": 0, "error": f"{type(exc).__name__}: {exc}"}


def cache_graphs(
    prepared_csv: str | Path,
    pose_dir: str | Path,
    graph_dir: str | Path,
    *,
    split: str | None = None,
    events: int | None = None,
    workers: int = 12,
    resume: bool = True,
    neighborhood: str = "minimal",
) -> list[dict[str, Any]]:
    frame = pd.read_csv(prepared_csv)
    if split:
        frame = frame[frame["split"].astype(str) == split]
    if events is not None:
        frame = frame.head(int(events))
    jobs = [
        (row, str(pose_dir), str(graph_dir), bool(resume), str(neighborhood))
        for row in frame.to_dict("records")
    ]
    results: list[dict[str, Any]] = []
    workers = max(1, min(int(workers), len(jobs) or 1))
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(cache_one, job) for job in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Cache graphs"):
            results.append(fut.result())
    results.sort(key=lambda r: r["event_id"])
    out = Path(graph_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def export_pose_pdbs(prepared_csv: str | Path, pose_dir: str | Path, out_dir: str | Path, indices: tuple[int, ...] = (0,)) -> int:
    frame = pd.read_csv(prepared_csv)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for row in tqdm(frame.to_dict("records"), desc="Export PDB"):
        eid = str(row["event_id"])
        p = Path(pose_dir) / f"{eid}.npz"
        if not p.exists():
            continue
        payload = load_event_candidates(p)
        topology = load_event_topology(row["complex_path"], row["receptor_path"], row["glycan_path"], eid)
        for idx in indices:
            if idx >= len(payload["coords"]):
                continue
            (out / f"{eid}__{idx:02d}.pdb").write_text(topology.export_complex(payload["coords"][idx]))
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate poses and cache MIEN interface graphs")
    sub = ap.add_subparsers(dest="command", required=True)

    gp = sub.add_parser("generate")
    gp.add_argument("--prepared-csv", required=True)
    gp.add_argument("--pose-dir", required=True)
    gp.add_argument("--split", default=None)
    gp.add_argument("--events", type=int, default=None)
    gp.add_argument("--target", type=int, default=16)
    gp.add_argument("--trials", type=int, default=384)
    gp.add_argument("--seed", type=int, default=42)
    gp.add_argument("--workers", type=int, default=12)
    gp.add_argument(
        "--sampling-mode",
        choices=["diverse", "stratified"],
        default="diverse",
        help="Diverse sampling for test pools or stratified sampling for training pools.",
    )
    gp.add_argument("--no-resume", action="store_true")

    cp = sub.add_parser("graphs")
    cp.add_argument("--prepared-csv", required=True)
    cp.add_argument("--pose-dir", required=True)
    cp.add_argument("--graph-dir", required=True)
    cp.add_argument("--split", default=None)
    cp.add_argument("--events", type=int, default=None)
    cp.add_argument("--workers", type=int, default=12)
    cp.add_argument("--graph-mode", choices=["minimal", "expanded", "full"], default="minimal")
    cp.add_argument("--no-resume", action="store_true")

    ep = sub.add_parser("export")
    ep.add_argument("--prepared-csv", required=True)
    ep.add_argument("--pose-dir", required=True)
    ep.add_argument("--out-dir", required=True)
    ep.add_argument("--indices", nargs="+", type=int, default=[0])

    args = ap.parse_args(argv)
    if args.command == "generate":
        results = generate_poses(
            args.prepared_csv, args.pose_dir, split=args.split, events=args.events,
            target=args.target, trials=args.trials, seed=args.seed, workers=args.workers,
            resume=not args.no_resume, sampling_mode=args.sampling_mode,
        )
        failed = [r for r in results if r["status"] == "failed"]
        counts = [r.get("n_candidates", 0) for r in results if r["status"] != "failed"]
        print(json.dumps({
            "events": len(results), "failed": len(failed),
            "sampling_mode": args.sampling_mode,
            "candidates": int(sum(counts)),
            "mean_candidates_per_event": float(sum(counts) / max(1, len(counts))),
        }, ensure_ascii=False, indent=2))
        return int(bool(failed))
    if args.command == "graphs":
        results = cache_graphs(
            args.prepared_csv, args.pose_dir, args.graph_dir, split=args.split,
            events=args.events, workers=args.workers, resume=not args.no_resume,
            neighborhood=args.graph_mode,
        )
        failed = [r for r in results if r["status"] == "failed"]
        print(json.dumps({
            "events": len(results), "failed": len(failed), "graph_mode": args.graph_mode,
        }, ensure_ascii=False, indent=2))
        return int(bool(failed))
    written = export_pose_pdbs(args.prepared_csv, args.pose_dir, args.out_dir, tuple(args.indices))
    print(json.dumps({"written": written}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
