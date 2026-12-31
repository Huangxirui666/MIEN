"""Build collision-screened ranking pools and their graph/pocket caches."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from .geometry import load_event_candidates, save_event_candidates
from .local_decoys import augment_local_decoys
from .ranking_data import cache_graph_and_pocket, filter_and_repair_pool
from .runtime import configure_single_threaded_linear_algebra
from .stratified import generate_stratified
from .topology import load_event_topology


def _build_event(job: dict[str, Any]) -> dict[str, Any]:
    configure_single_threaded_linear_algebra()
    row = job["row"]
    event_id = str(row["event_id"])
    full_receptor = row.get("full_receptor_path")
    if not isinstance(full_receptor, str) or not full_receptor or full_receptor == "nan":
        full_receptor = None
    topology = load_event_topology(
        row["complex_path"],
        row["receptor_path"],
        row["glycan_path"],
        event_id,
        full_receptor_path=full_receptor,
    )
    if job["validation_from_generator"]:
        if row["split"] != "val" or (row["source"] == "PLINDER" and topology.full_receptor_coords is None):
            raise ValueError(f"Unexpected validation-generator input: {event_id}")
        generated = generate_stratified(topology, seed=int(job["seed"]))
        base = augment_local_decoys(topology, generated, seed=int(job["seed"]))
    else:
        base = load_event_candidates(Path(job["base_dir"]) / f"{event_id}.npz")

    try:
        result = filter_and_repair_pool(
            topology,
            base,
            seed=int(job["seed"]),
            relax_all=bool(job["relax_all"]),
            hard_floor=float(job["hard_floor"]),
            preferred_floor=float(job["preferred_floor"]),
        )
    except ValueError as exc:
        if "Too few valid candidates" not in str(exc):
            raise
        return {
            "event_id": event_id,
            "split": row["split"],
            "source": row["source"],
            "glycan_residue_count": int(row["glycan_residue_count"]),
            "n_candidates": 1,
            "reference_count": 1,
            "accepted": 0,
            "repaired": 0,
            "rejected": 0,
            "low_carve": 0,
            "high_carve": 0,
            "status": "skipped",
        }

    output_dir = Path(job["out_dir"])
    save_event_candidates(result, output_dir / "poses")
    cache_graph_and_pocket(
        topology,
        result,
        row,
        output_dir / "graphs",
        output_dir / "pockets",
    )
    counts = result["meta"]["ranking_filter"]["counts"]
    return {
        "event_id": event_id,
        "split": row["split"],
        "source": row["source"],
        "glycan_residue_count": int(row["glycan_residue_count"]),
        "n_candidates": int(result["meta"]["n_candidates"]),
        "reference_count": int(counts.get("reference", 0)),
        "accepted": int(counts.get("accepted", 0)),
        "repaired": int(sum(bool(item.get("geometry_repaired")) for item in result["rows"])),
        "rejected": int(sum(value for key, value in counts.items() if key.startswith("rejected"))),
        "low_carve": int(sum(float(item["carve_score"]) < 0.2 for item in result["rows"])),
        "high_carve": int(sum(float(item["carve_score"]) >= 0.8174 for item in result["rows"])),
        "status": "ok",
    }


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-csv", type=Path, required=True)
    parser.add_argument("--train-pose-dir", type=Path, required=True)
    parser.add_argument("--val-pose-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relax-all", action="store_true")
    parser.add_argument(
        "--validation-from-generator",
        action="store_true",
        help="Rebuild the validation cache with the stratified generator and local decoys.",
    )
    parser.add_argument("--hard-floor", type=float, default=0.75)
    parser.add_argument("--preferred-floor", type=float, default=0.82)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    frame = pd.read_csv(args.prepared_csv)
    if args.validation_from_generator:
        if args.splits != ["val"] or not args.relax_all:
            raise SystemExit("--validation-from-generator requires --splits val and --relax-all")
        for key in ("entry_id", "homology_cluster"):
            if frame[key].isna().any() or frame.groupby(key)["split"].nunique().max() != 1:
                raise ValueError(f"Invalid or overlapping partitions detected for {key}")
    frame = frame[frame["split"].astype(str).isin(args.splits)].copy()
    if frame.empty:
        raise RuntimeError("No events matched the requested splits")

    output_dir = args.out_dir.resolve()
    for name in ("poses", "graphs", "pockets"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "row": row,
            "validation_from_generator": args.validation_from_generator,
            "base_dir": str(
                args.train_pose_dir if row["split"] == "train" else args.val_pose_dir
            ),
            "out_dir": str(output_dir),
            "seed": args.seed,
            "relax_all": args.relax_all,
            "hard_floor": args.hard_floor,
            "preferred_floor": args.preferred_floor,
        }
        for row in frame.to_dict("records")
    ]

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {pool.submit(_build_event, job): job["row"]["event_id"] for job in jobs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Ranking data", mininterval=3):
            event_id = str(futures[future])
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"event_id": event_id, "error": f"{type(exc).__name__}: {exc}"})
    if failures:
        (output_dir / "errors.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise RuntimeError(f"{len(failures)} ranking-data failures; first: {failures[0]}")

    usable = sorted((item for item in results if item["status"] == "ok"), key=lambda item: item["event_id"])
    if len(usable) < 2:
        raise RuntimeError("Too few usable ranking events were produced")
    manifest = frame.set_index("event_id").loc[[item["event_id"] for item in usable]].reset_index()
    manifest.to_csv(output_dir / "events.csv", index=False)
    summary = pd.DataFrame(results).sort_values(["split", "event_id"])
    summary.to_csv(output_dir / "build_summary.csv", index=False)
    config = {
        "events": int(len(summary)),
        "usable_events": int(len(usable)),
        "skipped_events": int(len(summary) - len(usable)),
        "by_split": summary.groupby("split").size().to_dict(),
        "candidates": int(summary.loc[summary["status"] == "ok", "n_candidates"].sum()),
        "repaired": int(summary["repaired"].sum()),
        "rejected": int(summary["rejected"].sum()),
        "low_carve": int(summary["low_carve"].sum()),
        "high_carve": int(summary["high_carve"].sum()),
        "min_candidates": int(summary["n_candidates"].min()),
        "max_candidates": int(summary["n_candidates"].max()),
        "protocol": {
            "seed": args.seed,
            "relax_all": bool(args.relax_all),
            "hard_vdw_floor": args.hard_floor,
            "preferred_vdw_floor": args.preferred_floor,
            "validation_from_generator": bool(args.validation_from_generator),
            "graph_neighborhood": "expanded",
        },
    }
    (output_dir / "build_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
