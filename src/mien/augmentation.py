"""Augment collision-screened candidate pools with local geometric decoys."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from .geometry import load_event_candidates, save_event_candidates
from .local_decoys import augment_local_decoys, validate_local_decoys
from .runtime import configure_single_threaded_linear_algebra
from .topology import load_event_topology


def _sha256_json(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _full_receptor_path(row: dict[str, Any]) -> str | None:
    if str(row.get("source", "")).upper() != "PLINDER":
        return None
    value = row.get("full_receptor_path")
    if not isinstance(value, str) or not value or value == "nan":
        return None
    return value


def _process_event(job: dict[str, Any]) -> dict[str, Any]:
    configure_single_threaded_linear_algebra()
    row = job["row"]
    event_id = str(row["event_id"])
    source_dir = Path(job["base_pose_dir"])
    output_dir = Path(job["out_dir"])
    base = load_event_candidates(source_dir / f"{event_id}.npz")
    topology = load_event_topology(
        row["complex_path"],
        row["receptor_path"],
        row["glycan_path"],
        event_id,
        full_receptor_path=_full_receptor_path(row),
    )
    parent_signature = base.get("meta", {}).get("signature")
    if (
        base.get("meta", {}).get("event_id") != event_id
        or not base.get("rows")
        or base["rows"][0].get("origin") != "reference"
        or len(base["coords"]) != len(base["rows"])
        or len(base["rows"]) != len(base.get("extras", []))
        or not np.isfinite(base["coords"]).all()
    ):
        raise ValueError(f"Invalid parent candidate pool: {event_id}")

    target = output_dir / "poses" / f"{event_id}.npz"
    result = None
    if job["resume"] and target.exists() and target.with_suffix(".json").exists():
        try:
            cached = load_event_candidates(target)
            if cached.get("meta", {}).get("config_signature") == job["config_signature"]:
                validate_local_decoys(
                    topology,
                    base,
                    cached,
                    parent_signature=parent_signature,
                    seed=int(job["seed"]),
                )
                result = cached
        except (OSError, ValueError, KeyError, IndexError, EOFError):
            result = None

    status = "existing" if result is not None else "generated"
    if result is None:
        started = time.monotonic()
        result = augment_local_decoys(
            topology,
            base,
            seed=int(job["seed"]),
            trials=int(job["trials"]),
        )
        validate_local_decoys(
            topology,
            base,
            result,
            parent_signature=parent_signature,
            seed=int(job["seed"]),
        )
        result["meta"]["config_signature"] = job["config_signature"]
        result["meta"]["generation_seconds"] = round(time.monotonic() - started, 3)
        save_event_candidates(result, output_dir / "poses")

    added_indices = [index for index, item in enumerate(result["rows"]) if item.get("local_added")]
    extras = [result["extras"][index] for index in added_indices]
    return {
        "event_id": event_id,
        "split": str(row["split"]),
        "source": str(row.get("source", "")),
        "glycan_residue_count": int(row["glycan_residue_count"]),
        "status": status,
        "parent_candidates": int(result["meta"]["parent_count"]),
        "added": len(added_indices),
        "added_carve_le_0p1": int(sum(item["quality"]["carve_score"] <= 0.1 for item in extras)),
        "added_carve_0p1_to_0p2": int(sum(item["quality"]["carve_score"] > 0.1 for item in extras)),
        "added_min_receptor_vdw_ratio": (
            float(min(item["validity"]["min_receptor_vdw_ratio"] for item in extras))
            if extras
            else float("nan")
        ),
        "parent_low_carve": int(sum(item["carve_score"] <= 0.2 for item in base["rows"][1:])),
        "attempted": int(result["meta"]["local_attempted"]),
    }


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-csv", type=Path, required=True)
    parser.add_argument("--base-pose-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    if args.workers < 1 or args.trials < 1:
        raise SystemExit("--workers and --trials must be positive")
    frame = pd.read_csv(args.prepared_csv)
    required = {"event_id", "entry_id", "homology_cluster", "split", "source", "glycan_residue_count"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Prepared manifest is missing columns: {', '.join(missing)}")
    if (
        not frame["event_id"].is_unique
        or frame[["event_id", "entry_id", "homology_cluster", "split"]].isna().any().any()
        or frame.groupby("entry_id")["split"].nunique().max() > 1
        or frame.groupby("homology_cluster")["split"].nunique().max() > 1
    ):
        raise ValueError("Prepared manifest contains invalid or overlapping partitions")
    selected = frame[frame["split"].astype(str).isin(args.splits)].copy()
    if selected.empty:
        raise RuntimeError("No events matched --splits")

    output_dir = args.out_dir.resolve()
    (output_dir / "poses").mkdir(parents=True, exist_ok=True)
    config = {
        "seed": int(args.seed),
        "trials": int(args.trials),
        "splits": sorted(set(args.splits)),
        "local_vdw_target": [0.875, 0.945],
        "min_separation_angstrom": 0.5,
        "contact_fraction": 0.6,
        "candidate_cap_per_event": [2, 2],
    }
    config_signature = _sha256_json(config)
    config_path = output_dir / "augmentation_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("Output directory contains an incompatible augmentation configuration")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    jobs = [
        {
            "row": row,
            "base_pose_dir": str(args.base_pose_dir.resolve()),
            "out_dir": str(output_dir),
            "seed": int(args.seed),
            "trials": int(args.trials),
            "resume": not args.no_resume,
            "config_signature": config_signature,
        }
        for row in selected.to_dict("records")
    ]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {pool.submit(_process_event, job): job["row"]["event_id"] for job in jobs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Local decoys"):
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"event_id": str(futures[future]), "error": f"{type(exc).__name__}: {exc}"})
    (output_dir / "errors.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError(f"{len(failures)} events failed; first: {failures[0]}")

    summary_frame = pd.DataFrame(results).sort_values("event_id")
    summary_frame.to_csv(output_dir / "per_event.csv", index=False)
    summary = {
        "events": len(summary_frame),
        "parent_candidates": int(summary_frame["parent_candidates"].sum()),
        "added_candidates": int(summary_frame["added"].sum()),
        "added_events": int((summary_frame["added"] > 0).sum()),
        "added_carve_le_0p1": int(summary_frame["added_carve_le_0p1"].sum()),
        "added_carve_0p1_to_0p2": int(summary_frame["added_carve_0p1_to_0p2"].sum()),
        "config_signature": config_signature,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
