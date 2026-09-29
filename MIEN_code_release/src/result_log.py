"""Append-only registry for every training run and every downstream test.

The plots and tables in the manuscript are assembled from this registry, so
each record carries the context needed to reproduce it: which checkpoint,
which dataset, which split, and a fingerprint of the code that produced it.

Layout (``results_root`` defaults to ``$EZSPEC_RESULTS_ROOT`` or
``/media/huang/F盘/Desktop/Linux/out/results``):

    <root>/<stage>.csv     one long table per stage, easy to eyeball
    <root>/all_results.csv the same rows, all stages concatenated

Every row is long-format -- ``subject``/``metric``/``value`` -- because the
stages report different quantities.  ``tools/collect_results.py`` pivots the
registry into the wide tables used for figures.

Usage:
    from result_log import log_metrics

    log_metrics(
        {"auc": 0.93, "mcc": 0.71},
        stage="evaluate", subject="baseline",
        ckpt=args.ckpt, data_dir=data_dir, split=args.split,
        dataset_rows=len(records),
    )
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = os.environ.get(
    "EZSPEC_RESULTS_ROOT",
    "/media/huang/F盘/Desktop/Linux/out/results",
)

# Column order of every table.  ``config`` holds a compact JSON string so a
# stage can carry its own extra context without widening the schema.
COLUMNS = [
    "timestamp",
    "run_id",
    "stage",
    "subject",
    "metric",
    "value",
    "ckpt",
    "data_dir",
    "cache_dir",
    "split",
    "dataset_rows",
    "code_version",
    "config",
    "notes",
]

_CODE_VERSION: str | None = None


def results_root(root: str | Path | None = None) -> Path:
    path = Path(root) if root is not None else Path(DEFAULT_ROOT)
    path.mkdir(parents=True, exist_ok=True)
    return path


def code_version() -> str:
    """Short hash of the model/feature code that produced a result.

    Caches are invalidated by feature-dimension changes, but two revisions can
    share a dimension while changing chemistry, so every record stores this
    fingerprint and the manuscript can state which code revision it used.
    """
    global _CODE_VERSION
    if _CODE_VERSION is not None:
        return _CODE_VERSION
    digest = hashlib.md5()
    files: list[Path] = []
    for folder in ("src", "tools"):
        files.extend(sorted((PROJECT_ROOT / folder).glob("*.py")))
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    _CODE_VERSION = digest.hexdigest()[:12]
    return _CODE_VERSION


def dataset_rows(csv_path: str | Path | None) -> int | None:
    if csv_path is None:
        return None
    path = Path(csv_path)
    if not path.exists():
        return None
    try:
        with path.open(errors="ignore") as handle:
            return max(0, sum(1 for _ in handle) - 1)
    except OSError:
        return None


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    """Rewrite ``path`` with the union of existing and new columns."""
    existing: list[dict] = []
    columns: list[str] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", errors="ignore") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            existing = list(reader)
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    # Keep the canonical column order regardless of the order in which a call
    # site happened to pass its context.
    columns = [c for c in COLUMNS if c in columns] + [
        c for c in columns if c not in COLUMNS
    ]
    for row in rows:
        for key in columns:
            row.setdefault(key, "")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in existing:
            writer.writerow({key: row.get(key, "") for key in columns})
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def log_table(
    rows: Iterable[Mapping],
    stage: str,
    run_id: str | None = None,
    root: str | Path | None = None,
    note: str | None = None,
    **context,
) -> Path:
    """Append long-format rows to ``<root>/<stage>.csv`` and the master table.

    Each row needs ``metric`` and ``value``; ``subject`` (which ablation,
    sugar, case, ...) is optional but almost always wanted.  Keyword context
    (``ckpt``, ``data_dir``, ``split``, ``dataset_rows``, ``config``, ...) is
    applied to every row and can be overridden per row.
    """
    try:
        root_path = results_root(root)
    except OSError as exc:
        print(
            f"WARNING: result registry unavailable ({exc}); "
            "continuing without logging",
            file=sys.stderr,
        )
        return Path(root or DEFAULT_ROOT) / f"{stage}.csv"
    run_id = run_id or os.environ.get("EZSPEC_RUN_ID") or new_run_id(stage)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    version = code_version()
    prepared = []
    for row in rows:
        record = {key: context[key] for key in context if key in COLUMNS}
        record.update({k: v for k, v in row.items() if k in COLUMNS})
        record["timestamp"] = record.get("timestamp") or stamp
        record["run_id"] = record.get("run_id") or run_id
        record["stage"] = record.get("stage") or stage
        record["subject"] = record.get("subject", "")
        record["code_version"] = record.get("code_version") or version
        if note is not None and not record.get("notes"):
            record["notes"] = note
        if "config" in record and not isinstance(record["config"], str):
            record["config"] = json.dumps(record["config"], sort_keys=True)
        prepared.append(record)

    if not prepared:
        return root_path / f"{stage}.csv"
    try:
        _write_csv(root_path / f"{stage}.csv", prepared)
        _write_csv(root_path / "all_results.csv", prepared)
    except OSError as exc:
        # Recording must never take the experiment down; a read-only or full
        # disk is worth a warning, not a lost evaluation run.
        print(
            f"WARNING: could not write result registry under {root_path}: {exc}",
            file=sys.stderr,
        )
    return root_path / f"{stage}.csv"


def log_metrics(
    metrics: Mapping[str, object],
    stage: str,
    subject: str = "",
    run_id: str | None = None,
    root: str | Path | None = None,
    note: str | None = None,
    **context,
) -> Path:
    """Log one ``subject`` row per metric value."""
    rows = [
        {
            "subject": subject,
            "metric": str(metric),
            "value": value,
        }
        for metric, value in metrics.items()
    ]
    return log_table(
        rows, stage=stage, run_id=run_id, root=root, note=note, **context
    )


def log_metric_table(
    rows: Iterable[Mapping],
    stage: str,
    index: str | Sequence[str] = "subject",
    run_id: str | None = None,
    root: str | Path | None = None,
    note: str | None = None,
    **context,
) -> Path:
    """Log a wide ``index`` -> metric table by exploding it into long rows."""
    keys = [index] if isinstance(index, str) else list(index)
    exploded = []
    for row in rows:
        subject = "|".join(str(row.get(key, "")) for key in keys)
        for metric, value in row.items():
            if metric in keys:
                continue
            exploded.append({
                "subject": subject,
                "metric": str(metric),
                "value": value,
            })
    return log_table(
        exploded, stage=stage, run_id=run_id, root=root, note=note, **context
    )
