"""Tie-aware event-level evaluation for MIEN scores and docking baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.data import Batch

from .metrics import CARVE_SCORE_CUTOFFS
from .model import MIENRanker
from .pocket import POCKET_SCHEMA, bind_pockets
from .ranking_data import blind_indices
from .runtime import resolve_device
from .inference import load_rankers


RMSD_THRESHOLDS = (1.0, 2.0, 4.0)
FNAT_THRESHOLDS = (0.20, 0.50, 0.80)
SCORE_TIE_ATOL = 1e-12


def _tie_aware_pair_accuracy(
    scores: np.ndarray,
    quality: np.ndarray,
    *,
    tie_atol: float = SCORE_TIE_ATOL,
    min_gap: float = 0.015,
) -> tuple[float | None, float | None]:
    expected_correct = 0.0
    expected_total = 0
    strict_correct = 0
    strict_total = 0
    for index_i in range(len(scores)):
        for index_j in range(index_i + 1, len(scores)):
            quality_i = float(quality[index_i])
            quality_j = float(quality[index_j])
            if abs(quality_i - quality_j) <= min_gap:
                continue
            expected_total += 1
            score_i = float(scores[index_i])
            score_j = float(scores[index_j])
            if abs(score_i - score_j) <= tie_atol:
                expected_correct += 0.5
                continue
            strict_total += 1
            correct = (quality_i > quality_j) if score_i > score_j else (quality_j > quality_i)
            strict_correct += int(correct)
            expected_correct += float(correct)
    expected = expected_correct / expected_total if expected_total else None
    strict = strict_correct / strict_total if strict_total else None
    return expected, strict


def _tie_identifier(event_id: str, row: dict[str, Any]) -> str:
    candidate_id = str(row.get("candidate_id", row.get("candidate_index", "")))
    return hashlib.sha256(f"{event_id}\0{candidate_id}".encode("utf-8")).hexdigest()


def _threshold_tag(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value).replace(".", "p")


def _top_group(scores: np.ndarray, tie_atol: float) -> np.ndarray:
    top_score = float(np.max(scores))
    return np.flatnonzero(scores >= top_score - float(tie_atol))


def _ranked_indices(
    event_id: str,
    scores: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    tie_atol: float,
) -> np.ndarray:
    by_score = sorted(range(len(rows)), key=lambda index: -float(scores[index]))
    ordered: list[int] = []
    start = 0
    while start < len(by_score):
        anchor = float(scores[by_score[start]])
        end = start + 1
        while end < len(by_score) and abs(float(scores[by_score[end]]) - anchor) <= tie_atol:
            end += 1
        group = by_score[start:end]
        group.sort(key=lambda index: _tie_identifier(event_id, rows[index]))
        ordered.extend(group)
        start = end
    return np.asarray(ordered, dtype=np.int64)


def _topk_hit_expectation(
    scores: np.ndarray,
    hits: np.ndarray,
    k: int,
    *,
    tie_atol: float,
) -> float:
    """Probability that top-k contains a hit under random ordering of boundary ties."""
    n = len(scores)
    if n == 0 or k <= 0:
        return 0.0
    k = min(int(k), n)
    ordered = np.sort(scores)[::-1]
    cutoff = float(ordered[k - 1])
    above = scores > cutoff + float(tie_atol)
    boundary = np.abs(scores - cutoff) <= float(tie_atol)
    boundary_indices = np.flatnonzero(boundary)
    n_boundary = len(boundary_indices)
    n_above = int(above.sum())
    boundary_slots = max(0, min(k - n_above, n_boundary))
    if bool(np.any(hits[above])):
        return 1.0
    boundary_hits = int(np.sum(hits[boundary_indices]))
    if boundary_slots <= 0 or boundary_hits <= 0:
        return 0.0
    if n_boundary - boundary_hits < boundary_slots:
        return 1.0
    return 1.0 - float(
        math.comb(n_boundary - boundary_hits, boundary_slots)
        / math.comb(n_boundary, boundary_slots)
    )


def _summarize_event(
    event_id: str,
    rows: list[dict[str, Any]],
    *,
    tie_atol: float,
) -> dict[str, Any]:
    scores = np.asarray([float(row["predicted_quality"]) for row in rows], dtype=np.float64)
    quality = np.asarray([float(row["target_quality"]) for row in rows], dtype=np.float64)
    fnat = np.asarray([float(row.get("target_fnat", 0.0)) for row in rows], dtype=np.float64)
    ormsd = np.asarray([float(row.get("target_ormsd", math.inf)) for row in rows], dtype=np.float64)
    irmsd = np.asarray([float(row.get("target_irmsd", math.inf)) for row in rows], dtype=np.float64)
    heavy = np.asarray(
        [float(row.get("target_heavy_atom_rmsd", row.get("target_ormsd", math.inf))) for row in rows],
        dtype=np.float64,
    )
    top_group = _top_group(scores, tie_atol)
    ranked = _ranked_indices(event_id, scores, rows, tie_atol=tie_atol)
    chosen = int(ranked[0])
    top3 = ranked[: min(3, len(ranked))]
    top = rows[chosen]
    oracle_quality = float(np.max(quality))
    expected_quality = float(np.mean(quality[top_group]))
    best_tie_quality = float(np.max(quality[top_group]))
    worst_tie_quality = float(np.min(quality[top_group]))
    if len(rows) >= 2 and np.std(scores) > 1e-12 and np.std(quality) > 1e-12:
        spearman = float(spearmanr(scores, quality).statistic)
    else:
        spearman = 0.0
    pair_expected, pair_strict = _tie_aware_pair_accuracy(scores, quality, tie_atol=tie_atol)
    top3_quality = float(np.max(quality[top3]))
    record: dict[str, Any] = {
        "event_id": event_id,
        "n_candidates": len(rows),
        "top1_quality": float(top["target_quality"]),
        "top1_quality_tie_expected": expected_quality,
        "top1_quality_tie_best": best_tie_quality,
        "top1_quality_tie_worst": worst_tie_quality,
        "oracle_quality": oracle_quality,
        "gap": oracle_quality - float(top["target_quality"]),
        "gap_tie_expected": oracle_quality - expected_quality,
        "gap_tie_best": oracle_quality - best_tie_quality,
        "gap_tie_worst": oracle_quality - worst_tie_quality,
        "mean_quality": float(np.mean(quality)),
        "predicted_top1_quality": float(scores[chosen]),
        "top1_score_tie_size": int(len(top_group)),
        "top1_score_is_tied": bool(len(top_group) > 1),
        "spearman": spearman,
        "pair_accuracy": pair_expected,
        "pair_accuracy_strict": pair_strict,
        "top1_fnat": float(top["target_fnat"]),
        "top1_fnat_tie_expected": float(np.mean(fnat[top_group])),
        "top1_ormsd": float(top["target_ormsd"]),
        "top1_irmsd": float(top["target_irmsd"]),
        "top1_heavy_atom_rmsd": float(top.get("target_heavy_atom_rmsd", top["target_ormsd"])),
        "top1_ormsd_tie_expected": float(np.mean(ormsd[top_group])),
        "top1_irmsd_tie_expected": float(np.mean(irmsd[top_group])),
        "top1_heavy_atom_rmsd_tie_expected": float(np.mean(heavy[top_group])),
        "pool_min_ormsd": float(np.min(ormsd)),
        "pool_min_irmsd": float(np.min(irmsd)),
        "pool_min_heavy_atom_rmsd": float(np.min(heavy)),
        "pool_mean_ormsd": float(np.mean(ormsd)),
        "pool_mean_irmsd": float(np.mean(irmsd)),
        "pool_mean_heavy_atom_rmsd": float(np.mean(heavy)),
        "top1_class": int(top["target_class"]),
        "top1_origin": str(top.get("origin", "")),
        "top1_is_reference": bool(int(top.get("candidate_index", -1)) == 0),
        "top1_is_oracle": abs(float(top["target_quality"]) - oracle_quality) <= 1e-9,
        "top3_best_quality": top3_quality,
        "top3_gap": oracle_quality - top3_quality,
        "top3_is_oracle": bool(abs(top3_quality - oracle_quality) <= 1e-9),
    }
    for value in RMSD_THRESHOLDS:
        tag = _threshold_tag(value)
        for name, values, picked in (
            ("ormsd", ormsd, float(top["target_ormsd"])),
            ("irmsd", irmsd, float(top["target_irmsd"])),
            (
                "heavy_atom_rmsd",
                heavy,
                float(top.get("target_heavy_atom_rmsd", top["target_ormsd"])),
            ),
        ):
            record[f"top1_{name}_le_{tag}A"] = bool(picked <= value)
            record[f"top1_{name}_le_{tag}A_tie_expected"] = float(np.mean(values[top_group] <= value))
            hit_mask = values <= value
            record[f"top3_{name}_le_{tag}A"] = bool(np.any(hit_mask[top3]))
            record[f"top3_{name}_le_{tag}A_tie_expected"] = _topk_hit_expectation(
                scores, hit_mask, 3, tie_atol=tie_atol
            )
            record[f"pool_has_{name}_le_{tag}A"] = bool(np.any(hit_mask))
            record[f"pool_fraction_{name}_le_{tag}A"] = float(np.mean(hit_mask))
    for value in FNAT_THRESHOLDS:
        tag = _threshold_tag(value)
        record[f"top1_fnat_ge_{tag}"] = bool(float(top["target_fnat"]) >= value)
        record[f"top1_fnat_ge_{tag}_tie_expected"] = float(np.mean(fnat[top_group] >= value))
        hit_mask = fnat >= value
        record[f"top3_fnat_ge_{tag}"] = bool(np.any(hit_mask[top3]))
        record[f"top3_fnat_ge_{tag}_tie_expected"] = _topk_hit_expectation(
            scores, hit_mask, 3, tie_atol=tie_atol
        )
        record[f"pool_has_fnat_ge_{tag}"] = bool(np.any(hit_mask))
        record[f"pool_fraction_fnat_ge_{tag}"] = float(np.mean(hit_mask))
    for value in CARVE_SCORE_CUTOFFS:
        tag = str(value).replace(".", "p")
        record[f"top1_carve_ge_{tag}"] = bool(float(top["target_quality"]) >= value)
        record[f"top1_carve_ge_{tag}_tie_expected"] = float(np.mean(quality[top_group] >= value))
        hit_mask = quality >= value
        record[f"top3_carve_ge_{tag}"] = bool(np.any(hit_mask[top3]))
        record[f"top3_carve_ge_{tag}_tie_expected"] = _topk_hit_expectation(
            scores, hit_mask, 3, tie_atol=tie_atol
        )
        record[f"pool_has_carve_ge_{tag}"] = bool(np.any(hit_mask))
        record[f"pool_fraction_carve_ge_{tag}"] = float(np.mean(hit_mask))
    return record


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return float(np.mean(valid)) if valid else None


def add_full_cohort_metrics(summary: dict[str, Any], expected_events: int) -> dict[str, Any]:
    """Add failure-inclusive metrics using the complete split denominator."""
    expected = max(0, int(expected_events))
    evaluated = int(summary.get("events", 0))
    coverage = float(evaluated / max(1, expected))
    summary["events_expected"] = expected
    summary["events_without_candidates"] = max(0, expected - evaluated)
    summary["event_coverage"] = coverage
    unconditional_prefixes = ("top1_", "top3_", "random_", "pool_coverage_")
    for key, value in list(summary.items()):
        if key.startswith("full_cohort_") or not key.endswith("_fraction"):
            continue
        if key.startswith(unconditional_prefixes) and value is not None:
            summary[f"full_cohort_{key}"] = float(value) * coverage
    for key, value in list(summary.items()):
        prefix = "full_cohort_pool_coverage_"
        if not key.startswith(prefix) or not key.endswith("_fraction") or value is None:
            continue
        metric = key[len(prefix):]
        top1_key = f"full_cohort_top1_{metric}"
        top1_value = summary.get(top1_key)
        pool_value = float(value)
        summary[f"full_cohort_sampling_failure_{metric}"] = max(0.0, 1.0 - pool_value)
        if top1_value is not None:
            summary[f"full_cohort_ranking_failure_{metric}"] = max(
                0.0, pool_value - float(top1_value)
            )
    return summary


def _aggregate(per_event: list[dict[str, Any]], *, tie_atol: float) -> dict[str, Any]:
    if not per_event:
        return {"events": 0}
    pair_values = [row["pair_accuracy"] for row in per_event]
    strict_pair_values = [row["pair_accuracy_strict"] for row in per_event]
    summary: dict[str, Any] = {
        "events": len(per_event),
        "candidates": int(sum(row["n_candidates"] for row in per_event)),
        "score_tie_atol": float(tie_atol),
        "score_tie_policy": "deterministic_sha256_of_event_and_candidate_id; expectations and bounds also reported",
        "mean_top1_carve": float(np.mean([row["top1_quality"] for row in per_event])),
        "mean_top1_carve_tie_expected": float(
            np.mean([row["top1_quality_tie_expected"] for row in per_event])
        ),
        "mean_top1_carve_tie_best": float(np.mean([row["top1_quality_tie_best"] for row in per_event])),
        "mean_top1_carve_tie_worst": float(np.mean([row["top1_quality_tie_worst"] for row in per_event])),
        "median_top1_carve": float(np.median([row["top1_quality"] for row in per_event])),
        "mean_oracle_carve": float(np.mean([row["oracle_quality"] for row in per_event])),
        "mean_top1_gap": float(np.mean([row["gap"] for row in per_event])),
        "mean_top1_gap_tie_expected": float(np.mean([row["gap_tie_expected"] for row in per_event])),
        "mean_top1_gap_tie_best": float(np.mean([row["gap_tie_best"] for row in per_event])),
        "mean_top1_gap_tie_worst": float(np.mean([row["gap_tie_worst"] for row in per_event])),
        "mean_top3_best_carve": float(np.mean([row["top3_best_quality"] for row in per_event])),
        "mean_top3_gap": float(np.mean([row["top3_gap"] for row in per_event])),
        "top3_oracle_hit_fraction": float(np.mean([row["top3_is_oracle"] for row in per_event])),
        "mean_random_carve": float(np.mean([row["mean_quality"] for row in per_event])),
        "top1_minus_random": float(
            np.mean([row["top1_quality"] - row["mean_quality"] for row in per_event])
        ),
        "mean_spearman": float(np.mean([row["spearman"] for row in per_event])),
        "mean_pair_accuracy": _mean_or_none(pair_values),
        "mean_pair_accuracy_strict": _mean_or_none(strict_pair_values),
        "top1_fnat": float(np.mean([row["top1_fnat"] for row in per_event])),
        "top1_fnat_tie_expected": float(
            np.mean([row["top1_fnat_tie_expected"] for row in per_event])
        ),
        "events_with_top1_score_tie": int(sum(row["top1_score_is_tied"] for row in per_event)),
        "top1_score_tie_event_fraction": float(
            np.mean([row["top1_score_is_tied"] for row in per_event])
        ),
        "max_top1_score_tie_size": int(max(row["top1_score_tie_size"] for row in per_event)),
        "top1_class_accuracy": float(
            np.mean([int(row["top1_class"] == 3) for row in per_event])
        ),
        "top1_reference_fraction": float(
            np.mean([row["top1_is_reference"] for row in per_event])
        ),
        "oracle_hit_fraction": float(np.mean([row["top1_is_oracle"] for row in per_event])),
    }
    for name in ("ormsd", "irmsd", "heavy_atom_rmsd"):
        values = np.asarray([float(row[f"top1_{name}"]) for row in per_event], dtype=np.float64)
        summary[f"mean_top1_{name}"] = float(np.mean(values))
        summary[f"median_top1_{name}"] = float(np.median(values))
        summary[f"p90_top1_{name}"] = float(np.percentile(values, 90))
        summary[f"mean_top1_{name}_tie_expected"] = float(
            np.mean([row[f"top1_{name}_tie_expected"] for row in per_event])
        )
        summary[f"mean_pool_min_{name}"] = float(
            np.mean([row[f"pool_min_{name}"] for row in per_event])
        )
        summary[f"mean_random_{name}"] = float(
            np.mean([row[f"pool_mean_{name}"] for row in per_event])
        )
        for threshold in RMSD_THRESHOLDS:
            tag = _threshold_tag(threshold)
            top1 = np.asarray([row[f"top1_{name}_le_{tag}A"] for row in per_event], dtype=bool)
            tied = np.asarray(
                [row[f"top1_{name}_le_{tag}A_tie_expected"] for row in per_event],
                dtype=np.float64,
            )
            top3 = np.asarray([row[f"top3_{name}_le_{tag}A"] for row in per_event], dtype=bool)
            top3_tied = np.asarray(
                [row[f"top3_{name}_le_{tag}A_tie_expected"] for row in per_event],
                dtype=np.float64,
            )
            pool_has = np.asarray(
                [row[f"pool_has_{name}_le_{tag}A"] for row in per_event], dtype=bool
            )
            pool_fraction = np.asarray(
                [row[f"pool_fraction_{name}_le_{tag}A"] for row in per_event], dtype=np.float64
            )
            has_any = bool(pool_has.any())
            summary[f"top1_{name}_le_{tag}A_fraction"] = float(top1.mean())
            summary[f"top1_{name}_le_{tag}A_tie_expected_fraction"] = float(tied.mean())
            summary[f"top3_{name}_le_{tag}A_fraction"] = float(top3.mean())
            summary[f"top3_{name}_le_{tag}A_tie_expected_fraction"] = float(top3_tied.mean())
            summary[f"random_{name}_le_{tag}A_fraction"] = float(pool_fraction.mean())
            summary[f"pool_coverage_{name}_le_{tag}A_fraction"] = float(pool_has.mean())
            summary[f"conditional_top1_{name}_le_{tag}A_fraction"] = (
                float(top1[pool_has].mean()) if has_any else None
            )
            summary[f"conditional_top3_{name}_le_{tag}A_fraction"] = (
                float(top3[pool_has].mean()) if has_any else None
            )
            summary[f"top1_minus_random_{name}_le_{tag}A"] = float(
                tied.mean() - pool_fraction.mean()
            )
    for threshold in FNAT_THRESHOLDS:
        tag = _threshold_tag(threshold)
        top1 = np.asarray([row[f"top1_fnat_ge_{tag}"] for row in per_event], dtype=bool)
        tied = np.asarray(
            [row[f"top1_fnat_ge_{tag}_tie_expected"] for row in per_event], dtype=np.float64
        )
        top3 = np.asarray([row[f"top3_fnat_ge_{tag}"] for row in per_event], dtype=bool)
        top3_tied = np.asarray(
            [row[f"top3_fnat_ge_{tag}_tie_expected"] for row in per_event], dtype=np.float64
        )
        pool_has = np.asarray([row[f"pool_has_fnat_ge_{tag}"] for row in per_event], dtype=bool)
        pool_fraction = np.asarray(
            [row[f"pool_fraction_fnat_ge_{tag}"] for row in per_event], dtype=np.float64
        )
        summary[f"top1_fnat_ge_{tag}_fraction"] = float(top1.mean())
        summary[f"top1_fnat_ge_{tag}_tie_expected_fraction"] = float(tied.mean())
        summary[f"top3_fnat_ge_{tag}_fraction"] = float(top3.mean())
        summary[f"top3_fnat_ge_{tag}_tie_expected_fraction"] = float(top3_tied.mean())
        summary[f"random_fnat_ge_{tag}_fraction"] = float(pool_fraction.mean())
        summary[f"pool_coverage_fnat_ge_{tag}_fraction"] = float(pool_has.mean())
        summary[f"conditional_top1_fnat_ge_{tag}_fraction"] = (
            float(top1[pool_has].mean()) if pool_has.any() else None
        )
        summary[f"conditional_top3_fnat_ge_{tag}_fraction"] = (
            float(top3[pool_has].mean()) if pool_has.any() else None
        )
    for threshold in CARVE_SCORE_CUTOFFS:
        tag = str(threshold).replace(".", "p")
        top1 = np.asarray([row[f"top1_carve_ge_{tag}"] for row in per_event], dtype=bool)
        tied = np.asarray(
            [row[f"top1_carve_ge_{tag}_tie_expected"] for row in per_event], dtype=np.float64
        )
        top3 = np.asarray([row[f"top3_carve_ge_{tag}"] for row in per_event], dtype=bool)
        top3_tied = np.asarray(
            [row[f"top3_carve_ge_{tag}_tie_expected"] for row in per_event], dtype=np.float64
        )
        pool_has = np.asarray([row[f"pool_has_carve_ge_{tag}"] for row in per_event], dtype=bool)
        pool_fraction = np.asarray(
            [row[f"pool_fraction_carve_ge_{tag}"] for row in per_event], dtype=np.float64
        )
        summary[f"top1_carve_ge_{tag}_fraction"] = float(top1.mean())
        summary[f"top1_carve_ge_{tag}_tie_expected_fraction"] = float(tied.mean())
        summary[f"top3_carve_ge_{tag}_fraction"] = float(top3.mean())
        summary[f"top3_carve_ge_{tag}_tie_expected_fraction"] = float(top3_tied.mean())
        summary[f"random_carve_ge_{tag}_fraction"] = float(pool_fraction.mean())
        summary[f"pool_coverage_carve_ge_{tag}_fraction"] = float(pool_has.mean())
        summary[f"conditional_top1_carve_ge_{tag}_fraction"] = (
            float(top1[pool_has].mean()) if pool_has.any() else None
        )
        summary[f"conditional_top3_carve_ge_{tag}_fraction"] = (
            float(top3[pool_has].mean()) if pool_has.any() else None
        )
    classes = Counter(int(row["top1_class"]) for row in per_event)
    summary["top1_carve_class_counts"] = {
        str(index): int(classes.get(index, 0)) for index in range(4)
    }
    return summary


def summarize_predictions(
    records: list[dict[str, Any]],
    *,
    tie_atol: float = SCORE_TIE_ATOL,
) -> dict[str, Any]:
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_event[str(row["event_id"])].append(row)
    per_event = [
        _summarize_event(event_id, rows, tie_atol=tie_atol)
        for event_id, rows in sorted(by_event.items())
    ]
    summary = _aggregate(per_event, tie_atol=tie_atol)
    if summary.get("events", 0):
        summary["_per_event"] = per_event
    return summary


def _prediction_records(
    frame: pd.DataFrame,
    *,
    score_column: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, row in frame.reset_index(drop=True).iterrows():
        quality = float(row.get("target_quality", row.get("carve_score")))
        target_ormsd = float(row.get("target_ormsd", row.get("ormsd", math.inf)))
        records.append(
            {
                "event_id": str(row["event_id"]),
                "candidate_id": str(row.get("candidate_id", index)),
                "candidate_index": int(row.get("candidate_index", index)),
                "origin": str(row.get("origin", row.get("engine", ""))),
                "predicted_quality": float(row[score_column]),
                "target_quality": quality,
                "target_fnat": float(row.get("target_fnat", row.get("fnat", 0.0))),
                "target_ormsd": target_ormsd,
                "target_irmsd": float(row.get("target_irmsd", row.get("irmsd", math.inf))),
                "target_heavy_atom_rmsd": float(
                    row.get("target_heavy_atom_rmsd", target_ormsd)
                ),
                "target_class": int(row.get("target_class", row.get("class_index", 0))),
            }
        )
    return records


def _write_evaluation(
    records: list[dict[str, Any]],
    *,
    expected_events: int,
    out_dir: Path,
    tie_atol: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary = summarize_predictions(records, tie_atol=tie_atol)
    per_event = summary.pop("_per_event", [])
    add_full_cohort_metrics(summary, expected_events)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_event).to_csv(out_dir / "per_event_metrics.csv", index=False)
    return summary, per_event


def evaluate_prediction_frame(
    predictions: pd.DataFrame,
    *,
    expected_event_ids: set[str],
    score_columns: list[str],
    out_dir: str | Path,
    engine: str | None = None,
    tie_atol: float = SCORE_TIE_ATOL,
) -> dict[str, Any]:
    output_dir = Path(out_dir)
    engines = [engine] if engine else sorted(predictions["engine"].astype(str).unique())
    method_rows: list[dict[str, Any]] = []
    per_event_all: list[dict[str, Any]] = []
    summary_payload: dict[str, Any] = {}
    for engine_name in engines:
        engine_frame = predictions[predictions["engine"].astype(str) == engine_name].copy()
        engine_methods: dict[str, str] = {}
        for column in score_columns:
            if column in engine_frame.columns:
                engine_methods[column] = column
        if "docking_score" in engine_frame.columns:
            engine_frame["_engine_score"] = -pd.to_numeric(
                engine_frame["docking_score"], errors="coerce"
            )
            engine_methods["engine_score"] = "_engine_score"
        engine_frame["_oracle_quality"] = pd.to_numeric(
            engine_frame["target_quality"], errors="coerce"
        )
        engine_methods["oracle"] = "_oracle_quality"
        for method, column in engine_methods.items():
            records = _prediction_records(engine_frame, score_column=column)
            summary, per_event = _write_evaluation(
                records,
                expected_events=len(expected_event_ids),
                out_dir=output_dir / engine_name / method,
                tie_atol=tie_atol,
            )
            method_rows.append(
                {
                    "engine": engine_name,
                    "method": method,
                    **{key: value for key, value in summary.items() if not isinstance(value, (dict, list))},
                }
            )
            per_event_all.extend(
                {"engine": engine_name, "method": method, **row} for row in per_event
            )
            summary_payload[f"{engine_name}/{method}"] = summary
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(method_rows).to_csv(output_dir / "method_metrics.csv", index=False)
    pd.DataFrame(per_event_all).to_csv(output_dir / "per_event_by_method.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_payload


def main_predictions(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a candidate-prediction CSV with MIEN metrics.")
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--score-columns",
        nargs="+",
        default=["mien_seed42_quality", "mien_seed43_quality", "mien_seed44_quality", "mien_ensemble_quality"],
    )
    parser.add_argument("--engine", default=None)
    parser.add_argument("--tie-atol", type=float, default=SCORE_TIE_ATOL)
    args = parser.parse_args(argv)
    metadata = pd.read_csv(args.metadata_csv)
    expected_ids = set(
        metadata.loc[metadata["split"].astype(str) == args.split, "event_id"].astype(str)
    )
    predictions = pd.read_csv(args.predictions_csv)
    predictions["event_id"] = predictions["event_id"].astype(str)
    predictions = predictions[predictions["event_id"].isin(expected_ids)].copy()
    summary = evaluate_prediction_frame(
        predictions,
        expected_event_ids=expected_ids,
        score_columns=args.score_columns,
        out_dir=args.out_dir,
        engine=args.engine,
        tie_atol=args.tie_atol,
    )
    print(json.dumps({key: value.get("events", 0) for key, value in summary.items()}, indent=2))
    return 0


def _load_graph_event(
    event_id: str,
    graph_dir: Path,
    pocket_dir: Path,
    *,
    expected_split: str,
) -> tuple[list[Any], list[dict[str, Any]], Any]:
    graph_path = graph_dir / f"{event_id}.pt"
    pocket_path = pocket_dir / f"{event_id}.pt"
    pack = torch.load(graph_path, map_location="cpu")
    pocket_payload = torch.load(pocket_path, map_location="cpu")
    rows = pack.get("rows", [])
    graphs = pack.get("graphs", [])
    if pack.get("event_id") != event_id:
        raise ValueError(f"Graph event mismatch for {event_id}")
    if len(graphs) != len(rows):
        raise ValueError(f"Graph/row count mismatch for {event_id}")
    if pocket_payload.get("schema") != POCKET_SCHEMA:
        raise ValueError(f"Invalid pocket schema for {event_id}")
    if pocket_payload.get("event_id") != event_id:
        raise ValueError(f"Pocket event mismatch for {event_id}")
    if pocket_payload.get("candidate_ids") != [row["candidate_id"] for row in rows]:
        raise ValueError(f"Pocket candidate mismatch for {event_id}")
    if pocket_payload.get("source_mtime") != graph_path.stat().st_mtime_ns:
        raise ValueError(f"Pocket/graph cache version mismatch for {event_id}")
    indices = blind_indices(rows)
    if not indices or any(graphs[index].split != expected_split for index in indices):
        raise ValueError(f"Unexpected split or empty blind pool for {event_id}")
    return [graphs[index] for index in indices], [rows[index] for index in indices], pocket_payload["pocket"]


@torch.no_grad()
def evaluate_graph_cache(
    *,
    checkpoints: list[Path],
    graph_events_csv: Path,
    graph_dir: Path,
    pocket_dir: Path,
    split: str,
    out_dir: Path,
    split_manifest: Path | None = None,
    device: str = "auto",
    tie_atol: float = SCORE_TIE_ATOL,
) -> dict[str, Any]:
    resolved_device = resolve_device(device)
    rankers = load_rankers(checkpoints, device=resolved_device)
    event_manifest = pd.read_csv(graph_events_csv)
    event_ids = (
        event_manifest.loc[event_manifest["split"].astype(str) == split, "event_id"]
        .astype(str)
        .tolist()
    )
    if not event_ids:
        raise RuntimeError(f"No events found for split {split}")
    expected_event_ids = set(event_ids)
    if split_manifest is not None:
        manifest_frame = pd.read_csv(split_manifest)
        expected_event_ids = set(
            manifest_frame.loc[
                manifest_frame["split"].astype(str) == split, "event_id"
            ].astype(str)
        )

    prediction_rows: list[dict[str, Any]] = []
    for event_id in sorted(event_ids):
        graphs, rows, pocket = _load_graph_event(
            event_id, graph_dir, pocket_dir, expected_split=split
        )
        exclude = [
            "targets", "event_id", "candidate_id", "graph_neighborhood",
            "split", "homology_cluster", "entry_id",
        ]
        batch = Batch.from_data_list(graphs, exclude_keys=exclude)
        bind_pockets(batch, [pocket], [len(graphs)])
        batch = batch.to(resolved_device)
        seed_scores: dict[str, np.ndarray] = {}
        for ranker in rankers:
            output = ranker.model(batch)
            seed_scores[ranker.name] = (
                ranker.model.ranking_score(output).detach().cpu().numpy().astype(np.float64)
            )
        ensemble = np.mean(np.stack(list(seed_scores.values()), axis=0), axis=0)
        for index, row in enumerate(rows):
            record = {
                "event_id": event_id,
                "candidate_id": str(row["candidate_id"]),
                "candidate_index": int(row.get("candidate_index", index)),
                "target_quality": float(row["carve_score"]),
                "target_fnat": float(row["fnat"]),
                "target_ormsd": float(row["ormsd"]),
                "target_irmsd": float(row["irmsd"]),
                "target_heavy_atom_rmsd": float(row["heavy_atom_rmsd"]),
                "target_class": int(row.get("class_index", 0)),
            }
            for name, scores in seed_scores.items():
                record[f"mien_{name}_quality"] = float(scores[index])
            record["mien_ensemble_quality"] = float(ensemble[index])
            prediction_rows.append(record)
        del batch

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(out_dir / "candidate_predictions.csv", index=False)
    predictions["engine"] = split
    score_columns = [f"mien_{ranker.name}_quality" for ranker in rankers]
    if len(rankers) > 1:
        score_columns.append("mien_ensemble_quality")
    return evaluate_prediction_frame(
        predictions,
        expected_event_ids=expected_event_ids,
        score_columns=score_columns,
        out_dir=out_dir,
        engine=split,
        tie_atol=tie_atol,
    )


def main_cache(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate MIEN checkpoints on an MIEN graph cache.")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--graph-events-csv", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--pocket-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tie-atol", type=float, default=SCORE_TIE_ATOL)
    args = parser.parse_args(argv)
    summary = evaluate_graph_cache(
        checkpoints=args.checkpoint,
        graph_events_csv=args.graph_events_csv,
        graph_dir=args.graph_dir,
        pocket_dir=args.pocket_dir,
        split=args.split,
        split_manifest=args.split_manifest,
        out_dir=args.out_dir,
        device=args.device,
        tie_atol=args.tie_atol,
    )
    print(json.dumps({key: value.get("events", 0) for key, value in summary.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cache())
