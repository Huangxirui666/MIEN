"""Event-level pose-ranking objective and evaluation metrics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata


RMSD_THRESHOLDS = (1.0, 2.0, 4.0)


def _rank_and_swap_weights(scores: torch.Tensor, target: torch.Tensor, cutoffs: tuple[int, ...]):
    """Share the stable event ordering and ideal gains across NDCG cutoffs."""
    gain = torch.exp2(target) - 1.0
    gain_diff = gain[:, None] - gain[None, :]
    ideal_gain = gain.sort(descending=True).values
    position = torch.arange(len(target), device=scores.device)
    denominator = torch.log2(position.to(scores.dtype) + 2)
    order = scores.detach().argsort(descending=True, stable=True).argsort()
    weights = []
    for k in cutoffs:
        discount = (position < k).to(scores.dtype) / denominator
        ideal = (ideal_gain * discount).sum().clamp_min(1e-8)
        applied = discount[order]
        weights.append(
            (gain_diff * (applied[:, None] - applied[None, :])).abs() / ideal
        )
    return order, weights


def pose_ranking_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    group_sizes: list[int],
    *,
    mine: bool = False,
    min_gap: float = 0.015,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Event-balanced LambdaRank loss without cross-event pairs or regression targets."""
    if scores.ndim != 1 or targets.shape != scores.shape or sum(group_sizes) != len(scores):
        raise ValueError("Invalid event boundaries or target shape")

    losses: list[torch.Tensor] = []
    hard_counts: list[torch.Tensor] = []
    for event_scores, event_targets in zip(
        scores.split(group_sizes), targets.detach().split(group_sizes)
    ):
        gap = event_targets[:, None] - event_targets[None, :]
        pair_mask = gap > min_gap
        error = F.softplus(event_scores[None, :] - event_scores[:, None])
        order, (swap_top1, swap_top5) = _rank_and_swap_weights(
            event_scores, event_targets, (1, 5)
        )

        hard = (
            (order[None, :] < 5)
            & (order[None, :] < order[:, None])
            & (event_targets[None, :] < 0.2)
            & (gap >= 0.1)
            & pair_mask
        )
        hard_counts.append(hard.sum())
        if mine:
            error = error * (1.0 + hard.to(error.dtype))

        def weighted_mean(weight: torch.Tensor) -> torch.Tensor:
            weight = weight * pair_mask
            return (weight * error).sum() / weight.sum().clamp_min(1e-8)

        losses.append(
            0.5 * weighted_mean(swap_top1)
            + 0.3 * weighted_mean(swap_top5)
            + 0.2 * weighted_mean(gap.clamp_min(0.0))
        )

    return torch.stack(losses).mean(), torch.stack(hard_counts).sum().detach()


def _ndcg_at_k(order: np.ndarray, targets: np.ndarray, k: int) -> float:
    k = min(int(k), len(order))
    if k <= 0:
        return 0.0
    gains = np.power(2.0, targets[order[:k]]) - 1.0
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains * discounts))
    ideal = np.sort(targets)[::-1][:k]
    ideal_gains = np.power(2.0, ideal) - 1.0
    idcg = float(np.sum(ideal_gains * discounts))
    return dcg / idcg if idcg > 1e-12 else 0.0


def ranking_metrics(
    scores: np.ndarray,
    targets: np.ndarray,
    group_sizes: list[int],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Event-level NDCG, top-k CARVE quality, and Spearman diagnostics."""
    ndcgs, ndcg1, top1, top5, rhos = [], [], [], [], []
    start = 0
    for size in group_sizes:
        end = start + int(size)
        event_scores = np.asarray(scores[start:end], dtype=np.float64)
        event_targets = np.asarray(targets[start:end], dtype=np.float64)
        if len(event_scores) >= 2:
            order = np.argsort(-event_scores, kind="stable")
            ndcgs.append(_ndcg_at_k(order, event_targets, k))
            ndcg1.append(_ndcg_at_k(order, event_targets, 1))
            top1.append(float(event_targets[order[0]]))
            top5.append(float(event_targets[order[: min(k, len(order))]].max()))
            if np.std(event_scores) > 1e-12 and np.std(event_targets) > 1e-12:
                rho = np.corrcoef(rankdata(event_scores), rankdata(event_targets))[0, 1]
                rhos.append(float(rho) if np.isfinite(rho) else 0.0)
        start = end
    return {
        "mean_ndcg_at_1": float(np.mean(ndcg1)) if ndcg1 else 0.0,
        "mean_ndcg_at_5": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "mean_top1_carve": float(np.mean(top1)) if top1 else 0.0,
        "mean_top5_carve": float(np.mean(top5)) if top5 else 0.0,
        "mean_spearman": float(np.mean(rhos)) if rhos else 0.0,
        "events": len(ndcgs),
    }


def rmsd_hit_metrics(
    scores: np.ndarray,
    rmsds: np.ndarray,
    group_sizes: list[int],
    *,
    carves: np.ndarray | None = None,
    thresholds: tuple[float, ...] = RMSD_THRESHOLDS,
) -> dict[str, float]:
    """Report unconditional and pool-conditional Top-1/Top-5 RMSD hit rates."""
    values: dict[str, list[float]] = {}
    top1_rmsds: list[float] = []
    top5_rmsds: list[float] = []
    top1_carves: list[float] = []
    top5_carves: list[float] = []
    start = 0
    for size in group_sizes:
        end = start + int(size)
        event_scores = np.asarray(scores[start:end], dtype=np.float64)
        event_rmsds = np.asarray(rmsds[start:end], dtype=np.float64)
        if len(event_scores) < 2:
            start = end
            continue
        order = np.argsort(-event_scores, kind="stable")
        top1 = order[0]
        top5 = order[: min(5, len(order))]
        top1_rmsds.append(float(event_rmsds[top1]))
        top5_rmsds.append(float(event_rmsds[top5].min()))
        for threshold in thresholds:
            tag = f"{float(threshold):g}".replace(".", "p")
            pool_has = bool(np.any(event_rmsds < float(threshold)))
            hit1 = float(event_rmsds[top1] < float(threshold))
            hit5 = float(np.any(event_rmsds[top5] < float(threshold)))
            values.setdefault(f"top1_lt{tag}", []).append(hit1)
            values.setdefault(f"top5_lt{tag}", []).append(hit5)
            values.setdefault(f"pool_has_lt{tag}", []).append(float(pool_has))
            if pool_has:
                values.setdefault(f"conditional_top1_lt{tag}", []).append(hit1)
                values.setdefault(f"conditional_top5_lt{tag}", []).append(hit5)
        if carves is not None:
            event_carves = np.asarray(carves[start:end], dtype=np.float64)
            top1_carves.append(float(event_carves[top1]))
            top5_carves.append(float(event_carves[top5].max()))
        start = end

    output = {key: float(np.mean(items)) if items else 0.0 for key, items in values.items()}
    output["mean_top1_rmsd"] = float(np.mean(top1_rmsds)) if top1_rmsds else 0.0
    output["mean_top5_rmsd"] = float(np.mean(top5_rmsds)) if top5_rmsds else 0.0
    if carves is not None:
        output["mean_top1_carve"] = float(np.mean(top1_carves)) if top1_carves else 0.0
        output["mean_top5_carve"] = float(np.mean(top5_carves)) if top5_carves else 0.0
    hit_keys = [
        f"top1_lt{str(int(t))}" for t in thresholds
    ] + [f"top5_lt{str(int(t))}" for t in thresholds]
    output["rmsd_hit_score"] = float(np.mean([output.get(key, 0.0) for key in hit_keys]))
    output["events"] = len(top1_rmsds)
    return output
