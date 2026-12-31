"""Train MIEN with the frozen fixed-pocket pose-ranking protocol."""

from __future__ import annotations

import argparse
import csv
import json
import time
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .checkpoint import save_checkpoint
from .graph_schema import EDGE_DIM, N_LIGAND_FEATURES, N_PROTEIN_FEATURES
from .model import MIENRanker
from .ranking import pose_ranking_loss, ranking_metrics, rmsd_hit_metrics
from .ranking_data import RankingPackCache, blind_indices, load_selected_batch
from .runtime import (
    atomic_torch_save,
    capture_rng_state,
    configure_single_threaded_linear_algebra,
    resolve_device,
    restore_rng_state,
    set_random_seed,
)


ABLATIONS = (
    "full",
    "without_pocket_context",
    "without_contact_geometry",
    "without_coordinate_update",
    "without_hierarchical_pooling",
    "without_torsion_features",
    "without_directional_pocket",
    "minimal_interface",
    "pointwise_carve_regression",
)


def _row_metadata(data_dir: Path, event_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    metadata: dict[str, list[dict[str, Any]]] = {}
    for event_id in event_ids:
        payload = json.loads((data_dir / "poses" / f"{event_id}.json").read_text(encoding="utf-8"))
        metadata[event_id] = payload["rows"]
    return metadata


def _load_partitions(train_dir: Path, val_dir: Path) -> tuple[list[str], list[str]]:
    train = pd.read_csv(train_dir / "events.csv").query("split == 'train'").copy()
    validation = pd.read_csv(val_dir / "events.csv").query("split == 'val'").copy()
    combined = pd.concat([train, validation], ignore_index=True)
    keys = ("event_id", "entry_id", "homology_cluster")
    if combined[list(keys)].isna().any().any() or not combined["event_id"].is_unique:
        raise ValueError("Missing partition keys or duplicate event identifiers")
    for key in keys:
        overlap = set(train[key].astype(str)) & set(validation[key].astype(str))
        if overlap:
            raise ValueError(f"Train/validation overlap detected for {key}: {sorted(overlap)[:3]}")
    return (
        sorted(train["event_id"].astype(str).tolist()),
        sorted(validation["event_id"].astype(str).tolist()),
    )


def _validation_metrics(
    model: MIENRanker,
    event_ids: list[str],
    rows_by_event: dict[str, list[dict[str, Any]]],
    *,
    graph_dir: Path,
    pocket_dir: Path,
    device: torch.device,
    microbatch_events: int,
    pack_cache: RankingPackCache | None,
    empty_cache: bool,
) -> dict[str, float]:
    model.eval()
    scores: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    group_sizes: list[int] = []
    rows_all: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(event_ids), microbatch_events):
            batch_ids = event_ids[start:start + microbatch_events]
            selections = {event_id: blind_indices(rows_by_event[event_id]) for event_id in batch_ids}
            selections = {event_id: indices for event_id, indices in selections.items() if indices}
            if not selections:
                continue
            batch, target, sizes, rows_batch = load_selected_batch(
                list(selections),
                selections,
                graph_dir=graph_dir,
                pocket_dir=pocket_dir,
                device=device,
                blind=True,
                expected_split="val",
                pack_cache=pack_cache,
                model_inputs_only=True,
            )
            output = model(batch)
            scores.append(output["quality"].detach())
            targets.append(target.detach())
            group_sizes.extend(sizes)
            rows_all.extend(rows_batch)
            del batch, target, output
            if torch.cuda.is_available() and empty_cache:
                torch.cuda.empty_cache()

    if not scores:
        raise RuntimeError("No validation candidates were available for evaluation")
    score_values = torch.cat(scores).cpu().numpy().astype(np.float64)
    target_values = torch.cat(targets).cpu().numpy().astype(np.float64)
    metrics = ranking_metrics(score_values, target_values, group_sizes, k=5)
    if not np.isfinite(score_values).all() or metrics["events"] != len(event_ids):
        raise ValueError("Non-finite predictions or incomplete validation coverage")
    rmsds = np.asarray([float(row["heavy_atom_rmsd"]) for row in rows_all], dtype=np.float64)
    carves = np.asarray([float(row["carve_score"]) for row in rows_all], dtype=np.float64)
    metrics.update(rmsd_hit_metrics(score_values, rmsds, group_sizes, carves=carves))
    return metrics


def _model_config(args: argparse.Namespace) -> dict[str, Any]:
    ablation = args.ablation
    pointwise = ablation == "pointwise_carve_regression"
    has_pocket = ablation not in {"without_pocket_context", "without_directional_pocket"}
    return {
        "objective": "carve_mse" if pointwise else "rank",
        "n_protein_feats": N_PROTEIN_FEATURES,
        "n_ligand_feats": N_LIGAND_FEATURES,
        "edge_dim": EDGE_DIM,
        "hidden_dim": 128,
        "num_layers": args.num_layers,
        "dropout": 0.2,
        "hierarchical": ablation != "without_hierarchical_pooling",
        "use_edge_attention": False,
        "use_coord_update": ablation != "without_coordinate_update",
        "use_torsion_features": ablation != "without_torsion_features",
        "use_contact_geometry": ablation != "without_contact_geometry",
        "pocket_layers": args.pocket_layers if has_pocket else None,
        "directional_pocket": has_pocket and ablation != "without_directional_pocket",
    }


def _protocol(args: argparse.Namespace, *, train_events: int, val_events: int) -> dict[str, Any]:
    pointwise = args.ablation == "pointwise_carve_regression"
    protocol: dict[str, Any] = {
        "study": "MIEN_fixed_pocket_glycan_pose_ranking",
        "ablation": args.ablation,
        "objective": "pointwise_carve_regression" if pointwise else "pose_ranking",
        "seed": int(args.seed),
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "batch_events": int(args.batch_events),
        "microbatch_events": int(args.microbatch_events),
        "num_layers": int(args.num_layers),
        "pocket_layers": int(args.pocket_layers) if args.ablation != "without_pocket_context" else None,
        "train_events": int(train_events),
        "val_events": int(val_events),
        "selection_metric": "0.625*NDCG@1+0.375*NDCG@5",
        "reference_in_ranking_pool": False,
        "train_dir": str(args.train_data_dir.resolve()),
        "val_dir": str(args.val_data_dir.resolve()),
    }
    if pointwise:
        protocol["loss"] = "mean_squared_error_on_carve_score"
    else:
        protocol.update(
            loss="event_balanced_lambdarank",
            loss_weights={"ndcg_at_1": 0.5, "ndcg_at_5": 0.3, "target_gap": 0.2},
            mining_from_epoch=int(args.mine_from) if args.mine_from > 0 else None,
            hard_pair_multiplier=2.0,
        )
    protocol["graph_neighborhood"] = "minimal" if args.ablation == "minimal_interface" else "expanded"
    return protocol


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data-dir", type=Path, required=True)
    parser.add_argument("--val-data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-layers", type=int, default=3, help="Interface EGNN layers")
    parser.add_argument("--pocket-layers", type=int, default=2, help="Fixed-pocket EGNN layers")
    parser.add_argument("--epochs", type=int, default=0, help="0 runs until early stopping")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-events", type=int, default=128)
    parser.add_argument("--microbatch-events", type=int, default=16)
    parser.add_argument("--mine-from", type=int, default=4, help="First online-mining epoch; 0 disables it")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ram-cache", action="store_true", help="Preload graph and pocket packs into memory")
    parser.add_argument("--no-empty-cache", action="store_true", help="Skip CUDA cache clearing after each microbatch")
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_single_threaded_linear_algebra()
    parser = _argument_parser()
    args = parser.parse_args(argv)
    if args.num_layers < 1 or args.pocket_layers < 0:
        parser.error("--num-layers must be positive and --pocket-layers must be non-negative")
    if min(args.batch_events, args.microbatch_events, args.patience) < 1 or args.mine_from < 0:
        parser.error("Batch sizes and patience must be positive; --mine-from must be non-negative")
    if args.ablation == "minimal_interface" and not args.ram_cache:
        parser.error("minimal_interface requires --ram-cache")

    set_random_seed(args.seed)
    device = resolve_device(args.device)
    train_ids, val_ids = _load_partitions(args.train_data_dir, args.val_data_dir)
    if not train_ids or not val_ids:
        raise RuntimeError("Both training and validation events are required")

    train_rows = _row_metadata(args.train_data_dir, train_ids)
    val_rows = _row_metadata(args.val_data_dir, val_ids)
    train_choices = {event_id: blind_indices(rows) for event_id, rows in train_rows.items()}
    train_ids = [
        event_id
        for event_id in train_ids
        if len(train_choices[event_id]) >= 2
        and np.ptp([float(train_rows[event_id][i]["carve_score"]) for i in train_choices[event_id]]) > 0.015
    ]
    if not train_ids:
        raise RuntimeError("No training events contain informative non-reference quality pairs")
    val_ids = [event_id for event_id in val_ids if len(blind_indices(val_rows[event_id])) >= 2]
    if not val_ids:
        raise RuntimeError("No validation events contain at least two non-reference candidates")

    minimal_interface = args.ablation == "minimal_interface"
    train_cache = val_cache = None
    if args.ram_cache:
        print("Loading training graph and pocket cache into memory...", flush=True)
        train_cache = RankingPackCache(
            args.train_data_dir / "graphs",
            args.train_data_dir / "pockets",
            train_ids,
            expected_split="train",
            minimal_interface=minimal_interface,
        )
        print("Loading validation graph and pocket cache into memory...", flush=True)
        val_cache = RankingPackCache(
            args.val_data_dir / "graphs",
            args.val_data_dir / "pockets",
            val_ids,
            expected_split="val",
            minimal_interface=minimal_interface,
        )

    output_dir = args.out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(
        (output_dir / name).exists()
        for name in ("history.csv", "best.ckpt", "last.ckpt", "train_state.pt")
    ):
        parser.error("Output directory already contains a training run; use --resume auto or choose a new directory")
    protocol = _protocol(args, train_events=len(train_ids), val_events=len(val_ids))
    config = _model_config(args)
    model = MIENRanker(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch, best_score, best_epoch, bad_epochs = 1, -float("inf"), 0, 0
    if args.resume:
        state_path = output_dir / "train_state.pt"
        if args.resume == "auto" and not state_path.exists():
            raise FileNotFoundError(state_path)
        state = torch.load(state_path if args.resume == "auto" else Path(args.resume), map_location="cpu")
        saved_config = state.get("model_config") or {}
        for key, expected in config.items():
            if key in saved_config and saved_config[key] != expected:
                raise ValueError(
                    f"Architecture changed for {key}: checkpoint={saved_config[key]!r}, current={expected!r}"
                )
        if state.get("protocol") != protocol:
            raise ValueError("Training protocol changed; resume from a checkpoint produced by the same configuration")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        restore_rng_state(state.get("rng_state"))
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state.get("best_score", -float("inf")))
        best_epoch = int(state.get("best_epoch", 0))
        bad_epochs = int(state.get("bad_epochs", 0))
        if (args.epochs > 0 and start_epoch > args.epochs) or bad_epochs >= args.patience:
            parser.error("The run has already reached its epoch limit or early-stopping criterion")

    history_path = output_dir / "history.csv"
    history_fields = [
        "epoch", "train_loss", "val_rmsd_hit_score", "val_top1_lt1", "val_top1_lt2",
        "val_top1_lt4", "val_top5_lt1", "val_top5_lt2", "val_top5_lt4",
        "val_mean_top1_rmsd", "val_mean_top5_rmsd", "val_ndcg5", "val_top1_carve",
        "val_top5_carve", "val_spearman", "best_score", "is_best", "seconds",
        "elapsed_seconds", "train_events", "hard_pairs", "mining_active", "val_ndcg1",
        "val_selection_score",
    ]
    history_exists = bool(args.resume) and history_path.exists()
    history_file = history_path.open("a" if history_exists else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(history_file, fieldnames=history_fields, restval="", extrasaction="ignore")
    if not history_exists:
        writer.writeheader()

    started = time.time()
    last_epoch = start_epoch - 1
    stopped_early = False
    epochs = count(start_epoch) if args.epochs <= 0 else range(start_epoch, args.epochs + 1)
    pointwise = args.ablation == "pointwise_carve_regression"
    graph_dir, pocket_dir = args.train_data_dir / "graphs", args.train_data_dir / "pockets"

    for epoch in epochs:
        last_epoch = epoch
        epoch_started = time.time()
        model.train()
        rng = np.random.default_rng(args.seed * 1000003 + epoch)
        event_order = list(train_ids)
        rng.shuffle(event_order)
        total_loss = 0.0
        total_events = 0
        hard_pairs = 0.0
        mining_active = (not pointwise) and args.mine_from > 0 and epoch >= args.mine_from

        for batch_start in range(0, len(event_order), args.batch_events):
            batch_ids = event_order[batch_start:batch_start + args.batch_events]
            selections = {
                event_id: rng.permutation(train_choices[event_id]).tolist()
                for event_id in batch_ids
            }
            selected_ids = [event_id for event_id in batch_ids if selections[event_id]]
            if not selected_ids:
                continue
            chunks = [
                selected_ids[index:index + args.microbatch_events]
                for index in range(0, len(selected_ids), args.microbatch_events)
            ]
            optimizer.zero_grad(set_to_none=True)
            chunk_losses: list[torch.Tensor] = []
            chunk_hard_pairs: list[torch.Tensor] = []
            for chunk in chunks:
                batch, targets, sizes, _ = load_selected_batch(
                    chunk,
                    selections,
                    graph_dir=graph_dir,
                    pocket_dir=pocket_dir,
                    device=device,
                    blind=True,
                    expected_split="train",
                    pack_cache=train_cache,
                    model_inputs_only=True,
                )
                output = model(batch)
                if pointwise:
                    loss = F.mse_loss(output["quality"], targets)
                else:
                    loss, hard = pose_ranking_loss(output["quality"], targets, sizes, mine=mining_active)
                    chunk_hard_pairs.append(hard)
                scaled_loss = loss * (len(chunk) / len(selected_ids))
                scaled_loss.backward()
                chunk_losses.append(loss.detach())
                total_events += len(chunk)
                del batch, targets, output, loss, scaled_loss
                if torch.cuda.is_available() and not args.no_empty_cache:
                    torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            batch_loss = 0.0
            for value, chunk in zip(torch.stack(chunk_losses).tolist(), chunks):
                batch_loss += value * len(chunk)
            total_loss += batch_loss
            if chunk_hard_pairs:
                hard_pairs += float(sum(torch.stack(chunk_hard_pairs).tolist()))

        metrics = _validation_metrics(
            model,
            val_ids,
            val_rows,
            graph_dir=args.val_data_dir / "graphs",
            pocket_dir=args.val_data_dir / "pockets",
            device=device,
            microbatch_events=args.microbatch_events,
            pack_cache=val_cache,
            empty_cache=not args.no_empty_cache,
        )
        selection_score = 0.625 * metrics["mean_ndcg_at_1"] + 0.375 * metrics["mean_ndcg_at_5"]
        improved = selection_score > best_score + 1e-6
        if improved:
            best_score, best_epoch, bad_epochs = selection_score, epoch, 0
            save_checkpoint(
                model,
                output_dir / "best.ckpt",
                seed=int(args.seed),
                epoch=epoch,
                best_epoch=epoch,
                best_score=float(selection_score),
                val_summary=metrics,
                objective=protocol["objective"],
                protocol=protocol,
                bad_epochs=0,
            )
        else:
            bad_epochs += 1

        history_row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, total_events),
            "val_rmsd_hit_score": metrics.get("rmsd_hit_score", ""),
            "val_top1_lt1": metrics.get("top1_lt1", ""),
            "val_top1_lt2": metrics.get("top1_lt2", ""),
            "val_top1_lt4": metrics.get("top1_lt4", ""),
            "val_top5_lt1": metrics.get("top5_lt1", ""),
            "val_top5_lt2": metrics.get("top5_lt2", ""),
            "val_top5_lt4": metrics.get("top5_lt4", ""),
            "val_mean_top1_rmsd": metrics.get("mean_top1_rmsd", ""),
            "val_mean_top5_rmsd": metrics.get("mean_top5_rmsd", ""),
            "val_ndcg5": metrics.get("mean_ndcg_at_5", ""),
            "val_top1_carve": metrics.get("mean_top1_carve", ""),
            "val_top5_carve": metrics.get("mean_top5_carve", ""),
            "val_spearman": metrics.get("mean_spearman", ""),
            "best_score": best_score,
            "is_best": int(improved),
            "seconds": time.time() - epoch_started,
            "elapsed_seconds": time.time() - started,
            "train_events": total_events,
            "hard_pairs": hard_pairs,
            "mining_active": int(mining_active),
            "val_ndcg1": metrics["mean_ndcg_at_1"],
            "val_selection_score": selection_score,
        }
        writer.writerow(history_row)
        history_file.flush()
        atomic_torch_save(
            {
                "protocol": protocol,
                "rng_state": capture_rng_state(),
                "epoch": epoch,
                "seed": int(args.seed),
                "model_config": model.config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
            },
            output_dir / "train_state.pt",
        )
        print(
            f"epoch {epoch:03d} loss={history_row['train_loss']:.4f} "
            f"selection={selection_score:.4f} "
            f"ndcg@1/5={metrics['mean_ndcg_at_1']:.4f}/{metrics['mean_ndcg_at_5']:.4f} "
            f"top1<1/2/4={metrics['top1_lt1']:.3f}/{metrics['top1_lt2']:.3f}/{metrics['top1_lt4']:.3f} "
            f"top5<1/2/4={metrics['top5_lt1']:.3f}/{metrics['top5_lt2']:.3f}/{metrics['top5_lt4']:.3f} "
            f"rho_carve={metrics['mean_spearman']:.3f} hard_pairs={hard_pairs:.0f} mining={mining_active}",
            flush=True,
        )
        if bad_epochs >= args.patience:
            stopped_early = True
            print(f"Early stopping at epoch {epoch} with patience {args.patience}", flush=True)
            break

    history_file.close()
    save_checkpoint(
        model,
        output_dir / "last.ckpt",
        seed=int(args.seed),
        epoch=last_epoch,
        best_epoch=best_epoch,
        best_score=float(best_score),
        bad_epochs=bad_epochs,
        stopped_early=stopped_early,
        objective=protocol["objective"],
        protocol=protocol,
    )
    summary = {
        "model": "Multiscale Interface Equivariant Network (MIEN)",
        "protocol": protocol,
        "model_config": model.config,
        "last_epoch": last_epoch,
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "stopped_early": stopped_early,
        "device": str(device),
        "checkpoint": str(output_dir / "best.ckpt"),
        "history": str(history_path),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
