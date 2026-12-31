"""Train the three-seed MIEN ensemble with one reproducible protocol."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .training import ABLATIONS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data-dir", type=Path, required=True)
    parser.add_argument("--val-data-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--pocket-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-events", type=int, default=128)
    parser.add_argument("--microbatch-events", type=int, default=16)
    parser.add_argument("--mine-from", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ram-cache", action="store_true")
    parser.add_argument("--no-empty-cache", action="store_true")
    return parser


def _subprocess_environment() -> dict[str, str]:
    env = os.environ.copy()
    source_root = Path(__file__).resolve().parents[2]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(source_root) + (os.pathsep + existing if existing else "")
    return env


def _run_seed(args: argparse.Namespace, seed: int, env: dict[str, str]) -> dict[str, object]:
    seed_dir = args.out_root / f"seed{seed}"
    checkpoint = seed_dir / "best.ckpt"
    summary_path = seed_dir / "train_summary.json"
    state_path = seed_dir / "train_state.pt"
    if checkpoint.exists() and summary_path.exists():
        print(f"seed {seed}: completed checkpoint found, skipping", flush=True)
        return {"seed": seed, "status": "completed", "checkpoint": str(checkpoint)}
    if not state_path.exists() and seed_dir.exists() and any(seed_dir.iterdir()):
        raise RuntimeError(
            f"Seed directory {seed_dir} contains partial output without train_state.pt; "
            "inspect or move it before resuming"
        )

    command = [
        sys.executable,
        "-m",
        "mien.training",
        "--train-data-dir",
        str(args.train_data_dir),
        "--val-data-dir",
        str(args.val_data_dir),
        "--out-dir",
        str(seed_dir),
        "--ablation",
        args.ablation,
        "--seed",
        str(seed),
        "--num-layers",
        str(args.num_layers),
        "--pocket-layers",
        str(args.pocket_layers),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--batch-events",
        str(args.batch_events),
        "--microbatch-events",
        str(args.microbatch_events),
        "--mine-from",
        str(args.mine_from),
        "--device",
        str(args.device),
    ]
    if args.ram_cache:
        command.append("--ram-cache")
    if args.no_empty_cache:
        command.append("--no-empty-cache")
    if state_path.exists():
        command.extend(["--resume", "auto"])
        print(f"seed {seed}: resuming from {state_path}", flush=True)
    else:
        print(f"seed {seed}: starting training", flush=True)
    subprocess.run(command, check=True, env=env)
    return {"seed": seed, "status": "finished", "checkpoint": str(checkpoint)}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        raise SystemExit("--seeds must contain unique non-negative integers")
    args.out_root = args.out_root.resolve()
    args.out_root.mkdir(parents=True, exist_ok=True)
    env = _subprocess_environment()
    runs = [_run_seed(args, seed, env) for seed in args.seeds]
    manifest = {
        "model": "Multiscale Interface Equivariant Network (MIEN)",
        "seeds": list(args.seeds),
        "ablation": args.ablation,
        "ensemble_rule": "unweighted mean of candidate-level raw scores",
        "runs": runs,
    }
    (args.out_root / "ensemble_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
