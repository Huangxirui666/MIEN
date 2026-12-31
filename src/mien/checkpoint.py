"""Checkpoint serialization and validation for MIEN pose rankers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .model import MIENRanker, model_from_config
from .runtime import atomic_torch_save


CHECKPOINT_FORMAT_VERSION = 1


def _load_payload(path: str | Path, *, map_location: str | torch.device) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Not a MIEN checkpoint: {path}")
    return payload


def save_checkpoint(
    model: MIENRanker,
    path: str | Path,
    **metadata: Any,
) -> None:
    """Atomically save model weights, architecture configuration, and metadata."""
    payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "state_dict": model.state_dict(),
        "model_config": model.config,
        "metadata": metadata,
    }
    atomic_torch_save(payload, path)


def load_checkpoint(
    model: MIENRanker | None,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[MIENRanker, dict[str, Any]]:
    """Load a MIEN checkpoint, including checkpoints saved by the frozen study."""
    payload = _load_payload(path, map_location=map_location)
    if model is None:
        model = model_from_config(payload.get("model_config", {}))
    model.load_state_dict(payload["state_dict"], strict=True)
    metadata = dict(payload.get("metadata", {}))
    metadata.setdefault("model_config", dict(payload.get("model_config", {})))
    return model, metadata


def checkpoint_architecture(path: str | Path) -> dict[str, Any]:
    """Read architecture configuration without loading a model instance."""
    payload = _load_payload(path, map_location="cpu")
    return dict(payload.get("model_config", {}))
