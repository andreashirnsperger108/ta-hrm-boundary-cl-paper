from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


_LEGACY_HEAD_PREFIXES = (
    "boundary_heads.offset.",
    "boundary_heads.distance.",
    "frame_fusion.",
    "future_heads.",
    "reconstruction_head.",
    "contrastive_projection.",
)


def migrate_model_state_dict(state: dict[str, torch.Tensor]) -> tuple[dict, bool]:
    """Remove inactive legacy heads and rename the retained boundary head."""

    migrated: dict[str, torch.Tensor] = {}
    changed = False
    for key, value in state.items():
        if key.startswith(_LEGACY_HEAD_PREFIXES):
            changed = True
            continue
        if key.startswith("boundary_heads."):
            key = "boundary_head." + key.removeprefix("boundary_heads.")
            changed = True
        migrated[key] = value
    return migrated, changed


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer=None,
    epoch: int,
    config: dict,
    metrics: dict,
    scheduler=None,
    scaler=None,
    progress: dict | None = None,
    capture_rng: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "config": config,
        "metrics": metrics,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if progress is not None:
        payload["progress"] = progress
    if capture_rng:
        payload["rng_state"] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    # A runtime can disappear while Drive is being written. Replacing a complete
    # temporary file avoids leaving behind a partially serialized checkpoint.
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    device: str | torch.device = "cpu",
    *,
    restore_rng: bool = False,
) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model_state, migrated = migrate_model_state_dict(checkpoint["model_state_dict"])
    model.load_state_dict(model_state)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        if migrated:
            raise ValueError(
                "Legacy checkpoints with removed auxiliary heads cannot restore "
                "their optimizer state. Load them for evaluation or use "
                "--init-checkpoint for a fresh run."
            )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng and "rng_state" in checkpoint:
        rng_state = checkpoint["rng_state"]
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"].cpu())
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])
    return checkpoint


def load_model_initialization(
    path: str | Path,
    model,
    *,
    excluded_prefixes: tuple[str, ...] = (),
    device: str | torch.device = "cpu",
) -> dict:
    """Load compatible model weights without optimizer or recovery state."""

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    source_state, _ = migrate_model_state_dict(checkpoint["model_state_dict"])
    target_state = model.state_dict()
    expected_missing = {
        key
        for key in target_state
        if any(key.startswith(prefix) for prefix in excluded_prefixes)
    }
    filtered_state = {
        key: value
        for key, value in source_state.items()
        if not any(key.startswith(prefix) for prefix in excluded_prefixes)
    }
    unexpected_source = set(filtered_state) - set(target_state)
    if unexpected_source:
        raise ValueError(
            "Initialization checkpoint has unexpected model keys: "
            f"{sorted(unexpected_source)}"
        )
    missing_source = set(target_state) - set(filtered_state)
    if missing_source != expected_missing:
        raise ValueError(
            "Initialization checkpoint is not architecture-compatible. "
            f"Missing keys: {sorted(missing_source)}"
        )
    incompatible = model.load_state_dict(filtered_state, strict=False)
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError(
            "Initialization checkpoint could not be loaded cleanly. "
            f"Missing keys: {incompatible.missing_keys}; "
            f"unexpected keys: {incompatible.unexpected_keys}"
        )
    return checkpoint


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
