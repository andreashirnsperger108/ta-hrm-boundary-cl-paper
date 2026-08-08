from __future__ import annotations

import torch

from ta_hrm.evaluation.metrics import (
    EventMetricAccumulator,
    decode_batch,
    event_average_precision,
)
from ta_hrm.training.engine import move_batch


@torch.inference_mode()
def cache_validation_outputs(
    model,
    loader,
    device: torch.device,
    *,
    use_offsets: bool = False,
) -> list[dict]:
    model.eval()
    cached = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        output = model(
            batch["motion"],
            batch["frame_mask"],
            transition_mask=batch["transition_mask"],
        )
        cached.append(
            {
                "logits": output["boundary_logits"].cpu(),
                "offsets": (
                    output.get("offsets", None).cpu()
                    if use_offsets and output.get("offsets") is not None
                    else None
                ),
                "transition_mask": batch["transition_mask"].cpu(),
                "boundary_hard": batch["boundary_hard"].cpu(),
            }
        )
    return cached


def score_cached_decoder(
    cached: list[dict],
    *,
    threshold: float,
    min_distance: int,
    tolerance: int,
) -> dict[str, float | int]:
    accumulator = EventMetricAccumulator((tolerance,))
    for batch in cached:
        decoded = decode_batch(
            batch["logits"],
            batch["offsets"],
            batch["transition_mask"],
            threshold=threshold,
            min_distance=min_distance,
        )
        for row, predictions in enumerate(decoded):
            targets = torch.nonzero(
                batch["boundary_hard"][row].bool()
                & batch["transition_mask"][row],
                as_tuple=False,
            ).flatten().float().tolist()
            accumulator.update(predictions, targets)
    return accumulator.compute()


def score_cached_decoder_tolerances(
    cached: list[dict],
    *,
    threshold: float,
    min_distance: int,
    tolerances: tuple[int, ...],
) -> dict[str, float | int]:
    """Score one cached decoder policy at all locked event tolerances."""

    accumulator = EventMetricAccumulator(tolerances)
    all_predictions = []
    all_targets = []
    for batch in cached:
        decoded = decode_batch(
            batch["logits"],
            batch["offsets"],
            batch["transition_mask"],
            threshold=threshold,
            min_distance=min_distance,
        )
        for row, predictions in enumerate(decoded):
            targets = torch.nonzero(
                batch["boundary_hard"][row].bool()
                & batch["transition_mask"][row],
                as_tuple=False,
            ).flatten().float().tolist()
            accumulator.update(predictions, targets)
            all_predictions.append(predictions)
            all_targets.append(targets)
    metrics = accumulator.compute()
    for tolerance in tolerances:
        metrics[f"ap@{tolerance}"] = event_average_precision(
            all_predictions,
            all_targets,
            tolerance,
        )
    return metrics


def calibrate_decoder(
    cached: list[dict],
    *,
    thresholds: tuple[float, ...],
    min_distances: tuple[int, ...],
    tolerance: int,
) -> tuple[dict, list[dict]]:
    rows = []
    for threshold in thresholds:
        for min_distance in min_distances:
            metrics = score_cached_decoder(
                cached,
                threshold=threshold,
                min_distance=min_distance,
                tolerance=tolerance,
            )
            rows.append(
                {
                    "threshold": threshold,
                    "min_distance": min_distance,
                    **metrics,
                }
            )
    best = max(
        rows,
        key=lambda row: (
            row[f"f1@{tolerance}"],
            row[f"precision@{tolerance}"],
            -row["mean_boundary_count_error"],
        ),
    )
    return best, rows
