from __future__ import annotations

import ctypes
import gc
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import torch

from ta_hrm.evaluation.metrics import (
    BoundaryEvent,
    EventMetricAccumulator,
    decode_batch,
    event_average_precision,
)
from ta_hrm.training.losses import (
    LossConfig,
    act_oracle_depths,
    act_q_loss_for_oracle_depths,
    combine_ta_hrm_loss,
    compute_ta_hrm_loss,
    compute_ta_hrm_loss_terms,
    loss_term_weights,
)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def release_training_memory(device: torch.device | None = None) -> None:
    """Return unused Python and glibc allocations to the host where possible."""

    del device
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (AttributeError, OSError):
            pass


def _shared_diagnostic_parameters(model) -> list[torch.nn.Parameter]:
    unwrapped = getattr(model, "module", model)
    modules = [
        getattr(unwrapped, name, None)
        for name in ("temporal", "reasoner", "transition")
    ]
    parameters = [
        parameter
        for module in modules
        if module is not None
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    return parameters or [parameter for parameter in model.parameters() if parameter.requires_grad]


def loss_gradient_norms(
    terms: dict[str, torch.Tensor],
    config: LossConfig,
    model,
) -> dict[str, dict[str, float]]:
    """Measure unweighted and weighted gradient norms on shared model parameters."""

    parameters = _shared_diagnostic_parameters(model)
    weights = loss_term_weights(config)
    diagnostics: dict[str, dict[str, float]] = {}
    for name, term in terms.items():
        weight = float(weights[name])
        if weight == 0 or not term.requires_grad:
            diagnostics[name] = {
                "weight": weight,
                "unweighted_norm": 0.0,
                "weighted_norm": 0.0,
            }
            continue
        gradients = torch.autograd.grad(
            term,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        squared_norm = sum(
            gradient.detach().float().square().sum()
            for gradient in gradients
            if gradient is not None
        )
        unweighted_norm = float(squared_norm.sqrt()) if not isinstance(squared_norm, int) else 0.0
        diagnostics[name] = {
            "weight": weight,
            "unweighted_norm": unweighted_norm,
            "weighted_norm": abs(weight) * unweighted_norm,
        }
    return diagnostics


def _gradient_vector(
    gradients: tuple[torch.Tensor | None, ...],
    parameters: list[torch.nn.Parameter],
) -> torch.Tensor:
    """Copy a deterministic flattened gradient vector to CPU."""

    chunks = [
        torch.zeros(parameter.numel(), dtype=torch.float32)
        if gradient is None
        else gradient.detach().float().cpu().flatten()
        for gradient, parameter in zip(gradients, parameters)
    ]
    return torch.cat(chunks) if chunks else torch.empty(0)


def _pairwise_gradient_cosines(
    vectors: list[torch.Tensor],
) -> dict[str, float]:
    cosines: dict[str, float] = {}
    for left in range(len(vectors)):
        for right in range(left + 1, len(vectors)):
            denominator = vectors[left].norm() * vectors[right].norm()
            value = (
                0.0
                if float(denominator) == 0.0
                else float(torch.dot(vectors[left], vectors[right]) / denominator)
            )
            cosines[f"segment_{left + 1}_vs_{right + 1}"] = value
    return cosines


def depth_diagnostics(
    model,
    batch: dict,
    loss_config: LossConfig,
) -> dict:
    """Compare supervised-depth gradients at one deterministic parameter state."""

    unwrapped = getattr(model, "module", model)
    parameters = _shared_diagnostic_parameters(model)
    was_training = model.training
    model.eval()
    try:
        segments: list[dict] = []
        carry = None
        for segment_index in range(1, int(unwrapped.config.high_cycles) + 1):
            segment, carry = unwrapped.forward_supervision_segment(
                batch["motion"],
                batch["frame_mask"],
                transition_mask=batch["transition_mask"],
                carry=carry,
                segment_index=segment_index,
            )
            segments.append(segment)
        vectors: list[torch.Tensor] = []
        residuals: dict[str, dict[str, float]] = {}
        for index, segment in enumerate(segments):
            terms = compute_ta_hrm_loss_terms(segment, batch, loss_config)
            loss, _ = combine_ta_hrm_loss(terms, loss_config)
            gradients = torch.autograd.grad(
                loss,
                parameters,
                retain_graph=index < len(segments) - 1,
                allow_unused=True,
            )
            vectors.append(_gradient_vector(gradients, parameters))
            residuals[f"segment_{index + 1}"] = {
                name: float(value)
                for name, value in segment["state_residuals"].items()
            }
        return {
            "state_residuals": residuals,
            "gradient_norms": {
                f"segment_{index + 1}": float(vector.norm())
                for index, vector in enumerate(vectors)
            },
            "gradient_cosines": _pairwise_gradient_cosines(vectors),
        }
    finally:
        model.train(was_training)


def train_epoch(
    model,
    loader,
    optimizer,
    device: torch.device,
    loss_config: LossConfig,
    *,
    gradient_accumulation: int = 1,
    gradient_clip: float = 0.25,
    amp: bool = True,
    scheduler=None,
    task_id: str | None = None,
    scaler=None,
    start_step: int = 0,
    initial_sums: dict[str, float] | None = None,
    initial_batches: int = 0,
    step_offset: int = 0,
    memory_cleanup_interval: int = 0,
    gradient_diagnostics_interval: int = 0,
    progress_callback: Callable[[int, int, dict[str, float], int, bool, object], None]
    | None = None,
    gradient_diagnostics_callback: Callable[[int, dict[str, dict[str, float]]], None]
    | None = None,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums: dict[str, float] = dict(initial_sums or {})
    batches = int(initial_batches)
    use_amp = amp and device.type == "cuda"
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_steps = step_offset + len(loader)
    first_processed_step = step_offset + start_step + 1
    for relative_step, raw_batch in enumerate(loader, start=1):
        if relative_step <= start_step:
            continue
        step = step_offset + relative_step
        batch = move_batch(raw_batch, device)
        with _autocast(device, use_amp):
            output = model(
                batch["motion"],
                batch["frame_mask"],
                transition_mask=batch["transition_mask"],
                task_id=task_id,
            )
            terms = compute_ta_hrm_loss_terms(output, batch, loss_config)
            loss, details = combine_ta_hrm_loss(terms, loss_config)
            scaled_loss = loss / gradient_accumulation
        if gradient_diagnostics_interval > 0 and (
            step == first_processed_step or step % gradient_diagnostics_interval == 0
        ):
            diagnostics = loss_gradient_norms(terms, loss_config, model)
            if gradient_diagnostics_callback is not None:
                gradient_diagnostics_callback(step, diagnostics)
        scaler.scale(scaled_loss).backward()
        did_update = step % gradient_accumulation == 0 or step == total_steps
        if did_update:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
        for key, value in details.items():
            sums[key] = sums.get(key, 0.0) + value
        batches += 1
        if progress_callback is not None:
            progress_callback(step, total_steps, sums, batches, did_update, scaler)
        del batch, output, terms, loss, scaled_loss, details
        if memory_cleanup_interval > 0 and step % memory_cleanup_interval == 0:
            release_training_memory(device)
    return {key: value / max(batches, 1) for key, value in sums.items()}


def train_epoch_wang(
    model,
    loader,
    optimizer,
    device: torch.device,
    loss_config: LossConfig,
    *,
    supervision_segments: int,
    gradient_clip: float = 0.25,
    amp: bool = True,
    scheduler=None,
    task_id: str | None = None,
    scaler=None,
    start_step: int = 0,
    initial_sums: dict[str, float] | None = None,
    initial_batches: int = 0,
    step_offset: int = 0,
    memory_cleanup_interval: int = 0,
    gradient_diagnostics_interval: int = 0,
    progress_callback: Callable[[int, int, dict[str, float], int, bool, object], None]
    | None = None,
    depth_diagnostics_callback: Callable[[int, dict], None] | None = None,
) -> dict[str, float]:
    """Apply one optimizer step after every Wang-supervised high cycle."""

    if supervision_segments < 1:
        raise ValueError("supervision_segments must be positive.")
    unwrapped = getattr(model, "module", model)
    if not hasattr(unwrapped, "forward_supervision_segment"):
        raise TypeError("Wang supervision requires a TA-HRM model.")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums: dict[str, float] = dict(initial_sums or {})
    batches = int(initial_batches)
    use_amp = amp and device.type == "cuda"
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_steps = step_offset + len(loader)
    first_processed_step = step_offset + start_step + 1
    for relative_step, raw_batch in enumerate(loader, start=1):
        if relative_step <= start_step:
            continue
        step = step_offset + relative_step
        batch = move_batch(raw_batch, device)
        carry = None
        segment_details: list[dict[str, float]] = []
        record_diagnostics = gradient_diagnostics_interval > 0 and (
            step == first_processed_step or step % gradient_diagnostics_interval == 0
        )
        diagnostics = (
            depth_diagnostics(model, batch, loss_config)
            if record_diagnostics
            else None
        )
        optimal_depth = None
        if loss_config.act_q_weight > 0.0:
            # Oracle labels require all candidate depths. This rollout carries no
            # gradients; the following sequential passes perform the updates.
            with torch.no_grad(), _autocast(device, use_amp):
                oracle_output = model(
                    batch["motion"],
                    batch["frame_mask"],
                    transition_mask=batch["transition_mask"],
                    task_id=task_id,
                    force_full_depth=True,
                )
                optimal_depth = act_oracle_depths(
                    oracle_output["depth_outputs"], batch, loss_config
                )
            del oracle_output

        for segment_index in range(1, supervision_segments + 1):
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                output, carry = unwrapped.forward_supervision_segment(
                    batch["motion"],
                    batch["frame_mask"],
                    transition_mask=batch["transition_mask"],
                    carry=carry,
                    task_id=task_id,
                    segment_index=segment_index,
                )
                terms = compute_ta_hrm_loss_terms(output, batch, loss_config)
                if optimal_depth is not None:
                    terms["act_q_loss"] = act_q_loss_for_oracle_depths(
                        output["q_logits"],
                        optimal_depth,
                        segment_index=segment_index - 1,
                    )
                loss, details = combine_ta_hrm_loss(terms, loss_config)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            segment_details.append(details)
            del output, terms, loss, details

        averaged_details = {
            key: sum(details[key] for details in segment_details)
            / supervision_segments
            for key in segment_details[0]
        }
        for key, value in averaged_details.items():
            sums[key] = sums.get(key, 0.0) + value
        batches += 1

        if diagnostics is not None and depth_diagnostics_callback is not None:
            depth_diagnostics_callback(step, diagnostics)
        if progress_callback is not None:
            progress_callback(step, total_steps, sums, batches, True, scaler)

        del batch, carry, segment_details, averaged_details, diagnostics, optimal_depth
        if memory_cleanup_interval > 0 and step % memory_cleanup_interval == 0:
            release_training_memory(device)

    optimizer.zero_grad(set_to_none=True)
    return {key: value / max(batches, 1) for key, value in sums.items()}


@torch.inference_mode()
def evaluate(
    model,
    loader,
    device: torch.device,
    loss_config: LossConfig,
    *,
    threshold: float,
    min_distance: int,
    tolerances: tuple[int, ...],
    task_id: str | None = None,
    force_full_depth: bool | None = None,
) -> dict[str, float | int]:
    model.eval()
    accumulator = EventMetricAccumulator(tolerances)
    all_predictions: list[list[BoundaryEvent]] = []
    all_targets: list[list[float]] = []
    loss_sum = 0.0
    compute_depth_sum = 0.0
    compute_sequences = 0
    compute_depth_counts: dict[int, int] = {}
    batches = 0
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        forward_kwargs = {
            "transition_mask": batch["transition_mask"],
            "task_id": task_id,
        }
        if force_full_depth is not None:
            forward_kwargs["force_full_depth"] = force_full_depth
        output = model(batch["motion"], batch["frame_mask"], **forward_kwargs)
        _, details = compute_ta_hrm_loss(output, batch, loss_config)
        predictions = decode_batch(
            output["boundary_logits"],
            None,
            batch["transition_mask"],
            threshold=threshold,
            min_distance=min_distance,
        )
        for row, sequence_predictions in enumerate(predictions):
            targets = torch.nonzero(
                batch["boundary_hard"][row].bool()
                & batch["transition_mask"][row],
                as_tuple=False,
            ).flatten().float().tolist()
            accumulator.update(sequence_predictions, targets)
            all_predictions.append(sequence_predictions)
            all_targets.append(targets)
        loss_sum += details["loss"]
        if "compute_depth" in output:
            compute_depth = output["compute_depth"]
            compute_depth_sum += float(compute_depth.sum().item())
            compute_sequences += int(compute_depth.numel())
            unique_steps, counts = torch.unique(compute_depth, return_counts=True)
            for depth, count in zip(unique_steps.tolist(), counts.tolist()):
                compute_depth_counts[int(depth)] = (
                    compute_depth_counts.get(int(depth), 0) + int(count)
                )
        batches += 1
    metrics = accumulator.compute()
    metrics["loss"] = loss_sum / max(batches, 1)
    if compute_sequences:
        metrics["mean_high_cycles"] = compute_depth_sum / compute_sequences
        for depth, count in sorted(compute_depth_counts.items()):
            metrics[f"fraction_{depth}_cycles"] = count / compute_sequences
    for tolerance in tolerances:
        metrics[f"ap@{tolerance}"] = event_average_precision(
            all_predictions, all_targets, tolerance
        )
    return metrics
