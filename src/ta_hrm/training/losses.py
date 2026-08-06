from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def quality_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    modulation = (targets - probabilities).abs().pow(gamma)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return masked_mean(alpha_factor * modulation * bce, mask)


def per_sample_quality_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    modulation = (targets - probabilities).abs().pow(gamma)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    values = alpha_factor * modulation * bce
    weights = mask.to(values.dtype)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def per_sample_balanced_quality_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
    positive_threshold: float,
) -> torch.Tensor:
    """Boundary-sensitive per-sequence quality for ACT depth selection.

    Positive boundary neighbourhoods and background frames contribute equally
    whenever both are present. This prevents the ACT oracle from preferring a
    depth merely because it predicts the majority background class well.
    """

    probabilities = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    modulation = (targets - probabilities).abs().pow(gamma)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    values = alpha_factor * modulation * bce

    positive = mask & (targets >= positive_threshold)
    negative = mask & ~positive
    positive_count = positive.sum(dim=1)
    negative_count = negative.sum(dim=1)
    positive_mean = (values * positive).sum(dim=1) / positive_count.clamp_min(1)
    negative_mean = (values * negative).sum(dim=1) / negative_count.clamp_min(1)
    both = (positive_count > 0) & (negative_count > 0)
    return torch.where(
        both,
        0.5 * (positive_mean + negative_mean),
        torch.where(positive_count > 0, positive_mean, negative_mean),
    )


@dataclass(frozen=True)
class LossConfig:
    focal_alpha: float = 0.5
    focal_gamma: float = 2.0
    boundary_weight: float = 1.0
    act_q_weight: float = 0.0
    act_compute_penalty: float = 0.01
    act_oracle_positive_threshold: float = 0.10


def loss_config_from_dict(values: dict) -> LossConfig:
    """Build the active loss configuration while accepting legacy run files."""

    allowed = {field.name for field in fields(LossConfig)}
    return LossConfig(**{key: value for key, value in values.items() if key in allowed})


def act_oracle_depths(
    segments: list[dict],
    batch: dict,
    config: LossConfig,
) -> torch.Tensor:
    """Return zero-based cost-adjusted oracle depths for every sequence."""

    if config.act_compute_penalty < 0:
        raise ValueError("act_compute_penalty must be non-negative.")
    if not 0.0 < config.act_oracle_positive_threshold <= 1.0:
        raise ValueError("act_oracle_positive_threshold must be in (0, 1].")
    per_depth = torch.stack(
        [
            per_sample_balanced_quality_focal_loss(
                segment["boundary_logits"],
                batch["boundary_heatmap"],
                batch["transition_mask"] & segment["active_mask"].unsqueeze(-1),
                alpha=config.focal_alpha,
                gamma=config.focal_gamma,
                positive_threshold=config.act_oracle_positive_threshold,
            )
            for segment in segments
        ]
    )
    base_scale = per_depth[0].detach().clamp_min(1e-6)
    cycle_cost = torch.arange(
        len(segments),
        device=per_depth.device,
        dtype=per_depth.dtype,
    ).unsqueeze(1)
    objective = per_depth.detach() + (
        config.act_compute_penalty * base_scale.unsqueeze(0) * cycle_cost
    )
    return objective.argmin(dim=0)


def act_q_loss(
    segments: list[dict],
    batch: dict,
    config: LossConfig,
) -> torch.Tensor:
    """Supervise halt/continue from the best cost-adjusted boundary depth."""

    optimal_depth = act_oracle_depths(segments, batch, config)

    losses = []
    for index, segment in enumerate(segments):
        active = segment["active_mask"]
        supervised = active & (index <= optimal_depth)
        if not supervised.any():
            continue
        losses.append(
            act_q_loss_for_oracle_depths(
                segment["q_logits"],
                optimal_depth,
                segment_index=index,
                active=active,
            )
        )
    if not losses:
        return batch["motion"].sum() * 0.0
    return torch.stack(losses).mean()


def act_q_loss_for_oracle_depths(
    q_logits: torch.Tensor,
    optimal_depth: torch.Tensor,
    *,
    segment_index: int,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the halt/continue oracle to one sequential ACT segment."""

    if active is None:
        active = torch.ones_like(optimal_depth, dtype=torch.bool)
    supervised = active & (segment_index <= optimal_depth)
    if not supervised.any():
        return q_logits.sum() * 0.0
    target = (segment_index < optimal_depth[supervised]).long()
    return F.cross_entropy(q_logits[supervised], target)


def compute_ta_hrm_loss_terms(
    output: dict,
    batch: dict,
    config: LossConfig,
) -> dict[str, torch.Tensor]:
    if output.get("depth_outputs"):
        segment_terms = []
        for segment in output["depth_outputs"]:
            active = segment["active_mask"]
            supervised_batch = dict(batch)
            supervised_batch["transition_mask"] = (
                batch["transition_mask"] & active.unsqueeze(-1)
            )
            segment_terms.append(
                compute_ta_hrm_loss_terms(
                    {key: value for key, value in segment.items() if key != "depth_outputs"},
                    supervised_batch,
                    config,
                )
            )
        segment_weights = torch.stack(
            [
                segment["active_mask"].sum().to(
                    segment_terms[0]["boundary_loss"].dtype
                )
                for segment in output["depth_outputs"]
            ]
        )
        segment_weights = segment_weights / segment_weights.sum().clamp_min(1.0)
        averaged = {
            name: sum(
                weight * terms[name]
                for weight, terms in zip(segment_weights, segment_terms)
            )
            for name in segment_terms[0]
        }
        q_loss_enabled = (
            config.act_q_weight > 0.0
            and output.get("full_depth_rollout", False)
        )
        averaged["act_q_loss"] = (
            act_q_loss(output["depth_outputs"], batch, config)
            if q_loss_enabled
            else averaged["boundary_loss"].detach() * 0.0
        )
        return averaged

    boundary = quality_focal_loss(
        output["boundary_logits"],
        batch["boundary_heatmap"],
        batch["transition_mask"],
        alpha=config.focal_alpha,
        gamma=config.focal_gamma,
    )
    zero = boundary.detach() * 0.0
    return {
        "boundary_loss": boundary,
        "act_q_loss": zero,
    }


def loss_term_weights(config: LossConfig) -> dict[str, float]:
    return {
        "boundary_loss": config.boundary_weight,
        "act_q_loss": config.act_q_weight,
    }


def combine_ta_hrm_loss(
    terms: dict[str, torch.Tensor],
    config: LossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = loss_term_weights(config)
    total = sum(weights[name] * value for name, value in terms.items())
    details = {"loss": float(total.detach())}
    details.update({name: float(value.detach()) for name, value in terms.items()})
    return total, details


def compute_ta_hrm_loss(
    output: dict,
    batch: dict,
    config: LossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    terms = compute_ta_hrm_loss_terms(output, batch, config)
    return combine_ta_hrm_loss(terms, config)
