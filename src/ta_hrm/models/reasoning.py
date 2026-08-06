from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ta_hrm.models.layers import RMSNorm, WangAttentionMLPBlock


def masked_stride_pool(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, length, dim = x.shape
    padded_length = ((length + stride - 1) // stride) * stride
    pad = padded_length - length
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        valid_mask = F.pad(valid_mask, (0, pad), value=False)
    blocks = x.view(batch, padded_length // stride, stride, dim)
    masks = valid_mask.view(batch, padded_length // stride, stride)
    weights = masks.unsqueeze(-1).to(x.dtype)
    pooled = (blocks * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
    pooled_mask = masks.any(dim=2)
    return pooled * pooled_mask.unsqueeze(-1), pooled_mask


def repeat_to_frames(x: torch.Tensor, target_length: int, stride: int) -> torch.Tensor:
    return x.repeat_interleave(stride, dim=1)[:, :target_length]


def _relative_state_residual(
    previous: torch.Tensor,
    current: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the mean per-sample fixed-point residual on valid positions."""

    weights = valid_mask.unsqueeze(-1).to(current.dtype)
    difference = ((current - previous) * weights).float().flatten(1).norm(dim=1)
    scale = (current * weights).float().flatten(1).norm(dim=1).clamp_min(1e-8)
    return (difference / scale).mean().detach()


class FastSlowReasoner(nn.Module):
    """Shared-weight fast/slow recurrent refinement on two temporal resolutions."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        ff_dim: int,
        dropout: float,
        *,
        slow_stride: int,
        high_cycles: int,
        low_steps: int,
        attention_window: int | None,
    ) -> None:
        super().__init__()
        if min(slow_stride, high_cycles, low_steps) < 1:
            raise ValueError("slow_stride, high_cycles, and low_steps must be positive.")
        self.slow_stride = slow_stride
        self.high_cycles = high_cycles
        self.low_steps = low_steps
        self.low_block = WangAttentionMLPBlock(
            d_model,
            nhead,
            ff_dim,
            dropout,
            attention_window=attention_window,
        )
        self.high_block = WangAttentionMLPBlock(
            d_model,
            nhead,
            ff_dim,
            dropout,
            attention_window=None,
        )
        self.low_norm = RMSNorm(d_model)
        self.high_norm = RMSNorm(d_model)
        self.feedback_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

    def forward(
        self,
        base: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        cycles: int | None = None,
        initial_low: torch.Tensor | None = None,
        initial_high: torch.Tensor | None = None,
        one_step_gradient: bool = False,
        return_history: bool = False,
    ) -> dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]]]:
        pooled_base, slow_mask = masked_stride_pool(base, frame_mask, self.slow_stride)
        low = base if initial_low is None else initial_low
        high = torch.zeros_like(pooled_base) if initial_high is None else initial_high
        history: list[tuple[torch.Tensor, torch.Tensor]] = []
        active_cycles = self.high_cycles if cycles is None else cycles

        if one_step_gradient:
            # Wang et al.'s one-step approximation: all recurrent updates except
            # the final L/H update are equilibrium refinement without autograd.
            with torch.no_grad():
                for high_step in range(active_cycles):
                    feedback = repeat_to_frames(high, base.shape[1], self.slow_stride)
                    gate = self.feedback_gate(torch.cat([low, feedback], dim=-1))
                    low_updates = (
                        self.low_steps - 1
                        if high_step == active_cycles - 1
                        else self.low_steps
                    )
                    for _ in range(low_updates):
                        low_input = base + low + gate * feedback
                        low = self.low_norm(self.low_block(low_input, frame_mask))
                        low = low * frame_mask.unsqueeze(-1)
                    if high_step < active_cycles - 1:
                        pooled_low, _ = masked_stride_pool(low, frame_mask, self.slow_stride)
                        high_input = pooled_base + high + pooled_low
                        high = self.high_norm(self.high_block(high_input, slow_mask))
                        high = high * slow_mask.unsqueeze(-1)

            low = low.detach()
            high = high.detach()
            previous_low = low
            previous_high = high
            feedback = repeat_to_frames(high, base.shape[1], self.slow_stride)
            gate = self.feedback_gate(torch.cat([low, feedback], dim=-1))
            low_input = base + low + gate * feedback
            low = self.low_norm(self.low_block(low_input, frame_mask))
            low = low * frame_mask.unsqueeze(-1)
            pooled_low, _ = masked_stride_pool(low, frame_mask, self.slow_stride)
            high_input = pooled_base + high + pooled_low
            high = self.high_norm(self.high_block(high_input, slow_mask))
            high = high * slow_mask.unsqueeze(-1)
            one_step_residuals = {
                "low": _relative_state_residual(
                    previous_low, low, frame_mask
                ),
                "high": _relative_state_residual(
                    previous_high, high, slow_mask
                ),
            }
            if return_history:
                history.append((low, high))
        else:
            one_step_residuals = {}
            for _ in range(active_cycles):
                feedback = repeat_to_frames(high, base.shape[1], self.slow_stride)
                gate = self.feedback_gate(torch.cat([low, feedback], dim=-1))
                for _ in range(self.low_steps):
                    low_input = base + low + gate * feedback
                    low = self.low_norm(self.low_block(low_input, frame_mask))
                    low = low * frame_mask.unsqueeze(-1)
                pooled_low, _ = masked_stride_pool(low, frame_mask, self.slow_stride)
                high_input = pooled_base + high + pooled_low
                high = self.high_norm(self.high_block(high_input, slow_mask))
                high = high * slow_mask.unsqueeze(-1)
                if return_history:
                    history.append((low, high))
        high_up = repeat_to_frames(high, base.shape[1], self.slow_stride)
        return {
            "low": low,
            "high": high,
            "high_up": high_up * frame_mask.unsqueeze(-1),
            "slow_mask": slow_mask,
            "history": history,
            "one_step_residuals": one_step_residuals,
        }
