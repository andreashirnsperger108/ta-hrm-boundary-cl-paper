"""Adaptive TA-HRM with a separately trained halting controller."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ta_hrm.models.common import TAHRMConfig
from ta_hrm.models.reasoning import masked_stride_pool
from ta_hrm.models.ta_hrm import TAHRM


def _scatter_batch(value: Any, indices: torch.Tensor, batch_size: int) -> Any:
    """Restore active-sequence tensors to their original batch positions."""

    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value
        result = value.new_zeros((batch_size, *value.shape[1:]))
        return result.index_copy(0, indices, value)
    if isinstance(value, dict):
        return {key: _scatter_batch(item, indices, batch_size) for key, item in value.items()}
    return value


def _select_halted(outputs: list[dict], masks: list[torch.Tensor], key: str) -> Any:
    """Merge depth-specific outputs according to each sequence's halt depth."""

    first = outputs[0][key]
    if isinstance(first, dict):
        return {
            nested_key: _select_halted(
                [{nested_key: output[key][nested_key]} for output in outputs],
                masks,
                nested_key,
            )
            for nested_key in first
        }
    if not isinstance(first, torch.Tensor):
        return first
    result = torch.zeros_like(first)
    for output, mask in zip(outputs, masks):
        view = mask.view(mask.shape[0], *([1] * (first.ndim - 1)))
        result = result + output[key] * view.to(output[key].dtype)
    return result


class TAHRMACT(TAHRM):
    """TA-HRM plus an adaptive-computation Q-head.

    The publication protocol initializes this model from a trained TA-HRM
    checkpoint, freezes the complete backbone, and optimizes only ``q_head``.
    Consequently, halting decisions cannot alter the boundary representation.
    """

    def __init__(self, config: TAHRMConfig) -> None:
        if config.act_min_high_cycles < 1:
            raise ValueError("act_min_high_cycles must be positive.")
        if config.act_max_high_cycles < config.act_min_high_cycles:
            raise ValueError("act_max_high_cycles must be >= act_min_high_cycles.")
        if config.act_max_high_cycles != config.high_cycles:
            raise ValueError("act_max_high_cycles must equal the TA-HRM backbone depth.")
        if not 0.0 < config.act_halt_threshold < 1.0:
            raise ValueError("act_halt_threshold must be in (0, 1).")
        super().__init__(config)
        self.q_head = nn.Linear(config.d_model, 2)
        self.act_halt_threshold = config.act_halt_threshold
        self._q_head_only_training = False
        self.reset_q_head()

    def reset_q_head(self) -> None:
        """Start with a conservative controller that prefers continuing."""

        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5.0)

    def enable_q_head_only_training(self) -> None:
        """Freeze the backbone and expose only the Q-head to the optimizer."""

        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.q_head.parameters():
            parameter.requires_grad = True
        self._q_head_only_training = True
        self.train(self.training)

    def enable_backbone_training(self) -> None:
        """Train all boundary parameters while keeping the Q-head fixed."""

        for parameter in self.parameters():
            parameter.requires_grad = True
        for parameter in self.q_head.parameters():
            parameter.requires_grad = False
        self._q_head_only_training = False

    def train(self, mode: bool = True) -> "TAHRMACT":
        super().train(mode)
        if mode and getattr(self, "_q_head_only_training", False):
            for module in self.children():
                if module is not self.q_head:
                    module.eval()
            self.q_head.train(True)
        return self

    def _decode_segment(
        self,
        base: torch.Tensor,
        transition_mask: torch.Tensor,
        states: dict,
    ) -> dict:
        """Decode boundaries and predict halt versus continue for one depth."""

        output = super()._decode_segment(base, transition_mask, states)
        slow_weights = states["slow_mask"].unsqueeze(-1).to(states["high"].dtype)
        pooled_high = (states["high"] * slow_weights).sum(dim=1)
        pooled_high = pooled_high / slow_weights.sum(dim=1).clamp_min(1.0)
        # The frozen-backbone protocol makes this detach explicit and auditable.
        output["q_logits"] = self.q_head(pooled_high.detach()).float()
        return output

    def forward(
        self,
        motion: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        transition_mask: torch.Tensor | None = None,
        return_history: bool = False,
        task_id: str | None = None,
        force_full_depth: bool | None = None,
    ) -> dict:
        """Execute adaptive inference or cache every depth for Q-head training."""

        del task_id
        if transition_mask is None:
            transition_mask = frame_mask[:, :-1] & frame_mask[:, 1:]
        base = self.encode_motion(motion, frame_mask)
        full_depth_rollout = self.training if force_full_depth is None else force_full_depth
        batch_size = base.shape[0]
        active = torch.ones(batch_size, dtype=torch.bool, device=base.device)
        carry_low: torch.Tensor | None = None
        carry_high: torch.Tensor | None = None
        depth_outputs: list[dict] = []
        halt_masks: list[torch.Tensor] = []
        compute_depth = torch.zeros(batch_size, dtype=torch.long, device=base.device)

        for depth in range(1, self.config.act_max_high_cycles + 1):
            indices = torch.nonzero(active, as_tuple=False).flatten()
            if indices.numel() == 0:
                break
            active_before = active.clone()
            output, next_carry = self._forward_segment_from_base(
                base.index_select(0, indices),
                frame_mask.index_select(0, indices),
                transition_mask.index_select(0, indices),
                carry_low=None if carry_low is None else carry_low.index_select(0, indices),
                carry_high=None if carry_high is None else carry_high.index_select(0, indices),
                segment_index=depth,
                return_history=return_history,
            )
            full_output = _scatter_batch(output, indices, batch_size)
            full_output["active_mask"] = active_before

            halt_probability = torch.softmax(output["q_logits"], dim=-1)[:, 0]
            can_halt = depth >= self.config.act_min_high_cycles
            halt_active = (
                halt_probability > self.act_halt_threshold
                if can_halt
                else torch.zeros_like(halt_probability, dtype=torch.bool)
            )
            if full_depth_rollout and depth < self.config.act_max_high_cycles:
                halt_active = torch.zeros_like(halt_active)
            if depth == self.config.act_max_high_cycles:
                halt_active = torch.ones_like(halt_active)
            halt = torch.zeros_like(active)
            halt[indices] = halt_active
            full_output["halt_mask"] = halt
            depth_outputs.append(full_output)
            halt_masks.append(halt)
            compute_depth[indices] += 1

            pooled_base, _ = masked_stride_pool(base, frame_mask, self.config.slow_stride)
            if carry_low is None:
                carry_low = base.detach()
                carry_high = torch.zeros_like(pooled_base)
            carry_low = carry_low.index_copy(0, indices, next_carry[0])
            carry_high = carry_high.index_copy(0, indices, next_carry[1])
            active = active & ~halt

        tensor_keys = [
            key
            for key, value in depth_outputs[0].items()
            if isinstance(value, (torch.Tensor, dict))
            and key not in {"active_mask", "halt_mask", "state_residuals"}
        ]
        result = {key: _select_halted(depth_outputs, halt_masks, key) for key in tensor_keys}
        result.update(
            {
                "history": [],
                "depth_outputs": depth_outputs,
                "compute_depth": compute_depth,
                "mean_compute_depth": compute_depth.float().mean(),
                "full_depth_rollout": full_depth_rollout,
            }
        )
        return result
