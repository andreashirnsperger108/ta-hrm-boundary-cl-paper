"""Fixed-compute TA-HRM backbone with Wang-style recurrent supervision."""

from __future__ import annotations

import torch

from ta_hrm.models.common import BoundaryModelBase, TAHRMConfig
from ta_hrm.models.reasoning import FastSlowReasoner


class TAHRM(BoundaryModelBase):
    """Temporally Aware Hierarchical Reasoning Model for motion boundaries.

    A high cycle contains ``low_steps`` fast refinements followed by one slow
    update. Training may supervise every high cycle sequentially, while
    inference always executes the configured fixed number of high cycles.
    """

    def __init__(self, config: TAHRMConfig) -> None:
        super().__init__(config)
        self.reasoner = FastSlowReasoner(
            config.d_model,
            config.nhead,
            config.ff_dim,
            config.dropout,
            slow_stride=config.slow_stride,
            high_cycles=config.high_cycles,
            low_steps=config.low_steps,
            attention_window=config.attention_window,
        )

    def _decode_segment(
        self,
        base: torch.Tensor,
        transition_mask: torch.Tensor,
        states: dict,
    ) -> dict:
        """Decode one supervised reasoning depth into boundary logits."""

        transitions = self.transition(
            base,
            states["low"],
            states["high_up"],
            transition_mask,
        )
        output = self.boundary_head(transitions)
        output.update(
            {
                "transition_features": transitions,
                "low_state": states["low"],
                "high_state": states["high"],
                "high_up": states["high_up"],
                "history": states["history"],
            }
        )
        return output

    def _forward_segment_from_base(
        self,
        base: torch.Tensor,
        frame_mask: torch.Tensor,
        transition_mask: torch.Tensor,
        *,
        carry_low: torch.Tensor | None,
        carry_high: torch.Tensor | None,
        segment_index: int,
        return_history: bool = False,
    ) -> tuple[dict, tuple[torch.Tensor, torch.Tensor]]:
        """Run one high cycle and detach its recurrent carry for the next depth."""

        states = self.reasoner(
            base,
            frame_mask,
            cycles=1,
            initial_low=carry_low,
            initial_high=carry_high,
            one_step_gradient=True,
            return_history=return_history,
        )
        output = self._decode_segment(base, transition_mask, states)
        output["supervision_depth"] = segment_index
        output["state_residuals"] = states["one_step_residuals"]
        carry = (states["low"].detach(), states["high"].detach())
        return output, carry

    def forward_supervision_segment(
        self,
        motion: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        transition_mask: torch.Tensor | None = None,
        carry: tuple[torch.Tensor, torch.Tensor] | None = None,
        task_id: str | None = None,
        segment_index: int = 1,
    ) -> tuple[dict, tuple[torch.Tensor, torch.Tensor]]:
        """Re-encode a batch and execute one Wang-style supervision segment."""

        del task_id  # Task identity never changes the shared boundary model.
        if transition_mask is None:
            transition_mask = frame_mask[:, :-1] & frame_mask[:, 1:]
        base = self.encode_motion(motion, frame_mask)
        carry_low, carry_high = (None, None) if carry is None else carry
        return self._forward_segment_from_base(
            base,
            frame_mask,
            transition_mask,
            carry_low=carry_low,
            carry_high=carry_high,
            segment_index=segment_index,
        )

    def forward(
        self,
        motion: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        transition_mask: torch.Tensor | None = None,
        return_history: bool = False,
        task_id: str | None = None,
    ) -> dict:
        """Execute all high cycles and return the deepest boundary prediction."""

        del task_id
        if transition_mask is None:
            transition_mask = frame_mask[:, :-1] & frame_mask[:, 1:]
        base = self.encode_motion(motion, frame_mask)
        carry_low: torch.Tensor | None = None
        carry_high: torch.Tensor | None = None
        depth_outputs: list[dict] = []
        for depth in range(1, self.config.high_cycles + 1):
            output, (carry_low, carry_high) = self._forward_segment_from_base(
                base,
                frame_mask,
                transition_mask,
                carry_low=carry_low,
                carry_high=carry_high,
                segment_index=depth,
                return_history=return_history,
            )
            depth_outputs.append(output)

        final_output = dict(depth_outputs[-1])
        final_output.update(
            {
                "compute_depth": torch.full(
                    (motion.shape[0],),
                    self.config.high_cycles,
                    dtype=torch.long,
                    device=motion.device,
                ),
            }
        )
        return final_output
