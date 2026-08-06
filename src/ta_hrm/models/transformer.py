from __future__ import annotations

import torch
from torch import nn

from ta_hrm.models.common import BoundaryModelBase, TAHRMConfig
from ta_hrm.models.layers import WangAttentionMLPBlock


class TransitionTransformer(BoundaryModelBase):
    """Controlled non-hierarchical baseline using the same stem and decoder."""

    def __init__(self, config: TAHRMConfig, num_layers: int = 3) -> None:
        super().__init__(config)
        self.layers = nn.ModuleList(
            WangAttentionMLPBlock(
                config.d_model,
                config.nhead,
                config.ff_dim,
                config.dropout,
                attention_window=config.attention_window,
            )
            for _ in range(num_layers)
        )

    def forward(
        self,
        motion: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        transition_mask: torch.Tensor | None = None,
        return_history: bool = False,
        task_id: str | None = None,
    ) -> dict[str, torch.Tensor | dict | list]:
        del return_history
        transition_mask = (
            frame_mask[:, :-1] & frame_mask[:, 1:]
            if transition_mask is None
            else transition_mask
        )
        x = self.encode_motion(motion, frame_mask)
        base = x
        for layer in self.layers:
            x = layer(x, frame_mask)
        del task_id
        output = self.decode_boundaries(base, x, x, transition_mask)
        output.update(
            {
                "low_state": x,
                "high_state": x,
                "high_up": x,
                "history": [],
            }
        )
        return output
