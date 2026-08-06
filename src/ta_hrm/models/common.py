from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ta_hrm.constants import COMPMO_INPUT_DIM
from ta_hrm.data.features import KinematicFeatureBuilder
from ta_hrm.models.layers import (
    BoundaryHead,
    MultiScaleTemporalEncoder,
    TransitionExtractor,
)


@dataclass(frozen=True)
class TAHRMConfig:
    """Shared architecture settings for all boundary detector variants."""

    input_dim: int = COMPMO_INPUT_DIM
    d_model: int = 192
    nhead: int = 6
    ff_dim: int = 768
    dropout: float = 0.1
    temporal_kernels: tuple[int, ...] = (3, 9, 21)
    attention_window: int | None = 256
    slow_stride: int = 16
    high_cycles: int = 3
    low_steps: int = 2
    use_velocity: bool = True
    use_acceleration: bool = True
    use_bones: bool = False
    root_relative: bool = True
    max_len: int = 4096
    act_min_high_cycles: int = 1
    act_max_high_cycles: int = 3
    act_halt_threshold: float = 0.55


class BoundaryModelBase(nn.Module):
    """Shared motion encoder and boundary decoder."""

    def __init__(self, config: TAHRMConfig) -> None:
        super().__init__()
        self.config = config
        self.features = KinematicFeatureBuilder(
            use_velocity=config.use_velocity,
            use_acceleration=config.use_acceleration,
            use_bones=config.use_bones,
            root_relative=config.root_relative,
        )
        self.temporal = MultiScaleTemporalEncoder(
            self.features.output_dim,
            config.d_model,
            config.temporal_kernels,
            config.dropout,
            max_len=config.max_len,
        )
        self.transition = TransitionExtractor(
            config.d_model,
            config.d_model,
            config.dropout,
        )
        self.boundary_head = BoundaryHead(
            config.d_model,
            config.d_model,
            config.dropout,
        )

    def encode_motion(
        self,
        motion: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.temporal(self.features(motion, frame_mask), frame_mask)

    def decode_boundaries(
        self,
        base: torch.Tensor,
        low: torch.Tensor,
        high_up: torch.Tensor,
        transition_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        transitions = self.transition(base, low, high_up, transition_mask)
        output = self.boundary_head(transitions)
        output["transition_features"] = transitions
        return output
