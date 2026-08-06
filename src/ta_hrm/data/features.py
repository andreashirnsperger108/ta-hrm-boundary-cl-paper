from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ta_hrm.constants import COMPMO_INPUT_DIM, COMPMO_MODEL_JOINTS, JOINT_DIM, SMPL_PARENTS_22


@dataclass
class FeatureStandardizer:
    """Fit and apply train-split motion normalization."""

    mean: torch.Tensor
    std: torch.Tensor
    eps: float = 1e-6

    @classmethod
    def fit(cls, batches, *, max_batches: int | None = None) -> FeatureStandardizer:
        total = None
        total_sq = None
        count = 0
        for index, batch in enumerate(batches):
            valid = batch["motion"][batch["frame_mask"]].double()
            if valid.numel() == 0:
                continue
            batch_sum = valid.sum(dim=0)
            batch_sq = valid.square().sum(dim=0)
            total = batch_sum if total is None else total + batch_sum
            total_sq = batch_sq if total_sq is None else total_sq + batch_sq
            count += valid.shape[0]
            if max_batches is not None and index + 1 >= max_batches:
                break
        if count == 0 or total is None or total_sq is None:
            raise ValueError("Cannot fit normalization without valid training frames.")
        mean = total / count
        variance = (total_sq / count - mean.square()).clamp_min(0.0)
        return cls(mean.float(), variance.sqrt().clamp_min(1e-6).float())

    def transform(
        self,
        motion: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        mean = self.mean.to(device=motion.device, dtype=motion.dtype)
        std = self.std.to(device=motion.device, dtype=motion.dtype)
        normalized = (motion - mean) / std.clamp_min(self.eps)
        return normalized * frame_mask.unsqueeze(-1)

    def state_dict(self) -> dict[str, torch.Tensor | float]:
        return {"mean": self.mean.cpu(), "std": self.std.cpu(), "eps": self.eps}

    @classmethod
    def from_state_dict(cls, state: dict) -> FeatureStandardizer:
        return cls(
            state["mean"].float(),
            state["std"].float(),
            float(state.get("eps", 1e-6)),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> FeatureStandardizer:
        state = torch.load(path, map_location="cpu", weights_only=True)
        return cls.from_state_dict(state)


def masked_difference(x: torch.Tensor, mask: torch.Tensor, order: int = 1) -> torch.Tensor:
    result = x
    current_mask = mask
    for _ in range(order):
        diff = torch.zeros_like(result)
        valid = current_mask[:, 1:] & current_mask[:, :-1]
        diff[:, 1:] = result[:, 1:] - result[:, :-1]
        diff[:, 1:] *= valid.unsqueeze(-1)
        result = diff
        current_mask = mask
    return result


class KinematicFeatureBuilder(nn.Module):
    """Build differentiable root-relative and derivative features from 22 SMPL joints."""

    def __init__(
        self,
        *,
        use_velocity: bool = True,
        use_acceleration: bool = True,
        use_bones: bool = False,
        root_relative: bool = True,
    ) -> None:
        super().__init__()
        self.use_velocity = use_velocity
        self.use_acceleration = use_acceleration
        self.use_bones = use_bones
        self.root_relative = root_relative

    @property
    def output_dim(self) -> int:
        groups = 1 + int(self.use_velocity) + int(self.use_acceleration)
        return groups * COMPMO_INPUT_DIM + int(self.use_bones) * (
            (COMPMO_MODEL_JOINTS - 1) * JOINT_DIM
        )

    def forward(self, motion: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        if motion.ndim != 3 or motion.shape[-1] != COMPMO_INPUT_DIM:
            raise ValueError(f"Expected motion (B,T,66), got {tuple(motion.shape)}.")
        joints = motion.view(*motion.shape[:2], COMPMO_MODEL_JOINTS, JOINT_DIM)
        if self.root_relative:
            root = joints[:, :, :1]
            positions = joints - root
            # Preserve global root translation in the root slot.
            positions = positions.clone()
            positions[:, :, 0] = root[:, :, 0]
        else:
            positions = joints
        flat = positions.flatten(-2)
        features = [flat]
        if self.use_velocity:
            features.append(masked_difference(flat, frame_mask, order=1))
        if self.use_acceleration:
            features.append(masked_difference(flat, frame_mask, order=2))
        if self.use_bones:
            bones = []
            for joint, parent in enumerate(SMPL_PARENTS_22):
                if parent >= 0:
                    bones.append(positions[:, :, joint] - positions[:, :, parent])
            features.append(torch.cat(bones, dim=-1))
        output = torch.cat(features, dim=-1)
        return output * frame_mask.unsqueeze(-1)
