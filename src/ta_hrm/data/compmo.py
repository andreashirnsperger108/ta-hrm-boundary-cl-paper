from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ta_hrm.constants import (
    COMPMO_FPS,
    COMPMO_INPUT_DIM,
    COMPMO_MODEL_JOINTS,
    COMPMO_RAW_JOINTS,
    JOINT_DIM,
)

Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class Segment:
    caption: str
    start_sec: float
    end_sec: float

    def start_pose(self, fps: int = COMPMO_FPS) -> float:
        return self.start_sec * fps

    def end_pose(self, fps: int = COMPMO_FPS) -> float:
        return self.end_sec * fps


def read_split_ids(root: Path, split: Split) -> list[str]:
    path = root / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing CompMo split file: {path}")
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Split {split!r} contains duplicate IDs.")
    return ids


def audit_split_ids(root: Path) -> dict[str, int]:
    ids = {split: set(read_split_ids(root, split)) for split in ("train", "val", "test")}
    overlaps = {
        "train_val_overlap": len(ids["train"] & ids["val"]),
        "train_test_overlap": len(ids["train"] & ids["test"]),
        "val_test_overlap": len(ids["val"] & ids["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"CompMo logical splits overlap: {overlaps}")
    return {
        "train": len(ids["train"]),
        "val": len(ids["val"]),
        "test": len(ids["test"]),
        **overlaps,
    }


def parse_timelines(path: Path) -> list[list[Segment]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CompMo timeline file: {path}")
    timelines: list[list[Segment]] = []
    current: list[Segment] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            if current:
                timelines.append(current)
                current = []
            continue
        parts = [part.strip() for part in line.split("#")]
        if len(parts) < 3:
            raise ValueError(f"Invalid timeline line: {raw!r}")
        current.append(Segment(parts[0], float(parts[1]), float(parts[2])))
    if current:
        timelines.append(current)
    return timelines


def select_model_joints(motion: np.ndarray) -> np.ndarray:
    if motion.ndim == 3:
        if motion.shape[-1] != JOINT_DIM:
            raise ValueError(f"Expected XYZ coordinates, got {motion.shape}.")
        if motion.shape[1] not in (COMPMO_RAW_JOINTS, COMPMO_MODEL_JOINTS):
            raise ValueError(f"Expected 24 or 22 joints, got {motion.shape}.")
        return motion[:, :COMPMO_MODEL_JOINTS].reshape(len(motion), COMPMO_INPUT_DIM)
    if motion.ndim == 2 and motion.shape[1] in (
        COMPMO_RAW_JOINTS * JOINT_DIM,
        COMPMO_INPUT_DIM,
    ):
        return motion[:, :COMPMO_INPUT_DIM]
    raise ValueError(f"Unsupported CompMo motion shape: {motion.shape}.")


def resolve_motion_path(root: Path, split: Split, sample_id: str) -> Path:
    """Resolve the released CompMo layout without using directory names as labels.

    The public training archive can contain all 60k motions, while the test archive
    duplicates the final test subset. For test we prefer the isolated copy. For train
    and validation we use the complete archive. A fallback keeps custom layouts usable.
    """

    preferred = root / ("test" if split == "test" else "train") / f"{sample_id}.npy"
    fallback = root / ("train" if split == "test" else "test") / f"{sample_id}.npy"
    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Motion {sample_id!r} from logical split {split!r} was not found in "
        f"{preferred.parent} or {fallback.parent}."
    )


def transition_annotations(
    num_poses: int,
    segments: Sequence[Segment],
    fps: int,
) -> tuple[list[int], list[float], np.ndarray]:
    """Return transition indices, sub-frame offsets, and per-pose segment IDs.

    Transition index i denotes the gap between pose i and pose i+1. If an action starts
    at pose s, its boundary is represented at transition s-1.
    """

    points: list[int] = []
    offsets: list[float] = []
    segment_ids = np.full(num_poses, -1, dtype=np.int64)
    for segment_index, segment in enumerate(segments):
        start = max(0, min(num_poses, int(round(segment.start_pose(fps)))))
        end = max(start, min(num_poses, int(round(segment.end_pose(fps)))))
        segment_ids[start:end] = segment_index
        if segment_index == 0:
            continue
        continuous_transition = segment.start_pose(fps) - 1.0
        point = int(round(continuous_transition))
        if 0 <= point < num_poses - 1:
            points.append(point)
            offsets.append(float(continuous_transition - point))
    return points, offsets, segment_ids


def gaussian_heatmap(length: int, points: Iterable[int], sigma: float) -> np.ndarray:
    if length < 0:
        raise ValueError("Heatmap length cannot be negative.")
    result = np.zeros(length, dtype=np.float32)
    if length == 0:
        return result
    x = np.arange(length, dtype=np.float32)
    for point in points:
        result = np.maximum(result, np.exp(-0.5 * ((x - point) / sigma) ** 2))
    return result


class CompMoDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: Split,
        *,
        fps: int = COMPMO_FPS,
        heatmap_sigma: float = 2.0,
        max_samples: int | None = None,
        crop_frames: int | None = None,
        training: bool | None = None,
        seed: int = 0,
        timelines: list[list[Segment]] | None = None,
        ids: Sequence[str] | None = None,
        instances: Sequence[dict] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.fps = fps
        self.heatmap_sigma = heatmap_sigma
        self.crop_frames = crop_frames
        self.training = split == "train" if training is None else training
        self.seed = seed
        self.epoch = 0
        if ids is not None and instances is not None:
            raise ValueError("Provide either ids or boundary instances, not both.")
        official_ids = read_split_ids(self.root, split)
        self.instances = None if instances is None else [dict(item) for item in instances]
        if self.instances is not None:
            for item in self.instances:
                if "sample_id" not in item or "boundary_ordinal" not in item:
                    raise ValueError(
                        "Every boundary instance requires sample_id and boundary_ordinal."
                    )
                ordinal = item["boundary_ordinal"]
                if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
                    raise ValueError("boundary_ordinal must be a non-negative integer.")
            if self.crop_frames is not None and self.crop_frames < 2:
                raise ValueError("Boundary-instance crops require at least two frames.")
        if self.instances is not None:
            self.ids = [str(item["sample_id"]) for item in self.instances]
        elif ids is not None:
            official_set = set(official_ids)
            self.ids = [str(sample_id) for sample_id in ids]
        else:
            self.ids = official_ids
        official_set = set(official_ids)
        invalid = sorted(set(self.ids) - official_set)
        if invalid:
            raise ValueError(
                f"Task manifest contains {len(invalid)} IDs outside logical split {split!r}: "
                f"{invalid[:5]}"
            )
        if max_samples is not None:
            self.ids = self.ids[:max_samples]
            if self.instances is not None:
                self.instances = self.instances[:max_samples]
        self.timelines = timelines or parse_timelines(self.root / "overall_timelines.txt")

    def __len__(self) -> int:
        return len(self.ids)

    def _crop_start(
        self,
        length: int,
        index: int,
        points: Sequence[int],
        target_point: int | None = None,
    ) -> int:
        if self.crop_frames is None or length <= self.crop_frames:
            return 0
        max_start = length - self.crop_frames
        rng = np.random.default_rng(self.seed + index + self.epoch * max(len(self.ids), 1))
        if target_point is not None:
            jitter = (
                int(rng.integers(-self.crop_frames // 4, self.crop_frames // 4 + 1))
                if self.training
                else 0
            )
            desired = target_point - self.crop_frames // 2 + jitter
            lower = max(0, target_point - self.crop_frames + 2)
            upper = min(max_start, target_point)
            return max(lower, min(upper, desired))
        if self.training and points and rng.random() < 0.7:
            point = int(rng.choice(points))
            jitter = int(rng.integers(-self.crop_frames // 4, self.crop_frames // 4 + 1))
            return max(0, min(max_start, point - self.crop_frames // 2 + jitter))
        return int(rng.integers(0, max_start + 1)) if self.training else max_start // 2

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict:
        sample_id = self.ids[index]
        instance = None if self.instances is None else self.instances[index]
        path = resolve_motion_path(self.root, self.split, sample_id)
        motion = select_model_joints(np.load(path).astype(np.float32, copy=False))
        full_length = len(motion)
        timeline_index = int(sample_id)
        if not 0 <= timeline_index < len(self.timelines):
            raise IndexError(f"Timeline index {timeline_index} is out of range.")
        segments = self.timelines[timeline_index]
        points, _, segment_ids = transition_annotations(full_length, segments, self.fps)

        target_ordinal = None
        target_point = None
        if instance is not None:
            target_ordinal = int(instance["boundary_ordinal"])
            if not 0 <= target_ordinal < len(segments) - 1:
                raise IndexError(
                    f"Boundary ordinal {target_ordinal} is invalid for motion {sample_id!r} "
                    f"with {len(segments) - 1} annotated boundaries."
                )
            target_point = int(
                round(segments[target_ordinal + 1].start_pose(self.fps) - 1.0)
            )
            if target_point not in points:
                raise ValueError(
                    f"Target boundary {target_ordinal} of motion {sample_id!r} falls "
                    "outside the valid motion transitions."
                )

        crop_start = self._crop_start(
            full_length, index, points, target_point=target_point
        )
        crop_end = full_length if self.crop_frames is None else min(
            full_length, crop_start + self.crop_frames
        )
        motion = motion[crop_start:crop_end]
        segment_ids = segment_ids[crop_start:crop_end]
        local_points = [
            point - crop_start
            for point in points
            if crop_start <= point < crop_end - 1
        ]
        transition_length = max(0, len(motion) - 1)
        hard = np.zeros(transition_length, dtype=np.float32)
        for point in local_points:
            hard[point] = 1.0
        supervision_mask = np.ones(transition_length, dtype=np.bool_)
        if target_point is not None:
            point_index = points.index(target_point)
            cell_start = (
                0
                if point_index == 0
                else (points[point_index - 1] + target_point) // 2 + 1
            )
            cell_end = (
                full_length - 2
                if point_index + 1 == len(points)
                else (target_point + points[point_index + 1]) // 2
            )
            local_start = max(0, cell_start - crop_start)
            local_end = min(transition_length - 1, cell_end - crop_start)
            supervision_mask[:] = False
            if local_start <= local_end:
                supervision_mask[local_start : local_end + 1] = True

        heatmap_points = (
            local_points
            if target_point is None
            else [target_point - crop_start]
        )
        return {
            "id": (
                sample_id
                if target_ordinal is None
                else f"{sample_id}:boundary:{target_ordinal}"
            ),
            "sequence_id": sample_id,
            "split": self.split,
            "motion": torch.from_numpy(np.ascontiguousarray(motion)),
            "boundary_hard": torch.from_numpy(hard),
            "boundary_heatmap": torch.from_numpy(
                gaussian_heatmap(transition_length, heatmap_points, self.heatmap_sigma)
            ),
            "supervision_mask": torch.from_numpy(supervision_mask),
            "segment_ids": torch.from_numpy(np.ascontiguousarray(segment_ids)),
            "boundary_points": local_points,
            "target_boundary_ordinal": target_ordinal,
            "target_boundary_point": (
                None if target_point is None else target_point - crop_start
            ),
            "length": len(motion),
            "crop_start": crop_start,
            "motion_path": path,
        }


class EpochShuffleSampler(Sampler[int]):
    """Deterministic epoch shuffle that can start at a saved sample position."""

    def __init__(self, data_source: Dataset, *, seed: int) -> None:
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0
        self.start_sample = 0

    def set_epoch(self, epoch: int, *, start_sample: int = 0) -> None:
        if start_sample < 0 or start_sample > len(self.data_source):
            raise ValueError("start_sample is outside the dataset.")
        self.epoch = int(epoch)
        self.start_sample = int(start_sample)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.data_source), generator=generator).tolist()
        return iter(indices[self.start_sample :])

    def __len__(self) -> int:
        return max(0, len(self.data_source) - self.start_sample)


def compmo_collate(batch: list[dict]) -> dict:
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    batch_size = len(batch)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_length = int(lengths.max())
    motion = torch.zeros(batch_size, max_length, COMPMO_INPUT_DIM)
    frame_mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
    segment_ids = torch.full((batch_size, max_length), -1, dtype=torch.long)
    transition_length = max(0, max_length - 1)
    hard = torch.zeros(batch_size, transition_length)
    heatmap = torch.zeros(batch_size, transition_length)
    transition_mask = torch.zeros(batch_size, transition_length, dtype=torch.bool)

    for row, item in enumerate(batch):
        length = item["length"]
        motion[row, :length] = item["motion"]
        frame_mask[row, :length] = True
        segment_ids[row, :length] = item["segment_ids"]
        if length > 1:
            n = length - 1
            hard[row, :n] = item["boundary_hard"]
            heatmap[row, :n] = item["boundary_heatmap"]
            transition_mask[row, :n] = item["supervision_mask"]

    return {
        "ids": [item["id"] for item in batch],
        "sequence_ids": [item["sequence_id"] for item in batch],
        "motion": motion,
        "frame_mask": frame_mask,
        "transition_mask": transition_mask,
        "boundary_hard": hard,
        "boundary_heatmap": heatmap,
        "segment_ids": segment_ids,
        "lengths": lengths,
        "crop_starts": torch.tensor([item["crop_start"] for item in batch]),
        "boundary_points": [item["boundary_points"] for item in batch],
        "target_boundary_ordinals": [
            item["target_boundary_ordinal"] for item in batch
        ],
        "target_boundary_points": [item["target_boundary_point"] for item in batch],
        "motion_paths": [item["motion_path"] for item in batch],
    }


def build_dataloader(
    root: str | Path,
    split: Split,
    *,
    batch_size: int,
    max_samples: int | None = None,
    crop_frames: int | None = None,
    heatmap_sigma: float = 2.0,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 0,
    ids: Sequence[str] | None = None,
    instances: Sequence[dict] | None = None,
) -> DataLoader:
    dataset = CompMoDataset(
        root,
        split,
        max_samples=max_samples,
        crop_frames=crop_frames,
        heatmap_sigma=heatmap_sigma,
        seed=seed,
        ids=ids,
        instances=instances,
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = EpochShuffleSampler(dataset, seed=seed) if split == "train" else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=compmo_collate,
        pin_memory=bool(pin_memory and torch.cuda.is_available()),
        persistent_workers=num_workers > 0,
        generator=generator,
    )
