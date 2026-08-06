from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class BoundaryEvent:
    transition: float
    score: float

    def pose(self) -> float:
        return self.transition + 1.0

    def seconds(self, fps: int) -> float:
        return self.pose() / fps


def _local_peak_indices(
    probabilities: torch.Tensor,
    threshold: float,
) -> list[int]:
    if probabilities.numel() == 0:
        return []
    peaks: list[int] = []
    values = probabilities.detach().float().cpu()
    for index, value in enumerate(values.tolist()):
        if value < threshold:
            continue
        left = values[index - 1].item() if index > 0 else float("-inf")
        right = (
            values[index + 1].item()
            if index + 1 < len(values)
            else float("-inf")
        )
        if value >= left and value >= right:
            peaks.append(index)
    return peaks


def decode_sequence(
    probabilities: torch.Tensor,
    offsets: torch.Tensor | None,
    *,
    valid_transitions: int,
    threshold: float,
    min_distance: float,
) -> list[BoundaryEvent]:
    """Decode local boundary peaks and apply score-ordered temporal NMS."""

    probabilities = probabilities[:valid_transitions]
    offsets = None if offsets is None else offsets[:valid_transitions]
    candidates = _local_peak_indices(probabilities, threshold)
    ranked = sorted(
        candidates,
        key=lambda index: float(probabilities[index].detach()),
        reverse=True,
    )
    selected: list[BoundaryEvent] = []
    for index in ranked:
        offset = (
            0.0
            if offsets is None
            else float(offsets[index].detach().clamp(-0.5, 0.5))
        )
        event = BoundaryEvent(
            index + offset,
            float(probabilities[index].detach()),
        )
        if all(
            abs(event.transition - kept.transition) >= min_distance
            for kept in selected
        ):
            selected.append(event)
    return sorted(selected, key=lambda event: event.transition)


def decode_batch(
    logits: torch.Tensor,
    offsets: torch.Tensor | None,
    transition_mask: torch.Tensor,
    *,
    threshold: float,
    min_distance: float,
) -> list[list[BoundaryEvent]]:
    probabilities = torch.sigmoid(logits)
    decoded = []
    for row in range(logits.shape[0]):
        masked_probabilities = probabilities[row].clone()
        masked_probabilities[~transition_mask[row]] = -1.0
        decoded.append(
            decode_sequence(
                masked_probabilities,
                None if offsets is None else offsets[row],
                valid_transitions=logits.shape[1],
                threshold=threshold,
                min_distance=min_distance,
            )
        )
    return decoded


@dataclass(frozen=True)
class MatchResult:
    tp: int
    fp: int
    fn: int
    errors: tuple[float, ...]


def match_events(
    predictions: list[BoundaryEvent],
    targets: list[float],
    tolerance: float,
) -> MatchResult:
    """Match sorted events one-to-one at maximum cardinality."""

    predictions = sorted(predictions, key=lambda item: item.transition)
    targets = sorted(float(item) for item in targets)
    pred_index = 0
    target_index = 0
    errors: list[float] = []
    while pred_index < len(predictions) and target_index < len(targets):
        pred = predictions[pred_index].transition
        target = targets[target_index]
        if pred < target - tolerance:
            pred_index += 1
        elif target < pred - tolerance:
            target_index += 1
        else:
            errors.append(abs(pred - target))
            pred_index += 1
            target_index += 1
    tp = len(errors)
    return MatchResult(
        tp,
        len(predictions) - tp,
        len(targets) - tp,
        tuple(errors),
    )


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


@dataclass
class EventMetricAccumulator:
    tolerances: tuple[int, ...]
    counts: dict[int, list[int]] = field(init=False)
    errors: dict[int, list[float]] = field(init=False)
    count_absolute_error: int = 0
    sequences: int = 0

    def __post_init__(self) -> None:
        self.counts = {tolerance: [0, 0, 0] for tolerance in self.tolerances}
        self.errors = {tolerance: [] for tolerance in self.tolerances}

    def update(self, predictions: list[BoundaryEvent], targets: list[float]) -> None:
        self.sequences += 1
        self.count_absolute_error += abs(len(predictions) - len(targets))
        for tolerance in self.tolerances:
            match = match_events(predictions, targets, tolerance)
            current = self.counts[tolerance]
            current[0] += match.tp
            current[1] += match.fp
            current[2] += match.fn
            self.errors[tolerance].extend(match.errors)

    def compute(self) -> dict[str, float | int]:
        output: dict[str, float | int] = {
            "sequences": self.sequences,
            "mean_boundary_count_error": self.count_absolute_error / max(self.sequences, 1),
        }
        for tolerance in self.tolerances:
            tp, fp, fn = self.counts[tolerance]
            values = precision_recall_f1(tp, fp, fn)
            for key, value in values.items():
                output[f"{key}@{tolerance}"] = value
            errors = self.errors[tolerance]
            output[f"localization_mae@{tolerance}"] = sum(errors) / len(errors) if errors else 0.0
        return output


def event_average_precision(
    predictions: list[list[BoundaryEvent]],
    targets: list[list[float]],
    tolerance: float,
) -> float:
    """Detection AP from globally ranked events with per-sequence target matching."""

    ranked = sorted(
        (
            (event.score, sequence_index, event.transition)
            for sequence_index, events in enumerate(predictions)
            for event in events
        ),
        reverse=True,
    )
    matched = [set() for _ in targets]
    total_targets = sum(len(sequence_targets) for sequence_targets in targets)
    if total_targets == 0:
        return 0.0
    tp = 0
    fp = 0
    recalls = [0.0]
    precisions = [1.0]
    for _, sequence_index, position in ranked:
        candidates = [
            (abs(position - target), target_index)
            for target_index, target in enumerate(targets[sequence_index])
            if target_index not in matched[sequence_index]
            and abs(position - target) <= tolerance
        ]
        if candidates:
            _, target_index = min(candidates)
            matched[sequence_index].add(target_index)
            tp += 1
        else:
            fp += 1
        recalls.append(tp / total_targets)
        precisions.append(tp / (tp + fp))
    # Precision envelope and all-point interpolation.
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    area = 0.0
    for index in range(1, len(recalls)):
        if recalls[index] != recalls[index - 1]:
            area += (recalls[index] - recalls[index - 1]) * precisions[index]
    return area
