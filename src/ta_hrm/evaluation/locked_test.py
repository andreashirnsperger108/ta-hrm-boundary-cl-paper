"""Validation-locked final-test evaluation and cross-seed aggregation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Iterable

import torch

from ta_hrm.evaluation.metrics import (
    BoundaryEvent,
    EventMetricAccumulator,
    decode_batch,
    event_average_precision,
)
from ta_hrm.training.engine import move_batch
from ta_hrm.training.checkpoints import write_json


def sha256_file(path: str | Path) -> str:
    """Return the lowercase SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_project_file(project_root: Path, relative_path: str) -> Path:
    """Resolve a locked artifact while preventing paths outside the repository."""

    root = project_root.resolve()
    target = (root / relative_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Locked path escapes the project root: {relative_path}")
    return target


def _require_keys(value: dict, keys: Iterable[str], context: str) -> None:
    missing = sorted(set(keys) - set(value))
    if missing:
        raise ValueError(f"{context} is missing required keys: {missing}")


def selected_calibration(calibration: dict, selector: str) -> dict:
    """Read exactly the validation policy named by the lock file."""

    if selector == "root":
        selected = calibration
    else:
        selected = calibration.get(selector)
        if not isinstance(selected, dict):
            raise ValueError(f"Calibration selector {selector!r} was not found.")
    _require_keys(selected, ("threshold", "min_distance"), "Selected calibration")
    return selected


def validate_locked_protocol(lock: dict) -> list[dict]:
    """Validate the static protocol and return its flattened evaluation jobs."""

    _require_keys(
        lock,
        ("schema_version", "protocol_id", "test_split", "evaluation", "models"),
        "Lock configuration",
    )
    if lock["schema_version"] != 1:
        raise ValueError("Only locked-test schema version 1 is supported.")
    tolerances = lock["evaluation"].get("tolerances_frames")
    if not isinstance(tolerances, list) or not tolerances:
        raise ValueError("evaluation.tolerances_frames must be a non-empty list.")
    if any(not isinstance(value, int) or value < 0 for value in tolerances):
        raise ValueError("Evaluation tolerances must be non-negative integers.")
    if len(tolerances) != len(set(tolerances)):
        raise ValueError("Evaluation tolerances must be unique.")

    jobs: list[dict] = []
    model_ids: set[str] = set()
    job_ids: set[str] = set()
    for model in lock["models"]:
        _require_keys(
            model,
            (
                "id",
                "family",
                "expected_model_name",
                "seed",
                "checkpoint",
                "calibration",
                "policies",
            ),
            "Locked model",
        )
        if model["id"] in model_ids:
            raise ValueError(f"Duplicate model id: {model['id']}")
        model_ids.add(model["id"])
        for policy in model["policies"]:
            _require_keys(
                policy,
                ("name", "role", "selector", "threshold", "min_distance"),
                f"Policy for {model['id']}",
            )
            job_id = f"{model['id']}__{policy['name']}"
            if job_id in job_ids:
                raise ValueError(f"Duplicate evaluation job id: {job_id}")
            job_ids.add(job_id)
            jobs.append({"job_id": job_id, "model": model, "policy": policy})

    expected = lock["evaluation"].get("expected_jobs", {})
    for role in ("primary", "secondary"):
        actual = sum(job["policy"]["role"] == role for job in jobs)
        if role in expected and actual != int(expected[role]):
            raise ValueError(
                f"Expected {expected[role]} {role} jobs but the lock defines {actual}."
            )
    expected_seeds = set(lock["evaluation"].get("expected_seeds", ()))
    for family in lock["evaluation"].get("expected_primary_families", ()):
        actual_seeds = {
            int(job["model"]["seed"])
            for job in jobs
            if job["model"]["family"] == family
            and job["policy"]["role"] == "primary"
        }
        if actual_seeds != expected_seeds:
            raise ValueError(
                f"Primary family {family!r} has seeds {sorted(actual_seeds)}, "
                f"expected {sorted(expected_seeds)}."
            )
    return jobs


def verify_locked_file(project_root: Path, specification: dict, label: str) -> Path:
    """Resolve and verify a repository artifact against its locked digest."""

    _require_keys(specification, ("path", "sha256"), label)
    path = resolve_project_file(project_root, specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    actual = sha256_file(path)
    expected = str(specification["sha256"]).lower()
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, found {actual}")
    return path


def verify_calibration(project_root: Path, model: dict, policy: dict) -> tuple[Path, dict]:
    """Verify that a policy exactly matches its immutable validation artifact."""

    path = verify_locked_file(project_root, model["calibration"], "Calibration artifact")
    calibration = json.loads(path.read_text(encoding="utf-8"))
    selected = selected_calibration(calibration, policy["selector"])
    for key in ("threshold", "min_distance"):
        if not math.isclose(float(selected[key]), float(policy[key]), abs_tol=1e-12):
            raise ValueError(
                f"Locked {key}={policy[key]} does not match validation artifact "
                f"value {selected[key]} for {model['id']}."
            )
    locked_halt = policy.get("act_halt_threshold")
    selected_halt = selected.get("act_halt_threshold")
    if locked_halt is None and selected_halt is not None:
        raise ValueError(f"ACT halt threshold is not locked for {model['id']}.")
    if locked_halt is not None and (
        selected_halt is None
        or not math.isclose(float(selected_halt), float(locked_halt), abs_tol=1e-12)
    ):
        raise ValueError(
            f"Locked ACT halt threshold does not match validation artifact for {model['id']}."
        )
    return path, selected


def verify_test_split(data_root: Path, specification: dict) -> Path:
    """Verify held-out test membership before any motion is loaded."""

    _require_keys(specification, ("file", "sha256", "expected_sequences"), "Test split")
    path = data_root / specification["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Locked test split is missing: {path}")
    actual_hash = sha256_file(path)
    if actual_hash != str(specification["sha256"]).lower():
        raise ValueError(
            f"Test split SHA-256 mismatch: expected {specification['sha256']}, "
            f"found {actual_hash}"
        )
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != int(specification["expected_sequences"]):
        raise ValueError(
            f"Expected {specification['expected_sequences']} test sequences, found {len(ids)}."
        )
    if len(ids) != len(set(ids)):
        raise ValueError("Locked test split contains duplicate IDs.")
    return path


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate_locked_job(
    model,
    loader,
    device: torch.device,
    *,
    threshold: float,
    min_distance: int,
    tolerances: tuple[int, ...],
    predictions_path: Path,
) -> tuple[dict, dict]:
    """Evaluate one frozen policy and atomically persist sequence predictions."""

    model.eval()
    accumulator = EventMetricAccumulator(tolerances)
    all_predictions: list[list[BoundaryEvent]] = []
    all_targets: list[list[float]] = []
    depth_sum = 0.0
    depth_count = 0
    depth_histogram: dict[int, int] = {}
    depth_accumulators: dict[int, EventMetricAccumulator] = {}
    depth_predictions: dict[int, list[list[BoundaryEvent]]] = {}
    depth_targets: dict[int, list[list[float]]] = {}
    temporary = predictions_path.with_suffix(predictions_path.suffix + ".tmp")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    _synchronize(device)
    started = time.perf_counter()
    with temporary.open("w", encoding="utf-8") as handle:
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = model(
                batch["motion"],
                batch["frame_mask"],
                transition_mask=batch["transition_mask"],
            )
            decoded = decode_batch(
                output["boundary_logits"],
                None,
                batch["transition_mask"],
                threshold=threshold,
                min_distance=min_distance,
            )
            compute_depth = output.get("compute_depth")
            for row, events in enumerate(decoded):
                targets = torch.nonzero(
                    batch["boundary_hard"][row].bool() & batch["transition_mask"][row],
                    as_tuple=False,
                ).flatten().float().tolist()
                crop_start = int(batch["crop_starts"][row])
                global_targets = [float(value + crop_start) for value in targets]
                global_events = [
                    BoundaryEvent(event.transition + crop_start, event.score)
                    for event in events
                ]
                accumulator.update(global_events, global_targets)
                all_predictions.append(global_events)
                all_targets.append(global_targets)
                depth = None if compute_depth is None else int(compute_depth[row].item())
                if depth is not None:
                    depth_sum += depth
                    depth_count += 1
                    depth_histogram[depth] = depth_histogram.get(depth, 0) + 1
                    depth_accumulators.setdefault(
                        depth, EventMetricAccumulator(tolerances)
                    ).update(global_events, global_targets)
                    depth_predictions.setdefault(depth, []).append(global_events)
                    depth_targets.setdefault(depth, []).append(global_targets)
                record = {
                    "sequence_id": str(batch["sequence_ids"][row]),
                    "targets": global_targets,
                    "predictions": [
                        {"transition": event.transition, "score": event.score}
                        for event in global_events
                    ],
                    "compute_depth": depth,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            del batch, output
    _synchronize(device)
    elapsed = time.perf_counter() - started
    temporary.replace(predictions_path)

    metrics = accumulator.compute()
    for tolerance in tolerances:
        metrics[f"ap@{tolerance}"] = event_average_precision(
            all_predictions, all_targets, tolerance
        )
    if depth_count:
        metrics["mean_high_cycles"] = depth_sum / depth_count
        for depth, count in sorted(depth_histogram.items()):
            metrics[f"fraction_{depth}_cycles"] = count / depth_count
        metrics_by_depth = {}
        for depth, depth_accumulator in sorted(depth_accumulators.items()):
            depth_metrics = depth_accumulator.compute()
            for tolerance in tolerances:
                depth_metrics[f"ap@{tolerance}"] = event_average_precision(
                    depth_predictions[depth], depth_targets[depth], tolerance
                )
            metrics_by_depth[str(depth)] = depth_metrics
        metrics["metrics_by_selected_depth"] = metrics_by_depth
    timing = {
        "elapsed_seconds": elapsed,
        "sequences_per_second": accumulator.sequences / max(elapsed, 1e-12),
    }
    return metrics, timing


def aggregate_results(results: list[dict]) -> dict:
    """Aggregate numeric metrics as mean and sample standard deviation over seeds."""

    groups: dict[tuple[str, str, str], list[dict]] = {}
    family_max_depth: dict[str, int] = {}
    for result in results:
        key = (result["family"], result["policy"], result["role"])
        groups.setdefault(key, []).append(result)
        metrics = result["metrics"]
        observed_depths = [
            int(metric.removeprefix("fraction_").removesuffix("_cycles"))
            for metric in metrics
            if metric.startswith("fraction_") and metric.endswith("_cycles")
        ]
        if "mean_high_cycles" in metrics:
            observed_depths.append(math.ceil(float(metrics["mean_high_cycles"])))
        if observed_depths:
            family_max_depth[result["family"]] = max(
                family_max_depth.get(result["family"], 0),
                *observed_depths,
            )
    aggregate: dict[str, dict] = {}
    for (family, policy, role), rows in sorted(groups.items()):
        combined_rows = [
            {
                **row["metrics"],
                **{
                    f"timing_{key}": value
                    for key, value in row.get("timing", {}).items()
                },
            }
            for row in rows
        ]
        shared_keys = set.intersection(*(set(row) for row in combined_rows))
        # A missing depth fraction means that no sequence selected this depth.
        # Preserve that zero instead of silently dropping the metric from the
        # cross-seed summary.
        fraction_keys = {
            f"fraction_{depth}_cycles"
            for depth in range(1, family_max_depth.get(family, 0) + 1)
        }
        metric_keys = sorted(shared_keys | fraction_keys)
        metrics = {}
        for key in metric_keys:
            values = [
                row.get(key, 0.0) if key in fraction_keys else row[key]
                for row in combined_rows
            ]
            if not all(isinstance(value, (int, float)) for value in values):
                continue
            metrics[key] = {
                "mean": statistics.fmean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
        group_id = f"{family}__{policy}"
        aggregate[group_id] = {
            "family": family,
            "policy": policy,
            "role": role,
            "seeds": sorted(int(row["seed"]) for row in rows),
            "metrics": metrics,
        }
    return aggregate


def write_aggregate_csv(path: Path, aggregate: dict) -> None:
    """Write a compact, analysis-ready summary table."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("family", "policy", "role", "metric", "mean", "sample_std"))
        for group in aggregate.values():
            for metric, values in group["metrics"].items():
                writer.writerow(
                    (
                        group["family"],
                        group["policy"],
                        group["role"],
                        metric,
                        values["mean"],
                        values["sample_std"],
                    )
                )
    temporary.replace(path)


def write_result(path: Path, value: dict) -> None:
    """Write an evaluation result atomically."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)
