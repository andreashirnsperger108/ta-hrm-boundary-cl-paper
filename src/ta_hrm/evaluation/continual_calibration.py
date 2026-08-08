"""Validation and input verification for locked CL post-training calibration."""

from __future__ import annotations

import hashlib
from pathlib import Path


EXPECTED_FAMILIES = {
    "ta_hrm": "ta_hrm",
    "ta_hrm_act": "ta_hrm_act",
    "transformer": "transition_transformer",
}
EXPECTED_SEEDS = {42, 123, 456}
EXPECTED_STAGES = {1, 2, 3, 4}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(mapping: dict, keys: tuple[str, ...], context: str) -> None:
    missing = sorted(set(keys) - set(mapping))
    if missing:
        raise ValueError(f"{context} is missing required keys: {missing}")


def _strictly_increasing(values: list[float | int]) -> bool:
    return bool(values) and all(left < right for left, right in zip(values, values[1:]))


def macro_decoder_candidate(
    task_metrics: dict[str, dict],
    *,
    threshold: float,
    min_distance: int,
    tolerance: int,
) -> dict:
    """Create an equal-task-weighted decoder candidate from task metrics."""

    if not task_metrics:
        raise ValueError("Macro calibration requires at least one task.")
    f1_key = f"f1@{tolerance}"
    precision_key = f"precision@{tolerance}"
    count = len(task_metrics)
    return {
        "threshold": float(threshold),
        "min_distance": int(min_distance),
        f"macro_f1@{tolerance}": sum(
            float(metrics[f1_key]) for metrics in task_metrics.values()
        )
        / count,
        f"macro_precision@{tolerance}": sum(
            float(metrics[precision_key]) for metrics in task_metrics.values()
        )
        / count,
        "macro_mean_boundary_count_error": sum(
            float(metrics["mean_boundary_count_error"])
            for metrics in task_metrics.values()
        )
        / count,
        "task_metrics": task_metrics,
    }


def select_macro_decoder(rows: list[dict], tolerance: int) -> dict:
    """Apply the locked CL decoder selector and its ordered tie-breakers."""

    if not rows:
        raise ValueError("Decoder sweep did not produce any candidates.")
    return max(
        rows,
        key=lambda row: (
            float(row[f"macro_f1@{tolerance}"]),
            float(row[f"macro_precision@{tolerance}"]),
            -float(row["macro_mean_boundary_count_error"]),
        ),
    )


def select_act_operating_points(
    rows: list[dict],
    *,
    tolerance: int,
    max_absolute_f1_drop: float,
) -> tuple[dict, dict]:
    """Select the IID-compatible quality and low-compute ACT policies."""

    if not rows:
        raise ValueError("ACT halt sweep did not produce any candidates.")
    if max_absolute_f1_drop < 0:
        raise ValueError("Maximum absolute F1 drop must be non-negative.")
    f1_key = f"macro_f1@{tolerance}"
    best_quality = max(rows, key=lambda row: float(row[f1_key]))
    quality_floor = float(best_quality[f1_key]) - max_absolute_f1_drop
    eligible = [row for row in rows if float(row[f1_key]) >= quality_floor]
    compute_efficient = min(
        eligible,
        key=lambda row: (
            float(row["act_mean_high_cycles"]),
            -float(row[f1_key]),
        ),
    )
    return best_quality, compute_efficient


def validate_calibration_protocol(protocol: dict) -> list[dict]:
    """Validate the scientific decisions before any CL sweep is executed."""

    _require(
        protocol,
        (
            "schema_version",
            "protocol_id",
            "status",
            "test_split_locked",
            "source_training_protocol",
            "working_evaluation",
            "validation_calibration",
            "matrix_application",
            "reporting",
            "models",
        ),
        "CL calibration protocol",
    )
    if protocol["schema_version"] != 1:
        raise ValueError("Only CL calibration schema version 1 is supported.")
    if protocol["status"] != "locked_before_validation_calibration":
        raise ValueError("CL calibration must be locked before the sweep.")
    if protocol["test_split_locked"] is not True:
        raise ValueError("The test split must remain locked during validation calibration.")

    working = protocol["working_evaluation"]
    if working.get("role") != "checkpoint_selection_and_precalibration_reporting":
        raise ValueError("The 0.45/30 decoder must be labelled as the working decoder.")
    if working.get("primary_final_result") is not False:
        raise ValueError("Working-decoder results cannot be labelled as final primary results.")

    calibration = protocol["validation_calibration"]
    decoder = calibration["decoder"]
    thresholds = [float(value) for value in decoder["thresholds"]]
    distances = [int(value) for value in decoder["min_distances_frames"]]
    if not _strictly_increasing(thresholds) or not all(0.0 < value < 1.0 for value in thresholds):
        raise ValueError("Decoder thresholds must be unique, increasing, and inside (0, 1).")
    if not _strictly_increasing(distances) or not all(value > 0 for value in distances):
        raise ValueError("Decoder distances must be unique, increasing, and positive.")
    if calibration.get("task_weighting") != "equal_macro_average":
        raise ValueError("CL calibration requires equal task weighting.")
    tasks = calibration.get("tasks", [])
    if len(tasks) != 4 or len(tasks) != len(set(tasks)):
        raise ValueError("CL calibration requires four unique semantic tasks.")
    if int(calibration.get("primary_tolerance_frames", -1)) != 5:
        raise ValueError("The primary calibration metric must use F1@5.")

    act = calibration["act"]
    halts = [float(value) for value in act["halt_thresholds"]]
    if not _strictly_increasing(halts) or not all(0.0 < value < 1.0 for value in halts):
        raise ValueError("ACT halt thresholds must be unique, increasing, and inside (0, 1).")
    policies = {policy["name"]: policy for policy in act["policies"]}
    if set(policies) != {"best_quality", "compute_efficient"}:
        raise ValueError("ACT calibration requires quality and compute-efficient policies.")
    if float(policies["compute_efficient"].get("max_absolute_f1_drop", -1.0)) != 0.01:
        raise ValueError("ACT compute-efficient selection requires an absolute F1 drop of 0.01.")

    application = protocol["matrix_application"]
    if application.get("decoder_selection_frequency") != "once_per_model_and_seed":
        raise ValueError("Decoder calibration must occur once per model and seed.")
    if application.get("selected_on_stage") != 4:
        raise ValueError("Operating points must be selected on the final stage checkpoint.")
    if application.get("apply_to_stages") != [0, 1, 2, 3, 4]:
        raise ValueError("The selected operating point must cover the complete CL trajectory.")
    if application.get("recalibrate_per_stage") is not False:
        raise ValueError("Per-stage recalibration would confound CL metrics.")
    if application.get("recalibrate_per_task") is not False:
        raise ValueError("Per-task recalibration is not part of the locked protocol.")
    if application.get("fixed_policy_across_complete_trajectory") is not True:
        raise ValueError("The selected policy must remain fixed across the trajectory.")

    models = protocol["models"]
    if len(models) != 9:
        raise ValueError("CL calibration requires exactly nine model-seed runs.")
    identifiers: set[str] = set()
    family_seeds: dict[str, set[int]] = {family: set() for family in EXPECTED_FAMILIES}
    for model in models:
        _require(
            model,
            ("id", "family", "expected_model_name", "seed", "run_dir", "stage_checkpoints"),
            "CL calibration model",
        )
        identifier = str(model["id"])
        if identifier in identifiers:
            raise ValueError(f"Duplicate CL calibration model id: {identifier}")
        identifiers.add(identifier)
        family = str(model["family"])
        if family not in EXPECTED_FAMILIES:
            raise ValueError(f"Unexpected CL model family: {family}")
        if model["expected_model_name"] != EXPECTED_FAMILIES[family]:
            raise ValueError(f"Architecture mismatch for {identifier}.")
        seed = int(model["seed"])
        family_seeds[family].add(seed)
        stages = {int(stage) for stage in model["stage_checkpoints"]}
        if stages != EXPECTED_STAGES:
            raise ValueError(f"{identifier} must lock checkpoints for stages 1 through 4.")
        for specification in model["stage_checkpoints"].values():
            _require(specification, ("path", "sha256"), f"Checkpoint for {identifier}")
            digest = str(specification["sha256"])
            if len(digest) != 64:
                raise ValueError(f"Invalid checkpoint SHA-256 for {identifier}.")
    if any(seeds != EXPECTED_SEEDS for seeds in family_seeds.values()):
        raise ValueError(f"Every model family requires seeds {sorted(EXPECTED_SEEDS)}.")
    return models


def verify_calibration_inputs(project_root: Path, protocol: dict) -> None:
    """Verify the immutable source protocol, task manifest, and all stage checkpoints."""

    models = validate_calibration_protocol(protocol)
    source = protocol["source_training_protocol"]
    source_path = project_root / source["path"]
    if sha256_file(source_path) != str(source["sha256"]):
        raise ValueError("Source CL training protocol SHA-256 mismatch.")

    manifest = source["task_manifest"]
    candidates = [manifest["path"], *manifest.get("fallback_paths", [])]
    manifest_path = next((project_root / path for path in candidates if (project_root / path).is_file()), None)
    if manifest_path is None:
        raise FileNotFoundError("No locked CL task manifest or verified run copy was found.")
    if sha256_file(manifest_path) != str(manifest["sha256"]):
        raise ValueError("CL task manifest SHA-256 mismatch.")

    for model in models:
        for specification in model["stage_checkpoints"].values():
            path = project_root / specification["path"]
            if not path.is_file():
                raise FileNotFoundError(f"Locked CL checkpoint is missing: {path}")
            if sha256_file(path) != str(specification["sha256"]):
                raise ValueError(f"CL checkpoint SHA-256 mismatch: {path}")
