"""Validation and input verification for locked CL post-training calibration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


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


def validate_policy_lock(lock: dict) -> list[dict]:
    """Validate the post-calibration lock before matrix reconstruction."""

    _require(
        lock,
        (
            "schema_version",
            "protocol_id",
            "status",
            "test_split_locked",
            "source_calibration_protocol",
            "calibration_run",
            "matrix_application",
            "reporting",
            "models",
        ),
        "CL validation policy lock",
    )
    if lock["schema_version"] != 1:
        raise ValueError("Only CL validation policy lock schema version 1 is supported.")
    if lock["status"] != "locked_after_validation_before_matrix_reconstruction":
        raise ValueError("CL policies must be locked before matrix reconstruction.")
    if lock["test_split_locked"] is not True:
        raise ValueError("The test split must remain locked.")
    if lock["reporting"].get("test_access_allowed") is not False:
        raise ValueError("The policy lock cannot authorize test access.")

    application = lock["matrix_application"]
    if application.get("selected_on_stage") != 4:
        raise ValueError("CL policies must be selected on stage 4.")
    if application.get("apply_to_stages") != [0, 1, 2, 3, 4]:
        raise ValueError("CL policies must cover stages 0 through 4.")
    if application.get("apply_to_all_tasks") is not True:
        raise ValueError("CL policies must apply to every task.")
    if application.get("recalibrate_per_stage") is not False:
        raise ValueError("Per-stage recalibration is prohibited.")
    if application.get("recalibrate_per_task") is not False:
        raise ValueError("Per-task recalibration is prohibited.")
    if application.get("fixed_policy_across_complete_trajectory") is not True:
        raise ValueError("Each policy must remain fixed across the CL trajectory.")
    if application.get("stage_zero", {}).get("verify_against_existing_working_matrix") is not True:
        raise ValueError("Stage-0 reconstruction must be verified against the working matrix.")

    models = lock["models"]
    if len(models) != 9:
        raise ValueError("The CL policy lock requires exactly nine model-seed entries.")
    identifiers: set[str] = set()
    family_seeds: dict[str, set[int]] = {family: set() for family in EXPECTED_FAMILIES}
    for model in models:
        _require(
            model,
            ("id", "family", "seed", "checkpoint", "calibration_artifacts", "policies"),
            "CL locked policy model",
        )
        identifier = str(model["id"])
        if identifier in identifiers:
            raise ValueError(f"Duplicate locked policy model id: {identifier}")
        identifiers.add(identifier)
        family = str(model["family"])
        if family not in EXPECTED_FAMILIES:
            raise ValueError(f"Unexpected locked policy family: {family}")
        family_seeds[family].add(int(model["seed"]))
        policies = model["policies"]
        expected_names = (
            ["best_quality", "compute_efficient"]
            if family == "ta_hrm_act"
            else ["validation_calibrated"]
        )
        if [policy.get("name") for policy in policies] != expected_names:
            raise ValueError(f"Unexpected locked policies for {identifier}.")
        for policy in policies:
            if not 0.0 < float(policy["threshold"]) < 1.0:
                raise ValueError(f"Invalid decoder threshold for {identifier}.")
            if int(policy["min_distance_frames"]) <= 0:
                raise ValueError(f"Invalid decoder distance for {identifier}.")
            if family == "ta_hrm_act" and not 0.0 < float(
                policy["act_halt_threshold"]
            ) < 1.0:
                raise ValueError(f"Invalid ACT halt threshold for {identifier}.")
    if any(seeds != EXPECTED_SEEDS for seeds in family_seeds.values()):
        raise ValueError(f"Every locked model family requires seeds {sorted(EXPECTED_SEEDS)}.")
    return models


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_artifacts(root: Path, artifacts: dict[str, str]) -> None:
    for name, digest in artifacts.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Locked calibration artifact is missing: {path}")
        if sha256_file(path) != str(digest):
            raise ValueError(f"Calibration artifact SHA-256 mismatch: {path}")


def verify_policy_lock_inputs(project_root: Path, lock: dict) -> None:
    """Verify calibration artifacts and selected policies against their sweeps."""

    models = validate_policy_lock(lock)
    source_spec = lock["source_calibration_protocol"]
    source_path = project_root / source_spec["path"]
    if sha256_file(source_path) != str(source_spec["sha256"]):
        raise ValueError("Source CL calibration protocol SHA-256 mismatch.")
    source_protocol = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    verify_calibration_inputs(project_root, source_protocol)

    run_spec = lock["calibration_run"]
    run_dir = project_root / run_spec["path"]
    _verify_artifacts(run_dir, run_spec["artifacts"])
    complete = _read_json(run_dir / "complete.json")
    if complete.get("status") != "validation_sweep_complete":
        raise ValueError("Locked CL validation sweep is not complete.")
    if complete.get("test_accessed") is not False:
        raise ValueError("Locked CL validation sweep accessed the test split.")
    summary = _read_json(run_dir / "calibration_summary.json")
    if summary.get("runner_git_revision") != run_spec["runner_git_revision"]:
        raise ValueError("Calibration runner Git revision mismatch.")
    if summary.get("protocol_sha256") != source_spec["sha256"]:
        raise ValueError("Calibration summary protocol SHA-256 mismatch.")

    for model in models:
        identifier = str(model["id"])
        checkpoint = model["checkpoint"]
        checkpoint_path = project_root / checkpoint["path"]
        if sha256_file(checkpoint_path) != str(checkpoint["sha256"]):
            raise ValueError(f"Locked stage-4 checkpoint mismatch for {identifier}.")
        model_dir = run_dir / identifier
        _verify_artifacts(model_dir, model["calibration_artifacts"])
        calibration = _read_json(model_dir / "calibration.json")
        selected = _read_json(model_dir / "selected_candidates.json")
        if summary["models"].get(identifier) != calibration:
            raise ValueError(f"Calibration summary mismatch for {identifier}.")

        if model["family"] == "ta_hrm_act":
            halt_rows = _read_json(model_dir / "act_halt_sweep.json")
            quality, compute = select_act_operating_points(
                halt_rows,
                tolerance=5,
                max_absolute_f1_drop=0.01,
            )
            if selected != {"best_quality": quality, "compute_efficient": compute}:
                raise ValueError(f"ACT sweep selection mismatch for {identifier}.")
        else:
            rows = _read_json(model_dir / "decoder_sweep.json")
            if selected != select_macro_decoder(rows, 5):
                raise ValueError(f"Decoder sweep selection mismatch for {identifier}.")

        for policy in model["policies"]:
            candidate = (
                selected[policy["name"]]
                if model["family"] == "ta_hrm_act"
                else selected
            )
            comparisons = {
                "threshold": candidate["threshold"],
                "min_distance_frames": candidate["min_distance"],
                "calibration_macro_f1_at_5": candidate["macro_f1@5"],
            }
            if model["family"] == "ta_hrm_act":
                comparisons.update(
                    {
                        "act_halt_threshold": candidate["act_halt_threshold"],
                        "calibration_mean_high_cycles": candidate[
                            "act_mean_high_cycles"
                        ],
                    }
                )
            for key, expected in comparisons.items():
                if float(policy[key]) != float(expected):
                    raise ValueError(
                        f"Locked value {key} does not match {identifier}/{policy['name']}."
                    )
