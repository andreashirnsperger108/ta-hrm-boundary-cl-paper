"""Validation and integrity helpers for the locked CL final-test protocol."""

from __future__ import annotations

import math
from pathlib import Path

from ta_hrm.evaluation.continual_calibration import sha256_file
from ta_hrm.evaluation.locked_test import verify_locked_file
from ta_hrm.utils.config import load_yaml


TASK_ORDER = (
    "locomotion_navigation",
    "posture_balance",
    "object_interaction",
    "sports_gesture_exercise",
)


def _require_keys(value: dict, keys: tuple[str, ...], context: str) -> None:
    missing = sorted(set(keys) - set(value))
    if missing:
        raise ValueError(f"{context} is missing required keys: {missing}")


def validate_cl_test_lock(lock: dict) -> None:
    """Validate the static CL final-test lock without accessing test data."""

    _require_keys(
        lock,
        (
            "schema_version",
            "protocol_id",
            "status",
            "source_locks",
            "test_split",
            "test_task_construction",
            "evaluation",
            "matrix_application",
            "reporting",
        ),
        "CL test lock",
    )
    if int(lock["schema_version"]) != 1:
        raise ValueError("Only CL final-test schema version 1 is supported.")
    if lock["status"] != "locked_after_validation_before_test_access":
        raise ValueError("The CL final-test protocol must be locked before test access.")

    for name in (
        "training_protocol",
        "calibration_protocol",
        "validation_policy_lock",
        "task_definition",
    ):
        _require_keys(lock["source_locks"].get(name, {}), ("path", "sha256"), name)

    test_split = lock["test_split"]
    _require_keys(test_split, ("file", "expected_sequences", "sha256"), "Test split")
    if int(test_split["expected_sequences"]) < 1:
        raise ValueError("The locked test split must contain at least one sequence.")

    construction = lock["test_task_construction"]
    _require_keys(
        construction,
        (
            "split",
            "task_unit",
            "allocation_seed",
            "use_all_eligible_sequences",
            "samples_per_task",
            "sequence_disjoint_across_tasks",
            "ambiguous_caption_policy",
            "task_weighting",
            "timeline_annotation_file",
        ),
        "Test task construction",
    )
    if construction["split"] != "test":
        raise ValueError("CL final-test task construction must use split='test'.")
    if construction["task_unit"] != "boundary_centered_window":
        raise ValueError("CL final test requires boundary-centered task instances.")
    if construction["use_all_eligible_sequences"] is not True:
        raise ValueError("CL final test must use all eligible held-out sequences.")
    if construction["samples_per_task"] is not None:
        raise ValueError("No test-dependent per-task sample cap is permitted.")
    if construction["sequence_disjoint_across_tasks"] is not True:
        raise ValueError("Test source sequences must remain disjoint across tasks.")
    if construction["ambiguous_caption_policy"] != "exclude":
        raise ValueError("Ambiguous test captions must be excluded.")
    if construction["task_weighting"] != "equal_macro_average":
        raise ValueError("CL summaries must weight the four semantic tasks equally.")

    evaluation = lock["evaluation"]
    _require_keys(
        evaluation,
        (
            "tasks",
            "tolerances_frames",
            "primary_tolerance_frames",
            "batch_size",
            "num_workers",
            "required_gpu_name",
            "expected_seeds",
            "expected_model_families",
        ),
        "Evaluation",
    )
    tasks = tuple(str(task) for task in evaluation["tasks"])
    if tasks != TASK_ORDER:
        raise ValueError(f"Expected task order {TASK_ORDER}, found {tasks}.")
    tolerances = [int(value) for value in evaluation["tolerances_frames"]]
    if not tolerances or len(tolerances) != len(set(tolerances)):
        raise ValueError("Evaluation tolerances must be non-empty and unique.")
    if any(value < 0 for value in tolerances):
        raise ValueError("Evaluation tolerances must be non-negative.")
    if int(evaluation["primary_tolerance_frames"]) not in tolerances:
        raise ValueError("The primary tolerance must be part of the metric tolerances.")

    matrix = lock["matrix_application"]
    _require_keys(
        matrix,
        (
            "apply_to_stages",
            "apply_to_all_tasks",
            "recalibrate_per_stage",
            "recalibrate_per_task",
            "fixed_policy_across_complete_trajectory",
            "stage_zero_source",
        ),
        "Matrix application",
    )
    if matrix["apply_to_stages"] != [0, 1, 2, 3, 4]:
        raise ValueError("The final CL test must reconstruct stages 0 through 4.")
    if matrix["apply_to_all_tasks"] is not True:
        raise ValueError("Every locked policy must be applied to all four tasks.")
    if matrix["recalibrate_per_stage"] or matrix["recalibrate_per_task"]:
        raise ValueError("Test-stage or test-task recalibration is prohibited.")
    if matrix["fixed_policy_across_complete_trajectory"] is not True:
        raise ValueError("The validation-selected policy must remain trajectory-wide.")
    if matrix["stage_zero_source"] != "deterministic_random_initialization":
        raise ValueError("Stage 0 must use deterministic random initialization.")

    reporting = lock["reporting"]
    if reporting.get("dispersion") != "sample_standard_deviation":
        raise ValueError("Cross-seed dispersion must be sample standard deviation.")
    if reporting.get("test_access_requires_explicit_gate") is not True:
        raise ValueError("The final-test runner requires an explicit test gate.")


def load_and_verify_source_locks(project_root: Path, lock: dict) -> tuple[dict, dict]:
    """Verify all pre-test locks and return calibration and policy specifications."""

    validate_cl_test_lock(lock)
    resolved = {}
    for name, specification in lock["source_locks"].items():
        resolved[name] = verify_locked_file(project_root, specification, name)

    training = load_yaml(resolved["training_protocol"])
    calibration = load_yaml(resolved["calibration_protocol"])
    policies = load_yaml(resolved["validation_policy_lock"])
    definition = load_yaml(resolved["task_definition"])

    if training.get("test_split_locked") is not True:
        raise ValueError("The source CL training protocol did not lock the test split.")
    if tuple(training["task_definition"]["task_order"]) != TASK_ORDER:
        raise ValueError("Training task order differs from the CL final-test lock.")
    if tuple(definition["task_order"]) != TASK_ORDER:
        raise ValueError("Task definition order differs from the CL final-test lock.")
    if definition.get("ambiguous_caption_policy") != "exclude":
        raise ValueError("The locked taxonomy must exclude ambiguous captions.")
    if calibration.get("test_split_locked") is not True:
        raise ValueError("The calibration protocol did not preserve the test lock.")
    if policies.get("test_split_locked") is not True:
        raise ValueError("The validation policy lock did not preserve the test lock.")
    if policies["reporting"].get("test_access_allowed") is not False:
        raise ValueError("Validation-policy reporting unexpectedly permits test access.")

    calibration_models = {model["id"]: model for model in calibration["models"]}
    policy_models = {model["id"]: model for model in policies["models"]}
    if set(calibration_models) != set(policy_models) or len(policy_models) != 9:
        raise ValueError("Calibration and policy locks must contain the same nine models.")

    expected_seeds = {int(seed) for seed in lock["evaluation"]["expected_seeds"]}
    expected_families = set(lock["evaluation"]["expected_model_families"])
    observed = {(model["family"], int(model["seed"])) for model in policy_models.values()}
    expected = {(family, seed) for family in expected_families for seed in expected_seeds}
    if observed != expected:
        raise ValueError("The validation policy lock does not cover every model-family seed.")

    for identifier, policy_model in policy_models.items():
        source_model = calibration_models[identifier]
        final_checkpoint = source_model["stage_checkpoints"][4]
        locked_checkpoint = policy_model["checkpoint"]
        if final_checkpoint != locked_checkpoint:
            raise ValueError(f"Final checkpoint mismatch for {identifier}.")
        verify_locked_file(project_root, final_checkpoint, f"{identifier} stage-4 checkpoint")
        for stage in range(1, 5):
            verify_locked_file(
                project_root,
                source_model["stage_checkpoints"][stage],
                f"{identifier} stage-{stage} checkpoint",
            )
        expected_policy_names = (
            {"best_quality", "compute_efficient"}
            if policy_model["family"] == "ta_hrm_act"
            else {"validation_calibrated"}
        )
        actual_policy_names = {policy["name"] for policy in policy_model["policies"]}
        if actual_policy_names != expected_policy_names:
            raise ValueError(f"Unexpected locked policies for {identifier}.")
        for policy in policy_model["policies"]:
            if int(policy["min_distance_frames"]) < 1:
                raise ValueError(f"Invalid decoder distance for {identifier}.")
            if not 0.0 < float(policy["threshold"]) < 1.0:
                raise ValueError(f"Invalid boundary threshold for {identifier}.")
            halt = policy.get("act_halt_threshold")
            if policy_model["family"] == "ta_hrm_act":
                if halt is None or not 0.0 < float(halt) < 1.0:
                    raise ValueError(f"Invalid ACT halt threshold for {identifier}.")
            elif halt is not None:
                raise ValueError(f"Non-ACT policy contains a halt threshold for {identifier}.")

    return calibration, policies


def verify_runtime_annotation(data_root: Path, lock: dict) -> tuple[Path, str]:
    """Hash the timeline annotation after the explicit test gate is opened."""

    name = str(lock["test_task_construction"]["timeline_annotation_file"])
    path = (data_root / name).resolve()
    root = data_root.resolve()
    if root not in path.parents:
        raise ValueError("Timeline annotation path escapes the data root.")
    if not path.is_file():
        raise FileNotFoundError(f"Timeline annotation is missing: {path}")
    return path, sha256_file(path)


def policies_match_validation_values(policy: dict, matrix_row: dict) -> bool:
    """Small audit helper used by tests and result validation."""

    if not math.isclose(float(policy["threshold"]), float(matrix_row["threshold"]), abs_tol=1e-12):
        return False
    if int(policy["min_distance_frames"]) != int(matrix_row["min_distance_frames"]):
        return False
    locked_halt = policy.get("act_halt_threshold")
    row_halt = matrix_row.get("act_halt_threshold")
    if locked_halt is None:
        return row_halt is None
    return row_halt is not None and math.isclose(
        float(locked_halt), float(row_halt), abs_tol=1e-12
    )
