"""Reconstruct locked validation-calibrated CL trajectories without test access."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, PROJECT_SOURCE):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.calibrate import cache_act_full_depth, select_act_policy  # noqa: E402
from ta_hrm.continual.metrics import continual_summary  # noqa: E402
from ta_hrm.data.compmo import build_dataloader  # noqa: E402
from ta_hrm.evaluation.calibration import (  # noqa: E402
    cache_validation_outputs,
    score_cached_decoder_tolerances,
)
from ta_hrm.evaluation.continual_calibration import (  # noqa: E402
    sha256_file,
    verify_policy_lock_inputs,
)
from ta_hrm.models.factory import build_model  # noqa: E402
from ta_hrm.training.checkpoints import load_checkpoint, write_json  # noqa: E402
from ta_hrm.training.losses import loss_config_from_dict  # noqa: E402
from ta_hrm.utils.config import load_yaml, seed_everything  # noqa: E402
from ta_hrm.utils.provenance import initialize_run_provenance  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the complete CL validation trajectory with locked policies. "
            "This runner cannot access the test split."
        )
    )
    parser.add_argument(
        "--lock-config",
        type=Path,
        default=PROJECT_ROOT
        / "configs"
        / "evaluation"
        / "cl_validation_policies_locked_v1.yaml",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def require_committed_clean_lock(lock_path: Path) -> str:
    status = git_output("status", "--short", "--untracked-files=no")
    if status:
        raise RuntimeError(
            "Tracked repository files are modified. Commit the locked evaluator "
            "before reconstructing CL matrices.\n" + status
        )
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(lock_path.relative_to(PROJECT_ROOT))],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode:
        raise RuntimeError("The CL validation policy lock must be committed before use.")
    return git_output("rev-parse", "HEAD")


def make_validation_loaders(
    data_root: Path,
    config: dict,
    manifest: dict,
    tasks: list[str],
    seed: int,
    expected_instances: int,
) -> dict[str, object]:
    data = config["data"]
    training = config["training"]
    loaders = {}
    for task in tasks:
        instances = manifest["tasks"][task]["val_instances"]
        if len(instances) != expected_instances:
            raise ValueError(
                f"Task {task!r} has {len(instances)} validation instances; "
                f"the lock requires {expected_instances}."
            )
        loaders[task] = build_dataloader(
            data_root,
            "val",
            instances=instances,
            batch_size=training.get("val_batch_size", training["batch_size"]),
            crop_frames=data.get("crop_frames"),
            heatmap_sigma=data["heatmap_sigma_frames"],
            num_workers=data["num_workers"],
            pin_memory=data.get("pin_memory", False),
            seed=seed,
        )
    return loaders


def act_depth_metrics(cached: list[dict]) -> dict[str, float]:
    depths = torch.cat([batch["selected_depths"] for batch in cached])
    oracles = torch.cat([batch["oracle_depths"] for batch in cached])
    result = {
        "mean_high_cycles": float(depths.float().mean()),
        "act_oracle_agreement": float((depths == oracles).float().mean()),
    }
    maximum_depth = int(depths.max())
    for depth in range(1, maximum_depth + 1):
        result[f"fraction_{depth}_cycles"] = float((depths == depth).float().mean())
    return result


def score_policy_cache(
    cached: list[dict],
    policy: dict,
    tolerances: tuple[int, ...],
) -> dict:
    return score_cached_decoder_tolerances(
        cached,
        threshold=float(policy["threshold"]),
        min_distance=int(policy["min_distance_frames"]),
        tolerances=tolerances,
    )


def verify_stage_zero(
    *,
    family: str,
    task_caches: dict[str, list[dict]],
    original_matrix: list[dict],
    tasks: list[str],
    tolerance: int,
    minimum_act_depth: int | None,
) -> dict:
    working_policies = (
        [
            {"name": "best_quality", "act_halt_threshold": 0.55},
            {"name": "compute_efficient", "act_halt_threshold": 0.05},
        ]
        if family == "ta_hrm_act"
        else [{"name": "validation_selected"}]
    )
    comparisons = []
    for policy in working_policies:
        for task in tasks:
            cached = task_caches[task]
            if family == "ta_hrm_act":
                cached = select_act_policy(
                    cached,
                    halt_threshold=float(policy["act_halt_threshold"]),
                    minimum_depth=int(minimum_act_depth),
                )
            metrics = score_cached_decoder_tolerances(
                cached,
                threshold=0.45,
                min_distance=30,
                tolerances=(tolerance,),
            )
            original = next(
                row
                for row in original_matrix
                if int(row["stage"]) == 0
                and row["policy"] == policy["name"]
                and row["eval_task"] == task
            )
            difference = abs(float(metrics[f"f1@{tolerance}"]) - float(original[f"f1@{tolerance}"]))
            if difference > 1e-12:
                raise ValueError(
                    f"Stage-0 reconstruction mismatch for {family}/{policy['name']}/{task}: "
                    f"absolute F1 difference {difference}."
                )
            if family == "ta_hrm_act":
                depth = act_depth_metrics(cached)["mean_high_cycles"]
                depth_difference = abs(depth - float(original["mean_high_cycles"]))
                if depth_difference > 1e-6:
                    raise ValueError(
                        f"Stage-0 ACT depth mismatch for {policy['name']}/{task}: "
                        f"absolute difference {depth_difference}."
                    )
            else:
                depth_difference = None
            comparisons.append(
                {
                    "policy": policy["name"],
                    "task": task,
                    "working_threshold": 0.45,
                    "working_min_distance_frames": 30,
                    f"reconstructed_f1@{tolerance}": metrics[f"f1@{tolerance}"],
                    f"original_f1@{tolerance}": original[f"f1@{tolerance}"],
                    "absolute_f1_difference": difference,
                    "absolute_mean_cycle_difference": depth_difference,
                }
            )
    return {
        "status": "verified",
        "comparisons": comparisons,
        "maximum_absolute_f1_difference": max(
            item["absolute_f1_difference"] for item in comparisons
        ),
    }


def evaluate_stage(
    *,
    stage: int,
    family: str,
    model,
    loaders: dict[str, object],
    policies: list[dict],
    tasks: list[str],
    tolerances: tuple[int, ...],
    device: torch.device,
    loss_config,
    minimum_act_depth: int | None,
    precomputed_caches: dict[str, list[dict]] | None = None,
) -> list[dict]:
    rows = []
    for task_index, task in enumerate(tasks, start=1):
        if precomputed_caches is not None:
            base_cache = precomputed_caches[task]
        elif family == "ta_hrm_act":
            base_cache = cache_act_full_depth(model, loaders[task], device, loss_config)
        else:
            base_cache = cache_validation_outputs(
                model, loaders[task], device, use_offsets=False
            )
        for policy in policies:
            cached = base_cache
            if family == "ta_hrm_act":
                cached = select_act_policy(
                    base_cache,
                    halt_threshold=float(policy["act_halt_threshold"]),
                    minimum_depth=int(minimum_act_depth),
                )
            metrics = score_policy_cache(cached, policy, tolerances)
            if family == "ta_hrm_act":
                metrics.update(act_depth_metrics(cached))
            rows.append(
                {
                    "stage": stage,
                    "trained_task": tasks[stage - 1] if stage else None,
                    "eval_task": task,
                    "learned": task_index <= stage,
                    "policy": policy["name"],
                    "threshold": float(policy["threshold"]),
                    "min_distance_frames": int(policy["min_distance_frames"]),
                    **(
                        {"act_halt_threshold": float(policy["act_halt_threshold"])}
                        if family == "ta_hrm_act"
                        else {}
                    ),
                    **metrics,
                }
            )
            print(
                f"stage={stage} policy={policy['name']} task={task} "
                f"f1@5={metrics['f1@5']:.6f}",
                flush=True,
            )
    return rows


def aggregate_summaries(model_summaries: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    for summary in model_summaries:
        for policy, values in summary["policies"].items():
            groups.setdefault((summary["family"], policy), []).append(values)
    aggregate = {}
    for (family, policy), rows in sorted(groups.items()):
        if len(rows) != 3:
            raise ValueError(f"Expected three seeds for {family}/{policy}.")
        metrics = {}
        for key in (
            "final_average_f1",
            "average_forgetting_f1",
            "backward_transfer_f1",
            "forward_transfer_f1",
        ):
            values = [float(row[key]) for row in rows]
            metrics[key] = {
                "mean": statistics.mean(values),
                "sample_standard_deviation": statistics.stdev(values),
                "values_by_seed": {
                    str(model_summaries_entry["seed"]): float(
                        model_summaries_entry["policies"][policy][key]
                    )
                    for model_summaries_entry in model_summaries
                    if model_summaries_entry["family"] == family
                },
            }
        cycle_values = [
            float(row["final_stage_mean_high_cycles"])
            for row in rows
            if row.get("final_stage_mean_high_cycles") is not None
        ]
        if cycle_values:
            metrics["final_stage_mean_high_cycles"] = {
                "mean": statistics.mean(cycle_values),
                "sample_standard_deviation": statistics.stdev(cycle_values),
            }
        aggregate[f"{family}__{policy}"] = metrics
    return aggregate


def write_aggregate_csv(path: Path, aggregate: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model_policy", "metric", "mean", "sample_standard_deviation"])
        for group, metrics in aggregate.items():
            for metric, values in metrics.items():
                writer.writerow(
                    [
                        group,
                        metric,
                        values["mean"],
                        values["sample_standard_deviation"],
                    ]
                )


def main() -> None:
    args = parse_args()
    lock_path = args.lock_config.resolve()
    lock = load_yaml(lock_path)
    verify_policy_lock_inputs(PROJECT_ROOT, lock)
    git_revision = require_committed_clean_lock(lock_path)

    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = (
            PROJECT_ROOT
            / "outputs"
            / "continual_evaluation"
            / f"cl_validation_trajectory_v1_{timestamp}"
        )
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=lock_path,
        resumed=False,
        log_name="evaluation.log",
    )

    calibration_protocol_path = (
        PROJECT_ROOT / lock["source_calibration_protocol"]["path"]
    )
    calibration_protocol = load_yaml(calibration_protocol_path)
    calibration_models = {
        model["id"]: model for model in calibration_protocol["models"]
    }
    tasks = [str(task) for task in calibration_protocol["validation_calibration"]["tasks"]]
    expected_instances = int(
        calibration_protocol["validation_calibration"]["instances_per_task"]
    )
    training_protocol = load_yaml(
        PROJECT_ROOT / calibration_protocol["source_training_protocol"]["path"]
    )
    tolerances = tuple(int(value) for value in training_protocol["evaluation"]["tolerances_frames"])
    tolerance = int(training_protocol["evaluation"]["primary_tolerance_frames"])
    expected_manifest_hash = calibration_protocol["source_training_protocol"][
        "task_manifest"
    ]["sha256"]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    write_json(
        output_dir / "input_lock.json",
        {
            "policy_lock_path": str(lock_path.relative_to(PROJECT_ROOT)),
            "policy_lock_sha256": sha256_file(lock_path),
            "calibration_protocol_sha256": sha256_file(calibration_protocol_path),
            "evaluator_git_revision": git_revision,
            "split": "validation",
            "test_accessed": False,
            "models": [model["id"] for model in lock["models"]],
        },
    )

    model_summaries = []
    for model_index, model_lock in enumerate(lock["models"], start=1):
        identifier = model_lock["id"]
        family = model_lock["family"]
        seed = int(model_lock["seed"])
        source_model = calibration_models[identifier]
        run_dir = (PROJECT_ROOT / model_lock["checkpoint"]["path"]).parent.parent
        config = load_json(run_dir / "config.json")
        manifest_path = run_dir / "task_manifest.json"
        manifest = load_json(manifest_path)
        if sha256_file(manifest_path) != expected_manifest_hash:
            raise ValueError(f"Task manifest mismatch for {identifier}.")
        if config["model"]["name"] != source_model["expected_model_name"]:
            raise ValueError(f"Model architecture mismatch for {identifier}.")
        if int(config["seed"]) != seed:
            raise ValueError(f"Model seed mismatch for {identifier}.")

        print(f"trajectory_model={identifier} index={model_index}/9", flush=True)
        seed_everything(seed)
        model = build_model(config["model"]).to(device)
        loaders = make_validation_loaders(
            args.data_root,
            config,
            manifest,
            tasks,
            seed,
            expected_instances,
        )
        loss_config = loss_config_from_dict(config["loss"])
        minimum_act_depth = (
            int(config["model"].get("act_min_high_cycles", 1))
            if family == "ta_hrm_act"
            else None
        )

        stage_zero_caches = {
            task: (
                cache_act_full_depth(model, loader, device, loss_config)
                if family == "ta_hrm_act"
                else cache_validation_outputs(model, loader, device, use_offsets=False)
            )
            for task, loader in loaders.items()
        }
        original_matrix = load_json(run_dir / "performance_matrix.json")
        stage_zero_verification = verify_stage_zero(
            family=family,
            task_caches=stage_zero_caches,
            original_matrix=original_matrix,
            tasks=tasks,
            tolerance=tolerance,
            minimum_act_depth=minimum_act_depth,
        )
        print(
            f"stage_zero_verified={identifier} "
            f"max_abs_f1_diff={stage_zero_verification['maximum_absolute_f1_difference']}",
            flush=True,
        )

        matrix = evaluate_stage(
            stage=0,
            family=family,
            model=model,
            loaders=loaders,
            policies=model_lock["policies"],
            tasks=tasks,
            tolerances=tolerances,
            device=device,
            loss_config=loss_config,
            minimum_act_depth=minimum_act_depth,
            precomputed_caches=stage_zero_caches,
        )
        for stage in range(1, 5):
            checkpoint_spec = source_model["stage_checkpoints"][stage]
            checkpoint_path = PROJECT_ROOT / checkpoint_spec["path"]
            load_checkpoint(checkpoint_path, model, device=device)
            matrix.extend(
                evaluate_stage(
                    stage=stage,
                    family=family,
                    model=model,
                    loaders=loaders,
                    policies=model_lock["policies"],
                    tasks=tasks,
                    tolerances=tolerances,
                    device=device,
                    loss_config=loss_config,
                    minimum_act_depth=minimum_act_depth,
                )
            )

        policy_summaries = {}
        for policy in model_lock["policies"]:
            policy_name = policy["name"]
            policy_matrix = [row for row in matrix if row["policy"] == policy_name]
            values = continual_summary(policy_matrix, tasks, tolerance)
            final_rows = [row for row in policy_matrix if int(row["stage"]) == 4]
            values["final_stage_mean_high_cycles"] = (
                statistics.mean(float(row["mean_high_cycles"]) for row in final_rows)
                if family == "ta_hrm_act"
                else None
            )
            policy_summaries[policy_name] = values

        model_output = output_dir / identifier
        model_output.mkdir(parents=True, exist_ok=False)
        write_json(model_output / "stage_zero_verification.json", stage_zero_verification)
        write_json(model_output / "performance_matrix.json", matrix)
        model_summary = {
            "id": identifier,
            "family": family,
            "seed": seed,
            "split": "validation",
            "test_accessed": False,
            "task_order": tasks,
            "policy_lock_sha256": sha256_file(lock_path),
            "policies": policy_summaries,
        }
        write_json(model_output / "continual_summary.json", model_summary)
        write_json(model_output / "complete.json", {"status": "complete", "test_accessed": False})
        model_summaries.append(model_summary)
        write_json(output_dir / "model_summaries.json", model_summaries)
        del model, loaders, stage_zero_caches
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregate = aggregate_summaries(model_summaries)
    write_json(output_dir / "aggregate.json", aggregate)
    write_aggregate_csv(output_dir / "aggregate.csv", aggregate)
    write_json(
        output_dir / "complete.json",
        {
            "status": "validation_trajectory_complete",
            "models_completed": [summary["id"] for summary in model_summaries],
            "matrix_rows": sum(
                len(load_json(output_dir / summary["id"] / "performance_matrix.json"))
                for summary in model_summaries
            ),
            "test_accessed": False,
        },
    )
    print(f"validation_trajectory_complete={output_dir}", flush=True)


if __name__ == "__main__":
    main()
