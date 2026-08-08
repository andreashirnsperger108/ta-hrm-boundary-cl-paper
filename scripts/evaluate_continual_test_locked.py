"""Execute the immutable continual-learning final-test trajectory exactly once."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, PROJECT_SOURCE):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ta_hrm.continual.metrics import continual_summary  # noqa: E402
from ta_hrm.continual.tasks import build_boundary_task_split  # noqa: E402
from ta_hrm.data.compmo import build_dataloader  # noqa: E402
from ta_hrm.evaluation.continual_calibration import sha256_file  # noqa: E402
from ta_hrm.evaluation.continual_locked_test import (  # noqa: E402
    load_and_verify_source_locks,
    validate_cl_test_lock,
    verify_runtime_annotation,
)
from ta_hrm.evaluation.locked_test import verify_locked_file, verify_test_split  # noqa: E402
from ta_hrm.evaluation.metrics import (  # noqa: E402
    BoundaryEvent,
    EventMetricAccumulator,
    decode_batch,
    event_average_precision,
)
from ta_hrm.models.factory import build_model  # noqa: E402
from ta_hrm.training.checkpoints import load_checkpoint, write_json  # noqa: E402
from ta_hrm.training.engine import move_batch  # noqa: E402
from ta_hrm.utils.config import load_yaml, seed_everything  # noqa: E402
from ta_hrm.utils.provenance import initialize_run_provenance  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "evaluation" / "cl_test_locked_v1.yaml",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify committed locks and model artifacts without reading test data.",
    )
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


def require_committed_clean_repository(lock_path: Path) -> str:
    relative = lock_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode:
        raise ValueError("The CL final-test lock must be committed before use.")
    status = git_output("status", "--short", "--untracked-files=no")
    if status:
        raise ValueError(
            "Tracked files are modified. Commit or restore them before CL final-test access."
        )
    return git_output("rev-parse", "HEAD")


def validate_gpu(device: torch.device, required_name: str | None) -> str:
    if device.type != "cuda":
        raise ValueError("The locked CL final test requires CUDA on the publication GPU.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    actual = torch.cuda.get_device_name(device)
    if required_name and required_name.lower() not in actual.lower():
        raise ValueError(f"Locked GPU requires {required_name!r}, found {actual!r}.")
    return actual


def build_test_manifest(data_root: Path, lock: dict, definition: dict, annotation_sha: str):
    construction = lock["test_task_construction"]
    tasks, audit = build_boundary_task_split(
        data_root,
        "test",
        samples_per_task=None,
        seed=int(construction["allocation_seed"]),
        keywords=definition["keywords"],
        exclusions=definition.get("exclusions", {}),
    )
    order = [str(task) for task in lock["evaluation"]["tasks"]]
    selected_ids = [
        str(instance["sample_id"])
        for task in order
        for instance in tasks[task]
    ]
    if len(selected_ids) != len(set(selected_ids)):
        raise RuntimeError("The generated test tasks are not sequence-disjoint.")
    if any(not tasks[task] for task in order):
        raise ValueError("The held-out test construction produced an empty semantic task.")
    manifest = {
        "schema_version": 1,
        "protocol_id": lock["protocol_id"],
        "split": "test",
        "test_accessed": True,
        "test_split_sha256": lock["test_split"]["sha256"],
        "timeline_annotation_sha256": annotation_sha,
        "task_definition_sha256": lock["source_locks"]["task_definition"]["sha256"],
        "allocation_seed": int(construction["allocation_seed"]),
        "task_unit": construction["task_unit"],
        "use_all_eligible_sequences": True,
        "samples_per_task": None,
        "sequence_disjoint_across_tasks": True,
        "ambiguous_caption_policy": "exclude",
        "task_weighting": "equal_macro_average",
        "task_order": order,
        "tasks": {
            task: {
                "description": definition["tasks"][task]["description"],
                "test_instances": tasks[task],
            }
            for task in order
        },
    }
    return manifest, audit


def make_test_loaders(data_root: Path, config: dict, manifest: dict, seed: int, lock: dict):
    data = config["data"]
    evaluation = lock["evaluation"]
    return {
        task: build_dataloader(
            data_root,
            "test",
            instances=manifest["tasks"][task]["test_instances"],
            batch_size=int(evaluation["batch_size"]),
            crop_frames=data.get("crop_frames"),
            heatmap_sigma=float(data["heatmap_sigma_frames"]),
            num_workers=int(evaluation["num_workers"]),
            pin_memory=bool(evaluation.get("pin_memory", False)),
            seed=seed,
        )
        for task in evaluation["tasks"]
    }


def _act_selected_logits(output: dict, policy: dict, minimum_depth: int):
    segments = output["depth_outputs"]
    boundary_by_depth = torch.stack(
        [segment["boundary_logits"] for segment in segments], dim=1
    )
    q_by_depth = torch.stack([segment["q_logits"] for segment in segments], dim=1)
    halt_probabilities = torch.softmax(q_by_depth.float(), dim=-1)[..., 0]
    batch_size, maximum_depth = halt_probabilities.shape
    selected_depths = torch.full(
        (batch_size,), maximum_depth, dtype=torch.long, device=halt_probabilities.device
    )
    undecided = torch.ones(batch_size, dtype=torch.bool, device=halt_probabilities.device)
    halt_threshold = float(policy["act_halt_threshold"])
    for index in range(minimum_depth - 1, maximum_depth - 1):
        halt = undecided & (halt_probabilities[:, index] > halt_threshold)
        selected_depths[halt] = index + 1
        undecided &= ~halt
    rows = torch.arange(batch_size, device=selected_depths.device)
    return boundary_by_depth[rows, selected_depths - 1], selected_depths


@torch.inference_mode()
def evaluate_task_policies(
    model,
    loader,
    device: torch.device,
    *,
    family: str,
    policies: list[dict],
    tolerances: tuple[int, ...],
    minimum_act_depth: int | None,
    prediction_paths: dict[str, Path],
    stage: int,
    task: str,
):
    model.eval()
    accumulators = {policy["name"]: EventMetricAccumulator(tolerances) for policy in policies}
    all_predictions = {policy["name"]: [] for policy in policies}
    all_targets = {policy["name"]: [] for policy in policies}
    depth_sums = {policy["name"]: 0.0 for policy in policies}
    depth_counts = {policy["name"]: 0 for policy in policies}
    depth_histograms = {policy["name"]: {} for policy in policies}
    depth_accumulators = {policy["name"]: {} for policy in policies}
    depth_predictions = {policy["name"]: {} for policy in policies}
    depth_targets = {policy["name"]: {} for policy in policies}

    temporary_paths = {
        name: path.with_suffix(path.suffix + ".tmp") for name, path in prediction_paths.items()
    }
    for path in prediction_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    handles = {
        name: temporary.open("w", encoding="utf-8")
        for name, temporary in temporary_paths.items()
    }
    started = time.perf_counter()
    try:
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = model(
                batch["motion"],
                batch["frame_mask"],
                transition_mask=batch["transition_mask"],
                **({"force_full_depth": True} if family == "ta_hrm_act" else {}),
            )
            for policy in policies:
                name = policy["name"]
                if family == "ta_hrm_act":
                    logits, selected_depths = _act_selected_logits(
                        output, policy, int(minimum_act_depth)
                    )
                else:
                    logits = output["boundary_logits"]
                    selected_depths = None
                decoded = decode_batch(
                    logits,
                    None,
                    batch["transition_mask"],
                    threshold=float(policy["threshold"]),
                    min_distance=int(policy["min_distance_frames"]),
                )
                for row, events in enumerate(decoded):
                    targets = torch.nonzero(
                        batch["boundary_hard"][row].bool()
                        & batch["transition_mask"][row],
                        as_tuple=False,
                    ).flatten().float().tolist()
                    crop_start = int(batch["crop_starts"][row])
                    global_targets = [float(value + crop_start) for value in targets]
                    global_events = [
                        BoundaryEvent(event.transition + crop_start, event.score)
                        for event in events
                    ]
                    accumulators[name].update(global_events, global_targets)
                    all_predictions[name].append(global_events)
                    all_targets[name].append(global_targets)
                    depth = None if selected_depths is None else int(selected_depths[row].item())
                    if depth is not None:
                        depth_sums[name] += depth
                        depth_counts[name] += 1
                        histogram = depth_histograms[name]
                        histogram[depth] = histogram.get(depth, 0) + 1
                        depth_accumulators[name].setdefault(
                            depth, EventMetricAccumulator(tolerances)
                        ).update(global_events, global_targets)
                        depth_predictions[name].setdefault(depth, []).append(global_events)
                        depth_targets[name].setdefault(depth, []).append(global_targets)
                    record = {
                        "stage": stage,
                        "task": task,
                        "policy": name,
                        "sequence_id": str(batch["sequence_ids"][row]),
                        "boundary_ordinal": batch["target_boundary_ordinals"][row],
                        "crop_start": crop_start,
                        "targets": global_targets,
                        "predictions": [
                            {"transition": event.transition, "score": event.score}
                            for event in global_events
                        ],
                        "compute_depth": depth,
                    }
                    handles[name].write(json.dumps(record, ensure_ascii=False) + "\n")
            del batch, output
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
    except Exception:
        for handle in handles.values():
            handle.close()
        for temporary in temporary_paths.values():
            temporary.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()
        for name, temporary in temporary_paths.items():
            temporary.replace(prediction_paths[name])

    results = {}
    for policy in policies:
        name = policy["name"]
        metrics = accumulators[name].compute()
        for tolerance in tolerances:
            metrics[f"ap@{tolerance}"] = event_average_precision(
                all_predictions[name], all_targets[name], tolerance
            )
        if depth_counts[name]:
            metrics["mean_high_cycles"] = depth_sums[name] / depth_counts[name]
            for depth in range(1, max(depth_histograms[name]) + 1):
                metrics[f"fraction_{depth}_cycles"] = (
                    depth_histograms[name].get(depth, 0) / depth_counts[name]
                )
            metrics_by_depth = {}
            for depth, accumulator in sorted(depth_accumulators[name].items()):
                depth_metrics = accumulator.compute()
                for tolerance in tolerances:
                    depth_metrics[f"ap@{tolerance}"] = event_average_precision(
                        depth_predictions[name][depth], depth_targets[name][depth], tolerance
                    )
                metrics_by_depth[str(depth)] = depth_metrics
            metrics["metrics_by_selected_depth"] = metrics_by_depth
        results[name] = {
            "metrics": metrics,
            "timing": {
                "shared_policy_pass_elapsed_seconds": elapsed,
                "unique_sequences_per_second": accumulators[name].sequences
                / max(elapsed, 1e-12),
            },
        }
    return results


def aggregate_summaries(model_summaries: list[dict]) -> dict:
    groups = {}
    for summary in model_summaries:
        for policy, values in summary["policies"].items():
            groups.setdefault((summary["family"], policy), []).append((summary["seed"], values))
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
            values = [float(item[key]) for _, item in rows]
            metrics[key] = {
                "mean": statistics.mean(values),
                "sample_standard_deviation": statistics.stdev(values),
                "values_by_seed": {str(seed): float(item[key]) for seed, item in rows},
            }
        cycle_values = [
            float(item["final_stage_mean_high_cycles"])
            for _, item in rows
            if item.get("final_stage_mean_high_cycles") is not None
        ]
        if cycle_values:
            metrics["final_stage_mean_high_cycles"] = {
                "mean": statistics.mean(cycle_values),
                "sample_standard_deviation": statistics.stdev(cycle_values),
            }
        aggregate[f"{family}__{policy}"] = metrics
    return aggregate


def write_aggregate_csv(path: Path, aggregate: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model_policy", "metric", "mean", "sample_standard_deviation"])
        for group, metrics in aggregate.items():
            for metric, values in metrics.items():
                writer.writerow(
                    [group, metric, values["mean"], values["sample_standard_deviation"]]
                )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    lock_path = args.lock_config.resolve()
    lock = load_yaml(lock_path)
    validate_cl_test_lock(lock)
    calibration, policy_lock = load_and_verify_source_locks(PROJECT_ROOT, lock)
    revision = require_committed_clean_repository(lock_path)
    if args.preflight:
        print(
            f"cl_final_test_preflight_complete protocol={lock['protocol_id']} "
            f"git_revision={revision} test_accessed=false"
        )
        return
    if not args.allow_test:
        raise SystemExit("Refusing to open the held-out CL test split without --allow-test.")

    device = torch.device(args.device)
    gpu_name = validate_gpu(device, lock["evaluation"].get("required_gpu_name"))
    data_root = args.data_root.resolve()
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "outputs" / "final_test" / f"cl_final_test_v1_{timestamp}"
    else:
        output_dir = args.output_dir.resolve()
    if output_dir.exists() and not args.resume:
        raise FileExistsError("Output directory exists; pass --resume to continue safely.")
    output_dir.mkdir(parents=True, exist_ok=True)
    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=lock_path,
        resumed=args.resume,
        log_name="evaluation.log",
    )
    snapshot = output_dir / "locked_protocol.yaml"
    if snapshot.exists():
        if sha256_file(snapshot) != sha256_file(lock_path):
            raise ValueError("Cannot resume: the locked protocol snapshot changed.")
    else:
        shutil.copy2(lock_path, snapshot)

    # The output and immutable provenance snapshot exist before the first held-out
    # membership or annotation file is opened. Any gated access is therefore tied
    # to a recoverable run directory, even if task construction is interrupted.
    verify_test_split(data_root, lock["test_split"])
    _, timeline_sha = verify_runtime_annotation(data_root, lock)
    definition = load_yaml(PROJECT_ROOT / lock["source_locks"]["task_definition"]["path"])
    manifest, audit = build_test_manifest(data_root, lock, definition, timeline_sha)

    manifest_path = output_dir / "test_task_manifest.json"
    audit_path = output_dir / "test_task_audit.json"
    if manifest_path.exists():
        if load_json(manifest_path) != manifest:
            raise ValueError("Cannot resume: deterministic test task manifest changed.")
    else:
        write_json(manifest_path, manifest)
    if not audit_path.exists():
        write_json(audit_path, audit)

    input_lock = {
        "protocol_id": lock["protocol_id"],
        "lock_sha256": sha256_file(lock_path),
        "git_revision": revision,
        "test_split_sha256": lock["test_split"]["sha256"],
        "timeline_annotation_sha256": timeline_sha,
        "test_task_manifest_sha256": sha256_file(manifest_path),
        "test_accessed": True,
        "gpu": gpu_name,
    }
    input_lock_path = output_dir / "input_lock.json"
    if input_lock_path.exists() and load_json(input_lock_path) != input_lock:
        raise ValueError("Cannot resume: final-test input lock changed.")
    write_json(input_lock_path, input_lock)

    calibration_models = {model["id"]: model for model in calibration["models"]}
    tasks = [str(task) for task in lock["evaluation"]["tasks"]]
    tolerances = tuple(int(value) for value in lock["evaluation"]["tolerances_frames"])
    primary_tolerance = int(lock["evaluation"]["primary_tolerance_frames"])
    model_summaries = []
    for model_index, model_lock in enumerate(policy_lock["models"], start=1):
        identifier = model_lock["id"]
        family = model_lock["family"]
        seed = int(model_lock["seed"])
        source_model = calibration_models[identifier]
        model_output = output_dir / "models" / identifier
        summary_path = model_output / "continual_summary.json"
        matrix_path = model_output / "performance_matrix.json"
        complete_path = model_output / "complete.json"
        if (
            args.resume
            and summary_path.is_file()
            and matrix_path.is_file()
            and complete_path.is_file()
        ):
            complete = load_json(complete_path)
            if complete.get("lock_sha256") != sha256_file(lock_path):
                raise ValueError(f"Cannot resume {identifier}: lock digest changed.")
            print(f"[{model_index}/9] skip_complete={identifier}", flush=True)
            model_summaries.append(load_json(summary_path))
            continue

        print(f"[{model_index}/9] evaluating={identifier}", flush=True)
        run_dir = PROJECT_ROOT / source_model["run_dir"]
        config = load_json(run_dir / "config.json")
        if int(config["seed"]) != seed:
            raise ValueError(f"Configuration seed mismatch for {identifier}.")
        if config["model"]["name"] != source_model["expected_model_name"]:
            raise ValueError(f"Architecture mismatch for {identifier}.")
        seed_everything(seed)
        model = build_model(config["model"]).to(device)
        loaders = make_test_loaders(data_root, config, manifest, seed, lock)
        minimum_act_depth = (
            int(config["model"].get("act_min_high_cycles", 1))
            if family == "ta_hrm_act"
            else None
        )
        policies = model_lock["policies"]
        matrix = []
        for stage in range(0, 5):
            checkpoint_spec = None
            if stage:
                checkpoint_spec = source_model["stage_checkpoints"][stage]
                checkpoint_path = verify_locked_file(
                    PROJECT_ROOT, checkpoint_spec, f"{identifier} stage-{stage} checkpoint"
                )
                load_checkpoint(checkpoint_path, model, device=device)
            for task_index, task in enumerate(tasks, start=1):
                prediction_paths = {
                    policy["name"]: model_output
                    / "predictions"
                    / f"stage_{stage:02d}"
                    / task
                    / f"{policy['name']}.jsonl"
                    for policy in policies
                }
                evaluated = evaluate_task_policies(
                    model,
                    loaders[task],
                    device,
                    family=family,
                    policies=policies,
                    tolerances=tolerances,
                    minimum_act_depth=minimum_act_depth,
                    prediction_paths=prediction_paths,
                    stage=stage,
                    task=task,
                )
                for policy in policies:
                    name = policy["name"]
                    metrics = evaluated[name]["metrics"]
                    row = {
                        "stage": stage,
                        "trained_task": tasks[stage - 1] if stage else None,
                        "eval_task": task,
                        "learned": task_index <= stage,
                        "policy": name,
                        "role": "secondary" if name == "compute_efficient" else "primary",
                        "threshold": float(policy["threshold"]),
                        "min_distance_frames": int(policy["min_distance_frames"]),
                        **(
                            {"act_halt_threshold": float(policy["act_halt_threshold"])}
                            if family == "ta_hrm_act"
                            else {}
                        ),
                        "checkpoint": checkpoint_spec,
                        "prediction_file": str(prediction_paths[name].relative_to(output_dir)),
                        "test_accessed": True,
                        **metrics,
                        "timing": evaluated[name]["timing"],
                    }
                    matrix.append(row)
                    print(
                        f"stage={stage} model={identifier} policy={name} task={task} "
                        f"f1@{primary_tolerance}={metrics[f'f1@{primary_tolerance}']:.6f}",
                        flush=True,
                    )

        policy_summaries = {}
        for policy in policies:
            name = policy["name"]
            policy_matrix = [row for row in matrix if row["policy"] == name]
            values = continual_summary(policy_matrix, tasks, primary_tolerance)
            final_rows = [row for row in policy_matrix if int(row["stage"]) == 4]
            values["final_stage_mean_high_cycles"] = (
                statistics.mean(float(row["mean_high_cycles"]) for row in final_rows)
                if family == "ta_hrm_act"
                else None
            )
            policy_summaries[name] = values
        model_summary = {
            "id": identifier,
            "family": family,
            "seed": seed,
            "split": "test",
            "test_accessed": True,
            "task_order": tasks,
            "lock_sha256": sha256_file(lock_path),
            "test_task_manifest_sha256": sha256_file(manifest_path),
            "policies": policy_summaries,
        }
        model_output.mkdir(parents=True, exist_ok=True)
        write_json(matrix_path, matrix)
        write_json(summary_path, model_summary)
        write_json(
            complete_path,
            {
                "status": "complete",
                "lock_sha256": sha256_file(lock_path),
                "matrix_rows": len(matrix),
                "test_accessed": True,
            },
        )
        model_summaries.append(model_summary)
        write_json(output_dir / "model_summaries.json", model_summaries)
        del model, loaders
        torch.cuda.empty_cache()

    aggregate = aggregate_summaries(model_summaries)
    write_json(output_dir / "aggregate.json", aggregate)
    write_aggregate_csv(output_dir / "aggregate.csv", aggregate)
    matrix_rows = sum(
        len(load_json(output_dir / "models" / summary["id"] / "performance_matrix.json"))
        for summary in model_summaries
    )
    expected_rows = int(lock["evaluation"]["expected_matrix_rows"])
    if matrix_rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} final-test matrix rows, found {matrix_rows}.")
    write_json(
        output_dir / "complete.json",
        {
            "status": "cl_final_test_complete",
            "protocol_id": lock["protocol_id"],
            "lock_sha256": sha256_file(lock_path),
            "git_revision": revision,
            "models_completed": [summary["id"] for summary in model_summaries],
            "matrix_rows": matrix_rows,
            "test_task_manifest_sha256": sha256_file(manifest_path),
            "test_accessed": True,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"cl_final_test_complete={output_dir}", flush=True)


if __name__ == "__main__":
    main()
