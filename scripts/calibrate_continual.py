from __future__ import annotations

import argparse
import json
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

from scripts.calibrate import (  # noqa: E402
    act_policy_statistics,
    cache_act_full_depth,
    select_act_policy,
)
from ta_hrm.data.compmo import build_dataloader  # noqa: E402
from ta_hrm.evaluation.calibration import (  # noqa: E402
    cache_validation_outputs,
    score_cached_decoder,
)
from ta_hrm.evaluation.continual_calibration import (  # noqa: E402
    macro_decoder_candidate,
    select_act_operating_points,
    select_macro_decoder,
    sha256_file,
    validate_calibration_protocol,
    verify_calibration_inputs,
)
from ta_hrm.models.factory import build_model  # noqa: E402
from ta_hrm.training.checkpoints import load_checkpoint, write_json  # noqa: E402
from ta_hrm.training.losses import loss_config_from_dict  # noqa: E402
from ta_hrm.utils.config import load_yaml, seed_everything  # noqa: E402
from ta_hrm.utils.provenance import initialize_run_provenance  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the locked post-training CL validation sweep. This command selects "
            "candidate policies only; it does not reconstruct final CL matrices or "
            "access the test split."
        )
    )
    parser.add_argument(
        "--protocol-config",
        type=Path,
        default=PROJECT_ROOT
        / "configs"
        / "evaluation"
        / "cl_validation_calibration_v1.yaml",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Fresh output directory. A timestamped directory is used by default.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--model-ids",
        nargs="+",
        default=None,
        help="Optional locked model IDs to run; all nine are used by default.",
    )
    return parser.parse_args()


def _git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def require_clean_tracked_worktree() -> str:
    status = _git_output("status", "--short", "--untracked-files=no")
    if status:
        raise RuntimeError(
            "Tracked repository files are modified. Commit the calibration runner "
            "before executing the locked sweep.\n" + status
        )
    return _git_output("rev-parse", "HEAD")


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def validation_loaders(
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


def decoder_sweep(
    task_caches: dict[str, list[dict]],
    *,
    thresholds: list[float],
    min_distances: list[int],
    tolerance: int,
) -> tuple[dict, list[dict]]:
    rows = []
    for threshold in thresholds:
        for min_distance in min_distances:
            task_metrics = {
                task: score_cached_decoder(
                    cached,
                    threshold=threshold,
                    min_distance=min_distance,
                    tolerance=tolerance,
                )
                for task, cached in task_caches.items()
            }
            rows.append(
                macro_decoder_candidate(
                    task_metrics,
                    threshold=threshold,
                    min_distance=min_distance,
                    tolerance=tolerance,
                )
            )
    return select_macro_decoder(rows, tolerance), rows


def calibrate_fixed_or_transformer(
    model,
    loaders: dict[str, object],
    device: torch.device,
    calibration: dict,
) -> tuple[dict, dict]:
    task_caches = {
        task: cache_validation_outputs(model, loader, device, use_offsets=False)
        for task, loader in loaders.items()
    }
    decoder = calibration["decoder"]
    tolerance = int(calibration["primary_tolerance_frames"])
    best, rows = decoder_sweep(
        task_caches,
        thresholds=[float(value) for value in decoder["thresholds"]],
        min_distances=[int(value) for value in decoder["min_distances_frames"]],
        tolerance=tolerance,
    )
    return best, {"decoder_candidates": rows}


def calibrate_act(
    model,
    loaders: dict[str, object],
    device: torch.device,
    config: dict,
    calibration: dict,
) -> tuple[dict, dict]:
    loss_config = loss_config_from_dict(config["loss"])
    full_caches = {
        task: cache_act_full_depth(model, loader, device, loss_config)
        for task, loader in loaders.items()
    }
    decoder = calibration["decoder"]
    act = calibration["act"]
    tolerance = int(calibration["primary_tolerance_frames"])
    minimum_depth = int(config["model"].get("act_min_high_cycles", 1))
    halt_rows = []
    decoder_sweeps = {}
    for halt_threshold in [float(value) for value in act["halt_thresholds"]]:
        selected_caches = {
            task: select_act_policy(
                cached,
                halt_threshold=halt_threshold,
                minimum_depth=minimum_depth,
            )
            for task, cached in full_caches.items()
        }
        best_decoder, rows = decoder_sweep(
            selected_caches,
            thresholds=[float(value) for value in decoder["thresholds"]],
            min_distances=[int(value) for value in decoder["min_distances_frames"]],
            tolerance=tolerance,
        )
        task_statistics = {
            task: act_policy_statistics(
                cached,
                threshold=float(best_decoder["threshold"]),
                min_distance=int(best_decoder["min_distance"]),
                tolerance=tolerance,
            )
            for task, cached in selected_caches.items()
        }
        count = len(task_statistics)
        halt_row = {
            "act_halt_threshold": halt_threshold,
            **best_decoder,
            "act_mean_high_cycles": sum(
                float(statistics["act_mean_high_cycles"])
                for statistics in task_statistics.values()
            )
            / count,
            "act_oracle_agreement": sum(
                float(statistics["act_oracle_agreement"])
                for statistics in task_statistics.values()
            )
            / count,
            "task_act_statistics": task_statistics,
        }
        halt_rows.append(halt_row)
        decoder_sweeps[str(halt_threshold)] = rows
        print(
            f"halt_threshold={halt_threshold:.2f} "
            f"macro_f1@{tolerance}={halt_row[f'macro_f1@{tolerance}']:.6f} "
            f"mean_cycles={halt_row['act_mean_high_cycles']:.4f}",
            flush=True,
        )

    compute_policy = next(
        policy for policy in act["policies"] if policy["name"] == "compute_efficient"
    )
    best_quality, compute_efficient = select_act_operating_points(
        halt_rows,
        tolerance=tolerance,
        max_absolute_f1_drop=float(compute_policy["max_absolute_f1_drop"]),
    )
    selected = {
        "best_quality": best_quality,
        "compute_efficient": compute_efficient,
    }
    return selected, {
        "halt_candidates": halt_rows,
        "decoder_candidates_by_halt": decoder_sweeps,
    }


def validate_run_inputs(model_spec: dict, protocol: dict) -> tuple[Path, dict, dict]:
    run_dir = PROJECT_ROOT / model_spec["run_dir"]
    config = load_json(run_dir / "config.json")
    manifest_path = run_dir / "task_manifest.json"
    manifest = load_json(manifest_path)
    expected_manifest_hash = protocol["source_training_protocol"]["task_manifest"][
        "sha256"
    ]
    if sha256_file(manifest_path) != expected_manifest_hash:
        raise ValueError(f"Task manifest mismatch in {run_dir}.")
    if config["model"]["name"] != model_spec["expected_model_name"]:
        raise ValueError(f"Model architecture mismatch in {run_dir}.")
    if int(config["seed"]) != int(model_spec["seed"]):
        raise ValueError(f"Model seed mismatch in {run_dir}.")
    return run_dir, config, manifest


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol_config.resolve()
    protocol = load_yaml(protocol_path)
    models = validate_calibration_protocol(protocol)
    verify_calibration_inputs(PROJECT_ROOT, protocol)
    git_revision = require_clean_tracked_worktree()

    requested = set(args.model_ids or [model["id"] for model in models])
    known = {model["id"] for model in models}
    if not requested or not requested <= known:
        raise ValueError(f"Unknown or empty --model-ids selection: {sorted(requested - known)}")
    selected_models = [model for model in models if model["id"] in requested]

    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = (
            PROJECT_ROOT
            / "outputs"
            / "continual_calibration"
            / f"{protocol['protocol_id']}_{timestamp}"
        )
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=protocol_path,
        resumed=False,
        log_name="calibration.log",
    )
    write_json(
        output_dir / "input_lock.json",
        {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256_file(protocol_path),
            "runner_git_revision": git_revision,
            "test_accessed": False,
            "model_ids": [model["id"] for model in selected_models],
        },
    )

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    calibration = protocol["validation_calibration"]
    tasks = [str(task) for task in calibration["tasks"]]
    expected_instances = int(calibration["instances_per_task"])
    summary = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(protocol_path),
        "runner_git_revision": git_revision,
        "split": "validation",
        "test_accessed": False,
        "status": "running",
        "models": {},
    }
    write_json(output_dir / "calibration_summary.json", summary)

    for index, model_spec in enumerate(selected_models, start=1):
        identifier = model_spec["id"]
        print(
            f"calibration_model={identifier} index={index}/{len(selected_models)}",
            flush=True,
        )
        run_dir, config, manifest = validate_run_inputs(model_spec, protocol)
        seed = int(model_spec["seed"])
        seed_everything(seed)
        model = build_model(config["model"]).to(device)
        checkpoint_spec = model_spec["stage_checkpoints"][4]
        checkpoint_path = PROJECT_ROOT / checkpoint_spec["path"]
        checkpoint = load_checkpoint(checkpoint_path, model, device=device)
        loaders = validation_loaders(
            args.data_root,
            config,
            manifest,
            tasks,
            seed,
            expected_instances,
        )

        model_output = output_dir / identifier
        model_output.mkdir(parents=True, exist_ok=False)
        if model_spec["family"] == "ta_hrm_act":
            selected, sweep = calibrate_act(
                model, loaders, device, config, calibration
            )
            write_json(model_output / "act_halt_sweep.json", sweep["halt_candidates"])
            write_json(
                model_output / "act_halt_decoder_sweeps.json",
                sweep["decoder_candidates_by_halt"],
            )
            write_json(model_output / "selected_candidates.json", selected)
        else:
            selected, sweep = calibrate_fixed_or_transformer(
                model, loaders, device, calibration
            )
            write_json(model_output / "decoder_sweep.json", sweep["decoder_candidates"])
            write_json(model_output / "selected_candidates.json", selected)

        model_summary = {
            "id": identifier,
            "family": model_spec["family"],
            "seed": seed,
            "source_run": str(run_dir.relative_to(PROJECT_ROOT)),
            "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
            "checkpoint_sha256": checkpoint_spec["sha256"],
            "checkpoint_epoch": checkpoint["epoch"],
            "validation_tasks": tasks,
            "validation_instances_per_task": expected_instances,
            "selected_candidates": selected,
        }
        write_json(model_output / "calibration.json", model_summary)
        summary["models"][identifier] = model_summary
        write_json(output_dir / "calibration_summary.json", summary)
        print(f"calibration_selected={identifier} {selected}", flush=True)
        del model, loaders
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary["status"] = "validation_sweep_complete"
    summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output_dir / "calibration_summary.json", summary)
    write_json(
        output_dir / "complete.json",
        {
            "status": summary["status"],
            "models_completed": list(summary["models"]),
            "test_accessed": False,
        },
    )
    print(f"calibration_complete={output_dir}", flush=True)


if __name__ == "__main__":
    main()
