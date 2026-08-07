from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.continual.metrics import continual_summary
from ta_hrm.data.compmo import build_dataloader
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import load_checkpoint, save_checkpoint, write_json
from ta_hrm.training.engine import evaluate, train_epoch, train_epoch_wang
from ta_hrm.training.losses import loss_config_from_dict
from ta_hrm.utils.config import load_yaml, seed_everything
from ta_hrm.utils.provenance import initialize_run_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run naive, randomly initialized Task-IL boundary detection."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--epochs-per-task", type=int, default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume from checkpoints/recovery.pt in an existing continual run.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "continual")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_protocol(
    protocol_path: Path,
    config_path: Path,
    manifest_path: Path,
    config: dict,
    manifest: dict,
    seed: int,
) -> dict:
    """Validate and apply the versioned Task-IL experiment protocol."""

    protocol = load_yaml(protocol_path)
    if protocol.get("setting") != "task_incremental":
        raise ValueError("Protocol must declare setting: task_incremental.")
    if protocol.get("strategy") != "naive_sequential":
        raise ValueError("Primary protocol must use naive sequential training.")
    if protocol.get("initialization") != "random":
        raise ValueError("Primary protocol requires random initialization.")
    mitigation = protocol.get("continual_mitigation", {})
    if any(bool(value) for value in mitigation.values()):
        raise ValueError("Primary comparison must not enable continual-learning mitigation.")
    if protocol.get("test_split_locked") is not True:
        raise ValueError("The test split must remain locked during continual training.")
    if seed not in [int(value) for value in protocol["seeds"]]:
        raise ValueError(f"Seed {seed} is not registered in the protocol.")

    model_name = config["model"]["name"]
    if model_name not in protocol["models"]:
        raise ValueError(f"Model {model_name!r} is not registered in the protocol.")
    model_spec = protocol["models"][model_name]
    locked_config = (PROJECT_ROOT / model_spec["config"]).resolve()
    if config_path.resolve() != locked_config:
        raise ValueError(f"Protocol requires model config {locked_config}.")
    if file_sha256(config_path) != model_spec["sha256"]:
        raise ValueError("Model configuration SHA-256 does not match the protocol.")

    manifest_protocol = manifest.get("protocol", {})
    if manifest_protocol.get("protocol_id") != protocol["protocol_id"]:
        raise ValueError("Manifest was not generated for the selected protocol.")
    if manifest_protocol.get("protocol_sha256") != file_sha256(protocol_path):
        raise ValueError("Manifest protocol SHA-256 does not match the selected protocol.")
    definition_spec = protocol["task_definition"]
    definition_path = (PROJECT_ROOT / definition_spec["path"]).resolve()
    if file_sha256(definition_path) != definition_spec["sha256"]:
        raise ValueError("Task definition SHA-256 does not match the protocol.")
    if manifest_protocol.get("task_definition_sha256") != definition_spec["sha256"]:
        raise ValueError("Manifest task-definition SHA-256 does not match the protocol.")
    if manifest["task_order"] != definition_spec["task_order"]:
        raise ValueError("Manifest task order does not match the protocol.")

    manifest_spec = protocol["manifest"]
    for task in manifest["task_order"]:
        task_spec = manifest["tasks"][task]
        if len(task_spec["train_instances"]) != int(manifest_spec["train_per_task"]):
            raise ValueError(f"Task {task!r} has the wrong training count.")
        if len(task_spec["val_instances"]) != int(manifest_spec["val_per_task"]):
            raise ValueError(f"Task {task!r} has the wrong validation count.")

    locked_training = protocol["training"]
    if config["training"]["batch_size"] != int(locked_training["batch_size"]):
        raise ValueError("Model batch size does not match the protocol.")
    if config["training"].get("val_batch_size") != int(
        locked_training["val_batch_size"]
    ):
        raise ValueError("Validation batch size does not match the protocol.")
    if config["training"]["gradient_accumulation"] != int(
        locked_training["gradient_accumulation"]
    ):
        raise ValueError("Gradient accumulation does not match the protocol.")

    evaluation = protocol["evaluation"]
    policies = evaluation.get("policies", {}).get(model_name, [])
    policy_names = [str(policy.get("name")) for policy in policies]
    if not policy_names or len(policy_names) != len(set(policy_names)):
        raise ValueError("Evaluation policies must be non-empty and uniquely named.")
    if model_name == "ta_hrm_act":
        if policy_names != ["best_quality", "compute_efficient"]:
            raise ValueError("ACT requires locked quality and compute policies.")
        for policy in policies:
            threshold = float(policy["act_halt_threshold"])
            if not 0.0 < threshold < 1.0:
                raise ValueError("ACT halt thresholds must be in (0, 1).")
    decoder = config["decoder"]
    if float(decoder["threshold"]) != float(evaluation["decoder_threshold"]):
        raise ValueError("Decoder threshold does not match the protocol.")
    if int(decoder["min_distance_frames"]) != int(evaluation["min_distance_frames"]):
        raise ValueError("Minimum boundary distance does not match the protocol.")
    if list(decoder["tolerances_frames"]) != list(evaluation["tolerances_frames"]):
        raise ValueError("Evaluation tolerances do not match the protocol.")

    config["seed"] = int(seed)
    config["training"]["epochs"] = int(locked_training["epochs_per_task"])
    config["training"]["q_epochs_per_task"] = int(
        locked_training["q_epochs_per_task"]
    )
    config["training"]["early_stopping_patience"] = int(
        locked_training["early_stopping_patience"]
    )
    config["training"]["checkpoint_interval_batches"] = int(
        locked_training["checkpoint_interval_batches"]
    )
    config["training"]["warmup_ratio"] = float(locked_training["warmup_ratio"])
    return protocol


def load_manifest(path: Path) -> tuple[list[str], dict, dict]:
    """Validate the sequence-disjoint boundary-window Task-IL manifest."""

    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2:
        raise ValueError("Task-IL requires a schema-version 2 manifest.")
    order, tasks = manifest.get("task_order"), manifest.get("tasks")
    if not isinstance(order, list) or not order or not isinstance(tasks, dict):
        raise ValueError("Manifest requires non-empty task_order and tasks fields.")
    if manifest.get("task_unit") != "boundary_centered_window":
        raise ValueError("Task instances must be boundary-centered windows.")
    if manifest.get("sequence_disjoint_across_tasks") is not True:
        raise ValueError("Sequences must be disjoint across tasks.")

    split_ids: dict[str, set[str]] = {}
    for split_key in ("train_instances", "val_instances"):
        identifiers: list[str] = []
        for task in order:
            instances = tasks.get(task, {}).get(split_key)
            if not isinstance(instances, list) or not instances:
                raise ValueError(f"Task {task!r} requires {split_key}.")
            for item in instances:
                if not {"sample_id", "boundary_ordinal"} <= item.keys():
                    raise ValueError("Task instances require sample_id and boundary_ordinal.")
                identifiers.append(str(item["sample_id"]))
        if len(identifiers) != len(set(identifiers)):
            raise ValueError(f"A sequence occurs more than once across {split_key}.")
        split_ids[split_key] = set(identifiers)
    if split_ids["train_instances"] & split_ids["val_instances"]:
        raise ValueError("Training and validation task sequences overlap.")
    return [str(task) for task in order], tasks, manifest


def cosine_schedule(optimizer, total_steps: int, warmup_ratio: float) -> LambdaLR:
    """Create the same warm-up and cosine schedule used for IID training."""

    warmup_steps = round(total_steps * warmup_ratio)

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return LambdaLR(optimizer, factor)


def make_loader(data_root: Path, split: str, instances: list[dict], config: dict, seed: int):
    data, training = config["data"], config["training"]
    return build_dataloader(
        data_root,
        split,
        instances=instances,
        batch_size=(
            training["batch_size"]
            if split == "train"
            else training.get("val_batch_size", training["batch_size"])
        ),
        crop_frames=data.get("crop_frames"),
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=data["num_workers"],
        pin_memory=data.get("pin_memory", False),
        seed=seed,
    )


def optimizer_for(model, training: dict) -> AdamW:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The selected stage has no trainable parameters.")
    return AdamW(parameters, lr=training["learning_rate"], weight_decay=training["weight_decay"])


def train_stage(
    *,
    model,
    train_loader,
    val_loader,
    device,
    loss_config,
    config: dict,
    epochs: int,
    checkpoint: Path,
    recovery_path: Path,
    stage_label: str,
    stage_index: int,
    task_name: str,
    phase: str,
    wang_supervision: bool,
    resume_progress: dict | None = None,
) -> tuple[int, float, list[dict]]:
    """Train one recoverable task-local stage and restore its best checkpoint."""

    training, decoder = config["training"], config["decoder"]
    optimizer = optimizer_for(model, training)
    updates = (
        len(train_loader) * config["model"].get("high_cycles", 1)
        if wang_supervision
        else math.ceil(len(train_loader) / training["gradient_accumulation"])
    )
    scheduler = cosine_schedule(optimizer, updates * epochs, training["warmup_ratio"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(training["amp"] and device.type == "cuda")
    )
    tolerance = int(training["checkpoint_tolerance_frames"])
    patience = int(training["early_stopping_patience"])
    best_score, best_epoch, stale = -1.0, 0, 0
    history: list[dict] = []
    start_epoch = 1
    resume_step = 0
    resume_sums: dict[str, float] = {}
    resume_batches = 0

    if resume_progress is not None:
        if (
            int(resume_progress.get("stage", -1)) != stage_index
            or resume_progress.get("task") != task_name
            or resume_progress.get("phase") != phase
        ):
            raise ValueError("Recovery progress does not match the requested task stage.")
        recovery = load_checkpoint(
            recovery_path,
            model,
            optimizer=optimizer,
            device=device,
            restore_rng=True,
        )
        if "scheduler_state_dict" in recovery:
            scheduler.load_state_dict(recovery["scheduler_state_dict"])
        if "scaler_state_dict" in recovery:
            scaler.load_state_dict(recovery["scaler_state_dict"])
        start_epoch = int(resume_progress.get("epoch", 1))
        resume_step = int(resume_progress.get("next_batch", 0))
        resume_sums = {
            key: float(value)
            for key, value in resume_progress.get("train_sums", {}).items()
        }
        resume_batches = int(resume_progress.get("train_batches", 0))
        history = list(resume_progress.get("history", []))
        best_score = float(resume_progress.get("best_score", -1.0))
        best_epoch = int(resume_progress.get("best_epoch", 0))
        stale = int(resume_progress.get("stale_epochs", 0))
        if stale >= patience:
            start_epoch = epochs + 1
        print(
            f"resumed_stage={stage_label} epoch={start_epoch} "
            f"next_batch={resume_step + 1}",
            flush=True,
        )

    for epoch in range(start_epoch, epochs + 1):
        train_loader.dataset.set_epoch(epoch)
        sampler = getattr(train_loader, "sampler", None)
        sampler_handles_resume = hasattr(sampler, "set_epoch")
        if sampler_handles_resume:
            sampler.set_epoch(
                epoch,
                start_sample=resume_step * int(training["batch_size"]),
            )
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(int(config["seed"]) + stage_index + epoch)

        checkpoint_interval = int(training.get("checkpoint_interval_batches", 64))
        last_checkpoint_step = resume_step

        def report_progress(step, total, sums, batches, did_update, active_scaler):
            nonlocal last_checkpoint_step
            should_save = did_update and (
                step == total or step - last_checkpoint_step >= checkpoint_interval
            )
            if not should_save:
                return
            partial_metrics = {
                key: value / max(batches, 1) for key, value in sums.items()
            }
            save_checkpoint(
                recovery_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=active_scaler,
                epoch=epoch,
                config=config,
                metrics={"train_partial": partial_metrics},
                capture_rng=True,
                progress={
                    "stage": stage_index,
                    "task": task_name,
                    "phase": phase,
                    "epoch": epoch,
                    "next_batch": step,
                    "train_sums": sums,
                    "train_batches": batches,
                    "history": history,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "stale_epochs": stale,
                },
            )
            last_checkpoint_step = step
            print(
                f"continual_recovery_saved stage={stage_index} phase={phase} "
                f"batch={step}",
                flush=True,
            )

        if wang_supervision:
            train_metrics = train_epoch_wang(
                model,
                train_loader,
                optimizer,
                device,
                loss_config,
                supervision_segments=int(config["model"]["high_cycles"]),
                gradient_clip=training["gradient_clip"],
                amp=training["amp"],
                scheduler=scheduler,
                scaler=scaler,
                start_step=0 if sampler_handles_resume else resume_step,
                initial_sums=resume_sums,
                initial_batches=resume_batches,
                step_offset=resume_step if sampler_handles_resume else 0,
                memory_cleanup_interval=int(
                    training.get("host_memory_cleanup_interval_batches", 0)
                ),
                progress_callback=report_progress,
            )
        else:
            train_metrics = train_epoch(
                model,
                train_loader,
                optimizer,
                device,
                loss_config,
                gradient_accumulation=training["gradient_accumulation"],
                gradient_clip=training["gradient_clip"],
                amp=training["amp"],
                scheduler=scheduler,
                scaler=scaler,
                start_step=0 if sampler_handles_resume else resume_step,
                initial_sums=resume_sums,
                initial_batches=resume_batches,
                step_offset=resume_step if sampler_handles_resume else 0,
                memory_cleanup_interval=int(
                    training.get("host_memory_cleanup_interval_batches", 0)
                ),
                progress_callback=report_progress,
            )
        validation = evaluate(
            model,
            val_loader,
            device,
            loss_config,
            threshold=decoder["threshold"],
            min_distance=decoder["min_distance_frames"],
            tolerances=tuple(decoder["tolerances_frames"]),
            force_full_depth=True if wang_supervision and hasattr(model, "q_head") else None,
        )
        score = float(validation[f"f1@{tolerance}"])
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation})
        print(
            f"stage={stage_label} epoch={epoch}/{epochs} "
            f"train_loss={train_metrics['loss']:.5f} "
            f"val_f1@{tolerance}={score:.5f}",
            flush=True,
        )
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            save_checkpoint(
                checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                config=config,
                metrics=validation,
            )
            should_stop = False
        else:
            stale += 1
            should_stop = stale >= patience
        save_checkpoint(
            recovery_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            config=config,
            metrics=validation,
            capture_rng=True,
            progress={
                "stage": stage_index,
                "task": task_name,
                "phase": phase,
                "epoch": epoch + 1,
                "next_batch": 0,
                "train_sums": {},
                "train_batches": 0,
                "history": history,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "stale_epochs": stale,
            },
        )
        resume_step, resume_sums, resume_batches = 0, {}, 0
        if should_stop:
            break
    if best_epoch == 0:
        raise RuntimeError(f"No checkpoint selected for {stage_label}.")
    load_checkpoint(checkpoint, model, device=device)
    return best_epoch, best_score, history


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    protocol_path = args.protocol_config.resolve()
    manifest_path = args.task_manifest.resolve()
    config = load_yaml(config_path)
    task_order, task_specs, manifest = load_manifest(manifest_path)
    protocol = validate_protocol(
        protocol_path,
        config_path,
        manifest_path,
        config,
        manifest,
        int(args.seed),
    )
    seed = int(args.seed)
    seed_everything(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(config["model"]).to(device)
    model_name = config["model"]["name"]
    if model_name not in {"ta_hrm", "ta_hrm_act", "transition_transformer"}:
        raise ValueError(f"Unsupported publication model: {model_name!r}.")

    locked_epochs = int(protocol["training"]["epochs_per_task"])
    if args.epochs_per_task is not None and int(args.epochs_per_task) != locked_epochs:
        raise ValueError("--epochs-per-task does not match the selected protocol.")

    if args.resume is None:
        run_name = args.run_name or datetime.now().strftime(
            f"{model_name}_naive_seed{seed}_%Y%m%d_%H%M%S"
        )
        output_dir = args.output_dir / run_name
        output_dir.mkdir(parents=True, exist_ok=False)
        write_json(output_dir / "config.json", config)
        write_json(output_dir / "task_manifest.json", manifest)
        write_json(output_dir / "protocol.json", protocol)
        write_json(output_dir / "initialization.json", {"mode": "random_initialization"})
        write_json(
            output_dir / "input_hashes.json",
            {
                "model_config_sha256": file_sha256(config_path),
                "protocol_sha256": file_sha256(protocol_path),
                "task_manifest_sha256": file_sha256(manifest_path),
                "task_definition_sha256": protocol["task_definition"]["sha256"],
            },
        )
    else:
        resume_path = args.resume.resolve()
        if not resume_path.is_file() or resume_path.parent.name != "checkpoints":
            raise ValueError("--resume must point to an existing checkpoints/recovery.pt.")
        output_dir = resume_path.parent.parent
        if json.loads((output_dir / "config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("Resume config does not match the existing run.")
        if json.loads(
            (output_dir / "task_manifest.json").read_text(encoding="utf-8")
        ) != manifest:
            raise ValueError("Resume manifest does not match the existing run.")
        if json.loads((output_dir / "protocol.json").read_text(encoding="utf-8")) != protocol:
            raise ValueError("Resume protocol does not match the existing run.")

    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=None if args.resume is not None else protocol_path,
        resumed=args.resume is not None,
    )

    training, decoder = config["training"], config["decoder"]
    epochs = int(training["epochs"])
    q_epochs = int(training.get("q_epochs_per_task", epochs))
    base_loss = loss_config_from_dict(config["loss"])
    boundary_loss = replace(base_loss, boundary_weight=1.0, act_q_weight=0.0)
    q_loss = replace(base_loss, boundary_weight=0.0)
    tolerance = int(training["checkpoint_tolerance_frames"])
    matrix_path = output_dir / "performance_matrix.json"
    histories_path = output_dir / "task_training_history.json"
    matrix: list[dict] = (
        json.loads(matrix_path.read_text(encoding="utf-8"))
        if matrix_path.exists()
        else []
    )
    histories: dict[str, dict] = (
        json.loads(histories_path.read_text(encoding="utf-8"))
        if histories_path.exists()
        else {}
    )
    recovery_path = output_dir / "checkpoints" / "recovery.pt"
    resume_progress: dict | None = None
    next_stage = 1
    if args.resume is not None:
        recovery = load_checkpoint(
            args.resume,
            model,
            device=device,
            restore_rng=True,
        )
        if recovery.get("config") != config:
            raise ValueError("Recovery checkpoint config does not match the run config.")
        resume_progress = dict(recovery.get("progress", {}))
        next_stage = int(resume_progress.get("next_stage", resume_progress.get("stage", 1)))
        print(
            f"continual_resumed={args.resume} next_stage={next_stage} "
            f"phase={resume_progress.get('phase')}",
            flush=True,
        )

    def save_transition(progress: dict, metrics: dict) -> None:
        save_checkpoint(
            recovery_path,
            model=model,
            epoch=int(progress.get("stage", 0)),
            config=config,
            metrics=metrics,
            capture_rng=True,
            progress=progress,
        )

    def evaluate_all(stage: int, trained_task: str | None) -> None:
        matrix[:] = [row for row in matrix if int(row["stage"]) != stage]
        policies = protocol["evaluation"]["policies"][model_name]
        original_halt_threshold = getattr(model, "act_halt_threshold", None)
        try:
            for policy in policies:
                if model_name == "ta_hrm_act":
                    model.act_halt_threshold = float(policy["act_halt_threshold"])
                for task_index, task in enumerate(task_order, start=1):
                    loader = make_loader(
                        args.data_root,
                        "val",
                        task_specs[task]["val_instances"],
                        config,
                        seed,
                    )
                    metrics = evaluate(
                        model,
                        loader,
                        device,
                        q_loss if model_name == "ta_hrm_act" else boundary_loss,
                        threshold=decoder["threshold"],
                        min_distance=decoder["min_distance_frames"],
                        tolerances=tuple(decoder["tolerances_frames"]),
                    )
                    matrix.append(
                        {
                            "stage": stage,
                            "trained_task": trained_task,
                            "eval_task": task,
                            "learned": task_index <= stage,
                            "policy": policy["name"],
                            **metrics,
                        }
                    )
                    print(
                        f"stage={stage} policy={policy['name']} eval_task={task} "
                        f"f1@{tolerance}={metrics[f'f1@{tolerance}']:.5f}",
                        flush=True,
                    )
        finally:
            if original_halt_threshold is not None:
                model.act_halt_threshold = original_halt_threshold

    if not matrix:
        evaluate_all(0, None)
        write_json(matrix_path, matrix)
        save_transition(
            {
                "phase": "between_tasks",
                "stage": 0,
                "completed_stage": 0,
                "next_stage": 1,
            },
            {"stage": 0, "task": None},
        )

    for stage in range(next_stage, len(task_order) + 1):
        task = task_order[stage - 1]
        train_loader = make_loader(
            args.data_root,
            "train",
            task_specs[task]["train_instances"],
            config,
            seed + stage,
        )
        val_loader = make_loader(
            args.data_root,
            "val",
            task_specs[task]["val_instances"],
            config,
            seed,
        )
        task_history: dict[str, list[dict]] = dict(histories.get(task, {}))
        active_progress = (
            resume_progress
            if resume_progress is not None
            and int(resume_progress.get("stage", -1)) == stage
            else None
        )

        if model_name == "ta_hrm_act":
            if active_progress is None or active_progress.get("phase") == "backbone":
                model.enable_backbone_training()
                _, _, task_history["boundary"] = train_stage(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    loss_config=boundary_loss,
                    config=config,
                    epochs=epochs,
                    checkpoint=(
                        output_dir
                        / "checkpoints"
                        / f"best_{stage:02d}_{task}_backbone.pt"
                    ),
                    recovery_path=recovery_path,
                    stage_label=f"{task}:backbone",
                    stage_index=stage,
                    task_name=task,
                    phase="backbone",
                    wang_supervision=True,
                    resume_progress=active_progress,
                )
                histories[task] = task_history
                write_json(histories_path, histories)
                save_transition(
                    {
                        "phase": "q_head",
                        "stage": stage,
                        "task": task,
                        "next_stage": stage,
                        "epoch": 1,
                        "next_batch": 0,
                        "history": [],
                    },
                    {"stage": stage, "task": task, "phase": "q_head_ready"},
                )
                active_progress = None
            model.enable_q_head_only_training()
            _, _, task_history["q_head"] = train_stage(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                loss_config=q_loss,
                config=config,
                epochs=q_epochs,
                checkpoint=(
                    output_dir / "checkpoints" / f"best_{stage:02d}_{task}_q_head.pt"
                ),
                recovery_path=recovery_path,
                stage_label=f"{task}:q_head",
                stage_index=stage,
                task_name=task,
                phase="q_head",
                wang_supervision=False,
                resume_progress=(
                    active_progress
                    if active_progress is not None
                    and active_progress.get("phase") == "q_head"
                    else None
                ),
            )
        else:
            _, _, task_history["boundary"] = train_stage(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                loss_config=boundary_loss,
                config=config,
                epochs=epochs,
                checkpoint=output_dir / "checkpoints" / f"best_{stage:02d}_{task}.pt",
                recovery_path=recovery_path,
                stage_label=task,
                stage_index=stage,
                task_name=task,
                phase="boundary",
                wang_supervision=model_name == "ta_hrm",
                resume_progress=(
                    active_progress
                    if active_progress is not None
                    and active_progress.get("phase") == "boundary"
                    else None
                ),
            )

        histories[task] = task_history
        write_json(histories_path, histories)
        evaluate_all(stage, task)
        write_json(matrix_path, matrix)
        save_checkpoint(
            output_dir / "checkpoints" / f"after_{stage:02d}_{task}.pt",
            model=model,
            epoch=stage,
            config=config,
            metrics={"stage": stage, "task": task},
        )
        save_transition(
            {
                "phase": "between_tasks",
                "stage": stage,
                "completed_stage": stage,
                "next_stage": stage + 1,
            },
            {"stage": stage, "task": task},
        )
        resume_progress = None

    policy_summaries = {}
    for policy in protocol["evaluation"]["policies"][model_name]:
        policy_name = policy["name"]
        policy_matrix = [row for row in matrix if row["policy"] == policy_name]
        policy_summaries[policy_name] = continual_summary(
            policy_matrix, task_order, tolerance
        )
    summary = {
        "model": model_name,
        "strategy": "naive",
        "initialization": "random",
        "protocol_id": protocol["protocol_id"],
        "protocol_kind": protocol["protocol_kind"],
        "seed": seed,
        "task_order": task_order,
        "epochs_per_task": epochs,
        "q_epochs_per_task": q_epochs if model_name == "ta_hrm_act" else None,
        "policies": policy_summaries,
    }
    write_json(output_dir / "continual_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
