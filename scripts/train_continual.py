from __future__ import annotations

import argparse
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
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--epochs-per-task", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "continual")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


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
    stage_label: str,
    wang_supervision: bool,
) -> tuple[int, float, list[dict]]:
    """Train one task-local stage and restore its best validation checkpoint."""

    training, decoder = config["training"], config["decoder"]
    optimizer = optimizer_for(model, training)
    updates = (
        len(train_loader) * config["model"].get("high_cycles", 1)
        if wang_supervision
        else math.ceil(len(train_loader) / training["gradient_accumulation"])
    )
    scheduler = cosine_schedule(optimizer, updates * epochs, training["warmup_ratio"])
    tolerance = int(training["checkpoint_tolerance_frames"])
    patience = int(training["early_stopping_patience"])
    best_score, best_epoch, stale = -1.0, 0, 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        train_loader.dataset.set_epoch(epoch)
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
        else:
            stale += 1
            if stale >= patience:
                break
    if best_epoch == 0:
        raise RuntimeError(f"No checkpoint selected for {stage_label}.")
    load_checkpoint(checkpoint, model, device=device)
    return best_epoch, best_score, history


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    task_order, task_specs, manifest = load_manifest(args.task_manifest)
    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(config["model"]).to(device)
    model_name = config["model"]["name"]
    if model_name not in {"ta_hrm", "ta_hrm_act", "transition_transformer"}:
        raise ValueError(f"Unsupported publication model: {model_name!r}.")

    run_name = args.run_name or datetime.now().strftime(f"{model_name}_naive_%Y%m%d_%H%M%S")
    output_dir = args.output_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "task_manifest.json", manifest)
    write_json(output_dir / "initialization.json", {"mode": "random_initialization"})
    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=args.config,
        resumed=False,
    )

    training, decoder = config["training"], config["decoder"]
    epochs = int(args.epochs_per_task or training["epochs"])
    q_epochs = int(training.get("q_epochs_per_task", epochs))
    base_loss = loss_config_from_dict(config["loss"])
    boundary_loss = replace(base_loss, boundary_weight=1.0, act_q_weight=0.0)
    q_loss = replace(base_loss, boundary_weight=0.0)
    tolerance = int(training["checkpoint_tolerance_frames"])
    matrix: list[dict] = []
    histories: dict[str, dict] = {}

    def evaluate_all(stage: int, trained_task: str | None) -> None:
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
                    **metrics,
                }
            )
            print(
                f"stage={stage} eval_task={task} "
                f"f1@{tolerance}={metrics[f'f1@{tolerance}']:.5f}",
                flush=True,
            )

    evaluate_all(0, None)
    for stage, task in enumerate(task_order, start=1):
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
        task_history: dict[str, list[dict]] = {}

        if model_name == "ta_hrm_act":
            model.enable_backbone_training()
            _, _, task_history["boundary"] = train_stage(
                model=model, train_loader=train_loader, val_loader=val_loader,
                device=device, loss_config=boundary_loss, config=config, epochs=epochs,
                checkpoint=output_dir / "checkpoints" / f"best_{stage:02d}_{task}_backbone.pt",
                stage_label=f"{task}:backbone", wang_supervision=True,
            )
            model.enable_q_head_only_training()
            _, _, task_history["q_head"] = train_stage(
                model=model, train_loader=train_loader, val_loader=val_loader,
                device=device, loss_config=q_loss, config=config, epochs=q_epochs,
                checkpoint=output_dir / "checkpoints" / f"best_{stage:02d}_{task}_q_head.pt",
                stage_label=f"{task}:q_head", wang_supervision=False,
            )
        else:
            _, _, task_history["boundary"] = train_stage(
                model=model, train_loader=train_loader, val_loader=val_loader,
                device=device, loss_config=boundary_loss, config=config, epochs=epochs,
                checkpoint=output_dir / "checkpoints" / f"best_{stage:02d}_{task}.pt",
                stage_label=task,
                wang_supervision=model_name == "ta_hrm",
            )

        histories[task] = task_history
        write_json(output_dir / "task_training_history.json", histories)
        evaluate_all(stage, task)
        write_json(output_dir / "performance_matrix.json", matrix)
        save_checkpoint(
            output_dir / "checkpoints" / f"after_{stage:02d}_{task}.pt",
            model=model,
            epoch=stage,
            config=config,
            metrics={"stage": stage, "task": task},
        )

    summary = continual_summary(matrix, task_order, tolerance)
    summary.update(
        {
            "model": model_name,
            "strategy": "naive",
            "initialization": "random",
            "task_order": task_order,
            "epochs_per_task": epochs,
            "q_epochs_per_task": q_epochs if model_name == "ta_hrm_act" else None,
        }
    )
    write_json(output_dir / "continual_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
