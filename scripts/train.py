from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:
    import resource
except ImportError:  # pragma: no cover - Windows development environment
    resource = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.data.compmo import build_dataloader
from ta_hrm.evaluation.calibration import cache_validation_outputs, calibrate_decoder
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import (
    load_checkpoint,
    load_model_initialization,
    save_checkpoint,
    write_json,
)
from ta_hrm.training.engine import (
    evaluate,
    release_training_memory,
    train_epoch,
    train_epoch_wang,
)
from ta_hrm.training.losses import loss_config_from_dict
from ta_hrm.utils.config import load_yaml, seed_everything
from ta_hrm.utils.provenance import initialize_run_provenance

CHUNK_COMPLETE_EXIT_CODE = 75


class TrainingChunkComplete(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TA-HRM, TA-HRM-ACT, or the Transformer baseline on CompMo."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "iid")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from checkpoints/recovery.pt in an existing run directory.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "Initialize a fresh q_head_only ACT run from a Fixed or ACT best.pt. "
            "Shared weights are loaded; the Q-head and optimizer are reset."
        ),
    )
    parser.add_argument(
        "--max-batches-per-process",
        type=int,
        default=None,
        help=(
            "Save recovery state and exit with code 75 after this many processed batches. "
            "Use scripts/train_chunked.py to restart automatically with fresh host memory."
        ),
    )
    return parser.parse_args()


def cosine_schedule(optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = round(total_steps * warmup_ratio)

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return LambdaLR(optimizer, factor)


def memory_status(device: torch.device) -> str:
    # ru_maxrss is KiB on Linux (the target runtime for training).
    parts = []
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                current_gib = int(line.split()[1]) / 1024**2
                parts.append(f"cpu_current={current_gib:.2f}GiB")
                break
    if resource is not None:
        cpu_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        parts.append(f"cpu_peak={cpu_gib:.2f}GiB")
    if device.type == "cuda":
        gpu_gib = torch.cuda.max_memory_allocated(device) / 1024**3
        parts.append(f"gpu_peak={gpu_gib:.2f}GiB")
    return " ".join(parts)


def validate_training_mode(config: dict, *, resume: bool) -> tuple[str, Path | None]:
    training = config["training"]
    mode = str(training.get("mode", "boundary"))
    valid_modes = {"boundary", "q_head_only"}
    if mode not in valid_modes:
        raise ValueError(
            "training.mode must be 'boundary' or 'q_head_only'."
        )
    initialization = training.get("initialization_checkpoint")
    initialization_path = None if initialization is None else Path(initialization)
    model_name = config["model"].get("name")
    if mode == "boundary":
        if initialization_path is not None:
            raise ValueError(
                "training.initialization_checkpoint is only valid in q_head_only mode."
            )
        if model_name == "ta_hrm_act":
            raise ValueError(
                "TA-HRM-ACT uses two-stage training: first train model.name='ta_hrm', "
                "then train the Q-head with mode='q_head_only'."
            )
        if model_name == "ta_hrm":
            if training.get("deep_supervision") != "wang_sequential":
                raise ValueError("TA-HRM requires deep_supervision='wang_sequential'.")
            if int(training.get("gradient_accumulation", 1)) != 1:
                raise ValueError(
                    "Wang-style sequential supervision performs one optimizer update "
                    "per high cycle and requires gradient_accumulation=1."
                )
        if float(config["loss"].get("boundary_weight", 0.0)) <= 0:
            raise ValueError("Boundary training requires a positive boundary_weight.")
        if float(config["loss"].get("act_q_weight", 0.0)) != 0:
            raise ValueError("Boundary training requires act_q_weight=0.")
        return mode, None
    if model_name != "ta_hrm_act":
        raise ValueError(f"{mode} mode requires model.name='ta_hrm_act'.")
    if not resume and initialization_path is None:
        raise ValueError(
            "A fresh q_head_only run requires an initialization checkpoint."
        )
    if float(config["loss"].get("act_q_weight", 0.0)) <= 0:
        raise ValueError("q_head_only mode requires a positive act_q_weight.")
    boundary_weight = float(config["loss"].get("boundary_weight", 0.0))
    if boundary_weight != 0:
        raise ValueError(
            "q_head_only mode requires boundary_weight=0; "
            f"received {boundary_weight}."
        )
    return mode, initialization_path


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.resume is not None and args.init_checkpoint is not None:
        raise ValueError("--init-checkpoint cannot be combined with --resume.")
    if args.init_checkpoint is not None:
        config["training"]["initialization_checkpoint"] = str(
            args.init_checkpoint.resolve()
        )
    training_mode, initialization_checkpoint = validate_training_mode(
        config,
        resume=args.resume is not None,
    )
    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_name = args.run_name or datetime.now().strftime("ta_hrm_%Y%m%d_%H%M%S")
    if args.resume is None:
        output_dir = args.output_dir / run_name
        output_dir.mkdir(parents=True, exist_ok=False)
        write_json(output_dir / "config.json", config)
    else:
        resume_path = args.resume.resolve()
        if not resume_path.exists():
            raise FileNotFoundError(f"Recovery checkpoint not found: {resume_path}")
        if resume_path.parent.name != "checkpoints":
            raise ValueError("--resume must point to a file inside a checkpoints directory.")
        output_dir = resume_path.parent.parent

    # Every child process appends to the same run log. Immutable runtime metadata
    # are captured by the process that creates the run and preserved on resume.
    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=None if args.resume is not None else args.config,
        resumed=args.resume is not None,
    )

    data = config["data"]
    training = config["training"]
    decoder = config["decoder"]
    train_loader = build_dataloader(
        args.data_root,
        "train",
        batch_size=training["batch_size"],
        max_samples=data.get("max_train_samples"),
        crop_frames=data.get("crop_frames"),
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=data["num_workers"],
        pin_memory=data.get("pin_memory", False),
        seed=seed,
    )
    val_loader = build_dataloader(
        args.data_root,
        "val",
        batch_size=training.get("val_batch_size", training["batch_size"]),
        max_samples=data.get("max_val_samples"),
        crop_frames=None,
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=data["num_workers"],
        pin_memory=data.get("pin_memory", False),
        seed=seed,
    )
    selection_path = output_dir / "data_selection.json"
    if not selection_path.exists():
        write_json(
            selection_path,
            {
                "seed": seed,
                "train_ids": list(train_loader.dataset.ids),
                "validation_ids": list(val_loader.dataset.ids),
            },
        )
    model = build_model(config["model"])
    if training_mode == "q_head_only":
        if args.resume is None:
            initialization_checkpoint = initialization_checkpoint.resolve()
            if not initialization_checkpoint.exists():
                raise FileNotFoundError(
                    "Initialization checkpoint not found: "
                    f"{initialization_checkpoint}"
                )
            load_model_initialization(
                initialization_checkpoint,
                model,
                excluded_prefixes=("q_head.",),
                device="cpu",
            )
            model.reset_q_head()
        model.enable_q_head_only_training()
    model = model.to(device)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("The selected training mode has no trainable parameters.")
    optimizer = AdamW(
        trainable_parameters,
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    wang_sequential = config["model"].get("name") == "ta_hrm"
    updates_per_epoch = (
        len(train_loader) * int(config["model"]["high_cycles"])
        if wang_sequential
        else math.ceil(len(train_loader) / training["gradient_accumulation"])
    )
    scheduler = cosine_schedule(
        optimizer,
        updates_per_epoch * training["epochs"],
        training["warmup_ratio"],
    )
    loss_config = loss_config_from_dict(config["loss"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(training["amp"] and device.type == "cuda")
    )
    tolerances = tuple(decoder["tolerances_frames"])
    checkpoint_tolerance = int(training["checkpoint_tolerance_frames"])
    history = []
    best_score = -1.0
    epochs_without_improvement = 0
    best_path = output_dir / "checkpoints" / "best.pt"
    recovery_path = output_dir / "checkpoints" / "recovery.pt"
    start_epoch = 1
    resume_phase = "train"
    resume_step = 0
    resume_sums: dict[str, float] = {}
    resume_batches = 0
    resume_train_metrics: dict[str, float] | None = None

    if args.resume is not None:
        checkpoint = load_checkpoint(
            args.resume,
            model,
            optimizer=optimizer,
            device=device,
            restore_rng=True,
        )
        if checkpoint.get("config") != config:
            raise ValueError("Resume config does not match the checkpoint config.")
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        progress = checkpoint.get("progress", {})
        start_epoch = int(progress.get("epoch", checkpoint["epoch"]))
        resume_phase = str(progress.get("phase", "train"))
        resume_step = int(progress.get("next_batch", 0))
        resume_sums = {
            key: float(value) for key, value in progress.get("train_sums", {}).items()
        }
        resume_batches = int(progress.get("train_batches", 0))
        resume_train_metrics = progress.get("train_metrics")
        history = list(progress.get("history", []))
        best_score = float(progress.get("best_score", -1.0))
        epochs_without_improvement = int(progress.get("epochs_without_improvement", 0))
        print(
            f"resumed={args.resume} epoch={start_epoch} phase={resume_phase} "
            f"next_batch={resume_step + 1}",
            flush=True,
        )
        del checkpoint
        release_training_memory(device)

    print(
        f"device={device} parameters={sum(p.numel() for p in model.parameters()):,} "
        f"trainable_parameters={sum(p.numel() for p in trainable_parameters):,} "
        f"training_mode={training_mode}"
    )
    if wang_sequential:
        print(
            "deep_supervision=wang_sequential "
            f"segments={config['model']['high_cycles']} "
            f"optimizer_updates_per_batch={config['model']['high_cycles']}",
            flush=True,
        )
    print(f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} output={output_dir}")
    print(
        f"recovery_checkpoint={recovery_path} "
        f"checkpoint_interval={training.get('checkpoint_interval_batches', 256)}",
        flush=True,
    )
    gradient_diagnostics_path = output_dir / "gradient_diagnostics.jsonl"
    process_batches = 0
    process_batch_limit = args.max_batches_per_process
    if process_batch_limit is None:
        process_batch_limit = training.get("max_batches_per_process")
    if process_batch_limit is not None and int(process_batch_limit) < 1:
        raise ValueError("max_batches_per_process must be positive.")
    process_batch_limit = None if process_batch_limit is None else int(process_batch_limit)
    for epoch in range(start_epoch, training["epochs"] + 1):
        epoch_loss_config = loss_config
        if training_mode == "q_head_only":
            print(
                f"epoch={epoch:03d} q_head_only=true "
                f"act_q_weight={epoch_loss_config.act_q_weight:.4f}",
                flush=True,
            )
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        sampler = getattr(train_loader, "sampler", None)
        sampler_handles_resume = hasattr(sampler, "set_epoch")
        if sampler_handles_resume:
            sampler.set_epoch(
                epoch,
                start_sample=resume_step * int(training["batch_size"]),
            )
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(seed + epoch)

        if resume_phase == "train":
            log_interval = int(training.get("log_interval_batches", 100))
            checkpoint_interval = int(training.get("checkpoint_interval_batches", 256))
            last_checkpoint_step = resume_step

            def report_progress(step, total, sums, batches, did_update, active_scaler):
                nonlocal last_checkpoint_step, process_batches
                process_batches += 1
                if step == resume_step + 1 or step % log_interval == 0 or step == total:
                    mean_loss = sums.get("loss", 0.0) / max(batches, 1)
                    print(
                        f"epoch={epoch:03d} train_batch={step}/{total} "
                        f"loss={mean_loss:.5f} {memory_status(device)}",
                        flush=True,
                    )
                stop_for_fresh_process = (
                    process_batch_limit is not None
                    and process_batches >= process_batch_limit
                    and did_update
                    and step < total
                )
                should_save = did_update and (
                    step == total
                    or step - last_checkpoint_step >= checkpoint_interval
                    or stop_for_fresh_process
                )
                if should_save:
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
                            "phase": "train",
                            "epoch": epoch,
                            "next_batch": step,
                            "train_sums": sums,
                            "train_batches": batches,
                            "history": history,
                            "best_score": best_score,
                            "epochs_without_improvement": epochs_without_improvement,
                        },
                    )
                    last_checkpoint_step = step
                    print(f"recovery_saved batch={step}", flush=True)
                if stop_for_fresh_process:
                    print(
                        f"process_chunk_complete batches={process_batches} "
                        f"next_batch={step + 1}",
                        flush=True,
                    )
                    raise TrainingChunkComplete

            def report_gradient_diagnostics(step, diagnostics):
                weighted_total = sum(
                    values["weighted_norm"] for values in diagnostics.values()
                )
                record = {
                    "epoch": epoch,
                    "batch": step,
                    "weighted_norm_sum": weighted_total,
                    "terms": diagnostics,
                }
                with gradient_diagnostics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                compact = " ".join(
                    f"{name}={values['weighted_norm']:.3e}"
                    for name, values in diagnostics.items()
                )
                print(
                    f"epoch={epoch:03d} gradient_norms batch={step} {compact}",
                    flush=True,
                )

            def report_depth_diagnostics(step, diagnostics):
                record = {
                    "epoch": epoch,
                    "batch": step,
                    "type": "wang_sequential",
                    **diagnostics,
                }
                with gradient_diagnostics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                residual_text = " ".join(
                    f"{segment}_low={values['low']:.3e} "
                    f"{segment}_high={values['high']:.3e}"
                    for segment, values in diagnostics["state_residuals"].items()
                )
                cosine_text = " ".join(
                    f"{pair}={value:.3f}"
                    for pair, value in diagnostics["gradient_cosines"].items()
                )
                print(
                    f"epoch={epoch:03d} depth_diagnostics batch={step} "
                    f"{residual_text} gradient_cosines=[{cosine_text}]",
                    flush=True,
                )

            try:
                common_train_arguments = dict(
                    scheduler=scheduler,
                    scaler=scaler,
                    start_step=0 if sampler_handles_resume else resume_step,
                    step_offset=resume_step if sampler_handles_resume else 0,
                    initial_sums=resume_sums,
                    initial_batches=resume_batches,
                    memory_cleanup_interval=int(
                        training.get("host_memory_cleanup_interval_batches", 0)
                    ),
                    gradient_diagnostics_interval=int(
                        training.get("gradient_diagnostics_interval_batches", 0)
                    ),
                    progress_callback=report_progress,
                )
                if wang_sequential:
                    train_metrics = train_epoch_wang(
                        model,
                        train_loader,
                        optimizer,
                        device,
                        epoch_loss_config,
                        supervision_segments=int(
                            config["model"]["high_cycles"]
                        ),
                        gradient_clip=training["gradient_clip"],
                        amp=training["amp"],
                        depth_diagnostics_callback=report_depth_diagnostics,
                        **common_train_arguments,
                    )
                else:
                    train_metrics = train_epoch(
                        model,
                        train_loader,
                        optimizer,
                        device,
                        epoch_loss_config,
                        gradient_accumulation=training["gradient_accumulation"],
                        gradient_clip=training["gradient_clip"],
                        amp=training["amp"],
                        gradient_diagnostics_callback=report_gradient_diagnostics,
                        **common_train_arguments,
                    )
            except TrainingChunkComplete:
                release_training_memory(device)
                raise SystemExit(CHUNK_COMPLETE_EXIT_CODE)
            save_checkpoint(
                recovery_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                config=config,
                metrics={"train": train_metrics},
                capture_rng=True,
                progress={
                    "phase": "validation",
                    "epoch": epoch,
                    "next_batch": 0,
                    "train_metrics": train_metrics,
                    "history": history,
                    "best_score": best_score,
                    "epochs_without_improvement": epochs_without_improvement,
                },
            )
            print(f"epoch={epoch:03d} training_complete recovery_saved", flush=True)
        else:
            if resume_train_metrics is None:
                raise ValueError("Validation resume checkpoint is missing train_metrics.")
            train_metrics = {key: float(value) for key, value in resume_train_metrics.items()}
            print(f"epoch={epoch:03d} resuming_validation", flush=True)

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            loss_config,
            threshold=decoder["threshold"],
            min_distance=decoder["min_distance_frames"],
            tolerances=tolerances,
        )
        row = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(row)
        write_json(output_dir / "history.json", history)
        score = float(val_metrics[f"f1@{checkpoint_tolerance}"])
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.5f} "
            f"val_loss={val_metrics['loss']:.5f} val_f1@{checkpoint_tolerance}={score:.5f}"
        )
        if score > best_score:
            best_score = score
            epochs_without_improvement = 0
            save_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=config,
                metrics=val_metrics,
            )
        else:
            epochs_without_improvement += 1
        should_stop = epochs_without_improvement >= training["early_stopping_patience"]
        next_epoch = training["epochs"] + 1 if should_stop else epoch + 1
        save_checkpoint(
            recovery_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            config=config,
            metrics=val_metrics,
            capture_rng=True,
            progress={
                "phase": "train",
                "epoch": next_epoch,
                "next_batch": 0,
                "history": history,
                "best_score": best_score,
                "epochs_without_improvement": epochs_without_improvement,
            },
        )
        resume_phase = "train"
        resume_step = 0
        resume_sums = {}
        resume_batches = 0
        resume_train_metrics = None
        if should_stop:
            print("early stopping")
            break
        if process_batch_limit is not None and process_batches >= process_batch_limit:
            print(
                f"process_chunk_complete batches={process_batches} "
                f"next_epoch={next_epoch}",
                flush=True,
            )
            release_training_memory(device)
            raise SystemExit(CHUNK_COMPLETE_EXIT_CODE)

    load_checkpoint(best_path, model, device=device)
    cached = cache_validation_outputs(
        model,
        val_loader,
        device,
        use_offsets=False,
    )
    best_decoder, sweep = calibrate_decoder(
        cached,
        thresholds=tuple(value / 100 for value in range(20, 91, 5)),
        min_distances=(5, 10, 15, 20, 30),
        tolerance=checkpoint_tolerance,
    )
    write_json(output_dir / "decoder_sweep.json", sweep)
    write_json(output_dir / "decoder_calibration.json", best_decoder)
    print(f"best_checkpoint={best_path}")
    print(f"decoder_calibration={best_decoder}")


if __name__ == "__main__":
    main()
