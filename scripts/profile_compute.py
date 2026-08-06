"""Profile frozen-model inference under a reproducible CompMo workload."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.data.compmo import build_dataloader
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import load_checkpoint, write_json
from ta_hrm.training.engine import move_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    args = parse_args()
    if args.warmup < 1 or args.iterations < 1:
        raise ValueError("Warm-up and measured iterations must be positive.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["model"]).to(device).eval()
    load_checkpoint(args.checkpoint, model, device=device)
    data, training = config["data"], config["training"]
    loader = build_dataloader(
        args.data_root,
        "val",
        batch_size=training.get("val_batch_size", training["batch_size"]),
        max_samples=training.get("val_batch_size", training["batch_size"]),
        crop_frames=data.get("crop_frames"),
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=0,
        seed=int(config["seed"]),
    )
    batch = move_batch(next(iter(loader)), device)

    def forward() -> dict:
        return model(
            batch["motion"],
            batch["frame_mask"],
            transition_mask=batch["transition_mask"],
        )

    with torch.inference_mode():
        for _ in range(args.warmup):
            forward()
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elapsed_ms: list[float] = []
        depths: list[float] = []
        for _ in range(args.iterations):
            synchronize(device)
            start = time.perf_counter()
            output = forward()
            synchronize(device)
            elapsed_ms.append((time.perf_counter() - start) * 1000.0)
            if "compute_depth" in output:
                depths.append(float(output["compute_depth"].float().mean()))

        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, with_flops=True) as profile:
            forward()
        flops = sum(event.flops for event in profile.key_averages() if event.flops)

    batch_size = int(batch["motion"].shape[0])
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "model": config["model"]["name"],
        "device": str(device),
        "batch_size": batch_size,
        "frames": int(batch["motion"].shape[1]),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "latency_ms_mean": statistics.mean(elapsed_ms),
        "latency_ms_std": statistics.pstdev(elapsed_ms),
        "sequences_per_second": 1000.0 * batch_size / statistics.mean(elapsed_ms),
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        ),
        "profiled_flops_per_batch": int(flops),
        "mean_high_cycles": statistics.mean(depths) if depths else None,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
