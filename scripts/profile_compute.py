"""Profile frozen-model inference under a reproducible CompMo workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--frames", type=int, default=512)
    parser.add_argument("--act-halt-threshold", type=float, default=None)
    parser.add_argument("--policy-name", default="default")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sha256_file(path: Path) -> str:
    """Hash the frozen checkpoint used by the benchmark."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str:
    """Return the benchmark implementation revision when available."""

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def input_batch_sha256(batch: dict) -> str:
    """Hash the exact CPU tensors used by the controlled benchmark."""

    digest = hashlib.sha256()
    for key in ("motion", "frame_mask", "transition_mask"):
        tensor = batch[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.warmup < 1 or args.iterations < 1:
        raise ValueError("Warm-up and measured iterations must be positive.")
    if args.batch_size < 1 or args.frames < 2:
        raise ValueError("Batch size must be positive and frames must be at least two.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["model"]).to(device).eval()
    load_checkpoint(args.checkpoint, model, device=device)
    if args.act_halt_threshold is not None:
        if not hasattr(model, "act_halt_threshold"):
            raise ValueError("--act-halt-threshold requires a TA-HRM-ACT checkpoint.")
        if not 0.0 <= args.act_halt_threshold <= 1.0:
            raise ValueError("ACT halt threshold must be between zero and one.")
        model.act_halt_threshold = float(args.act_halt_threshold)
    data = config["data"]
    loader = build_dataloader(
        args.data_root,
        "val",
        batch_size=args.batch_size,
        max_samples=None,
        crop_frames=args.frames,
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=0,
        seed=int(config["seed"]),
    )
    raw_batch = next(
        (
            candidate
            for candidate in loader
            if int(candidate["motion"].shape[1]) == args.frames
        ),
        None,
    )
    if raw_batch is None:
        raise ValueError(
            f"No validation batch reaches the requested {args.frames} frames."
        )
    batch_digest = input_batch_sha256(raw_batch)
    crop_starts = [int(value) for value in raw_batch["crop_starts"].tolist()]
    batch = move_batch(raw_batch, device)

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
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "git_revision": git_revision(),
        "model": config["model"]["name"],
        "seed": int(config["seed"]),
        "policy_name": args.policy_name,
        "act_halt_threshold": args.act_halt_threshold,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch_size": batch_size,
        "frames": int(batch["motion"].shape[1]),
        "sequence_ids": list(batch["sequence_ids"]),
        "valid_frames": [int(value) for value in batch["lengths"].tolist()],
        "crop_starts": crop_starts,
        "input_batch_sha256": batch_digest,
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
