"""Execute the immutable final IID test protocol exactly once per evaluation job."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.data.compmo import build_dataloader
from ta_hrm.evaluation.locked_test import (
    aggregate_results,
    evaluate_locked_job,
    sha256_file,
    validate_locked_protocol,
    verify_calibration,
    verify_locked_file,
    verify_test_split,
    write_aggregate_csv,
    write_result,
)
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import load_checkpoint
from ta_hrm.utils.config import load_yaml, seed_everything
from ta_hrm.utils.provenance import initialize_run_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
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


def _require_reproducible_repository(lock_path: Path) -> str:
    relative = lock_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode:
        raise ValueError("The lock configuration must be committed before test evaluation.")
    status = _git_output("status", "--short", "--untracked-files=no")
    if status:
        raise ValueError(
            "Tracked files are modified. Commit or restore them before final test evaluation."
        )
    return _git_output("rev-parse", "HEAD")


def _validate_gpu(device: torch.device, required_name: str | None) -> str:
    if device.type != "cuda":
        raise ValueError("The locked final protocol requires CUDA timing on the locked GPU.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    actual = torch.cuda.get_device_name(device)
    if required_name and required_name.lower() not in actual.lower():
        raise ValueError(f"Locked GPU requires {required_name!r}, found {actual!r}.")
    return actual


def _load_model(job: dict, checkpoint_path: Path, device: torch.device):
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = raw["config"]
    model_spec = job["model"]
    if int(config["seed"]) != int(model_spec["seed"]):
        raise ValueError(f"Checkpoint seed mismatch for {model_spec['id']}.")
    if config["model"]["name"] != model_spec["expected_model_name"]:
        raise ValueError(f"Checkpoint architecture mismatch for {model_spec['id']}.")
    model = build_model(config["model"]).to(device)
    load_checkpoint(checkpoint_path, model, device=device)
    return model, config, int(raw.get("epoch", -1))


def main() -> None:
    args = parse_args()
    if not args.allow_test:
        raise SystemExit("Refusing to open the held-out test split without --allow-test.")
    lock_path = args.lock_config.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and not args.resume:
        raise FileExistsError("Output directory exists; pass --resume to continue it safely.")

    lock = load_yaml(lock_path)
    jobs = validate_locked_protocol(lock)
    revision = _require_reproducible_repository(lock_path)
    device = torch.device(args.device)
    gpu_name = _validate_gpu(device, lock["evaluation"].get("required_gpu_name"))

    output_dir.mkdir(parents=True, exist_ok=True)
    initialize_run_provenance(
        output_dir,
        project_root=PROJECT_ROOT,
        launch_config=lock_path,
        resumed=args.resume,
        log_name="evaluation.log",
    )
    # Validate every selected artifact before the held-out split is opened.
    for job in jobs:
        verify_locked_file(PROJECT_ROOT, job["model"]["checkpoint"], "Checkpoint")
        verify_calibration(PROJECT_ROOT, job["model"], job["policy"])
    verify_test_split(data_root, lock["test_split"])
    snapshot = output_dir / "locked_protocol.yaml"
    if not snapshot.exists():
        shutil.copy2(lock_path, snapshot)

    print(f"protocol={lock['protocol_id']} git_revision={revision}")
    print(f"gpu={gpu_name} jobs={len(jobs)}")
    results: list[dict] = []
    for index, job in enumerate(jobs, start=1):
        model_spec = job["model"]
        policy = job["policy"]
        job_dir = output_dir / "evaluations" / job["job_id"]
        result_path = job_dir / "result.json"
        predictions_path = job_dir / "predictions.jsonl"
        if args.resume and result_path.is_file() and predictions_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("lock_sha256") != sha256_file(lock_path):
                raise ValueError(f"Cannot resume {job['job_id']}: lock digest changed.")
            print(f"[{index}/{len(jobs)}] skip_complete={job['job_id']}")
            results.append(result)
            continue

        print(f"[{index}/{len(jobs)}] evaluating={job['job_id']}")
        checkpoint_path = verify_locked_file(
            PROJECT_ROOT, model_spec["checkpoint"], "Checkpoint"
        )
        calibration_path, _ = verify_calibration(PROJECT_ROOT, model_spec, policy)
        model, config, checkpoint_epoch = _load_model(job, checkpoint_path, device)
        if "act_halt_threshold" in policy:
            if not hasattr(model, "act_halt_threshold"):
                raise ValueError(f"ACT policy supplied for non-ACT model {model_spec['id']}.")
            model.act_halt_threshold = float(policy["act_halt_threshold"])

        loader = build_dataloader(
            data_root,
            "test",
            batch_size=int(lock["evaluation"]["batch_size"]),
            max_samples=None,
            crop_frames=None,
            heatmap_sigma=float(config["data"]["heatmap_sigma_frames"]),
            num_workers=int(lock["evaluation"]["num_workers"]),
            pin_memory=bool(lock["evaluation"].get("pin_memory", False)),
            seed=int(model_spec["seed"]),
        )
        seed_everything(int(model_spec["seed"]))
        metrics, timing = evaluate_locked_job(
            model,
            loader,
            device,
            threshold=float(policy["threshold"]),
            min_distance=int(policy["min_distance"]),
            tolerances=tuple(lock["evaluation"]["tolerances_frames"]),
            predictions_path=predictions_path,
        )
        result = {
            "protocol_id": lock["protocol_id"],
            "lock_sha256": sha256_file(lock_path),
            "git_revision": revision,
            "job_id": job["job_id"],
            "family": model_spec["family"],
            "model_id": model_spec["id"],
            "seed": int(model_spec["seed"]),
            "policy": policy["name"],
            "role": policy["role"],
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint": model_spec["checkpoint"],
            "checkpoint_sha256": model_spec["checkpoint"]["sha256"],
            "calibration": model_spec["calibration"],
            "calibration_selector": policy["selector"],
            "threshold": float(policy["threshold"]),
            "min_distance": int(policy["min_distance"]),
            "act_halt_threshold": policy.get("act_halt_threshold"),
            "test_split_sha256": lock["test_split"]["sha256"],
            "metrics": metrics,
            "timing": timing,
            "gpu": gpu_name,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_result(result_path, result)
        results.append(result)
        del loader, model
        torch.cuda.empty_cache()

    aggregate = aggregate_results(results)
    write_result(output_dir / "aggregate.json", aggregate)
    write_aggregate_csv(output_dir / "aggregate.csv", aggregate)
    write_result(
        output_dir / "complete.json",
        {
            "protocol_id": lock["protocol_id"],
            "lock_sha256": sha256_file(lock_path),
            "git_revision": revision,
            "jobs": len(results),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"final_test_complete={output_dir}")


if __name__ == "__main__":
    main()
