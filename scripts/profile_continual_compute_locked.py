"""Run all 12 locked CL model-only compute profiles and aggregate them."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs" / "evaluation" / "cl_compute_locked_v1.yaml"
PROFILER = PROJECT_ROOT / "scripts" / "profile_compute.py"
AGGREGATOR = PROJECT_ROOT / "scripts" / "aggregate_compute.py"


@dataclass(frozen=True)
class ProfileJob:
    model_id: str
    family: str
    seed: int
    checkpoint: Path
    checkpoint_sha256: str
    policy_name: str
    act_halt_threshold: float | None

    @property
    def output_name(self) -> str:
        return f"{self.model_id}__{self.policy_name}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data_raw" / "compmo")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def verify_repository(protocol_path: Path) -> str:
    if git_output("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked repository changes must be committed before profiling.")
    relative = protocol_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return git_output("rev-parse", "HEAD")


def build_jobs(policy_lock: dict) -> list[ProfileJob]:
    jobs: list[ProfileJob] = []
    for model in policy_lock["models"]:
        model_id = str(model["id"])
        family = str(model["family"])
        seed = int(model["seed"])
        checkpoint = PROJECT_ROOT / str(model["checkpoint"]["path"])
        checkpoint_hash = str(model["checkpoint"]["sha256"])
        for policy in model["policies"]:
            jobs.append(
                ProfileJob(
                    model_id=model_id,
                    family=family,
                    seed=seed,
                    checkpoint=checkpoint,
                    checkpoint_sha256=checkpoint_hash,
                    policy_name=str(policy["name"]),
                    act_halt_threshold=(
                        float(policy["act_halt_threshold"])
                        if family == "ta_hrm_act"
                        else None
                    ),
                )
            )
    return jobs


def validate_protocol(protocol: dict, policy_lock_path: Path, jobs: list[ProfileJob]) -> None:
    if protocol["protocol_id"] != "cl_compute_locked_v1":
        raise ValueError("Unexpected CL compute protocol identifier.")
    if protocol["split"] != "validation":
        raise ValueError("Controlled compute profiling must use validation only.")
    expected_hash = str(protocol["source_policy_lock"]["sha256"])
    if sha256_file(policy_lock_path) != expected_hash:
        raise ValueError("The locked CL validation-policy file hash has changed.")
    expected_seeds = {int(seed) for seed in protocol["expected_seeds"]}
    expected_families = {str(name) for name in protocol["expected_model_families"]}
    if len({job.model_id for job in jobs}) != int(protocol["expected_model_seeds"]):
        raise ValueError("The policy lock does not contain the expected nine model/seed runs.")
    if len(jobs) != int(protocol["expected_profiles"]):
        raise ValueError("The policy lock does not expand to exactly 12 compute profiles.")
    expected_stage = str(protocol["checkpoint_stage"])
    if any(job.checkpoint.name != expected_stage for job in jobs):
        raise ValueError("A compute job does not use the locked final Stage-4 checkpoint.")
    if {job.seed for job in jobs} != expected_seeds:
        raise ValueError("Unexpected seed set in compute jobs.")
    if {job.family for job in jobs} != expected_families:
        raise ValueError("Unexpected model-family set in compute jobs.")
    measurement = protocol["measurement"]
    expected_measurement = {
        "batch_size": 4,
        "frames": 512,
        "warmup_iterations": 50,
        "measured_iterations": 200,
        "split_access": "validation_only",
    }
    changed = [
        key for key, value in expected_measurement.items() if measurement.get(key) != value
    ]
    if changed:
        raise ValueError("CL compute protocol differs from IID conditions: " + ", ".join(changed))
    for job in jobs:
        if job.family == "ta_hrm_act" and job.policy_name not in {
            "best_quality",
            "compute_efficient",
        }:
            raise ValueError(f"Unexpected ACT policy: {job.policy_name}")
        if job.family != "ta_hrm_act" and job.policy_name != "validation_calibrated":
            raise ValueError(f"Unexpected non-ACT policy: {job.policy_name}")


def verify_inputs(jobs: list[ProfileJob], data_root: Path) -> None:
    if not data_root.is_dir():
        raise FileNotFoundError(f"CompMo data root not found: {data_root}")
    for job in jobs:
        if not job.checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {job.checkpoint}")
        actual = sha256_file(job.checkpoint)
        if actual != job.checkpoint_sha256:
            raise ValueError(f"Checkpoint hash mismatch for {job.model_id}")


def verify_gpu(required_name: str) -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the locked CL compute protocol.")
    gpu_name = torch.cuda.get_device_name(torch.device("cuda"))
    if required_name.lower() not in gpu_name.lower():
        raise RuntimeError(f"Expected {required_name}, found {gpu_name}.")
    return gpu_name


def validate_existing_profile(path: Path, job: ProfileJob, git_revision: str) -> None:
    profile = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "checkpoint_sha256": job.checkpoint_sha256,
        "git_revision": git_revision,
        "seed": job.seed,
        "policy_name": job.policy_name,
        "act_halt_threshold": job.act_halt_threshold,
    }
    changed = [key for key, value in expected.items() if profile.get(key) != value]
    if changed:
        raise ValueError(f"Cannot resume {path.name}; mismatched fields: {', '.join(changed)}")


def run_profile(job: ProfileJob, output: Path, data_root: Path, measurement: dict) -> None:
    command = [
        sys.executable,
        str(PROFILER),
        "--checkpoint",
        str(job.checkpoint),
        "--data-root",
        str(data_root),
        "--output",
        str(output),
        "--batch-size",
        str(measurement["batch_size"]),
        "--frames",
        str(measurement["frames"]),
        "--warmup",
        str(measurement["warmup_iterations"]),
        "--iterations",
        str(measurement["measured_iterations"]),
        "--policy-name",
        job.policy_name,
        "--device",
        "cuda",
    ]
    if job.act_halt_threshold is not None:
        command.extend(["--act-halt-threshold", str(job.act_halt_threshold)])
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol_config.resolve()
    protocol = read_yaml(protocol_path)
    policy_lock_path = PROJECT_ROOT / str(protocol["source_policy_lock"]["path"])
    policy_lock = read_yaml(policy_lock_path)
    jobs = build_jobs(policy_lock)
    validate_protocol(protocol, policy_lock_path, jobs)
    git_revision = verify_repository(protocol_path)
    verify_inputs(jobs, args.data_root)
    gpu_name = verify_gpu(str(protocol["measurement"]["required_gpu_name"]))
    print(
        f"cl_compute_preflight_complete protocol={protocol['protocol_id']} "
        f"git_revision={git_revision} gpu={gpu_name} profiles={len(jobs)}"
    )
    if args.preflight:
        return

    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "outputs" / "compute" / f"cl_compute_locked_v1_{stamp}"
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=args.resume)
    if any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    print(f"cl_compute_output_dir={output_dir}", flush=True)

    shutil.copy2(protocol_path, output_dir / "locked_protocol.yaml")
    shutil.copy2(policy_lock_path, output_dir / "locked_validation_policies.yaml")
    (output_dir / "git_commit.txt").write_text(git_revision + "\n", encoding="utf-8")
    profiles_dir = output_dir / "profiles"
    profiles_dir.mkdir(exist_ok=True)
    for index, job in enumerate(jobs, start=1):
        output = profiles_dir / job.output_name
        if output.exists() and args.resume:
            validate_existing_profile(output, job, git_revision)
            print(f"profile_resume_skip={index}/{len(jobs)} {output.name}")
            continue
        print(f"profile_start={index}/{len(jobs)} {output.name}", flush=True)
        run_profile(job, output, args.data_root, protocol["measurement"])

    subprocess.run(
        [
            sys.executable,
            str(AGGREGATOR),
            "--input-dir",
            str(profiles_dir),
            "--json-output",
            str(output_dir / "aggregate.json"),
            "--csv-output",
            str(output_dir / "aggregate.csv"),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    aggregate = json.loads((output_dir / "aggregate.json").read_text(encoding="utf-8"))
    if aggregate["source_profile_count"] != int(protocol["expected_profiles"]):
        raise RuntimeError("Aggregate does not contain exactly 12 profiles.")
    complete = {
        "status": "cl_compute_complete",
        "protocol_id": protocol["protocol_id"],
        "git_revision": git_revision,
        "gpu_name": gpu_name,
        "profiles_completed": len(jobs),
        "validation_accessed": True,
        "test_accessed": False,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "complete.json").write_text(
        json.dumps(complete, indent=2) + "\n", encoding="utf-8"
    )
    print(f"cl_compute_complete={output_dir}")


if __name__ == "__main__":
    main()
