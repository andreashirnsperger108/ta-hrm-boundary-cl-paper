"""Run IID training in bounded child processes and resume between chunks."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_COMPLETE_EXIT_CODE = 75


def config_for_resume(recovery: Path) -> Path:
    """Return the immutable run configuration stored beside a recovery checkpoint."""

    run_config = recovery.resolve().parent.parent / "config.json"
    if not run_config.is_file():
        raise FileNotFoundError(
            f"Run configuration not found for recovery checkpoint: {run_config}"
        )
    return run_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "iid")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-batches-per-process", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_batches_per_process < 1:
        raise ValueError("--max-batches-per-process must be positive.")
    if args.resume and (args.run_name or args.init_checkpoint):
        raise ValueError("--resume cannot be combined with --run-name or --init-checkpoint.")

    train_script = PROJECT_ROOT / "scripts" / "train.py"
    resume = args.resume
    config = args.config if resume is None else config_for_resume(resume)
    run_name = args.run_name or datetime.now().strftime("experiment_%Y%m%d_%H%M%S")
    restart = 0
    while True:
        restart += 1
        command = [
            sys.executable,
            "-u",
            str(train_script),
            "--config",
            str(config),
            "--data-root",
            str(args.data_root),
            "--max-batches-per-process",
            str(args.max_batches_per_process),
        ]
        if resume is None:
            command.extend(["--output-dir", str(args.output_dir)])
            command.extend(["--run-name", run_name])
            if args.init_checkpoint:
                command.extend(["--init-checkpoint", str(args.init_checkpoint)])
        else:
            command.extend(["--resume", str(resume)])
        if args.device:
            command.extend(["--device", args.device])

        print(f"training_process_start={restart}", flush=True)
        result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if result.returncode != CHUNK_COMPLETE_EXIT_CODE:
            raise SystemExit(result.returncode)

        if resume is None:
            candidate = args.output_dir / run_name / "checkpoints" / "recovery.pt"
            if not candidate.is_file():
                raise RuntimeError("Training requested a restart but recovery.pt is missing.")
            resume = candidate
            config = config_for_resume(resume)
        print(f"training_process_restart={restart} recovery={resume}", flush=True)


if __name__ == "__main__":
    main()
