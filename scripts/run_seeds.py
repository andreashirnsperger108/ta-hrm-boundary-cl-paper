"""Launch the same IID experiment for multiple predefined random seeds."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument(
        "--init-checkpoints",
        type=Path,
        nargs="+",
        default=None,
        help="One seed-matched TA-HRM checkpoint per seed for TA-HRM-ACT.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches-per-process", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.init_checkpoints is not None and len(args.init_checkpoints) != len(args.seeds):
        raise ValueError("Provide exactly one initialization checkpoint per seed.")
    source = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_name = source["model"]["name"]
    launch_dir = args.output_dir / "launch_configs"
    launch_dir.mkdir(parents=True, exist_ok=True)

    for index, seed in enumerate(args.seeds):
        config = dict(source)
        config["seed"] = int(seed)
        config_path = launch_dir / f"{model_name}_seed{seed}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train_chunked.py"),
            "--config",
            str(config_path),
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(args.output_dir),
            "--run-name",
            f"{model_name}_seed{seed}",
            "--device",
            args.device,
            "--max-batches-per-process",
            str(args.max_batches_per_process),
        ]
        if args.init_checkpoints is not None:
            command.extend(["--init-checkpoint", str(args.init_checkpoints[index])])
        print(f"Launching {model_name} with seed={seed}", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
