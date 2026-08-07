"""Automatic, append-only provenance capture for experiment runs."""

from __future__ import annotations

import atexit
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


class _TeeStream:
    """Mirror text to the interactive terminal and an append-only run log."""

    def __init__(self, terminal: TextIO, log: TextIO) -> None:
        self.terminal = terminal
        self.log = log

    def write(self, value: str) -> int:
        self.terminal.write(value)
        self.log.write(value)
        return len(value)

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return self.terminal.isatty()

    def fileno(self) -> int:
        return self.terminal.fileno()

    @property
    def encoding(self) -> str:
        return self.terminal.encoding


def _run(command: list[str], *, cwd: Path | None = None) -> str:
    """Return diagnostic command output without making metadata capture fatal."""

    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        return f"Command unavailable: {' '.join(command)}\n{error}\n"
    output = result.stdout
    if result.stderr:
        output += result.stderr
    if result.returncode:
        output += f"\nExit code: {result.returncode}\n"
    return output


def _write_once(path: Path, value: str) -> None:
    """Preserve metadata from the process that originally created the run."""

    if not path.exists():
        path.write_text(value, encoding="utf-8")


def _capture_metadata(
    run_dir: Path,
    *,
    project_root: Path,
    launch_config: Path | None,
    resumed: bool,
) -> None:
    captured = datetime.now(timezone.utc).isoformat()
    git_revision = _run(["git", "rev-parse", "HEAD"], cwd=project_root).strip()

    git_text = (
        f"Captured automatically: {captured}\n"
        f"Resume process: {resumed}\n\n"
        f"{_run(['git', 'show', '-s', '--format=fuller', 'HEAD'], cwd=project_root)}"
        "\nRepository status:\n"
        f"{_run(['git', 'status', '--short'], cwd=project_root)}"
    )
    _write_once(run_dir / "git_commit.txt", git_text)

    hardware_commands = (
        ["nvidia-smi"],
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        ["lscpu"],
        ["free", "-h"],
        ["df", "-h", str(run_dir)],
    )
    hardware = [
        f"Captured automatically: {captured}",
        f"Resume process: {resumed}",
        f"Platform: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"Logical CPUs: {os.cpu_count()}",
    ]
    for command in hardware_commands:
        hardware.extend(("", f"$ {' '.join(command)}", _run(command)))
    _write_once(run_dir / "hardware.txt", "\n".join(hardware))

    torch_probe = (
        "import torch; "
        "print('pytorch:', torch.__version__); "
        "print('cuda_runtime:', torch.version.cuda); "
        "print('cuda_available:', torch.cuda.is_available()); "
        "print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); "
        "print('vram_gib:', torch.cuda.get_device_properties(0).total_memory / 1024**3 "
        "if torch.cuda.is_available() else None)"
    )
    environment = (
        f"Captured automatically: {captured}\n"
        f"Resume process: {resumed}\n"
        f"Python: {sys.version}\n"
        f"Executable: {sys.executable}\n\n"
        f"{_run([sys.executable, '-c', torch_probe])}\n"
        "pip freeze:\n"
        f"{_run([sys.executable, '-m', 'pip', 'freeze'])}"
    )
    _write_once(run_dir / "environment.txt", environment)

    metadata = {
        "captured_at_utc": captured,
        "resume_process": resumed,
        "command": sys.argv,
        "working_directory": str(Path.cwd().resolve()),
        "project_root": str(project_root.resolve()),
        "git_revision": git_revision,
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    metadata_path = run_dir / "runtime_metadata.json"
    if not metadata_path.exists():
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if launch_config is not None:
        launch_target = run_dir / f"launch_config{launch_config.suffix.lower()}"
        if launch_config.is_file() and not launch_target.exists():
            shutil.copy2(launch_config, launch_target)


def initialize_run_provenance(
    run_dir: str | Path,
    *,
    project_root: str | Path,
    launch_config: str | Path | None,
    resumed: bool,
    log_name: str = "training.log",
) -> None:
    """Start terminal logging and capture immutable run metadata once."""

    run_dir = Path(run_dir)
    project_root = Path(project_root)
    config_path = None if launch_config is None else Path(launch_config)
    run_dir.mkdir(parents=True, exist_ok=True)

    if Path(log_name).name != log_name:
        raise ValueError("log_name must be a file name without directory components.")
    log_handle = (run_dir / log_name).open(
        "a", encoding="utf-8", buffering=1
    )
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = _TeeStream(original_stdout, log_handle)
    sys.stderr = _TeeStream(original_stderr, log_handle)

    def close_log() -> None:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_handle.flush()
        log_handle.close()

    atexit.register(close_log)
    print(
        f"process_log_started={datetime.now(timezone.utc).isoformat()} "
        f"resume={resumed}",
        flush=True,
    )
    _capture_metadata(
        run_dir,
        project_root=project_root,
        launch_config=config_path,
        resumed=resumed,
    )
