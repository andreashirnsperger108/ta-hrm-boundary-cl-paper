"""Download, extract, and verify the CompMo files used by this project."""

from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path


REPOSITORY = "Xusy2333/DEMO"
METADATA_FILES = ("overall_timelines.txt", "train.txt", "val.txt", "test.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data_raw/compmo"))
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Prepare train/validation data only; the test archive can be added later.",
    )
    return parser.parse_args()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def required_ids(root: Path, archive: str) -> list[str]:
    split_files = ("train.txt", "val.txt") if archive == "train.tar.gz" else ("test.txt",)
    return [sample_id for split in split_files for sample_id in read_ids(root / split)]


def missing_ids(root: Path, archive: str) -> list[str]:
    directory = root / ("train" if archive == "train.tar.gz" else "test")
    return [
        sample_id
        for sample_id in required_ids(root, archive)
        if not (directory / f"{sample_id}.npy").is_file()
    ]


def safe_extract(archive_path: Path, destination: Path) -> None:
    """Extract an archive without restoring owners or allowing path traversal."""

    destination = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination not in target.parents and target != destination:
                raise RuntimeError(f"Unsafe archive member: {member.name}")
        archive.extractall(destination)


def download_file(filename: str, target: Path) -> None:
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(repo_id=REPOSITORY, repo_type="dataset", filename=filename)
    shutil.copy2(cached, target)


def prepare_compmo(root: Path, *, include_test: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for filename in METADATA_FILES:
        target = root / filename
        if not target.is_file():
            print(f"Downloading {filename}", flush=True)
            download_file(filename, target)

    archives = ["train.tar.gz"] + (["test.tar.gz"] if include_test else [])
    for filename in archives:
        missing = missing_ids(root, filename)
        if not missing:
            print(f"Verified {filename}: {len(required_ids(root, filename))} files", flush=True)
            continue
        archive_path = root / filename
        if not archive_path.is_file():
            print(f"Downloading {filename}", flush=True)
            download_file(filename, archive_path)
        print(f"Extracting {filename}; {len(missing)} required files are missing", flush=True)
        safe_extract(archive_path, root)
        missing = missing_ids(root, filename)
        if missing:
            raise RuntimeError(f"Incomplete {filename} extraction: {len(missing)} files missing")
        print(f"Verified {filename}: {len(required_ids(root, filename))} files", flush=True)


def main() -> None:
    args = parse_args()
    prepare_compmo(args.output_dir.resolve(), include_test=not args.skip_test)


if __name__ == "__main__":
    main()
