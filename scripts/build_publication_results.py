"""Build the deterministic, versionable IID/CL publication-results snapshot."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SOURCES = {
    "iid/final_test/aggregate.json": "outputs/final_test/iid_final_test_v1_20260807_113225/aggregate.json",
    "iid/final_test/aggregate.csv": "outputs/final_test/iid_final_test_v1_20260807_113225/aggregate.csv",
    "iid/final_test/complete.json": "outputs/final_test/iid_final_test_v1_20260807_113225/complete.json",
    "iid/compute/aggregate.json": "outputs/compute/iid_compute_locked_20260807_122658/aggregate.json",
    "iid/compute/aggregate.csv": "outputs/compute/iid_compute_locked_20260807_122658/aggregate.csv",
    "continual/validation/aggregate.json": "outputs/continual_evaluation/cl_validation_trajectory_v1_20260808_193738/aggregate.json",
    "continual/validation/aggregate.csv": "outputs/continual_evaluation/cl_validation_trajectory_v1_20260808_193738/aggregate.csv",
    "continual/validation/complete.json": "outputs/continual_evaluation/cl_validation_trajectory_v1_20260808_193738/complete.json",
    "continual/final_test/aggregate.json": "outputs/final_test/cl_final_test_v1/aggregate.json",
    "continual/final_test/aggregate.csv": "outputs/final_test/cl_final_test_v1/aggregate.csv",
    "continual/final_test/complete.json": "outputs/final_test/cl_final_test_v1/complete.json",
    "continual/compute/aggregate.json": "outputs/compute/cl_compute_locked_v1_20260808_221047/aggregate.json",
    "continual/compute/aggregate.csv": "outputs/compute/cl_compute_locked_v1_20260808_221047/aggregate.csv",
    "continual/compute/complete.json": "outputs/compute/cl_compute_locked_v1_20260808_221047/complete.json",
}

MODEL_ROWS = (
    ("Fixed TA-HRM", "ta_hrm__validation_selected", "ta_hrm__validation_calibrated", "fixed_ta_hrm"),
    ("ACT Best Quality", "ta_hrm_act__best_quality", "ta_hrm_act__best_quality", "act_best_quality"),
    ("ACT Compute-efficient", "ta_hrm_act__compute_efficient", "ta_hrm_act__compute_efficient", "act_compute_efficient"),
    ("Transformer", "transformer__validation_selected", "transformer__validation_calibrated", "transformer"),
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric(item: dict | None, key: str, field: str = "mean", scale: float = 1.0):
    if item is None or key not in item:
        return ""
    return item[key][field] / scale


def primary_rows() -> list[dict]:
    iid_quality = read_json(ROOT / SOURCES["iid/final_test/aggregate.json"])
    iid_compute = read_json(ROOT / SOURCES["iid/compute/aggregate.json"])["groups"]
    cl_quality = read_json(ROOT / SOURCES["continual/final_test/aggregate.json"])
    cl_compute = read_json(ROOT / SOURCES["continual/compute/aggregate.json"])["groups"]
    rows = []
    for label, iid_key, cl_key, compute_key in MODEL_ROWS:
        iid = iid_quality[iid_key]
        iid_metrics = iid["metrics"]
        iid_resources = iid_compute[compute_key]["metrics"]
        rows.append(
            {
                "regime": "IID",
                "model_policy": label,
                "role": iid["role"],
                "primary_f1_at_5_mean": metric(iid_metrics, "f1@5"),
                "primary_f1_at_5_sample_sd": metric(iid_metrics, "f1@5", "sample_std"),
                "ap_at_5_mean": metric(iid_metrics, "ap@5"),
                "ap_at_5_sample_sd": metric(iid_metrics, "ap@5", "sample_std"),
                "average_forgetting_mean": "",
                "average_forgetting_sample_sd": "",
                "backward_transfer_mean": "",
                "backward_transfer_sample_sd": "",
                "forward_transfer_mean": "",
                "forward_transfer_sample_sd": "",
                "latency_ms_mean": metric(iid_resources, "latency_ms_mean"),
                "latency_ms_sample_sd": metric(iid_resources, "latency_ms_mean", "sample_std"),
                "sequences_per_second_mean": metric(iid_resources, "sequences_per_second"),
                "sequences_per_second_sample_sd": metric(iid_resources, "sequences_per_second", "sample_std"),
                "gflops_per_batch_mean": metric(iid_resources, "profiled_flops_per_batch", scale=1e9),
                "gflops_per_batch_sample_sd": metric(iid_resources, "profiled_flops_per_batch", "sample_std", 1e9),
                "peak_gpu_memory_mib_mean": metric(iid_resources, "peak_gpu_memory_bytes", scale=2**20),
                "peak_gpu_memory_mib_sample_sd": metric(iid_resources, "peak_gpu_memory_bytes", "sample_std", 2**20),
                "mean_high_cycles_mean": metric(iid_resources, "mean_high_cycles"),
                "mean_high_cycles_sample_sd": metric(iid_resources, "mean_high_cycles", "sample_std"),
                "parameters_mean": metric(iid_resources, "parameters"),
            }
        )
        cl = cl_quality[cl_key]
        cl_resources = cl_compute[compute_key]["metrics"]
        rows.append(
            {
                "regime": "Continual Task-IL",
                "model_policy": label,
                "role": "secondary" if label == "ACT Compute-efficient" else "primary",
                "primary_f1_at_5_mean": metric(cl, "final_average_f1"),
                "primary_f1_at_5_sample_sd": metric(cl, "final_average_f1", "sample_standard_deviation"),
                "ap_at_5_mean": "",
                "ap_at_5_sample_sd": "",
                "average_forgetting_mean": metric(cl, "average_forgetting_f1"),
                "average_forgetting_sample_sd": metric(cl, "average_forgetting_f1", "sample_standard_deviation"),
                "backward_transfer_mean": metric(cl, "backward_transfer_f1"),
                "backward_transfer_sample_sd": metric(cl, "backward_transfer_f1", "sample_standard_deviation"),
                "forward_transfer_mean": metric(cl, "forward_transfer_f1"),
                "forward_transfer_sample_sd": metric(cl, "forward_transfer_f1", "sample_standard_deviation"),
                "latency_ms_mean": metric(cl_resources, "latency_ms_mean"),
                "latency_ms_sample_sd": metric(cl_resources, "latency_ms_mean", "sample_std"),
                "sequences_per_second_mean": metric(cl_resources, "sequences_per_second"),
                "sequences_per_second_sample_sd": metric(cl_resources, "sequences_per_second", "sample_std"),
                "gflops_per_batch_mean": metric(cl_resources, "profiled_flops_per_batch", scale=1e9),
                "gflops_per_batch_sample_sd": metric(cl_resources, "profiled_flops_per_batch", "sample_std", 1e9),
                "peak_gpu_memory_mib_mean": metric(cl_resources, "peak_gpu_memory_bytes", scale=2**20),
                "peak_gpu_memory_mib_sample_sd": metric(cl_resources, "peak_gpu_memory_bytes", "sample_std", 2**20),
                "mean_high_cycles_mean": metric(cl_resources, "mean_high_cycles"),
                "mean_high_cycles_sample_sd": metric(cl_resources, "mean_high_cycles", "sample_std"),
                "parameters_mean": metric(cl_resources, "parameters"),
            }
        )
    return rows


def write_primary_summary() -> None:
    rows = primary_rows()
    path = RESULTS / "primary_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    entries = []
    for target_name, source_name in SOURCES.items():
        source = ROOT / source_name
        target = RESULTS / target_name
        if not source.is_file():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Publish UTF-8 text with LF endings while retaining the raw source fingerprint.
        source_bytes = source.read_bytes()
        published_bytes = source_bytes.replace(b"\r\n", b"\n")
        target.write_bytes(published_bytes)
        source_hash = sha256(source)
        target_hash = sha256(target)
        if target.read_bytes() != published_bytes:
            raise RuntimeError(f"Copy integrity failure: {target_name}")
        entries.append(
            {
                "target": target.relative_to(ROOT).as_posix(),
                "source": source.relative_to(ROOT).as_posix(),
                "source_sha256": source_hash,
                "source_bytes": len(source_bytes),
                "sha256": target_hash,
                "bytes": target.stat().st_size,
            }
        )

    write_primary_summary()
    manifest = {
        "schema_version": 2,
        "snapshot_id": "publication_results_v1",
        "frozen_date": "2026-08-09",
        "publication_serialization": {"encoding": "utf-8", "line_endings": "LF"},
        "copied_artifacts": entries,
        "generated_artifacts": ["results/primary_results.csv"],
        "raw_predictions_and_checkpoints_versioned": False,
        "raw_artifact_location": "outputs/ (local or release artifacts)",
    }
    (RESULTS / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    hash_paths = sorted(
        path for path in RESULTS.rglob("*") if path.is_file() and path.name != "manifest.sha256"
    )
    lines = [f"{sha256(path)}  {path.relative_to(RESULTS).as_posix()}" for path in hash_paths]
    (RESULTS / "manifest.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"publication_results_files={len(hash_paths)}")
    print(f"output={RESULTS}")


if __name__ == "__main__":
    main()
