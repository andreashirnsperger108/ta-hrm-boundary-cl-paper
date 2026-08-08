"""Aggregate locked model-only compute profiles across random seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


PROFILE_KEYS = (
    "latency_ms_mean",
    "sequences_per_second",
    "peak_gpu_memory_bytes",
    "profiled_flops_per_batch",
    "mean_high_cycles",
    "parameters",
)

CONDITION_KEYS = (
    "git_revision",
    "device",
    "gpu_name",
    "batch_size",
    "frames",
    "sequence_ids",
    "valid_frames",
    "warmup_iterations",
    "measured_iterations",
)

OPTIONAL_CONDITION_KEYS = (
    "crop_starts",
    "input_batch_sha256",
)

GROUP_NAMES = {
    ("ta_hrm", "validation_selected"): "fixed_ta_hrm",
    ("ta_hrm", "validation_calibrated"): "fixed_ta_hrm",
    ("ta_hrm_act", "best_quality"): "act_best_quality",
    ("ta_hrm_act", "compute_efficient"): "act_compute_efficient",
    ("transition_transformer", "validation_selected"): "transformer",
    ("transition_transformer", "validation_calibrated"): "transformer",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--csv-output", type=Path)
    return parser.parse_args()


def load_profiles(input_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(path for path in input_dir.glob("*.json") if path.name != "aggregate.json")
    if not paths:
        raise FileNotFoundError(f"No compute profiles found in {input_dir}")

    profiles = []
    for path in paths:
        profile = json.loads(path.read_text(encoding="utf-8"))
        missing = [key for key in (*PROFILE_KEYS, *CONDITION_KEYS) if key not in profile]
        if missing:
            raise ValueError(f"{path.name} is missing required keys: {', '.join(missing)}")
        profile["source_file"] = path.name
        profiles.append(profile)
    return profiles


def validate_conditions(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    optional_presence = {
        key: [key in profile for profile in profiles] for key in OPTIONAL_CONDITION_KEYS
    }
    inconsistent_optional = [
        key for key, presence in optional_presence.items() if any(presence) and not all(presence)
    ]
    if inconsistent_optional:
        raise ValueError(
            "Optional measurement conditions are present only in some profiles: "
            + ", ".join(inconsistent_optional)
        )
    active_optional = tuple(
        key for key, presence in optional_presence.items() if all(presence)
    )
    active_keys = (*CONDITION_KEYS, *active_optional)
    reference = {key: profiles[0][key] for key in active_keys}
    for profile in profiles[1:]:
        changed = [key for key in active_keys if profile[key] != reference[key]]
        if changed:
            raise ValueError(
                f"{profile['source_file']} uses different measurement conditions: "
                f"{', '.join(changed)}"
            )
    return reference


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def aggregate_profiles(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    conditions = validate_conditions(profiles)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for profile in profiles:
        key = (profile["model"], profile["policy_name"])
        if key not in GROUP_NAMES:
            raise ValueError(f"Unexpected model/policy combination: {key}")
        grouped[GROUP_NAMES[key]].append(profile)

    groups: dict[str, Any] = {}
    for name in dict.fromkeys(GROUP_NAMES.values()):
        members = sorted(grouped.get(name, []), key=lambda item: int(item["seed"]))
        if not members:
            raise ValueError(f"Missing compute group: {name}")
        metrics = {}
        for key in PROFILE_KEYS:
            values = [float(member[key]) for member in members if member[key] is not None]
            if values:
                metrics[key] = summarize(values)
        groups[name] = {
            "model": members[0]["model"],
            "policy_name": members[0]["policy_name"],
            "seeds": [int(member["seed"]) for member in members],
            "metrics": metrics,
            "runs": [
                {
                    "seed": int(member["seed"]),
                    "source_file": member["source_file"],
                    "checkpoint_sha256": member["checkpoint_sha256"],
                    **{key: member[key] for key in PROFILE_KEYS},
                }
                for member in members
            ],
        }

    fixed = groups["fixed_ta_hrm"]["metrics"]
    comparisons = {}
    for name in ("act_best_quality", "act_compute_efficient", "transformer"):
        metrics = groups[name]["metrics"]
        comparison = {
            "latency_reduction_percent": 100.0
            * (1.0 - metrics["latency_ms_mean"]["mean"] / fixed["latency_ms_mean"]["mean"]),
            "throughput_gain_percent": 100.0
            * (
                metrics["sequences_per_second"]["mean"]
                / fixed["sequences_per_second"]["mean"]
                - 1.0
            ),
            "flops_reduction_percent": 100.0
            * (
                1.0
                - metrics["profiled_flops_per_batch"]["mean"]
                / fixed["profiled_flops_per_batch"]["mean"]
            ),
            "peak_memory_change_percent": 100.0
            * (
                metrics["peak_gpu_memory_bytes"]["mean"]
                / fixed["peak_gpu_memory_bytes"]["mean"]
                - 1.0
            ),
        }
        if "mean_high_cycles" in metrics:
            comparison["high_cycles_reduction_percent"] = 100.0 * (
                1.0
                - metrics["mean_high_cycles"]["mean"]
                / fixed["mean_high_cycles"]["mean"]
            )
        comparisons[f"{name}_vs_fixed_ta_hrm"] = comparison

    return {
        "schema_version": 1,
        "source_profile_count": len(profiles),
        "measurement_conditions": conditions,
        "groups": groups,
        "comparisons": comparisons,
    }


def write_csv(path: Path, aggregate: dict[str, Any]) -> None:
    fields = [
        "group",
        "model",
        "policy_name",
        "seeds",
        "latency_ms_mean",
        "latency_ms_sample_std",
        "sequences_per_second_mean",
        "sequences_per_second_sample_std",
        "profiled_gflops_per_batch_mean",
        "profiled_gflops_per_batch_sample_std",
        "peak_gpu_memory_mib_mean",
        "peak_gpu_memory_mib_sample_std",
        "mean_high_cycles_mean",
        "mean_high_cycles_sample_std",
        "parameters_mean",
        "latency_reduction_vs_fixed_percent",
        "throughput_gain_vs_fixed_percent",
        "flops_reduction_vs_fixed_percent",
        "peak_memory_change_vs_fixed_percent",
        "high_cycles_reduction_vs_fixed_percent",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, group in aggregate["groups"].items():
            metrics = group["metrics"]
            comparison = aggregate["comparisons"].get(f"{name}_vs_fixed_ta_hrm", {})
            memory = metrics["peak_gpu_memory_bytes"]
            flops = metrics["profiled_flops_per_batch"]
            cycles = metrics.get("mean_high_cycles")
            writer.writerow(
                {
                    "group": name,
                    "model": group["model"],
                    "policy_name": group["policy_name"],
                    "seeds": ";".join(str(seed) for seed in group["seeds"]),
                    "latency_ms_mean": metrics["latency_ms_mean"]["mean"],
                    "latency_ms_sample_std": metrics["latency_ms_mean"]["sample_std"],
                    "sequences_per_second_mean": metrics["sequences_per_second"]["mean"],
                    "sequences_per_second_sample_std": metrics[
                        "sequences_per_second"
                    ]["sample_std"],
                    "profiled_gflops_per_batch_mean": flops["mean"] / 1e9,
                    "profiled_gflops_per_batch_sample_std": flops["sample_std"] / 1e9,
                    "peak_gpu_memory_mib_mean": memory["mean"] / 2**20,
                    "peak_gpu_memory_mib_sample_std": memory["sample_std"] / 2**20,
                    "mean_high_cycles_mean": cycles["mean"] if cycles else "",
                    "mean_high_cycles_sample_std": cycles["sample_std"] if cycles else "",
                    "parameters_mean": metrics["parameters"]["mean"],
                    "latency_reduction_vs_fixed_percent": comparison.get(
                        "latency_reduction_percent", ""
                    ),
                    "throughput_gain_vs_fixed_percent": comparison.get(
                        "throughput_gain_percent", ""
                    ),
                    "flops_reduction_vs_fixed_percent": comparison.get(
                        "flops_reduction_percent", ""
                    ),
                    "peak_memory_change_vs_fixed_percent": comparison.get(
                        "peak_memory_change_percent", ""
                    ),
                    "high_cycles_reduction_vs_fixed_percent": comparison.get(
                        "high_cycles_reduction_percent", ""
                    ),
                }
            )


def main() -> None:
    args = parse_args()
    json_output = args.json_output or args.input_dir / "aggregate.json"
    csv_output = args.csv_output or args.input_dir / "aggregate.csv"
    aggregate = aggregate_profiles(load_profiles(args.input_dir))

    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    write_csv(csv_output, aggregate)
    print(f"profiles={aggregate['source_profile_count']}")
    print(f"json={json_output}")
    print(f"csv={csv_output}")


if __name__ == "__main__":
    main()
