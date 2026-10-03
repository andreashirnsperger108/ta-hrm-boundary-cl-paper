"""Analyze boundary recall near fixed local-attention window edges.

This post-hoc diagnostic reads the immutable IID final-test predictions. It does
not run inference, recalibrate a decoder, or modify any experiment artifact.
Before stratifying targets, it reconstructs the official event counts and
checks them against each locked ``result.json`` file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


EXPECTED_SEEDS = (42, 123, 456)
MODEL_FAMILIES = ("transformer", "ta_hrm")
BIN_ORDER = ("edge_0_5", "near_6_20", "interior_over_20")
BIN_LABELS = {
    "edge_0_5": "d <= 5",
    "near_6_20": "6 <= d <= 20",
    "interior_over_20": "d > 20",
}


@dataclass(frozen=True)
class MatchedEvents:
    """One-to-one event-matching result with the matched target positions."""

    matched_targets: tuple[float, ...]
    tp: int
    fp: int
    fn: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluations-dir",
        type=Path,
        default=Path("outputs/final_test/iid_final_test_v1_20260807_113225/evaluations"),
        help="Directory containing the locked IID evaluation jobs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/iid/window_edge_analysis"),
        help="Directory for the compact, versionable analysis outputs.",
    )
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--tolerance", type=int, default=5)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def attention_edge_distance(transition: float, window_size: int) -> int:
    """Return the distance from an inter-frame transition to a window edge.

    Transition ``b`` is the gap between poses ``b`` and ``b + 1``. Therefore,
    the boundary between frame windows [0, ..., 255] and [256, ..., 511] is at
    transition 255, which requires the ``b + 1`` shift below.
    """

    rounded = round(transition)
    if abs(float(transition) - rounded) > 1e-6:
        raise ValueError(f"Expected an integer reference transition, found {transition}")
    remainder = (int(rounded) + 1) % window_size
    return min(remainder, window_size - remainder)


def distance_bin(distance: int) -> str:
    if distance <= 5:
        return "edge_0_5"
    if distance <= 20:
        return "near_6_20"
    return "interior_over_20"


def match_events(
    predictions: Iterable[float], targets: Iterable[float], tolerance: int
) -> MatchedEvents:
    """Mirror the repository's sorted maximum-cardinality event matching."""

    ordered_predictions = sorted(float(value) for value in predictions)
    ordered_targets = sorted(float(value) for value in targets)
    prediction_index = 0
    target_index = 0
    matched_targets: list[float] = []
    while (
        prediction_index < len(ordered_predictions)
        and target_index < len(ordered_targets)
    ):
        prediction = ordered_predictions[prediction_index]
        target = ordered_targets[target_index]
        if prediction < target - tolerance:
            prediction_index += 1
        elif target < prediction - tolerance:
            target_index += 1
        else:
            matched_targets.append(target)
            prediction_index += 1
            target_index += 1
    tp = len(matched_targets)
    return MatchedEvents(
        tuple(matched_targets),
        tp,
        len(ordered_predictions) - tp,
        len(ordered_targets) - tp,
    )


def job_paths(evaluations_dir: Path, family: str, seed: int) -> tuple[Path, Path]:
    job_dir = evaluations_dir / f"{family}_seed{seed}__validation_selected"
    return job_dir / "predictions.jsonl", job_dir / "result.json"


def analyze_job(
    predictions_path: Path,
    result_path: Path,
    family: str,
    seed: int,
    window_size: int,
    tolerance: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not predictions_path.is_file() or not result_path.is_file():
        raise FileNotFoundError(
            f"Missing locked evaluation artifacts for {family}, seed {seed}: "
            f"{predictions_path} / {result_path}"
        )

    counts = {name: {"targets": 0, "tp": 0} for name in BIN_ORDER}
    sequences = 0
    global_tp = global_fp = global_fn = 0
    with predictions_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            targets = [float(value) for value in record["targets"]]
            predictions = [
                float(event["transition"]) for event in record["predictions"]
            ]
            matched = match_events(predictions, targets, tolerance)
            matched_counts = {name: 0 for name in BIN_ORDER}
            for target in matched.matched_targets:
                name = distance_bin(attention_edge_distance(target, window_size))
                matched_counts[name] += 1
            for target in targets:
                name = distance_bin(attention_edge_distance(target, window_size))
                counts[name]["targets"] += 1
            for name in BIN_ORDER:
                counts[name]["tp"] += matched_counts[name]
            sequences += 1
            global_tp += matched.tp
            global_fp += matched.fp
            global_fn += matched.fn

    result = json.loads(result_path.read_text(encoding="utf-8"))
    metrics = result["metrics"]
    expected = (
        int(metrics[f"tp@{tolerance}"]),
        int(metrics[f"fp@{tolerance}"]),
        int(metrics[f"fn@{tolerance}"]),
    )
    reconstructed = (global_tp, global_fp, global_fn)
    if reconstructed != expected:
        raise ValueError(
            f"Locked metric mismatch for {family}, seed {seed}: "
            f"reconstructed={reconstructed}, expected={expected}"
        )
    if sequences != int(metrics["sequences"]):
        raise ValueError(
            f"Sequence-count mismatch for {family}, seed {seed}: "
            f"reconstructed={sequences}, expected={metrics['sequences']}"
        )

    rows = []
    for name in BIN_ORDER:
        targets = counts[name]["targets"]
        tp = counts[name]["tp"]
        rows.append(
            {
                "model": family,
                "seed": seed,
                "distance_bin": name,
                "distance_label": BIN_LABELS[name],
                "targets": targets,
                "tp": tp,
                "fn": targets - tp,
                "recall_at_5": tp / targets if targets else 0.0,
            }
        )

    provenance = {
        "model": family,
        "seed": seed,
        "job_id": result["job_id"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "predictions_path": predictions_path.as_posix(),
        "predictions_sha256": sha256_file(predictions_path),
        "result_path": result_path.as_posix(),
        "result_sha256": sha256_file(result_path),
        "sequences": sequences,
        "targets": global_tp + global_fn,
        "reconstructed_metrics": {
            f"tp@{tolerance}": global_tp,
            f"fp@{tolerance}": global_fp,
            f"fn@{tolerance}": global_fn,
        },
    }
    return rows, provenance


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for family in MODEL_FAMILIES:
        family_rows = [row for row in rows if row["model"] == family]
        bins: dict[str, Any] = {}
        for name in BIN_ORDER:
            members = [row for row in family_rows if row["distance_bin"] == name]
            recalls = [float(row["recall_at_5"]) for row in members]
            bins[name] = {
                "distance_label": BIN_LABELS[name],
                "targets_per_seed": [int(row["targets"]) for row in members],
                "recall_at_5_mean": statistics.fmean(recalls),
                "recall_at_5_sample_std": statistics.stdev(recalls),
            }
        overall_recalls = []
        for seed in EXPECTED_SEEDS:
            seed_rows = [row for row in family_rows if row["seed"] == seed]
            tp = sum(int(row["tp"]) for row in seed_rows)
            targets = sum(int(row["targets"]) for row in seed_rows)
            overall_recalls.append(tp / targets)
        models[family] = {
            "seeds": list(EXPECTED_SEEDS),
            "bins": bins,
            "overall_recall_at_5_mean": statistics.fmean(overall_recalls),
            "overall_recall_at_5_sample_std": statistics.stdev(overall_recalls),
        }

    transformer = models["transformer"]
    fixed = models["ta_hrm"]
    interior_recall = transformer["bins"]["interior_over_20"]["recall_at_5_mean"]
    overall_recall = transformer["overall_recall_at_5_mean"]
    recall_gap = fixed["overall_recall_at_5_mean"] - overall_recall
    counterfactual_gain = interior_recall - overall_recall
    return {
        "models": models,
        "descriptive_counterfactual": {
            "definition": (
                "All Transformer targets at d <= 20 are assigned the observed "
                "Transformer interior recall; this is descriptive, not causal."
            ),
            "transformer_observed_recall_at_5": overall_recall,
            "transformer_counterfactual_recall_at_5": interior_recall,
            "absolute_recall_gain": counterfactual_gain,
            "fixed_minus_transformer_recall_gap": recall_gap,
            "gain_as_percent_of_gap": (
                100.0 * counterfactual_gain / recall_gap if recall_gap else 0.0
            ),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.window_size <= 0:
        raise ValueError("--window-size must be positive")
    if args.tolerance < 0:
        raise ValueError("--tolerance must be non-negative")

    rows: list[dict[str, Any]] = []
    provenance = []
    for family in MODEL_FAMILIES:
        for seed in EXPECTED_SEEDS:
            predictions_path, result_path = job_paths(args.evaluations_dir, family, seed)
            job_rows, job_provenance = analyze_job(
                predictions_path,
                result_path,
                family,
                seed,
                args.window_size,
                args.tolerance,
            )
            rows.extend(job_rows)
            provenance.append(job_provenance)

    target_counts = {
        (row["seed"], row["distance_bin"]): row["targets"]
        for row in rows
        if row["model"] == MODEL_FAMILIES[0]
    }
    for row in rows:
        expected = target_counts[(row["seed"], row["distance_bin"])]
        if row["targets"] != expected:
            raise ValueError(
                "Reference-target bins differ between models for "
                f"seed {row['seed']} and {row['distance_bin']}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "window_edge_metrics.csv"
    json_path = args.output_dir / "window_edge_summary.json"
    write_csv(csv_path, rows)
    payload = {
        "analysis_type": "post_hoc_exploratory",
        "data_role": "locked_iid_final_test_predictions",
        "window_size_frames": args.window_size,
        "matching_tolerance_frames": args.tolerance,
        "distance_definition": (
            "d(b) = min((b + 1) mod w, w - ((b + 1) mod w)); "
            "b is the transition between poses b and b + 1"
        ),
        "bins": BIN_LABELS,
        "metric_note": (
            "Recall is stratified by reference-target distance after the same "
            "global one-to-one event matching used in the locked evaluation."
        ),
        "summary": summarize(rows),
        "inputs": provenance,
    }
    json_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
