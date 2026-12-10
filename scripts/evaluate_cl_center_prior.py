"""Evaluate a crop-midpoint-only baseline on the locked final-stage CL test."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from audit_compmo_validity import CROP, read_timelines, require
from bootstrap_all_predictions import TOL, check_close, load, read_predictions, sample
from paper_analysis_common import POLICIES, ROOT, SEEDS
from analyze_attention_window_edges import match_events, sha256_file


OUT = Path("outputs/paper/cl_center_prior")
BASELINE = "Center prior"
EXPECTED_WINDOWS = (1873, 1357, 683, 1873)


def center_transition(start, length):
    """Use the crop's integer center convention in transition coordinates."""
    return start + min(length // 2, length - 2)


def write_rows(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def intervals(scope, observed, draws):
    point = np.r_[observed[0], observed[1:].reshape(len(SEEDS), -1).mean(axis=0)]
    reps = np.column_stack((draws[:, 0], draws[:, 1:].reshape(len(draws), len(SEEDS), -1).mean(axis=1)))
    names = [BASELINE, *(policy[0] for policy in POLICIES)]
    for i, name in enumerate(names):
        lo, hi = np.quantile(reps[:, i], [.025, .975])
        yield (scope, name, "", point[i], lo, hi)
        if i:
            lo, hi = np.quantile(reps[:, i] - reps[:, 0], [.025, .975])
            yield (scope, name, BASELINE, point[i] - point[0], lo, hi)


def evaluate(base, data, out, reps, seed):
    hashes = {}

    def fingerprint(path, root, prefix):
        value = sha256_file(path)
        hashes[f"{prefix}/{path.relative_to(root).as_posix()}"] = value
        return value

    source = base / "test_task_manifest.json"
    manifest_hash = fingerprint(source, base, "locked")
    manifest = load(source)
    tasks = manifest["task_order"]
    require(len(tasks) == len(set(tasks)) == len(EXPECTED_WINDOWS), "Unexpected task order")
    require(manifest["split"] == "test" and manifest["task_unit"] == "boundary_centered_window"
            and manifest["task_weighting"] == "equal_macro_average", "Unexpected test protocol")
    for filename, field in (("test.txt", "test_split_sha256"),
                            ("overall_timelines.txt", "timeline_annotation_sha256")):
        require(fingerprint(data / filename, data, "compmo") == manifest[field], f"Wrong {filename}")
    test_ids = set((data / "test.txt").read_text(encoding="utf-8").split())
    timelines = read_timelines(data / "overall_timelines.txt")
    stage = len(tasks)
    runs = []
    for trained_seed in SEEDS:
        for label, family, _, policy in POLICIES:
            folder = base / "models" / f"{family}_seed{trained_seed}"
            summary_path = folder / "continual_summary.json"
            matrix_path = folder / "performance_matrix.json"
            for path in (summary_path, matrix_path):
                fingerprint(path, base, "locked")
            summary = load(summary_path)
            require(summary["family"] == family and summary["seed"] == trained_seed
                    and summary["task_order"] == tasks and summary["test_task_manifest_sha256"] == manifest_hash,
                    f"Inconsistent run: {folder}")
            selected = [r for r in load(matrix_path) if r["stage"] == stage and r["policy"] == policy]
            matrix = {row["eval_task"]: row for row in selected}
            require(len(selected) == len(tasks) and matrix.keys() == set(tasks), f"Incomplete matrix: {folder}")
            official = summary["policies"][policy]
            require(official["tolerance_frames"] == TOL, f"Unexpected tolerance: {folder}")
            runs.append((folder, policy, matrix, official["final_average_f1"]))

    seen, lengths, windows, coverage, rows, observed, draws = set(), {}, [], {}, [], [], []
    for task, expected, child in zip(tasks, EXPECTED_WINDOWS, np.random.SeedSequence(seed).spawn(len(tasks)), strict=True):
        instances = manifest["tasks"][task]["test_instances"]
        keys = sorted((x["sample_id"], x["boundary_ordinal"]) for x in instances)
        require(len(keys) == len(set(keys)) == expected, f"Unexpected window count: {task}")
        units = sorted({sid for sid, _ in keys})
        require(set(units) <= test_ids and not seen.intersection(units), f"Invalid sequence membership: {task}")
        seen.update(units)
        index = {sid: i for i, sid in enumerate(units)}
        counts = np.zeros((len(units), 1 + len(runs), 3), dtype=np.int64)
        refs = {}
        for i, (folder, policy, matrix, _) in enumerate(runs, 1):
            cell = matrix[task]
            path = folder / "predictions" / f"stage_{stage:02d}" / task / f"{policy}.jsonl"
            require(path.relative_to(base).as_posix() == cell["prediction_file"], f"Wrong retained path: {path}")
            actual, values, digest = read_predictions(path, cell, (stage, task, policy))
            hashes[f"locked/{path.relative_to(base).as_posix()}"] = digest
            require(actual.keys() == set(keys), f"Window IDs differ: {path}")
            if not refs:
                refs = actual
            require(actual == refs, f"Target or crop mismatch: {path}")
            for key, v in values.items():
                counts[index[key[0]], i] += v

        hits = exact = short = 0
        for sid, ordinal in keys:
            key = sid, ordinal
            if sid not in lengths:
                path = data / "test" / f"{sid}.npy"
                motion = np.load(path, mmap_mode="r", allow_pickle=False)
                require(motion.ndim == 3 and motion.shape[1] >= 22 and motion.shape[2] == 3
                        and len(motion) >= 2, f"Invalid motion shape: {path}")
                lengths[sid] = len(motion)
                del motion  # Read the stored length, never the pose values.
            length = min(CROP, lengths[sid])
            (target,), start = refs[key]
            expected_target = timelines[int(sid)][ordinal + 1][0]
            expected_start = max(0, min(lengths[sid] - length, expected_target - CROP // 2))
            require(target == expected_target and start == expected_start and start <= target < start + length - 1,
                    f"Frozen crop geometry does not match local data: {key}")
            center = center_transition(start, length)
            m = match_events([center], [target], TOL)
            require((m.tp, m.fp, m.fn) in ((1, 0, 0), (0, 1, 1)), f"Invalid one-event match: {key}")
            counts[index[sid], 0] += (m.tp, m.fp, m.fn)
            hits += m.tp
            exact += center == target
            short += length < CROP
            windows.append((task, sid, ordinal, lengths[sid], start, length, center, int(target),
                            int(center - target), m.tp))
        point, resampled = sample(counts, np.random.Generator(np.random.PCG64(child)), reps)
        check_close(point[0], hits / len(keys), task)
        coverage[task] = {"windows": len(keys), "sequence_clusters": len(units),
                          "short_windows": short, "exact_center": exact, "hits_at_5": hits}
        rows.extend(intervals(task, point, resampled))
        observed.append(point)
        draws.append(resampled)
        print(f"{task}: {hits}/{len(keys)} center hits; {len(units)} sequence clusters", flush=True)

    point = np.mean(observed, axis=0)
    check_close(point[1:], [r[-1] for r in runs], "locked final averages")
    rows.extend(intervals("overall", point, np.mean(draws, axis=0)))
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "intervals.csv", ("scope", "policy", "reference_policy", "estimate", "ci_95_low", "ci_95_high"), rows)
    write_rows(out / "window_predictions.csv",
               ("task", "sequence_id", "boundary_ordinal", "sequence_frames", "crop_start", "crop_frames",
                "predicted_transition", "reference_transition", "signed_error_frames", "hit_at_5"), windows)
    with (out / "bootstrap_replicates.npz").open("xb") as file:
        np.savez_compressed(file, task_f1=np.stack(draws, axis=1))
    summary = {
        "analysis": "Geometry-only CL center prior against locked final-stage model predictions",
        "stage": stage, "tasks": tasks, "coverage": coverage, "max_crop_frames": CROP,
        "center_rule": "crop_start + min(crop_frames // 2, crop_frames - 2)",
        "tolerance_frames": TOL, "resamples": reps, "rng_seed": seed,
        "rng": "PCG64 with one SeedSequence child per task",
        "interval": "95% marginal percentile; model differences conditional on fitted seeds",
        "replicate_axes": ["draw", "task", "policy_seed"],
        "replicate_columns": [BASELINE, *[f"{label}/seed{s}" for s in SEEDS for label, *_ in POLICIES]],
        "aggregation": "micro-F1 per task and seed, equal task and model seed averages",
        "input_sha256": hashes, "python_version": platform.python_version(), "numpy_version": np.__version__,
    }
    with (out / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"Wrote {len(rows)} intervals to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cl-dir", type=Path, default=ROOT / "cl_final_test_v1")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--rng-seed", type=int, default=20261207)
    args = parser.parse_args()
    base, data, out = (p.resolve() for p in (args.cl_dir, args.data_root, args.output_dir))
    if out.exists() or any(out == p or p in out.parents for p in (base, data)):
        parser.error("Choose a fresh output directory outside the inputs")
    if args.resamples < 2 or args.rng_seed < 0:
        parser.error("Invalid number of resamples or random seed")
    evaluate(base, data, out, args.resamples, args.rng_seed)


if __name__ == "__main__":
    main()
