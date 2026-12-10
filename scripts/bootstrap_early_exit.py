"""Paired sequence bootstrap for the frozen-backbone Early-Exit comparison."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
from pathlib import Path

import numpy as np

from analyze_attention_window_edges import match_events, sha256_file
from paper_analysis_common import SEEDS, f1


ROOT = Path("outputs/paper/early_exit")
OUT = Path("outputs/paper/bootstrap_early_exit")
FIXED = ("fixed_1", "fixed_2", "fixed_3")
POLICIES = (*FIXED, "act_q", "act_e", "confidence", "oracle")
TASKS = {
    "iid": {"all": 6000},
    "cl": {"locomotion_navigation": 1873, "posture_balance": 1357,
           "object_interaction": 683, "sports_gesture_exercise": 1873},
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def equal(actual, expected, label):
    if not np.allclose(actual, expected, rtol=0.0, atol=1e-14):
        raise ValueError(f"{label}: does not match the recorded result")


def read_predictions(path, n, official):
    records = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["instance_id"]
            if key in records:
                raise ValueError(f"Duplicate instance {key} in {path}")
            targets = tuple(sorted(row["targets"]))
            events = tuple((e["transition"], e["score"]) for e in row["predictions"])
            matched = match_events([t for t, _ in events], targets, 5)
            records[key] = (
                (row["sequence_id"], row["boundary_ordinal"], row["crop_start"], targets),
                (matched.tp, matched.fp, matched.fn),
                row["compute_depth"],
                events,
            )
    totals = np.array([v[1] for v in records.values()], dtype=np.int64).sum(axis=0)
    if len(records) != n or len(records) != official["instances"]:
        raise ValueError(f"Unexpected number of predictions in {path}")
    if totals.tolist() != [official[k] for k in ("tp", "fp", "fn")]:
        raise ValueError(f"Recorded TP/FP/FN not reproduced in {path}")
    equal(f1(totals), official["f1_at_5"], path)
    return records


def locked_results(base, hashes):
    lock = base / "calibrations.sha256"
    hashes[lock.relative_to(base).as_posix()] = sha256_file(lock)
    stored = dict(line.split()[::-1] for line in lock.read_text(encoding="utf-8").splitlines())
    if len(stored) != 6:
        raise ValueError("Expected six frozen calibration hashes")
    result = {}
    shared = base / "summary.csv"
    hashes[shared.relative_to(base).as_posix()] = sha256_file(shared)
    for regime in TASKS:
        for seed in SEEDS:
            stem = base / regime / f"seed{seed}"
            p = stem / "test/test.json"
            meta = load_json(p)
            cal = stem / "calibrate/calibration.json"
            rel = cal.relative_to(base).as_posix()
            keys = [k for k in stored if k == rel or k.endswith("/" + rel)]
            digest = sha256_file(cal)
            if len(keys) != 1 or stored[keys[0]] != digest or meta["calibration_sha256"] != digest:
                raise ValueError(f"Frozen calibration mismatch: {cal}")
            if (meta["inputs"]["regime"], meta["inputs"]["seed"]) != (regime, seed):
                raise ValueError(f"Unexpected regime or seed in {p}")
            if set(meta["policies"]) != set(POLICIES):
                raise ValueError(f"Unexpected set of policies in {p}")
            hashes[p.relative_to(base).as_posix()] = sha256_file(p)
            hashes[rel] = digest
            result[regime, seed] = meta["policies"]
    return result


def collect(base, regime, task, n, locked, hashes):
    reference = None
    counts = None
    for i, seed in enumerate(SEEDS):
        history = {}
        for j, name in enumerate(POLICIES):
            p = base / regime / f"seed{seed}/test/{task}__{name}.jsonl"
            official = locked[regime, seed][name]["by_task"][task]
            rows = read_predictions(p, n, official)
            hashes[p.relative_to(base).as_posix()] = sha256_file(p)
            current = {key: value[0] for key, value in rows.items()}
            if reference is None:
                reference = current
                ids = sorted(reference, key=lambda key: (reference[key][0], key))
                seq = sorted({ref[0] for ref in reference.values()})
                cluster_lookup = {sid: index for index, sid in enumerate(seq)}
                groups = np.array([cluster_lookup[reference[key][0]] for key in ids], dtype=np.int32)
                counts = np.zeros((len(ids), len(SEEDS), len(POLICIES), 3), dtype=np.int64)
            elif reference != current:
                raise ValueError(f"Mismatched sequence, targets or geometry in {p}")
            counts[:, i, j] = [rows[key][1] for key in ids]
            if name in FIXED:
                history[name] = rows
                if not all(row[2] == FIXED.index(name) + 1 for row in rows.values()):
                    raise ValueError(f"Wrong fixed cycle count in {p}")
            if name == "oracle":
                for key, value in rows.items():
                    if value[2] not in (1, 2, 3) or value != history[FIXED[value[2]-1]][key]:
                        raise ValueError(f"Saved Oracle must select a fixed exit: {p}, {key}")
    return counts, groups, set(seq)


def oracle_optimum(numerators, denominators, weights):
    """Exact ratio maximum for each weighted resample; one choice per input type."""
    numerators, denominators, weights = [np.asarray(x, dtype=np.int64) for x in
                                        (numerators, denominators, weights)]
    n = np.zeros(len(weights), dtype=np.int64)
    d = np.ones(len(weights), dtype=np.int64)
    active = np.arange(len(weights))
    for _ in range(100):
        if not len(active):
            return np.divide(n, d, out=np.zeros(len(n)), where=d != 0)
        old_n, old_d = n[active], d[active]
        choice = np.argmax(old_d[:, None, None] * numerators[None, :, :] -
                           old_n[:, None, None] * denominators[None, :, :], axis=2)
        groups = np.arange(len(numerators))
        new_n = (weights[active] * numerators[groups, choice]).sum(axis=1)
        new_d = (weights[active] * denominators[groups, choice]).sum(axis=1)
        if np.any((new_d == 0) & (old_n != 0)):
            raise ValueError("An Oracle sample with positive ratio unexpectedly lost all references")
        n[active], d[active] = new_n, new_d
        active = active[(new_d != 0) & (new_n * old_d != old_n * new_d)]
    raise RuntimeError("Oracle optimization did not converge")


def resample_task(counts, clusters, rng, reps):
    units = int(clusters.max()) + 1
    # Collapse instances by sequence for the deployable policies.
    by_unit = np.zeros((units, len(SEEDS), len(POLICIES) - 1, 3), dtype=np.int64)
    np.add.at(by_unit, clusters, counts[:, :, :-1])
    flat = by_unit.reshape(units, -1).astype(np.float64)
    # The Oracle selects depth per instance, so group only identical option counts,
    # then count the number of copies of each group in the sampled sequences.
    oracle = []
    for seed_index in range(len(SEEDS)):
        fixed_counts = counts[:, seed_index, :len(FIXED)]
        numerator = 2 * fixed_counts[:, :, 0]
        denominator = numerator + fixed_counts[:, :, 1] + fixed_counts[:, :, 2]
        combos, inv = np.unique(np.concatenate((numerator, denominator), axis=1), return_inverse=True, axis=0)
        design = np.zeros((units, len(combos)), dtype=np.float64)
        np.add.at(design, (clusters, inv), 1.0)
        oracle.append((combos[:, :3], combos[:, 3:], design))

    point = f1(counts.sum(axis=0))
    oracle_seen = [oracle_optimum(a, b, design.sum(axis=0, keepdims=True))[0] for a, b, design in oracle]
    equal(oracle_seen, point[:, -1], "recomputed Oracle optimum on original data")

    result = np.empty((reps, len(SEEDS), len(POLICIES)))
    for start in range(0, reps, 128):
        end = min(start + 128, reps)
        draw = rng.integers(0, units, size=(end-start, units), dtype=np.int32)
        w = np.array([np.bincount(row, minlength=units) for row in draw], dtype=np.float64)
        result[start:end, :, :-1] = f1((w @ flat).reshape(end-start, *by_unit.shape[1:]))
        for i, (n, d, design) in enumerate(oracle):
            result[start:end, i, -1] = oracle_optimum(n, d, w @ design)
    return point, result


def rows_for(regime, slice_name, point, resampled, selected):
    means = point.mean(axis=0)
    samples = resampled.mean(axis=1)
    for i, name in enumerate(POLICIES):
        lo, hi = np.quantile(samples[:, i], [.025, .975], method="linear")
        yield (regime, slice_name, name, "", means[i], lo, hi)
    for i, j in selected:
        lo, hi = np.quantile(samples[:, i] - samples[:, j], [.025, .975], method="linear")
        yield (regime, slice_name, POLICIES[i], POLICIES[j], means[i] - means[j], lo, hi)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, default=ROOT)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--resamples", type=int, default=20_000)
    p.add_argument("--rng-seed", type=int, default=20261207)
    args = p.parse_args()
    base, out = args.run_root.resolve(), args.output_dir.resolve()
    if out.exists() or out == base or base in out.parents:
        p.error("Choose a fresh output directory outside the input runs")
    if args.resamples < 2 or args.rng_seed < 0:
        p.error("Invalid number of resamples or seed")
    hashes = {}
    locked = locked_results(base, hashes)
    # The first six pairs quantify the change relative to a fixed one-cycle exit.
    comparisons = [(j, 0) for j in range(1, len(POLICIES))]
    comparisons += list(itertools.combinations(range(1, len(POLICIES)), 2))
    stats, arrays, coverage = [], {}, {}
    cl_generators = np.random.SeedSequence(args.rng_seed).spawn(len(TASKS["cl"]))
    expected = {}
    with (base / "summary.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            expected[row["regime"], row["policy"]] = float(row["f1_at_5_mean"])
    for regime, tasks in TASKS.items():
        point_tasks, resampled_tasks = [], []
        seen = set()
        for j, (task, n) in enumerate(tasks.items()):
            counts, clusters, ids = collect(base, regime, task, n, locked, hashes)
            if seen & ids:
                raise ValueError(f"Sequence IDs shared across {regime} tasks")
            seen.update(ids)
            rng = np.random.Generator(np.random.PCG64(args.rng_seed if regime == "iid" else cl_generators[j]))
            point, resampled = resample_task(counts, clusters, rng, args.resamples)
            arrays[f"{regime}__{task}"] = resampled
            coverage[f"{regime}__{task}"] = {"instances": n, "sequence_clusters": len(ids)}
            point_tasks.append(point)
            resampled_tasks.append(resampled)
            if regime == "cl":
                stats.extend(rows_for(regime, task, point, resampled, comparisons))
            print(f"{regime}/{task}: verified {n} inputs and bootstrapped {args.resamples} draws", flush=True)
        point = np.mean(point_tasks, axis=0)
        resampled = np.mean(resampled_tasks, axis=0)
        for i, name in enumerate(POLICIES):
            equal(point[:, i].mean(), expected[regime, name], (regime, name))
        arrays[f"{regime}__overall"] = resampled
        stats.extend(rows_for(regime, "overall", point, resampled, comparisons))
    if sum(name.endswith(".jsonl") for name in hashes) != 105:
        raise ValueError("Expected all 105 RunPod prediction files")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "intervals.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("regime", "scope", "policy_a", "policy_b", "estimate", "ci_95_low", "ci_95_high"))
        writer.writerows(stats)
    with (out / "bootstrap_replicates.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    summary = {
        "analysis": "Paired sequence bootstrap for the frozen-backbone Early-Exit test",
        "resamples": args.resamples, "rng_seed": args.rng_seed,
        "rng": "NumPy PCG64; independent child streams for CL tasks in manifest order",
        "interval": "95% marginal percentile; conditional on the three fitted seeds",
        "matching_tolerance_frames": 5, "aggregation": "micro-F1 per seed/task; equal CL task and seed weighting",
        "oracle": "Reoptimized per draw, seed and task over the three previously decoded fixed exits",
        "seeds": SEEDS, "policies": POLICIES, "replicate_axes": ["draw", "seed", "policy"],
        "coverage": coverage, "numpy_version": np.__version__, "python_version": platform.python_version(),
        "input_sha256": hashes,
    }
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"Wrote {len(stats)} intervals to {out}")


if __name__ == "__main__":
    main()
