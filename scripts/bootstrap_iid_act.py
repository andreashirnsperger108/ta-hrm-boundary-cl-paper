"""Paired sequence bootstrap of the retained IID ACT-Q and ACT-E test outputs."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from analyze_attention_window_edges import match_events, sha256_file


SEEDS = (42, 123, 456)
POLICIES = ("best_quality", "compute_efficient")
TOLERANCE = 5
N_SEQUENCES = 6000
DEFAULT_INPUT = Path("outputs/final_test/iid_final_test_v1_20260807_113225/evaluations")
DEFAULT_OUTPUT = Path("outputs/paper/bootstrap_iid_act")
TP_FP_FN = ("tp@5", "fp@5", "fn@5")


def read_job(directory: Path, seed: int, policy: str):
    job = f"ta_hrm_act_seed{seed}__{policy}"
    prediction_path = directory / job / "predictions.jsonl"
    result_path = directory / job / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (result["job_id"], result["seed"], result["policy"]) != (job, seed, policy):
        raise ValueError(f"{result_path}: inconsistent job identity")

    refs = {}
    counts = {}
    with prediction_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sid = row["sequence_id"]
            if sid in refs:
                raise ValueError(f"{prediction_path}: duplicate sequence {sid}")
            targets = tuple(sorted(float(t) for t in row["targets"]))
            events = [float(p["transition"]) for p in row["predictions"]]
            matched = match_events(events, targets, TOLERANCE)
            refs[sid] = targets
            counts[sid] = (matched.tp, matched.fp, matched.fn)
    if len(refs) != N_SEQUENCES or len(refs) != result["metrics"]["sequences"]:
        raise ValueError(f"{prediction_path}: unexpected sequence count {len(refs)}")
    totals = [sum(column) for column in zip(*counts.values(), strict=True)]
    if totals != [result["metrics"][key] for key in TP_FP_FN]:
        raise ValueError(f"{prediction_path}: reconstructed event counts differ from the locked result")
    metadata = {
        "job": job,
        "predictions_sha256": sha256_file(prediction_path),
        "locked_result_sha256": sha256_file(result_path),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "test_split_sha256": result["test_split_sha256"],
        "locked_f1_at_5": result["metrics"]["f1@5"],
        "event_counts": dict(zip(TP_FP_FN, totals, strict=True)),
    }
    return refs, counts, metadata


def f1(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)


def analyze(directory: Path, n_resamples: int, rng_seed: int) -> tuple[dict, np.ndarray]:
    reference = None
    arrays = []
    inputs = []
    for seed in SEEDS:
        for policy in POLICIES:
            refs, counts, meta = read_job(directory, seed, policy)
            if reference is None:
                reference = refs
                ids = sorted(refs)
            elif refs != reference:
                raise ValueError(f"{meta['job']}: sequence IDs or reference boundaries differ")
            inputs.append(meta)
            arrays.append(np.array([counts[sid] for sid in ids], dtype=np.int32))

    x = np.stack(arrays, axis=1)
    observed = f1(x.sum(axis=0)).reshape(len(SEEDS), len(POLICIES))
    for i, meta in enumerate(inputs):
        if not np.isclose(observed.flat[i], meta["locked_f1_at_5"], rtol=0, atol=1e-14):
            raise ValueError(f"{meta['job']}: reconstructed F1 differs from the locked result")
    if len({item["test_split_sha256"] for item in inputs}) != 1:
        raise ValueError("Locked test-split hashes differ")
    for i in range(0, len(inputs), 2):
        if inputs[i]["checkpoint_sha256"] != inputs[i + 1]["checkpoint_sha256"]:
            raise ValueError(f"{inputs[i]['job']}: paired policies use different checkpoints")

    rng = np.random.Generator(np.random.PCG64(rng_seed))
    deltas = np.empty((n_resamples, len(SEEDS)))
    for start in range(0, n_resamples, 128):
        stop = min(start + 128, n_resamples)
        draw = rng.integers(0, len(ids), size=(stop - start, len(ids)), dtype=np.int32)
        scores = f1(x[draw].sum(axis=1)).reshape(stop - start, len(SEEDS), len(POLICIES))
        deltas[start:stop] = scores[:, :, 0] - scores[:, :, 1]

    point_delta = observed[:, 0] - observed[:, 1]
    theta = deltas.mean(axis=1)
    summary = {
        "analysis": "Post-hoc paired IID sequence bootstrap; ACT-Q minus ACT-E",
        "original_test_policy_names": dict(zip(("ACT-Q", "ACT-E"), POLICIES, strict=True)),
        "f1_tolerance_frames": TOLERANCE,
        "model_seeds": list(SEEDS),
        "n_sequences": len(ids),
        "n_reference_boundaries": sum(map(len, reference.values())),
        "sampling": "Lexically sorted sequence IDs; one draw with replacement shared across both policies and all model seeds",
        "aggregation": "Event micro-F1 within each model seed; unweighted mean of paired differences across seeds",
        "uncertainty_scope": "Evaluation-set sampling conditional on the trained seeds; does not quantify training-seed variability",
        "bootstrap_resamples": n_resamples,
        "bootstrap_rng_seed": rng_seed,
        "bootstrap_rng": "numpy.random.PCG64",
        "confidence_interval_method": "percentile, 95%, linear quantiles",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "observed_f1": dict(zip(("ACT-Q", "ACT-E"), observed.mean(axis=0).tolist(), strict=True)),
        "observed_difference_act_q_minus_act_e": float(point_delta.mean()),
        "confidence_interval_95": np.quantile(theta, [0.025, 0.975], method="linear").tolist(),
        "observed_by_seed": {
            str(seed): {
                "act_q": float(observed[i, 0]),
                "act_e": float(observed[i, 1]),
                "difference": float(point_delta[i]),
            }
            for i, seed in enumerate(SEEDS)
        },
        "inputs": inputs,
    }
    return summary, np.column_stack((theta, deltas))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--rng-seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.resamples < 2 or args.rng_seed < 0:
        parser.error("--resamples must be at least 2 and --rng-seed nonnegative")

    out = args.output_dir.resolve()
    eval_dir = args.evaluations_dir.resolve()
    if out == eval_dir or eval_dir in out.parents:
        parser.error("Choose an output folder outside the locked evaluations directory")
    summary_file = out / "summary.json"
    delta_file = out / "bootstrap_deltas.csv"
    if summary_file.exists() or delta_file.exists():
        parser.error(f"Outputs already exist in {out}; choose a new --output-dir")

    summary, deltas = analyze(eval_dir, args.resamples, args.rng_seed)
    out.mkdir(parents=True, exist_ok=True)
    with summary_file.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with delta_file.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["replicate", "mean_f1_delta", *(f"seed_{s}_f1_delta" for s in SEEDS)])
        writer.writerows((i, *row) for i, row in enumerate(deltas, 1))
    print(f"ACT-Q minus ACT-E: {summary['observed_difference_act_q_minus_act_e']:+.9f}")
    print(f"95% percentile interval: {summary['confidence_interval_95']}")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
