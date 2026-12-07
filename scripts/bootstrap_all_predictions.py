"""Paired bootstrap of all retained, locked IID and CL test predictions."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
from pathlib import Path

import numpy as np

from analyze_attention_window_edges import match_events, sha256_file
from bootstrap_iid_act import SEEDS, f1


ROOT = Path("outputs/final_test")
OUT = Path("outputs/paper/bootstrap_all_predictions")
POLICIES = (
    ("Fixed TA-HRM", "ta_hrm", "validation_selected", "validation_calibrated"),
    ("ACT-Q", "ta_hrm_act", "best_quality", "best_quality"),
    ("ACT-E", "ta_hrm_act", "compute_efficient", "compute_efficient"),
    ("Transformer", "transformer", "validation_selected", "validation_calibrated"),
)
TRANSFER = ("final_average_f1", "average_forgetting_f1", "backward_transfer_f1", "forward_transfer_f1")
TOL = 5


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_close(actual, expected, label):
    if not np.allclose(actual, expected, atol=1e-14, rtol=0):
        raise ValueError(f"{label}: does not match the locked value")


def read_predictions(path, official, cl_key=None):
    digest = sha256_file(path)
    ref, counts = {}, {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sid = row["sequence_id"]
            key = sid
            crop = None
            if cl_key:
                if (row["stage"], row["task"], row["policy"]) != cl_key:
                    raise ValueError(f"{path}: unexpected stage, task or policy")
                key = (sid, row["boundary_ordinal"])
                crop = row["crop_start"]
            if key in ref:
                raise ValueError(f"{path}: duplicate instance {key}")
            targets = tuple(sorted(float(t) for t in row["targets"]))
            ref[key] = (targets, crop)
            m = match_events([float(x["transition"]) for x in row["predictions"]], targets, TOL)
            counts[key] = (m.tp, m.fp, m.fn)
    totals = np.array(list(counts.values()), dtype=np.int64).sum(axis=0)
    if len(ref) != official["sequences"] or list(totals) != [official[f"{k}@{TOL}"] for k in ("tp", "fp", "fn")]:
        raise ValueError(f"{path}: reconstructed count differs")
    check_close(f1(totals), official[f"f1@{TOL}"], path)
    return ref, counts, digest


def require_same(current, expected, label):
    if current != expected:
        raise ValueError(f"{label}: IDs, crop origins or reference boundaries differ")


def sample(matrix, rng, reps):
    """Matrix shape: resampling unit x arbitrary output axes x TP/FP/FN."""
    shape = matrix.shape[1:]
    units = len(matrix)
    flat = matrix.reshape(units, -1).astype(np.float64)
    result = np.empty((reps, *shape[:-1]), dtype=np.float64)
    for start in range(0, reps, 128):
        stop = min(start + 128, reps)
        draw = rng.integers(0, units, size=(stop - start, units), dtype=np.int32)
        weights = np.array([np.bincount(row, minlength=units) for row in draw], dtype=np.float64)
        result[start:stop] = f1((weights @ flat).reshape(stop - start, *shape))
    return f1(matrix.sum(axis=0)), result


def iid_bootstrap(base, reps, seed, hashes):
    reference = None
    data = []
    for s in SEEDS:
        by_policy = []
        for _, family, name, _ in POLICIES:
            job = f"{family}_seed{s}__{name}"
            directory = base / "evaluations" / job
            meta = directory / "result.json"
            p = directory / "predictions.jsonl"
            official = load(meta)
            if (official["job_id"], official["seed"], official["policy"]) != (job, s, name):
                raise ValueError(f"{meta}: incorrect job")
            ref, counts, digest = read_predictions(p, official["metrics"])
            hashes[str(p.relative_to(base.parent))] = digest
            hashes[str(meta.relative_to(base.parent))] = sha256_file(meta)
            if reference is None:
                reference = ref
                ids = sorted(ref)
            require_same(ref, reference, p)
            by_policy.append(np.array([counts[k] for k in ids], dtype=np.int64))
        data.append(np.stack(by_policy, axis=1))
    if len(reference) != 6000:
        raise ValueError("Unexpected IID test-set size")
    observed, replicates = sample(np.stack(data, axis=1), np.random.Generator(np.random.PCG64(seed)), reps)
    return observed, replicates, len(reference)


def cl_bootstrap(base, reps, seed, hashes):
    manifest_path = base / "test_task_manifest.json"
    hashes[str(manifest_path.relative_to(base.parent))] = sha256_file(manifest_path)
    tasks = load(manifest_path)["task_order"]
    if len(tasks) != 4 or len(set(tasks)) != len(tasks):
        raise ValueError("Expected four different CL tasks")
    nstages = len(tasks) + 1
    indices = {}
    summaries = {}
    for i, s in enumerate(SEEDS):
        for j, (_, family, _, name) in enumerate(POLICIES):
            folder = base / "models" / f"{family}_seed{s}"
            matrix_path = folder / "performance_matrix.json"
            summary_path = folder / "continual_summary.json"
            for meta in (matrix_path, summary_path):
                hashes[str(meta.relative_to(base.parent))] = sha256_file(meta)
            rows = [r for r in load(matrix_path) if r["policy"] == name]
            mat = {(row["stage"], row["eval_task"]): row for row in rows}
            if len(rows) != nstages * len(tasks) or len(mat) != len(rows):
                raise ValueError(f"{matrix_path}: missing or duplicate cells")
            meta = load(summary_path)
            require_same(meta["task_order"], tasks, summary_path)
            if meta["seed"] != s or meta["family"] != family:
                raise ValueError(f"{summary_path}: incorrect model or seed")
            indices[i, j] = mat
            summaries[i, j] = meta["policies"][name]

    cl_rng = np.random.SeedSequence(seed).spawn(len(tasks))
    obs, boot, coverage = [], [], {}
    seen = set()
    for ti, task in enumerate(tasks):
        ref0 = None
        data = None
        for (i, j), matrix in indices.items():
            name = POLICIES[j][3]
            family = POLICIES[j][1]
            for stage in range(nstages):
                row = matrix[stage, task]
                p = base / "models" / f"{family}_seed{SEEDS[i]}" / "predictions" / f"stage_{stage:02d}" / task / f"{name}.jsonl"
                if p.relative_to(base).as_posix() != row["prediction_file"]:
                    raise ValueError(f"{p}: not the retained cell path")
                ref, counts, digest = read_predictions(p, row, (stage, task, name))
                hashes[str(p.relative_to(base.parent))] = digest
                if ref0 is None:
                    ref0 = ref
                    units = sorted({sid for sid, _ in ref})
                    if seen.intersection(units):
                        raise ValueError(f"{task}: sequences overlap with a different task")
                    seen.update(units)
                    by_id = {sid: index for index, sid in enumerate(units)}
                    data = np.zeros((len(units), nstages, len(SEEDS), len(POLICIES), 3), dtype=np.int64)
                require_same(ref, ref0, p)
                for (sid, _), v in counts.items():
                    data[by_id[sid], stage, i, j] += v
        point, draws = sample(data, np.random.Generator(np.random.PCG64(cl_rng[ti])), reps)
        obs.append(point)
        boot.append(draws)
        coverage[task] = {"windows": len(ref0), "sequence_clusters": len(units)}
    observed, replicates = np.stack(obs, axis=-1), np.stack(boot, axis=-1)
    metrics = transfer(observed)
    for (i, j), values in summaries.items():
        for key in TRANSFER:
            check_close(metrics[key][i, j], values[key], (SEEDS[i], POLICIES[j][0], key))
    return observed, replicates, tasks, coverage


def transfer(x):
    """Last four axes: stage, seed, policy, task; leading replicate axis optional."""
    n = x.shape[-1]
    final = x[..., -1, :, :, :]
    learned = np.stack([x[..., t + 1, :, :, t] for t in range(n - 1)], axis=-1)
    best = np.stack([x[..., t + 1:, :, :, t].max(axis=-3) for t in range(n - 1)], axis=-1)
    fwt = np.stack([x[..., t, :, :, t] - x[..., 0, :, :, t] for t in range(1, n)], axis=-1)
    return {
        "final_average_f1": final.mean(axis=-1),
        "average_forgetting_f1": np.maximum(best - final[..., :-1], 0).mean(axis=-1),
        "backward_transfer_f1": (final[..., :-1] - learned).mean(axis=-1),
        "forward_transfer_f1": fwt.mean(axis=-1),
    }


def interval_rows(regime, name, stage, task, observed, bootstrap):
    point, draws = observed.mean(axis=-2), bootstrap.mean(axis=-2)
    labels = [p[0] for p in POLICIES]
    pairs = list(itertools.combinations(range(len(labels)), 2))
    if regime == "IID":
        pairs[0] = (1, 0)  # Match the direction of the manuscript's IID contrast.
    prefix = (regime, name, stage, task)
    for i, label in enumerate(labels):
        yield (*prefix, label, "", float(point[i]), *np.quantile(draws[:, i], [.025, .975]))
    for i, j in pairs:
        yield (*prefix, labels[i], labels[j], float(point[i] - point[j]),
               *np.quantile(draws[:, i] - draws[:, j], [.025, .975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iid-dir", type=Path, default=ROOT / "iid_final_test_v1_20260807_113225")
    parser.add_argument("--cl-dir", type=Path, default=ROOT / "cl_final_test_v1")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--rng-seed", type=int, default=20261207)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    filenames = ("summary.json", "intervals.csv", "bootstrap_replicates.npz")
    if any((out / f).exists() for f in filenames):
        parser.error("Output files already exist; select a new folder")
    if args.resamples < 2 or args.rng_seed < 0:
        parser.error("Invalid resample count or seed")
    for folder in (args.iid_dir, args.cl_dir):
        src = folder.resolve()
        if out == src or src in out.parents:
            parser.error("Output folder must be outside inputs")

    hashes = {}
    iid, iid_b, n_iid = iid_bootstrap(args.iid_dir, args.resamples, args.rng_seed, hashes)
    cl, cl_b, tasks, coverage = cl_bootstrap(args.cl_dir, args.resamples, args.rng_seed, hashes)
    if sum(name.endswith(".jsonl") for name in hashes) != 252:
        raise ValueError("Unexpected number of distinct prediction files")
    rows = list(interval_rows("IID", "f1_at_5", "", "", iid, iid_b))
    point_transfer, boot_transfer = transfer(cl), transfer(cl_b)
    for key in TRANSFER:
        rows.extend(interval_rows("CL", key, "", "", point_transfer[key], boot_transfer[key]))
    for stage in range(len(tasks) + 1):
        for j, task in enumerate(tasks):
            rows.extend(interval_rows("CL", "f1_at_5", stage, task, cl[stage, :, :, j], cl_b[:, stage, :, :, j]))
    summary = {
        "analysis": "Post-hoc paired bootstrap of locked test predictions",
        "tolerance_frames": TOL,
        "n_resamples": args.resamples,
        "bootstrap_rng_seed": args.rng_seed,
        "bootstrap_rng": "numpy.random.PCG64; CL uses SeedSequence(seed).spawn(4) in manifest order",
        "interval": "95% percentile, marginal (not multiplicity-adjusted), conditional on trained seeds",
        "model_seeds": SEEDS,
        "policies": [p[0] for p in POLICIES],
        "iid_sequences": n_iid,
        "cl_task_order": tasks,
        "cl_stages": list(range(len(tasks) + 1)),
        "cl_coverage": coverage,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "replicate_axes": {
            "iid_f1": ["replicate", "seed", "policy"],
            "cl_f1": ["replicate", "stage", "seed", "policy", "task"],
            **{f"cl_{key}": ["replicate", "seed", "policy"] for key in TRANSFER},
        },
        "input_sha256": hashes,
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / filenames[0]).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    with (out / filenames[1]).open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["regime", "metric", "stage", "task", "policy_a", "policy_b", "estimate", "ci_95_low", "ci_95_high"])
        w.writerows(rows)
    with (out / filenames[2]).open("xb") as f:
        np.savez_compressed(f, iid_f1=iid_b, cl_f1=cl_b, **{f"cl_{k}": v for k, v in boot_transfer.items()})
    print(f"Verified 252 prediction files; wrote {len(rows)} intervals to {out}")
    print("CL coverage:", json.dumps(coverage))


if __name__ == "__main__":
    main()
