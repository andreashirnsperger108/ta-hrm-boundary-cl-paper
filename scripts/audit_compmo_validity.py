"""Audit CompMo boundary spacing, signed offsets, provenance, and local motion jumps."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_attention_window_edges import sha256_file
from bootstrap_all_predictions import POLICIES, ROOT, SEEDS


FPS, CROP, TOLERANCE, DISTANCE = 20, 512, 5, 30
CONTROL_OFFSET, CONTROL_CLEARANCE = 10, 6
SPLITS = ("train", "val", "test")
SOURCE_ID = re.compile(r"M?\d{6}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_timelines(path):
    timelines = []
    current = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if current:
                timelines.append(current)
                current = []
            continue
        fields = [f.strip() for f in line.split("#")]
        require(len(fields) >= 6, "Invalid CompMo annotation fields")
        kind, clip = fields[3:5]
        require(
            (kind == "0" and clip == "None") or (kind == "1" and SOURCE_ID.fullmatch(clip)),
            f"Unexpected CompMo source fields: {kind}, {clip}",
        )
        current.append((int(round(float(fields[1]) * FPS - 1)), None if clip == "None" else clip))
    if current:
        timelines.append(current)
    return timelines


def split_audit(scope, splits, timelines):
    exact = {}
    source = {}
    covered = {}
    per_sequence = {}
    for split, ids in splits.items():
        found = [{clip for _, clip in timelines[int(sid)] if clip is not None} for sid in ids]
        exact[split] = set().union(*found)
        per_sequence[split] = [set(clip.removeprefix("M") for clip in clips) for clips in found]
        source[split] = set().union(*per_sequence[split])
        covered[split] = sum(map(bool, found))
    rows = []
    for left, right in itertools.combinations(SPLITS, 2):
        shared = source[left] & source[right]
        rows.append({
            "scope": scope, "split_a": left, "split_b": right,
            "sequences_a": len(splits[left]), "sequences_b": len(splits[right]),
            "sequence_id_overlap": len(set(splits[left]) & set(splits[right])),
            "sequences_with_source_id_a": covered[left], "sequences_with_source_id_b": covered[right],
            "source_ids_a": len(source[left]), "source_ids_b": len(source[right]),
            "shared_source_ids_exact": len(exact[left] & exact[right]),
            "shared_source_ids_mirror_normalized": len(shared),
            "sequences_with_shared_source_a": sum(bool(ids & shared) for ids in per_sequence[left]),
            "sequences_with_shared_source_b": sum(bool(ids & shared) for ids in per_sequence[right]),
        })
    return rows


def offsets(predictions, targets):
    """Signed version of the repository's sorted one-to-one matcher."""
    i = j = 0
    result = []
    predictions, targets = sorted(predictions), sorted(targets)
    while i < len(predictions) and j < len(targets):
        delta = predictions[i] - targets[j]
        if delta < -TOLERANCE:
            i += 1
        elif delta > TOLERANCE:
            j += 1
        else:
            result.append(delta)
            i += 1
            j += 1
    return result, (len(result), len(predictions) - len(result), len(targets) - len(result))


def read_predictions(path, metrics, expected, cl_key=None):
    observed = set()
    histogram = Counter()
    totals = np.zeros(3, dtype=np.int64)
    geometries = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            sid = row["sequence_id"]
            if cl_key:
                require((row["stage"], row["task"], row["policy"]) == cl_key, str(path))
                key = (sid, row["boundary_ordinal"])
                target = expected[key]
                targets = (target,)
                geometries.append((key, row["crop_start"]))
            else:
                key = sid
                targets = expected[key]
            require(key not in observed, f"Duplicate prediction for {key} in {path}")
            observed.add(key)
            require(tuple(sorted(row["targets"])) == targets, f"Reference mismatch in {path}: {key}")
            delta, counts = offsets([p["transition"] for p in row["predictions"]], targets)
            totals += counts
            histogram.update(delta)
    require(observed == expected.keys(), f"Missing prediction rows in {path}")
    require(
        list(totals) == [metrics[f"{k}@{TOLERANCE}"] for k in ("tp", "fp", "fn")],
        f"Locked metric counts differ in {path}",
    )
    return histogram, totals, dict(geometries)


def spacing_iid(points, distances):
    result = []
    gaps = {sid: np.diff(p) for sid, p in points.items()}
    denominator = sum(len(v) for v in gaps.values())
    for distance in sorted(distances | {DISTANCE}):
        n = {sid: int(np.count_nonzero(v < distance)) for sid, v in gaps.items()}
        result.append({
            "regime": "IID", "scope": "all_sequences", "threshold_frames": distance,
            "unit": "adjacent_pairs", "total_units": denominator, "close_units": sum(n.values()),
            "total_sequences": len(gaps), "sequences_affected": sum(v > 0 for v in n.values()),
            "close_units_in_same_crop": "",
        })
    return result


def spacing_cl(refs, crops, points, lengths, distances):
    result = []
    for task, by_instance in refs.items():
        for distance in sorted(distances[task] | {DISTANCE}):
            close = within = 0
            sequences = set()
            for key, t in by_instance.items():
                sid, _ = key
                s = crops[task][key]
                end = min(lengths[sid], s + CROP) - 1
                neighbors = [b for b in points[sid] if b != t and abs(b - t) < distance]
                if neighbors:
                    close += 1
                    sequences.add(sid)
                    within += any(s <= b < end for b in neighbors)
            result.append({
                "regime": "CL", "scope": task, "threshold_frames": distance,
                "unit": "target_windows", "total_units": len(by_instance), "close_units": close,
                "total_sequences": len({k[0] for k in by_instance}), "sequences_affected": len(sequences),
                "close_units_in_same_crop": within,
            })
    return result


def quantiles(x):
    if len(x) == 0:
        return [None] * 5
    return np.percentile(x, [5, 25, 50, 75, 95]).tolist()


def summarize_offsets(groups):
    summaries, histograms = [], []
    for key, (hist, counts) in sorted(groups.items()):
        regime, stage, scope, label, seed, dmin = key
        tp, fp, fn = map(int, counts)
        vals = np.array(list(hist), dtype=np.float64)
        n = np.array(list(hist.values()), dtype=np.int64)
        errors = np.repeat(vals, n)
        base = dict(regime=regime, stage=stage, scope=scope, policy=label, seed=seed, min_distance_frames=dmin)
        summaries.append({
            **base, "tp": tp, "fp": fp, "fn": fn,
            "recall": tp / (tp + fn) if tp + fn else None,
            "early": int(n[vals < 0].sum()), "exact": int(n[vals == 0].sum()),
            "late": int(n[vals > 0].sum()), "mean_signed_frames": float(errors.mean()) if tp else None,
            "mean_absolute_frames": float(np.abs(errors).mean()) if tp else None,
            **dict(zip(("p05", "p25", "p50", "p75", "p95"), quantiles(errors), strict=True)),
        })
        histograms.extend({**base, "signed_offset_frames": v, "count": c} for v, c in sorted(hist.items()))
    return summaries, histograms


def motion_proxy(motion, boundaries):
    """Compare a boundary to two nearby, unannotated within-sequence controls."""
    x = motion[:, :22].astype(np.float64, copy=False)
    rel = x - x[:, :1]
    root_speed = np.linalg.norm(np.diff(x[:, 0], axis=0), axis=-1)
    # Position second difference centered at the first pose after each tested transition.
    pose_bend = np.sqrt(np.mean(np.diff(rel, n=2, axis=0) ** 2, axis=(1, 2)))
    annotations = set(boundaries)
    probe = {}
    for b in annotations:
        left, right = b - CONTROL_OFFSET, b + CONTROL_OFFSET
        if left < 0 or right >= len(pose_bend):
            continue
        if any(p in annotations for c in (left, right)
               for p in range(c - CONTROL_CLEARANCE + 1, c + CONTROL_CLEARANCE)):
            continue
        values = (
            root_speed[b], (root_speed[left] + root_speed[right]) / 2,
            pose_bend[b], (pose_bend[left] + pose_bend[right]) / 2,
        )
        require(np.isfinite(values).all(), "Nonfinite motion diagnostic")
        probe[b] = values
    return probe


def motion_summary(scope, points, values):
    arr = np.asarray(list(values), dtype=np.float64)
    result = []
    for i, key in enumerate(("root_step_displacement", "root_relative_second_difference_rms")):
        boundary, control = arr[:, 2*i], arr[:, 2*i+1]
        result.append({
            "scope": scope, "metric": key, "eligible_boundaries": points, "paired_boundaries": len(arr),
            "paired_fraction": len(arr) / points,
            "boundary_median": float(np.median(boundary)), "control_median": float(np.median(control)),
            "median_paired_difference": float(np.median(boundary - control)),
            "fraction_boundary_greater": float(np.mean(boundary > control)),
        })
    return result


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--iid-dir", type=Path, default=ROOT / "iid_final_test_v1_20260807_113225")
    parser.add_argument("--cl-dir", type=Path, default=ROOT / "cl_final_test_v1")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/paper/compmo_validity"))
    args = parser.parse_args()
    d, iid, cl, out = (p.resolve() for p in (args.data_root, args.iid_dir, args.cl_dir, args.output_dir))
    for src in (d, iid, cl):
        require(out != src and src not in out.parents, "Choose an output folder outside all inputs")
    require(not out.exists(), "Use a fresh output folder")
    manifest_path = cl / "test_task_manifest.json"
    manifest = read_json(manifest_path)
    input_hashes = {f: sha256_file(d / f) for f in ("train.txt", "val.txt", "test.txt", "overall_timelines.txt")}
    require(input_hashes["test.txt"] == manifest["test_split_sha256"], "Unexpected test split")
    require(input_hashes["overall_timelines.txt"] == manifest["timeline_annotation_sha256"], "Unexpected annotations")
    timelines = read_timelines(d / "overall_timelines.txt")
    splits = {s: set((d / f"{s}.txt").read_text(encoding="utf-8").split()) for s in SPLITS}
    require(len(timelines) == len(set.union(*splits.values())) == 60000, "Unexpected timeline count")
    sources = split_audit("released_splits", splits, timelines)
    iid_runs, cl_runs = [], []

    # Reconstruct references and compute an exploratory local motion-cue diagnostic.
    points, lens, proxy = {}, {}, {}
    abs_cl_ref = defaultdict(dict)
    for task, meta in manifest["tasks"].items():
        for item in meta["test_instances"]:
            sid, ordinal = item["sample_id"], item["boundary_ordinal"]
            abs_cl_ref[task][sid, ordinal] = timelines[int(sid)][ordinal + 1][0]
    for sid in sorted(splits["test"]):
        path = d / "test" / f"{sid}.npy"
        motion = np.load(path, mmap_mode="r")
        require(motion.ndim == 3 and motion.shape[1] >= 22 and motion.shape[2] == 3, f"Unexpected motion shape: {path}")
        lens[sid] = len(motion)
        p = [b for b, _ in timelines[int(sid)][1:] if 0 <= b < len(motion) - 1]
        points[sid] = tuple(sorted(set(p)))  # The locked hard-target vector deduplicates frame indices.
        proxy[sid] = motion_proxy(motion, points[sid])
    for task, refs in abs_cl_ref.items():
        require(all(t in points[sid] for (sid, _), t in refs.items()), f"Invalid CL target for {task}")
    stitching = motion_summary("IID_all", sum(map(len, points.values())), itertools.chain.from_iterable(v.values() for v in proxy.values()))
    for task, refs in abs_cl_ref.items():
        available = [proxy[sid][t] for (sid, _), t in refs.items() if t in proxy[sid]]
        stitching.extend(motion_summary(f"CL_{task}", len(refs), available))

    groups = {}
    iid_d = set()
    cl_d = defaultdict(set)
    cl_crops = {}
    artifact_hashes = {"cl_test_task_manifest.json": sha256_file(manifest_path)}
    for label, family, iid_policy, cl_policy in POLICIES:
        for seed in SEEDS:
            job_dir = iid / "evaluations" / f"{family}_seed{seed}__{iid_policy}"
            p = job_dir / "predictions.jsonl"
            meta = read_json(job_dir / "result.json")
            dist = int(meta["min_distance"])
            iid_d.add(dist)
            groups["IID", "-", "all", label, str(seed), str(dist)] = read_predictions(p, meta["metrics"], points)[:2]
            artifact_hashes[f"IID/{job_dir.name}"] = sha256_file(p)
            selection = iid.parents[2] / meta["checkpoint"]["path"]
            sel_path = selection.parent.parent / "data_selection.json"
            if sel_path.exists() and sel_path not in iid_runs:
                iid_runs.append(sel_path)
                artifact_hashes[f"IID/selection/{sel_path.parent.name}"] = sha256_file(sel_path)
                sel = read_json(sel_path)
                used = {"train": set(sel["train_ids"]), "val": set(sel["validation_ids"]), "test": splits["test"]}
                require(all(used[s] <= splits[s] for s in SPLITS), "IID run split membership differs")
                sources.extend(split_audit(f"IID:{selection.parent.parent.name}", used, timelines))
            model = cl / "models" / f"{family}_seed{seed}"
            for row in read_json(model / "performance_matrix.json"):
                if row["policy"] != cl_policy:
                    continue
                task, stage = row["eval_task"], row["stage"]
                p = cl / row["prediction_file"]
                dist = int(row["min_distance_frames"])
                cl_d[task].add(dist)
                hist, totals, geometries = read_predictions(p, row, abs_cl_ref[task], (stage, task, cl_policy))
                cl_crops.setdefault(task, geometries)
                require(geometries == cl_crops[task], f"CL crops differ in {p}")
                groups["CL", str(stage), task, label, str(seed), str(dist)] = hist, totals
                artifact_hashes[f"CL/{row['prediction_file']}"] = sha256_file(p)
                if stage == 4:
                    cp = row["checkpoint"]
                    if isinstance(cp, dict):
                        cp = cp["path"]
                    sel_path = cl.parents[2] / cp
                    sel_path = sel_path.parent.parent / "task_manifest.json"
                    if sel_path.exists() and sel_path not in cl_runs:
                        cl_runs.append(sel_path)
                        artifact_hashes[f"CL/selection/{sel_path.parent.name}"] = sha256_file(sel_path)
                        used = {
                            split: {i["sample_id"] for t in read_json(sel_path)["tasks"].values()
                                    for i in t[f"{split}_instances"]}
                            for split in ("train", "val")
                        }
                        used["test"] = {key[0] for refs in abs_cl_ref.values() for key in refs}
                        require(all(used[s] <= splits[s] for s in SPLITS), "CL run split membership differs")
                        sources.extend(split_audit(f"CL:{sel_path.parent.name}", used, timelines))
    require(len(groups) == 252, "Unexpected number of locked prediction files")
    require(len(iid_runs) == len(cl_runs) == 9, f"Expected nine membership snapshots per regime; found {len(iid_runs)}, {len(cl_runs)}")

    # Also report pooled event counts across the previous seed-specific rows.
    for (regime, stage, task, label, _, _), (hist, count) in list(groups.items()):
        agg = (regime, stage, task, label, "pooled", "varies_by_seed")
        h, c = groups.setdefault(agg, (Counter(), np.zeros(3, dtype=np.int64)))
        h.update(hist)
        c += count
    summaries, histograms = summarize_offsets(groups)
    spacing = spacing_iid(points, iid_d) + spacing_cl(abs_cl_ref, cl_crops, points, lens, cl_d)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("spacing", spacing), ("offset_summary", summaries), ("offset_histogram", histograms),
                       ("source_overlap", sources), ("stitching_proxy", stitching)):
        write_csv(out / f"{name}.csv", rows)
    meta = {
        "fps": FPS, "matching_tolerance_frames": TOLERANCE, "reference_spacing_frames": DISTANCE,
        "iid_decoder_min_distances": sorted(iid_d),
        "cl_decoder_min_distances_by_task": {k: sorted(v) for k, v in cl_d.items()},
        "prediction_files": 252, "iid_membership_snapshots": len(iid_runs), "cl_membership_snapshots": len(cl_runs),
        "cl_crop_frames": CROP, "proxy_control_offset_frames": CONTROL_OFFSET,
        "proxy_minimum_control_clearance_frames": CONTROL_CLEARANCE,
        "paired_kinematic_proxy_only": True, "python_version": platform.python_version(),
        "numpy_version": np.__version__, "data_sha256": input_hashes, "prediction_artifact_sha256": artifact_hashes,
    }
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(meta, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"Verified 252 prediction files and wrote six audit artifacts to {out}")


if __name__ == "__main__":
    main()
