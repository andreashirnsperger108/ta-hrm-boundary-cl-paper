"""Reproduce the paper's fixed and adaptive early-exit comparison without training."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ta_hrm.data.compmo import CompMoDataset, compmo_collate
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import load_checkpoint

from analyze_attention_window_edges import sha256_file
from early_exit_tools import (
    DEPLOYABLE, FIXED, REFERENCES, allowed_confidence, counts, decode, decode_bank,
    fixed_views, forward_policy, micro_f1, model_args, oracle_depths, peak_bank,
)


THRESHOLDS = tuple(i / 100 for i in range(20, 91, 5))
DISTANCES = (5, 10, 15, 20, 30)
CUTOFFS = (.65, .75, .85, .90, .95)
SEEDS = (42, 123, 456)
LOCKS = {"iid": "iid_test_locked.yaml", "cl": "cl_validation_policies_locked_v1.yaml"}
TEST_MANIFEST = ROOT / "outputs/final_test/cl_final_test_v1/test_task_manifest.json"
SCHEMA = "paper_early_exit_v1"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def session(regime, seed, device):
    lock_path = ROOT / "configs/evaluation" / LOCKS[regime]
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    job = next(item for item in lock["models"] if item["id"] == f"ta_hrm_act_seed{seed}")
    checkpoint = ROOT / job["checkpoint"]["path"]
    digest = sha256_file(checkpoint)
    if digest != job["checkpoint"]["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
    run = checkpoint.parent.parent
    config_path = run / "config.json"
    config = load_json(config_path)
    if config["seed"] != seed or config["model"]["name"] != "ta_hrm_act":
        raise ValueError(f"Unexpected checkpoint config: {config_path}")
    selection = run / ("data_selection.json" if regime == "iid" else "task_manifest.json")
    meta = {
        "schema": SCHEMA, "regime": regime, "seed": seed, "checkpoint_sha256": digest,
        "config_sha256": sha256_file(config_path), "selection_sha256": sha256_file(selection),
        "historical_policy_lock_sha256": sha256_file(lock_path),
        "implementation_sha256": {p.name: sha256_file(p) for p in (
            Path(__file__), Path(__file__).with_name("early_exit_tools.py"),
            ROOT / "scripts/analyze_attention_window_edges.py",
            *(ROOT / "src/ta_hrm" / name for name in (
                "data/compmo.py", "data/features.py", "constants.py", "evaluation/metrics.py",
                "models/common.py", "models/factory.py", "models/layers.py",
                "models/reasoning.py", "models/ta_hrm.py", "models/ta_hrm_act.py",
                "training/checkpoints.py",
            )),
        )},
    }
    refs = {}
    for key, name in zip(REFERENCES, ("best_quality", "compute_efficient"), strict=True):
        policy = next(p for p in job["policies"] if p["name"] == name)
        refs[key] = {"threshold": policy["threshold"],
                     "min_distance": policy.get("min_distance_frames", policy.get("min_distance")),
                     "act_halt_threshold": policy["act_halt_threshold"]}
    act = build_model(config["model"]).to(device).eval()
    load_checkpoint(checkpoint, act, device=device)
    return config, load_json(selection), meta, refs, act, fixed_views(config["model"], act)


def datasets(root, regime, split, config, selection, seed, test_tasks=None):
    cfg = config["data"]
    base = {"root": root, "split": split, "fps": cfg["fps"], "heatmap_sigma": cfg["heatmap_sigma_frames"],
            "training": False, "seed": seed}
    if regime == "iid":
        spec = {"ids": selection["validation_ids"]} if split == "val" else {}
        return {"all": CompMoDataset(**base, crop_frames=None, **spec)}
    manifest = selection if split == "val" else test_tasks
    cfg_crop = cfg["crop_frames"]
    return {task: CompMoDataset(**base, crop_frames=cfg_crop,
                                instances=manifest["tasks"][task][f"{split}_instances"])
            for task in manifest["task_order"]}


def move(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def full_rollout(act, batch):
    args, kwargs = model_args(batch)
    return act(*args, **kwargs, force_full_depth=True)["depth_outputs"]


def target_rows(raw):
    hard = raw["boundary_hard"] & raw["transition_mask"] if raw["boundary_hard"].dtype == torch.bool else (
        (raw["boundary_hard"] > .5) & raw["transition_mask"])
    return [tuple(float(t) for t in torch.nonzero(row, as_tuple=True)[0].tolist()) for row in hard]


def candidate_grid():
    return tuple((threshold, distance) for threshold in THRESHOLDS for distance in DISTANCES)


def calibration(act, task_datasets, device, batch_size):
    grid = candidate_grid()
    per_task = []
    for task, ds in task_datasets.items():
        fixed_counts = np.zeros((len(grid), 3, 3), dtype=np.int64)
        conf_counts = np.zeros((len(grid), len(CUTOFFS), 3), dtype=np.int64)
        conf_depth_sum = np.zeros(len(CUTOFFS), dtype=np.int64)
        for raw in DataLoader(ds, batch_size=batch_size, collate_fn=compmo_collate):
            batch = move(raw, device)
            cycle = full_rollout(act, batch)
            logits = torch.stack([x["boundary_logits"] for x in cycle], dim=1)
            confidence = torch.stack([
                allowed_confidence(logits[:, dep], batch["transition_mask"]) for dep in range(3)
            ], dim=1).cpu().numpy()
            probs = torch.sigmoid(logits).cpu().numpy()
            masks = raw["transition_mask"].numpy()
            for i, target in enumerate(target_rows(raw)):
                banks = [peak_bank(probs[i, j], masks[i], THRESHOLDS[0]) for j in range(3)]
                depth_indices = [next((j for j in range(2) if confidence[i, j] >= c), 2)
                                 for c in CUTOFFS]
                conf_depth_sum += np.asarray(depth_indices) + 1
                for g, (threshold, distance) in enumerate(grid):
                    by_depth = np.asarray([
                        counts([{"transition": t, "score": s} for t, s in decode_bank(bank, threshold, distance)], target)
                        for bank in banks
                    ])
                    fixed_counts[g] += by_depth
                    conf_counts[g] += by_depth[depth_indices]
        per_task.append((fixed_counts, conf_counts, conf_depth_sum, len(ds)))
        print(f"Calibration: {task}, {len(ds)} validation windows/sequences", flush=True)

    def macro(kind, g, i):
        return float(np.mean([micro_f1(x[kind][g, i]) for x in per_task]))

    selection = {}
    for depth, name in enumerate(FIXED):
        index = max(range(len(grid)), key=lambda g: (macro(0, g, depth), -g))
        th, dist = grid[index]
        selection[name] = dict(threshold=th, min_distance=dist, val_f1_at_5=macro(0, index, depth),
                               val_mean_cycles=depth + 1)
    val_depth = [float(np.mean([x[2][i] / x[3] for x in per_task])) for i in range(len(CUTOFFS))]
    confidence_grid = [(g, i) for g, (threshold, _) in enumerate(grid)
                       for i, c in enumerate(CUTOFFS) if c >= threshold]
    g, i = max(confidence_grid, key=lambda gi: (macro(1, *gi), -val_depth[gi[1]], -gi[0], -gi[1]))
    th, dist = grid[g]
    selection["confidence"] = dict(threshold=th, min_distance=dist, confidence_threshold=CUTOFFS[i],
                                   val_f1_at_5=macro(1, g, i), val_mean_cycles=val_depth[i])
    return selection


def test_inputs(root, seed, regime):
    manifest = load_json(TEST_MANIFEST)
    if sha256_file(root / "test.txt") != manifest["test_split_sha256"]:
        raise ValueError("Released CompMo test membership differs from the original lock")
    if sha256_file(root / "overall_timelines.txt") != manifest["timeline_annotation_sha256"]:
        raise ValueError("CompMo annotations differ from the original lock")
    digest = sha256_file(TEST_MANIFEST)
    if regime == "cl":
        legacy = load_json(TEST_MANIFEST.parent / "models" / f"ta_hrm_act_seed{seed}" / "continual_summary.json")
        if digest != legacy["test_task_manifest_sha256"]:
            raise ValueError("CL test-task manifest differs from the historical test")
    return manifest, digest


def evaluate(act, fixed, task_datasets, device, batch_size, policies, output):
    results = {name: {} for name in (*DEPLOYABLE, "oracle")}
    for task, ds in task_datasets.items():
        saved = {name: [] for name in results}
        expected_targets = []
        choice_counts = []
        for raw in DataLoader(ds, batch_size=batch_size, collate_fn=compmo_collate):
            batch = move(raw, device)
            cycle = full_rollout(act, batch)
            depth_results = {name: (cycle[j]["boundary_logits"], [j + 1] * len(raw["ids"]))
                             for j, name in enumerate(FIXED)}
            for name in ("confidence", *REFERENCES):
                result = forward_policy(act, fixed, batch, name, policies[name])
                depth_results[name] = (result["boundary_logits"], result["compute_depth"].tolist())
            offsets = raw["crop_starts"].tolist()
            target = [tuple(o + x for x in t) for o, t in zip(offsets, target_rows(raw), strict=True)]
            expected_targets.extend(target)
            decoded = {name: (decode(logits, batch, policies[name]), depth)
                       for name, (logits, depth) in depth_results.items()}
            for j, key in enumerate(raw["ids"]):
                for name, (events, depths) in decoded.items():
                    saved[name].append({
                        "instance_id": key, "sequence_id": raw["sequence_ids"][j],
                        "boundary_ordinal": raw["target_boundary_ordinals"][j], "crop_start": offsets[j],
                        "targets": target[j], "compute_depth": depths[j],
                        "predictions": [{"transition": e.transition + offsets[j], "score": e.score}
                                        for e in events[j]],
                    })
                choice_counts.append([counts(saved[name][-1]["predictions"], target[j]) for name in FIXED])

        draw = oracle_depths(choice_counts)
        saved["oracle"] = [saved[FIXED[dep]][index] for index, dep in enumerate(draw)]
        for name, rows in saved.items():
            cnt = np.asarray([counts(row["predictions"], t) for row, t in zip(rows, expected_targets, strict=True)]).sum(axis=0)
            depths = [r["compute_depth"] for r in rows]
            results[name][task] = {
                "f1_at_5": micro_f1(cnt), "tp": int(cnt[0]), "fp": int(cnt[1]), "fn": int(cnt[2]),
                "instances": len(rows), "mean_cycles": float(np.mean(depths)),
                "depth_counts": {str(k): depths.count(k) for k in (1, 2, 3)},
            }
            with (output / f"{task}__{name}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
        if any(results["oracle"][task]["f1_at_5"] + 1e-14 < results[k][task]["f1_at_5"] for k in FIXED):
            raise ValueError(f"Oracle upper-bound invariant failed: {task}")
        print(f"Test: {task}, {len(ds)} retained test windows/sequences", flush=True)
    return {name: {"f1_at_5": float(np.mean([r["f1_at_5"] for r in tasks.values()])),
                   "mean_cycles": float(np.mean([r["mean_cycles"] for r in tasks.values()])),
                   "by_task": tasks} for name, tasks in results.items()}


def probe(act, fixed, task_datasets, device, refs):
    for task, ds in task_datasets.items():
        if len(ds) < 2:
            raise ValueError(f"Need two validation instances for the probe: {task}")
        raw = compmo_collate([ds[0], ds[1]])
        batch = move(raw, device)
        full = full_rollout(act, batch)
        args, kwargs = model_args(batch)
        for depth, name in enumerate(FIXED, 1):
            calls = []
            hook = fixed[name].reasoner.register_forward_pre_hook(lambda module, args: calls.append(1))
            try:
                out = fixed[name](*args, **kwargs)
            finally:
                hook.remove()
            if len(calls) != depth or out["compute_depth"].tolist() != [depth, depth]:
                raise ValueError(f"Wrong number of executed cycles for {name}")
            logits = full[depth - 1]["boundary_logits"]
            torch.testing.assert_close(out["boundary_logits"], logits, rtol=1e-5, atol=1e-6)
            policy = refs["act_q"]
            if decode(out["boundary_logits"], batch, policy) != decode(logits, batch, policy):
                raise ValueError(f"Different decoded events for {name}")
            prob = torch.sigmoid(logits).cpu().numpy()
            masks = raw["transition_mask"].numpy()
            for j, (row, bank_mask) in enumerate(zip(prob, masks, strict=True)):
                bank = peak_bank(row, bank_mask, THRESHOLDS[0])
                for th, dist in candidate_grid():
                    expect = decode(logits[j:j+1], {"transition_mask": batch["transition_mask"][j:j+1]},
                                    {"threshold": th, "min_distance": dist})[0]
                    if [(e.transition, e.score) for e in expect] != decode_bank(bank, th, dist):
                        raise ValueError("Fast calibration decoder differs from the locked decoder")
        for cutoff in CUTOFFS:
            confidence = allowed_confidence(full[0]["boundary_logits"], batch["transition_mask"])
            confidence2 = allowed_confidence(full[1]["boundary_logits"], batch["transition_mask"])
            expected = [1 if a >= cutoff else 2 if b >= cutoff else 3
                        for a, b in zip(confidence.tolist(), confidence2.tolist(), strict=True)]
            actual = forward_policy(act, fixed, batch, "confidence", {"confidence_threshold": cutoff})
            if actual["compute_depth"].tolist() != expected:
                raise ValueError("Online confidence policy differs from cached decisions")
            for j, depth in enumerate(expected):
                torch.testing.assert_close(actual["boundary_logits"][j], full[depth-1]["boundary_logits"][j],
                                           rtol=1e-5, atol=1e-6)
        print(f"Verified fixed exits, calibration decoder, and online confidence: {task}", flush=True)


def profile(act, fixed, root, device, policies, warmup, n):
    if device.type != "cuda" or "RTX 4090" not in torch.cuda.get_device_name(device):
        raise ValueError("Use an RTX 4090 for the final latency protocol")
    data = CompMoDataset(root=root, split="val", crop_frames=512, training=False)
    loader = DataLoader(data, batch_size=4, collate_fn=compmo_collate)
    raw = next(x for x in loader if tuple(x["motion"].shape[:2]) == (4, 512))
    import hashlib
    h = hashlib.sha256()
    for name in ("motion", "frame_mask", "transition_mask"):
        t = raw[name].contiguous()
        h.update(name.encode())
        h.update(str((t.dtype, tuple(t.shape))).encode())
        h.update(t.numpy().tobytes())
    batch = move(raw, device)
    timing = {k: [] for k in DEPLOYABLE}
    cycles = {}
    for name in DEPLOYABLE:
        for _ in range(warmup):
            forward_policy(act, fixed, batch, name, policies[name])
        torch.cuda.synchronize(device)
    for i in range(n):
        shift = i % len(DEPLOYABLE)
        for name in DEPLOYABLE[shift:] + DEPLOYABLE[:shift]:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            out = forward_policy(act, fixed, batch, name, policies[name])
            torch.cuda.synchronize(device)
            timing[name].append(1000 * (time.perf_counter() - start))
            cycles.setdefault(name, out["compute_depth"].tolist())
    return {
        "timed_scope": "synchronized model forward incl. halt logic, excl. common decoder and IO",
        "device": torch.cuda.get_device_name(device), "batch_size": 4, "frames": 512,
        "validation_ids": raw["ids"], "input_tensor_sha256": h.hexdigest(), "warmup": warmup, "iterations": n,
        "policies": {k: {"mean_ms": float(np.mean(v)), "median_ms": float(np.median(v)),
                         "latency_samples_ms": v, "depths": cycles[k]} for k, v in timing.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("verify", "calibrate", "test", "profile"))
    p.add_argument("--regime", choices=LOCKS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iterations", type=int, default=200)
    a = p.parse_args()
    if a.phase != "verify" and (a.output_dir is None or a.output_dir.exists()):
        p.error("Use a new --output-dir for calibration, test or profile")
    if a.phase == "test" and not a.allow_test:
        p.error("Test is gated; use --allow-test only after validating and freezing calibration")
    if a.phase in ("test", "profile") and a.calibration is None:
        p.error("Pass the frozen --calibration JSON")
    if a.batch_size < 1 or a.warmup < 1 or a.iterations < 1:
        p.error("Batch size and iteration counts must be positive")
    if a.output_dir is not None:
        out = a.output_dir.resolve()
        sandbox = (ROOT / "outputs/paper/early_exit").resolve()
        if sandbox not in out.parents:
            p.error(f"Choose a fresh output directory below {sandbox}")

    device = torch.device(a.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    cfg, selection, ctx, refs, act, fixed = session(a.regime, a.seed, device)
    ctx.update({"timeline_sha256": sha256_file(a.data_root / "overall_timelines.txt"),
                "val_split_sha256": sha256_file(a.data_root / "val.txt")})
    runtime = {"torch": torch.__version__, "numpy": np.__version__, "device": str(device),
               "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "batch_size": a.batch_size, "floating_point": "FP32, no AMP or TF32"}
    with torch.inference_mode():
        if a.phase == "verify":
            tasks = datasets(a.data_root, a.regime, "val", cfg, selection, a.seed)
            probe(act, fixed, tasks, device, refs)
            return
        if a.phase == "calibrate":
            tasks = datasets(a.data_root, a.regime, "val", cfg, selection, a.seed)
            policies = calibration(act, tasks, device, a.batch_size)
            out.mkdir(parents=True, exist_ok=False)
            write_json(out / "calibration.json", {"inputs": ctx, "runtime": runtime,
                                                  "policies": {**policies, **refs}})
            return

        lock_hash = sha256_file(a.calibration)
        frozen = load_json(a.calibration)
        if frozen["inputs"] != ctx or any(frozen["policies"][name] != refs[name] for name in REFERENCES):
            raise ValueError("Calibration does not match the checkpoint, code or locked inputs")
        policies = frozen["policies"]
        if a.phase == "test":
            if frozen["runtime"] != runtime:
                raise ValueError("Match the calibration runtime and batch size for final evaluation")
            manifest, manifest_hash = test_inputs(a.data_root, a.seed, a.regime)
            tasks = datasets(a.data_root, a.regime, "test", cfg, selection, a.seed, manifest)
            expected = {"iid": 6000, "cl": 5786}[a.regime]
            if sum(len(ds) for ds in tasks.values()) != expected:
                raise ValueError("Unexpected test size")
            out.mkdir(parents=True, exist_ok=False)
            values = evaluate(act, fixed, tasks, device, a.batch_size, policies, out)
            write_json(out / "test.json", {"inputs": ctx, "runtime": runtime, "calibration_sha256": lock_hash,
                                          "historical_test_manifest_sha256": manifest_hash, "policies": values})
            with (out / "test.csv").open("x", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows([("policy", "f1_at_5", "mean_cycles"), *[
                    (k, v["f1_at_5"], v["mean_cycles"]) for k, v in values.items()
                ]])
        elif a.phase == "profile":
            timings = profile(act, fixed, a.data_root, device, policies, a.warmup, a.iterations)
            out.mkdir(parents=True, exist_ok=False)
            write_json(out / "profile.json", {"inputs": ctx, "runtime": runtime,
                                             "calibration_sha256": lock_hash, **timings})


if __name__ == "__main__":
    main()
