"""Prepare and run a frozen-checkpoint IID Transformer attention-window diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_attention_window_edges import match_events, sha256_file
from early_exit_tools import decode_bank, micro_f1, peak_bank
from evaluate_locked_test import _load_model
from paper_analysis_common import SEEDS
from run_early_exit import candidate_grid, load_json, move, target_rows, write_json
from ta_hrm.data.compmo import CompMoDataset, compmo_collate
from ta_hrm.evaluation.locked_test import (
    validate_locked_protocol, verify_calibration, verify_locked_file, verify_test_split,
)
from ta_hrm.evaluation.metrics import decode_batch
from ta_hrm.utils.config import load_yaml


LOCK = Path("configs/evaluation/iid_test_locked.yaml")
HISTORICAL = Path("outputs/final_test/iid_final_test_v1_20260807_113225/evaluations")
OUT = Path("outputs/paper/transformer_window_test")
VARIANTS = {"aligned": (0, 0, 0), "shifted": (128, 128, 128), "alternating": (0, 128, 0),
            "overlap": None}
TRACKS = ("locked_decoder", "validation_recalibrated")
WINDOW, BATCH, TOL = 256, 4, 5
STRIDE, PROFILE_BATCHES, WARMUP_ROUNDS, PROFILE_ROUNDS = 128, 16, 2, 8
TIMELINE_SHA = "c8e63f118cf5eb27e2f5e0c4c57fb6facfb902919e55860b8b0112fd3390f2a3"
METRICS = ("f1_at_5", "recall_at_5", "edge_0_5_recall", "near_6_20_recall", "interior_recall")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def variant_spec():
    return {name: list(offsets) if offsets is not None else {
        "window": WINDOW, "stride": STRIDE, "fusion": "mean_attention_before_residual"
    } for name, offsets in VARIANTS.items()}


def shifted_layer(layer, x, mask, offset):
    if not offset:
        return layer(x, mask)
    # Pad the already encoded state, not the input poses. Never wrap the tail.
    shifted = layer(pad(x, (0, 0, offset, 0)), pad(mask, (offset, 0), value=False))
    return shifted[:, offset:, :]


def overlapping_attention(layer, x, mask):
    """Run half-stride attention and average only valid copies of each frame."""
    batch, length, dim = x.shape
    windows = 1 + max(0, length - WINDOW + STRIDE - 1) // STRIDE
    tail = WINDOW + STRIDE * (windows - 1) - length
    states = pad(x, (0, 0, 0, tail)).unfold(1, WINDOW, STRIDE).transpose(-1, -2)
    window_masks = pad(mask, (0, tail), value=False).unfold(1, WINDOW, STRIDE)
    starts = torch.arange(windows, device=x.device) * STRIDE
    # Do not add a trailing window when the previous one already covers the sequence.
    # CompMo batches contain contiguous valid prefixes followed by padding.
    active = (starts == 0) | (starts + WINDOW - STRIDE < mask.sum(dim=1, keepdim=True))
    window_masks = window_masks & active.unsqueeze(-1)
    valid = window_masks.reshape(-1, WINDOW)
    padding_only = ~valid.any(dim=1)
    safe = valid.clone()
    safe[:, 0] |= padding_only
    normed = layer.attn_norm(states.reshape(-1, WINDOW, dim))
    attention, _ = layer.attn(normed, normed, normed, key_padding_mask=~safe, need_weights=False)
    attention = attention.masked_fill(~valid.unsqueeze(-1), 0).reshape(batch, windows, WINDOW, dim)
    # Chunk j receives the first half of window j and the second half of window j-1.
    # This avoids scatter-add and makes the reduction order explicit.
    left = pad(attention[:, :, :STRIDE], (0, 0, 0, 0, 0, 1))
    right = pad(attention[:, :, STRIDE:], (0, 0, 0, 0, 1, 0))
    copies = (pad(window_masks[:, :, :STRIDE].to(torch.int8), (0, 0, 0, 1))
              + pad(window_masks[:, :, STRIDE:].to(torch.int8), (0, 0, 1, 0)))
    fused = (left + right) / copies.clamp_min(1).unsqueeze(-1).to(attention.dtype)
    return fused.flatten(1, 2)[:, :length], copies.flatten(1, 2)[:, :length]


def overlapping_layer(layer, x, mask):
    attention, _ = overlapping_attention(layer, x, mask)
    x = x + layer.attn_dropout(attention)
    x = x + layer.ffn_dropout(layer.ffn(layer.ffn_norm(x)))
    return x * mask.unsqueeze(-1)


class WindowView(nn.Module):
    def __init__(self, backbone, variant):
        super().__init__()
        self.backbone = backbone
        self.offsets = VARIANTS[variant]

    def forward(self, motion, frame_mask, *, transition_mask):
        backbone = self.backbone
        if self.offsets == (0, 0, 0):
            return backbone(motion, frame_mask, transition_mask=transition_mask)["boundary_logits"]
        base = x = backbone.encode_motion(motion, frame_mask)
        if self.offsets is None:
            for layer in backbone.layers:
                x = overlapping_layer(layer, x, frame_mask)
        else:
            for layer, offset in zip(backbone.layers, self.offsets, strict=True):
                x = shifted_layer(layer, x, frame_mask, offset)
        return backbone.decode_boundaries(base, x, x, transition_mask)["boundary_logits"]


def job_specs(repo):
    lock = load_yaml(repo / LOCK)
    jobs = {j["model"]["seed"]: j for j in validate_locked_protocol(lock)
            if j["model"]["family"] == "transformer" and j["policy"]["name"] == "validation_selected"}
    require(set(jobs) == set(SEEDS) and lock["evaluation"]["batch_size"] == BATCH
            and lock["test_split"]["expected_sequences"] == 6000, "Unexpected locked IID protocol")
    return lock, jobs


def start(repo, data, seed, device):
    lock, jobs = job_specs(repo)
    job = jobs[seed]
    model_spec, policy = job["model"], job["policy"]
    ckpt = verify_locked_file(repo, model_spec["checkpoint"], "Checkpoint")
    calibration, _ = verify_calibration(repo, model_spec, policy)
    selection = ckpt.parent.parent / "data_selection.json"
    ids = load_json(selection)["validation_ids"]
    require(len(ids) == len(set(ids)) == 2500, "Incorrect validation subset")
    require(sha256_file(data / "overall_timelines.txt") == TIMELINE_SHA, "Unexpected timeline annotations")
    model, config, _ = _load_model(job, ckpt, device)
    model.eval()
    require(len(model.layers) == 3 and all(layer.attention_window == WINDOW for layer in model.layers),
            "Expected three 256-frame attention blocks")
    fingerprint_files = (repo / LOCK, calibration, selection, ckpt, *sorted((repo / "src/ta_hrm").rglob("*.py")),
                         *(repo / "scripts" / name for name in (
                             "analyze_attention_window_edges.py",
                             "bootstrap_all_predictions.py", "early_exit_tools.py", "evaluate_locked_test.py",
                             "paper_analysis_common.py", "run_early_exit.py",
                         )))
    signature = {path.relative_to(repo).as_posix(): sha256_file(path) for path in fingerprint_files}
    signature[f"scripts/{Path(__file__).name}"] = sha256_file(Path(__file__))
    meta = {"seed": seed, "input_sha256": signature, "timeline_sha256": TIMELINE_SHA,
            "variants": variant_spec(), "batch_size": BATCH,
            "evaluation_runtime": runtime(device)}
    original = {"threshold": float(policy["threshold"]), "min_distance": int(policy["min_distance"])}
    return lock, job, ids, config, model, meta, original


def runtime(device):
    return {"torch": torch.__version__, "device": str(device), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def loader(data, config, split, ids=None):
    cfg = config["data"]
    ds = CompMoDataset(data, split, crop_frames=None, ids=ids, training=False,
                       fps=cfg["fps"], heatmap_sigma=cfg["heatmap_sigma_frames"])
    return DataLoader(ds, batch_size=BATCH, num_workers=0, collate_fn=compmo_collate)


def inputs(batch):
    return (batch["motion"], batch["frame_mask"]), {"transition_mask": batch["transition_mask"]}


def verify_overlap(layer, d_model, device):
    # Compare against a literal per-sequence, per-window implementation, including
    # lengths immediately around a window boundary and a fully padded batch row.
    lengths = (0, 127, 256, 257, 384, 385, 530)
    x = torch.randn(len(lengths), max(lengths), d_model, device=device)
    mask = torch.arange(x.shape[1], device=device) < torch.tensor(lengths, device=device)[:, None]
    actual, copies = overlapping_attention(layer, x, mask)
    expected = torch.zeros_like(actual)
    weights = torch.zeros_like(copies)
    for i, length in enumerate(lengths):
        if length == 0:
            continue
        start = 0
        while True:
            stop = min(start + WINDOW, length)
            normed = layer.attn_norm(x[i:i+1, start:stop])
            segment, _ = layer.attn(normed, normed, normed, need_weights=False)
            expected[i, start:stop] += segment[0]
            weights[i, start:stop] += 1
            if stop == length:
                break
            start += STRIDE
    torch.testing.assert_close(copies, weights, rtol=0, atol=0)
    require(torch.equal(copies > 0, mask) and copies.max().item() == 2, "Incorrect overlap coverage")
    torch.testing.assert_close(actual, expected / weights.clamp_min(1).unsqueeze(-1),
                               rtol=3e-4, atol=3e-5)
    torch.testing.assert_close(overlapping_layer(layer, x[2:3, :256], mask[2:3, :256]),
                               layer(x[2:3, :256], mask[2:3, :256]), rtol=3e-4, atol=3e-5)


@torch.inference_mode()
def verify(data, ids, config, model, device):
    # Boundary isolation test in an actual attention block, with no wraparound.
    layer = model.layers[0]
    torch.manual_seed(42)
    x = torch.randn(1, 530, model.config.d_model, device=device)
    mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    changed = x.clone()
    changed[:, 128] += 5
    before, after = (shifted_layer(layer, a, mask, 128) for a in (x, changed))
    torch.testing.assert_close(before[:, :128], after[:, :128], atol=0, rtol=0)
    torch.testing.assert_close(before[:, 384:], after[:, 384:], atol=0, rtol=0)
    require(not torch.allclose(before[:, 129:131], after[:, 129:131]), "Expected shifted-window attention")
    changed = x.clone()
    changed[:, -1] += 5
    torch.testing.assert_close(before[:, :128], shifted_layer(layer, changed, mask, 128)[:, :128], atol=0, rtol=0)
    mask[:, 200:] = False
    masked = shifted_layer(layer, x, mask, 128)
    require(torch.isfinite(masked).all().item() and not torch.count_nonzero(masked[:, 200:]).item(),
            "Padding produced nonfinite or unmasked outputs")
    verify_overlap(layer, model.config.d_model, device)

    for raw in loader(data, config, "val", ids[:8]):
        batch = move(raw, device)
        args, kwargs = inputs(batch)
        native = model(*args, **kwargs)["boundary_logits"]
        for variant in VARIANTS:
            logits = WindowView(model, variant)(*args, **kwargs)
            require(logits.shape == native.shape and torch.isfinite(logits).all().item(), f"Invalid {variant} logits")
            if variant == "aligned":
                torch.testing.assert_close(logits, native, atol=0, rtol=0)
            else:
                require(not torch.equal(logits[batch["transition_mask"]], native[batch["transition_mask"]]),
                        f"{variant} had no effect")
            masks = raw["transition_mask"].numpy()
            probs = torch.sigmoid(logits).cpu().numpy()
            for threshold, min_distance in ((.20, 5), (.50, 20), (.90, 30)):
                native_decoded = decode_batch(logits, None, batch["transition_mask"],
                                              threshold=threshold, min_distance=min_distance)
                for i, events in enumerate(native_decoded):
                    bank = peak_bank(probs[i], masks[i], .20)
                    fast = decode_bank(bank, threshold, min_distance)
                    require(fast == [(int(e.transition), e.score) for e in events], "Decoder disagreement")
    print("Verified native parity, shifted isolation, overlap fusion, padding and decoder on 8 validation sequences")


@torch.inference_mode()
def calibrate(data, ids, config, model, device):
    grid = candidate_grid()
    totals = np.zeros((len(VARIANTS), len(grid), 3), dtype=np.int64)
    views = [WindowView(model, variant) for variant in VARIANTS]
    for raw in loader(data, config, "val", ids):
        batch = move(raw, device)
        args, kw = inputs(batch)
        masks, targets = raw["transition_mask"].numpy(), target_rows(raw)
        for v, view in enumerate(views):
            probs = torch.sigmoid(view(*args, **kw)).cpu().numpy()
            for p, mask, target in zip(probs, masks, targets, strict=True):
                bank = peak_bank(p, mask, grid[0][0])
                for g, (th, distance) in enumerate(grid):
                    m = match_events([t for t, _ in decode_bank(bank, th, distance)], target, TOL)
                    totals[v, g] += m.tp, m.fp, m.fn
    policies = {}
    for v, name in enumerate(VARIANTS):
        scores = [micro_f1(counts) for counts in totals[v]]
        k = max(range(len(scores)), key=lambda g: (scores[g], -g))
        th, dist = grid[k]
        policies[name] = dict(threshold=th, min_distance=dist, val_f1_at_5=scores[k])
    return policies


@torch.inference_mode()
def measure_latency(views, batches, synchronize, warmups, rounds):
    """Measure synchronized forward wall-time, with deterministic rotation of order."""
    names = tuple(views)
    measurements = []
    for r in range(warmups + rounds):
        for b, (args, kwargs) in enumerate(batches):
            first = (r + b) % len(names)
            for name in names[first:] + names[:first]:
                synchronize()
                started = time.perf_counter_ns()
                views[name](*args, **kwargs)
                synchronize()
                elapsed = (time.perf_counter_ns() - started) / 1e6
                if r >= warmups:
                    measurements.append({"round": r - warmups, "batch": b, "variant": name,
                                         "batch_latency_ms": elapsed})
    return measurements


@torch.inference_mode()
def profile(data, config, model, device):
    # One common list across checkpoint seeds, independent of validation scores.
    ids = sorted(set((data / "val.txt").read_text(encoding="utf-8").split()))[:BATCH * PROFILE_BATCHES]
    require(len(ids) == BATCH * PROFILE_BATCHES, "Incomplete profiling subset")
    batches, batch_lengths = [], []
    for raw in loader(data, config, "val", ids):
        args, kwargs = inputs(raw)
        batches.append((tuple(t.to(device) for t in args),
                        {name: t.to(device) for name, t in kwargs.items()}))
        batch_lengths.append(raw["frame_mask"].sum(dim=1).tolist())
    views = {name: WindowView(model, name) for name in VARIANTS}
    records = measure_latency(views, batches, lambda: torch.cuda.synchronize(device),
                              WARMUP_ROUNDS, PROFILE_ROUNDS)
    samples = {name: np.asarray([row["batch_latency_ms"] for row in records if row["variant"] == name])
               for name in views}
    aligned = float(np.median(samples["aligned"]))
    return {
        "scope": "synchronized forward-only wall time per batch with device-resident inputs",
        "includes_decoder": False, "includes_input_transfer": False, "includes_data_loading": False,
        "validation_ids": ids, "val_split_sha256": sha256_file(data / "val.txt"), "batch_lengths": batch_lengths,
        "warmup_rounds": WARMUP_ROUNDS, "measured_rounds": PROFILE_ROUNDS,
        "policies": {name: {"samples": len(ms), "mean_batch_ms": float(ms.mean()),
                            "median_batch_ms": float(np.median(ms)), "p95_batch_ms": float(np.quantile(ms, .95)),
                            "median_ratio_vs_aligned": float(np.median(ms)) / aligned}
                     for name, ms in samples.items()},
        "measurements": records,
        "gpu_memory_mib": torch.cuda.get_device_properties(device).total_memory // (1024 ** 2),
    }


def edge_bin(transition, frames):
    """Distance to the nearest internal edge of the original grid (not sequence ends)."""
    right_frame = int(transition) + 1
    upper = (right_frame // WINDOW + 1) * WINDOW
    lower = upper - WINDOW
    distances = [abs(right_frame - cut) for cut in (lower, upper) if 0 < cut < frames]
    distance = min(distances, default=WINDOW)
    return 0 if distance <= 5 else 1 if distance <= 20 else 2


def event_counts(events, targets, frames):
    m = match_events(events, targets, TOL)
    totals = np.bincount([edge_bin(t, frames) for t in targets], minlength=3)
    hits = np.bincount([edge_bin(t, frames) for t in m.matched_targets], minlength=3)
    return [m.tp, m.fp, m.fn, *hits.tolist(), *totals.tolist()]


def history(repo, seed, job_id):
    folder = repo / HISTORICAL / job_id
    meta = load_json(folder / "result.json")
    require(meta["seed"] == seed and meta["job_id"] == job_id, "Wrong original result")
    refs = {}
    with (folder / "predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            sid = row["sequence_id"]
            require(sid not in refs, f"Duplicate historical prediction for {sid}")
            refs[sid] = row
    require(len(refs) == meta["metrics"]["sequences"] == 6000, "Incomplete original predictions")
    rebuilt = np.zeros(3, dtype=np.int64)
    for row in refs.values():
        m = match_events([e["transition"] for e in row["predictions"]], row["targets"], TOL)
        rebuilt += m.tp, m.fp, m.fn
    require(rebuilt.tolist() == [meta["metrics"][f"{k}@{TOL}"] for k in ("tp", "fp", "fn")],
            "Original predictions do not match locked counts")
    hashes = {name: sha256_file(folder / name) for name in ("result.json", "predictions.jsonl")}
    return meta, refs, hashes


def metrics(counts):
    a = np.asarray(counts)
    num = a[..., [0, 0, 3, 4, 5]].copy()
    num[..., 0] *= 2
    den = np.stack((2*a[..., 0]+a[..., 1]+a[..., 2], a[..., 0]+a[..., 2],
                    a[..., 6], a[..., 7], a[..., 8]), axis=-1)
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


@torch.inference_mode()
def evaluate_test(repo, data, config, model, device, job, meta, original, cal_path, output):
    frozen = load_json(cal_path)
    require(all(frozen[k] == v for k, v in meta.items()), "Calibration provenance or runtime mismatch")
    require(frozen["original"] == original, "Original decoder mismatch")
    require(frozen["validation_sequences"] == 2500 and set(frozen["policies"]) == set(VARIANTS)
            and all((p["threshold"], p["min_distance"]) in candidate_grid() for p in frozen["policies"].values())
            and all(0 <= p["val_f1_at_5"] <= 1 for p in frozen["policies"].values()),
            "Incomplete calibration")
    verified, refs, historical_hashes = history(repo, meta["seed"], job["job_id"])
    require(verified["checkpoint_sha256"] == job["model"]["checkpoint"]["sha256"]
            and all(verified[k] == original[k] for k in original), "Historical run does not match checkpoint/decoder")
    views = {name: WindowView(model, name) for name in VARIANTS}
    keys, values = [], []
    parity = {"sequences_with_different_positions": 0, "aligned_counts": [0, 0, 0],
              "locked_counts": [verified["metrics"][f"{k}@{TOL}"] for k in ("tp", "fp", "fn")]}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as file:
        for raw in loader(data, config, "test"):
            batch = move(raw, device)
            args, kw = inputs(batch)
            targets = target_rows(raw)
            frames = raw["frame_mask"].sum(dim=1).tolist()
            records = [dict(sequence_id=sid, frames=n, targets=gt, predictions={})
                       for sid, n, gt in zip(raw["sequence_ids"], frames, targets, strict=True)]
            for name, view in views.items():
                logits = view(*args, **kw)
                require(torch.isfinite(logits).all().item(), f"Nonfinite {name} logits")
                for track, policy in zip(TRACKS, (original, frozen["policies"][name]), strict=True):
                    decoded = decode_batch(logits, None, batch["transition_mask"],
                                           threshold=policy["threshold"], min_distance=policy["min_distance"])
                    for record, events in zip(records, decoded, strict=True):
                        record["predictions"][f"{track}/{name}"] = [
                            {"transition": e.transition, "score": e.score} for e in events]
            for record in records:
                sid, n, target = record["sequence_id"], record["frames"], record["targets"]
                expected = refs[sid]
                require(list(target) == expected["targets"], f"Historical references differ for {sid}")
                rows = []
                for track in TRACKS:
                    for name in VARIANTS:
                        events = [e["transition"] for e in record["predictions"][f"{track}/{name}"]]
                        rows.append(event_counts(events, target, n))
                        if track == TRACKS[0] and name == "aligned":
                            parity["sequences_with_different_positions"] += (
                                sorted(events) != sorted(e["transition"] for e in expected["predictions"]))
                keys.append(sid)
                values.append(rows)
                file.write(json.dumps(record, allow_nan=False) + "\n")
    require(set(keys) == refs.keys() and len(keys) == len(refs), "Unexpected test-sequence membership")
    values = np.asarray(values, dtype=np.int64)
    parity["aligned_counts"] = values[:, 0, :3].sum(axis=0).tolist()
    parity["historical_exact"] = (parity["sequences_with_different_positions"] == 0
                                 and parity["aligned_counts"] == parity["locked_counts"])
    order = np.argsort(keys)
    np.savez_compressed(output / "sequence_counts.npz", ids=np.asarray(keys)[order], counts=values[order])
    write_json(output / "result.json", {**meta, "scope": "iid_test", "parity": parity,
                                        "calibration_sha256": sha256_file(cal_path),
                                        "historical_sha256": historical_hashes,
                                        "predictions_sha256": sha256_file(output / "predictions.jsonl"),
                                        "sequence_counts_sha256": sha256_file(output / "sequence_counts.npz")})
    print(f"Seed {meta['seed']}: historical parity {parity}")


def summarize(results, output, reps, seed):
    views = []
    ids = None
    for s in SEEDS:
        directory = results / f"seed{s}"
        path = directory / "sequence_counts.npz"
        result = load_json(directory / "result.json")
        require(result["seed"] == s and result["scope"] == "iid_test"
                and result["variants"] == variant_spec()
                and result["sequence_counts_sha256"] == sha256_file(path), f"Invalid results for seed {s}")
        require(result["parity"]["historical_exact"],
                f"Aligned predictions for seed {s} differ from historical run; investigate before reporting")
        with np.load(path, allow_pickle=False) as data:
            require(data["counts"].shape == (6000, len(TRACKS)*len(VARIANTS), 9), f"Invalid counts for seed {s}")
            require(ids is None or np.array_equal(ids, data["ids"]), f"Test IDs differ for seed {s}")
            ids = data["ids"]
            views.append(data["counts"])
    matrix = np.stack(views, axis=1)
    require(np.all(matrix[..., 6:] == matrix[:, :1, :1, 6:]), "Edge-bin membership differs")
    point = metrics(matrix.sum(axis=0)).mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, *point.shape))
    flat = matrix.reshape(len(matrix), -1).astype(float)
    for i in range(0, reps, 128):
        n = min(128, reps - i)
        draws_i = rng.integers(0, len(matrix), size=(n, len(matrix)), dtype=np.int32)
        weights = np.array([np.bincount(row, minlength=len(matrix)) for row in draws_i], dtype=float)
        draws[i:i+n] = metrics((weights @ flat).reshape(n, *matrix.shape[1:])).mean(axis=1)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "intervals.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("track", "variant", "metric", "estimate", "low_95", "high_95",
                         "delta_vs_aligned", "delta_low_95", "delta_high_95"))
        for t, track in enumerate(TRACKS):
            base = t * len(VARIANTS)
            for v, variant in enumerate(VARIANTS, base):
                for m, name in enumerate(METRICS):
                    writer.writerow((track, variant, name, point[v, m], *np.quantile(draws[:, v, m], [.025, .975]),
                                     point[v, m] - point[base, m],
                                     *np.quantile(draws[:, v, m] - draws[:, base, m], [.025, .975])))
    np.savez_compressed(output / "bootstrap_replicates.npz", scores=draws)
    write_json(output / "summary.json", {"resamples": reps, "rng_seed": seed, "seeds": SEEDS,
                                         "tracks": TRACKS, "variants": list(VARIANTS), "metrics": METRICS,
                                         "reference_counts_by_original_edge_bin": matrix[:, 0, 0, 6:].sum(axis=0).tolist()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "calibrate", "profile", "test", "summarize"))
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-sha256")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=OUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--rng-seed", type=int, default=20261207)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    if args.phase == "summarize":
        if args.resamples < 2 or args.rng_seed < 0:
            parser.error("Invalid number of draws or RNG seed")
        output = args.output_dir or args.results_dir / "summary"
        if output.exists():
            parser.error("Choose a fresh summary directory")
        return summarize(args.results_dir, output, args.resamples, args.rng_seed)
    if args.data_root is None:
        parser.error("--data-root is required")
    data = args.data_root.resolve()
    device = torch.device(args.device)
    output = (args.output_dir or OUT / args.phase / f"seed{args.seed}").resolve()
    if args.phase == "profile" and (device.type != "cuda" or not torch.cuda.is_available()):
        parser.error("Profiling requires a CUDA device; CPU checks are not comparable")
    if args.phase == "test":
        if not (args.allow_test and device.type == "cuda" and args.calibration and args.calibration_sha256):
            parser.error("Test requires CUDA, --allow-test, --calibration and its saved --calibration-sha256")
        if sha256_file(args.calibration) != args.calibration_sha256.lower():
            parser.error("Calibration SHA-256 mismatch")
    if args.phase != "verify" and (output.exists() or output == data or data in output.parents):
        parser.error("Choose a fresh output directory outside the data root")
    lock, job, ids, config, model, meta, original = start(repo, data, args.seed, device)
    if args.phase == "verify":
        verify(data, ids, config, model, device)
    elif args.phase == "calibrate":
        policies = calibrate(data, ids, config, model, device)
        output.mkdir(parents=True, exist_ok=False)
        path = output / "calibration.json"
        write_json(path, {**meta, "original": original, "policies": policies,
                          "validation_sequences": len(ids), "val_split_sha256": sha256_file(data / "val.txt")})
        print(f"{sha256_file(path)}  {path}")
    elif args.phase == "profile":
        results = profile(data, config, model, device)
        output.mkdir(parents=True, exist_ok=False)
        path = output / "profile.json"
        write_json(path, {**meta, **results})
        print(path)
    else:
        require(sha256_file(data / "val.txt") == load_json(args.calibration)["val_split_sha256"],
                "Validation split differs from calibration")
        verify_test_split(data, lock["test_split"])
        evaluate_test(repo, data, config, model, device, job, meta, original, args.calibration, output)


if __name__ == "__main__":
    main()
