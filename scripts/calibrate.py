from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.data.compmo import build_dataloader
from ta_hrm.evaluation.calibration import cache_validation_outputs, calibrate_decoder
from ta_hrm.evaluation.metrics import EventMetricAccumulator, decode_batch
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import load_checkpoint, write_json
from ta_hrm.training.engine import move_batch
from ta_hrm.training.losses import act_oracle_depths, loss_config_from_dict
from ta_hrm.utils.config import load_yaml, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate boundary threshold and NMS distance on validation only."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[value / 100 for value in range(20, 91, 5)],
    )
    parser.add_argument(
        "--min-distances",
        type=int,
        nargs="+",
        default=[5, 10, 15, 20, 30],
    )
    parser.add_argument(
        "--act-halt-thresholds",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Validation-only sweep of ACT halt probabilities. The model is run once "
            "at full depth; halt policies and decoder settings are evaluated offline."
        ),
    )
    parser.add_argument(
        "--max-f1-drop",
        type=float,
        default=0.01,
        help="Maximum absolute F1 drop used for the low-compute recommendation.",
    )
    return parser.parse_args()


@torch.inference_mode()
def cache_act_full_depth(model, loader, device, loss_config) -> list[dict]:
    """Cache all ACT depths once while keeping the model in evaluation mode."""

    model.eval()
    cached = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        output = model(
            batch["motion"],
            batch["frame_mask"],
            transition_mask=batch["transition_mask"],
            force_full_depth=True,
        )
        segments = output["depth_outputs"]
        oracle_depths = act_oracle_depths(segments, batch, loss_config) + 1
        cached.append(
            {
                "boundary_logits_by_depth": torch.stack(
                    [segment["boundary_logits"] for segment in segments], dim=1
                ).cpu(),
                "q_logits_by_depth": torch.stack(
                    [segment["q_logits"] for segment in segments], dim=1
                ).cpu(),
                "transition_mask": batch["transition_mask"].cpu(),
                "boundary_hard": batch["boundary_hard"].cpu(),
                "oracle_depths": oracle_depths.cpu(),
            }
        )
    return cached


def select_act_policy(
    full_cache: list[dict],
    *,
    halt_threshold: float,
    minimum_depth: int,
) -> list[dict]:
    """Select the first eligible depth whose Q-head halt probability exceeds a threshold."""

    selected_cache = []
    for batch in full_cache:
        q_probabilities = torch.softmax(batch["q_logits_by_depth"].float(), dim=-1)[
            ..., 0
        ]
        batch_size, maximum_depth = q_probabilities.shape
        selected_depths = torch.full(
            (batch_size,), maximum_depth, dtype=torch.long
        )
        undecided = torch.ones(batch_size, dtype=torch.bool)
        for index in range(minimum_depth - 1, maximum_depth - 1):
            halt = undecided & (q_probabilities[:, index] > halt_threshold)
            selected_depths[halt] = index + 1
            undecided &= ~halt
        row_indices = torch.arange(batch_size)
        selected_logits = batch["boundary_logits_by_depth"][
            row_indices, selected_depths - 1
        ]
        selected_cache.append(
            {
                "logits": selected_logits,
                "offsets": None,
                "transition_mask": batch["transition_mask"],
                "boundary_hard": batch["boundary_hard"],
                "selected_depths": selected_depths,
                "oracle_depths": batch["oracle_depths"],
            }
        )
    return selected_cache


def act_policy_statistics(
    cached: list[dict],
    *,
    threshold: float,
    min_distance: int,
    tolerance: int,
) -> dict:
    """Summarize compute, oracle agreement, and event metrics per chosen depth."""

    all_depths = torch.cat([batch["selected_depths"] for batch in cached])
    all_oracles = torch.cat([batch["oracle_depths"] for batch in cached])
    statistics = {
        "act_mean_high_cycles": float(all_depths.float().mean()),
        "act_oracle_agreement": float((all_depths == all_oracles).float().mean()),
    }
    for depth in range(1, int(all_depths.max()) + 1):
        statistics[f"act_fraction_{depth}_cycles"] = float(
            (all_depths == depth).float().mean()
        )

    accumulators: dict[int, EventMetricAccumulator] = {}
    for batch in cached:
        decoded = decode_batch(
            batch["logits"],
            None,
            batch["transition_mask"],
            threshold=threshold,
            min_distance=min_distance,
        )
        for row, predictions in enumerate(decoded):
            depth = int(batch["selected_depths"][row])
            accumulator = accumulators.setdefault(
                depth, EventMetricAccumulator((tolerance,))
            )
            targets = torch.nonzero(
                batch["boundary_hard"][row].bool()
                & batch["transition_mask"][row],
                as_tuple=False,
            ).flatten().float().tolist()
            accumulator.update(predictions, targets)
    statistics["metrics_by_selected_depth"] = {
        str(depth): accumulator.compute()
        for depth, accumulator in sorted(accumulators.items())
    }
    return statistics


def pareto_frontier(rows: list[dict], tolerance: int) -> list[dict]:
    """Return policies not dominated jointly in F1 and mean high cycles."""

    key = f"f1@{tolerance}"
    frontier = []
    for candidate in rows:
        dominated = any(
            other["act_mean_high_cycles"] <= candidate["act_mean_high_cycles"]
            and other[key] >= candidate[key]
            and (
                other["act_mean_high_cycles"] < candidate["act_mean_high_cycles"]
                or other[key] > candidate[key]
            )
            for other in rows
        )
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=lambda row: row["act_mean_high_cycles"])


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    seed_everything(int(config["seed"]))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = config["data"]
    training = config["training"]
    tolerance = int(training["checkpoint_tolerance_frames"])
    val_loader = build_dataloader(
        args.data_root,
        "val",
        batch_size=training.get("val_batch_size", 1),
        max_samples=data.get("max_val_samples"),
        crop_frames=None,
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=data["num_workers"],
        pin_memory=data.get("pin_memory", False),
        seed=int(config["seed"]),
    )
    model = build_model(config["model"]).to(device)
    checkpoint = load_checkpoint(args.checkpoint, model, device=device)
    output_dir = args.output_dir or args.checkpoint.resolve().parent.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.act_halt_thresholds is not None:
        if config["model"].get("name") != "ta_hrm_act":
            raise ValueError("--act-halt-thresholds requires model.name='ta_hrm_act'.")
        if args.max_f1_drop < 0:
            raise ValueError("--max-f1-drop must be non-negative.")
        if any(not 0.0 < value < 1.0 for value in args.act_halt_thresholds):
            raise ValueError("ACT halt thresholds must be in (0, 1).")

        loss_config = loss_config_from_dict(config["loss"])
        full_cache = cache_act_full_depth(model, val_loader, device, loss_config)
        minimum_depth = int(config["model"].get("act_min_high_cycles", 1))
        rows = []
        decoder_sweeps = {}
        for halt_threshold in args.act_halt_thresholds:
            selected = select_act_policy(
                full_cache,
                halt_threshold=halt_threshold,
                minimum_depth=minimum_depth,
            )
            best, decoder_sweep = calibrate_decoder(
                selected,
                thresholds=tuple(args.thresholds),
                min_distances=tuple(args.min_distances),
                tolerance=tolerance,
            )
            statistics = act_policy_statistics(
                selected,
                threshold=float(best["threshold"]),
                min_distance=int(best["min_distance"]),
                tolerance=tolerance,
            )
            row = {
                "act_halt_threshold": halt_threshold,
                **best,
                **statistics,
            }
            rows.append(row)
            decoder_sweeps[str(halt_threshold)] = decoder_sweep
            print(
                f"halt_threshold={halt_threshold:.4f} "
                f"f1@{tolerance}={row[f'f1@{tolerance}']:.5f} "
                f"mean_cycles={row['act_mean_high_cycles']:.4f} "
                f"oracle_agreement={row['act_oracle_agreement']:.4f}",
                flush=True,
            )

        quality_key = f"f1@{tolerance}"
        best_quality = max(rows, key=lambda row: row[quality_key])
        quality_floor = best_quality[quality_key] - args.max_f1_drop
        eligible = [row for row in rows if row[quality_key] >= quality_floor]
        recommended = min(
            eligible,
            key=lambda row: (row["act_mean_high_cycles"], -row[quality_key]),
        )
        summary = {
            "checkpoint_epoch": checkpoint["epoch"],
            "validation_sequences": len(val_loader.dataset),
            "max_f1_drop": args.max_f1_drop,
            "best_quality": best_quality,
            "recommended_within_f1_drop": recommended,
            "pareto_frontier": pareto_frontier(rows, tolerance),
            "all_policies": rows,
        }
        write_json(output_dir / "act_halt_sweep.json", summary)
        write_json(output_dir / "act_halt_decoder_sweeps.json", decoder_sweeps)
        print(f"best_quality={best_quality}")
        print(f"recommended_within_f1_drop={recommended}")
        print(f"output={output_dir}")
        return

    use_offsets = False
    cached = cache_validation_outputs(
        model,
        val_loader,
        device,
        use_offsets=use_offsets,
    )
    best, sweep = calibrate_decoder(
        cached,
        thresholds=tuple(args.thresholds),
        min_distances=tuple(args.min_distances),
        tolerance=tolerance,
    )
    write_json(output_dir / "decoder_sweep.json", sweep)
    write_json(output_dir / "decoder_calibration.json", best)
    print(
        f"checkpoint_epoch={checkpoint['epoch']} validation_sequences={len(val_loader.dataset)}"
    )
    print(f"decoder_calibration={best}")
    print(f"output={output_dir}")


if __name__ == "__main__":
    main()
