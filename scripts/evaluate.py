from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.data.compmo import build_dataloader
from ta_hrm.models.factory import build_model
from ta_hrm.training.checkpoints import load_checkpoint
from ta_hrm.training.engine import evaluate
from ta_hrm.training.losses import loss_config_from_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a frozen TA-HRM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Validation calibration JSON; defaults to the checkpoint run directory.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-distance", type=int, default=None)
    parser.add_argument(
        "--tolerances",
        type=int,
        nargs="+",
        default=None,
        help="Frame tolerances to report; overrides the checkpoint configuration.",
    )
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to open test.txt without explicit --allow-test.")
    tolerances = tuple(args.tolerances or ())
    invalid_tolerances = any(value < 0 for value in tolerances)
    duplicate_tolerances = len(set(tolerances)) != len(tolerances)
    if tolerances and (invalid_tolerances or duplicate_tolerances):
        raise ValueError("--tolerances must contain unique non-negative integers.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = raw["config"]
    model = build_model(config["model"]).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    data = config["data"]
    training = config["training"]
    decoder = dict(config["decoder"])
    if not tolerances:
        tolerances = tuple(decoder["tolerances_frames"])
    calibration_path = args.calibration
    if calibration_path is None:
        candidate = args.checkpoint.resolve().parent.parent / "decoder_calibration.json"
        calibration_path = candidate if candidate.is_file() else None
    if calibration_path is not None:
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        calibration = calibration.get("recommended_within_f1_drop", calibration)
        decoder["threshold"] = float(calibration.get("threshold", decoder["threshold"]))
        decoder["min_distance_frames"] = int(
            calibration.get("min_distance", decoder["min_distance_frames"])
        )
        if "act_halt_threshold" in calibration:
            if not hasattr(model, "act_halt_threshold"):
                raise ValueError("ACT halt calibration was supplied for a non-ACT model.")
            model.act_halt_threshold = float(calibration["act_halt_threshold"])
    loader = build_dataloader(
        args.data_root,
        args.split,
        batch_size=training["batch_size"],
        max_samples=(
            data.get("max_val_samples") if args.split == "val" else data.get("max_test_samples")
        ),
        crop_frames=None,
        heatmap_sigma=data["heatmap_sigma_frames"],
        num_workers=data["num_workers"],
        seed=config["seed"],
    )
    metrics = evaluate(
        model,
        loader,
        device,
        loss_config_from_dict(config["loss"]),
        threshold=args.threshold if args.threshold is not None else decoder["threshold"],
        min_distance=(
            args.min_distance if args.min_distance is not None else decoder["min_distance_frames"]
        ),
        tolerances=tolerances,
    )
    result = {
        "split": args.split,
        "checkpoint": str(args.checkpoint.resolve()),
        "calibration": None if calibration_path is None else str(calibration_path.resolve()),
        "threshold": args.threshold if args.threshold is not None else decoder["threshold"],
        "min_distance": (
            args.min_distance
            if args.min_distance is not None
            else decoder["min_distance_frames"]
        ),
        "tolerances_frames": list(tolerances),
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
