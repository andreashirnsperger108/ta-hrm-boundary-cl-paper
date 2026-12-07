"""Join the frozen-backbone test and latency summaries across the three seeds."""

import argparse
import csv
import json
import statistics
from pathlib import Path


SEEDS = (42, 123, 456)
REGIMES = ("iid", "cl")
POLICIES = ("fixed_1", "fixed_2", "fixed_3", "act_q", "act_e", "confidence", "oracle")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("outputs/paper/early_exit"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    profile_inputs = set()
    for regime in REGIMES:
        work = []
        for seed in SEEDS:
            path = args.run_root / regime / f"seed{seed}"
            test, profile = (load(path / phase / f"{phase}.json") for phase in ("test", "profile"))
            if (test["inputs"], test["calibration_sha256"]) != (profile["inputs"], profile["calibration_sha256"]):
                raise ValueError(f"{path}: test and profile have different frozen inputs or policies")
            if test["inputs"]["regime"] != regime or test["inputs"]["seed"] != seed:
                raise ValueError(f"{path}: incorrect regime or seed")
            profile_inputs.add((profile["input_tensor_sha256"], profile["device"], profile["frames"],
                                profile["batch_size"], profile["iterations"], profile["warmup"]))
            work.append((test, profile))
        for name in POLICIES:
            quality = [t["policies"][name]["f1_at_5"] for t, _ in work]
            depth = [t["policies"][name]["mean_cycles"] for t, _ in work]
            latency = [p["policies"][name]["mean_ms"] for _, p in work] if name != "oracle" else []
            rows.append((regime, name, len(quality), statistics.mean(quality), statistics.stdev(quality),
                         statistics.mean(depth), statistics.stdev(depth),
                         statistics.mean(latency) if latency else "",
                         statistics.stdev(latency) if latency else ""))
    if len(profile_inputs) != 1:
        raise ValueError("Profiles do not share the same validation batch and measurement setting")
    output = args.output or args.run_root / "summary.csv"
    if args.run_root.resolve() not in output.resolve().parents:
        parser.error("Write the summary below --run-root")
    with output.open("x", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(("regime", "policy", "seeds", "f1_at_5_mean", "f1_at_5_seed_sd", "cycles_mean",
                    "cycles_seed_sd", "latency_batch_ms_mean", "latency_batch_ms_seed_sd"))
        w.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
