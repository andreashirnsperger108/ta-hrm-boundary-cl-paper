import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_compute.py"
SPEC = importlib.util.spec_from_file_location("aggregate_compute", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AggregateComputeTests(unittest.TestCase):
    def make_profile(self, model, policy, seed, latency, throughput, flops, cycles):
        return {
            "source_file": f"{model}_{policy}_{seed}.json",
            "checkpoint_sha256": str(seed),
            "git_revision": "abc123",
            "model": model,
            "seed": seed,
            "policy_name": policy,
            "device": "cuda",
            "gpu_name": "GPU",
            "batch_size": 4,
            "frames": 512,
            "sequence_ids": ["a", "b", "c", "d"],
            "valid_frames": [512, 512, 500, 512],
            "parameters": 100,
            "latency_ms_mean": latency,
            "sequences_per_second": throughput,
            "peak_gpu_memory_bytes": 1024,
            "profiled_flops_per_batch": flops,
            "mean_high_cycles": cycles,
            "warmup_iterations": 50,
            "measured_iterations": 200,
        }

    def test_aggregates_groups_and_relative_compute(self):
        profiles = []
        definitions = (
            ("ta_hrm", "validation_selected", 10.0, 400.0, 30.0, 3.0),
            ("ta_hrm_act", "best_quality", 8.0, 500.0, 20.0, 2.0),
            ("ta_hrm_act", "compute_efficient", 5.0, 800.0, 10.0, 1.0),
            ("transition_transformer", "validation_selected", 4.0, 1000.0, 12.0, None),
        )
        for model, policy, latency, throughput, flops, cycles in definitions:
            for seed in (42, 123, 456):
                profiles.append(
                    self.make_profile(
                        model, policy, seed, latency, throughput, flops, cycles
                    )
                )

        aggregate = MODULE.aggregate_profiles(profiles)

        self.assertEqual(aggregate["source_profile_count"], 12)
        self.assertEqual(
            aggregate["groups"]["act_best_quality"]["seeds"], [42, 123, 456]
        )
        comparison = aggregate["comparisons"]["act_compute_efficient_vs_fixed_ta_hrm"]
        self.assertAlmostEqual(comparison["latency_reduction_percent"], 50.0)
        self.assertAlmostEqual(comparison["throughput_gain_percent"], 100.0)
        self.assertAlmostEqual(comparison["flops_reduction_percent"], 66.6666666667)
        self.assertAlmostEqual(comparison["high_cycles_reduction_percent"], 66.6666666667)

    def test_rejects_inconsistent_measurement_conditions(self):
        profiles = [
            self.make_profile("ta_hrm", "validation_selected", 42, 10, 400, 30, 3),
            self.make_profile("ta_hrm", "validation_selected", 123, 10, 400, 30, 3),
        ]
        profiles[1]["frames"] = 256
        with self.assertRaisesRegex(ValueError, "frames"):
            MODULE.validate_conditions(profiles)

    def test_accepts_cl_policy_names_and_enforces_input_digest(self):
        profiles = []
        definitions = (
            ("ta_hrm", "validation_calibrated", 10.0, 400.0, 30.0, 3.0),
            ("ta_hrm_act", "best_quality", 8.0, 500.0, 20.0, 2.0),
            ("ta_hrm_act", "compute_efficient", 5.0, 800.0, 10.0, 1.0),
            ("transition_transformer", "validation_calibrated", 4.0, 1000.0, 12.0, None),
        )
        for model, policy, latency, throughput, flops, cycles in definitions:
            for seed in (42, 123, 456):
                profile = self.make_profile(
                    model, policy, seed, latency, throughput, flops, cycles
                )
                profile["crop_starts"] = [10, 20, 30, 40]
                profile["input_batch_sha256"] = "same-input"
                profiles.append(profile)

        aggregate = MODULE.aggregate_profiles(profiles)
        self.assertEqual(aggregate["source_profile_count"], 12)
        self.assertEqual(
            aggregate["measurement_conditions"]["input_batch_sha256"], "same-input"
        )
        profiles[-1]["input_batch_sha256"] = "different-input"
        with self.assertRaisesRegex(ValueError, "input_batch_sha256"):
            MODULE.validate_conditions(profiles)


if __name__ == "__main__":
    unittest.main()
