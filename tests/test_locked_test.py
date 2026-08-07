import json
import tempfile
import unittest
from pathlib import Path

from ta_hrm.evaluation.locked_test import (
    aggregate_results,
    selected_calibration,
    sha256_file,
    validate_locked_protocol,
    verify_calibration,
    verify_test_split,
)


class LockedTestProtocolTests(unittest.TestCase):
    def _lock(self):
        return {
            "schema_version": 1,
            "protocol_id": "test",
            "test_split": {},
            "evaluation": {
                "tolerances_frames": [0, 5],
                "expected_jobs": {"primary": 1, "secondary": 1},
                "expected_seeds": [42],
                "expected_primary_families": ["act"],
            },
            "models": [
                {
                    "id": "act_seed42",
                    "family": "act",
                    "expected_model_name": "ta_hrm_act",
                    "seed": 42,
                    "checkpoint": {},
                    "calibration": {},
                    "policies": [
                        {
                            "name": "quality",
                            "role": "primary",
                            "selector": "best_quality",
                            "threshold": 0.55,
                            "min_distance": 20,
                        },
                        {
                            "name": "compute",
                            "role": "secondary",
                            "selector": "recommended_within_f1_drop",
                            "threshold": 0.60,
                            "min_distance": 20,
                        },
                    ],
                }
            ],
        }

    def test_protocol_flattens_primary_and_secondary_jobs(self):
        jobs = validate_locked_protocol(self._lock())
        self.assertEqual([job["job_id"] for job in jobs], [
            "act_seed42__quality",
            "act_seed42__compute",
        ])

    def test_protocol_rejects_duplicate_tolerances(self):
        lock = self._lock()
        lock["evaluation"]["tolerances_frames"] = [5, 5]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_locked_protocol(lock)

    def test_calibration_selector_is_explicit(self):
        calibration = {"best_quality": {"threshold": 0.5, "min_distance": 20}}
        self.assertEqual(selected_calibration(calibration, "best_quality")["threshold"], 0.5)
        with self.assertRaisesRegex(ValueError, "not found"):
            selected_calibration(calibration, "recommended_within_f1_drop")

    def test_split_and_calibration_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data = root / "data"
            data.mkdir()
            split = data / "test.txt"
            split.write_text("1\n2\n", encoding="utf-8")
            verify_test_split(
                data,
                {
                    "file": "test.txt",
                    "expected_sequences": 2,
                    "sha256": sha256_file(split),
                },
            )

            calibration_path = root / "calibration.json"
            calibration_path.write_text(
                json.dumps({"threshold": 0.55, "min_distance": 20}),
                encoding="utf-8",
            )
            model = {
                "id": "fixed_seed42",
                "calibration": {
                    "path": "calibration.json",
                    "sha256": sha256_file(calibration_path),
                },
            }
            policy = {
                "selector": "root",
                "threshold": 0.55,
                "min_distance": 20,
            }
            verify_calibration(root, model, policy)
            policy["threshold"] = 0.60
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_calibration(root, model, policy)

    def test_aggregation_uses_sample_standard_deviation(self):
        rows = [
            {
                "family": "fixed",
                "policy": "quality",
                "role": "primary",
                "seed": 42,
                "metrics": {
                    "f1@5": 0.8,
                    "tp@5": 8,
                    "fraction_1_cycles": 0.75,
                    "fraction_2_cycles": 0.25,
                },
                "timing": {"sequences_per_second": 10.0},
            },
            {
                "family": "fixed",
                "policy": "quality",
                "role": "primary",
                "seed": 123,
                "metrics": {
                    "f1@5": 1.0,
                    "tp@5": 10,
                    "fraction_1_cycles": 1.0,
                },
                "timing": {"sequences_per_second": 14.0},
            },
        ]
        aggregate = aggregate_results(rows)["fixed__quality"]
        self.assertAlmostEqual(aggregate["metrics"]["f1@5"]["mean"], 0.9)
        self.assertAlmostEqual(
            aggregate["metrics"]["f1@5"]["sample_std"],
            0.14142135623730948,
        )
        self.assertEqual(
            aggregate["metrics"]["timing_sequences_per_second"]["mean"],
            12.0,
        )
        self.assertEqual(
            aggregate["metrics"]["fraction_2_cycles"]["mean"],
            0.125,
        )


if __name__ == "__main__":
    unittest.main()
