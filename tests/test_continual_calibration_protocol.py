import os
import unittest
from pathlib import Path

from ta_hrm.evaluation.continual_calibration import (
    macro_decoder_candidate,
    select_act_operating_points,
    select_macro_decoder,
    validate_calibration_protocol,
    validate_policy_lock,
    verify_calibration_inputs,
    verify_policy_lock_inputs,
)
from ta_hrm.utils.config import load_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    PROJECT_ROOT / "configs" / "evaluation" / "cl_validation_calibration_v1.yaml"
)
POLICY_LOCK_PATH = (
    PROJECT_ROOT
    / "configs"
    / "evaluation"
    / "cl_validation_policies_locked_v1.yaml"
)


class ContinualCalibrationProtocolTests(unittest.TestCase):
    def test_locked_protocol_has_one_policy_per_model_seed_and_complete_stages(self):
        protocol = load_yaml(PROTOCOL_PATH)
        models = validate_calibration_protocol(protocol)

        self.assertEqual(len(models), 9)
        self.assertFalse(protocol["matrix_application"]["recalibrate_per_stage"])
        self.assertFalse(protocol["matrix_application"]["recalibrate_per_task"])
        self.assertEqual(
            protocol["matrix_application"]["apply_to_stages"],
            [0, 1, 2, 3, 4],
        )

    @unittest.skipUnless(
        os.environ.get("TA_HRM_LOCAL_ARTIFACT_TESTS") == "1",
        "Requires retained local artifacts; set TA_HRM_LOCAL_ARTIFACT_TESTS=1 to audit them",
    )
    def test_all_local_calibration_inputs_match_locked_hashes(self):
        verify_calibration_inputs(PROJECT_ROOT, load_yaml(PROTOCOL_PATH))

    def test_macro_decoder_selection_weights_tasks_equally_and_applies_ties(self):
        weak_and_strong = macro_decoder_candidate(
            {
                "small": {
                    "f1@5": 0.2,
                    "precision@5": 0.3,
                    "mean_boundary_count_error": 2.0,
                },
                "large": {
                    "f1@5": 0.8,
                    "precision@5": 0.7,
                    "mean_boundary_count_error": 0.0,
                },
            },
            threshold=0.45,
            min_distance=30,
            tolerance=5,
        )
        better_precision = {
            **weak_and_strong,
            "threshold": 0.50,
            "macro_precision@5": 0.51,
        }
        lower_count_error = {
            **better_precision,
            "threshold": 0.55,
            "macro_mean_boundary_count_error": 0.9,
        }

        self.assertAlmostEqual(weak_and_strong["macro_f1@5"], 0.5)
        self.assertAlmostEqual(weak_and_strong["macro_precision@5"], 0.5)
        self.assertEqual(
            select_macro_decoder(
                [weak_and_strong, better_precision, lower_count_error], 5
            )["threshold"],
            0.55,
        )

    def test_act_selection_matches_iid_quality_drop_rule(self):
        rows = [
            {"name": "deep", "macro_f1@5": 0.96, "act_mean_high_cycles": 3.0},
            {"name": "middle", "macro_f1@5": 0.955, "act_mean_high_cycles": 2.0},
            {"name": "shallow", "macro_f1@5": 0.950, "act_mean_high_cycles": 1.0},
            {"name": "too_weak", "macro_f1@5": 0.949, "act_mean_high_cycles": 0.5},
        ]

        quality, compute = select_act_operating_points(
            rows,
            tolerance=5,
            max_absolute_f1_drop=0.01,
        )

        self.assertEqual(quality["name"], "deep")
        self.assertEqual(compute["name"], "shallow")

    def test_locked_validation_policies_cover_every_model_seed_and_trajectory(self):
        lock = load_yaml(POLICY_LOCK_PATH)
        models = validate_policy_lock(lock)

        self.assertEqual(len(models), 9)
        self.assertEqual(lock["matrix_application"]["apply_to_stages"], [0, 1, 2, 3, 4])
        self.assertFalse(lock["matrix_application"]["recalibrate_per_stage"])
        self.assertFalse(lock["matrix_application"]["recalibrate_per_task"])
        self.assertFalse(lock["reporting"]["test_access_allowed"])

    @unittest.skipUnless(
        os.environ.get("TA_HRM_LOCAL_ARTIFACT_TESTS") == "1",
        "Requires retained local artifacts; set TA_HRM_LOCAL_ARTIFACT_TESTS=1 to audit them",
    )
    def test_locked_validation_policies_match_all_calibration_artifacts(self):
        verify_policy_lock_inputs(PROJECT_ROOT, load_yaml(POLICY_LOCK_PATH))


if __name__ == "__main__":
    unittest.main()
