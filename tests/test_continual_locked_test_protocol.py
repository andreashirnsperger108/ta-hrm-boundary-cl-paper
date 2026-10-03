import os
import unittest
from pathlib import Path

import torch

from scripts.evaluate_continual_test_locked import _act_selected_logits, aggregate_summaries
from ta_hrm.evaluation.continual_locked_test import (
    load_and_verify_source_locks,
    policies_match_validation_values,
    validate_cl_test_lock,
)
from ta_hrm.utils.config import load_yaml
from ta_hrm.evaluation.locked_test import verify_locked_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "configs" / "evaluation" / "cl_test_locked_v1.yaml"


class ContinualLockedTestProtocolTests(unittest.TestCase):
    def test_protocol_is_locked_before_test_and_uses_complete_trajectory(self):
        lock = load_yaml(LOCK_PATH)
        validate_cl_test_lock(lock)

        self.assertEqual(lock["matrix_application"]["apply_to_stages"], [0, 1, 2, 3, 4])
        self.assertFalse(lock["matrix_application"]["recalibrate_per_stage"])
        self.assertFalse(lock["matrix_application"]["recalibrate_per_task"])
        self.assertTrue(lock["reporting"]["test_access_requires_explicit_gate"])
        self.assertFalse(lock["reporting"]["revise_selection_after_test"])

    def test_test_task_rule_is_deterministic_full_eligible_and_balanced_by_metric(self):
        construction = load_yaml(LOCK_PATH)["test_task_construction"]

        self.assertEqual(construction["split"], "test")
        self.assertEqual(construction["allocation_seed"], 42)
        self.assertTrue(construction["use_all_eligible_sequences"])
        self.assertIsNone(construction["samples_per_task"])
        self.assertTrue(construction["sequence_disjoint_across_tasks"])
        self.assertEqual(construction["ambiguous_caption_policy"], "exclude")
        self.assertEqual(construction["task_weighting"], "equal_macro_average")

    def test_source_locks_cover_nine_models_and_twelve_policy_trajectories(self):
        # These source specifications are public and must be verifiable in a fresh checkout.
        lock = load_yaml(LOCK_PATH)
        source_paths = {
            name: verify_locked_file(PROJECT_ROOT, specification, name)
            for name, specification in lock["source_locks"].items()
        }
        calibration = load_yaml(source_paths["calibration_protocol"])
        policies = load_yaml(source_paths["validation_policy_lock"])
        self.assertEqual(len(calibration["models"]), 9)
        self.assertEqual(len(policies["models"]), 9)
        self.assertEqual(sum(len(model["policies"]) for model in policies["models"]), 12)
        self.assertEqual(
            sum(len(model["stage_checkpoints"]) for model in calibration["models"]), 36
        )
        final_checkpoints = {
            model["id"]: model["stage_checkpoints"][4] for model in calibration["models"]
        }
        self.assertEqual(
            final_checkpoints, {model["id"]: model["checkpoint"] for model in policies["models"]}
        )

    @unittest.skipUnless(
        os.environ.get("TA_HRM_LOCAL_ARTIFACT_TESTS") == "1",
        "Requires retained local artifacts; set TA_HRM_LOCAL_ARTIFACT_TESTS=1 to audit them",
    )
    def test_local_source_locks_match_all_retained_checkpoints(self):
        calibration, policies = load_and_verify_source_locks(
            PROJECT_ROOT, load_yaml(LOCK_PATH)
        )

        self.assertEqual(len(calibration["models"]), 9)
        self.assertEqual(len(policies["models"]), 9)
        self.assertEqual(
            sum(len(model["policies"]) for model in policies["models"]), 12
        )
        self.assertEqual(
            sum(len(model["stage_checkpoints"]) for model in calibration["models"]),
            36,
        )

    def test_policy_audit_rejects_any_test_time_change(self):
        policy = {
            "threshold": 0.40,
            "min_distance_frames": 30,
            "act_halt_threshold": 0.05,
        }
        row = dict(policy)

        self.assertTrue(policies_match_validation_values(policy, row))
        self.assertFalse(
            policies_match_validation_values(policy, {**row, "threshold": 0.45})
        )
        self.assertFalse(
            policies_match_validation_values(
                policy, {**row, "act_halt_threshold": 0.10}
            )
        )

    def test_online_act_selection_uses_locked_first_eligible_halt(self):
        output = {
            "depth_outputs": [
                {
                    "boundary_logits": torch.tensor([[1.0, 1.0]]),
                    "q_logits": torch.tensor([[0.0, 1.0]]),
                },
                {
                    "boundary_logits": torch.tensor([[2.0, 2.0]]),
                    "q_logits": torch.tensor([[2.0, 0.0]]),
                },
                {
                    "boundary_logits": torch.tensor([[3.0, 3.0]]),
                    "q_logits": torch.tensor([[4.0, 0.0]]),
                },
            ]
        }

        logits, depths = _act_selected_logits(
            output, {"act_halt_threshold": 0.70}, minimum_depth=1
        )

        self.assertEqual(depths.tolist(), [2])
        self.assertEqual(logits.tolist(), [[2.0, 2.0]])

    def test_final_test_aggregation_uses_sample_standard_deviation(self):
        summaries = []
        for seed, value in zip((42, 123, 456), (0.7, 0.8, 0.9)):
            summaries.append(
                {
                    "family": "ta_hrm",
                    "seed": seed,
                    "policies": {
                        "validation_calibrated": {
                            "final_average_f1": value,
                            "average_forgetting_f1": value / 10,
                            "backward_transfer_f1": value / 20,
                            "forward_transfer_f1": value / 2,
                            "final_stage_mean_high_cycles": None,
                        }
                    },
                }
            )

        result = aggregate_summaries(summaries)["ta_hrm__validation_calibrated"]

        self.assertAlmostEqual(result["final_average_f1"]["mean"], 0.8)
        self.assertAlmostEqual(
            result["final_average_f1"]["sample_standard_deviation"], 0.1
        )


if __name__ == "__main__":
    unittest.main()
