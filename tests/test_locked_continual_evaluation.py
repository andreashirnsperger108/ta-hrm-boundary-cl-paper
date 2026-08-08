import unittest

import torch

from scripts.evaluate_continual_locked import (
    aggregate_summaries,
    verify_stage_zero,
)
from ta_hrm.evaluation.calibration import score_cached_decoder_tolerances


class LockedContinualEvaluationTests(unittest.TestCase):
    def test_stage_zero_verification_matches_working_decoder(self):
        cached = [
            {
                "logits": torch.tensor([[8.0, -8.0, -8.0]]),
                "offsets": None,
                "transition_mask": torch.tensor([[True, True, True]]),
                "boundary_hard": torch.tensor([[1.0, 0.0, 0.0]]),
            }
        ]
        metrics = score_cached_decoder_tolerances(
            cached,
            threshold=0.45,
            min_distance=30,
            tolerances=(5,),
        )
        original = [
            {
                "stage": 0,
                "policy": "validation_selected",
                "eval_task": "task_a",
                "f1@5": metrics["f1@5"],
            }
        ]

        result = verify_stage_zero(
            family="ta_hrm",
            task_caches={"task_a": cached},
            original_matrix=original,
            tasks=["task_a"],
            tolerance=5,
            minimum_act_depth=None,
        )

        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["maximum_absolute_f1_difference"], 0.0)

    def test_stage_zero_verification_rejects_changed_initialization(self):
        cached = [
            {
                "logits": torch.tensor([[8.0, -8.0, -8.0]]),
                "offsets": None,
                "transition_mask": torch.tensor([[True, True, True]]),
                "boundary_hard": torch.tensor([[1.0, 0.0, 0.0]]),
            }
        ]
        original = [
            {
                "stage": 0,
                "policy": "validation_selected",
                "eval_task": "task_a",
                "f1@5": 0.0,
            }
        ]

        with self.assertRaisesRegex(ValueError, "Stage-0 reconstruction mismatch"):
            verify_stage_zero(
                family="ta_hrm",
                task_caches={"task_a": cached},
                original_matrix=original,
                tasks=["task_a"],
                tolerance=5,
                minimum_act_depth=None,
            )

    def test_aggregation_uses_sample_standard_deviation(self):
        summaries = []
        for seed, value in zip((42, 123, 456), (0.9, 0.8, 0.7)):
            summaries.append(
                {
                    "family": "ta_hrm",
                    "seed": seed,
                    "policies": {
                        "validation_calibrated": {
                            "final_average_f1": value,
                            "average_forgetting_f1": value / 10,
                            "backward_transfer_f1": -value / 10,
                            "forward_transfer_f1": value / 2,
                            "final_stage_mean_high_cycles": None,
                        }
                    },
                }
            )

        aggregate = aggregate_summaries(summaries)
        result = aggregate["ta_hrm__validation_calibrated"]["final_average_f1"]

        self.assertAlmostEqual(result["mean"], 0.8)
        self.assertAlmostEqual(result["sample_standard_deviation"], 0.1)
        self.assertEqual(result["values_by_seed"], {"42": 0.9, "123": 0.8, "456": 0.7})


if __name__ == "__main__":
    unittest.main()
