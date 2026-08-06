import unittest

from ta_hrm.continual.metrics import continual_summary


class ContinualMetricTests(unittest.TestCase):
    def test_continual_summary_uses_complete_performance_matrix(self) -> None:
        tasks = ["a", "b"]
        matrix = [
            {"stage": 0, "eval_task": "a", "f1@5": 0.10},
            {"stage": 0, "eval_task": "b", "f1@5": 0.20},
            {"stage": 1, "eval_task": "a", "f1@5": 0.70},
            {"stage": 1, "eval_task": "b", "f1@5": 0.30},
            {"stage": 2, "eval_task": "a", "f1@5": 0.60},
            {"stage": 2, "eval_task": "b", "f1@5": 0.80},
        ]
        summary = continual_summary(matrix, tasks, tolerance=5)
        self.assertAlmostEqual(summary["final_average_f1"], 0.70)
        self.assertAlmostEqual(summary["average_forgetting_f1"], 0.10)
        self.assertAlmostEqual(summary["backward_transfer_f1"], -0.10)
        self.assertAlmostEqual(summary["forward_transfer_f1"], 0.10)
