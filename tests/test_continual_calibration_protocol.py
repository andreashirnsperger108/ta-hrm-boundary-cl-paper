import unittest
from pathlib import Path

from ta_hrm.evaluation.continual_calibration import (
    validate_calibration_protocol,
    verify_calibration_inputs,
)
from ta_hrm.utils.config import load_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    PROJECT_ROOT / "configs" / "evaluation" / "cl_validation_calibration_v1.yaml"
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

    def test_all_local_calibration_inputs_match_locked_hashes(self):
        verify_calibration_inputs(PROJECT_ROOT, load_yaml(PROTOCOL_PATH))


if __name__ == "__main__":
    unittest.main()
