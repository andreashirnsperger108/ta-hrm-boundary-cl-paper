import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "profile_continual_compute_locked.py"
SPEC = importlib.util.spec_from_file_location("profile_continual_compute_locked", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


@unittest.skipUnless(yaml is not None, "PyYAML is required by the project environment")
class ContinualComputeProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol_path = ROOT / "configs" / "evaluation" / "cl_compute_locked_v1.yaml"
        self.protocol = yaml.safe_load(self.protocol_path.read_text(encoding="utf-8"))
        self.policy_path = ROOT / self.protocol["source_policy_lock"]["path"]
        self.policy = yaml.safe_load(self.policy_path.read_text(encoding="utf-8"))
        self.jobs = MODULE.build_jobs(self.policy)

    def test_lock_hash_and_exact_job_set(self):
        digest = hashlib.sha256(self.policy_path.read_bytes()).hexdigest()
        self.assertEqual(digest, self.protocol["source_policy_lock"]["sha256"])
        MODULE.validate_protocol(self.protocol, self.policy_path, self.jobs)
        self.assertEqual(len(self.jobs), 12)
        self.assertEqual(len({job.model_id for job in self.jobs}), 9)
        self.assertEqual({job.seed for job in self.jobs}, {42, 123, 456})

    def test_act_halt_thresholds_come_from_validation_lock(self):
        observed = {
            (job.seed, job.policy_name): job.act_halt_threshold
            for job in self.jobs
            if job.family == "ta_hrm_act"
        }
        self.assertEqual(
            observed,
            {
                (42, "best_quality"): 0.70,
                (42, "compute_efficient"): 0.05,
                (123, "best_quality"): 0.05,
                (123, "compute_efficient"): 0.05,
                (456, "best_quality"): 0.80,
                (456, "compute_efficient"): 0.05,
            },
        )

    def test_every_job_uses_final_stage_checkpoint(self):
        self.assertTrue(
            all(job.checkpoint.name == "after_04_sports_gesture_exercise.pt" for job in self.jobs)
        )
        self.assertEqual(len({job.output_name for job in self.jobs}), 12)


if __name__ == "__main__":
    unittest.main()
