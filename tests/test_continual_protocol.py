import importlib.util
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "train_continual.py"
SPEC = importlib.util.spec_from_file_location("train_continual", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ContinualProtocolTests(unittest.TestCase):
    def smoke_manifest(self, protocol):
        task_order = protocol["task_definition"]["task_order"]
        tasks = {}
        for task_index, task in enumerate(task_order):
            tasks[task] = {
                "train_instances": [
                    {
                        "sample_id": f"train_{task_index}_{index}",
                        "boundary_ordinal": 0,
                    }
                    for index in range(100)
                ],
                "val_instances": [
                    {
                        "sample_id": f"val_{task_index}_{index}",
                        "boundary_ordinal": 0,
                    }
                    for index in range(25)
                ],
            }
        protocol_path = PROJECT_ROOT / "configs" / "continual" / "task_il_smoke.yaml"
        return {
            "task_order": task_order,
            "tasks": tasks,
            "protocol": {
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": MODULE.file_sha256(protocol_path),
                "task_definition_sha256": protocol["task_definition"]["sha256"],
            },
        }

    def test_smoke_protocol_applies_only_registered_training_budget(self):
        protocol_path = PROJECT_ROOT / "configs" / "continual" / "task_il_smoke.yaml"
        config_path = PROJECT_ROOT / "configs" / "iid" / "ta_hrm.yaml"
        protocol = MODULE.load_yaml(protocol_path)
        config = MODULE.load_yaml(config_path)
        manifest = self.smoke_manifest(protocol)

        result = MODULE.validate_protocol(
            protocol_path,
            config_path,
            PROJECT_ROOT / "unused_manifest.json",
            config,
            manifest,
            seed=42,
        )

        self.assertEqual(result["protocol_kind"], "smoke_test")
        self.assertEqual(config["training"]["epochs"], 1)
        self.assertEqual(config["training"]["q_epochs_per_task"], 1)
        self.assertEqual(config["training"]["early_stopping_patience"], 1)

    def test_protocol_rejects_unregistered_model_seed(self):
        protocol_path = PROJECT_ROOT / "configs" / "continual" / "task_il_smoke.yaml"
        config_path = PROJECT_ROOT / "configs" / "iid" / "ta_hrm.yaml"
        protocol = MODULE.load_yaml(protocol_path)
        config = MODULE.load_yaml(config_path)
        manifest = self.smoke_manifest(protocol)

        with self.assertRaisesRegex(ValueError, "not registered"):
            MODULE.validate_protocol(
                protocol_path,
                config_path,
                PROJECT_ROOT / "unused_manifest.json",
                config,
                manifest,
                seed=123,
            )


if __name__ == "__main__":
    unittest.main()
