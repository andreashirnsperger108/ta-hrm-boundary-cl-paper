import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import train_chunked


class TrainChunkedTests(unittest.TestCase):
    def test_initialized_run_switches_to_saved_config_after_first_chunk(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_config = root / "source.yaml"
            source_config.write_text("seed: 42\n", encoding="utf-8")
            initialization = root / "backbone.pt"
            initialization.touch()
            output_dir = root / "outputs"
            run_name = "act_seed42"
            run_dir = output_dir / run_name
            recovery = run_dir / "checkpoints" / "recovery.pt"
            saved_config = run_dir / "config.json"
            commands = []

            def run_child(command, **_kwargs):
                commands.append(command)
                if len(commands) == 1:
                    recovery.parent.mkdir(parents=True)
                    recovery.touch()
                    saved_config.write_text('{"seed": 42}\n', encoding="utf-8")
                    return SimpleNamespace(returncode=train_chunked.CHUNK_COMPLETE_EXIT_CODE)
                return SimpleNamespace(returncode=0)

            arguments = argparse.Namespace(
                config=source_config,
                data_root=root / "data",
                output_dir=output_dir,
                run_name=run_name,
                init_checkpoint=initialization,
                resume=None,
                device="cuda",
                max_batches_per_process=512,
            )
            with patch.object(train_chunked, "parse_args", return_value=arguments), patch.object(
                train_chunked.subprocess, "run", side_effect=run_child
            ):
                with self.assertRaises(SystemExit) as exit_context:
                    train_chunked.main()

            self.assertEqual(exit_context.exception.code, 0)
            first, second = commands
            self.assertEqual(first[first.index("--config") + 1], str(source_config))
            self.assertIn("--init-checkpoint", first)
            self.assertEqual(second[second.index("--config") + 1], str(saved_config.resolve()))
            self.assertEqual(second[second.index("--resume") + 1], str(recovery))
            self.assertNotIn("--init-checkpoint", second)


if __name__ == "__main__":
    unittest.main()
