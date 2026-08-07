import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROVENANCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "ta_hrm"
    / "utils"
    / "provenance.py"
)
SPEC = importlib.util.spec_from_file_location("ta_hrm_provenance", PROVENANCE_PATH)
provenance = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(provenance)


class ProvenanceTests(unittest.TestCase):
    def test_metadata_is_immutable_and_log_is_appended(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run = root / "run"
            config = root / "config.yaml"
            config.write_text("seed: 42\n", encoding="utf-8")

            terminal = io.StringIO()
            with contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(terminal):
                original_stdout = sys.stdout
                original_stderr = sys.stderr
                with patch.object(provenance.atexit, "register"), patch.object(
                    provenance, "_run", return_value="diagnostic\n"
                ):
                    provenance.initialize_run_provenance(
                        run,
                        project_root=root,
                        launch_config=config,
                        resumed=False,
                    )
                    print("first process")
                    sys.stdout.flush()
                    tee = sys.stdout
                    sys.stdout = original_stdout
                    sys.stderr = original_stderr
                    tee.log.close()

            metadata_before = (run / "runtime_metadata.json").read_text(encoding="utf-8")
            git_before = (run / "git_commit.txt").read_text(encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                original_stdout = sys.stdout
                original_stderr = sys.stderr
                with patch.object(provenance.atexit, "register"), patch.object(
                    provenance, "_run", return_value="changed\n"
                ):
                    provenance.initialize_run_provenance(
                        run,
                        project_root=root,
                        launch_config=config,
                        resumed=True,
                    )
                    print("resume process")
                    sys.stdout.flush()
                    tee = sys.stdout
                    sys.stdout = original_stdout
                    sys.stderr = original_stderr
                    tee.log.close()

            self.assertEqual(
                metadata_before,
                (run / "runtime_metadata.json").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                git_before,
                (run / "git_commit.txt").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                json.loads(metadata_before)["resume_process"],
                False,
            )
            log = (run / "training.log").read_text(encoding="utf-8")
            self.assertIn("first process", log)
            self.assertIn("resume process", log)
            self.assertTrue((run / "hardware.txt").is_file())
            self.assertTrue((run / "environment.txt").is_file())
            self.assertTrue((run / "launch_config.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
