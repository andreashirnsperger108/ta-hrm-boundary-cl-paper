import csv
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import build_publication_results


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PublicationResultsTests(unittest.TestCase):
    def test_publication_normalizes_line_endings_and_preserves_source_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "outputs" / "aggregate.json"
            source.parent.mkdir()
            raw = b'{\r\n  "f1": 0.9570244304385396\r\n}\r\n'
            source.write_bytes(raw)
            results = root / "results"
            with (
                patch.object(build_publication_results, "ROOT", root),
                patch.object(build_publication_results, "RESULTS", results),
                patch.object(
                    build_publication_results, "SOURCES", {"aggregate.json": "outputs/aggregate.json"}
                ),
                patch.object(build_publication_results, "primary_rows", return_value=[{"f1": 0.957}]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                build_publication_results.main()
            published = results / "aggregate.json"
            self.assertEqual(source.read_bytes(), raw)
            self.assertEqual(published.read_bytes(), raw.replace(b"\r\n", b"\n"))
            self.assertEqual(json.loads(published.read_bytes()), json.loads(raw))
            manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
            entry = manifest["copied_artifacts"][0]
            self.assertEqual(entry["source_sha256"], sha256(source))
            self.assertEqual(entry["source_bytes"], len(raw))
            self.assertEqual(entry["sha256"], sha256(published))
            self.assertEqual(entry["bytes"], published.stat().st_size)
            for path in results.iterdir():
                self.assertNotIn(b"\r\n", path.read_bytes())
            for line in (results / "manifest.sha256").read_text().splitlines():
                digest, relative = line.split("  ", 1)
                self.assertEqual(digest, sha256(results / relative))

    def test_published_text_uses_lf_line_endings(self):
        for path in RESULTS.rglob("*"):
            if path.is_file():
                with self.subTest(path=path.relative_to(RESULTS)):
                    self.assertNotIn(b"\r\n", path.read_bytes())

    def test_manifest_hashes_every_versioned_artifact(self):
        lines = (RESULTS / "manifest.sha256").read_text(encoding="utf-8").splitlines()
        recorded = {}
        for line in lines:
            digest, relative = line.split("  ", 1)
            recorded[relative] = digest
        expected = {
            path.relative_to(RESULTS).as_posix()
            for path in RESULTS.rglob("*")
            if path.is_file() and path.name != "manifest.sha256"
        }
        self.assertEqual(set(recorded), expected)
        for relative, digest in recorded.items():
            self.assertEqual(sha256(RESULTS / relative), digest)

    def test_copied_artifacts_match_manifest(self):
        manifest = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["snapshot_id"], "publication_results_v1")
        self.assertEqual(len(manifest["copied_artifacts"]), 14)
        for item in manifest["copied_artifacts"]:
            target = ROOT / item["target"]
            self.assertEqual(target.stat().st_size, item["bytes"])
            self.assertEqual(sha256(target), item["sha256"])

    def test_primary_summary_has_all_eight_regime_policy_rows(self):
        with (RESULTS / "primary_results.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 8)
        self.assertEqual({row["regime"] for row in rows}, {"IID", "Continual Task-IL"})
        self.assertEqual(len({(row["regime"], row["model_policy"]) for row in rows}), 8)
        indexed = {(row["regime"], row["model_policy"]): row for row in rows}
        self.assertAlmostEqual(
            float(indexed[("IID", "ACT Best Quality")]["primary_f1_at_5_mean"]),
            0.9570244304385396,
        )
        self.assertAlmostEqual(
            float(indexed[("Continual Task-IL", "Fixed TA-HRM")]["primary_f1_at_5_mean"]),
            0.9535574316370898,
        )
        self.assertAlmostEqual(
            float(indexed[("Continual Task-IL", "ACT Compute-efficient")]["latency_ms_mean"]),
            5.530264279805124,
        )


if __name__ == "__main__":
    unittest.main()
