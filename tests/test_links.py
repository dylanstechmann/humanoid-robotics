import hashlib
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_links


class LinkAuditTests(unittest.TestCase):
    def test_reports_matching_and_missing_pins(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "one").mkdir()
            evidence = workspace / "one/evidence.json"
            evidence.write_text("{}\n", encoding="utf-8")
            document = {
                "schema": "humanoid-robotics/portfolio-links/1",
                "links": [
                    {"project": "one", "artifact": "evidence.json", "relationship": "fixture",
                     "status": "active_input", "boundary": "synthetic",
                     "expected_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()},
                    {"project": "two", "artifact": "missing.json", "relationship": "future",
                     "status": "planned_adapter", "boundary": "reference only",
                     "expected_sha256": "0" * 64},
                ],
            }
            report = audit_links(document, workspace)
        self.assertEqual(report["link_count"], 2)
        self.assertEqual(report["matching_pin_count"], 1)
        self.assertTrue(report["active_inputs_compatible"])
        self.assertEqual(report["missing"], ["two/missing.json"])

    def test_project_path_cannot_escape_workspace(self):
        document = {
            "schema": "humanoid-robotics/portfolio-links/1",
            "links": [{"project": "/etc", "artifact": "passwd", "relationship": "bad",
                       "status": "active_input", "boundary": "bad", "expected_sha256": "0" * 64}],
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TaskContractError, "workspace child"):
                audit_links(document, directory)


if __name__ == "__main__":
    unittest.main()
