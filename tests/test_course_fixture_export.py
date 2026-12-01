"""Tests for the deterministic sanitized course fixture export tool.

The bundled task contract and multisite matrix are read in place, read-only;
every generated or tampered fixture is written to a temporary directory only.
The checked-in example fixture is regenerated in memory and compared byte for byte.
"""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_PATH = REPO_ROOT / "tools/export_course_fixture.py"
FIXTURE_PATH = REPO_ROOT / "examples/course-scheduling-fixture.json"
TASK_PATH = REPO_ROOT / "examples/inert-tote-handoff.json"
MATRIX_PATH = REPO_ROOT / "examples/multisite-rehearsal-matrix.json"

FIXTURE_SHA256 = "42bada48138c980426c66dc28cfddd60331802dfcbf4ada8199a034aad3ec6b3"
TASK_SHA256 = "541e80f73b649cde0cccc59d26f8619681473ae8b63520783d1e4ef0feea3c08"
MATRIX_SHA256 = "c0a27bfee77ba2f8953dd9a832ccf74a247cb4df892df094bae930e389869001"


def _load_tool():
    spec = importlib.util.spec_from_file_location("export_course_fixture", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export_course_fixture = _load_tool()


class CourseFixtureExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _export(self, *arguments):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            result = export_course_fixture.main([*arguments])
        return result, stdout.getvalue()

    def _assert_refused(self, arguments, reason):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            export_course_fixture.main(list(arguments))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(reason, stderr.getvalue())

    def test_export_writes_sanitized_fixture_to_fresh_path(self):
        out = self.root / "fixture.json"
        result, stdout = self._export("--out", str(out))
        self.assertEqual(result, 0)
        summary = json.loads(stdout)
        self.assertEqual(summary["status"], "exported")
        self.assertEqual(summary["fixture_sha256"], FIXTURE_SHA256)

        fixture = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(fixture["schema"], "humanoid-robotics/course-scheduling-fixture/1")
        self.assertEqual(fixture["fixture_id"], "pocket-pal-course-scheduling-fixture")
        self.assertEqual(fixture["fixture_version"], 1)
        self.assertEqual(fixture["scope"], "simulation_only")
        self.assertTrue(fixture["sanitized"])
        self.assertEqual(fixture["robot"], {"id": "pocket-pal"})
        self.assertEqual(
            fixture["scheduling"],
            {
                "task_id": "earth-farm-inert-tote-handoff",
                "site": "synthetic-earth-farm",
                "zone": "C",
                "start_minute": 660,
                "scenario": "one_surplus_interval",
            },
        )
        multisite = fixture["multisite"]
        self.assertEqual(multisite["matrix_id"], "pocket-pal-earth-moon-mars-bunker01-matrix")
        self.assertEqual(
            multisite["concept_reference_labels"],
            [
                "bunker_quality_gates",
                "bunker_robot_interfaces",
                "florida_scenario",
                "florida_yard_schedule",
                "habitat_shared_bus",
                "robot_profile",
                "spaceship_boundary",
            ],
        )
        self.assertEqual(
            multisite["concept_reference_projects"],
            [
                "habitat-resource-sandbox",
                "humanoid-robotics",
                "open-construction-equipment",
                "rural-florida-agriculture",
            ],
        )
        self.assertEqual(fixture["source_documents"]["task_contract"]["sha256"], TASK_SHA256)
        self.assertEqual(fixture["source_documents"]["multisite_matrix"]["sha256"], MATRIX_SHA256)
        self.assertEqual(
            fixture["source_documents"]["task_contract"]["artifact_name"],
            "inert-tote-handoff.json",
        )
        boundaries = fixture["boundaries"]
        self.assertTrue(boundaries["simulation_only"])
        self.assertTrue(boundaries["human_review_required"])
        self.assertFalse(boundaries["manufacturing_release"])
        self.assertFalse(boundaries["physical_operation_authorized"])

    def test_export_is_byte_deterministic(self):
        first = self.root / "first.json"
        second = self.root / "second.json"
        self._export("--out", str(first))
        self._export("--out", str(second))
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(first.read_bytes(), FIXTURE_PATH.read_bytes())

    def test_checked_in_example_matches_fresh_export_and_pin(self):
        self.assertEqual(hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest(), FIXTURE_SHA256)
        fresh = self.root / "fresh.json"
        self._export("--out", str(fresh))
        self.assertEqual(FIXTURE_PATH.read_bytes(), fresh.read_bytes())

    def test_fixture_contains_no_absolute_paths_or_evidence_pins(self):
        text = FIXTURE_PATH.read_text(encoding="utf-8")
        fixture = json.loads(text)
        self.assertNotIn("/workspace", text)
        self.assertNotIn("evidence", json.dumps(fixture))
        hits = []

        def walk(node, path="$"):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key in ("evidence", "artifact", "expected_sha256"):
                        hits.append(f"{path}.{key}")
                    walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for index, item in enumerate(node):
                    walk(item, f"{path}[{index}]")
            elif isinstance(node, str):
                if node.startswith("/") or node.startswith("~") or "\\" in node:
                    hits.append(path)

        walk(fixture)
        self.assertEqual(hits, [])

    def test_refuses_existing_out_path_without_force(self):
        out = self.root / "existing.json"
        out.write_text("keep me", encoding="utf-8")
        self._assert_refused(("--out", str(out)), "refusing to overwrite")
        self.assertEqual(out.read_text(encoding="utf-8"), "keep me")

        result, _ = self._export("--out", str(out), "--force")
        self.assertEqual(result, 0)
        self.assertEqual(out.read_bytes(), FIXTURE_PATH.read_bytes())

    def test_refuses_directory_out_path(self):
        out = self.root / "a-directory"
        out.mkdir()
        self._assert_refused(("--out", str(out)), "is a directory")

    def test_refuses_dangling_symlink_out_path_without_writing_target(self):
        target = self.root / "symlink-target.json"
        out = self.root / "dangling-symlink.json"
        out.symlink_to(target)
        self._assert_refused(("--out", str(out)), "symlink")
        self.assertTrue(out.is_symlink())
        self.assertFalse(target.exists())

    def test_refuses_symlink_out_path_even_with_force(self):
        target = self.root / "existing-target.json"
        target.write_text("keep me", encoding="utf-8")
        out = self.root / "existing-symlink.json"
        out.symlink_to(target)
        self._assert_refused(("--out", str(out), "--force"), "symlink")
        self.assertTrue(out.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "keep me")

    def test_missing_input_is_refused(self):
        out = self.root / "fixture.json"
        self._assert_refused(
            ("--task", str(self.root / "missing-task.json"), "--out", str(out)),
            "cannot read task contract",
        )
        self.assertFalse(out.exists())

    def test_duplicate_json_field_in_input_is_refused(self):
        task = self.root / "duplicate-task.json"
        task.write_text(
            '{"schema": "humanoid-robotics/task-rehearsal/1", "schema": "again"}',
            encoding="utf-8",
        )
        out = self.root / "fixture.json"
        self._assert_refused(
            ("--task", str(task), "--out", str(out)),
            "duplicate JSON key: schema",
        )
        self.assertFalse(out.exists())

    def test_non_finite_json_constant_in_input_is_refused(self):
        task = self.root / "constant-task.json"
        task.write_text('{"schema": NaN}', encoding="utf-8")
        out = self.root / "fixture.json"
        self._assert_refused(
            ("--task", str(task), "--out", str(out)),
            "invalid JSON constant: NaN",
        )
        self.assertFalse(out.exists())

    def test_schema_mismatch_input_is_refused(self):
        task = self.root / "wrong-schema.json"
        task.write_text(json.dumps({"schema": "other/1"}), encoding="utf-8")
        out = self.root / "fixture.json"
        self._assert_refused(
            ("--task", str(task), "--out", str(out)),
            "task contract schema must be",
        )
        self.assertFalse(out.exists())

    def test_robot_mismatch_input_is_refused(self):
        matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        matrix["robot"]["id"] = "other-robot"
        matrix_path = self.root / "other-matrix.json"
        matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
        out = self.root / "fixture.json"
        self._assert_refused(
            ("--matrix", str(matrix_path), "--out", str(out)),
            "robot ids must match",
        )
        self.assertFalse(out.exists())

    def test_absolute_path_content_is_refused(self):
        task = json.loads(TASK_PATH.read_text(encoding="utf-8"))
        task["task_id"] = "/etc/passwd"
        task_path = self.root / "absolute-task.json"
        task_path.write_text(json.dumps(task), encoding="utf-8")
        out = self.root / "fixture.json"
        self._assert_refused(
            ("--task", str(task_path), "--out", str(out)),
            "failed sanitization",
        )
        self.assertFalse(out.exists())

    def test_custom_inputs_are_recorded_by_basename(self):
        task = self.root / "custom-task.json"
        task.write_bytes(TASK_PATH.read_bytes())
        matrix = self.root / "custom-matrix.json"
        matrix.write_bytes(MATRIX_PATH.read_bytes())
        out = self.root / "fixture.json"
        self._export("--task", str(task), "--matrix", str(matrix), "--out", str(out))
        fixture = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(
            fixture["source_documents"]["task_contract"],
            {"artifact_name": "custom-task.json", "sha256": TASK_SHA256},
        )
        self.assertEqual(
            fixture["source_documents"]["multisite_matrix"],
            {"artifact_name": "custom-matrix.json", "sha256": MATRIX_SHA256},
        )
        self.assertNotIn(str(self.root), out.read_text(encoding="utf-8"))

    def test_script_runs_as_a_subprocess(self):
        out = self.root / "subprocess.json"
        completed = subprocess.run(
            [sys.executable, "-B", str(TOOL_PATH), "--out", str(out)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["status"], "exported")
        self.assertEqual(out.read_bytes(), FIXTURE_PATH.read_bytes())


if __name__ == "__main__":
    unittest.main()
