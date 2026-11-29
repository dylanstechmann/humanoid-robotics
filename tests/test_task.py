import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_task
from humanoid_robotics.cli import main as cli_main


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TaskAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        self.task = json.loads((ROOT / "examples/inert-tote-handoff.json").read_text(encoding="utf-8"))
        paths = {
            "robot_profile": self.workspace / "humanoid-robotics/robots/pocket-pal/profile.json",
            "scheduling_sweep": self.workspace / "portfolio-operations-2026-11-29/evidence/scheduling-sweep.json",
            "storyboard": self.workspace / "machine-cad-agent/examples/field-inventory-handoff.json",
            "course_schedule": self.workspace / "uniStemCourseSimulators/content/courses/robotics/labs/humanoid-workspace.csv",
        }
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        paths["robot_profile"].write_bytes((ROOT / "robots/pocket-pal/profile.json").read_bytes())
        paths["course_schedule"].write_text(
            "task_id,start_min,duration_min,zone\nT05,240,60,C\n", encoding="utf-8")
        self.storyboard = {
            "schema": "pocket-pal-field-inventory-concept/1",
            "concept_only": True,
            "physical_readiness": {"manufacturing_release": False},
            "task": {"objects": [{"name": "farm_tote_label"}]},
            "frames": [
                {"index": 0, "event": None, "held_object": None},
                {"index": 1, "event": "grasp", "held_object": "farm_tote_label"},
                {"index": 2, "event": "release", "held_object": None},
                {"index": 3, "event": "human_review_required", "held_object": None},
            ],
        }
        paths["storyboard"].write_text(json.dumps(self.storyboard), encoding="utf-8")
        self.paths = paths
        self.sweep = {
            "schema": "synthetic-field-scheduling-sweep/1",
            "assumptions": {"task_duration_minutes": 30, "task_power_kw": 2, "zone": "C"},
            "inputs": {"course_schedule_sha256": digest(paths["course_schedule"]),
                       "storyboard_sha256": digest(paths["storyboard"])},
            "candidates": [{"farm_start_minute": 660, "conflicts": [],
                            "farm": {"one_surplus_interval": {"credited_kwh": 1, "eligible": True}}}],
        }
        self._write_sweep()
        for key, path in paths.items():
            self.task["evidence"][key]["sha256"] = digest(path)

    def _write_sweep(self):
        self.paths["scheduling_sweep"].write_text(json.dumps(self.sweep), encoding="utf-8")
        self.task["evidence"]["scheduling_sweep"]["sha256"] = digest(self.paths["scheduling_sweep"])

    def _write_storyboard(self):
        self.paths["storyboard"].write_text(json.dumps(self.storyboard), encoding="utf-8")
        pin = digest(self.paths["storyboard"])
        self.task["evidence"]["storyboard"]["sha256"] = pin
        self.sweep["inputs"]["storyboard_sha256"] = pin
        self._write_sweep()

    def test_bundled_task_is_eligible_only_for_simulation(self):
        report = audit_task(self.task, self.workspace)
        self.assertEqual(report["status"], "eligible_for_simulated_rehearsal")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["energy"], {"requested_kwh": 1, "credited_kwh": 1})
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])

    def test_conflict_and_energy_shortfall_come_from_pinned_sweep(self):
        candidate = self.sweep["candidates"][0]
        candidate["conflicts"] = [{"task_id": "T05", "minutes": 15}]
        candidate["farm"]["one_surplus_interval"] = {"credited_kwh": 0.5, "eligible": False}
        self._write_sweep()
        report = audit_task(self.task, self.workspace)
        self.assertIn("scheduling_sweep:booking_conflict", report["blockers"])
        self.assertIn("scheduling_sweep:task_not_eligible", report["blockers"])

    def test_storyboard_requires_final_review_after_release(self):
        self.storyboard["frames"].pop()
        self._write_storyboard()
        report = audit_task(self.task, self.workspace)
        self.assertIn("storyboard:final_human_review_required", report["blockers"])

    def test_robot_id_must_match_pinned_profile(self):
        self.task["robot"]["id"] = "unknown-robot"
        report = audit_task(self.task, self.workspace)
        self.assertIn("robot_profile:id_mismatch", report["blockers"])

    def test_tampered_evidence_blocks_before_derived_checks(self):
        self.paths["course_schedule"].write_text("changed\n", encoding="utf-8")
        report = audit_task(self.task, self.workspace)
        self.assertIn("evidence:course_schedule:digest_mismatch", report["blockers"])
        self.assertFalse(report["evidence"]["course_schedule"]["verified"])
        self.assertIsNone(report["energy"]["requested_kwh"])

    def test_malformed_candidate_is_a_contract_error(self):
        self.sweep["candidates"] = [None]
        self._write_sweep()
        with self.assertRaisesRegex(TaskContractError, r"candidates\[0\]"):
            audit_task(self.task, self.workspace)

    def test_cli_returns_nonzero_for_blocked_task(self):
        self.task["robot"]["id"] = "unknown-robot"
        task_path = self.workspace / "task.json"
        task_path.write_text(json.dumps(self.task), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-task", str(task_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()

