import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_fleet
from humanoid_robotics.cli import main as cli_main


VEHICLE_IDS = ("synthetic-vehicle-01", "synthetic-vehicle-02", "synthetic-vehicle-03")
FIXTURE_ROWS = (
    ("bunker-corridor-survey", "bunker-corridor-survey.gpx", 10, 0, 9.0, 1.0, 0),
    ("bunker-corridor-gap-survey", "bunker-corridor-gap-survey.gpx", 7, 3, 9.0, 3.0, 1),
    ("farm-screenhouse-yard-survey", "farm-screenhouse-yard-survey.gpx", 9, 0, 16.0, 2.0, 0),
)
STUB_MODULE = '''from dataclasses import dataclass


@dataclass(frozen=True)
class FixtureSpec:
    fixture_id: str
    filename: str


FIXTURES = {
    "bunker-corridor": FixtureSpec("bunker-corridor-survey", "bunker-corridor-survey.gpx"),
    "bunker-corridor-gap": FixtureSpec("bunker-corridor-gap-survey", "bunker-corridor-gap-survey.gpx"),
    "farm-screenhouse-yard": FixtureSpec("farm-screenhouse-yard-survey", "farm-screenhouse-yard-survey.gpx"),
}


def survey_receipt(name):
    return {"fixture_id": FIXTURES[name].fixture_id, "value": 1}


def survey_evidence(receipt):
    return {"schema": "follow-me-synthetic-survey-evidence/1", "fixture_id": receipt["fixture_id"]}
'''


def _rendered(document):
    return (json.dumps(document, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _receipt_sha256(fixture_id):
    return hashlib.sha256(_rendered({"fixture_id": fixture_id, "value": 1})).hexdigest()


def _evidence_sha256(fixture_id):
    return hashlib.sha256(
        _rendered({"schema": "follow-me-synthetic-survey-evidence/1", "fixture_id": fixture_id})
    ).hexdigest()


def _normalized_sha256(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


class FleetAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        drone = self.workspace / "follow-me-drone-agent"
        (drone / "src/follow_me").mkdir(parents=True)
        (drone / "src/follow_me/__init__.py").write_text("", encoding="utf-8")
        (drone / "src/follow_me/survey_receipt.py").write_text(STUB_MODULE, encoding="utf-8")
        (drone / "examples").mkdir()
        self.gpx_bytes = {}
        for fixture_id, filename, *_ in FIXTURE_ROWS:
            raw = b"<gpx>\r\n</gpx>\r\n" if "gap" in fixture_id else b"<gpx>\n</gpx>\n"
            self.gpx_bytes[fixture_id] = raw
            (drone / "examples" / filename).write_bytes(raw)
        self.document = self._make_document()

    def _make_document(self):
        vehicles = []
        for index, (fixture_id, _filename, fixes, skipped, duration, max_gap, gap_count) in enumerate(
                FIXTURE_ROWS):
            vehicles.append({
                "vehicle_id": VEHICLE_IDS[index],
                "fixture_id": fixture_id,
                "domain_target": "bunker-construction" if "bunker" in fixture_id else "agriculture-yard",
                "receipt_sha256": _receipt_sha256(fixture_id),
                "evidence_sha256": _evidence_sha256(fixture_id),
                "gpx_sha256": _normalized_sha256(self.gpx_bytes[fixture_id]),
                "fixes": fixes,
                "skipped": skipped,
                "duration_s": duration,
                "gap_threshold_s": 2.0,
                "max_inter_fix_gap_s": max_gap,
                "gap_count_over_threshold": gap_count,
                "has_unlocated_skips": skipped > 0,
                "coverage_confirmed": skipped == 0,
                "aggregate_only_scope": True,
            })
        return {
            "schema": "follow-me-synthetic-fleet-coverage/1",
            "synthetic": True,
            "gap_threshold_s": 2.0,
            "vehicles": vehicles,
            "fleet_totals": {
                "vehicle_count": 3,
                "fixes": sum(vehicle["fixes"] for vehicle in vehicles),
                "skipped": sum(vehicle["skipped"] for vehicle in vehicles),
                "duration_s": round(sum(vehicle["duration_s"] for vehicle in vehicles), 3),
                "gap_count_over_threshold": sum(
                    vehicle["gap_count_over_threshold"] for vehicle in vehicles),
                "max_inter_fix_gap_s": max(
                    vehicle["max_inter_fix_gap_s"] for vehicle in vehicles),
                "vehicles_with_unlocated_skips": 1,
                "vehicles_coverage_confirmed": 2,
            },
            "controls_robot_or_flight": False,
            "resolves_human_gate": False,
            "physical_operation_authorized": False,
            "fleet_autonomy_validated": False,
            "aggregate_only_scope": True,
            "scope": "Synthetic aggregate fleet replay only.",
        }

    def test_valid_fleet_verifies_digests_and_totals(self):
        report = audit_fleet(self.document, self.workspace)
        self.assertEqual(report["schema"], "humanoid-robotics/fleet-audit/1")
        self.assertEqual(report["status"], "eligible_for_symbolic_rehearsal")
        self.assertEqual(report["blockers"], [])
        for record in report["vehicles"]:
            self.assertTrue(record["receipt_sha256_matches"])
            self.assertTrue(record["evidence_sha256_matches"])
            self.assertTrue(record["gpx_sha256_matches"])
        self.assertTrue(report["fleet_totals"]["arithmetic_verified"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["fleet_autonomy_validated"])

    def test_gap_vehicle_cannot_be_confirmed(self):
        self.document["vehicles"][1]["coverage_confirmed"] = True
        report = audit_fleet(self.document, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("fleet:coverage_confirmed_must_track_skips:synthetic-vehicle-02",
                      report["blockers"])
        self.assertIn("fleet:gap_vehicle_must_stay_unconfirmed:synthetic-vehicle-02",
                      report["blockers"])

    def test_totals_and_flags_tamper_fail_closed(self):
        self.document["fleet_totals"]["fixes"] = 99
        self.document["controls_robot_or_flight"] = True
        report = audit_fleet(self.document, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("fleet_totals:fixes_mismatch", report["blockers"])
        self.assertIn("fleet:controls_robot_or_flight_must_be_false", report["blockers"])
        self.assertFalse(report["controls_robot_or_flight"])

    def test_digest_tamper_fails_closed(self):
        self.document["vehicles"][0]["receipt_sha256"] = "0" * 64
        report = audit_fleet(self.document, self.workspace)
        self.assertIn("fleet:receipt_sha256_mismatch:synthetic-vehicle-01", report["blockers"])

        self.document = self._make_document()
        self.document["vehicles"][2]["evidence_sha256"] = "1" * 64
        report = audit_fleet(self.document, self.workspace)
        self.assertIn("fleet:evidence_sha256_mismatch:synthetic-vehicle-03", report["blockers"])

    def test_gpx_bytes_tamper_fails_closed(self):
        self.document = self._make_document()
        (self.workspace / "follow-me-drone-agent/examples/bunker-corridor-survey.gpx").write_bytes(
            b"<gpx>tampered</gpx>\n")
        report = audit_fleet(self.document, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("fleet:gpx_sha256_mismatch:synthetic-vehicle-01", report["blockers"])

    def test_missing_sibling_replay_fails_closed(self):
        shutil.rmtree(self.workspace / "follow-me-drone-agent/src")
        report = audit_fleet(self.document, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("fleet:replay_recompute_failed:bunker-corridor-survey", report["blockers"])

    def test_schema_errors_raise(self):
        with self.assertRaisesRegex(TaskContractError, "schema must be"):
            audit_fleet({"schema": "unknown/1"}, self.workspace)

    def test_cli_exit_codes_and_determinism(self):
        manifest_path = self.workspace / "fleet.json"
        manifest_path.write_text(json.dumps(self.document), encoding="utf-8")
        first = io.StringIO()
        with redirect_stdout(first):
            cli_main(["audit-fleet", str(manifest_path), "--workspace", str(self.workspace)])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main(["audit-fleet", str(manifest_path), "--workspace", str(self.workspace)])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue())["status"], "eligible_for_symbolic_rehearsal")

        blocked = self._make_document()
        blocked["vehicles"][1]["coverage_confirmed"] = True
        manifest_path.write_text(json.dumps(blocked), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-fleet", str(manifest_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)

        bad = copy.deepcopy(self.document)
        bad["schema"] = "unknown/1"
        bad_path = self.workspace / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-fleet", str(bad_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
