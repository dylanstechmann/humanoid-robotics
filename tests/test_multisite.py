from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_multisite
from humanoid_robotics.cli import main as cli_main


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MultisiteAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        self.matrix = json.loads((ROOT / "examples/multisite-rehearsal-matrix.json").read_text(encoding="utf-8"))
        self.paths = {
            "robot_profile": self.workspace / "humanoid-robotics/robots/pocket-pal/profile.json",
            "florida_scenario": self.workspace / "rural-florida-agriculture/config/florida-elevated-humid-storm.json",
            "florida_yard_schedule": self.workspace / "rural-florida-agriculture/config/yard-schedule-example.json",
            "habitat_shared_bus": self.workspace / "habitat-resource-sandbox/examples/site-boundary-shared-bus.json",
            "spaceship_boundary": self.workspace / "habitat-resource-sandbox/examples/spaceship-concept-boundary.json",
            "bunker_robot_interfaces": self.workspace / "open-construction-equipment/projects/bunker01/construction/robot-interface-register.csv",
            "bunker_quality_gates": self.workspace / "open-construction-equipment/projects/bunker01/construction/quality-gates.csv",
        }
        for path in self.paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.paths["robot_profile"].write_bytes((ROOT / "robots/pocket-pal/profile.json").read_bytes())

        self.florida_scenario = {
            "scenario": {
                "name": "Synthetic elevated Florida storm fixture",
                "version": "2026-11-29-test",
                "location_placeholder": "rural Florida above-ground elevated campus (no below-grade rooms)",
            },
            "grid": {"available_by_interval": [True] * 15 + [False] * 4 + [True] * 5},
            "solar": {"power_kw_by_interval": [0.0] * 6 + [10.0, 25.0, 40.0, 60.0, 74.0, 78.0, 70.0, 56.0, 28.0, 2.0, 2.0] + [0.0] * 7},
        }
        self.florida_yard = {
            "schema": "synthetic-farm-yard-tasks/1",
            "tasks": [
                {
                    "task_id": "bf001-dry-yard-loader-staging",
                    "role_class": "tracked-concept",
                    "zone": "dry-yard-staging-pad-A",
                    "charger_id": "yard-charger-1",
                    "start_minute": 600,
                    "end_minute": 690,
                    "power_kw": 8.0,
                },
                {
                    "task_id": "pocket-pal-inert-tote-handoff",
                    "role_class": "humanoid-concept",
                    "zone": "dry-yard-zone-C",
                    "charger_id": "yard-charger-2",
                    "start_minute": 660,
                    "end_minute": 750,
                    "power_kw": 2.0,
                },
            ],
        }
        self.shared_bus = {
            "schema": "synthetic-shared-electricity-bus-profiles/1",
            "settings": {"step_hours": 12},
            "sites": [
                {"id": "earth-underground", "generation_kw_by_interval": [12.0, 2.5], "initial_storage_kwh": 60, "storage_capacity_kwh": 96},
                {"id": "moon-subsurface", "generation_kw_by_interval": [14, 14, 0, 0, 0], "initial_storage_kwh": 140, "storage_capacity_kwh": 240},
                {"id": "mars-subsurface", "generation_kw_by_interval": [7.5, 0.2, 0.02, 2.0], "initial_storage_kwh": 60, "storage_capacity_kwh": 96},
            ],
        }
        self.spaceship = {
            "schema": "synthetic-habitat-spaceship-scope/1",
            "status": "deferred_concept_boundary",
            "deferred_variant": {"id": "ship-deep-space", "simulation_ready": False, "habitability_assessed": False},
            "rationale": "Deferred pending spacecraft ledgers.",
            "missing_physical_ledgers": [{"id": "deep_space_radiator_sink"}],
            "comparison_boundary": {
                "may_enter_site_comparison": False,
                "may_enter_shared_bus_dispatch": False,
                "may_export_support_interface": False,
            },
        }
        self.interfaces_csv = (
            "task_id,work_package,role_class,autonomy_class,evidence_status,human_gate,notes\n"
            "RI-015,BW-015,humanoid-concept,teleop-concept,concept,BG-009;BG-010,concept only\n"
            "RI-019,BW-019,humanoid-concept,teleop-concept,concept,BG-010;BG-012,concept only\n"
            "RI-020,BW-020,humanoid-concept,supervised-sim-concept,concept,BG-010;BG-012,concept only\n"
        )
        self.gates_csv = (
            "gateId,name,relatedWorkPackages,requiredEvidence,acceptanceAuthority,status,decisionDate,reviewer,signature,evidenceReference\n"
            "BG-009,Formwork inspection,BW-013,ev,eng,UNRESOLVED,,,,\n"
            "BG-010,Concrete acceptance,BW-014,ev,eng,UNRESOLVED,,,,\n"
            "BG-012,Backfill acceptance,BW-016,ev,eng,UNRESOLVED,,,,\n"
        )
        self._write_all()

    def _write_all(self):
        self.paths["florida_scenario"].write_text(json.dumps(self.florida_scenario), encoding="utf-8")
        self.paths["florida_yard_schedule"].write_text(json.dumps(self.florida_yard), encoding="utf-8")
        self.paths["habitat_shared_bus"].write_text(json.dumps(self.shared_bus), encoding="utf-8")
        self.paths["spaceship_boundary"].write_text(json.dumps(self.spaceship), encoding="utf-8")
        self.paths["bunker_robot_interfaces"].write_text(self.interfaces_csv, encoding="utf-8")
        self.paths["bunker_quality_gates"].write_text(self.gates_csv, encoding="utf-8")
        for key, path in self.paths.items():
            self.matrix["evidence"][key]["sha256"] = digest(path)

    def test_valid_multisite_matrix_preserves_spaceship_deferral_and_bunker_gates(self):
        report = audit_multisite(self.matrix, self.workspace)
        self.assertEqual(report["schema"], "humanoid-robotics/multisite-audit/1")
        self.assertEqual(report["status"], "multisite_rehearsal_matrix_verified")
        self.assertEqual(report["blockers"], [])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])

        by_site = {site["site_id"]: site for site in report["sites"]}
        self.assertEqual(by_site["earth-rural-florida-elevated-farm"]["rehearsal_status"], "eligible_for_simulated_rehearsal")
        self.assertEqual(by_site["moon-subsurface"]["rehearsal_status"], "eligible_for_simulated_rehearsal_energy_constrained")
        self.assertEqual(by_site["mars-subsurface"]["rehearsal_status"], "eligible_for_simulated_rehearsal_energy_constrained")
        self.assertEqual(by_site["ship-deep-space"]["rehearsal_status"], "deferred_not_eligible")
        self.assertEqual(by_site["bunker-01-construction-concept"]["rehearsal_status"], "simulation_only_construction_gates_blocked")
        self.assertFalse(by_site["bunker-01-construction-concept"]["construction_authorized"])
        self.assertTrue(report["summary"]["spaceship_deferred_preserved"])
        self.assertTrue(report["summary"]["bunker_construction_gates_all_unresolved"])

    def test_integrated_sites_do_not_require_a_spaceship_deferral_record(self):
        del self.matrix["evidence"]["spaceship_boundary"]
        report = audit_multisite(self.matrix, self.workspace)
        self.assertEqual(report["status"], "multisite_rehearsal_matrix_verified")
        self.assertNotIn("spaceship_boundary", report["evidence"])
        self.assertEqual(report["summary"]["deferred_not_eligible_sites"], [])
        self.assertIn("moon-subsurface", report["summary"]["simulation_rehearsal_eligible_sites"])
        self.assertFalse(report["physical_operation_authorized"])

    def test_spaceship_claiming_simulation_ready_fails_closed(self):
        self.spaceship["deferred_variant"]["simulation_ready"] = True
        self._write_all()
        report = audit_multisite(self.matrix, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("spaceship_boundary:simulation_ready_must_be_false", report["blockers"])

    def test_resolved_bunker_gate_fails_closed(self):
        self.gates_csv = self.gates_csv.replace("BG-010,Concrete acceptance,BW-014,ev,eng,UNRESOLVED", "BG-010,Concrete acceptance,BW-014,ev,eng,APPROVED")
        self._write_all()
        report = audit_multisite(self.matrix, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(any("unexpected_resolved_gates:BG-010" in b for b in report["blockers"]))

    def test_tampered_sha256_blocks(self):
        self.paths["habitat_shared_bus"].write_text("{}", encoding="utf-8")
        report = audit_multisite(self.matrix, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("evidence:habitat_shared_bus:digest_mismatch", report["blockers"])
        self.assertEqual(report["sites"], [])

    def test_cli_blocks_on_florida_storm_outage_overlap(self):
        self.florida_yard["tasks"][1]["start_minute"] = 900
        self.florida_yard["tasks"][1]["end_minute"] = 960
        self._write_all()
        matrix_path = self.workspace / "matrix.json"
        matrix_path.write_text(json.dumps(self.matrix), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-multisite", str(matrix_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
