from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import audit_readiness
from humanoid_robotics.cli import main as cli_main


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReadinessAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        self.manifest = json.loads((ROOT / "examples/pocket-pal-readiness-check.json").read_text(encoding="utf-8"))
        self.paths = {
            "robot_profile": self.workspace / "humanoid-robotics/robots/pocket-pal/profile.json",
            "pocket_pal_config": self.workspace / "machine-cad-agent/configs/pocket_pal.json",
            "hardware_reference": self.workspace / "machine-cad-agent/configs/hardware_reference.json",
            "bunker_quality_gates": self.workspace / "open-construction-equipment/projects/bunker01/construction/quality-gates.csv",
        }
        for path in self.paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.paths["robot_profile"].write_bytes((ROOT / "robots/pocket-pal/profile.json").read_bytes())
        self.pocket_pal_cfg = {
            "body_width_mm": 190.0,
            "body_height_mm": 210.0,
            "shoulder_span_mm": 220.0,
            "gripper_max_opening_mm": 130.0,
        }
        self.hw_ref = {
            "profile_id": "owned-nij-blender-orgain-vanilla",
            "status": "reference_only_unmeasured",
            "manufacturing_release": False,
            "blender": {
                "outer_diameter_mm": 78.0,
                "overall_height_mm": 254.8,
                "usable_capacity_ml": None,
                "maximum_fill_ml": None,
            },
            "powder": {
                "owner_variant_confirmed": False,
                "manufacturer_serving_scoops": 2,
                "tub_outer_diameter_mm": None,
            },
            "missing_measurements": ["Blender capacity", "Tub geometry"],
        }
        self.gates_csv = (
            "gateId,name,relatedWorkPackages,requiredEvidence,acceptanceAuthority,status,decisionDate,reviewer,signature,evidenceReference\n"
            "BG-001,Scope,BW-001,ev,Owner,UNRESOLVED,,,,\n"
            "BG-002,Permits,BW-002,ev,AHJ,UNRESOLVED,,,,\n"
        )
        self._write_all()

    def _write_all(self):
        self.paths["pocket_pal_config"].write_text(json.dumps(self.pocket_pal_cfg), encoding="utf-8")
        self.paths["hardware_reference"].write_text(json.dumps(self.hw_ref), encoding="utf-8")
        self.paths["bunker_quality_gates"].write_text(self.gates_csv, encoding="utf-8")
        for key, path in self.paths.items():
            self.manifest["evidence"][key]["sha256"] = digest(path)

    def test_valid_readiness_allows_simulation_rehearsal_only_and_blocks_fabrication(self):
        report = audit_readiness(self.manifest, self.workspace)
        self.assertEqual(report["schema"], "humanoid-robotics/readiness-audit/1")
        self.assertEqual(report["status"], "simulation_rehearsal_only_fabrication_blocked")
        self.assertTrue(report["eligible_for_simulation_rehearsal"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])

        hw = report["hardware_reference_measurements"]
        self.assertEqual(hw["missing_measurement_count"], 3)
        self.assertEqual(hw["measured_count"], 0)
        self.assertEqual(hw["reference_only_count"], 3)

        self.assertEqual(report["stage_gates"]["portfolio_contract"]["status"], "passed_simulation_contract")
        for gate_name in (
            "whole_body_simulation",
            "subsystem_evidence",
            "protective_functions_and_stopping",
            "fabrication_release",
            "site_construction_gates",
        ):
            self.assertEqual(report["stage_gates"][gate_name]["status"], "blocked")

        blocker_ids = {b["id"] for b in report["blockers"]}
        self.assertIn("OCE-BG-001", blocker_ids)
        self.assertIn("OCE-BG-002", blocker_ids)
        self.assertIn("HW-NULL-BLENDER-USABLE_CAPACITY_ML", blocker_ids)
        self.assertIn("PROFILE-MEASURED_STOPPING", blocker_ids)

    def test_tampered_hardware_reference_blocks_simulation_rehearsal(self):
        self.paths["hardware_reference"].write_text("{}", encoding="utf-8")
        report = audit_readiness(self.manifest, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["eligible_for_simulation_rehearsal"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertIn("evidence:hardware_reference:digest_mismatch", report["integrity_blockers"])

    def test_cli_exits_nonzero_if_hardware_reference_claims_manufacturing_release(self):
        self.hw_ref["manufacturing_release"] = True
        self._write_all()
        manifest_path = self.workspace / "readiness.json"
        manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-readiness", str(manifest_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
