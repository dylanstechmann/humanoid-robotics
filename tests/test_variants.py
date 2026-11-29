import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_variants
from humanoid_robotics.cli import main as cli_main


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_variant(variant_id, morphology, footprint, duration, energy, interventions):
    return {
        "variant_id": variant_id,
        "morphology": morphology,
        "label": f"{variant_id} concept",
        "concept_only": True,
        "physical_readiness": {"manufacturing_release": False},
        "workspace_footprint_class": footprint,
        "assumptions": {
            "synthetic_only": True,
            "assumed_duration_minutes": duration,
            "assumed_energy_kwh": energy,
            "required_supervisor_interventions": interventions,
        },
        "evidence": {
            "checked_poses": 0,
            "physics_validated": False,
            "measured_capability": False,
        },
        "task": {
            "name": f"{variant_id} transfer",
            "objects": [
                {"name": "farm_tote_label", "intended_arm": "left_arm"},
                {"name": "inert_lab_carrier", "intended_arm": "right_arm"},
            ],
        },
        "frames": [
            {"index": 0, "event": None, "held_object": None},
            {"index": 1, "event": "grasp", "held_object": "farm_tote_label"},
            {"index": 2, "event": "release", "held_object": None},
            {"index": 3, "event": "grasp", "held_object": "inert_lab_carrier"},
            {"index": 4, "event": "release", "held_object": None},
            {"index": 5, "event": "human_review_required", "held_object": None},
        ],
    }


class VariantAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        self.contract = json.loads((ROOT / "examples/inert-transfer-variants.json").read_text(encoding="utf-8"))
        self.paths = {
            "robot_profile": self.workspace / "humanoid-robotics/robots/pocket-pal/profile.json",
            "variant_comparison": self.workspace / "machine-cad-agent/examples/variant-comparison-inert-transfer.json",
            "course_schedule": self.workspace / "uniStemCourseSimulators/content/courses/robotics/labs/humanoid-workspace.csv",
        }
        for path in self.paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.paths["robot_profile"].write_bytes((ROOT / "robots/pocket-pal/profile.json").read_bytes())
        self.paths["course_schedule"].write_text(
            "task_id,start_min,duration_min,zone,operator_class\n"
            "T01,0,60,A,human\n"
            "T02,45,60,A,humanoid-concept\n",
            encoding="utf-8",
        )
        self.source = {
            "schema": "pocket-pal-variant-comparison-concept/1",
            "concept_only": True,
            "physical_readiness": {
                "manufacturing_release": False,
                "physical_operation_authorized": False,
            },
            "evidence": {
                "checked_poses": 0,
                "physics_validated": False,
                "measured_capability": False,
                "hardware_tested": False,
            },
            "shared_task": {
                "task_id": "inert-carrier-variant-comparison",
                "objects": [
                    {"name": "farm_tote_label", "inert": True},
                    {"name": "inert_lab_carrier", "inert": True},
                ],
            },
            "variants": [
                _make_variant("manual_fixture", "manual_fixture", "bench_compact_manual", 15.0, 0.0, 1),
                _make_variant("stationary_arm", "fixed_arm", "fixed_pedestal_cell", 20.0, 0.4, 1),
                _make_variant("pocket_pal_humanoid", "humanoid", "mobile_biped_corridor_and_bench", 30.0, 1.0, 2),
            ],
        }
        self._write_source()
        for key, path in self.paths.items():
            self.contract["evidence"][key]["sha256"] = digest(path)

    def _write_source(self):
        self.paths["variant_comparison"].write_text(json.dumps(self.source), encoding="utf-8")
        self.contract["evidence"]["variant_comparison"]["sha256"] = digest(self.paths["variant_comparison"])

    def test_valid_three_variant_comparison_passes_with_zero_checked_poses(self):
        report = audit_variants(self.contract, self.workspace)
        self.assertEqual(report["schema"], "humanoid-robotics/variant-audit/1")
        self.assertEqual(report["status"], "eligible_for_simulated_comparison")
        self.assertEqual(report["blockers"], [])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertEqual(report["comparison_summary"]["variant_count"], 3)
        self.assertTrue(report["comparison_summary"]["all_checked_poses_zero"])
        self.assertEqual(report["comparison_summary"]["lowest_assumed_energy_variant"], "manual_fixture")
        self.assertEqual(report["comparison_summary"]["humanoid_vs_manual_duration_ratio"], 2.0)

    def test_tampered_sha256_blocks_before_parsing_variants(self):
        self.paths["variant_comparison"].write_text("{}", encoding="utf-8")
        report = audit_variants(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("evidence:variant_comparison:digest_mismatch", report["blockers"])
        self.assertEqual(report["variants"], [])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])

    def test_nonzero_checked_poses_fails_closed(self):
        self.source["variants"][2]["evidence"]["checked_poses"] = 4
        self._write_source()
        report = audit_variants(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("variant:pocket_pal_humanoid:checked_poses_nonzero", report["blockers"])

    def test_missing_human_review_or_non_inert_object_fails_closed(self):
        self.source["variants"][0]["frames"].pop()
        self._write_source()
        report = audit_variants(self.contract, self.workspace)
        self.assertIn("variant:manual_fixture:final_human_review_required", report["blockers"])

        bad_contract = copy.deepcopy(self.contract)
        bad_contract["objects"][0]["inert"] = False
        with self.assertRaisesRegex(TaskContractError, "inert must be true"):
            audit_variants(bad_contract, self.workspace)

    def test_manufacturing_release_true_in_source_blocks(self):
        self.source["physical_readiness"]["manufacturing_release"] = True
        self._write_source()
        report = audit_variants(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("variant_comparison:physical_boundary_missing", report["blockers"])
        self.assertFalse(report["manufacturing_release"])

    def test_cli_exit_status_for_valid_and_blocked(self):
        contract_path = self.workspace / "variants.json"
        contract_path.write_text(json.dumps(self.contract), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["audit-variants", str(contract_path), "--workspace", str(self.workspace)])
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "eligible_for_simulated_comparison")

        self.source["variants"][1]["evidence"]["checked_poses"] = 1
        self._write_source()
        contract_path.write_text(json.dumps(self.contract), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-variants", str(contract_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
