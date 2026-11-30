import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_reserve_margin
from humanoid_robotics.cli import main as cli_main


PROFILE_BYTES = b'{"profiles": "compound-stress"}\n'
ALT_PROFILE_BYTES = b'{"profiles": "equipment-support-stress"}\n'
ALT_PROFILE_ARTIFACT = "examples/compound-stress/equipment-support-stress.json"


def make_site(scenario, *, unserved_kwh, shortfall_ratio, unmet, first_shortfall,
              served_fraction=0.5):
    site = {
        "scenario": scenario,
        "shared_bus": {
            "spare_deliveries_enabled": False,
            "storage_capacity_kwh": 72.0,
            "storage_headroom_at_worst_interval_kwh": 33.81,
            "worst_interval_start_hour": 0.0,
            "minimum_storage_end_kwh": 0.0,
            "minimum_storage_start_hour": 12.0,
            "storage_overflow_kwh": 0.0,
            "first_unserved_hour": 12.0 if unserved_kwh > 0 else None,
            "unserved_kwh": unserved_kwh,
            "served_fraction": served_fraction,
        },
        "occupancy": {
            "first_service_loss_hour": {"rejection": 36.0, "scrubber": None, "treatment": 72.0},
            "first_thermal_ceiling_crossing_hour": 48.0,
            "first_thermal_floor_crossing_hour": None,
            "first_co2_ceiling_crossing_hour": None,
            "first_o2_floor_crossing_hour": None,
        },
        "autonomy": {"unmet": dict(unmet), "first_shortfall_hour": first_shortfall},
        "shortfall_ratio": shortfall_ratio,
    }
    if unserved_kwh > 0:
        site["power_coupled"] = {
            "water": {"unmet_l": 187.92, "first_shortfall_hour": 24.0, "final_stock_l": 0.0},
            "food": {"unmet_kg": 8.0, "first_shortfall_hour": 48.0, "final_stock_kg": 0.0},
            "air": {"first_co2_crossing_hour": None, "first_o2_crossing_hour": None,
                    "max_co2_kg": 0.0, "unscrubbed_co2_kg_from_power": 0.0},
            "thermal": {"first_temp_crossing_hour": 48.0, "max_temp_c": 51.25, "min_temp_c": 20.05,
                        "unrejected_heat_kwh_from_power": 0.0},
        }
    return site


class ReserveMarginAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        profile = self.workspace / "habitat-resource-sandbox/examples/compound-stress/shared-bus-profiles.json"
        profile.parent.mkdir(parents=True)
        profile.write_bytes(PROFILE_BYTES)
        self.profile_sha = hashlib.sha256(PROFILE_BYTES).hexdigest()
        self.document = self._make_document()

    def _make_document(self):
        return {
            "schema": "synthetic-habitat-reserve-margin/1",
            "source_schema": "synthetic-habitat-site-comparison/1",
            "days": 6,
            "duration_hours": 144,
            "shared_bus_profile_sha256": self.profile_sha,
            "sustainability": "not_assessed",
            "habitability_assessed": False,
            "physical_operation_authorized": False,
            "scope": {
                "status": "synthetic_reserve_margin_export",
                "note": "Descriptive reserve-margin bookkeeping derived from synthetic replays.",
            },
            "sites": [
                make_site("earth-humid-heatwave", unserved_kwh=240.315, shortfall_ratio=0.0,
                          unmet={"energy_kwh": 0.0, "water_l": 0.0, "food_kg": 0.0},
                          first_shortfall=None, served_fraction=0.7348438456827925),
                make_site("mars-dust-storm-sequel", unserved_kwh=542.91, shortfall_ratio=1.0,
                          unmet={"energy_kwh": 540.0, "water_l": 210.0, "food_kg": 14.5},
                          first_shortfall=12.0, served_fraction=0.34185547514274284),
                make_site("moon-extended-night", unserved_kwh=0.0, shortfall_ratio=1 / 3,
                          unmet={"energy_kwh": 504.0, "water_l": 0.0, "food_kg": 0.0},
                          first_shortfall=12.0, served_fraction=0.9),
            ],
        }

    def test_valid_document_flags_energy_constrained_sites_descriptively(self):
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertEqual(report["schema"], "humanoid-robotics/reserve-margin-audit/1")
        self.assertEqual(report["status"], "eligible_for_rehearsal_bookkeeping")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["site_count"], 3)
        self.assertEqual(report["energy_constrained_site_count"], 3)
        self.assertEqual(
            [site["energy_constrained"] for site in report["sites"]], [True, True, True])
        self.assertTrue(report["shared_bus_profile_pin"]["verified"])
        self.assertEqual(report["sustainability"], "not_assessed")
        self.assertFalse(report["habitability_assessed"])
        self.assertFalse(report["physical_operation_authorized"])

    def test_habitability_or_sustainability_claims_fail_closed(self):
        self.document["habitability_assessed"] = True
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("reserve_margin:habitability_assessed_must_be_false", report["blockers"])
        self.assertIn("claim_flag_true:$.habitability_assessed", report["blockers"])

        self.document = self._make_document()
        self.document["sustainability"] = "sustainable"
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertIn("reserve_margin:sustainability_must_be_not_assessed", report["blockers"])

    def test_shortfall_ratio_arithmetic_fails_closed(self):
        self.document["sites"][2]["shortfall_ratio"] = 1.0
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertIn("reserve_margin:sites[2]:shortfall_ratio_mismatch", report["blockers"])

    def test_profile_pin_and_boundary_flags_fail_closed(self):
        (self.workspace / "habitat-resource-sandbox/examples/compound-stress/shared-bus-profiles.json"
         ).write_bytes(b'{"profiles": "edited"}\n')
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("reserve_margin:shared_bus_profile_digest_mismatch", report["blockers"])
        self.assertFalse(report["shared_bus_profile_pin"]["verified"])

        self.document = self._make_document()
        self.document["sites"][0]["shared_bus"]["spare_deliveries_enabled"] = True
        self.document["physical_operation_authorized"] = True
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertIn("reserve_margin:sites[0]:spare_deliveries_must_be_disabled",
                      report["blockers"])
        self.assertIn("forbidden_true_flag:$.physical_operation_authorized", report["blockers"])
        self.assertFalse(report["physical_operation_authorized"])

    def test_missing_profile_fails_closed(self):
        (self.workspace / "habitat-resource-sandbox/examples/compound-stress/shared-bus-profiles.json"
         ).unlink()
        report = audit_reserve_margin(self.document, self.workspace)
        self.assertIn("reserve_margin:shared_bus_profile_missing", report["blockers"])

    def test_schema_errors_raise(self):
        with self.assertRaisesRegex(TaskContractError, "schema must be"):
            audit_reserve_margin({"schema": "unknown/1"}, self.workspace)

    def test_cli_exit_codes_and_determinism(self):
        document_path = self.workspace / "reserve-margin.json"
        document_path.write_text(json.dumps(self.document), encoding="utf-8")
        first = io.StringIO()
        with redirect_stdout(first):
            cli_main(["audit-reserve-margin", str(document_path), "--workspace", str(self.workspace)])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main(["audit-reserve-margin", str(document_path), "--workspace", str(self.workspace)])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue())["status"],
                         "eligible_for_rehearsal_bookkeeping")

        blocked = self._make_document()
        blocked["habitability_assessed"] = True
        document_path.write_text(json.dumps(blocked), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-reserve-margin", str(document_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)

        bad = copy.deepcopy(self.document)
        bad["schema"] = "unknown/1"
        bad_path = self.workspace / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-reserve-margin", str(bad_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 2)


    def _write_alt_profile(self):
        alt_profile = self.workspace / "habitat-resource-sandbox" / ALT_PROFILE_ARTIFACT
        alt_profile.parent.mkdir(parents=True, exist_ok=True)
        alt_profile.write_bytes(ALT_PROFILE_BYTES)
        return hashlib.sha256(ALT_PROFILE_BYTES).hexdigest()

    def test_explicit_alternate_profile_succeeds(self):
        alt_sha = self._write_alt_profile()
        alt_doc = self._make_document()
        alt_doc["shared_bus_profile_sha256"] = alt_sha
        report = audit_reserve_margin(alt_doc, self.workspace, profile_artifact=ALT_PROFILE_ARTIFACT)
        self.assertEqual(report["status"], "eligible_for_rehearsal_bookkeeping")
        self.assertEqual(report["blockers"], [])
        self.assertTrue(report["shared_bus_profile_pin"]["verified"])
        self.assertEqual(report["shared_bus_profile_pin"]["artifact"], ALT_PROFILE_ARTIFACT)
        self.assertEqual(report["shared_bus_profile_pin"]["expected_sha256"], alt_sha)
        self.assertEqual(report["shared_bus_profile_pin"]["actual_sha256"], alt_sha)
        self.assertEqual(report["sustainability"], "not_assessed")
        self.assertFalse(report["habitability_assessed"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertEqual(report["authorization"], "not_granted_descriptive_bookkeeping_only")

    def test_wrong_profile_digest_mismatch_fails_closed(self):
        alt_sha = self._write_alt_profile()
        alt_doc = self._make_document()
        alt_doc["shared_bus_profile_sha256"] = alt_sha

        stress_with_default = audit_reserve_margin(alt_doc, self.workspace)
        self.assertEqual(stress_with_default["status"], "blocked")
        self.assertEqual(
            stress_with_default["blockers"],
            ["reserve_margin:shared_bus_profile_digest_mismatch"],
        )
        self.assertFalse(stress_with_default["shared_bus_profile_pin"]["verified"])
        self.assertEqual(
            stress_with_default["shared_bus_profile_pin"]["artifact"],
            "examples/compound-stress/shared-bus-profiles.json",
        )

        canonical_with_alt = audit_reserve_margin(
            self.document, self.workspace, profile_artifact=ALT_PROFILE_ARTIFACT
        )
        self.assertEqual(canonical_with_alt["status"], "blocked")
        self.assertEqual(
            canonical_with_alt["blockers"],
            ["reserve_margin:shared_bus_profile_digest_mismatch"],
        )
        self.assertFalse(canonical_with_alt["shared_bus_profile_pin"]["verified"])
        self.assertEqual(
            canonical_with_alt["shared_bus_profile_pin"]["artifact"], ALT_PROFILE_ARTIFACT
        )

    def test_missing_alternate_profile_fails_closed(self):
        missing_artifact = "examples/compound-stress/missing-profile.json"
        report = audit_reserve_margin(
            self.document, self.workspace, profile_artifact=missing_artifact
        )
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["blockers"], ["reserve_margin:shared_bus_profile_missing"])
        self.assertFalse(report["shared_bus_profile_pin"]["verified"])
        self.assertIsNone(report["shared_bus_profile_pin"]["actual_sha256"])
        self.assertEqual(report["shared_bus_profile_pin"]["artifact"], missing_artifact)

    def test_profile_artifact_rejects_traversal_absolute_dot_empty_and_symlinks(self):
        invalid_paths = [
            "../outside.json",
            "examples/../../outside.json",
            "/tmp/profile.json",
            ".",
            "./examples/compound-stress/shared-bus-profiles.json",
            "examples/./compound-stress/shared-bus-profiles.json",
            "",
            "   ",
            "examples\\compound-stress\\shared-bus-profiles.json",
        ]
        for bad_path in invalid_paths:
            with self.subTest(profile_artifact=bad_path):
                with self.assertRaises(TaskContractError):
                    audit_reserve_margin(self.document, self.workspace, profile_artifact=bad_path)

        habitat_root = self.workspace / "habitat-resource-sandbox"
        direct_symlink = habitat_root / "examples/compound-stress/profile-link.json"
        direct_symlink.symlink_to(habitat_root / "examples/compound-stress/shared-bus-profiles.json")
        with self.assertRaises(TaskContractError):
            audit_reserve_margin(
                self.document,
                self.workspace,
                profile_artifact="examples/compound-stress/profile-link.json",
            )

        dir_symlink = habitat_root / "examples/symlink-compound"
        dir_symlink.symlink_to(habitat_root / "examples/compound-stress")
        with self.assertRaises(TaskContractError):
            audit_reserve_margin(
                self.document,
                self.workspace,
                profile_artifact="examples/symlink-compound/shared-bus-profiles.json",
            )

    def test_cli_explicit_shared_bus_profile_exit_codes_and_determinism(self):
        alt_sha = self._write_alt_profile()
        alt_doc = self._make_document()
        alt_doc["shared_bus_profile_sha256"] = alt_sha
        doc_path = self.workspace / "equipment-reserve-margin.json"
        doc_path.write_text(json.dumps(alt_doc), encoding="utf-8")

        first = io.StringIO()
        with redirect_stdout(first):
            cli_main([
                "audit-reserve-margin",
                str(doc_path),
                "--workspace",
                str(self.workspace),
                "--shared-bus-profile",
                ALT_PROFILE_ARTIFACT,
            ])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main([
                "audit-reserve-margin",
                str(doc_path),
                "--workspace",
                str(self.workspace),
                "--shared-bus-profile",
                ALT_PROFILE_ARTIFACT,
            ])
        self.assertEqual(first.getvalue(), second.getvalue())
        passed = json.loads(first.getvalue())
        self.assertEqual(passed["status"], "eligible_for_rehearsal_bookkeeping")
        self.assertTrue(passed["shared_bus_profile_pin"]["verified"])
        self.assertEqual(passed["shared_bus_profile_pin"]["artifact"], ALT_PROFILE_ARTIFACT)
        self.assertEqual(passed["sustainability"], "not_assessed")
        self.assertFalse(passed["habitability_assessed"])
        self.assertFalse(passed["physical_operation_authorized"])

        blocked_out = io.StringIO()
        with redirect_stdout(blocked_out), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-reserve-margin", str(doc_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)
        blocked = json.loads(blocked_out.getvalue())
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["blockers"], ["reserve_margin:shared_bus_profile_digest_mismatch"])

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main([
                "audit-reserve-margin",
                str(doc_path),
                "--workspace",
                str(self.workspace),
                "--shared-bus-profile",
                "../escape.json",
            ])
        self.assertEqual(raised.exception.code, 2)

    def test_live_equipment_support_reserve_margin_example(self):
        repo_root = Path(__file__).resolve().parents[1]
        live_workspace = repo_root.parent
        example_path = repo_root / "examples/equipment-support-reserve-margin-check.json"
        stress_profile = live_workspace / "habitat-resource-sandbox" / ALT_PROFILE_ARTIFACT
        if not example_path.is_file() or not stress_profile.is_file():
            self.skipTest("live equipment-support example or sibling habitat profile unavailable")

        default_out = io.StringIO()
        with redirect_stdout(default_out), self.assertRaises(SystemExit) as raised:
            cli_main([
                "audit-reserve-margin",
                str(example_path),
                "--workspace",
                str(live_workspace),
            ])
        self.assertEqual(raised.exception.code, 1)
        default_report = json.loads(default_out.getvalue())
        self.assertEqual(default_report["status"], "blocked")
        self.assertEqual(
            default_report["blockers"],
            ["reserve_margin:shared_bus_profile_digest_mismatch"],
        )

        explicit_first = io.StringIO()
        with redirect_stdout(explicit_first):
            cli_main([
                "audit-reserve-margin",
                str(example_path),
                "--workspace",
                str(live_workspace),
                "--shared-bus-profile",
                ALT_PROFILE_ARTIFACT,
            ])
        explicit_second = io.StringIO()
        with redirect_stdout(explicit_second):
            cli_main([
                "audit-reserve-margin",
                str(example_path),
                "--workspace",
                str(live_workspace),
                "--shared-bus-profile",
                ALT_PROFILE_ARTIFACT,
            ])
        self.assertEqual(explicit_first.getvalue(), explicit_second.getvalue())
        explicit_report = json.loads(explicit_first.getvalue())
        self.assertEqual(explicit_report["status"], "eligible_for_rehearsal_bookkeeping")
        self.assertEqual(explicit_report["blockers"], [])
        self.assertTrue(explicit_report["shared_bus_profile_pin"]["verified"])
        self.assertEqual(explicit_report["shared_bus_profile_pin"]["artifact"], ALT_PROFILE_ARTIFACT)
        self.assertEqual(explicit_report["sustainability"], "not_assessed")
        self.assertFalse(explicit_report["habitability_assessed"])
        self.assertFalse(explicit_report["physical_operation_authorized"])


if __name__ == "__main__":
    unittest.main()
