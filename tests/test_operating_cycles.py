"""Consumer-side tests for the bounded operating-cycles bookkeeping audit.

The reviewed export, the component-manifest bytes and the work-breakdown register
are read in place, read-only, from the repository example and the sibling
archives/repositories that produced them; every tampered copy is written to a
temporary directory only.
"""

import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_operating_cycles
from humanoid_robotics.cli import main as cli_main


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = REPO_ROOT.parent
CYCLES_PATH = REPO_ROOT / "examples/operating-cycles-reviewed.json"
MANIFEST_PATH = (
    WORKSPACE / "habitat-portfolio-2026-11-28/habitat-example/inputs/component-manifest.json"
)
WORK_BREAKDOWN_PATH = (
    WORKSPACE / "open-construction-equipment/projects/bunker01/construction/work-breakdown.csv"
)
HAS_SIBLING_INPUTS = MANIFEST_PATH.is_file() and WORK_BREAKDOWN_PATH.is_file()

CYCLES_SHA256 = "4925d70bdecb347d9079e073f4c6536a42a0629292e3c41821fb5fb01f0cc8cf"
MANIFEST_SHA256 = "e295a1fd6c7e1519a96bbef4bf86736b5f6d16b393f0f9151eaa8df93b44c736"
WORK_BREAKDOWN_SHA256 = "cf947580ca0de2af7fcd5bb8bd50c53f299ec4b19c09cc718cbb4979d30cbd06"


@unittest.skipUnless(
    HAS_SIBLING_INPUTS,
    "sibling portfolio inputs (habitat-portfolio-2026-11-28, open-construction-equipment) are required",
)
class OperatingCyclesAuditTests(unittest.TestCase):
    """Reproduce the reviewed pass case plus tamper, missing-input and stability checks."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.document = json.loads(CYCLES_PATH.read_text(encoding="utf-8"))

    def _write_document(self, document, name="tampered-cycles.json"):
        path = self.root / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def _audit(self, document, *, register=True, name="tampered-cycles.json"):
        path = self._write_document(document, name=name)
        register_path = WORK_BREAKDOWN_PATH if register else None
        return audit_operating_cycles(path, MANIFEST_PATH, register_path)

    def _assert_blocked(self, report, reason):
        self.assertEqual(report["schema"], "humanoid-robotics/operating-cycles-audit/1")
        self.assertEqual(report["status"], "blocked", report)
        self.assertTrue(
            any(reason in blocker for blocker in report["blockers"]),
            f"{reason!r} not in {report['blockers']}",
        )
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertTrue(report["human_review_required"])

    def test_reviewed_export_passes_against_supplied_manifest_bytes(self):
        digests_before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (CYCLES_PATH, MANIFEST_PATH, WORK_BREAKDOWN_PATH)
        }
        report = audit_operating_cycles(CYCLES_PATH, MANIFEST_PATH, WORK_BREAKDOWN_PATH)
        digests_after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (CYCLES_PATH, MANIFEST_PATH, WORK_BREAKDOWN_PATH)
        }
        self.assertEqual(digests_before, digests_after)
        self.assertEqual(digests_before[CYCLES_PATH], CYCLES_SHA256)
        self.assertEqual(digests_before[MANIFEST_PATH], MANIFEST_SHA256)
        self.assertEqual(digests_before[WORK_BREAKDOWN_PATH], WORK_BREAKDOWN_SHA256)

        self.assertEqual(report["schema"], "humanoid-robotics/operating-cycles-audit/1")
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["scope"], "simulation_only")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["cycles_sha256"], CYCLES_SHA256)
        self.assertEqual(report["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(report["work_breakdown_sha256"], WORK_BREAKDOWN_SHA256)
        self.assertEqual(report["days"], 7)
        self.assertEqual(report["daily_row_count"], 7)
        self.assertEqual(report["work_package_count"], 3)
        self.assertEqual(
            report["cumulative_operating_energy"],
            {
                "modeled_cumulative_operating_hours": 11.700003,
                "modeled_cumulative_delivered_kwh": 52.799999,
                "modeled_cumulative_charger_input_kwh": 58.666664,
            },
        )
        pin = report["component_manifest_pin"]
        self.assertEqual(pin["export_id"], "BUNKER-01-COMPONENT-MANIFEST")
        self.assertEqual(pin["expected_sha256"], MANIFEST_SHA256)
        self.assertEqual(pin["actual_sha256"], MANIFEST_SHA256)
        self.assertTrue(pin["verified"])
        window = report["charging_window_assumptions"]
        self.assertEqual(window["window_label"], "SYNTHETIC-DAYTIME-PV-WINDOW")
        self.assertEqual(window["charger_input_kw"], 3.3)
        self.assertTrue(window["fits_single_daily_window"])
        rollup = report["human_gate_rollup"]
        self.assertEqual(rollup["human_gates_total"], 15)
        self.assertEqual(rollup["human_gates_resolved"], 0)
        self.assertTrue(rollup["all_human_gates_unresolved"])
        self.assertEqual(
            rollup["unresolved_gate_ids"],
            [f"BG-{index:03d}" for index in range(1, 16)],
        )
        self.assertEqual(
            report["work_package_linkage"],
            {"status": "not_declared", "declared": [], "register_supplied": True,
             "register_package_count": 22},
        )
        self.assertFalse(report["one_time_construction_energy_included"])
        self.assertFalse(report["construction_energy_ledger_mutated"])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertTrue(report["human_review_required"])

    def test_pass_without_register_supplied_is_allowed_when_no_linkage_declared(self):
        report = audit_operating_cycles(CYCLES_PATH, MANIFEST_PATH)
        self.assertEqual(report["status"], "pass", report)
        self.assertIsNone(report["work_breakdown_sha256"])
        self.assertFalse(report["work_package_linkage"]["register_supplied"])
        self.assertEqual(report["work_package_linkage"]["status"], "not_declared")

    def test_reviewed_example_bytes_match_the_reviewed_export_digest(self):
        self.assertEqual(hashlib.sha256(CYCLES_PATH.read_bytes()).hexdigest(), CYCLES_SHA256)
        self.assertEqual(self.document["schema"], "open-construction-equipment/operating-cycles/1")

    # Optional workPackageId linkage: verified when resolvable, explicit blocker otherwise.

    def test_declared_work_package_linkage_verifies_against_register(self):
        document = copy.deepcopy(self.document)
        document["work_package_recurring_totals"][0]["workPackageId"] = "BW-007"
        report = self._audit(document)
        self.assertEqual(report["status"], "pass", report)
        linkage = report["work_package_linkage"]
        self.assertEqual(linkage["status"], "verified")
        self.assertEqual(linkage["register_supplied"], True)
        self.assertEqual(linkage["register_package_count"], 22)
        self.assertEqual(
            linkage["declared"],
            [{"path": "$.work_package_recurring_totals[0].workPackageId",
              "work_package_id": "BW-007"}],
        )

    def test_unknown_work_package_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["work_package_recurring_totals"][1]["workPackageId"] = "BW-999"
        self._assert_blocked(
            self._audit(document),
            "work package BW-999 is absent from the supplied work-breakdown register",
        )

    def test_declared_work_package_without_register_is_rejected_as_uncheckable(self):
        document = copy.deepcopy(self.document)
        document["work_package_recurring_totals"][0]["workPackageId"] = "BW-007"
        self._assert_blocked(
            self._audit(document, register=False),
            "no work-breakdown register was supplied",
        )

    def test_malformed_work_package_identifier_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["work_package_recurring_totals"][0]["workPackageId"] = "bw-7"
        self._assert_blocked(self._audit(document), "workPackageId must match BW-###")

    # Human gates must all stay UNRESOLVED; any resolution fails closed.

    def test_resolved_gate_count_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["human_gates_resolved"] = 1
        self._assert_blocked(
            self._audit(document), "human_gates_resolved must stay 0")

    def test_unresolved_rollup_flag_false_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["all_human_gates_unresolved"] = False
        self._assert_blocked(
            self._audit(document), "all_human_gates_unresolved must stay true")

    def test_missing_gate_identifier_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["unresolved_human_gate_ids"].remove("BG-015")
        self._assert_blocked(
            self._audit(document), "must carry all 15 BG-* gates UNRESOLVED")

    def test_tampered_gate_total_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["human_gates_total"] = 14
        self._assert_blocked(
            self._audit(document), "human_gates_total must be 15")

    # One-time construction energy must never enter the recurring operating ledger.

    def test_construction_ledger_mutation_flag_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["cumulative_operating_energy"]["construction_energy_ledger_mutated"] = True
        self._assert_blocked(self._audit(document), "construction flag true at")

    def test_top_level_construction_inclusion_flag_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["one_time_construction_energy_included"] = True
        self._assert_blocked(
            self._audit(document), "one_time_construction_energy_included must be false")

    def test_construction_energy_value_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["cumulative_operating_energy"]["construction_energy_kwh"] = 500.0
        self._assert_blocked(self._audit(document), "construction energy value at")

    def test_ledger_scope_drift_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["cumulative_operating_energy"]["ledger_scope"] = "CONSTRUCTION_INCLUDED"
        self._assert_blocked(self._audit(document), "ledger_scope must be")

    # Component-manifest pin bytes.

    def test_tampered_manifest_bytes_are_rejected(self):
        tampered = self.root / "tampered-manifest.json"
        tampered.write_bytes(MANIFEST_PATH.read_bytes() + b"\n")
        report = audit_operating_cycles(CYCLES_PATH, tampered, WORK_BREAKDOWN_PATH)
        self._assert_blocked(report, "component_manifest_pin digest does not match the supplied manifest bytes")
        self.assertEqual(report["cycles_sha256"], CYCLES_SHA256)

    def test_tampered_pin_digest_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["component_manifest_pin"]["sha256"] = "0" * 64
        self._assert_blocked(
            self._audit(document), "component_manifest_pin digest does not match")

    # Ledger and work-package arithmetic.

    def test_cumulative_delivered_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["daily_operating_ledger"][3]["cumulative_delivered_kwh"] += 5.0
        self._assert_blocked(
            self._audit(document), "day 4: cumulative delivered energy does not reconcile")

    def test_charger_input_efficiency_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["daily_operating_ledger"][0]["modeled_charger_input_kwh"] = 1.0
        self._assert_blocked(
            self._audit(document), "charger input does not reconcile with charging efficiency")

    def test_day_order_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["daily_operating_ledger"][1]["day_index"] = 3
        self._assert_blocked(self._audit(document), "day_index must be 2")

    def test_day_count_disagreement_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["days"] = 6
        self._assert_blocked(
            self._audit(document), "daily_operating_ledger must contain exactly one row per day")

    def test_cumulative_day_count_disagreement_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["cumulative_operating_energy"]["day_count"] = 6
        self._assert_blocked(
            self._audit(document), "day_count must equal days")

    def test_package_cumulative_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["work_package_recurring_totals"][0]["modeled_cumulative_energy_kwh"] = 1.0
        self._assert_blocked(
            self._audit(document), "cumulative energy must equal daily energy times days")

    def test_package_row_inconsistency_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["work_package_recurring_totals"][0]["modeled_daily_energy_kwh"] = 9.9
        self._assert_blocked(
            self._audit(document), "cumulative energy must equal daily energy times days")

    def test_package_totals_disagreement_is_rejected(self):
        document = copy.deepcopy(self.document)
        row = document["work_package_recurring_totals"][0]
        row["modeled_daily_energy_kwh"] = 9.9
        row["modeled_cumulative_energy_kwh"] = 69.3
        self._assert_blocked(
            self._audit(document),
            "work_package_recurring_totals daily energy does not reconcile with the cumulative ledger",
        )

    def test_rollup_days_reviewed_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["days_reviewed"] = 6
        self._assert_blocked(self._audit(document), "days_reviewed must equal days")

    # Charging-window assumptions must be present and reconcile.

    def test_missing_charging_window_is_rejected(self):
        document = copy.deepcopy(self.document)
        del document["charging_window_assumptions"]
        self._assert_blocked(
            self._audit(document), "charging_window_assumptions: expected object")

    def test_window_capacity_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["charging_window_assumptions"]["window_max_input_kwh"] = 20.0
        self._assert_blocked(
            self._audit(document), "window_max_input_kwh does not reconcile")

    def test_window_utilization_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["charging_window_assumptions"]["daily_window_utilization_fraction"] = 0.5
        self._assert_blocked(
            self._audit(document),
            "daily_window_utilization_fraction does not reconcile with the daily charger input",
        )

    def test_window_fit_flag_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["charging_window_assumptions"]["fits_single_daily_window"] = False
        self._assert_blocked(
            self._audit(document), "fits_single_daily_window does not reconcile")

    # Missing inputs are recorded and deferred; no verdict is fabricated.

    def test_absent_cycles_document_is_recorded_and_deferred(self):
        report = audit_operating_cycles(
            self.root / "absent-cycles.json", MANIFEST_PATH, WORK_BREAKDOWN_PATH)
        self.assertEqual(report["schema"], "humanoid-robotics/operating-cycles-audit/1")
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["cycles"])
        self.assertEqual(report["blockers"], ["operating_cycles:cycles_missing"])
        self.assertNotIn("days", report)
        self.assertNotIn("cycles_sha256", report)
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertTrue(report["human_review_required"])

    def test_absent_manifest_is_recorded_and_deferred(self):
        report = audit_operating_cycles(
            CYCLES_PATH, self.root / "absent-manifest.json", WORK_BREAKDOWN_PATH)
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["manifest"])
        self.assertEqual(report["blockers"], ["operating_cycles:manifest_missing"])

    def test_absent_work_breakdown_is_recorded_and_deferred(self):
        report = audit_operating_cycles(
            CYCLES_PATH, MANIFEST_PATH, self.root / "absent-register.csv")
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["work_breakdown"])
        self.assertEqual(report["blockers"], ["operating_cycles:work_breakdown_missing"])

    def test_all_absent_inputs_are_all_recorded(self):
        report = audit_operating_cycles(
            self.root / "absent-cycles.json",
            self.root / "absent-manifest.json",
            self.root / "absent-register.csv",
        )
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["cycles", "manifest", "work_breakdown"])
        self.assertEqual(
            report["blockers"],
            ["operating_cycles:cycles_missing", "operating_cycles:manifest_missing",
             "operating_cycles:work_breakdown_missing"],
        )
        self.assertEqual([row["present"] for row in report["inputs"]], [False, False, False])

    # Malformed inputs cannot be audited and raise the shared contract error.

    def test_malformed_cycles_json_raises_contract_error(self):
        path = self.root / "malformed.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "operating-cycles document is not valid JSON"):
            audit_operating_cycles(path, MANIFEST_PATH, WORK_BREAKDOWN_PATH)

    def test_duplicate_json_keys_raise_contract_error(self):
        path = self.root / "duplicate.json"
        path.write_text('{"schema": "open-construction-equipment/operating-cycles/1", '
                        '"schema": "again"}', encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "duplicate JSON key: schema"):
            audit_operating_cycles(path, MANIFEST_PATH, WORK_BREAKDOWN_PATH)

    def test_invalid_json_constant_raises_contract_error(self):
        path = self.root / "constant.json"
        path.write_text('{"schema": NaN}', encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "invalid JSON constant: NaN"):
            audit_operating_cycles(path, MANIFEST_PATH, WORK_BREAKDOWN_PATH)

    def test_register_without_id_column_raises_contract_error(self):
        register = self.root / "no-id-register.csv"
        register.write_text("name,value\nalpha,1\n", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "work-breakdown register has no id column"):
            audit_operating_cycles(CYCLES_PATH, MANIFEST_PATH, register)

    # Byte-stability and CLI behavior.

    def test_repeated_audits_are_byte_stable(self):
        first = audit_operating_cycles(CYCLES_PATH, MANIFEST_PATH, WORK_BREAKDOWN_PATH)
        second = audit_operating_cycles(CYCLES_PATH, MANIFEST_PATH, WORK_BREAKDOWN_PATH)
        self.assertEqual(
            json.dumps(first, indent=2, allow_nan=False),
            json.dumps(second, indent=2, allow_nan=False),
        )
        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["human_gates_resolved"] = 1
        first = self._audit(document, name="blocked-a.json")
        second = self._audit(document, name="blocked-b.json")
        self.assertEqual(
            json.dumps(first, indent=2, allow_nan=False),
            json.dumps(second, indent=2, allow_nan=False),
        )

    def test_cli_exit_codes_and_determinism(self):
        first = io.StringIO()
        with redirect_stdout(first):
            cli_main(["audit-operating-cycles", str(CYCLES_PATH), str(MANIFEST_PATH),
                      "--work-breakdown", str(WORK_BREAKDOWN_PATH)])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main(["audit-operating-cycles", str(CYCLES_PATH), str(MANIFEST_PATH),
                      "--work-breakdown", str(WORK_BREAKDOWN_PATH)])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue())["status"], "pass")

        document = copy.deepcopy(self.document)
        document["human_gate_rollup"]["human_gates_resolved"] = 1
        blocked_path = self._write_document(document, name="blocked-cycles.json")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-operating-cycles", str(blocked_path), str(MANIFEST_PATH),
                      "--work-breakdown", str(WORK_BREAKDOWN_PATH)])
        self.assertEqual(raised.exception.code, 1)

        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-operating-cycles", str(self.root / "absent.json"),
                      str(MANIFEST_PATH)])
        self.assertEqual(raised.exception.code, 1)

        malformed_path = self.root / "malformed.json"
        malformed_path.write_text("{not json", encoding="utf-8")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as raised:
            cli_main(["audit-operating-cycles", str(malformed_path), str(MANIFEST_PATH)])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
