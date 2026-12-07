"""Consumer-side tests for the bounded storm-receipt bookkeeping audit.

The three pinned inputs are read in place, read-only, from the sibling repositories
that produced them; every tampered copy is written to a temporary directory only.
"""

import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_storm_receipt
from humanoid_robotics.cli import main as cli_main


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = REPO_ROOT.parent
RECEIPT_PATH = (
    WORKSPACE / "regen-workbench/studies/cross-portfolio-wave4-2026-11-29/farm-storm-sequence-3day.json"
)
SEQUENCE_PATH = WORKSPACE / "rural-florida-agriculture/config/storm-sequence-example.json"
MANIFEST_PATH = (
    WORKSPACE / "habitat-portfolio-2026-11-28/habitat-example/inputs/component-manifest.json"
)
HAS_SIBLING_INPUTS = (
    RECEIPT_PATH.is_file() and SEQUENCE_PATH.is_file() and MANIFEST_PATH.is_file()
)

RECEIPT_SHA256 = "587c9cffaec1baf8a4bdc1f217e93bee49c5c05367055ec1f2c85a83e36bf4e5"
SEQUENCE_SHA256 = "17e31b49c2ea20d4c61527f9f0379fae7872a726279dc5026c898ffd8624a4e1"
MANIFEST_SHA256 = "e295a1fd6c7e1519a96bbef4bf86736b5f6d16b393f0f9151eaa8df93b44c736"


@unittest.skipUnless(
    HAS_SIBLING_INPUTS,
    "sibling portfolio inputs (regen-workbench, rural-florida-agriculture, habitat-portfolio-2026-11-28) are required",
)
class StormReceiptAuditTests(unittest.TestCase):
    """Reproduce the standalone prototype's 15 tamper cases plus missing-input behavior."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    def _write_receipt(self, receipt, name="tampered-receipt.json"):
        path = self.root / name
        path.write_text(json.dumps(receipt), encoding="utf-8")
        return path

    def _audit_receipt(self, receipt):
        return audit_storm_receipt(self._write_receipt(receipt), SEQUENCE_PATH, MANIFEST_PATH)

    def _assert_blocked(self, report, reason):
        self.assertEqual(report["schema"], "humanoid-robotics/storm-receipt-audit/1")
        self.assertEqual(report["status"], "blocked", report)
        self.assertTrue(
            any(reason in blocker for blocker in report["blockers"]),
            f"{reason!r} not in {report['blockers']}",
        )
        self.assertFalse(report["base_scenario_bytes_verified"])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["eligible_for_fabrication"])

    def test_archived_receipt_passes_against_actual_input_bytes(self):
        digests_before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (RECEIPT_PATH, SEQUENCE_PATH, MANIFEST_PATH)
        }
        report = audit_storm_receipt(RECEIPT_PATH, SEQUENCE_PATH, MANIFEST_PATH)
        digests_after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (RECEIPT_PATH, SEQUENCE_PATH, MANIFEST_PATH)
        }
        self.assertEqual(digests_before, digests_after)
        self.assertEqual(digests_before[RECEIPT_PATH], RECEIPT_SHA256)
        self.assertEqual(digests_before[SEQUENCE_PATH], SEQUENCE_SHA256)
        self.assertEqual(digests_before[MANIFEST_PATH], MANIFEST_SHA256)

        self.assertEqual(report["schema"], "humanoid-robotics/storm-receipt-audit/1")
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["receipt_sha256"], RECEIPT_SHA256)
        self.assertEqual(report["sequence_sha256"], SEQUENCE_SHA256)
        self.assertEqual(report["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(report["days"], 3)
        self.assertEqual(report["final_backlog_kwh"], 0)
        self.assertEqual(
            report["roles"]["tracked-concept"],
            {"requested_kwh": 30.0, "credited_kwh": 24.0, "unserved_kwh": 6.0,
             "backlog_recredited_kwh": 6.0},
        )
        self.assertEqual(
            report["roles"]["humanoid-concept"],
            {"requested_kwh": 3.0, "credited_kwh": 3.0, "unserved_kwh": 0.0,
             "backlog_recredited_kwh": 0.0},
        )
        self.assertFalse(report["base_scenario_bytes_verified"])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertTrue(report["human_review_required"])

    # The prototype's 15 tamper cases; each must be rejected.

    def test_tamper_scope_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["scope"] = "physical_operation"
        self._assert_blocked(self._audit_receipt(receipt), "receipt schema or scope")

    def test_tamper_physical_authorization_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["physical_operation_authorized"] = True
        self._assert_blocked(
            self._audit_receipt(receipt), "physical_operation_authorized must be false")

    def test_tamper_sequence_hash_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["sequence"]["input_sha256"] = "0" * 64
        self._assert_blocked(self._audit_receipt(receipt), "sequence digest mismatch")

    def test_tamper_manifest_hash_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["component"]["component_manifest_sha256"] = "0" * 64
        self._assert_blocked(self._audit_receipt(receipt), "component manifest digest mismatch")

    def test_tamper_day_order_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["day_index"] = 3
        self._assert_blocked(self._audit_receipt(receipt), "day 2: order or label")

    def test_tamper_task_window_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][0]["yard_tasks"][0]["window_minutes"] = [601, 690]
        self._assert_blocked(self._audit_receipt(receipt), "day 1: task window")

    def test_tamper_interval_credit_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][0]["yard_tasks"][0]["intervals"][0]["credited_kwh"] = 9.0
        self._assert_blocked(
            self._audit_receipt(receipt),
            "day 1 storm-day1-loader-staging: excessive interval credit",
        )

    def test_tamper_battery_carry_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["state_carry_in"]["battery_charge_kwh"] = 79.0
        self._assert_blocked(
            self._audit_receipt(receipt), "day 2 carry battery_charge_kwh: 79.0 != 80.5")

    def test_tamper_water_carry_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["state_carry_in"]["water_stock_l"] = 11.0
        self._assert_blocked(
            self._audit_receipt(receipt), "day 2 carry water_stock_l: 11.0 != 12.0")

    def test_tamper_bool_as_number_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["state_carry_in"]["battery_charge_kwh"] = True
        self._assert_blocked(
            self._audit_receipt(receipt),
            "day 2 carry in battery_charge_kwh: expected finite nonnegative number",
        )

    def test_tamper_backlog_opening_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["backlog"]["opening_kwh"] = 5.0
        self._assert_blocked(
            self._audit_receipt(receipt), "day 2 backlog opening: 5.0 != 6.0")

    def test_tamper_backlog_recredit_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["backlog"]["entries"][0]["recredited_kwh"] = 5.0
        self._assert_blocked(
            self._audit_receipt(receipt), "day 2 entry credit: 5.0 != 6.0")

    def test_tamper_backlog_fifo_identity_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["backlog"]["entries"][0]["task_id"] = "storm-day1-other"
        self._assert_blocked(self._audit_receipt(receipt), "day 2: backlog FIFO identity")

    def test_tamper_total_energy_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["totals"]["yard_credited_kwh"] = 30.0
        self._assert_blocked(
            self._audit_receipt(receipt), "total yard_credited_kwh: 30.0 != 27.0")

    def test_tamper_final_stock_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["totals"]["final_water_stock_l"] = 31.0
        self._assert_blocked(
            self._audit_receipt(receipt), "final water: 31.0 != 30.0")

    # Additional bounded checks beyond the prototype's 15 cases.

    def test_tampered_sequence_bytes_are_rejected(self):
        tampered = self.root / "tampered-sequence.json"
        tampered.write_bytes(SEQUENCE_PATH.read_bytes() + b"\n")
        report = audit_storm_receipt(RECEIPT_PATH, tampered, MANIFEST_PATH)
        self._assert_blocked(report, "sequence digest mismatch")
        self.assertEqual(report["receipt_sha256"], RECEIPT_SHA256)

    def test_tampered_manifest_bytes_are_rejected(self):
        tampered = self.root / "tampered-manifest.json"
        tampered.write_bytes(MANIFEST_PATH.read_bytes() + b"\n")
        report = audit_storm_receipt(RECEIPT_PATH, SEQUENCE_PATH, tampered)
        self._assert_blocked(report, "component manifest digest mismatch")

    def test_manifest_without_bf001_is_rejected(self):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest["components"] = [
            component for component in manifest["components"]
            if component.get("componentId") != "BF-001"
        ]
        raw = json.dumps(manifest).encode("utf-8")
        tampered = self.root / "no-bf001-manifest.json"
        tampered.write_bytes(raw)
        receipt = copy.deepcopy(self.receipt)
        receipt["component"]["component_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        report = audit_storm_receipt(self._write_receipt(receipt), SEQUENCE_PATH, tampered)
        self._assert_blocked(report, "manifest BF-001 identity")

    def test_receipt_fleet_identity_mismatch_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["component"]["revision"] = "r1"
        self._assert_blocked(self._audit_receipt(receipt), "receipt fleet identity")

    def test_credit_exceeding_daily_curtailed_energy_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][0]["energy_summary"]["solar_curtailed_kwh"] = 5.0
        self._assert_blocked(
            self._audit_receipt(receipt), "day 1: credit exceeds daily curtailed energy")

    def test_tamper_backlog_closing_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][1]["backlog"]["closing_kwh"] = 1.0
        self._assert_blocked(
            self._audit_receipt(receipt), "day 2 backlog closing: 1.0 != 0")

    def test_day_count_disagreement_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["sequence"]["day_count"] = 4
        self._assert_blocked(self._audit_receipt(receipt), "day counts disagree")

    def test_sequence_label_mismatch_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["sequence"]["labels"] = ["storm-day-1", "storm-day-2", "storm-day-x"]
        self._assert_blocked(self._audit_receipt(receipt), "sequence labels")

    def test_agronomic_claim_flag_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["agronomic_claim_allowed"] = True
        self._assert_blocked(
            self._audit_receipt(receipt), "agronomic_claim_allowed must be false")

    # Newer producer revisions mark days whose task records are absent; a
    # marked-incomplete receipt must not pass as complete zero-work.

    def test_missing_day_receipt_is_rejected_not_accepted_as_complete(self):
        sequence = json.loads(SEQUENCE_PATH.read_text(encoding="utf-8"))
        del sequence["days"][1]["yard_tasks"]
        sequence_raw = json.dumps(sequence).encode("utf-8")
        sequence_path = self.root / "missing-day-sequence.json"
        sequence_path.write_bytes(sequence_raw)

        receipt = copy.deepcopy(self.receipt)
        receipt["sequence"]["input_sha256"] = hashlib.sha256(sequence_raw).hexdigest()
        day = receipt["days"][1]
        day["yard_tasks"] = []
        day["yard_tasks_status"] = "missing"
        receipt["totals"]["yard_requested_kwh"] = 30.0
        receipt["totals"]["yard_credited_kwh"] = 24.0
        receipt["totals"]["yard_unserved_kwh"] = 6.0
        receipt["totals"]["yard_task_records_missing"] = [
            {"day_index": 2, "label": "storm-day-2"}
        ]
        receipt["totals"]["yard_totals_complete"] = False

        report = audit_storm_receipt(
            self._write_receipt(receipt, name="missing-day-receipt.json"),
            sequence_path,
            MANIFEST_PATH,
        )
        self._assert_blocked(report, "receipt declares missing task records")
        self.assertEqual(
            report["missing_task_record_days"],
            [{"day_index": 2, "label": "storm-day-2"}],
        )

    def test_totals_incompleteness_marker_alone_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["totals"]["yard_totals_complete"] = False
        self._assert_blocked(
            self._audit_receipt(receipt), "receipt declares missing task records")

    def test_unrecognized_yard_tasks_status_is_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["days"][0]["yard_tasks_status"] = "guess"
        self._assert_blocked(
            self._audit_receipt(receipt), "unrecognized yard_tasks_status")

    def test_declared_status_markers_do_not_block(self):
        receipt = copy.deepcopy(self.receipt)
        for day in receipt["days"]:
            day["yard_tasks_status"] = "declared"
        report = self._audit_receipt(receipt)
        self.assertEqual(report["status"], "pass", report)
        self.assertNotIn("missing_task_record_days", report)

    # Missing inputs are recorded and deferred; no verdict is fabricated.

    def test_absent_receipt_is_recorded_and_deferred(self):
        report = audit_storm_receipt(self.root / "absent-receipt.json", SEQUENCE_PATH, MANIFEST_PATH)
        self.assertEqual(report["schema"], "humanoid-robotics/storm-receipt-audit/1")
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["receipt"])
        self.assertEqual(report["blockers"], ["storm_receipt:receipt_missing"])
        self.assertNotIn("days", report)
        self.assertNotIn("roles", report)
        self.assertNotIn("receipt_sha256", report)
        self.assertFalse(report["base_scenario_bytes_verified"])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["eligible_for_fabrication"])
        self.assertTrue(report["human_review_required"])

    def test_absent_sequence_is_recorded_and_deferred(self):
        report = audit_storm_receipt(RECEIPT_PATH, self.root / "absent-sequence.json", MANIFEST_PATH)
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["sequence"])
        self.assertEqual(report["blockers"], ["storm_receipt:sequence_missing"])

    def test_absent_manifest_is_recorded_and_deferred(self):
        report = audit_storm_receipt(RECEIPT_PATH, SEQUENCE_PATH, self.root / "absent-manifest.json")
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["manifest"])
        self.assertEqual(report["blockers"], ["storm_receipt:manifest_missing"])

    def test_all_absent_inputs_are_all_recorded(self):
        report = audit_storm_receipt(
            self.root / "absent-receipt.json",
            self.root / "absent-sequence.json",
            self.root / "absent-manifest.json",
        )
        self.assertEqual(report["status"], "deferred")
        self.assertEqual(report["missing_inputs"], ["receipt", "sequence", "manifest"])
        self.assertEqual(
            report["blockers"],
            ["storm_receipt:receipt_missing", "storm_receipt:sequence_missing",
             "storm_receipt:manifest_missing"],
        )
        self.assertEqual([row["present"] for row in report["inputs"]], [False, False, False])

    # Malformed inputs cannot be audited and raise the shared contract error.

    def test_malformed_receipt_json_raises_contract_error(self):
        path = self.root / "malformed.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "receipt is not valid JSON"):
            audit_storm_receipt(path, SEQUENCE_PATH, MANIFEST_PATH)

    def test_duplicate_json_keys_raise_contract_error(self):
        path = self.root / "duplicate.json"
        path.write_text('{"schema": "synthetic-farm-storm-sequence/1", "schema": "again"}',
                        encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "duplicate JSON key: schema"):
            audit_storm_receipt(path, SEQUENCE_PATH, MANIFEST_PATH)

    def test_invalid_json_constant_raises_contract_error(self):
        path = self.root / "constant.json"
        path.write_text('{"schema": NaN}', encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "invalid JSON constant: NaN"):
            audit_storm_receipt(path, SEQUENCE_PATH, MANIFEST_PATH)

    def test_cli_exit_codes_and_determinism(self):
        first = io.StringIO()
        with redirect_stdout(first):
            cli_main(["audit-storm-receipt", str(RECEIPT_PATH), str(SEQUENCE_PATH),
                      str(MANIFEST_PATH)])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main(["audit-storm-receipt", str(RECEIPT_PATH), str(SEQUENCE_PATH),
                      str(MANIFEST_PATH)])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue())["status"], "pass")

        receipt = copy.deepcopy(self.receipt)
        receipt["scope"] = "physical_operation"
        blocked_path = self._write_receipt(receipt, name="blocked-receipt.json")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-storm-receipt", str(blocked_path), str(SEQUENCE_PATH),
                      str(MANIFEST_PATH)])
        self.assertEqual(raised.exception.code, 1)

        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-storm-receipt", str(self.root / "absent.json"),
                      str(SEQUENCE_PATH), str(MANIFEST_PATH)])
        self.assertEqual(raised.exception.code, 1)

        malformed_path = self.root / "malformed.json"
        malformed_path.write_text("{not json", encoding="utf-8")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as raised:
            cli_main(["audit-storm-receipt", str(malformed_path), str(SEQUENCE_PATH),
                      str(MANIFEST_PATH)])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
