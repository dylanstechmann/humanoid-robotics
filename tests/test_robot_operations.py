"""Tests for the cross-portfolio robot-operations registry audit.

The bundled registry and the pinned sibling files are read in place, read-only,
from the repository example and the sibling repositories that own them; every
tampered copy is written to a temporary directory only.
"""

import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_robot_operations
from humanoid_robotics.cli import main as cli_main


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = REPO_ROOT.parent
REGISTRY_PATH = REPO_ROOT / "examples/robot-operations-registry.json"
PROFILE_PATH = REPO_ROOT / "robots/pocket-pal/profile.json"
REGISTER_PATH = (
    WORKSPACE / "open-construction-equipment/projects/bunker01/construction/robot-interface-register.csv"
)
WORK_BREAKDOWN_PATH = (
    WORKSPACE / "open-construction-equipment/projects/bunker01/construction/work-breakdown.csv"
)
YARD_SCHEDULE_PATH = WORKSPACE / "rural-florida-agriculture/config/yard-schedule-example.json"

REGISTRY_SHA256 = "a0242763336b4ecf014d65bda07b6cbd901e0ab6a0d1a80a3f180fbb7e0b6db3"
PROFILE_SHA256 = "1a14fce5c086627c3e0df86cfd4e5cc1801b071b7c6e7cc230cc8fc80ae3030d"
REGISTER_SHA256 = "22d20f8bfe923ed99a70dcd3cbba41ce816b03755a33f003ff9db7ebd98c65d4"
WORK_BREAKDOWN_SHA256 = "cf947580ca0de2af7fcd5bb8bd50c53f299ec4b19c09cc718cbb4979d30cbd06"
YARD_SCHEDULE_SHA256 = "3b18d6f02ec45c535ce85f0fc7e872a9446ed20c96039746a1b19b2a357cf27e"

STAGED_FILES = {
    "humanoid-robotics/robots/pocket-pal/profile.json": PROFILE_PATH,
    "open-construction-equipment/projects/bunker01/construction/robot-interface-register.csv": REGISTER_PATH,
    "open-construction-equipment/projects/bunker01/construction/work-breakdown.csv": WORK_BREAKDOWN_PATH,
    "rural-florida-agriculture/config/yard-schedule-example.json": YARD_SCHEDULE_PATH,
}


class RobotOperationsAuditTests(unittest.TestCase):
    """Reproduce the verified registry plus tamper, pin and stability checks."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.document = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

    def _write_registry(self, document, name="tampered-registry.json"):
        path = self.root / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def _audit(self, document, *, workspace=WORKSPACE, name="tampered-registry.json"):
        path = self._write_registry(document, name=name)
        return audit_robot_operations(json.loads(path.read_text(encoding="utf-8")), workspace)

    def _operation(self, document, operation_id):
        for row in document["operations"]:
            if row["operation_id"] == operation_id:
                return row
        raise AssertionError(f"operation not found: {operation_id}")

    def _stage_workspace(self):
        workspace = self.root / "staged-workspace"
        for relative, source in STAGED_FILES.items():
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        return workspace

    def _assert_blocked(self, report, reason):
        self.assertEqual(report["schema"], "humanoid-robotics/robot-operations-audit/1")
        self.assertEqual(report["status"], "blocked", report)
        self.assertTrue(
            any(reason in blocker for blocker in report["blockers"]),
            f"{reason!r} not in {report['blockers']}",
        )
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertTrue(report["human_review_required"])
        self.assertTrue(report["gates_unresolved"])

    # Verified pass case over the bundled registry and the pinned sibling bytes.

    def test_registry_passes_against_pinned_sibling_bytes(self):
        paths = (REGISTRY_PATH, PROFILE_PATH, REGISTER_PATH, WORK_BREAKDOWN_PATH, YARD_SCHEDULE_PATH)
        digests_before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        report = audit_robot_operations(self.document, WORKSPACE)
        digests_after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(digests_before, digests_after)
        self.assertEqual(digests_before[REGISTRY_PATH], REGISTRY_SHA256)
        self.assertEqual(digests_before[PROFILE_PATH], PROFILE_SHA256)
        self.assertEqual(digests_before[REGISTER_PATH], REGISTER_SHA256)
        self.assertEqual(digests_before[WORK_BREAKDOWN_PATH], WORK_BREAKDOWN_SHA256)
        self.assertEqual(digests_before[YARD_SCHEDULE_PATH], YARD_SCHEDULE_SHA256)

        self.assertEqual(report["schema"], "humanoid-robotics/robot-operations-audit/1")
        self.assertEqual(report["status"], "registry_verified")
        self.assertEqual(report["scope"], "simulation_only")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["registry_id"], "portfolio-robot-operations-registry")
        self.assertEqual(report["operation_count"], 14)
        self.assertEqual(
            report["domain_counts"],
            {"construction": 3, "farm": 3, "habitat_maintenance": 3, "lab_bench_receipt": 5},
        )
        self.assertEqual(report["construction_records"], ["RI-015", "RI-019", "RI-020"])
        self.assertEqual(
            report["receipt_types"],
            [
                "baseevidence-desk-receipt/1",
                "bioprinting-workbench/custody-chain/1",
                "bioprinting-workbench/inert-custody-receipt/1",
                "iris-color-without-contacts/desk-receipt/1",
                "organoid-size-interval-handoff/1",
            ],
        )
        coverage = report["coverage"]
        self.assertTrue(coverage["all_required_construction_records_present"])
        self.assertTrue(coverage["all_required_lab_receipt_types_present"])
        self.assertEqual(coverage["required_construction_records"], ["RI-015", "RI-019", "RI-020"])
        self.assertEqual(len(coverage["required_lab_receipt_types"]), 5)

        references = report["references"]
        for reference_id in (
            "pocket-pal-profile",
            "oce-robot-interface-register",
            "oce-work-breakdown",
            "florida-yard-schedule",
        ):
            self.assertTrue(references[reference_id]["verified"], reference_id)
            self.assertFalse(references[reference_id]["link_only"])
            self.assertEqual(
                references[reference_id]["actual_sha256"],
                references[reference_id]["expected_sha256"],
            )
        habitat = references["habitat-maintenance-module"]
        self.assertTrue(habitat["link_only"])
        self.assertIsNone(habitat["expected_sha256"])
        self.assertIsNone(habitat["actual_sha256"])
        self.assertIsNone(habitat["verified"])

        self.assertEqual(report["platforms"]["pocket-pal"]["platform_class"], "humanoid_concept")
        self.assertEqual(
            report["platforms"]["bf-001"]["platform_class"], "farm_yard_equipment_concept"
        )
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertTrue(report["human_review_required"])
        self.assertTrue(report["gates_unresolved"])

    def test_bundled_registry_bytes_match_the_pinned_digest(self):
        self.assertEqual(hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest(), REGISTRY_SHA256)
        self.assertEqual(self.document["schema"], "humanoid-robotics/robot-operations-registry/1")
        self.assertEqual(self.document["scope"], "simulation_only")

    # Every row must keep the simulation-only boundary flags.

    def test_simulation_only_flag_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["simulation_only"] = False
        self._assert_blocked(self._audit(document), "simulation_only_must_be_true")

    def test_physical_operation_flag_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "oce-ri015-confined-space-valve-and-tool-handoff")[
            "physical_operation_authorized"
        ] = True
        self._assert_blocked(self._audit(document), "physical_operation_authorized_must_be_false")

    def test_manufacturing_release_flag_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "lab-iris-desk-receipt")["manufacturing_release"] = True
        self._assert_blocked(self._audit(document), "manufacturing_release_must_be_false")

    def test_human_review_flag_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "habitat-scrubber-spares-restock")["human_review_required"] = False
        self._assert_blocked(self._audit(document), "human_review_required_must_be_true")

    def test_gates_unresolved_flag_tamper_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-bf001-dry-yard-loader-staging")["gates_unresolved"] = False
        self._assert_blocked(self._audit(document), "gates_unresolved_must_be_true")

    # Registry vocabulary and linkage.

    def test_unknown_domain_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["domain"] = "mining"
        self._assert_blocked(self._audit(document), "unknown_domain:mining")

    def test_unknown_platform_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["platform_id"] = "ghost"
        self._assert_blocked(self._audit(document), "unknown_platform:ghost")

    def test_unknown_reference_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["source_reference_ids"] = [
            "ghost-reference"
        ]
        self._assert_blocked(self._audit(document), "unknown_reference:ghost-reference")

    def test_missing_source_reference_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["source_reference_ids"] = []
        report = self._audit(document)
        self._assert_blocked(report, "missing_source_reference")
        self.assertIn(
            "operations:farm-pocket-pal-inert-tote-handoff:farm_yard_schedule_reference_missing",
            report["blockers"],
        )

    # Construction register and work-breakdown cross-checks.

    def test_unknown_construction_record_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "oce-ri015-confined-space-valve-and-tool-handoff")[
            "source_record_ids"
        ] = ["RI-999"]
        report = self._audit(document)
        self._assert_blocked(report, "unknown_construction_record:RI-999")
        self.assertIn("coverage:missing_construction_records:RI-015", report["blockers"])

    def test_construction_work_package_mismatch_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "oce-ri015-confined-space-valve-and-tool-handoff")[
            "work_package_ids"
        ] = ["BW-016"]
        self._assert_blocked(self._audit(document), "construction_work_package_mismatch:RI-015")

    def test_construction_role_mismatch_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "oce-ri019-inspection-carry-and-tool-handoff")[
            "role_class"
        ] = "tracked-concept"
        self._assert_blocked(self._audit(document), "construction_role_mismatch:RI-019")

    def test_unknown_work_package_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "oce-ri020-inspection-carry-and-sensor-placement")[
            "work_package_ids"
        ] = ["BW-999"]
        self._assert_blocked(self._audit(document), "unknown_work_package:BW-999")

    def test_missing_required_construction_record_is_rejected(self):
        document = copy.deepcopy(self.document)
        document["operations"] = [
            row
            for row in document["operations"]
            if row["operation_id"] != "oce-ri020-inspection-carry-and-sensor-placement"
        ]
        report = self._audit(document)
        self._assert_blocked(report, "coverage:missing_construction_records:RI-020")
        self.assertFalse(report["coverage"]["all_required_construction_records_present"])

    def test_construction_reference_roles_are_required(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "oce-ri015-confined-space-valve-and-tool-handoff")[
            "source_reference_ids"
        ] = ["oce-robot-interface-register"]
        report = self._audit(document)
        self._assert_blocked(
            report,
            "operations:oce-ri015-confined-space-valve-and-tool-handoff:"
            "construction_work_breakdown_reference_missing",
        )

    # Farm yard-schedule cross-checks.

    def test_unknown_farm_task_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["source_record_ids"] = [
            "ghost-task"
        ]
        self._assert_blocked(self._audit(document), "unknown_farm_task:ghost-task")

    def test_farm_role_mismatch_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "farm-pocket-pal-inert-tote-handoff")["role_class"] = "tracked-concept"
        report = self._audit(document)
        self._assert_blocked(report, "farm_role_mismatch:pocket-pal-inert-tote-handoff")
        self.assertIn(
            "operations:farm-pocket-pal-inert-tote-handoff:"
            "farm_platform_class_mismatch:pocket-pal-inert-tote-handoff",
            report["blockers"],
        )

    # Habitat maintenance and lab receipt linkage.

    def test_unknown_habitat_concept_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "habitat-scrubber-spares-restock")["source_record_ids"] = ["ghost"]
        self._assert_blocked(self._audit(document), "unknown_habitat_concept:ghost")

    def test_habitat_module_reference_is_required(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "habitat-scrubber-spares-restock")["source_reference_ids"] = []
        report = self._audit(document)
        self._assert_blocked(report, "missing_source_reference")
        self.assertIn(
            "operations:habitat-scrubber-spares-restock:habitat_maintenance_module_reference_missing",
            report["blockers"],
        )

    def test_unsupported_receipt_type_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "lab-iris-desk-receipt")["receipt_type"] = "made-up-receipt/1"
        report = self._audit(document)
        self._assert_blocked(report, "unsupported_receipt_type:made-up-receipt/1")
        self.assertIn(
            "coverage:missing_lab_receipt_types:iris-color-without-contacts/desk-receipt/1",
            report["blockers"],
        )

    def test_missing_receipt_type_is_rejected(self):
        document = copy.deepcopy(self.document)
        self._operation(document, "lab-baseevidence-desk-receipt")["receipt_type"] = None
        report = self._audit(document)
        self._assert_blocked(report, "receipt_type_missing")
        self.assertFalse(report["coverage"]["all_required_lab_receipt_types_present"])

    # Fail-closed pinned bytes: missing and tampered sibling files.

    def test_missing_pinned_sibling_file_is_blocked(self):
        workspace = self._stage_workspace()
        (workspace / "open-construction-equipment/projects/bunker01/construction/"
         "robot-interface-register.csv").unlink()
        report = audit_robot_operations(self.document, workspace)
        self._assert_blocked(report, "references:oce-robot-interface-register:missing")

    def test_tampered_pinned_sibling_file_is_blocked(self):
        workspace = self._stage_workspace()
        register = (
            workspace / "open-construction-equipment/projects/bunker01/construction/"
            "robot-interface-register.csv"
        )
        register.write_bytes(register.read_bytes() + b"\n")
        report = audit_robot_operations(self.document, workspace)
        self._assert_blocked(report, "references:oce-robot-interface-register:digest_mismatch")

    def test_duplicate_json_keys_in_pinned_sibling_raise_contract_error(self):
        workspace = self._stage_workspace()
        schedule = workspace / "rural-florida-agriculture/config/yard-schedule-example.json"
        raw = b'{"schema": "synthetic-farm-yard-tasks/1", "schema": "again"}'
        schedule.write_bytes(raw)
        document = copy.deepcopy(self.document)
        for reference in document["references"]:
            if reference["reference_id"] == "florida-yard-schedule":
                reference["sha256"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(TaskContractError, "duplicate JSON key: schema"):
            audit_robot_operations(document, workspace)

    def test_non_finite_json_constant_in_pinned_sibling_raises_contract_error(self):
        workspace = self._stage_workspace()
        schedule = workspace / "rural-florida-agriculture/config/yard-schedule-example.json"
        raw = b'{"schema": NaN}'
        schedule.write_bytes(raw)
        document = copy.deepcopy(self.document)
        for reference in document["references"]:
            if reference["reference_id"] == "florida-yard-schedule":
                reference["sha256"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(TaskContractError, "invalid JSON constant: NaN"):
            audit_robot_operations(document, workspace)

    def test_link_only_reference_is_not_read(self):
        workspace = self._stage_workspace()
        report = audit_robot_operations(self.document, workspace)
        self.assertEqual(report["status"], "registry_verified", report)
        self.assertFalse((workspace / "habitat-resource-sandbox").exists())

    # Path safety and structural validation.

    def test_reference_artifact_escape_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["references"][1]["artifact"] = "../passwd"
        with self.assertRaisesRegex(TaskContractError, "must stay within its project"):
            self._audit(document)

    def test_reference_project_escape_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["references"][1]["project"] = "/etc"
        with self.assertRaisesRegex(TaskContractError, "must name one workspace child"):
            self._audit(document)

    def test_duplicate_reference_id_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["references"][1]["reference_id"] = document["references"][0]["reference_id"]
        with self.assertRaisesRegex(TaskContractError, "duplicate reference_id"):
            self._audit(document)

    def test_duplicate_operation_id_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["operations"][1]["operation_id"] = document["operations"][0]["operation_id"]
        with self.assertRaisesRegex(TaskContractError, "duplicate operation_id"):
            self._audit(document)

    def test_operation_missing_flag_key_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        del self._operation(document, "farm-pocket-pal-inert-tote-handoff")["gates_unresolved"]
        with self.assertRaisesRegex(TaskContractError, "keys invalid"):
            self._audit(document)

    def test_pinned_role_marked_link_only_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["references"][1]["link_only"] = True
        with self.assertRaisesRegex(TaskContractError, "link_only must be false"):
            self._audit(document)

    def test_habitat_role_with_pin_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["references"][4]["link_only"] = False
        document["references"][4]["sha256"] = "0" * 64
        with self.assertRaisesRegex(TaskContractError, "link-only"):
            self._audit(document)

    def test_wrong_schema_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["schema"] = "humanoid-robotics/robot-operations-registry/2"
        with self.assertRaisesRegex(TaskContractError, "schema must be"):
            self._audit(document)

    def test_non_simulation_scope_raises_contract_error(self):
        document = copy.deepcopy(self.document)
        document["scope"] = "physical"
        with self.assertRaisesRegex(TaskContractError, "scope must be simulation_only"):
            self._audit(document)

    def test_registry_must_be_an_object(self):
        with self.assertRaisesRegex(TaskContractError, "must be an object"):
            audit_robot_operations(["not", "an", "object"], WORKSPACE)

    # Byte-stability and CLI behavior.

    def test_repeated_audits_are_byte_stable(self):
        first = audit_robot_operations(self.document, WORKSPACE)
        second = audit_robot_operations(self.document, WORKSPACE)
        self.assertEqual(
            json.dumps(first, indent=2, allow_nan=False),
            json.dumps(second, indent=2, allow_nan=False),
        )
        document = copy.deepcopy(self.document)
        self._operation(document, "lab-iris-desk-receipt")["receipt_type"] = "made-up-receipt/1"
        first = self._audit(document, name="blocked-a.json")
        second = self._audit(document, name="blocked-b.json")
        self.assertEqual(
            json.dumps(first, indent=2, allow_nan=False),
            json.dumps(second, indent=2, allow_nan=False),
        )

    def test_cli_exit_codes_and_determinism(self):
        first = io.StringIO()
        with redirect_stdout(first):
            cli_main(["audit-robot-operations", str(REGISTRY_PATH), "--workspace", str(WORKSPACE)])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main(["audit-robot-operations", str(REGISTRY_PATH), "--workspace", str(WORKSPACE)])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue())["status"], "registry_verified")

        document = copy.deepcopy(self.document)
        self._operation(document, "farm-bf001-dry-yard-loader-staging")["gates_unresolved"] = False
        blocked_path = self._write_registry(document, name="blocked-registry.json")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-robot-operations", str(blocked_path), "--workspace", str(WORKSPACE)])
        self.assertEqual(raised.exception.code, 1)

        malformed_path = self.root / "malformed.json"
        malformed_path.write_text("{not json", encoding="utf-8")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as raised:
            cli_main(["audit-robot-operations", str(malformed_path), "--workspace", str(WORKSPACE)])
        self.assertEqual(raised.exception.code, 2)


    def test_v2_reversible_iris_receipt_type_satisfies_required_coverage(self):
        document = copy.deepcopy(self.document)
        changed = 0
        for op in document["operations"]:
            if op.get("receipt_type") == "iris-color-without-contacts/desk-receipt/1":
                op["receipt_type"] = "reversible-iris-color-change/desk-receipt/2"
                changed += 1
        self.assertGreater(changed, 0)
        report = self._audit(document)
        self.assertEqual(report["status"], "registry_verified", report.get("blockers"))
        self.assertTrue(report["coverage"]["all_required_lab_receipt_types_present"])
        self.assertIn("reversible-iris-color-change/desk-receipt/2", report["receipt_types"])

    def test_v2_base_editing_hub_receipt_type_satisfies_required_coverage(self):
        document = copy.deepcopy(self.document)
        changed = 0
        for op in document["operations"]:
            if op.get("receipt_type") == "baseevidence-desk-receipt/1":
                op["receipt_type"] = "base-editing-hub/desk-receipt/2"
                changed += 1
        self.assertGreater(changed, 0)
        report = self._audit(document)
        self.assertEqual(report["status"], "registry_verified", report.get("blockers"))
        self.assertTrue(report["coverage"]["all_required_lab_receipt_types_present"])
        self.assertIn("base-editing-hub/desk-receipt/2", report["receipt_types"])


if __name__ == "__main__":
    unittest.main()
