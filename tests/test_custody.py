from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_custody
from humanoid_robotics.cli import main as cli_main


HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64


class CustodyAuditTests(unittest.TestCase):
    def _bioprinting_receipt(self):
        return {
            "schema": "bioprinting-workbench/inert-custody-receipt/1",
            "canonicalization": "sorted-json-lf/1",
            "artifactSchema": "synthetic-oxygen-profile/1",
            "artifactSha256": HEX_A,
            "artifactBytes": 512,
            "carrierClass": "inert_simulation_record",
            "biologicalMaterialPresent": False,
            "robotActuationAuthorized": False,
            "clinicalOrSurgicalRelease": False,
            "humanReviewRequired": True,
            "custodyCheckpoints": {
                "producer": "organoid-oxygen-lab",
                "handoffId": "oxygen-slab-aaaaaaaaaaaa",
                "verificationMethod": "sha256",
            },
        }

    def _baseevidence_receipt(self):
        return {
            "schema": "baseevidence-desk-receipt/1",
            "status": "deterministic_evidence_inventory_receipt_not_scientific_review",
            "inputs": {
                "outcomes_sha256": HEX_A,
                "studies_sha256": HEX_B,
                "plant_addendum_sha256": HEX_C,
            },
            "rollup_pin": {"schema": "baseevidence-domain-rollup/1", "domain_rollup_sha256": HEX_A},
            "epistemic_boundaries": {
                "personal_genome_accepted": False,
                "guide_design_provided": False,
                "clinical_or_agronomic_efficacy_established": False,
                "human_benefit_or_rejuvenation_assessed": False,
                "scientific_review": "not_established_by_this_tool",
            },
            "plant_addendum": {
                "substitutes_for_environmental_control": False,
                "guide_design_or_protocol_provided": False,
            },
        }

    def _iris_receipt(self):
        return {
            "schema": "iris-color-without-contacts/desk-receipt/1",
            "project": "iris-color-without-contacts",
            "synthetic_only": True,
            "evidence_gap_matrix_sha256": HEX_A,
            "strata_fixture_sha256": HEX_B,
            "paired_washout_receipt_sha256": HEX_C,
            "isotope_readout_mandatory": True,
            "human_intervention_authorized": False,
            "owner_wet_lab_gates_pending": True,
            "robot_custody_scope": "evidence_and_inert_barcode_logistics_only",
            "guardrails": {
                "isotope_readout_mandatory": True,
                "human_intervention_authorized": False,
                "pooled_statistics_reported": False,
                "wilson_intervals_reported": False,
            },
            "descriptive_per_scenario_counts": {
                "pooled_statistics_reported": False,
                "wilson_intervals_reported": False,
            },
        }

    def _organoid_receipt(self):
        return {
            "schema": "organoid-size-interval-handoff/1",
            "schema_version": 1,
            "producer": {"tool": "organoid-phenotyping"},
            "source_receipt_sha256": HEX_A,
            "measurements_sha256": HEX_B,
            "study_plan_sha256": HEX_C,
            "objects_sha256": None,
            "um_per_px": 1.25,
            "scale_provenance": "synthetic-stage-micrometer-fixture",
            "development_only": True,
            "held_out_groups_excluded": True,
            "confirmatory_claim_allowed": False,
            "biological_claim_allowed": False,
        }

    def test_accepts_all_four_valid_inert_receipt_schemas(self):
        for receipt in (
            self._bioprinting_receipt(),
            self._baseevidence_receipt(),
            self._iris_receipt(),
            self._organoid_receipt(),
        ):
            report = audit_custody(receipt)
            self.assertEqual(report["schema"], "humanoid-robotics/custody-audit/1")
            self.assertEqual(report["status"], "eligible_inert_custody_receipt")
            self.assertEqual(report["blockers"], [])
            self.assertFalse(report["biological_claim_allowed"])
            self.assertFalse(report["biological_material_present"])
            self.assertFalse(report["manufacturing_release"])
            self.assertFalse(report["physical_operation_authorized"])

    def test_rejects_every_non_inert_or_unauthorized_flag_fail_closed(self):
        cases = [
            (self._bioprinting_receipt(), "biologicalMaterialPresent", True),
            (self._bioprinting_receipt(), "robotActuationAuthorized", True),
            (self._bioprinting_receipt(), "clinicalOrSurgicalRelease", True),
            (self._iris_receipt(), "human_intervention_authorized", True),
            (self._organoid_receipt(), "biological_claim_allowed", True),
        ]
        for receipt, key, val in cases:
            receipt[key] = val
            report = audit_custody(receipt)
            self.assertEqual(report["status"], "blocked", f"expected {key}=True to block")
            self.assertTrue(
                any(f"forbidden_true_flag:$.{key}" == b for b in report["blockers"]),
                f"missing forbidden_true_flag blocker for {key}: {report['blockers']}",
            )
            self.assertFalse(report["manufacturing_release"])
            self.assertFalse(report["physical_operation_authorized"])

    def test_rejects_unsupported_schema_as_contract_error(self):
        with self.assertRaisesRegex(TaskContractError, "unsupported custody receipt schema"):
            audit_custody({"schema": "unknown/receipt/99"})

    def test_cli_returns_zero_for_valid_and_nonzero_for_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            valid_path = Path(td) / "valid.json"
            valid_path.write_text(json.dumps(self._organoid_receipt()), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(["audit-custody", str(valid_path)])
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "eligible_inert_custody_receipt")
            self.assertIsNotNone(out["source_receipt_sha256"])

            blocked = self._iris_receipt()
            blocked["guardrails"]["human_intervention_authorized"] = True
            blocked_path = Path(td) / "blocked.json"
            blocked_path.write_text(json.dumps(blocked), encoding="utf-8")
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                cli_main(["audit-custody", str(blocked_path)])
            self.assertEqual(raised.exception.code, 1)


    def test_v2_reversible_iris_receipt_accepted_and_mismatch_blocked(self):
        v2 = self._iris_receipt()
        v2["schema"] = "reversible-iris-color-change/desk-receipt/2"
        v2["project"] = "reversible-iris-color-change"
        v2["legacy_project_id"] = "iris-color-without-contacts"
        res = audit_custody(v2)
        self.assertEqual(res["status"], "eligible_inert_custody_receipt")
        self.assertEqual(res["receipt_schema"], "reversible-iris-color-change/desk-receipt/2")
        self.assertEqual(res["source_project"], "reversible-iris-color-change")

        mismatched = dict(v2)
        mismatched["project"] = "iris-color-without-contacts"
        bad = audit_custody(mismatched)
        self.assertEqual(bad["status"], "blocked")
        self.assertIn("iris:project_schema_mismatch", bad["blockers"])

    def test_v2_base_editing_hub_receipt_accepted_and_mismatch_blocked(self):
        v1 = self._baseevidence_receipt()
        res_v1 = audit_custody(v1)
        self.assertEqual(res_v1["status"], "eligible_inert_custody_receipt")
        self.assertEqual(res_v1["source_project"], "base-editing-hub")

        v2 = self._baseevidence_receipt()
        v2["schema"] = "base-editing-hub/desk-receipt/2"
        v2["project"] = "base-editing-hub"
        v2["legacy_project_id"] = "base-editing-evidence"
        res_v2 = audit_custody(v2)
        self.assertEqual(res_v2["status"], "eligible_inert_custody_receipt")
        self.assertEqual(res_v2["receipt_schema"], "base-editing-hub/desk-receipt/2")
        self.assertEqual(res_v2["source_project"], "base-editing-hub")
        self.assertEqual(res_v2["producer"], "base-editing-hub")

        mismatched = dict(v2)
        mismatched["project"] = "base-editing-evidence"
        bad = audit_custody(mismatched)
        self.assertEqual(bad["status"], "blocked")
        self.assertIn("baseevidence:project_schema_mismatch", bad["blockers"])


if __name__ == "__main__":
    unittest.main()
