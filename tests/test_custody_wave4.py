from contextlib import redirect_stdout
import hashlib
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

NOTICE = (
    "Synthetic simulation-only review-decision bookkeeping. It never resolves a "
    "human gate, never authorizes physical operation, and never converts an "
    "unconfirmed survey into a confirmed one; human review remains required."
)


def _canonical(link):
    return (json.dumps(link, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _link_sha(link):
    return hashlib.sha256(_canonical(link)).hexdigest()


def make_chain():
    links = [
        {"position": 0, "receiptSha256": HEX_A, "producer": "organoid-oxygen-lab",
         "handoffId": "oxygen-slab-aaaaaaaaaaaa", "previous_link_sha256": None},
        {"position": 1, "receiptSha256": HEX_B, "producer": "bioprinting-workbench",
         "handoffId": "exchange-slab-bbbbbbbbbbbb", "previous_link_sha256": None},
        {"position": 2, "receiptSha256": HEX_C, "producer": "bioprinting-workbench",
         "handoffId": "exchange-slab-cccccccccccc", "previous_link_sha256": None},
    ]
    for index in range(1, len(links)):
        links[index]["previous_link_sha256"] = _link_sha(links[index - 1])
    return {
        "schema": "bioprinting-workbench/custody-chain/1",
        "canonicalization": "sorted-json-lf/1",
        "carrierClass": "inert_simulation_record",
        "biologicalMaterialPresent": False,
        "robotActuationAuthorized": False,
        "clinicalOrSurgicalRelease": False,
        "humanReviewRequired": True,
        "verificationMethod": "sha256",
        "linkCount": len(links),
        "chainHeadSha256": _link_sha(links[-1]),
        "links": links,
    }


def make_decision(*, evidence_recorded=True, status="confirmed_on_time",
                  in_review_queue=False, decision="acknowledged_in_simulation"):
    return {
        "schema": "synthetic-aerial-review-decision/1",
        "job_id": "yard-survey-01",
        "scenario_id": "survey-agriculture-yard",
        "queue_sha256": HEX_A,
        "decision": decision,
        "as_of_minute": 25,
        "reviewer": "synthetic_simulation_only",
        "evidence_recorded": evidence_recorded,
        "status": status,
        "in_review_queue": in_review_queue,
        "human_review_still_required": True,
        "physical_operation_authorized": False,
        "resolves_human_gate": False,
        "synthetic": True,
        "notice": NOTICE,
    }


class CustodyChainAuditTests(unittest.TestCase):
    def test_valid_chain_verifies_hash_linkage(self):
        chain = make_chain()
        report = audit_custody(chain)
        self.assertEqual(report["status"], "eligible_inert_custody_receipt")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["carrier_class"], "inert_hash_linked_custody_chain")
        self.assertEqual(report["pinned_digests"]["chain_head_sha256"], chain["chainHeadSha256"])
        self.assertTrue(report["human_review_required"])

    def test_tampered_link_breaks_linkage_and_head(self):
        chain = make_chain()
        chain["links"][1]["producer"] = "tampered-producer"
        report = audit_custody(chain)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("custody_chain:links[2]_link_break", report["blockers"])

        chain = make_chain()
        chain["links"][2]["producer"] = "tampered-producer"
        report = audit_custody(chain)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("custody_chain:chain_head_mismatch", report["blockers"])

    def test_tampered_chain_head_fails_closed(self):
        chain = make_chain()
        chain["chainHeadSha256"] = HEX_B
        report = audit_custody(chain)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("custody_chain:chain_head_mismatch", report["blockers"])

    def test_reordered_or_duplicated_links_fail_closed(self):
        chain = make_chain()
        chain["links"].reverse()
        report = audit_custody(chain)
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(any("position_invalid" in b for b in report["blockers"]))

        chain = make_chain()
        chain["links"][2]["handoffId"] = chain["links"][0]["handoffId"]
        report = audit_custody(chain)
        self.assertIn("custody_chain:links[2]_handoffId_duplicate", report["blockers"])

    def test_first_link_previous_must_be_null_and_keys_exact(self):
        chain = make_chain()
        chain["links"][0]["previous_link_sha256"] = HEX_A
        report = audit_custody(chain)
        self.assertIn("custody_chain:links[0]_previous_link_sha256_must_be_null",
                      report["blockers"])

        chain = make_chain()
        chain["extra"] = True
        report = audit_custody(chain)
        self.assertTrue(any(b.startswith("custody_chain:unexpected_keys") for b in report["blockers"]))

    def test_forbidden_true_flag_blocks_chain(self):
        chain = make_chain()
        chain["biologicalMaterialPresent"] = True
        report = audit_custody(chain)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("forbidden_true_flag:$.biologicalMaterialPresent", report["blockers"])
        self.assertFalse(report["biological_material_present"])

    def test_cli_exit_codes_and_determinism_for_chain(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "chain.json"
            path.write_text(json.dumps(make_chain()), encoding="utf-8")
            first = io.StringIO()
            with redirect_stdout(first):
                cli_main(["audit-custody", str(path)])
            second = io.StringIO()
            with redirect_stdout(second):
                cli_main(["audit-custody", str(path)])
            self.assertEqual(first.getvalue(), second.getvalue())
            self.assertEqual(json.loads(first.getvalue())["status"], "eligible_inert_custody_receipt")

            blocked = make_chain()
            blocked["robotActuationAuthorized"] = True
            blocked_path = Path(td) / "blocked.json"
            blocked_path.write_text(json.dumps(blocked), encoding="utf-8")
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                cli_main(["audit-custody", str(blocked_path)])
            self.assertEqual(raised.exception.code, 1)


class AerialDecisionAuditTests(unittest.TestCase):
    def test_valid_confirmed_and_unconfirmed_decisions(self):
        for decision in (
            make_decision(),
            make_decision(evidence_recorded=False, status="unconfirmed", in_review_queue=True),
            make_decision(evidence_recorded=None, status="pending", in_review_queue=False),
        ):
            report = audit_custody(decision)
            self.assertEqual(report["status"], "eligible_inert_custody_receipt", report["blockers"])
            self.assertEqual(report["carrier_class"], "synthetic_simulation_review_decision")
            self.assertTrue(report["human_review_required"])

    def test_unconfirmed_survey_cannot_be_claimed_confirmed(self):
        decision = make_decision(evidence_recorded=False, status="confirmed_on_time")
        report = audit_custody(decision)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("aerial:unconfirmed_survey_must_stay_unconfirmed", report["blockers"])

        decision = make_decision(evidence_recorded=False, status="unconfirmed", in_review_queue=False)
        report = audit_custody(decision)
        self.assertIn("aerial:unconfirmed_survey_must_stay_in_review_queue", report["blockers"])

    def test_forbidden_and_boundary_flags_fail_closed(self):
        decision = make_decision()
        decision["physical_operation_authorized"] = True
        report = audit_custody(decision)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("forbidden_true_flag:$.physical_operation_authorized", report["blockers"])

        decision = make_decision()
        decision["human_review_still_required"] = False
        report = audit_custody(decision)
        self.assertIn("aerial:human_review_still_required_must_be_true", report["blockers"])

    def test_unknown_keys_and_reviewer_fail_closed(self):
        decision = make_decision()
        decision["operator"] = "someone"
        report = audit_custody(decision)
        self.assertTrue(any(b.startswith("aerial:unexpected_keys") for b in report["blockers"]))

        decision = make_decision()
        decision["reviewer"] = "human"
        report = audit_custody(decision)
        self.assertIn("aerial:reviewer_must_be_synthetic_simulation_only", report["blockers"])

    def test_cli_exit_codes_and_determinism_for_decision(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "decision.json"
            path.write_text(json.dumps(make_decision()), encoding="utf-8")
            first = io.StringIO()
            with redirect_stdout(first):
                cli_main(["audit-custody", str(path)])
            second = io.StringIO()
            with redirect_stdout(second):
                cli_main(["audit-custody", str(path)])
            self.assertEqual(first.getvalue(), second.getvalue())
            out = json.loads(first.getvalue())
            self.assertEqual(out["source_project"], "aerial-workload-study")
            self.assertIsNotNone(out["source_receipt_sha256"])

            blocked = make_decision()
            blocked["resolves_human_gate"] = True
            blocked_path = Path(td) / "blocked.json"
            blocked_path.write_text(json.dumps(blocked), encoding="utf-8")
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                cli_main(["audit-custody", str(blocked_path)])
            self.assertEqual(raised.exception.code, 1)

    def test_unknown_schema_still_exits_two(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "unknown.json"
            path.write_text(json.dumps({"schema": "unknown/receipt/99"}), encoding="utf-8")
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                cli_main(["audit-custody", str(path)])
            self.assertEqual(raised.exception.code, 2)
            with self.assertRaisesRegex(TaskContractError, "unsupported custody receipt schema"):
                audit_custody({"schema": "unknown/receipt/99"})


if __name__ == "__main__":
    unittest.main()
