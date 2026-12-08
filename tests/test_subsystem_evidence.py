"""Unit and CLI tests for Stage 2 subsystem evidence schema and 15th CLI auditor."""

from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from humanoid_robotics.cli import main as cli_main  # noqa: E402
from humanoid_robotics.settlement_intake import FORBIDDEN_HOST_PATH_RE  # noqa: E402
from humanoid_robotics.strict_json import load_strict  # noqa: E402
from humanoid_robotics.subsystem_evidence import (  # noqa: E402
    AUDIT_SCHEMA,
    EXPECTED_BUNKER_GATE_IDS,
    FORBIDDEN_PROTECTIVE_SOURCE_TYPES,
    MAX_LEDGER_BYTES,
    REQUIRED_PROTECTIVE_FUNCTIONS,
    REQUIRED_SUBSYSTEM_CATEGORIES,
    SCHEMA,
    audit_subsystem_evidence,
    validate_subsystem_evidence_doc,
)
from humanoid_robotics.task import TaskContractError  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ANTHRO_LEDGER_PATH = REPO_ROOT / "robots" / "anthro-01" / "subsystem-evidence.json"
POCKET_PAL_LEDGER_PATH = REPO_ROOT / "robots" / "pocket-pal" / "subsystem-evidence.json"


class _TestError(ValueError):
    pass


def _valid_measured_record(metric: str = "stall_torque", value: float = 12.5) -> dict:
    return {
        "metric": metric,
        "value": value,
        "unit": "N*m",
        "uncertainty": {
            "lower": value - 0.5,
            "upper": value + 0.5,
            "std": 0.25,
            "confidence_level": 0.95,
            "method": "calibrated_load_cell_repeatability",
        },
        "measurement_provenance": "bench_measurement",
        "recorded_at": "2026-12-07T01:00:00Z",
        "test_rig_id": "bench-dyno-01",
    }


def _valid_owner_approval() -> dict:
    return {
        "identity": "dylan-owner",
        "role": "owner",
        "status": "approved_bench_evidence",
        "reviewed_at": "2026-12-07T02:00:00Z",
    }


class SubsystemEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.anthro_doc, _ = load_strict(ANTHRO_LEDGER_PATH, "anthro-01 ledger", _TestError)
        cls.pocket_doc, _ = load_strict(POCKET_PAL_LEDGER_PATH, "pocket-pal ledger", _TestError)

    def test_seed_ledgers_are_pure_ascii_zero_host_paths_and_cli_verified(self) -> None:
        for path in (
            ANTHRO_LEDGER_PATH,
            POCKET_PAL_LEDGER_PATH,
            REPO_ROOT / "src" / "humanoid_robotics" / "subsystem_evidence.py",
            Path(__file__).resolve(),
        ):
            raw = path.read_bytes()
            self.assertTrue(all(b < 128 for b in raw), f"Non-ASCII byte in {path.name}")
            text = raw.decode("ascii")
            self.assertIsNone(FORBIDDEN_HOST_PATH_RE.search(text), f"Host path leak in {path.name}")

        report = audit_subsystem_evidence([ANTHRO_LEDGER_PATH, POCKET_PAL_LEDGER_PATH])
        self.assertEqual(report["schema"], AUDIT_SCHEMA)
        self.assertEqual(report["status"], "verified_incomplete_stage2")
        self.assertEqual(report["checked_count"], 2)
        self.assertFalse(report["stage2_evidence_complete"])
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])
        self.assertTrue(report["human_review_required"])
        self.assertTrue(report["gates_unresolved"])
        self.assertEqual(report["unresolved_gate_ids"], list(EXPECTED_BUNKER_GATE_IDS))

        robot_ids = [item["robot_id"] for item in report["ledgers"]]
        self.assertEqual(robot_ids, ["anthro-01", "pocket-pal"])
        for ledger in report["ledgers"]:
            self.assertFalse(ledger["stage2_evidence_complete"])
            self.assertEqual(set(ledger["category_counts"].keys()), set(REQUIRED_SUBSYSTEM_CATEGORIES))
            self.assertEqual(ledger["measured_categories"], [])
            self.assertEqual(ledger["unmeasured_categories"], list(REQUIRED_SUBSYSTEM_CATEGORIES))
            self.assertEqual(
                set(ledger["protective_functions_status"].keys()),
                set(REQUIRED_PROTECTIVE_FUNCTIONS),
            )
            # 5 unmeasured subsystem categories + 4 unmeasured protective functions + BG-001..015
            self.assertEqual(ledger["blocker_count"], 10)
            self.assertIn("site_gates:BG-001..BG-015:UNRESOLVED", ledger["missing_blockers"])

        # CLI 15th subcommand succeeds with exit 0 on honest seed ledgers.
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main([
                "audit-subsystem-evidence",
                str(ANTHRO_LEDGER_PATH),
                str(POCKET_PAL_LEDGER_PATH),
            ])
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["schema"], AUDIT_SCHEMA)
        self.assertEqual(parsed["checked_count"], 2)
        self.assertFalse(parsed["stage2_evidence_complete"])

    def test_rejects_missing_or_extra_subsystem_categories_and_empty_lists(self) -> None:
        for cat in REQUIRED_SUBSYSTEM_CATEGORIES:
            doc = copy.deepcopy(self.anthro_doc)
            del doc["subsystems"][cat]
            with self.assertRaises(TaskContractError, msg=f"missing {cat!r} should fail"):
                validate_subsystem_evidence_doc(doc)

            empty_doc = copy.deepcopy(self.anthro_doc)
            empty_doc["subsystems"][cat] = []
            with self.assertRaises(TaskContractError, msg=f"empty {cat!r} should fail"):
                validate_subsystem_evidence_doc(empty_doc)

        extra_cat = copy.deepcopy(self.anthro_doc)
        extra_cat["subsystems"]["optics"] = []
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(extra_cat)

    def test_validates_bench_measurements_and_rejects_invalid_uncertainty_bounds(self) -> None:
        # Valid bench_measured candidate with interval + std uncertainty and owner approval passes.
        good = copy.deepcopy(self.anthro_doc)
        act = good["subsystems"]["actuator"][0]
        act["status"] = "bench_measured"
        act["bench_measurements"] = [_valid_measured_record("peak_force", 220.0)]
        act["reviewer"] = _valid_owner_approval()
        summary = validate_subsystem_evidence_doc(good)
        self.assertEqual(summary["measured_categories"], ["actuator"])
        self.assertFalse(summary["stage2_evidence_complete"])

        # Value outside [lower, upper] fails.
        bad_out = copy.deepcopy(good)
        bad_out["subsystems"]["actuator"][0]["bench_measurements"][0]["uncertainty"]["upper"] = 200.0
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_out)

        # Inverted [lower > upper] fails.
        bad_inv = copy.deepcopy(good)
        bad_inv["subsystems"]["actuator"][0]["bench_measurements"][0]["uncertainty"] = {
            "lower": 230.0,
            "upper": 210.0,
        }
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_inv)

        # Negative std fails.
        bad_std = copy.deepcopy(good)
        bad_std["subsystems"]["actuator"][0]["bench_measurements"][0]["uncertainty"] = {"std": -0.1}
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_std)

        # Empty uncertainty dict fails.
        bad_empty = copy.deepcopy(good)
        bad_empty["subsystems"]["actuator"][0]["bench_measurements"][0]["uncertainty"] = {}
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_empty)

        # Half-specified interval (lower without upper) fails.
        bad_half = copy.deepcopy(good)
        bad_half["subsystems"]["actuator"][0]["bench_measurements"][0]["uncertainty"] = {"lower": 200.0}
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_half)

        # bench_measured with simulation_only provenance fails.
        bad_sim = copy.deepcopy(good)
        bad_sim["subsystems"]["actuator"][0]["bench_measurements"][0]["measurement_provenance"] = "simulation_only"
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_sim)

        # bench_measured with empty bench_measurements fails.
        bad_no_meas = copy.deepcopy(good)
        bad_no_meas["subsystems"]["actuator"][0]["bench_measurements"] = []
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_no_meas)

    def test_rejects_fake_reviewer_signoff_on_unmeasured_or_agent_entries(self) -> None:
        # Owner approved_bench_evidence on unmeasured_candidate fails.
        fake_unmeas = copy.deepcopy(self.anthro_doc)
        fake_unmeas["subsystems"]["power"][0]["reviewer"] = _valid_owner_approval()
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(fake_unmeas)

        # agent_automated cannot grant approved_bench_evidence even with bench_measurements.
        fake_agent = copy.deepcopy(self.anthro_doc)
        cand = fake_agent["subsystems"]["actuator"][0]
        cand["status"] = "bench_measured"
        cand["bench_measurements"] = [_valid_measured_record()]
        cand["reviewer"] = {
            "identity": "claude-bot",
            "role": "agent_automated",
            "status": "approved_bench_evidence",
            "reviewed_at": "2026-12-07T02:00:00Z",
        }
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(fake_agent)

        # Placeholder reviewer identities (prefix, space-separated, or suffix/bot tokens) cannot sign off.
        for bad_ident in (
            "pending_owner_tbd",
            "pending owner",
            "unassigned reviewer",
            "claude-agent",
            "ai_automated",
            "owner_tbd",
            "review-bot",
        ):
            fake_placeholder = copy.deepcopy(fake_agent)
            fake_placeholder["subsystems"]["actuator"][0]["reviewer"] = {
                "identity": bad_ident,
                "role": "owner",
                "status": "approved_bench_evidence",
                "reviewed_at": "2026-12-07T02:00:00Z",
            }
            with self.assertRaises(TaskContractError, msg=f"identity={bad_ident!r} should fail"):
                validate_subsystem_evidence_doc(fake_placeholder)

        # pending_owner_review with non-null reviewed_at fails.
        bad_ts = copy.deepcopy(self.anthro_doc)
        bad_ts["subsystems"]["sensor"][0]["reviewer"]["reviewed_at"] = "2026-12-07T02:00:00Z"
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_ts)

        # failed status without any failure record fails; with failure record passes.
        failed_empty = copy.deepcopy(self.anthro_doc)
        failed_empty["subsystems"]["compute"][0]["status"] = "failed"
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(failed_empty)

        failed_ok = copy.deepcopy(failed_empty)
        failed_ok["subsystems"]["compute"][0]["failures"] = [
            {
                "failure_id": "fail-thermal-001",
                "mode": "thermal_throttle",
                "severity": "high",
                "occurred_at": "2026-12-07T01:30:00Z",
                "description": "Compute board throttled at 88 C during load test.",
                "mitigation_status": "open",
            }
        ]
        validate_subsystem_evidence_doc(failed_ok)

    def test_protective_functions_reject_ordinary_benchmarks_and_simulation_proof(self) -> None:
        # Flipping top-level separation booleans fails.
        bad_sep = copy.deepcopy(self.anthro_doc)
        bad_sep["protective_functions_and_stopping"]["separate_from_task_benchmarks"] = False
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_sep)

        bad_accept = copy.deepcopy(self.anthro_doc)
        bad_accept["protective_functions_and_stopping"]["ordinary_task_benchmarks_accepted_as_proof"] = True
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_accept)

        # Every forbidden protective source type fails closed.
        for bad_src in sorted(FORBIDDEN_PROTECTIVE_SOURCE_TYPES):
            doc = copy.deepcopy(self.anthro_doc)
            fn = doc["protective_functions_and_stopping"]["functions"]["e_stop_latency"]
            fn["status"] = "bench_measured"
            fn["evidence_source_type"] = bad_src
            fn["measurements"] = [_valid_measured_record("estop_latency_ms", 14.0)]
            fn["reviewer"] = _valid_owner_approval()
            with self.assertRaises(TaskContractError, msg=f"source={bad_src!r} should fail"):
                validate_subsystem_evidence_doc(doc)

        # Citing ordinary task benchmark or simulation_only in references fails closed.
        for bad_ref in (
            "humanoid-robotics/benchmark-result/1",
            "benchmarks/locomotion_benchmark.py",
            "robots/anthro-01/policies/smoke_untrained.json",
            "settlement-sim/contribution/1",
            "experiments/settlement_runs/example_valid_contribution.json",
            "mujoco_rollout_01.json",
            "tools/anthro/workbench_reach_qp.py",
            "benchmark_run_seed42",
            "simulation_only_run_42",
        ):
            doc = copy.deepcopy(self.anthro_doc)
            fn = doc["protective_functions_and_stopping"]["functions"]["stopping_distance_and_time"]
            fn["status"] = "bench_measured"
            fn["evidence_source_type"] = "dedicated_safety_bench_test"
            fn["measurements"] = [_valid_measured_record("stopping_distance_m", 0.12)]
            fn["references"] = [bad_ref]
            fn["reviewer"] = _valid_owner_approval()
            with self.assertRaises(TaskContractError, msg=f"ref={bad_ref!r} should fail"):
                validate_subsystem_evidence_doc(doc)

        # Citing simulation/benchmark/mujoco in test_rig_id or uncertainty.method fails closed.
        for bad_field, bad_val in (
            ("rig", "mujoco-4.1.0-cpu"),
            ("method", "simulation_only_monte_carlo"),
            ("method", "locomotion_benchmark"),
        ):
            doc = copy.deepcopy(self.anthro_doc)
            fn = doc["protective_functions_and_stopping"]["functions"]["e_stop_latency"]
            fn["status"] = "bench_measured"
            fn["evidence_source_type"] = "dedicated_safety_bench_test"
            rec = _valid_measured_record("estop_latency_ms", 11.0)
            if bad_field == "rig":
                rec["test_rig_id"] = bad_val
            else:
                rec["uncertainty"]["method"] = bad_val
            fn["measurements"] = [rec]
            fn["references"] = ["safety-lab-report-2026-estop-01"]
            fn["reviewer"] = _valid_owner_approval()
            with self.assertRaises(TaskContractError, msg=f"{bad_field}={bad_val!r} should fail"):
                validate_subsystem_evidence_doc(doc)

        # bench_measured protective function with empty references fails closed.
        no_refs = copy.deepcopy(self.anthro_doc)
        fn = no_refs["protective_functions_and_stopping"]["functions"]["e_stop_latency"]
        fn["status"] = "bench_measured"
        fn["evidence_source_type"] = "dedicated_safety_bench_test"
        fn["measurements"] = [_valid_measured_record("estop_latency_ms", 12.0)]
        fn["references"] = []
        fn["reviewer"] = _valid_owner_approval()
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(no_refs)

        # failed protective function with evidence_source_type='none' and measurements fails closed.
        bad_failed = copy.deepcopy(self.anthro_doc)
        fn = bad_failed["protective_functions_and_stopping"]["functions"]["e_stop_latency"]
        fn["status"] = "failed"
        fn["evidence_source_type"] = "none"
        fn["measurements"] = [_valid_measured_record("estop_latency_ms", 99.0)]
        fn["failures"] = [
            {
                "failure_id": "fail-estop-001",
                "mode": "relay_latch",
                "severity": "critical",
                "occurred_at": "2026-12-07T01:30:00Z",
                "description": "Relay exceeded latency threshold.",
                "mitigation_status": "open",
            }
        ]
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_failed)

        # Unapproved bench_measured protective function reports explicit reviewer blocker.
        unapproved_prot = copy.deepcopy(self.anthro_doc)
        fn = unapproved_prot["protective_functions_and_stopping"]["functions"]["e_stop_latency"]
        fn["status"] = "bench_measured"
        fn["evidence_source_type"] = "dedicated_safety_bench_test"
        fn["measurements"] = [_valid_measured_record("estop_latency_ms", 12.0)]
        fn["references"] = ["safety-lab-report-2026-estop-01"]
        unapproved_summary = validate_subsystem_evidence_doc(unapproved_prot)
        self.assertIn(
            "protective:e_stop_latency:reviewer_pending_owner_review",
            unapproved_summary["missing_blockers"],
        )
        self.assertFalse(unapproved_summary["stage2_evidence_complete"])

        # Complete Stage 2 ledger (all 5 subsystems + all 4 protective functions approved)
        # marks stage2_evidence_complete=True while preserving BG-001..015 UNRESOLVED.
        complete_doc = copy.deepcopy(self.anthro_doc)
        for cat in REQUIRED_SUBSYSTEM_CATEGORIES:
            cand = complete_doc["subsystems"][cat][0]
            cand["status"] = "bench_measured"
            cand["bench_measurements"] = [_valid_measured_record(f"{cat}_metric", 10.0)]
            cand["reviewer"] = _valid_owner_approval()
        for fn_name in REQUIRED_PROTECTIVE_FUNCTIONS:
            fn = complete_doc["protective_functions_and_stopping"]["functions"][fn_name]
            fn["status"] = "bench_measured"
            fn["evidence_source_type"] = "dedicated_safety_bench_test"
            fn["measurements"] = [_valid_measured_record(f"{fn_name}_val", 8.0)]
            fn["references"] = [f"safety-lab-2026-{fn_name}"]
            fn["reviewer"] = _valid_owner_approval()
        complete_summary = validate_subsystem_evidence_doc(complete_doc)
        self.assertTrue(complete_summary["stage2_evidence_complete"])
        self.assertEqual(
            complete_summary["missing_blockers"],
            ["site_gates:BG-001..BG-015:UNRESOLVED"],
        )

        # Citing simulation_only provenance inside protective measurements fails closed.
        bad_pmeas = copy.deepcopy(self.anthro_doc)
        fn = bad_pmeas["protective_functions_and_stopping"]["functions"]["safe_torque_off_passive_limp"]
        fn["status"] = "bench_measured"
        fn["evidence_source_type"] = "dedicated_safety_bench_test"
        sim_meas = _valid_measured_record("torque_decay_ms", 8.0)
        sim_meas["measurement_provenance"] = "simulation_only"
        fn["measurements"] = [sim_meas]
        fn["reviewer"] = _valid_owner_approval()
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(bad_pmeas)

        # Dedicated safety bench test with valid measurement + owner approval passes.
        good_prot = copy.deepcopy(self.anthro_doc)
        fn = good_prot["protective_functions_and_stopping"]["functions"]["e_stop_latency"]
        fn["status"] = "bench_measured"
        fn["evidence_source_type"] = "dedicated_safety_bench_test"
        fn["measurements"] = [_valid_measured_record("estop_latency_ms", 12.0)]
        fn["references"] = ["safety-lab-report-2026-estop-01"]
        fn["reviewer"] = _valid_owner_approval()
        summary = validate_subsystem_evidence_doc(good_prot)
        self.assertEqual(summary["protective_functions_status"]["e_stop_latency"], "bench_measured")
        self.assertFalse(summary["stage2_evidence_complete"])

    def test_boundaries_strict_json_prototype_pollution_and_host_paths_rejected(self) -> None:
        # Boundary tampering fails closed.
        for key, bad_val in (
            ("simulation_only", False),
            ("physical_operation_authorized", True),
            ("manufacturing_release", True),
            ("human_review_required", False),
            ("gates_unresolved", False),
        ):
            doc = copy.deepcopy(self.anthro_doc)
            doc["boundaries"][key] = bad_val
            with self.assertRaises(TaskContractError):
                validate_subsystem_evidence_doc(doc)

        # Dropping or duplicating a BG-* gate fails closed.
        drop_gate = copy.deepcopy(self.anthro_doc)
        drop_gate["boundaries"]["unresolved_gate_ids"] = list(EXPECTED_BUNKER_GATE_IDS[:-1])
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(drop_gate)

        dup_gate = copy.deepcopy(self.anthro_doc)
        dup_gate["boundaries"]["unresolved_gate_ids"].append("BG-001")
        with self.assertRaises(TaskContractError):
            validate_subsystem_evidence_doc(dup_gate)

        # Prototype pollution key fails closed.
        for proto in ("__proto__", "constructor", "prototype", "PROTOTYPE"):
            pdoc = copy.deepcopy(self.anthro_doc)
            pdoc["subsystems"]["actuator"][0][proto] = 1
            with self.assertRaises(TaskContractError):
                validate_subsystem_evidence_doc(pdoc)

        # Host path leak fails closed.
        for host_tok in ("/work" + "space/x", "/ho" + "me/u/y", "/Us" + "ers/dev/z", "C" + ":\\tmp\\a"):
            hdoc = copy.deepcopy(self.anthro_doc)
            hdoc["notes"] = f"ref: {host_tok}"
            with self.assertRaises(TaskContractError):
                validate_subsystem_evidence_doc(hdoc)

        # Duplicate keys, NaN, NUL, oversized bytes, and CLI exit 2.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dup = root / "dup.json"
            dup.write_text(
                ANTHRO_LEDGER_PATH.read_text(encoding="ascii").replace(
                    f'"schema": "{SCHEMA}"',
                    f'"schema": "{SCHEMA}", "schema": "{SCHEMA}"',
                ),
                encoding="ascii",
            )
            with self.assertRaises(TaskContractError):
                audit_subsystem_evidence(dup)

            with self.assertRaises(SystemExit) as ctx:
                cli_main(["audit-subsystem-evidence", str(dup)])
            self.assertEqual(ctx.exception.code, 2)

            nan_f = root / "nan.json"
            nan_doc = copy.deepcopy(self.anthro_doc)
            nan_doc["subsystems"]["actuator"][0]["status"] = "bench_measured"
            nan_doc["subsystems"]["actuator"][0]["bench_measurements"] = [_valid_measured_record()]
            nan_raw = json.dumps(nan_doc).replace("12.5", "NaN")
            nan_f.write_text(nan_raw, encoding="ascii")
            with self.assertRaises(TaskContractError):
                audit_subsystem_evidence(nan_f)

            nul_f = root / "nul.json"
            nul_f.write_bytes(ANTHRO_LEDGER_PATH.read_bytes() + b"\x00")
            with self.assertRaises(TaskContractError):
                audit_subsystem_evidence(nul_f)

            big = copy.deepcopy(self.anthro_doc)
            big["notes"] = "a" * (MAX_LEDGER_BYTES + 16)
            with self.assertRaises(TaskContractError):
                validate_subsystem_evidence_doc(big, raw_bytes=json.dumps(big).encode("ascii"))

            # Duplicate ledger_id across files fails closed.
            (root / "a.json").write_bytes(ANTHRO_LEDGER_PATH.read_bytes())
            (root / "b.json").write_bytes(ANTHRO_LEDGER_PATH.read_bytes())
            with self.assertRaises(TaskContractError):
                audit_subsystem_evidence([root / "a.json", root / "b.json"])


if __name__ == "__main__":
    unittest.main()
