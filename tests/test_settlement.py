"""Tests for settlement-001 contribution emission and per-zone robot_labor allocation.

Checked-in fixtures are read in place, read-only; every generated, symlinked, or
tampered output is written strictly inside a temporary directory.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from humanoid_robotics import (
    TaskContractError,
    allocate_robot_labor,
    audit_links,
    build_settlement_contribution,
    canonical_json_bytes,
    check_safe_output_path,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement import (
    ALLOCATION_SCHEMA,
    CONTRIBUTION_SCHEMA,
    PINNED_SCENARIO_SHA256,
)
from humanoid_robotics.settlement_005_contract import RETIRED_REPOS

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = REPO_ROOT.parent
SETTLEMENT_DIR = REPO_ROOT / "examples/settlement-001"
SCENARIO_PATH = SETTLEMENT_DIR / "scenario.json"
CONTRIBUTION_PATH = SETTLEMENT_DIR / "contribution.json"
REQUESTS_PATH = SETTLEMENT_DIR / "robot-labor-requests.json"
ALLOCATION_PATH = SETTLEMENT_DIR / "robot-labor-allocation.json"

REGISTRY_PATH = REPO_ROOT / "examples/robot-operations-registry.json"
CYCLES_PATH = REPO_ROOT / "examples/operating-cycles-reviewed.json"
SWEEP_PATH = REPO_ROOT / "examples/inert-transfer-sweep-report.json"

SCENARIO_BYTES = 6432
CONTRIBUTION_SHA256 = "1cc00f5c613f776061736ba26a16925565142b673b617b6878c73fb8436d3e61"
REQUESTS_SHA256 = "c7d7bea1d9a62c002bed7f52b319af477932fe07274bb92bfbe2ede2db9835d6"
ALLOCATION_SHA256 = "fc81dd06e2704d5d4599faa3a7f3128bd2625b52933544f56dc1ae8f944dc23f"

REQUIRED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "scenario_id",
        "scenario_sha256",
        "repo",
        "zone_id",
        "site",
        "synthetic",
        "resources",
        "services",
        "dependencies",
        "gates",
        "generated_by",
    }
)
REQUIRED_RESOURCE_KEYS = frozenset(
    {"resource", "direction", "value", "status", "basis", "source_ref"}
)
REQUIRED_SERVICE_KEYS = frozenset(
    {"service_id", "direction", "counterpart_zone", "status", "description"}
)
REQUIRED_DEPENDENCY_KEYS = frozenset({"on_repo", "reason"})


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _run_cli(self, *argv):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(list(argv))
        return rc, stdout.getvalue()

    def _assert_cli_fails(self, argv, reason):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            cli_main(list(argv))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(reason, stderr.getvalue())

    # Scenario pin & committed contribution determinism

    def test_vendored_scenario_matches_pinned_sha256_and_byte_size(self):
        raw = SCENARIO_PATH.read_bytes()
        self.assertEqual(len(raw), SCENARIO_BYTES)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PINNED_SCENARIO_SHA256)

    def test_committed_contribution_matches_fresh_emitter_bytes_and_sha256_pin(self):
        committed = CONTRIBUTION_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(committed).hexdigest(), CONTRIBUTION_SHA256)

        fresh_obj = build_settlement_contribution(repo_root=REPO_ROOT)
        fresh_bytes = canonical_json_bytes(fresh_obj)
        self.assertEqual(fresh_bytes, committed)

        out = self.root / "fresh-contribution.json"
        rc, stdout = self._run_cli("emit-settlement", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], CONTRIBUTION_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["sha256"], CONTRIBUTION_SHA256)
        self.assertEqual(receipt["bytes"], len(committed))
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-settlement")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    def test_contribution_satisfies_all_contract_schema_invariants(self):
        scenario = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))
        contrib = json.loads(CONTRIBUTION_PATH.read_text(encoding="utf-8"))

        self.assertEqual(set(contrib.keys()), REQUIRED_TOP_LEVEL_KEYS)
        self.assertEqual(contrib["schema"], CONTRIBUTION_SCHEMA)
        self.assertEqual(contrib["scenario_id"], "settlement-001")
        self.assertEqual(contrib["scenario_sha256"], PINNED_SCENARIO_SHA256)
        self.assertEqual(contrib["repo"], "humanoid-robotics")
        self.assertEqual(contrib["zone_id"], "robotics-bay")
        self.assertEqual(contrib["site"], "earth-subsurface")
        self.assertIs(contrib["synthetic"], True)

        # Canonical resources coverage and status/value invariants
        canonical_resources = scenario["resources"]
        self.assertEqual(len(canonical_resources), 9)
        seen_resources = set()
        seen_pairs = set()
        by_resource = {}
        for entry in contrib["resources"]:
            self.assertEqual(set(entry.keys()), REQUIRED_RESOURCE_KEYS)
            res = entry["resource"]
            direction = entry["direction"]
            status = entry["status"]
            value = entry["value"]
            self.assertIn(res, canonical_resources)
            self.assertIn(direction, {"demand", "supply"})
            self.assertIn(status, {"derived", "declared_assumption", "not_assessed"})
            self.assertNotIn((res, direction), seen_pairs)
            seen_pairs.add((res, direction))
            seen_resources.add(res)
            by_resource[res] = entry
            if status == "not_assessed":
                self.assertIsNone(value)
            else:
                self.assertIsInstance(value, (int, float))
                self.assertNotIsInstance(value, bool)
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 0)
            self.assertTrue(entry["basis"].strip())
            self.assertTrue(entry["source_ref"].strip())
        self.assertEqual(seen_resources, set(canonical_resources))

        # Exact derived values vs not_assessed values
        self.assertEqual(by_resource["robot_hours_per_day"]["direction"], "supply")
        self.assertEqual(by_resource["robot_hours_per_day"]["status"], "derived")
        self.assertEqual(by_resource["robot_hours_per_day"]["value"], 7.671429)

        self.assertEqual(by_resource["electricity_kwh_per_day"]["direction"], "demand")
        self.assertEqual(by_resource["electricity_kwh_per_day"]["status"], "derived")
        self.assertEqual(by_resource["electricity_kwh_per_day"]["value"], 20.380952)

        self.assertEqual(by_resource["crew_hours_per_day"]["direction"], "demand")
        self.assertEqual(by_resource["crew_hours_per_day"]["status"], "derived")
        self.assertEqual(by_resource["crew_hours_per_day"]["value"], 7.671429)

        for unmodeled in (
            "water_l_per_day",
            "floor_area_m2",
            "drone_flight_minutes_per_day",
            "oxygen_kg_per_day",
            "consumables_kg_per_day",
            "food_kcal_per_day",
        ):
            self.assertEqual(by_resource[unmodeled]["status"], "not_assessed")
            self.assertIsNone(by_resource[unmodeled]["value"])

        # Services validation
        valid_zones = {z["zone_id"] for z in scenario["zones"]}
        canonical_services = {s["service_id"] for s in scenario["services"]}
        seen_svcs = set()
        for svc in contrib["services"]:
            self.assertEqual(set(svc.keys()), REQUIRED_SERVICE_KEYS)
            self.assertIn(svc["service_id"], canonical_services)
            self.assertIn(svc["direction"], {"provides", "needs"})
            if svc["counterpart_zone"] is not None:
                self.assertIn(svc["counterpart_zone"], valid_zones)
            self.assertIn(
                svc["status"],
                {"derived", "declared_assumption", "not_assessed", "evidence_only", "planned"},
            )
            key = (svc["service_id"], svc["direction"], svc["counterpart_zone"])
            self.assertNotIn(key, seen_svcs)
            seen_svcs.add(key)

        self.assertEqual(
            seen_svcs,
            {
                ("robot_labor", "provides", None),
                ("power_and_water_utilities", "needs", "life-support"),
                ("fabrication_bay_time", "needs", "fabrication-yard"),
                ("equipment_maintenance", "needs", "fabrication-yard"),
                ("crew_training", "needs", "training-center"),
            },
        )

        # Dependencies and gates
        self.assertTrue(contrib["dependencies"])
        for dep in contrib["dependencies"]:
            self.assertEqual(set(dep.keys()), REQUIRED_DEPENDENCY_KEYS)
            self.assertTrue(dep["on_repo"].strip())
            self.assertTrue(dep["reason"].strip())
        self.assertEqual(len(contrib["gates"]), len(set(contrib["gates"])))
        gates_blob = " ".join(contrib["gates"])
        self.assertIn("BG-001..015", gates_blob)
        self.assertIn("not_assessed", gates_blob)
        self.assertIn("manufacturing_release=false", gates_blob)

    def test_hub_validator_accepts_committed_contribution(self):
        hub_validator = WORKSPACE / "habitat-resource-sandbox/settlement.py"
        if not hub_validator.is_file():
            self.skipTest("sibling habitat-resource-sandbox/settlement.py not present")
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                str(hub_validator),
                "validate-contribution",
                str(CONTRIBUTION_PATH),
                "--scenario",
                str(SCENARIO_PATH),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("OK:", completed.stdout)
        self.assertIn("repo=humanoid-robotics", completed.stdout)

    # Allocation view determinism, logic, and edge cases

    def test_committed_allocation_view_matches_fresh_run_and_sha256_pin(self):
        self.assertEqual(hashlib.sha256(REQUESTS_PATH.read_bytes()).hexdigest(), REQUESTS_SHA256)
        committed = ALLOCATION_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(committed).hexdigest(), ALLOCATION_SHA256)

        fresh = allocate_robot_labor(repo_root=REPO_ROOT, requests_path=REQUESTS_PATH)
        self.assertEqual(canonical_json_bytes(fresh), committed)

        out = self.root / "fresh-allocation.json"
        rc, stdout = self._run_cli(
            "allocate-robot-labor",
            "--requests",
            str(REQUESTS_PATH),
            "--out",
            str(out),
        )
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], ALLOCATION_SCHEMA)
        self.assertEqual(receipt["sha256"], ALLOCATION_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        self.assertEqual(fresh["overall_status"], "deficit")
        summary = fresh["summary"]
        self.assertEqual(summary["total_available_hours_per_day"], 7.671429)
        self.assertEqual(summary["total_requested_hours_per_day"], 8.671429)
        self.assertEqual(summary["total_allocated_hours_per_day"], 7.671429)
        self.assertEqual(summary["total_unallocated_hours_per_day"], 0.0)
        self.assertEqual(summary["total_deficit_hours_per_day"], 1.0)
        self.assertEqual(summary["fulfilled_zone_count"], 3)
        self.assertEqual(summary["deficit_zone_count"], 1)

        by_zone = {row["zone_id"]: row for row in fresh["zones"]}
        self.assertEqual(by_zone["life-support"]["allocated_by_platform"], {"pocket-pal": 2.0})
        self.assertEqual(
            by_zone["farm"]["allocated_by_platform"],
            {"bf-001": 1.671429, "pocket-pal": 0.5},
        )
        self.assertEqual(by_zone["fabrication-yard"]["allocated_by_platform"], {"pocket-pal": 2.0})
        self.assertEqual(by_zone["bio-lab"]["allocated_hours_per_day"], 1.5)
        self.assertEqual(by_zone["bio-lab"]["deficit_hours_per_day"], 1.0)
        self.assertEqual(by_zone["bio-lab"]["status"], "partial_deficit")
        self.assertEqual(by_zone["bio-lab"]["fulfillment_fraction"], 0.6)

        boundaries = fresh["boundaries"]
        self.assertTrue(boundaries["synthetic"])
        self.assertEqual(boundaries["scope"], "simulation_only")
        self.assertFalse(boundaries["physical_operation_authorized"])
        self.assertFalse(boundaries["manufacturing_release"])
        self.assertFalse(boundaries["hardware_readiness_claimed"])
        self.assertTrue(boundaries["human_review_required"])
        self.assertTrue(boundaries["gates_unresolved"])
        self.assertEqual(len(boundaries["unresolved_gate_ids"]), 15)
        self.assertEqual(boundaries["sustainability"], "not_assessed")

    def test_allocation_registry_baseline_is_exact_and_balanced(self):
        result = allocate_robot_labor(repo_root=REPO_ROOT)
        self.assertEqual(result["request_source"], "registry_baseline")
        self.assertEqual(result["overall_status"], "balanced")
        self.assertIsNone(result["source_digests"]["requests_sha256"])

        summary = result["summary"]
        self.assertEqual(summary["total_available_hours_per_day"], 7.671429)
        self.assertEqual(summary["total_requested_hours_per_day"], 7.671429)
        self.assertEqual(summary["total_allocated_hours_per_day"], 7.671429)
        self.assertEqual(summary["total_unallocated_hours_per_day"], 0.0)
        self.assertEqual(summary["total_deficit_hours_per_day"], 0.0)
        self.assertEqual(summary["fulfilled_zone_count"], 4)
        self.assertEqual(summary["deficit_zone_count"], 0)

        by_zone = {row["zone_id"]: row for row in result["zones"]}
        self.assertEqual(by_zone["life-support"]["allocated_hours_per_day"], 1.5)
        self.assertEqual(by_zone["farm"]["allocated_hours_per_day"], 2.171429)
        self.assertEqual(by_zone["fabrication-yard"]["allocated_hours_per_day"], 1.5)
        self.assertEqual(by_zone["bio-lab"]["allocated_hours_per_day"], 2.5)

        rc, stdout = self._run_cli("allocate-robot-labor")
        self.assertEqual(rc, 0)
        self.assertEqual(stdout.encode("utf-8"), canonical_json_bytes(result))

    def test_allocation_surplus_mode_reports_unallocated_hours(self):
        result = allocate_robot_labor(
            repo_root=REPO_ROOT,
            zone_requests=[
                {"zone_id": "life-support", "priority": 1, "requested_hours_per_day": 1.0, "rationale": "low load"},
                {"zone_id": "farm", "priority": 2, "requested_hours_per_day": 1.0, "rationale": "low load"},
                {"zone_id": "fabrication-yard", "priority": 3, "requested_hours_per_day": 0.0, "rationale": "idle"},
                {"zone_id": "bio-lab", "priority": 4, "requested_hours_per_day": 1.0, "rationale": "low load"},
            ],
        )
        self.assertEqual(result["overall_status"], "surplus")
        s = result["summary"]
        self.assertEqual(s["total_allocated_hours_per_day"], 3.0)
        self.assertEqual(s["total_unallocated_hours_per_day"], 4.671429)
        self.assertEqual(s["total_deficit_hours_per_day"], 0.0)
        self.assertEqual(result["by_platform"]["bf-001"]["allocated_hours_per_day"], 1.0)
        self.assertEqual(result["by_platform"]["bf-001"]["unallocated_hours_per_day"], 0.671429)
        self.assertEqual(result["by_platform"]["pocket-pal"]["allocated_hours_per_day"], 2.0)
        self.assertEqual(result["by_platform"]["pocket-pal"]["unallocated_hours_per_day"], 4.0)
        by_zone = {row["zone_id"]: row for row in result["zones"]}
        self.assertEqual(by_zone["fabrication-yard"]["status"], "zero_request")
        self.assertEqual(by_zone["fabrication-yard"]["fulfillment_fraction"], 1.0)

    def test_allocation_constrained_deficit_respects_platform_domain_eligibility(self):
        # bf-001 is eligible ONLY for farm; bio-lab cannot absorb unused bf-001 hours.
        result = allocate_robot_labor(
            repo_root=REPO_ROOT,
            zone_requests=[
                {"zone_id": "farm", "priority": 1, "requested_hours_per_day": 0.5, "rationale": "partial bf001"},
                {"zone_id": "bio-lab", "priority": 2, "requested_hours_per_day": 7.0, "rationale": "exceeds pocket-pal"},
                {"zone_id": "drone-ops", "priority": 3, "requested_hours_per_day": 1.0, "rationale": "unregistered zone"},
            ],
        )
        self.assertEqual(result["overall_status"], "constrained_deficit")
        s = result["summary"]
        self.assertEqual(s["total_allocated_hours_per_day"], 6.5)
        self.assertEqual(s["total_unallocated_hours_per_day"], 1.171429)
        self.assertEqual(s["total_deficit_hours_per_day"], 2.0)

        # Exact Decimal conservation invariants
        self.assertEqual(
            Decimal(str(s["total_allocated_hours_per_day"]))
            + Decimal(str(s["total_unallocated_hours_per_day"])),
            Decimal(str(s["total_available_hours_per_day"])),
        )
        self.assertEqual(
            Decimal(str(s["total_allocated_hours_per_day"]))
            + Decimal(str(s["total_deficit_hours_per_day"])),
            Decimal(str(s["total_requested_hours_per_day"])),
        )

        by_zone = {row["zone_id"]: row for row in result["zones"]}
        self.assertEqual(by_zone["farm"]["allocated_by_platform"], {"bf-001": 0.5, "pocket-pal": 0.0})
        self.assertEqual(by_zone["bio-lab"]["allocated_hours_per_day"], 6.0)
        self.assertEqual(by_zone["bio-lab"]["deficit_hours_per_day"], 1.0)
        self.assertEqual(by_zone["bio-lab"]["status"], "partial_deficit")
        self.assertEqual(by_zone["drone-ops"]["eligible_platforms"], [])
        self.assertEqual(by_zone["drone-ops"]["allocated_hours_per_day"], 0.0)
        self.assertEqual(by_zone["drone-ops"]["deficit_hours_per_day"], 1.0)
        self.assertEqual(by_zone["drone-ops"]["status"], "unmet_deficit")
        self.assertEqual(by_zone["drone-ops"]["fulfillment_fraction"], 0.0)

    def test_allocation_priority_tie_breaks_deterministically_by_zone_id(self):
        result = allocate_robot_labor(
            repo_root=REPO_ROOT,
            zone_requests=[
                {"zone_id": "life-support", "priority": 1, "requested_hours_per_day": 4.0, "rationale": "tie"},
                {"zone_id": "bio-lab", "priority": 1, "requested_hours_per_day": 4.0, "rationale": "tie"},
            ],
        )
        self.assertEqual([z["zone_id"] for z in result["zones"]], ["bio-lab", "life-support"])
        self.assertEqual(result["zones"][0]["allocated_hours_per_day"], 4.0)
        self.assertEqual(result["zones"][1]["allocated_hours_per_day"], 2.0)
        self.assertEqual(result["zones"][1]["deficit_hours_per_day"], 2.0)

    # Safe --out symlink and overwrite guards

    def test_symlink_and_overwrite_guards_on_emit_and_allocate(self):
        # 1. Dangling symlink refused without creating target
        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        for cmd in (
            ("emit-settlement", "--out", str(dangling_link)),
            ("allocate-robot-labor", "--out", str(dangling_link)),
        ):
            self._assert_cli_fails(cmd, "symlink")
            self.assertTrue(dangling_link.is_symlink())
            self.assertFalse(dangling_target.exists())

        # 2. Existing symlink refused even with --force
        real_target = self.root / "real-target.json"
        real_target.write_text("keep-me", encoding="utf-8")
        existing_link = self.root / "existing-link.json"
        existing_link.symlink_to(real_target)
        for cmd in (
            ("emit-settlement", "--out", str(existing_link), "--force"),
            ("allocate-robot-labor", "--out", str(existing_link), "--force"),
        ):
            self._assert_cli_fails(cmd, "symlink")
            self.assertEqual(real_target.read_text(encoding="utf-8"), "keep-me")

        # 3. Symlinked parent directory refused even with --force
        real_dir = self.root / "real-dir"
        real_dir.mkdir()
        link_dir = self.root / "link-dir"
        link_dir.symlink_to(real_dir)
        nested = link_dir / "nested.json"
        with self.assertRaisesRegex(TaskContractError, "symlink parent"):
            check_safe_output_path(nested, force=True)
        self._assert_cli_fails(("emit-settlement", "--out", str(nested), "--force"), "symlink parent")
        self.assertFalse((real_dir / "nested.json").exists())

        # 4. Directory path refused
        dir_path = self.root / "out-dir"
        dir_path.mkdir()
        self._assert_cli_fails(("emit-settlement", "--out", str(dir_path)), "is a directory")

        # 5. Existing regular file refused without --force, allowed with --force
        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails(("emit-settlement", "--out", str(regular)), "refusing to overwrite")
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli("emit-settlement", "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), CONTRIBUTION_PATH.read_bytes())

    # Strict JSON & fail-closed boundary tampering tests

    def test_duplicate_json_key_and_non_finite_constant_fail_closed(self):
        dup_scenario = self.root / "dup-scenario.json"
        dup_scenario.write_text('{"schema": "settlement-scenario/1", "schema": "dup"}', encoding="utf-8")
        self._assert_cli_fails(
            ("emit-settlement", "--scenario", str(dup_scenario)),
            "duplicate JSON key: schema",
        )

        nan_reqs = self.root / "nan-requests.json"
        nan_reqs.write_text(
            '{"schema": "humanoid-robotics/robot-labor-requests/1", "requests": [{"requested_hours_per_day": NaN}]}',
            encoding="utf-8",
        )
        self._assert_cli_fails(
            ("allocate-robot-labor", "--requests", str(nan_reqs)),
            "invalid JSON constant: NaN",
        )

    def test_tampered_boundary_flags_and_gates_fail_closed(self):
        # Tampered registry physical_operation_authorized=True
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg["operations"][0]["physical_operation_authorized"] = True
        bad_reg = self.root / "bad-registry.json"
        bad_reg.write_text(json.dumps(reg), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "forbidden true flags"):
            build_settlement_contribution(repo_root=REPO_ROOT, registry_path=bad_reg)

        # Tampered operating-cycles resolving a BG-* gate
        cyc = json.loads(CYCLES_PATH.read_text(encoding="utf-8"))
        cyc["human_gate_rollup"]["human_gates_resolved"] = 1
        bad_cyc = self.root / "bad-cycles.json"
        bad_cyc.write_text(json.dumps(cyc), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "BG-001..015"):
            build_settlement_contribution(repo_root=REPO_ROOT, operating_cycles_path=bad_cyc)

        # Tampered sweep checked_poses != 0
        swp = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
        swp["checked_poses"] = 1
        bad_swp = self.root / "bad-sweep.json"
        bad_swp.write_text(json.dumps(swp), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "checked_poses"):
            build_settlement_contribution(repo_root=REPO_ROOT, sweep_report_path=bad_swp)

        # Unknown site rejected
        with self.assertRaisesRegex(TaskContractError, "scenario.sites"):
            build_settlement_contribution(repo_root=REPO_ROOT, site="jupiter-cloud")

    def test_invalid_zone_requests_fail_closed(self):
        with self.assertRaisesRegex(TaskContractError, "not declared in scenario.zones"):
            allocate_robot_labor(
                repo_root=REPO_ROOT,
                zone_requests=[
                    {"zone_id": "unknown-zone", "priority": 1, "requested_hours_per_day": 1.0, "rationale": "x"}
                ],
            )
        with self.assertRaisesRegex(TaskContractError, "duplicate requesting zone_id"):
            allocate_robot_labor(
                repo_root=REPO_ROOT,
                zone_requests=[
                    {"zone_id": "farm", "priority": 1, "requested_hours_per_day": 1.0, "rationale": "a"},
                    {"zone_id": "farm", "priority": 2, "requested_hours_per_day": 1.0, "rationale": "b"},
                ],
            )
        with self.assertRaisesRegex(TaskContractError, "non-negative"):
            allocate_robot_labor(
                repo_root=REPO_ROOT,
                zone_requests=[
                    {"zone_id": "farm", "priority": 1, "requested_hours_per_day": -0.5, "rationale": "neg"}
                ],
            )
        with self.assertRaisesRegex(TaskContractError, "at most one"):
            allocate_robot_labor(
                repo_root=REPO_ROOT,
                requests_path=REQUESTS_PATH,
                zone_requests=[
                    {"zone_id": "farm", "priority": 1, "requested_hours_per_day": 1.0, "rationale": "dup"}
                ],
            )

    # Verify all existing interface manifest pins stay intact

    def test_all_three_existing_link_manifests_remain_intact(self):
        expected_counts = (
            ("interfaces/portfolio-links.json", 15),
            ("interfaces/wave2-portfolio-links.json", 19),
            ("interfaces/wave4-portfolio-links.json", 21),
        )
        retired = set(RETIRED_REPOS)
        total_matched = 0
        total_retired_missing = 0
        for relpath, expected in expected_counts:
            manifest = json.loads((REPO_ROOT / relpath).read_text(encoding="utf-8"))
            report = audit_links(manifest, WORKSPACE)
            self.assertEqual(report["link_count"], expected, relpath)
            self.assertTrue(report["active_inputs_compatible"], relpath)
            self.assertEqual(report["mismatched"], [], relpath)
            missing_links = [row for row in report["links"] if not row["exists"]]
            self.assertEqual(len(missing_links), len(report["missing"]), relpath)
            for row in missing_links:
                self.assertIn(row["project"], retired, relpath)
                self.assertFalse((WORKSPACE / row["project"]).exists(), relpath)
                self.assertNotEqual(row["status"], "active_input", relpath)
            self.assertEqual(
                report["matching_pin_count"] + len(missing_links), expected, relpath
            )
            total_matched += report["matching_pin_count"]
            total_retired_missing += len(missing_links)
        self.assertEqual(total_matched + total_retired_missing, 55)
        self.assertGreaterEqual(total_matched, 49)


if __name__ == "__main__":
    unittest.main()
