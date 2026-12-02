"""Tests for settlement-002 7-site contribution and fabrication-spares request ledger.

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
    allocate_multisite_robot_labor,
    audit_links,
    build_fleet_spares_ledger,
    build_settlement_multisite_contribution,
    canonical_json_bytes,
    check_safe_output_path,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_multisite import (
    CONTRIBUTION_V2_SCHEMA,
    PINNED_SCENARIO_V2_BYTES,
    PINNED_SCENARIO_V2_SHA256,
    SPARES_LEDGER_SCHEMA,
)
from humanoid_robotics.settlement_005_contract import RETIRED_REPOS

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = REPO_ROOT.parent

SETTLEMENT_V2_DIR = REPO_ROOT / "examples/settlement-002"
SCENARIO_V2_PATH = SETTLEMENT_V2_DIR / "scenario.json"
CONTRIBUTION_V2_PATH = SETTLEMENT_V2_DIR / "contribution.json"
SPARES_LEDGER_PATH = SETTLEMENT_V2_DIR / "spares-requests.json"

SETTLEMENT_V1_DIR = REPO_ROOT / "examples/settlement-001"

REGISTRY_PATH = REPO_ROOT / "examples/robot-operations-registry.json"
CYCLES_PATH = REPO_ROOT / "examples/operating-cycles-reviewed.json"
SWEEP_PATH = REPO_ROOT / "examples/inert-transfer-sweep-report.json"

CONTRIBUTION_V2_BYTES = 42422
CONTRIBUTION_V2_SHA256 = (
    "692db7ffabc3f8b3ebd01fa485d72b997a527f3aabf3c48f103105d66e888d45"
)
SPARES_LEDGER_BYTES = 91216
SPARES_LEDGER_SHA256 = (
    "3ad39720c0bb1ca0698c0b534fb013a7a119c02260619343d765fcd631e23a29"
)

# Pinned settlement-001 digests that MUST remain untouched.
SETTLEMENT_V1_PINS = {
    "scenario.json": "7f0afd3e4553a3ba2560fba8256aba6ba68c4c8fb0c75b495e51cb2317f73e00",
    "contribution.json": "1cc00f5c613f776061736ba26a16925565142b673b617b6878c73fb8436d3e61",
    "robot-labor-requests.json": "c7d7bea1d9a62c002bed7f52b319af477932fe07274bb92bfbe2ede2db9835d6",
    "robot-labor-allocation.json": "fc81dd06e2704d5d4599faa3a7f3128bd2625b52933544f56dc1ae8f944dc23f",
}

EXPECTED_SITE_IDS = [
    "earth-subsurface",
    "earth-underwater",
    "mars-subsurface",
    "moon-subsurface",
    "orbital-station",
    "satellite-platform",
    "sky-island",
]

REQUIRED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "scenario_id",
        "scenario_sha256",
        "repo",
        "zone_id",
        "synthetic",
        "site_profiles",
        "services",
        "dependencies",
        "gates",
        "generated_by",
    }
)
REQUIRED_SITE_PROFILE_KEYS = frozenset(
    {"site_id", "applicability", "applicability_note", "resources"}
)
REQUIRED_RESOURCE_KEYS = frozenset(
    {"resource", "direction", "value", "status", "basis", "source_ref"}
)
REQUIRED_SERVICE_KEYS = frozenset(
    {"service_id", "direction", "counterpart_zone", "status", "description"}
)
REQUIRED_DEPENDENCY_KEYS = frozenset({"on_repo", "reason"})
EXPECTED_PART_CATEGORIES = [
    "actuator_brackets",
    "cable_guides",
    "dust_seals",
    "gripper_pads",
]


class SettlementMultisiteTests(unittest.TestCase):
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

    # Scenario, contribution, and spares-ledger byte & SHA-256 pins

    def test_vendored_scenario_v2_matches_pinned_sha256_and_byte_size(self):
        raw = SCENARIO_V2_PATH.read_bytes()
        self.assertEqual(len(raw), PINNED_SCENARIO_V2_BYTES)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PINNED_SCENARIO_V2_SHA256)

    def test_committed_contribution_v2_matches_fresh_emitter_and_sha256_pin(self):
        committed = CONTRIBUTION_V2_PATH.read_bytes()
        self.assertEqual(len(committed), CONTRIBUTION_V2_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), CONTRIBUTION_V2_SHA256)

        fresh_obj = build_settlement_multisite_contribution(repo_root=REPO_ROOT)
        self.assertEqual(canonical_json_bytes(fresh_obj), committed)

        out = self.root / "fresh-contribution-v2.json"
        rc, stdout = self._run_cli("emit-settlement-002", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], CONTRIBUTION_V2_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["sha256"], CONTRIBUTION_V2_SHA256)
        self.assertEqual(receipt["bytes"], CONTRIBUTION_V2_BYTES)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-settlement-002")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    def test_committed_spares_ledger_matches_fresh_emitter_and_sha256_pin(self):
        committed = SPARES_LEDGER_PATH.read_bytes()
        self.assertEqual(len(committed), SPARES_LEDGER_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), SPARES_LEDGER_SHA256)

        fresh_obj = build_fleet_spares_ledger(repo_root=REPO_ROOT)
        self.assertEqual(canonical_json_bytes(fresh_obj), committed)

        out = self.root / "fresh-spares.json"
        rc, stdout = self._run_cli("fleet-spares-ledger", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], SPARES_LEDGER_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["sha256"], SPARES_LEDGER_SHA256)
        self.assertEqual(receipt["bytes"], SPARES_LEDGER_BYTES)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("fleet-spares-ledger")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    # Contract schema and 7-site invariants

    def test_contribution_v2_satisfies_all_7_site_contract_invariants(self):
        scenario = json.loads(SCENARIO_V2_PATH.read_text(encoding="utf-8"))
        contrib = json.loads(CONTRIBUTION_V2_PATH.read_text(encoding="utf-8"))

        self.assertEqual(set(contrib.keys()), REQUIRED_TOP_LEVEL_KEYS)
        self.assertEqual(contrib["schema"], CONTRIBUTION_V2_SCHEMA)
        self.assertEqual(contrib["scenario_id"], "settlement-002")
        self.assertEqual(contrib["scenario_sha256"], PINNED_SCENARIO_V2_SHA256)
        self.assertEqual(contrib["repo"], "humanoid-robotics")
        self.assertEqual(contrib["zone_id"], "robotics-bay")
        self.assertIs(contrib["synthetic"], True)

        site_profiles = contrib["site_profiles"]
        self.assertEqual(len(site_profiles), 7)
        self.assertEqual([sp["site_id"] for sp in site_profiles], EXPECTED_SITE_IDS)

        canonical_resources = scenario["resources"]
        self.assertEqual(len(canonical_resources), 9)

        expected_site_metrics = {
            "earth-subsurface": ("applicable", "derived", 7.671429, 20.380952, 7.671429),
            "earth-underwater": ("limited_envelope", "derived", 6.0, 12.0, 6.0),
            "mars-subsurface": ("limited_envelope", "declared_assumption", 6.353572, 16.485714, 6.353572),
            "moon-subsurface": ("limited_envelope", "declared_assumption", 5.886429, 15.047619, 5.886429),
            "orbital-station": ("limited_envelope", "declared_assumption", 3.0, 6.0, 3.0),
            "satellite-platform": ("limited_envelope", "declared_assumption", 1.0, 2.0, 0.0),
            "sky-island": ("limited_envelope", "derived", 6.0, 12.0, 6.0),
        }

        unmodeled_resources = (
            "water_l_per_day",
            "floor_area_m2",
            "drone_flight_minutes_per_day",
            "oxygen_kg_per_day",
            "consumables_kg_per_day",
            "food_kcal_per_day",
        )

        for sp in site_profiles:
            self.assertEqual(set(sp.keys()), REQUIRED_SITE_PROFILE_KEYS)
            sid = sp["site_id"]
            exp_app, exp_status, exp_robot, exp_elec, exp_crew = expected_site_metrics[sid]
            self.assertEqual(sp["applicability"], exp_app)
            self.assertTrue(sp["applicability_note"].strip())

            seen_resources = set()
            seen_pairs = set()
            by_res = {}
            for entry in sp["resources"]:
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
                by_res[res] = entry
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

            self.assertEqual(by_res["robot_hours_per_day"]["direction"], "supply")
            self.assertEqual(by_res["robot_hours_per_day"]["status"], exp_status)
            self.assertEqual(by_res["robot_hours_per_day"]["value"], exp_robot)

            self.assertEqual(by_res["electricity_kwh_per_day"]["direction"], "demand")
            self.assertEqual(by_res["electricity_kwh_per_day"]["status"], exp_status)
            self.assertEqual(by_res["electricity_kwh_per_day"]["value"], exp_elec)

            self.assertEqual(by_res["crew_hours_per_day"]["direction"], "demand")
            self.assertEqual(by_res["crew_hours_per_day"]["status"], exp_status)
            self.assertEqual(by_res["crew_hours_per_day"]["value"], exp_crew)
            if sid == "satellite-platform":
                self.assertIn("remote", by_res["crew_hours_per_day"]["basis"].lower())

            for unmodeled in unmodeled_resources:
                self.assertEqual(by_res[unmodeled]["status"], "not_assessed")
                self.assertIsNone(by_res[unmodeled]["value"])

        # Services verification
        valid_zones = {z["zone_id"] for z in scenario["zones"]}
        canonical_services = {s["service_id"] for s in scenario["services"]}
        by_svc = {}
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
            self.assertNotIn(key, by_svc)
            by_svc[key] = svc

        self.assertEqual(
            set(by_svc.keys()),
            {
                ("robot_labor", "provides", None),
                ("power_and_water_utilities", "needs", "life-support"),
                ("fabrication_bay_time", "needs", "fabrication-yard"),
                ("equipment_maintenance", "needs", "fabrication-yard"),
                ("crew_training", "needs", "training-center"),
            },
        )
        self.assertEqual(by_svc[("robot_labor", "provides", None)]["status"], "derived")
        self.assertEqual(by_svc[("power_and_water_utilities", "needs", "life-support")]["status"], "derived")
        fab_svc = by_svc[("fabrication_bay_time", "needs", "fabrication-yard")]
        self.assertEqual(fab_svc["status"], "derived")
        self.assertIn("examples/settlement-002/spares-requests.json", fab_svc["description"])
        self.assertIn("fabrication_release=false", fab_svc["description"])
        self.assertEqual(by_svc[("equipment_maintenance", "needs", "fabrication-yard")]["status"], "planned")
        self.assertEqual(by_svc[("crew_training", "needs", "training-center")]["status"], "derived")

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
        self.assertIn("fabrication_release=false", gates_blob)
        self.assertIn("eligible_for_fabrication=false", gates_blob)
        self.assertIn("manufacturing_release=false", gates_blob)
        self.assertIn("deep-space-ship", gates_blob)

    def test_hub_v2_validator_accepts_committed_contribution(self):
        hub_validator = WORKSPACE / "habitat-resource-sandbox/settlement_multisite.py"
        if not hub_validator.is_file():
            self.skipTest("sibling habitat-resource-sandbox/settlement_multisite.py not present")
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                str(hub_validator),
                "validate-contribution",
                str(CONTRIBUTION_V2_PATH),
                "--scenario",
                str(SCENARIO_V2_PATH),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("OK:", completed.stdout)
        self.assertIn("repo=humanoid-robotics", completed.stdout)
        self.assertIn("sites=7", completed.stdout)

    # Fabrication-spares ledger & multi-site allocation invariants

    def test_spares_ledger_invariants_conservation_and_cross_file_consistency(self):
        ledger = json.loads(SPARES_LEDGER_PATH.read_text(encoding="utf-8"))
        contrib = json.loads(CONTRIBUTION_V2_PATH.read_text(encoding="utf-8"))
        contrib_by_site = {sp["site_id"]: sp for sp in contrib["site_profiles"]}

        self.assertEqual(ledger["schema"], SPARES_LEDGER_SCHEMA)
        self.assertEqual(ledger["scenario_id"], "settlement-002")
        self.assertEqual(ledger["scenario_sha256"], PINNED_SCENARIO_V2_SHA256)
        self.assertEqual(ledger["horizon_days"], 30)
        self.assertEqual(ledger["repo"], "humanoid-robotics")
        self.assertEqual(ledger["zone_id"], "robotics-bay")
        self.assertEqual(ledger["target_repo"], "open-construction-equipment")
        self.assertEqual(ledger["target_zone"], "fabrication-yard")
        self.assertEqual(ledger["service_id"], "fabrication_bay_time")

        # Safety boundaries
        boundaries = ledger["boundaries"]
        self.assertIs(boundaries["synthetic"], True)
        self.assertEqual(boundaries["scope"], "simulation_only")
        self.assertIs(boundaries["simulation_only"], True)
        self.assertIs(boundaries["physical_operation_authorized"], False)
        self.assertIs(boundaries["fabrication_release"], False)
        self.assertIs(boundaries["eligible_for_fabrication"], False)
        self.assertIs(boundaries["manufacturing_release"], False)
        self.assertIs(boundaries["hardware_readiness_claimed"], False)
        self.assertIs(boundaries["consumable_mass_kg_imputed"], False)
        self.assertIs(boundaries["human_review_required"], True)
        self.assertIs(boundaries["gates_unresolved"], True)
        self.assertEqual(len(boundaries["unresolved_gate_ids"]), 15)
        self.assertEqual(boundaries["sustainability"], "not_assessed")

        self.assertEqual(
            [p["part_category"] for p in ledger["part_catalog"]],
            EXPECTED_PART_CATEGORIES,
        )
        for p in ledger["part_catalog"]:
            self.assertIsNone(p["mass_kg"])
            self.assertEqual(p["mass_status"], "not_assessed")

        self.assertEqual([s["site_id"] for s in ledger["site_ledgers"]], EXPECTED_SITE_IDS)

        summary = ledger["cross_site_summary"]
        self.assertEqual(summary["site_count"], 7)
        self.assertEqual(summary["peak_fabrication_bay_site"], "moon-subsurface")
        self.assertEqual(summary["peak_fabrication_bay_hours_per_week"], 2.986927)
        self.assertEqual(summary["min_fabrication_bay_site"], "satellite-platform")
        self.assertEqual(summary["min_fabrication_bay_hours_per_week"], 0.275625)

        for sl in ledger["site_ledgers"]:
            sid = sl["site_id"]
            c_res = {r["resource"]: r for r in contrib_by_site[sid]["resources"]}
            ftotals = sl["fleet_operations"]["totals"]
            self.assertEqual(ftotals["robot_hours_per_day"], c_res["robot_hours_per_day"]["value"])
            self.assertEqual(ftotals["electricity_kwh_per_day"], c_res["electricity_kwh_per_day"]["value"])
            self.assertEqual(ftotals["local_crew_hours_per_day"], c_res["crew_hours_per_day"]["value"])
            if sid == "satellite-platform":
                self.assertEqual(ftotals["local_crew_hours_per_day"], 0.0)
                self.assertEqual(ftotals["remote_supervision_hours_per_day"], 1.0)
            else:
                self.assertEqual(ftotals["remote_supervision_hours_per_day"], 0.0)

            alloc = sl["fleet_operations"]["zone_allocation"]
            self.assertEqual(alloc["overall_status"], "balanced")
            self.assertEqual(
                alloc["summary"]["total_allocated_hours_per_day"],
                ftotals["robot_hours_per_day"],
            )
            self.assertEqual(alloc["summary"]["total_deficit_hours_per_day"], 0.0)
            self.assertEqual(alloc["summary"]["total_unallocated_hours_per_day"], 0.0)

            reqs = sl["spares_requests"]
            self.assertEqual([r["part_category"] for r in reqs], EXPECTED_PART_CATEGORIES)
            parts_sum = Decimal("0")
            wk_sum = Decimal("0")
            day_sum = Decimal("0")
            hor_sum = Decimal("0")
            for req in reqs:
                self.assertEqual(req["target_repo"], "open-construction-equipment")
                self.assertEqual(req["target_zone"], "fabrication-yard")
                self.assertEqual(req["service_id"], "fabrication_bay_time")
                self.assertIsNone(req["part_mass_kg"])
                self.assertEqual(req["part_mass_status"], "not_assessed")
                parts_sum += Decimal(str(req["expected_parts_per_week"]))
                wk_sum += Decimal(str(req["fabrication_bay_hours_per_week"]))
                day_sum += Decimal(str(req["fabrication_bay_hours_per_day"]))
                hor_sum += Decimal(str(req["fabrication_bay_hours_per_horizon"]))

            st = sl["site_spares_totals"]
            self.assertEqual(Decimal(str(st["expected_parts_per_week"])), parts_sum)
            self.assertEqual(Decimal(str(st["fabrication_bay_hours_per_week"])), wk_sum)
            self.assertEqual(Decimal(str(st["fabrication_bay_hours_per_day"])), day_sum)
            self.assertEqual(Decimal(str(st["fabrication_bay_hours_per_horizon"])), hor_sum)
            self.assertEqual(st["part_mass_status"], "not_assessed")

            if sid in ("moon-subsurface", "mars-subsurface", "earth-subsurface", "earth-underwater", "sky-island"):
                self.assertEqual(st["dominant_part_category"], "dust_seals")
            else:
                self.assertEqual(st["dominant_part_category"], "gripper_pads")

    def test_multisite_robot_labor_allocation_contention_and_conservation(self):
        result = allocate_multisite_robot_labor(
            repo_root=REPO_ROOT,
            zone_requests=[
                {"zone_id": "life-support", "priority": 1, "requested_hours_per_day": 2.0, "rationale": "priority 1"},
                {"zone_id": "farm", "priority": 2, "requested_hours_per_day": 2.0, "rationale": "priority 2"},
                {"zone_id": "fabrication-yard", "priority": 3, "requested_hours_per_day": 2.0, "rationale": "priority 3"},
                {"zone_id": "bio-lab", "priority": 4, "requested_hours_per_day": 2.0, "rationale": "priority 4"},
            ],
        )
        self.assertEqual(result["site_count"], 7)
        by_site = {entry["site_id"]: entry for entry in result["sites"]}

        for sid in EXPECTED_SITE_IDS:
            alloc = by_site[sid]["allocation"]
            s = alloc["summary"]
            self.assertEqual(
                Decimal(str(s["total_allocated_hours_per_day"]))
                + Decimal(str(s["total_unallocated_hours_per_day"])),
                Decimal(str(s["total_available_hours_per_day"])),
                sid,
            )
            self.assertEqual(
                Decimal(str(s["total_allocated_hours_per_day"]))
                + Decimal(str(s["total_deficit_hours_per_day"])),
                Decimal(str(s["total_requested_hours_per_day"])),
                sid,
            )

        # bf-001 excluded on underwater, sky-island, orbital, satellite
        for sid in ("earth-underwater", "sky-island", "orbital-station", "satellite-platform"):
            bf_pool = by_site[sid]["allocation"]["by_platform"]["bf-001"]
            self.assertTrue(bf_pool["excluded"])
            self.assertEqual(bf_pool["available_hours_per_day"], 0.0)
            self.assertEqual(bf_pool["allocated_hours_per_day"], 0.0)

        # satellite-platform only has life-support and fabrication-yard eligible for pocket-pal
        sat_zones = {z["zone_id"]: z for z in by_site["satellite-platform"]["allocation"]["zones"]}
        self.assertEqual(sat_zones["life-support"]["allocated_hours_per_day"], 1.0)
        self.assertEqual(sat_zones["farm"]["eligible_platforms"], [])
        self.assertEqual(sat_zones["farm"]["allocated_hours_per_day"], 0.0)
        self.assertEqual(sat_zones["bio-lab"]["eligible_platforms"], [])

    # Safe --out symlink and overwrite guards

    def test_symlink_and_overwrite_guards_on_settlement_002_commands(self):
        # 1. Dangling symlink refused without creating target
        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        for cmd in (
            ("emit-settlement-002", "--out", str(dangling_link)),
            ("fleet-spares-ledger", "--out", str(dangling_link)),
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
            ("emit-settlement-002", "--out", str(existing_link), "--force"),
            ("fleet-spares-ledger", "--out", str(existing_link), "--force"),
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
        for cmd in (
            ("emit-settlement-002", "--out", str(nested), "--force"),
            ("fleet-spares-ledger", "--out", str(nested), "--force"),
        ):
            self._assert_cli_fails(cmd, "symlink parent")
            self.assertFalse((real_dir / "nested.json").exists())

        # 4. Directory path refused
        dir_path = self.root / "out-dir"
        dir_path.mkdir()
        self._assert_cli_fails(("emit-settlement-002", "--out", str(dir_path)), "is a directory")
        self._assert_cli_fails(("fleet-spares-ledger", "--out", str(dir_path)), "is a directory")

        # 5. Existing regular file refused without --force, allowed with --force
        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails(("emit-settlement-002", "--out", str(regular)), "refusing to overwrite")
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli("emit-settlement-002", "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), CONTRIBUTION_V2_PATH.read_bytes())

    # Strict JSON & fail-closed boundary tampering tests

    def test_strict_json_and_tampered_inputs_fail_closed(self):
        # Duplicate key rejected
        dup_scen = self.root / "dup-scenario.json"
        dup_scen.write_text('{"schema": "settlement-scenario/2", "schema": "dup"}', encoding="utf-8")
        self._assert_cli_fails(
            ("emit-settlement-002", "--scenario", str(dup_scen)),
            "duplicate JSON key: schema",
        )

        # NaN constant rejected
        nan_scen = self.root / "nan-scenario.json"
        nan_scen.write_text('{"schema": "settlement-scenario/2", "horizon_days": NaN}', encoding="utf-8")
        self._assert_cli_fails(
            ("fleet-spares-ledger", "--scenario", str(nan_scen)),
            "invalid JSON constant: NaN",
        )

        # Missing site in scenario rejected
        scen_obj = json.loads(SCENARIO_V2_PATH.read_text(encoding="utf-8"))
        scen_obj["sites"] = [s for s in scen_obj["sites"] if s["site_id"] != "moon-subsurface"]
        missing_site_scen = self.root / "missing-site.json"
        missing_site_scen.write_text(json.dumps(scen_obj), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "missing configured sites: moon-subsurface"):
            build_settlement_multisite_contribution(
                repo_root=REPO_ROOT, scenario_path=missing_site_scen
            )

        # Tampered registry physical_operation_authorized=True rejected
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg["operations"][0]["physical_operation_authorized"] = True
        bad_reg = self.root / "bad-registry.json"
        bad_reg.write_text(json.dumps(reg), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "forbidden true flags"):
            build_fleet_spares_ledger(repo_root=REPO_ROOT, registry_path=bad_reg)

        # Tampered operating-cycles resolving a BG-* gate rejected
        cyc = json.loads(CYCLES_PATH.read_text(encoding="utf-8"))
        cyc["human_gate_rollup"]["human_gates_resolved"] = 1
        bad_cyc = self.root / "bad-cycles.json"
        bad_cyc.write_text(json.dumps(cyc), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "BG-001..015"):
            build_settlement_multisite_contribution(
                repo_root=REPO_ROOT, operating_cycles_path=bad_cyc
            )

        # Tampered sweep checked_poses != 0 rejected
        swp = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
        swp["checked_poses"] = 1
        bad_swp = self.root / "bad-sweep.json"
        bad_swp.write_text(json.dumps(swp), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "checked_poses"):
            build_fleet_spares_ledger(repo_root=REPO_ROOT, sweep_report_path=bad_swp)

    # Pin integrity: all 55/55 audit-links and all settlement-001 files untouched

    def test_all_55_interface_pins_and_settlement_001_pins_remain_intact(self):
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

        for filename, expected_sha in SETTLEMENT_V1_PINS.items():
            path = SETTLEMENT_V1_DIR / filename
            self.assertTrue(path.is_file(), filename)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, filename)


if __name__ == "__main__":
    unittest.main()
