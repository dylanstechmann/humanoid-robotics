"""Tests for settlement-004 fleet-relief analysis and operations-contribution/2 emitter.

Checked-in fixtures are read in place, read-only; every generated, symlinked, or
tampered output is written strictly inside a temporary directory.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import (
    FLEET_RELIEF_SCHEMA,
    TaskContractError,
    build_fleet_relief_analysis,
    build_settlement_004_contribution,
    canonical_json_bytes,
    check_safe_output_path,
    validate_fleet_relief_analysis,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_003 import (
    EXPLICIT_NON_CLAIMED_SKILLS,
    PINNED_SCENARIO_V3_SHA256,
    PINNED_VALIDATOR_SHA256,
)
from humanoid_robotics.settlement_004 import (
    DEEP_SPACE_HOURS_PER_WEEK,
    DEEP_SPACE_KWH_PER_WEEK,
    DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK,
    DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK,
    EXPECTED_PINCHED_SITES,
    PINNED_CONTRACT_V4_BYTES,
    PINNED_CONTRACT_V4_SHA256,
    PINNED_S3_ALLOCATION_SHA256,
    PINNED_SCENARIO_V4_BYTES,
    PINNED_SCENARIO_V4_SHA256,
)
from humanoid_robotics.settlement_004_contract import (
    CONTRIBUTION_SCHEMA,
    SCENARIO_SCHEMA,
    load_scenario,
    validate_contribution,
    validate_scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SCENARIO_V4_PATH = REPO_ROOT / "examples/settlement-004/scenario.json"
CONTRACT_V4_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_004_contract.py"
FLEET_RELIEF_PATH = REPO_ROOT / "examples/settlement-004/fleet-relief-analysis.json"
CONTRIBUTION_V4_PATH = REPO_ROOT / "examples/settlement-004/operations-contribution.json"
DOCS_V4_PATH = REPO_ROOT / "docs/settlement-004.md"

CONTRIBUTION_V3_PATH = REPO_ROOT / "examples/settlement-003/operations-contribution.json"
SITE_SUMMARY_CSV_PATH = REPO_ROOT / "examples/settlement-003/allocation/site-summary.csv"
ROADMAP_V3_PATH = REPO_ROOT / "examples/settlement-003/capability-roadmap.json"
SPARES_LEDGER_PATH = REPO_ROOT / "examples/settlement-002/spares-requests.json"
PROFILE_PATH = REPO_ROOT / "robots/pocket-pal/profile.json"
REGISTRY_PATH = REPO_ROOT / "examples/robot-operations-registry.json"

FLEET_RELIEF_BYTES = 27796
FLEET_RELIEF_SHA256 = (
    "fb7c85e9f906e94247d39d94aa9dc43efa4baf068e39b3d8821ec1f7dc0c0f89"
)
CONTRIBUTION_V4_BYTES = 16473
CONTRIBUTION_V4_SHA256 = (
    "c243654677ad27f87a828e32302cdc852876332722f772db21de208bae757629"
)

# Frozen prior settlement-001, settlement-002, settlement-003, and v3 contract pins
# that MUST remain completely untouched.
FROZEN_PRIOR_PINS = {
    "examples/settlement-001/scenario.json": "7f0afd3e4553a3ba2560fba8256aba6ba68c4c8fb0c75b495e51cb2317f73e00",
    "examples/settlement-001/contribution.json": "1cc00f5c613f776061736ba26a16925565142b673b617b6878c73fb8436d3e61",
    "examples/settlement-001/robot-labor-requests.json": "c7d7bea1d9a62c002bed7f52b319af477932fe07274bb92bfbe2ede2db9835d6",
    "examples/settlement-001/robot-labor-allocation.json": "fc81dd06e2704d5d4599faa3a7f3128bd2625b52933544f56dc1ae8f944dc23f",
    "examples/settlement-002/scenario.json": "6ea84242c01b3dfdb44ce62723e6de99651c0ccab531f7f120cfd0ea1b35e9ea",
    "examples/settlement-002/contribution.json": "692db7ffabc3f8b3ebd01fa485d72b997a527f3aabf3c48f103105d66e888d45",
    "examples/settlement-002/spares-requests.json": "3ad39720c0bb1ca0698c0b534fb013a7a119c02260619343d765fcd631e23a29",
    "examples/settlement-003/scenario.json": PINNED_SCENARIO_V3_SHA256,
    "examples/settlement-003/operations-contribution.json": "6fa4d5221a02deea49f2bac3296798a40f910b4d008e919510c3b81d57607be3",
    "examples/settlement-003/capability-roadmap.json": "ab1434ba09064fe0dbc0df20cedf1034f9dba9afd232d2c0e269aa2d592ebae4",
    "examples/settlement-003/allocation/humanoid-gaps.csv": "da9fdaae2195b0ce57226c4e484b043a212aa7acfdc6830b1498e79aae0b6605",
    "examples/settlement-003/allocation/site-summary.csv": "5d8506448738a1e22b480001dc7b0a85fac595ae87d881731caa9fc5fa060d74",
    "src/humanoid_robotics/settlement_operations.py": PINNED_VALIDATOR_SHA256,
}


class Settlement004Tests(unittest.TestCase):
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

    # 1. Vendored scenario.json & settlement_004_contract.py pins

    def test_vendored_scenario_v4_and_contract_match_hub_pins(self):
        scen_raw = SCENARIO_V4_PATH.read_bytes()
        self.assertEqual(len(scen_raw), PINNED_SCENARIO_V4_BYTES)
        self.assertEqual(hashlib.sha256(scen_raw).hexdigest(), PINNED_SCENARIO_V4_SHA256)

        scen_obj, scen_sha = load_scenario(SCENARIO_V4_PATH)
        self.assertEqual(scen_sha, PINNED_SCENARIO_V4_SHA256)
        self.assertEqual(validate_scenario(scen_obj), [])
        self.assertEqual(scen_obj["schema"], SCENARIO_SCHEMA)
        self.assertEqual(scen_obj["scenario_id"], "settlement-004")
        self.assertEqual(len(scen_obj["sites"]), 9)
        self.assertEqual(len(scen_obj["contributing_repos"]), 20)
        self.assertEqual(
            scen_obj["base_scenario"]["allocation_sha256"],
            PINNED_S3_ALLOCATION_SHA256,
        )
        ship = next(s for s in scen_obj["sites"] if s["site_id"] == "deep-space-ship")
        self.assertEqual(ship["tier"], "comparative_transit_ledger")

        contract_raw = CONTRACT_V4_PATH.read_bytes()
        self.assertEqual(len(contract_raw), PINNED_CONTRACT_V4_BYTES)
        self.assertEqual(hashlib.sha256(contract_raw).hexdigest(), PINNED_CONTRACT_V4_SHA256)

    # 2. Byte-equality + SHA-256 pins for emit-fleet-relief & emit-settlement-004

    def test_emit_fleet_relief_matches_committed_bytes_and_sha256_pin(self):
        committed = FLEET_RELIEF_PATH.read_bytes()
        self.assertEqual(len(committed), FLEET_RELIEF_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), FLEET_RELIEF_SHA256)

        fresh_obj = build_fleet_relief_analysis(repo_root=REPO_ROOT)
        self.assertEqual(validate_fleet_relief_analysis(fresh_obj), [])
        self.assertEqual(canonical_json_bytes(fresh_obj), committed)

        out = self.root / "fresh-fleet-relief.json"
        rc, stdout = self._run_cli("emit-fleet-relief", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], FLEET_RELIEF_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], FLEET_RELIEF_BYTES)
        self.assertEqual(receipt["sha256"], FLEET_RELIEF_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-fleet-relief")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    def test_emit_settlement_004_matches_committed_bytes_and_sha256_pin(self):
        committed = CONTRIBUTION_V4_PATH.read_bytes()
        self.assertEqual(len(committed), CONTRIBUTION_V4_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), CONTRIBUTION_V4_SHA256)

        fresh_obj = build_settlement_004_contribution(repo_root=REPO_ROOT)
        self.assertEqual(canonical_json_bytes(fresh_obj), committed)

        out = self.root / "fresh-operations-contribution-v4.json"
        rc, stdout = self._run_cli("emit-settlement-004", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], CONTRIBUTION_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], CONTRIBUTION_V4_BYTES)
        self.assertEqual(receipt["sha256"], CONTRIBUTION_V4_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-settlement-004")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    def test_validate_contribution_passes_with_repo_root_source_ref_checks(self):
        scenario, scenario_sha = load_scenario(SCENARIO_V4_PATH)
        contrib = json.loads(CONTRIBUTION_V4_PATH.read_text(encoding="utf-8"))
        errors = validate_contribution(contrib, scenario, scenario_sha, repo_root=REPO_ROOT)
        self.assertEqual(errors, [])

    # 3. Pinch-point relief math & deep-space-ship anchored transit unit

    def test_pinch_point_relief_math_and_deep_space_ship_unit(self):
        relief = json.loads(FLEET_RELIEF_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_fleet_relief_analysis(relief), [])
        self.assertEqual(relief["schema"], FLEET_RELIEF_SCHEMA)

        with SITE_SUMMARY_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            csv_by_site = {row["site_id"]: row for row in csv.DictReader(handle)}
        roadmap = json.loads(ROADMAP_V3_PATH.read_text(encoding="utf-8"))
        roadmap_by_site = {
            row["site_id"]: row for row in roadmap["fab_bay_coupling_summary"]["by_site"]
        }

        pinched = {entry["site_id"]: entry for entry in relief["pinched_sites"]}
        self.assertEqual(tuple(pinched.keys()), EXPECTED_PINCHED_SITES)

        # earth-subsurface: 27.25 > 24.581718 (+2.668282 h/wk)
        earth = pinched["earth-subsurface"]
        self.assertEqual(earth["phase3_allocated_humanoid_hours_per_week"], "27.25")
        self.assertEqual(
            earth["phase3_allocated_humanoid_hours_per_week"],
            csv_by_site["earth-subsurface"]["humanoid_hours"],
        )
        self.assertEqual(
            earth["humanoid_gross_capability_hours_per_week"],
            roadmap_by_site["earth-subsurface"]["humanoid_current_capability_hours_per_week"],
        )
        self.assertEqual(earth["settlement_002_net_robot_surplus_hours_per_week"], "24.581718")
        self.assertEqual(earth["surplus_exceedance_hours_per_week"], "2.668282")

        earth_a = earth["relief_options"]["option_a_schedule_duty_cycle_shift"]
        self.assertEqual(earth_a["added_robot_hours_per_week"], "2.668282")
        self.assertEqual(earth_a["post_relief_net_surplus_hours_per_week"], "27.25")
        self.assertEqual(earth_a["post_relief_margin_hours_per_week"], "0")
        self.assertIs(earth_a["clears_surplus_threshold"], True)
        self.assertEqual(
            earth_a["duty_cycle_extension_penalties"]["additional_electrical_charging_kwh_per_week"],
            "5.336564",
        )
        self.assertEqual(
            earth_a["duty_cycle_extension_penalties"]["additional_spares_fabrication_bay_hours_per_week"],
            "0.129412",
        )
        self.assertEqual(earth_a["discrete_30min_cycle_equivalent"]["added_robot_hours_per_week"], "3")
        self.assertEqual(
            earth_a["discrete_30min_cycle_equivalent"]["post_relief_margin_hours_per_week"],
            "0.331718",
        )

        earth_b = earth["relief_options"]["option_b_add_one_pocket_pal_unit"]
        self.assertEqual(earth_b["added_robot_hours_per_week"], "42")
        self.assertEqual(earth_b["post_relief_net_surplus_hours_per_week"], "66.581718")
        self.assertEqual(earth_b["post_relief_margin_hours_per_week"], "39.331718")
        self.assertIs(earth_b["clears_surplus_threshold"], True)
        self.assertEqual(earth_b["additional_electrical_charging_kwh_per_week"], "84")
        self.assertEqual(earth_b["additional_spares_fabrication_bay_hours_per_week"], "2.037")
        self.assertEqual(earth_b["post_relief_fab_bay_allocated_hours_per_week"], "7.78595")
        self.assertEqual(earth_b["remaining_weekly_fab_bay_headroom_after_relief"], "27.21405")
        self.assertEqual(earth_b["remaining_wo_rob_001_weekly_headroom_after_relief"], "0.78405")
        self.assertIs(earth_b["fits_within_site_fab_bay_headroom"], True)
        self.assertIs(earth_b["fits_within_wo_rob_001_headroom"], True)

        # orbital-station: 15.5 > 13.219472 (+2.280528 h/wk)
        orbital = pinched["orbital-station"]
        self.assertEqual(orbital["phase3_allocated_humanoid_hours_per_week"], "15.5")
        self.assertEqual(
            orbital["phase3_allocated_humanoid_hours_per_week"],
            csv_by_site["orbital-station"]["humanoid_hours"],
        )
        self.assertEqual(orbital["settlement_002_net_robot_surplus_hours_per_week"], "13.219472")
        self.assertEqual(orbital["surplus_exceedance_hours_per_week"], "2.280528")

        orb_a = orbital["relief_options"]["option_a_schedule_duty_cycle_shift"]
        self.assertEqual(orb_a["added_robot_hours_per_week"], "2.280528")
        self.assertEqual(orb_a["post_relief_net_surplus_hours_per_week"], "15.5")
        self.assertEqual(orb_a["post_relief_margin_hours_per_week"], "0")
        self.assertIs(orb_a["clears_surplus_threshold"], True)
        self.assertEqual(
            orb_a["duty_cycle_extension_penalties"]["additional_electrical_charging_kwh_per_week"],
            "4.561056",
        )
        self.assertEqual(
            orb_a["duty_cycle_extension_penalties"]["additional_spares_fabrication_bay_hours_per_week"],
            "0.088427",
        )
        self.assertEqual(orb_a["discrete_30min_cycle_equivalent"]["added_robot_hours_per_week"], "2.5")
        self.assertEqual(
            orb_a["discrete_30min_cycle_equivalent"]["post_relief_margin_hours_per_week"],
            "0.219472",
        )

        orb_b = orbital["relief_options"]["option_b_add_one_pocket_pal_unit"]
        self.assertEqual(orb_b["added_robot_hours_per_week"], "21")
        self.assertEqual(orb_b["post_relief_net_surplus_hours_per_week"], "34.219472")
        self.assertEqual(orb_b["post_relief_margin_hours_per_week"], "18.719472")
        self.assertIs(orb_b["clears_surplus_threshold"], True)
        self.assertEqual(orb_b["additional_electrical_charging_kwh_per_week"], "42")
        self.assertEqual(orb_b["additional_spares_fabrication_bay_hours_per_week"], "0.814275")
        self.assertEqual(orb_b["post_relief_fab_bay_allocated_hours_per_week"], "5.44855")
        self.assertEqual(orb_b["remaining_weekly_fab_bay_headroom_after_relief"], "24.30145")
        self.assertEqual(orb_b["remaining_wo_rob_001_weekly_headroom_after_relief"], "3.62145")
        self.assertIs(orb_b["fits_within_site_fab_bay_headroom"], True)
        self.assertIs(orb_b["fits_within_wo_rob_001_headroom"], True)

        # deep-space-ship anchored microgravity transit unit
        ship = relief["deep_space_ship_unit"]
        self.assertEqual(ship["site_id"], "deep-space-ship")
        self.assertEqual(ship["tier"], "comparative_transit_ledger")
        self.assertEqual(ship["hours_per_day"], "3")
        self.assertEqual(Decimal(ship["weekly_duty_pool_hours"]), DEEP_SPACE_HOURS_PER_WEEK)
        self.assertEqual(Decimal(ship["electrical_charging_kwh_per_week"]), DEEP_SPACE_KWH_PER_WEEK)
        self.assertIs(ship["zero_local_isru_resupply"], True)
        self.assertEqual(ship["spares_supply_strategy"], "tanked_manifest_plus_onboard_compact_fab_bay")
        self.assertEqual(
            Decimal(ship["anchored_self_maintenance_hours_per_week"]),
            DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK,
        )
        self.assertEqual(ship["orbital_benchmark_spares_hours_per_week"], "0.814275")
        self.assertEqual(ship["transit_zero_isru_contingency_spares_hours_per_week"], "0.385725")
        self.assertEqual(
            Decimal(ship["onboard_additive_spares_hours_per_week"]),
            DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK,
        )
        self.assertIsNone(ship["part_mass_kg"])
        self.assertEqual(ship["part_mass_status"], "not_assessed")

        self.assertIs(relief["summary"]["all_options_clear_surplus_threshold_in_simulation"], True)
        self.assertEqual(relief["summary"]["total_surplus_exceedance_hours_per_week"], "4.94881")
        self.assertIs(relief["summary"]["baseline_operations_contribution_mutated_for_pinched_sites"], False)

    # 4. Operations contribution parity with settlement-003 + deep-space-ship unlock

    def test_operations_contribution_preserves_8_non_ship_sites_and_unlocks_deep_space_ship(self):
        v3 = json.loads(CONTRIBUTION_V3_PATH.read_text(encoding="utf-8"))
        v4 = json.loads(CONTRIBUTION_V4_PATH.read_text(encoding="utf-8"))

        self.assertEqual(v4["schema"], "operations-contribution/2")
        self.assertEqual(v4["scenario_id"], "settlement-004")
        self.assertEqual(v4["scenario_sha256"], PINNED_SCENARIO_V4_SHA256)
        self.assertEqual(v4["repo"], "humanoid-robotics")
        self.assertEqual(v4["zone_id"], "robotics-bay")

        # 8 non-ship capabilities are byte-for-byte identical to settlement-003.
        v3_caps = {c["capability_id"]: c for c in v3["capabilities"]}
        v4_caps = {c["capability_id"]: c for c in v4["capabilities"]}
        self.assertEqual(len(v4_caps), 9)
        for cid, cap_v3 in v3_caps.items():
            if cid == "humanoid-robotics:humanoid-deep-space-ship":
                continue
            self.assertEqual(v4_caps[cid], cap_v3, cid)

        # deep-space-ship unlocked to 21 h/wk at R0 S2_human_in_loop with 5 microgravity skills.
        ship_cap = v4_caps["humanoid-robotics:humanoid-deep-space-ship"]
        self.assertEqual(ship_cap["performer_class"], "humanoid")
        self.assertEqual(ship_cap["hours_per_week"], "21")
        self.assertEqual(ship_cap["status"], "declared_assumption")
        self.assertEqual(ship_cap["readiness"], "R0")
        self.assertEqual(ship_cap["max_safety_class"], "S2_human_in_loop")
        self.assertEqual(ship_cap["site_ids"], ["deep-space-ship"])
        self.assertEqual(
            ship_cap["skills"],
            [
                "eva_microgravity_servicing",
                "fine_manipulation_bench",
                "machine_maintenance",
                "manipulation_general",
                "material_transport",
            ],
        )
        self.assertEqual(ship_cap["source_ref"], "examples/settlement-004/fleet-relief-analysis.json")

        # Honest 5-skill R0 mapping preserved (no overclaimed skills).
        non_claimed = set(EXPLICIT_NON_CLAIMED_SKILLS)
        for cap in v4["capabilities"]:
            self.assertEqual(set(cap["skills"]) & non_claimed, set(), cap["capability_id"])
            self.assertEqual(cap["readiness"], "R0", cap["capability_id"])

        # Same 8 tasks as settlement-003 PLUS 2 deep-space-ship tasks.
        v3_tasks = {t["task_id"]: t for t in v3["tasks"]}
        v4_tasks = {t["task_id"]: t for t in v4["tasks"]}
        self.assertEqual(len(v4_tasks), 10)
        for tid, task_v3 in v3_tasks.items():
            self.assertEqual(v4_tasks[tid], task_v3, tid)

        ship_maint = v4_tasks["humanoid-robotics:deep-space-anchored-unit-self-maintenance"]
        self.assertEqual(ship_maint["site_ids"], ["deep-space-ship"])
        self.assertEqual(ship_maint["required_skills"], ["machine_maintenance"])
        self.assertEqual(ship_maint["safety_class"], "S2_human_in_loop")
        self.assertEqual(ship_maint["hours_per_week"], "2.5")
        self.assertEqual(ship_maint["status"], "declared_assumption")
        self.assertEqual(ship_maint["source_ref"], "examples/settlement-004/fleet-relief-analysis.json")
        self.assertEqual(ship_maint["longevity_hallmarks"], [])

        ship_spares = v4_tasks["humanoid-robotics:wear-part-spares-fabrication-deep-space-ship"]
        self.assertEqual(ship_spares["site_ids"], ["deep-space-ship"])
        self.assertEqual(ship_spares["required_skills"], ["additive_fabrication"])
        self.assertEqual(ship_spares["safety_class"], "S1_supervised_low_risk")
        self.assertEqual(ship_spares["hours_per_week"], "1.2")
        self.assertEqual(ship_spares["status"], "declared_assumption")
        self.assertEqual(ship_spares["source_ref"], "examples/settlement-004/fleet-relief-analysis.json")
        self.assertEqual(ship_spares["longevity_hallmarks"], [])

        # Longevity boundary
        self.assertEqual(v4["longevity_links"], [])
        self.assertTrue(v4["longevity_note"].strip())
        self.assertIn("inert", v4["longevity_note"].lower())

    # 5. R0 governance flags across fleet-relief & operations-contribution

    def test_r0_governance_flags_and_validator_tamper_detection(self):
        relief = json.loads(FLEET_RELIEF_PATH.read_text(encoding="utf-8"))
        contrib = json.loads(CONTRIBUTION_V4_PATH.read_text(encoding="utf-8"))

        b = relief["boundaries"]
        self.assertEqual(b["readiness"], "R0")
        self.assertIs(b["simulation_only"], True)
        self.assertIs(b["physical_operation_authorized"], False)
        self.assertIs(b["human_review_required"], True)
        self.assertIs(b["manufacturing_release"], False)
        self.assertIs(b["fabrication_release"], False)
        self.assertIs(b["eligible_for_fabrication"], False)
        self.assertIs(b["physical_flight_ready"], False)
        self.assertIs(b["habitability_assessed"], False)
        self.assertEqual(b["bg_gates_status"], "UNRESOLVED")
        self.assertEqual(len(b["unresolved_gate_ids"]), 15)
        self.assertEqual(b["unresolved_gate_ids"][0], "BG-001")
        self.assertEqual(b["unresolved_gate_ids"][-1], "BG-015")

        for site in relief["pinched_sites"]:
            for opt_key in ("option_a_schedule_duty_cycle_shift", "option_b_add_one_pocket_pal_unit"):
                gov = site["relief_options"][opt_key]["governance"]
                self.assertEqual(gov["readiness"], "R0")
                self.assertIs(gov["simulation_only"], True)
                self.assertIs(gov["physical_operation_authorized"], False)
                self.assertIs(gov["human_review_required"], True)
                self.assertIs(gov["manufacturing_release"], False)
                self.assertIs(gov["fabrication_release"], False)
                self.assertIs(gov["eligible_for_fabrication"], False)
                self.assertEqual(gov["bg_gates_status"], "UNRESOLVED")

        ship_gov = relief["deep_space_ship_unit"]["governance"]
        self.assertEqual(ship_gov["readiness"], "R0")
        self.assertIs(ship_gov["simulation_only"], True)
        self.assertIs(ship_gov["physical_operation_authorized"], False)
        self.assertIs(ship_gov["human_review_required"], True)
        self.assertIs(ship_gov["manufacturing_release"], False)
        self.assertIs(ship_gov["physical_flight_ready"], False)
        self.assertIs(ship_gov["habitability_assessed"], False)
        self.assertEqual(ship_gov["bg_gates_status"], "UNRESOLVED")

        gates_blob = "\n".join(contrib["gates"])
        for marker in (
            "BG-001..015",
            "R0",
            "simulation_only=true",
            "physical_operation_authorized=false",
            "human_review_required=true",
            "manufacturing_release=false",
            "physical_flight_ready=false",
            "habitability_assessed=false",
            "deep-space-ship",
        ):
            self.assertIn(marker, gates_blob)
            self.assertIn(marker, contrib["disclaimer"])

        # Validator rejects tampered governance flag & broken arithmetic
        bad_flag = copy.deepcopy(relief)
        bad_flag["pinched_sites"][0]["relief_options"]["option_b_add_one_pocket_pal_unit"][
            "governance"
        ]["physical_operation_authorized"] = True
        self.assertTrue(validate_fleet_relief_analysis(bad_flag))

        bad_ship = copy.deepcopy(relief)
        bad_ship["deep_space_ship_unit"]["governance"]["physical_flight_ready"] = True
        self.assertTrue(validate_fleet_relief_analysis(bad_ship))

        bad_math = copy.deepcopy(relief)
        bad_math["pinched_sites"][1]["relief_options"]["option_b_add_one_pocket_pal_unit"][
            "post_relief_net_surplus_hours_per_week"
        ] = "999"
        self.assertTrue(validate_fleet_relief_analysis(bad_math))

        # Docs exist and cite pinned SHA-256 digests
        docs_text = DOCS_V4_PATH.read_text(encoding="utf-8")
        self.assertIn(FLEET_RELIEF_SHA256, docs_text)
        self.assertIn(CONTRIBUTION_V4_SHA256, docs_text)

    # 6. Symlink/overwrite guards & fail-closed tampered inputs

    def test_symlink_and_overwrite_guards_on_both_cli_commands(self):
        for cmd, expected_bytes in (
            ("emit-fleet-relief", FLEET_RELIEF_PATH.read_bytes()),
            ("emit-settlement-004", CONTRIBUTION_V4_PATH.read_bytes()),
        ):
            sub = self.root / cmd
            sub.mkdir()

            dangling_target = sub / "dangling-target.json"
            dangling_link = sub / "dangling-link.json"
            dangling_link.symlink_to(dangling_target)
            self._assert_cli_fails((cmd, "--out", str(dangling_link)), "symlink")
            self.assertFalse(dangling_target.exists())

            real_target = sub / "real-target.json"
            real_target.write_text("keep", encoding="utf-8")
            existing_link = sub / "existing-link.json"
            existing_link.symlink_to(real_target)
            self._assert_cli_fails((cmd, "--out", str(existing_link), "--force"), "symlink")
            self.assertEqual(real_target.read_text(encoding="utf-8"), "keep")

            real_dir = sub / "real-dir"
            real_dir.mkdir()
            link_dir = sub / "link-dir"
            link_dir.symlink_to(real_dir)
            nested = link_dir / "nested.json"
            with self.assertRaisesRegex(TaskContractError, "symlink parent"):
                check_safe_output_path(nested, force=True)
            self._assert_cli_fails((cmd, "--out", str(nested), "--force"), "symlink parent")

            regular = sub / "existing.json"
            regular.write_text("preserve", encoding="utf-8")
            self._assert_cli_fails((cmd, "--out", str(regular)), "refusing to overwrite")
            self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
            rc, _ = self._run_cli(cmd, "--out", str(regular), "--force")
            self.assertEqual(rc, 0)
            self.assertEqual(regular.read_bytes(), expected_bytes)

    def test_tampered_inputs_fail_closed(self):
        # Duplicate JSON key rejected on scenario
        dup_scen = self.root / "dup-scenario.json"
        dup_scen.write_text(
            '{"schema": "settlement-operations-scenario/2", "schema": "dup"}',
            encoding="utf-8",
        )
        self._assert_cli_fails(
            ("emit-settlement-004", "--scenario", str(dup_scen)),
            "duplicate JSON object key",
        )

        # Tampered fleet-relief with readiness=R1 rejected by build_settlement_004_contribution
        bad_relief = json.loads(FLEET_RELIEF_PATH.read_text(encoding="utf-8"))
        bad_relief["deep_space_ship_unit"]["governance"]["readiness"] = "R1"
        bad_relief_path = self.root / "bad-fleet-relief.json"
        bad_relief_path.write_text(json.dumps(bad_relief), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "readiness"):
            build_settlement_004_contribution(
                repo_root=REPO_ROOT, fleet_relief_path=bad_relief_path
            )

        # Tampered Pocket Pal profile rejected by build_fleet_relief_analysis
        prof = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        prof["stage"] = "hardware_prototype"
        bad_prof = self.root / "bad-profile.json"
        bad_prof.write_text(json.dumps(prof), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "digital_concept"):
            build_fleet_relief_analysis(repo_root=REPO_ROOT, profile_path=bad_prof)

        # Tampered registry physical_operation_authorized=True rejected
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg["operations"][0]["physical_operation_authorized"] = True
        bad_reg = self.root / "bad-reg.json"
        bad_reg.write_text(json.dumps(reg), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "forbidden true flags"):
            build_settlement_004_contribution(repo_root=REPO_ROOT, registry_path=bad_reg)

    # 7. Non-regression of frozen settlement-001, settlement-002, settlement-003, and v3 contract

    def test_frozen_prior_settlement_artifacts_and_v3_contract_remain_untouched(self):
        for relpath, expected_sha in FROZEN_PRIOR_PINS.items():
            path = REPO_ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, relpath)


if __name__ == "__main__":
    unittest.main()
