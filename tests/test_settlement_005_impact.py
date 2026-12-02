"""Tests for Phase 4.2 settlement-005 targeted fleet-relief & orbital-station closure.

All tests execute 100% offline inside humanoid-robotics using the vendored Phase 3
allocation CSVs and frozen local artifacts. Checked-in fixtures are read in place,
read-only; every generated, symlinked, or tampered output is written strictly inside
a temporary directory.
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
    TARGETED_FLEET_RELIEF_SCHEMA,
    TaskContractError,
    build_targeted_fleet_relief_and_orbital_closure,
    canonical_json_bytes,
    check_safe_output_path,
    validate_targeted_fleet_relief_and_orbital_closure,
)
from humanoid_robotics.cap_inc_impact_v2 import (
    COUNTERFACTUAL_V5_SCENARIO_ORDER,
    EXPECTED_V5_SAME_FLEET_SATURATED_SITES,
    HUB_ALLOCATION_V5_COMMIT,
    PINNED_COUNTERFACTUAL_V5_CSV_BYTES,
    PINNED_COUNTERFACTUAL_V5_CSV_SHA256,
    PINNED_ENERGY_THERMAL_V5_CSV_BYTES,
    PINNED_ENERGY_THERMAL_V5_CSV_SHA256,
    PINNED_HUB_ALLOCATION_V5_JSON_BYTES,
    PINNED_HUB_ALLOCATION_V5_JSON_SHA256,
    PINNED_HUMANOID_SKILL_GAPS_V5_CSV_BYTES,
    PINNED_HUMANOID_SKILL_GAPS_V5_CSV_SHA256,
    PINNED_SITE_SUMMARY_V5_CSV_BYTES,
    PINNED_SITE_SUMMARY_V5_CSV_SHA256,
    PORTFOLIO_V5_ACTIVE_4_INC_7_SITE_FAB_HOURS,
    PORTFOLIO_V5_DEEP_SPACE_KIT_FAB_HOURS,
    PORTFOLIO_V5_EXTENDED_8_SITE_FAB_HOURS,
    PORTFOLIO_V5_S3_FLOOR_HOURS_PER_WEEK,
    PORTFOLIO_V5_UNIQUE_S2_CEILING_HOURS_PER_WEEK,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_003 import (
    PINNED_SCENARIO_V3_SHA256,
    PINNED_VALIDATOR_SHA256,
)
from humanoid_robotics.settlement_004 import (
    PINNED_CONTRACT_V4_SHA256,
    PINNED_SCENARIO_V4_SHA256,
)
from humanoid_robotics.settlement_005 import (
    PINNED_CONTRACT_V5_SHA256,
    PINNED_SCENARIO_V5_BYTES,
    PINNED_SCENARIO_V5_SHA256,
)
from humanoid_robotics.settlement_005_contract import canonical_json, fmt_decimal

REPO_ROOT = Path(__file__).resolve().parent.parent

COUNTERFACTUAL_V5_CSV_PATH = (
    REPO_ROOT / "examples/settlement-005/allocation/counterfactual-cap-inc.csv"
)
ENERGY_THERMAL_V5_CSV_PATH = (
    REPO_ROOT / "examples/settlement-005/allocation/energy-thermal-overlay.csv"
)
SITE_SUMMARY_V5_CSV_PATH = (
    REPO_ROOT / "examples/settlement-005/allocation/site-summary.csv"
)
SKILL_GAPS_V5_CSV_PATH = (
    REPO_ROOT / "examples/settlement-005/allocation/humanoid-skill-gaps.csv"
)
TARGETED_RELIEF_PATH = (
    REPO_ROOT / "examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json"
)
EMITTER_V2_PATH = REPO_ROOT / "src/humanoid_robotics/cap_inc_impact_v2.py"
DOCS_PHASE4_PATH = REPO_ROOT / "docs/settlement-005-targeted-fleet-relief.md"
DOCS_V5_PATH = REPO_ROOT / "docs/settlement-005.md"
README_PATH = REPO_ROOT / "README.md"

TARGETED_RELIEF_BYTES = 124930
TARGETED_RELIEF_SHA256 = (
    "824e606aba3ab792854a3dd79015267069552525b8473dc947c0f8c37a4667e2"
)

CONTRIBUTION_V5_SHA256 = (
    "3f6b1a3c3f39d2541d4e30654e9d9a42c540683af22f149d58886838a3904dc0"
)

# Frozen prior waves + Phase 2 settlement-005 artifacts + contracts that MUST stay byte-frozen.
FROZEN_NON_REGRESSION_PINS = {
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
    "examples/settlement-004/scenario.json": PINNED_SCENARIO_V4_SHA256,
    "examples/settlement-004/fleet-relief-analysis.json": "fb7c85e9f906e94247d39d94aa9dc43efa4baf068e39b3d8821ec1f7dc0c0f89",
    "examples/settlement-004/operations-contribution.json": "c243654677ad27f87a828e32302cdc852876332722f772db21de208bae757629",
    "examples/settlement-004/cap-inc-simulation-impact.json": "605a1b909733c90e34646ac5174e24ea4bd9b415b48ee46679afa559065a28c8",
    "examples/settlement-004/allocation/counterfactual-cap-inc.csv": "dda2488f7ee05d3e9878482934e469fc5c8245400f486cda65e166008ebf0776",
    "examples/settlement-004/allocation/humanoid-gaps.csv": "defe90eb3ca043705a3e7e70615d07c49797d7683213d4c200d59b37da5a3624",
    "examples/settlement-004/allocation/site-summary.csv": "14bfa63719dc28f845a0505269a60aeffb91675e274f39c168cc789db6f5aac2",
    "examples/settlement-005/scenario.json": PINNED_SCENARIO_V5_SHA256,
    "examples/settlement-005/operations-contribution.json": CONTRIBUTION_V5_SHA256,
    "src/humanoid_robotics/settlement_operations.py": PINNED_VALIDATOR_SHA256,
    "src/humanoid_robotics/settlement_004.py": "4387bec4cbb9a6db6594c446f4a00c7687e648780275305c256957cac96d86c3",
    "src/humanoid_robotics/settlement_004_contract.py": PINNED_CONTRACT_V4_SHA256,
    "src/humanoid_robotics/cap_inc_impact.py": "63f817e4f453097e103a0a717ee003501d5d19b5e6a8f68b5f4e5f62c9932550",
    "src/humanoid_robotics/settlement_005_contract.py": PINNED_CONTRACT_V5_SHA256,
}


class Settlement005TargetedFleetReliefTests(unittest.TestCase):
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

    # 1. Vendored Phase 3 CSV byte & SHA-256 pins + pinned hub allocation.json digest

    def test_vendored_phase3_csv_sha256_and_byte_pins(self):
        for path, exp_bytes, exp_sha in (
            (
                COUNTERFACTUAL_V5_CSV_PATH,
                PINNED_COUNTERFACTUAL_V5_CSV_BYTES,
                PINNED_COUNTERFACTUAL_V5_CSV_SHA256,
            ),
            (
                ENERGY_THERMAL_V5_CSV_PATH,
                PINNED_ENERGY_THERMAL_V5_CSV_BYTES,
                PINNED_ENERGY_THERMAL_V5_CSV_SHA256,
            ),
            (
                SITE_SUMMARY_V5_CSV_PATH,
                PINNED_SITE_SUMMARY_V5_CSV_BYTES,
                PINNED_SITE_SUMMARY_V5_CSV_SHA256,
            ),
            (
                SKILL_GAPS_V5_CSV_PATH,
                PINNED_HUMANOID_SKILL_GAPS_V5_CSV_BYTES,
                PINNED_HUMANOID_SKILL_GAPS_V5_CSV_SHA256,
            ),
        ):
            raw = path.read_bytes()
            self.assertEqual(len(raw), exp_bytes, path.name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha, path.name)

        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        inputs = doc["source_inputs"]
        self.assertEqual(inputs["hub_repo"], "habitat-resource-sandbox")
        self.assertEqual(inputs["hub_allocation_commit"], HUB_ALLOCATION_V5_COMMIT)
        self.assertEqual(
            inputs["hub_allocation_json_pin"]["bytes"], PINNED_HUB_ALLOCATION_V5_JSON_BYTES
        )
        self.assertEqual(
            inputs["hub_allocation_json_pin"]["sha256"], PINNED_HUB_ALLOCATION_V5_JSON_SHA256
        )
        self.assertEqual(
            inputs["counterfactual_cap_inc_csv"]["sha256"], PINNED_COUNTERFACTUAL_V5_CSV_SHA256
        )
        self.assertEqual(
            inputs["energy_thermal_overlay_csv"]["sha256"], PINNED_ENERGY_THERMAL_V5_CSV_SHA256
        )
        self.assertEqual(
            inputs["site_summary_csv"]["sha256"], PINNED_SITE_SUMMARY_V5_CSV_SHA256
        )
        self.assertEqual(
            inputs["humanoid_skill_gaps_csv"]["sha256"], PINNED_HUMANOID_SKILL_GAPS_V5_CSV_SHA256
        )
        self.assertEqual(inputs["scenario_json"]["bytes"], PINNED_SCENARIO_V5_BYTES)
        self.assertEqual(inputs["scenario_json"]["sha256"], PINNED_SCENARIO_V5_SHA256)
        self.assertEqual(
            inputs["operations_contribution_json"]["sha256"], CONTRIBUTION_V5_SHA256
        )

    # 2. Re-emit byte-equality + SHA-256 pin (Python API, --out, stdout)

    def test_reemit_targeted_fleet_relief_matches_committed_bytes_and_sha256(self):
        committed = TARGETED_RELIEF_PATH.read_bytes()
        self.assertEqual(len(committed), TARGETED_RELIEF_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), TARGETED_RELIEF_SHA256)

        fresh = build_targeted_fleet_relief_and_orbital_closure(repo_root=REPO_ROOT)
        self.assertEqual(validate_targeted_fleet_relief_and_orbital_closure(fresh), [])
        self.assertEqual(canonical_json(fresh).encode("utf-8"), committed)
        self.assertEqual(canonical_json_bytes(fresh), committed)

        out = self.root / "fresh-targeted-relief.json"
        rc, stdout = self._run_cli("emit-targeted-fleet-relief", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], TARGETED_FLEET_RELIEF_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], TARGETED_RELIEF_BYTES)
        self.assertEqual(receipt["sha256"], TARGETED_RELIEF_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-targeted-fleet-relief")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    # 3. 4-way relief comparison, exact CSV parity & analytical duty-cycle lower bound

    def test_4_way_relief_comparison_csv_parity_and_duty_cycle_bound(self):
        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_targeted_fleet_relief_and_orbital_closure(doc), [])

        with COUNTERFACTUAL_V5_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            cf_rows = list(csv.DictReader(handle))
        with SITE_SUMMARY_V5_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            ss_by_site = {r["site_id"]: r for r in csv.DictReader(handle)}

        self.assertEqual(len(cf_rows), 40)
        cf_index = {(r["scenario_name"], r["site_id"]): r for r in cf_rows}

        comp = doc["portfolio_relief_comparison"]
        scenarios = {s["scenario_name"]: s for s in comp["portfolio_scenarios"]}
        self.assertEqual(tuple(scenarios.keys()), COUNTERFACTUAL_V5_SCENARIO_ORDER)

        for sc_name in COUNTERFACTUAL_V5_SCENARIO_ORDER:
            csv_pt = cf_index[(sc_name, "PORTFOLIO_TOTAL")]
            sc = scenarios[sc_name]
            for field in (
                "total_demand_hours",
                "automated_hours",
                "crew_hours",
                "unallocated_hours",
                "automation_fraction",
                "humanoid_capacity_hours",
                "humanoid_added_capacity_hours_vs_baseline",
                "humanoid_allocated_hours",
                "humanoid_remaining_hours",
                "fabrication_bay_allocated_hours",
                "pocket_pal_capacity_charging_kwh_per_week",
                "pocket_pal_allocated_charging_kwh_per_week",
                "crew_hours_freed_vs_baseline",
                "unique_longevity_demand_hours",
                "unique_longevity_automated_hours",
                "unique_longevity_crew_hours",
                "unique_longevity_automation_fraction",
            ):
                self.assertEqual(sc[field], csv_pt[field], f"{sc_name}.{field}")

        base = scenarios["baseline_r0"]
        same = scenarios["post_cap_inc_same_fleet"]
        targ = scenarios["post_cap_inc_targeted_fleet_relief"]
        full = scenarios["post_cap_inc_full_fleet_relief"]

        # Exact headline numbers across the 4 portfolio scenarios
        self.assertEqual(base["crew_hours"], "370.5")
        self.assertEqual(base["s3_crew_floor_hours"], fmt_decimal(PORTFOLIO_V5_S3_FLOOR_HOURS_PER_WEEK))
        self.assertEqual(
            base["residual_s2_and_below_crew_hours"],
            fmt_decimal(PORTFOLIO_V5_UNIQUE_S2_CEILING_HOURS_PER_WEEK),
        )

        self.assertEqual(same["saturated_site_count"], 3)
        self.assertEqual(tuple(same["saturated_site_ids"]), EXPECTED_V5_SAME_FLEET_SATURATED_SITES)
        self.assertEqual(same["residual_s2_and_below_crew_hours"], "23.819993")
        self.assertEqual(same["crew_hours_freed_vs_baseline"], "195.680007")

        self.assertEqual(targ["saturated_site_count"], 0)
        self.assertEqual(targ["saturated_site_ids"], [])
        self.assertEqual(targ["residual_s2_and_below_crew_hours"], "0")
        self.assertEqual(targ["crew_hours"], "151")
        self.assertEqual(targ["crew_hours_freed_vs_baseline"], "219.5")
        self.assertEqual(targ["humanoid_added_capacity_hours_vs_baseline"], "105")
        self.assertEqual(targ["pocket_pal_allocated_charging_kwh_per_week"], "597")

        self.assertEqual(full["saturated_site_count"], 0)
        self.assertEqual(full["crew_hours"], "151")
        self.assertEqual(full["crew_hours_freed_vs_baseline"], "219.5")
        self.assertEqual(full["humanoid_added_capacity_hours_vs_baseline"], "294")
        self.assertEqual(full["pocket_pal_allocated_charging_kwh_per_week"], "693")

        # Targeted vs full savings
        tvf = comp["targeted_vs_full_relief_comparison"]
        self.assertEqual(tvf["targeted_added_capacity_hours_per_week"], "105")
        self.assertEqual(tvf["targeted_added_capacity_charging_kwh_per_week"], "210")
        self.assertEqual(tvf["full_added_capacity_hours_per_week"], "294")
        self.assertEqual(tvf["full_added_capacity_charging_kwh_per_week"], "588")
        self.assertEqual(tvf["additional_crew_hours_freed_by_full_over_targeted"], "0")
        self.assertEqual(tvf["capacity_hours_saved_per_week"], "189")
        self.assertEqual(tvf["capacity_charging_savings_kwh_per_week"], "378")
        self.assertEqual(tvf["capacity_charging_savings_fraction"], "0.642857")
        self.assertEqual(tvf["allocated_charging_savings_kwh_per_week"], "96")

        # Analytical duty_cycle_extension_bound
        dc = comp["duty_cycle_extension_bound"]
        self.assertEqual(dc["added_humanoid_hours_per_week"], "23.819993")
        self.assertEqual(dc["added_capacity_charging_kwh_per_week"], "47.639986")
        self.assertEqual(dc["total_humanoid_capacity_hours"], "324.200003")
        self.assertEqual(dc["total_humanoid_allocated_hours_zero_displacement"], "295.5")
        self.assertEqual(dc["crew_hours"], "151")
        self.assertEqual(dc["residual_s2_overflow_hours"], "0")
        dc_by_site = {r["site_id"]: r for r in dc["by_site"]}
        self.assertEqual(dc_by_site["moon-subsurface"]["minimum_added_hours_per_week"], "5.794997")
        self.assertEqual(dc_by_site["mars-subsurface"]["minimum_added_hours_per_week"], "2.524996")
        self.assertEqual(dc_by_site["orbital-station"]["minimum_added_hours_per_week"], "15.5")

        # Per-site CSV parity across all 9 sites and 4 scenarios
        self.assertEqual(len(doc["site_impacts"]), 9)
        for site_entry in doc["site_impacts"]:
            sid = site_entry["site_id"]
            ss = ss_by_site[sid]
            self.assertEqual(site_entry["tier"], ss["tier"], sid)
            self.assertEqual(site_entry["task_unit_count"], int(ss["task_unit_count"]), sid)
            self.assertEqual(site_entry["total_demand_hours"], ss["total_demand_hours"], sid)
            for sc_name in COUNTERFACTUAL_V5_SCENARIO_ORDER:
                csv_row = cf_index[(sc_name, sid)]
                snap = site_entry[sc_name]
                for field in (
                    "automated_hours",
                    "crew_hours",
                    "unallocated_hours",
                    "automation_fraction",
                    "humanoid_capacity_hours",
                    "humanoid_allocated_hours",
                    "humanoid_remaining_hours",
                    "fabrication_bay_allocated_hours",
                    "crew_hours_freed_vs_baseline",
                ):
                    self.assertEqual(snap[field], csv_row[field], f"{sid}.{sc_name}.{field}")
                self.assertEqual(
                    snap["humanoid_saturated"],
                    csv_row["humanoid_saturated"] == "true",
                    f"{sid}.{sc_name}.humanoid_saturated",
                )

    # 4. Orbital-station 20 -> 14 closure analysis, Ledger 1 thermal & spares delta

    def test_orbital_station_closure_20_to_14_delta_and_ledger1_thermal(self):
        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        orb = doc["orbital_station_closure_analysis"]

        s4 = orb["settlement_004_20_repo"]
        self.assertEqual(s4["total_demand_hours"], "109.196775")
        self.assertEqual(s4["post_cap_inc_total_humanoid_demand_hours"], "52.3125")
        self.assertEqual(s4["two_anchored_units_residual_s2_overflow_hours"], "10.3125")
        self.assertIs(s4["third_orbital_unit_needed"], True)

        delta = orb["portfolio_20_to_14_delta"]
        self.assertEqual(delta["retired_removed_total_hours"], "31.8825")
        self.assertEqual(delta["retired_removed_humanoid_bound_hours"], "15.8125")
        self.assertEqual(delta["active_added_total_hours"], "4.5")
        self.assertEqual(delta["active_added_humanoid_bound_hours"], "0")
        self.assertEqual(delta["net_total_demand_delta_hours"], "-27.3825")

        s5_same = orb["settlement_005_14_repo"]["same_fleet_one_anchored_unit"]
        self.assertEqual(s5_same["residual_s2_overflow_hours"], "15.5")
        self.assertIs(s5_same["humanoid_saturated"], True)

        s5_two = orb["settlement_005_14_repo"]["targeted_fleet_relief_two_anchored_units"]
        self.assertEqual(s5_two["anchored_unit_count"], 2)
        self.assertEqual(s5_two["humanoid_capacity_hours"], "42")
        self.assertEqual(s5_two["humanoid_allocated_hours"], "36.5")
        self.assertEqual(s5_two["humanoid_remaining_spare_hours"], "5.5")
        self.assertIs(s5_two["humanoid_saturated"], False)
        self.assertEqual(s5_two["residual_s2_overflow_hours"], "0")
        self.assertIs(s5_two["reaches_exact_s3_floor"], True)
        self.assertIs(s5_two["third_orbital_unit_needed"], False)

        # Charging, Ledger 1 thermal radiator area delta, and wear-part fab load
        sec = orb["second_unit_charging_thermal_and_fab_delta"]
        self.assertEqual(sec["added_capacity_charging_kwh_per_week"], "42")
        self.assertEqual(sec["added_capacity_charging_kwh_per_day"], "6")
        self.assertEqual(sec["added_capacity_daily_avg_power_kw"], "0.25")
        rad_by_t = {
            r["sink_temperature_k"]: r for r in sec["radiator_area_delta_by_sink_temperature"]
        }
        self.assertEqual(rad_by_t["50"]["net_radiative_flux_w_per_m2"], "340.595349")
        self.assertEqual(rad_by_t["50"]["capacity_250w_radiator_area_delta_m2"], "0.734009")
        self.assertEqual(rad_by_t["200"]["net_radiative_flux_w_per_m2"], "263.779496")
        self.assertEqual(rad_by_t["200"]["capacity_250w_radiator_area_delta_m2"], "0.947761")
        self.assertEqual(rad_by_t["240"]["capacity_250w_radiator_area_delta_m2"], "1.381318")

        spares = sec["wear_part_spares_fab_delta"]
        self.assertEqual(spares["additional_spares_fabrication_bay_hours_per_week"], "0.814275")
        self.assertIs(spares["fits_within_site_fab_and_wo_rob_001_headroom"], True)
        self.assertIsNone(spares["part_mass_kg"])

    # 5. Cross-class displacement & least-displacement check

    def test_cross_class_displacement_and_least_displacement_sensitivity(self):
        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        disp = doc["cross_class_displacement_and_least_displacement_check"]

        st = disp["same_fleet_to_targeted_relief"]
        self.assertEqual(st["fabrication_bay_to_humanoid_hours"], "3")
        self.assertEqual(st["additional_crew_hours_freed_by_displacement"], "0")
        self.assertEqual(st["wasted_charging_kwh_per_week"], "6")
        self.assertEqual(st["by_site_hours"], {"mars-subsurface": "3"})

        tf = disp["targeted_relief_to_full_relief"]
        self.assertEqual(tf["fabrication_bay_to_humanoid_hours"], "48")
        self.assertEqual(tf["additional_crew_hours_freed_by_displacement"], "0")
        self.assertEqual(tf["wasted_charging_kwh_per_week"], "96")
        self.assertEqual(
            tf["by_site_hours"],
            {
                "earth-subsurface": "17.25",
                "earth-underwater": "3",
                "sky-island": "6",
                "earth-surface-rural-florida": "17.25",
                "deep-space-ship": "4.5",
            },
        )

        rb = disp["least_displacement_sensitivity_retain_baseline_non_humanoid"]
        self.assertIs(rb["identical_portfolio_crew_hours_freed_all_scenarios"], True)
        self.assertIs(rb["identical_per_site_crew_hours_all_scenarios"], True)
        rb_by_sc = {r["scenario_name"]: r for r in rb["scenarios"]}
        for sc_name in COUNTERFACTUAL_V5_SCENARIO_ORDER:
            self.assertEqual(
                rb_by_sc[sc_name]["baseline_non_humanoid_to_humanoid_displaced_hours"], "0"
            )
            self.assertIs(rb_by_sc[sc_name]["portfolio_crew_hours_freed_matches_standard"], True)
        self.assertEqual(
            rb_by_sc["post_cap_inc_targeted_fleet_relief"][
                "humanoid_charging_saved_vs_standard_kwh_per_week"
            ],
            "6",
        )
        self.assertEqual(
            rb_by_sc["post_cap_inc_full_fleet_relief"][
                "humanoid_charging_saved_vs_standard_kwh_per_week"
            ],
            "37",
        )

    # 6. Updated 4-increment CAP-INC simulated R0 fab payback & OCE fab handoff

    def test_active_4_increment_cap_inc_payback_and_oce_fab_handoff(self):
        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        pb = doc["active_4_increment_cap_inc_and_payback"]

        self.assertEqual(pb["status"], "synthetic_r0_bookkeeping_only")
        self.assertEqual(len(pb["active_ranked_increments"]), 4)
        self.assertEqual(len(pb["retired_or_excluded_increments"]), 2)
        self.assertEqual(
            pb["one_time_oce_fab_build_hours_active_4_inc_7_roadmap_sites"],
            fmt_decimal(PORTFOLIO_V5_ACTIVE_4_INC_7_SITE_FAB_HOURS),
        )
        self.assertEqual(
            pb["deep_space_ship_optional_kit_fab_hours_reference"],
            fmt_decimal(PORTFOLIO_V5_DEEP_SPACE_KIT_FAB_HOURS),
        )
        self.assertEqual(
            pb["extended_8_site_fab_build_hours_with_deep_space_kit"],
            fmt_decimal(PORTFOLIO_V5_EXTENDED_8_SITE_FAB_HOURS),
        )
        self.assertEqual(pb["retired_cap_inc_06_fab_hours_removed"], "72")
        self.assertEqual(
            pb["simulated_payback_weeks_equivalent_same_fleet"],
            fmt_decimal(Decimal("301") / Decimal("195.680007")),
        )
        self.assertEqual(pb["simulated_payback_weeks_equivalent_same_fleet"], "1.538226")
        self.assertEqual(
            pb["simulated_payback_weeks_equivalent_targeted_fleet_relief"],
            fmt_decimal(Decimal("301") / Decimal("219.5")),
        )
        self.assertEqual(pb["simulated_payback_weeks_equivalent_targeted_fleet_relief"], "1.371298")
        self.assertEqual(pb["simulated_payback_weeks_equivalent_full_fleet_relief"], "1.371298")
        self.assertEqual(
            pb["simulated_payback_weeks_equivalent_extended_8_site_targeted"],
            fmt_decimal(Decimal("346") / Decimal("219.5")),
        )
        self.assertEqual(pb["simulated_payback_weeks_equivalent_extended_8_site_targeted"], "1.57631")

        handoff = pb["oce_fab_handoff"]
        self.assertEqual(handoff["target_repo"], "open-construction-equipment")
        self.assertIs(handoff["fabrication_release"], False)
        self.assertIs(handoff["eligible_for_fabrication"], False)
        self.assertIs(handoff["manufacturing_release"], False)
        self.assertIs(handoff["physical_operation_authorized"], False)
        self.assertIs(handoff["sterile_fluid_path"], False)
        self.assertIsNone(handoff["part_mass_kg"])
        self.assertIsNone(handoff["consumable_mass_kg"])
        self.assertEqual(
            handoff["by_process_hours_across_7_roadmap_sites"],
            {"additive_fabrication": "161", "machining_welding": "140"},
        )

    # 7. Dual settlement-002 robot surplus clearance (7/7 clear adjusted surplus)

    def test_dual_settlement_002_robot_surplus_clearance(self):
        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        dual = doc["dual_settlement_002_robot_surplus_clearance"]

        self.assertEqual(dual["baseline_site_count"], 7)
        self.assertEqual(dual["no_baseline_site_count"], 2)
        self.assertEqual(dual["frozen_exceeds_count"], 2)
        self.assertEqual(dual["frozen_exceeds_site_ids"], ["earth-subsurface", "orbital-station"])
        self.assertEqual(dual["adjusted_14_repo_within_count"], 7)
        self.assertEqual(dual["adjusted_14_repo_exceeds_count"], 0)
        self.assertIs(dual["all_7_baseline_sites_clear_adjusted_surplus"], True)

        spot = {r["site_id"]: r for r in dual["formerly_pinched_sites_spotlight"]}
        self.assertEqual(spot["earth-subsurface"]["allocated_humanoid_hours_per_week"], "24.75")
        self.assertEqual(
            spot["earth-subsurface"]["adjusted_14_repo_robot_surplus_hours_per_week"], "34.206718"
        )
        self.assertEqual(
            spot["earth-subsurface"]["adjusted_14_repo_status"],
            "within_active_14_repo_adjusted_surplus",
        )
        self.assertEqual(spot["orbital-station"]["allocated_humanoid_hours_per_week"], "14")
        self.assertEqual(
            spot["orbital-station"]["adjusted_14_repo_robot_surplus_hours_per_week"], "18.031972"
        )
        self.assertEqual(
            spot["orbital-station"]["adjusted_14_repo_status"],
            "within_active_14_repo_adjusted_surplus",
        )

    # 8. R0 governance flags & validator tamper detection

    def test_r0_governance_flags_and_validator_tamper_detection(self):
        doc = json.loads(TARGETED_RELIEF_PATH.read_text(encoding="utf-8"))
        b = doc["boundaries"]
        self.assertEqual(b["readiness"], "R0")
        self.assertEqual(b["bg_gates_status"], "UNRESOLVED")
        self.assertEqual(len(b["unresolved_gate_ids"]), 15)
        self.assertEqual(b["sustainability"], "not_assessed")
        self.assertEqual(b["checked_poses"], 0)
        for flag in (
            "simulation_only",
            "counterfactual_simulation_only",
            "human_review_required",
            "gates_unresolved",
        ):
            self.assertIs(b[flag], True, flag)
        for flag in (
            "physical_operation_authorized",
            "sterile_fluid_path",
            "sterile_fluid_path_verified",
            "manufacturing_release",
            "fabrication_release",
            "eligible_for_fabrication",
            "physical_flight_ready",
            "habitability_assessed",
        ):
            self.assertIs(b[flag], False, flag)

        # Validator rejects tampered governance flags, orbital closure, payback, displacement, and duty cycle
        bad_flag = copy.deepcopy(doc)
        bad_flag["boundaries"]["sterile_fluid_path"] = True
        self.assertTrue(validate_targeted_fleet_relief_and_orbital_closure(bad_flag))

        bad_orb = copy.deepcopy(doc)
        bad_orb["orbital_station_closure_analysis"]["settlement_005_14_repo"][
            "targeted_fleet_relief_two_anchored_units"
        ]["third_orbital_unit_needed"] = True
        self.assertTrue(validate_targeted_fleet_relief_and_orbital_closure(bad_orb))

        bad_payback = copy.deepcopy(doc)
        bad_payback["active_4_increment_cap_inc_and_payback"][
            "simulated_payback_weeks_equivalent_targeted_fleet_relief"
        ] = "0.5"
        self.assertTrue(validate_targeted_fleet_relief_and_orbital_closure(bad_payback))

        bad_dc = copy.deepcopy(doc)
        bad_dc["portfolio_relief_comparison"]["duty_cycle_extension_bound"][
            "added_humanoid_hours_per_week"
        ] = "10"
        self.assertTrue(validate_targeted_fleet_relief_and_orbital_closure(bad_dc))

        bad_disp = copy.deepcopy(doc)
        bad_disp["cross_class_displacement_and_least_displacement_check"][
            "targeted_relief_to_full_relief"
        ]["wasted_charging_kwh_per_week"] = "0"
        self.assertTrue(validate_targeted_fleet_relief_and_orbital_closure(bad_disp))

        bad_dual = copy.deepcopy(doc)
        bad_dual["dual_settlement_002_robot_surplus_clearance"][
            "adjusted_14_repo_exceeds_count"
        ] = 1
        self.assertTrue(validate_targeted_fleet_relief_and_orbital_closure(bad_dual))

    # 9. Symlink/overwrite guards & fail-closed tampered CSVs

    def test_symlink_and_overwrite_guards_on_emit_targeted_fleet_relief(self):
        cmd = "emit-targeted-fleet-relief"
        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        self._assert_cli_fails((cmd, "--out", str(dangling_link)), "symlink")
        self.assertFalse(dangling_target.exists())

        real_target = self.root / "real-target.json"
        real_target.write_text("keep", encoding="utf-8")
        existing_link = self.root / "existing-link.json"
        existing_link.symlink_to(real_target)
        self._assert_cli_fails((cmd, "--out", str(existing_link), "--force"), "symlink")
        self.assertEqual(real_target.read_text(encoding="utf-8"), "keep")

        real_dir = self.root / "real-dir"
        real_dir.mkdir()
        link_dir = self.root / "link-dir"
        link_dir.symlink_to(real_dir)
        nested = link_dir / "nested.json"
        with self.assertRaisesRegex(TaskContractError, "symlink parent"):
            check_safe_output_path(nested, force=True)
        self._assert_cli_fails((cmd, "--out", str(nested), "--force"), "symlink parent")

        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails((cmd, "--out", str(regular)), "refusing to overwrite")
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli(cmd, "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), TARGETED_RELIEF_PATH.read_bytes())

    def test_tampered_inputs_fail_closed(self):
        # Tampered counterfactual CSV: sterile_fluid_path flipped to true rejected
        bad_cf_text = COUNTERFACTUAL_V5_CSV_PATH.read_text(encoding="utf-8").replace(
            ",false,BG-001..015 UNRESOLVED", ",true,BG-001..015 UNRESOLVED", 1
        )
        bad_cf = self.root / "bad-sterile.csv"
        bad_cf.write_text(bad_cf_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "sterile_fluid_path"):
            build_targeted_fleet_relief_and_orbital_closure(
                repo_root=REPO_ROOT, counterfactual_csv_path=bad_cf
            )

        # Tampered counterfactual CSV: readiness flipped to R1 rejected
        bad_r1_text = COUNTERFACTUAL_V5_CSV_PATH.read_text(encoding="utf-8").replace(",R0,", ",R1,", 1)
        bad_r1 = self.root / "bad-r1.csv"
        bad_r1.write_text(bad_r1_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "readiness"):
            build_targeted_fleet_relief_and_orbital_closure(
                repo_root=REPO_ROOT, counterfactual_csv_path=bad_r1
            )

        # Tampered site-summary CSV: baseline parity mismatch rejected
        bad_ss_text = SITE_SUMMARY_V5_CSV_PATH.read_text(encoding="utf-8").replace(
            ",4,4,0,0,0,0,1,0,4,0,0,0,0,", ",4,3,1,0,1,0,0.75,1,3,0,0,0,0,", 1
        )
        bad_ss = self.root / "bad-summary.csv"
        bad_ss.write_text(bad_ss_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "site-summary"):
            build_targeted_fleet_relief_and_orbital_closure(
                repo_root=REPO_ROOT, site_summary_csv_path=bad_ss
            )

        # Tampered energy-thermal-overlay CSV: charging savings mismatch rejected
        bad_et_text = ENERGY_THERMAL_V5_CSV_PATH.read_text(encoding="utf-8").replace(
            ",378,96,", ",377,96,", 1
        )
        bad_et = self.root / "bad-et.csv"
        bad_et.write_text(bad_et_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "energy-thermal-overlay"):
            build_targeted_fleet_relief_and_orbital_closure(
                repo_root=REPO_ROOT, energy_thermal_csv_path=bad_et
            )

        # Tampered humanoid-skill-gaps CSV: missing active skill rejected
        bad_gaps_lines = SKILL_GAPS_V5_CSV_PATH.read_text(encoding="utf-8").splitlines()
        bad_gaps = self.root / "bad-gaps.csv"
        bad_gaps.write_text("\n".join(bad_gaps_lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "humanoid-skill-gaps"):
            build_targeted_fleet_relief_and_orbital_closure(
                repo_root=REPO_ROOT, skill_gaps_csv_path=bad_gaps
            )

    # 10. Frozen Phase 2 & prior settlement waves non-regression

    def test_frozen_phase2_and_prior_waves_remain_completely_untouched(self):
        for relpath, expected_sha in FROZEN_NON_REGRESSION_PINS.items():
            path = REPO_ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, relpath)

    # 11. Docs/README pins & zero host paths

    def test_docs_readme_pins_and_zero_host_paths(self):
        phase4_docs = DOCS_PHASE4_PATH.read_text(encoding="utf-8")
        for token in (
            HUB_ALLOCATION_V5_COMMIT,
            PINNED_HUB_ALLOCATION_V5_JSON_SHA256,
            PINNED_COUNTERFACTUAL_V5_CSV_SHA256,
            PINNED_ENERGY_THERMAL_V5_CSV_SHA256,
            PINNED_SITE_SUMMARY_V5_CSV_SHA256,
            PINNED_HUMANOID_SKILL_GAPS_V5_CSV_SHA256,
            TARGETED_RELIEF_SHA256,
            CONTRIBUTION_V5_SHA256,
            "23.819993",
            "47.639986",
            "64.2857%",
            "0.734009",
            "0.947761",
            "0.814275",
            "1.538226",
            "1.371298",
            "1.57631",
            "34.206718",
            "18.031972",
        ):
            self.assertIn(token, phase4_docs, token)

        v5_docs = DOCS_V5_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-targeted-fleet-relief", v5_docs)
        self.assertIn(TARGETED_RELIEF_SHA256, v5_docs)
        self.assertIn("settlement-005-targeted-fleet-relief.md", v5_docs)

        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-targeted-fleet-relief", readme)
        self.assertIn("docs/settlement-005-targeted-fleet-relief.md", readme)

        forbidden_host_prefix = "/" + "workspace/"
        for path in (
            EMITTER_V2_PATH,
            TARGETED_RELIEF_PATH,
            DOCS_PHASE4_PATH,
            DOCS_V5_PATH,
            README_PATH,
            COUNTERFACTUAL_V5_CSV_PATH,
            ENERGY_THERMAL_V5_CSV_PATH,
            SITE_SUMMARY_V5_CSV_PATH,
            SKILL_GAPS_V5_CSV_PATH,
            Path(__file__).resolve(),
        ):
            self.assertNotIn(
                forbidden_host_prefix,
                path.read_text(encoding="utf-8"),
                f"host path leaked in {path.name}",
            )


if __name__ == "__main__":
    unittest.main()
