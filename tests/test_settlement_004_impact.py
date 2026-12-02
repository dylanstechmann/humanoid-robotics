"""Tests for Phase 4 settlement-004 CAP-INC simulation impact & OCE fab handoff.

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
    CAP_INC_IMPACT_SCHEMA,
    TaskContractError,
    build_cap_inc_simulation_impact,
    canonical_json_bytes,
    check_safe_output_path,
    validate_cap_inc_simulation_impact,
)
from humanoid_robotics.cap_inc_impact import (
    COUNTERFACTUAL_SCENARIO_ORDER,
    EXPECTED_SAME_FLEET_SATURATED_SITES,
    EXPECTED_WITH_FLEET_RELIEF_SATURATED_SITES,
    HUB_ALLOCATION_V4_COMMIT,
    PINNED_COUNTERFACTUAL_CSV_BYTES,
    PINNED_COUNTERFACTUAL_CSV_SHA256,
    PINNED_HUMANOID_GAPS_V4_CSV_BYTES,
    PINNED_HUMANOID_GAPS_V4_CSV_SHA256,
    PINNED_SITE_SUMMARY_V4_CSV_BYTES,
    PINNED_SITE_SUMMARY_V4_CSV_SHA256,
    PORTFOLIO_S3_FLOOR_HOURS_PER_WEEK,
    PORTFOLIO_UNIQUE_S2_CEILING_HOURS_PER_WEEK,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_003 import (
    PINNED_SCENARIO_V3_SHA256,
    PINNED_VALIDATOR_SHA256,
)
from humanoid_robotics.settlement_004 import (
    PINNED_CONTRACT_V4_SHA256,
    PINNED_SCENARIO_V4_BYTES,
    PINNED_SCENARIO_V4_SHA256,
)
from humanoid_robotics.settlement_004_contract import canonical_json, fmt_decimal

REPO_ROOT = Path(__file__).resolve().parent.parent

COUNTERFACTUAL_CSV_PATH = (
    REPO_ROOT / "examples/settlement-004/allocation/counterfactual-cap-inc.csv"
)
GAPS_V4_CSV_PATH = REPO_ROOT / "examples/settlement-004/allocation/humanoid-gaps.csv"
SITE_SUMMARY_V4_CSV_PATH = (
    REPO_ROOT / "examples/settlement-004/allocation/site-summary.csv"
)
IMPACT_PATH = REPO_ROOT / "examples/settlement-004/cap-inc-simulation-impact.json"
SCENARIO_V4_PATH = REPO_ROOT / "examples/settlement-004/scenario.json"
FLEET_RELIEF_PATH = REPO_ROOT / "examples/settlement-004/fleet-relief-analysis.json"
CONTRIBUTION_V4_PATH = REPO_ROOT / "examples/settlement-004/operations-contribution.json"
ROADMAP_V3_PATH = REPO_ROOT / "examples/settlement-003/capability-roadmap.json"
DOCS_IMPACT_PATH = REPO_ROOT / "docs/settlement-004-cap-inc-impact.md"
DOCS_V4_PATH = REPO_ROOT / "docs/settlement-004.md"
README_PATH = REPO_ROOT / "README.md"

IMPACT_BYTES = 68236
IMPACT_SHA256 = (
    "605a1b909733c90e34646ac5174e24ea4bd9b415b48ee46679afa559065a28c8"
)

# Frozen prior waves + Phase 2 settlement-004 artifacts + contracts that MUST stay untouched.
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
    "src/humanoid_robotics/settlement_operations.py": PINNED_VALIDATOR_SHA256,
    "src/humanoid_robotics/settlement_004_contract.py": PINNED_CONTRACT_V4_SHA256,
}


class Settlement004CapIncImpactTests(unittest.TestCase):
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

    # 1. Vendored Phase 3 CSV byte & SHA-256 pins

    def test_vendored_phase3_csv_sha256_and_byte_pins(self):
        cf_raw = COUNTERFACTUAL_CSV_PATH.read_bytes()
        self.assertEqual(len(cf_raw), PINNED_COUNTERFACTUAL_CSV_BYTES)
        self.assertEqual(hashlib.sha256(cf_raw).hexdigest(), PINNED_COUNTERFACTUAL_CSV_SHA256)

        gaps_raw = GAPS_V4_CSV_PATH.read_bytes()
        self.assertEqual(len(gaps_raw), PINNED_HUMANOID_GAPS_V4_CSV_BYTES)
        self.assertEqual(hashlib.sha256(gaps_raw).hexdigest(), PINNED_HUMANOID_GAPS_V4_CSV_SHA256)

        summary_raw = SITE_SUMMARY_V4_CSV_PATH.read_bytes()
        self.assertEqual(len(summary_raw), PINNED_SITE_SUMMARY_V4_CSV_BYTES)
        self.assertEqual(
            hashlib.sha256(summary_raw).hexdigest(), PINNED_SITE_SUMMARY_V4_CSV_SHA256
        )

        doc = json.loads(IMPACT_PATH.read_text(encoding="utf-8"))
        inputs = doc["source_inputs"]
        self.assertEqual(inputs["hub_repo"], "habitat-resource-sandbox")
        self.assertEqual(inputs["hub_allocation_commit"], HUB_ALLOCATION_V4_COMMIT)
        self.assertEqual(
            inputs["counterfactual_cap_inc_csv"]["bytes"], PINNED_COUNTERFACTUAL_CSV_BYTES
        )
        self.assertEqual(
            inputs["counterfactual_cap_inc_csv"]["sha256"], PINNED_COUNTERFACTUAL_CSV_SHA256
        )
        self.assertEqual(
            inputs["humanoid_gaps_csv"]["bytes"], PINNED_HUMANOID_GAPS_V4_CSV_BYTES
        )
        self.assertEqual(
            inputs["humanoid_gaps_csv"]["sha256"], PINNED_HUMANOID_GAPS_V4_CSV_SHA256
        )
        self.assertEqual(
            inputs["site_summary_csv"]["bytes"], PINNED_SITE_SUMMARY_V4_CSV_BYTES
        )
        self.assertEqual(
            inputs["site_summary_csv"]["sha256"], PINNED_SITE_SUMMARY_V4_CSV_SHA256
        )
        self.assertEqual(inputs["scenario_json"]["bytes"], PINNED_SCENARIO_V4_BYTES)
        self.assertEqual(inputs["scenario_json"]["sha256"], PINNED_SCENARIO_V4_SHA256)
        self.assertEqual(
            inputs["settlement_003_capability_roadmap_json"]["sha256"],
            FROZEN_NON_REGRESSION_PINS["examples/settlement-003/capability-roadmap.json"],
        )
        self.assertEqual(
            inputs["fleet_relief_analysis_json"]["sha256"],
            FROZEN_NON_REGRESSION_PINS["examples/settlement-004/fleet-relief-analysis.json"],
        )
        self.assertEqual(
            inputs["operations_contribution_json"]["sha256"],
            FROZEN_NON_REGRESSION_PINS["examples/settlement-004/operations-contribution.json"],
        )

    # 2. Re-emit byte-equality + SHA-256 pin (Python API, --out, stdout)

    def test_reemit_cap_inc_impact_matches_committed_bytes_and_sha256(self):
        committed = IMPACT_PATH.read_bytes()
        self.assertEqual(len(committed), IMPACT_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), IMPACT_SHA256)

        fresh = build_cap_inc_simulation_impact(repo_root=REPO_ROOT)
        self.assertEqual(validate_cap_inc_simulation_impact(fresh), [])
        self.assertEqual(canonical_json(fresh).encode("utf-8"), committed)
        self.assertEqual(canonical_json_bytes(fresh), committed)

        out = self.root / "fresh-cap-inc-impact.json"
        rc, stdout = self._run_cli("emit-cap-inc-impact", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], CAP_INC_IMPACT_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], IMPACT_BYTES)
        self.assertEqual(receipt["sha256"], IMPACT_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-cap-inc-impact")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    # 3. Exact CSV parity & counterfactual monotonicity across all 3 scenarios and 9 sites

    def test_exact_csv_parity_and_counterfactual_monotonicity(self):
        doc = json.loads(IMPACT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_cap_inc_simulation_impact(doc), [])

        with COUNTERFACTUAL_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            cf_rows = list(csv.DictReader(handle))
        with SITE_SUMMARY_V4_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            ss_by_site = {r["site_id"]: r for r in csv.DictReader(handle)}
        with GAPS_V4_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            gap_rows = list(csv.DictReader(handle))

        self.assertEqual(len(cf_rows), 30)
        cf_index = {(r["scenario_name"], r["site_id"]): r for r in cf_rows}

        # Portfolio scenarios exact CSV parity & lift values
        scenarios = {s["scenario_name"]: s for s in doc["portfolio_scenarios"]}
        self.assertEqual(tuple(scenarios.keys()), COUNTERFACTUAL_SCENARIO_ORDER)

        for sc_name in COUNTERFACTUAL_SCENARIO_ORDER:
            csv_pt = cf_index[(sc_name, "PORTFOLIO_TOTAL")]
            sc = scenarios[sc_name]
            for field in (
                "total_demand_hours",
                "automated_hours",
                "crew_hours",
                "unallocated_hours",
                "automation_fraction",
                "humanoid_capacity_hours",
                "humanoid_allocated_hours",
                "humanoid_remaining_hours",
                "crew_hours_freed_vs_baseline",
                "unique_longevity_demand_hours",
                "unique_longevity_automated_hours",
                "unique_longevity_crew_hours",
                "unique_longevity_automation_fraction",
            ):
                self.assertEqual(sc[field], csv_pt[field], f"{sc_name}.{field}")

        # Exact prompt-pinned headline numbers
        base = scenarios["baseline_r0"]
        same = scenarios["post_cap_inc_same_fleet"]
        relief = scenarios["post_cap_inc_with_fleet_relief"]

        self.assertEqual(base["automation_percent"], "44.0568")
        self.assertEqual(base["humanoid_allocated_hours"], "117.5")
        self.assertEqual(base["humanoid_capacity_hours"], "300.38001")
        self.assertEqual(base["s3_crew_floor_hours"], fmt_decimal(PORTFOLIO_S3_FLOOR_HOURS_PER_WEEK))
        self.assertEqual(
            base["residual_s2_and_below_crew_hours"],
            fmt_decimal(PORTFOLIO_UNIQUE_S2_CEILING_HOURS_PER_WEEK),
        )

        self.assertEqual(same["automation_percent"], "69.7274")
        self.assertEqual(same["crew_hours_freed_vs_baseline"], "233.88001")
        self.assertEqual(same["humanoid_allocated_hours"], "283.88001")
        self.assertEqual(same["humanoid_capacity_hours"], "300.38001")
        self.assertEqual(same["saturated_site_count"], 6)
        self.assertEqual(tuple(same["saturated_site_ids"]), EXPECTED_SAME_FLEET_SATURATED_SITES)
        self.assertEqual(same["residual_s2_and_below_crew_hours"], "111.30749")

        self.assertEqual(relief["automation_percent"], "80.8126")
        self.assertEqual(relief["crew_hours_freed_vs_baseline"], "334.875")
        self.assertEqual(relief["humanoid_allocated_hours"], "420.875")
        self.assertEqual(relief["humanoid_capacity_hours"], "594.38001")
        self.assertEqual(relief["saturated_site_count"], 1)
        self.assertEqual(
            tuple(relief["saturated_site_ids"]), EXPECTED_WITH_FLEET_RELIEF_SATURATED_SITES
        )
        self.assertEqual(relief["residual_s2_and_below_crew_hours"], "10.3125")

        # Strict monotonicity across the 3 portfolio stages
        self.assertLess(Decimal(base["automated_hours"]), Decimal(same["automated_hours"]))
        self.assertLess(Decimal(same["automated_hours"]), Decimal(relief["automated_hours"]))
        self.assertGreater(Decimal(base["crew_hours"]), Decimal(same["crew_hours"]))
        self.assertGreater(Decimal(same["crew_hours"]), Decimal(relief["crew_hours"]))
        self.assertLess(
            Decimal(base["automation_fraction"]), Decimal(same["automation_fraction"])
        )
        self.assertLess(
            Decimal(same["automation_fraction"]), Decimal(relief["automation_fraction"])
        )

        # Exact per-site CSV parity + monotonicity across all 9 sites
        self.assertEqual(len(doc["site_impacts"]), 9)
        for site_entry in doc["site_impacts"]:
            sid = site_entry["site_id"]
            ss = ss_by_site[sid]
            self.assertEqual(site_entry["tier"], ss["tier"], sid)
            self.assertEqual(site_entry["task_unit_count"], int(ss["task_unit_count"]), sid)
            self.assertEqual(site_entry["total_demand_hours"], ss["total_demand_hours"], sid)
            self.assertEqual(
                site_entry["settlement_002_crosscheck_status"],
                ss["settlement_002_crosscheck_status"],
                sid,
            )
            for sc_name in COUNTERFACTUAL_SCENARIO_ORDER:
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
                    "crew_hours_freed_vs_baseline",
                    "unique_longevity_demand_hours",
                    "unique_longevity_automated_hours",
                    "unique_longevity_crew_hours",
                    "unique_longevity_automation_fraction",
                ):
                    self.assertEqual(snap[field], csv_row[field], f"{sid}.{sc_name}.{field}")
                self.assertEqual(
                    snap["humanoid_saturated"],
                    csv_row["humanoid_saturated"] == "true",
                    f"{sid}.{sc_name}.humanoid_saturated",
                )

            b_s = site_entry["baseline_r0"]
            s_s = site_entry["post_cap_inc_same_fleet"]
            r_s = site_entry["post_cap_inc_with_fleet_relief"]
            self.assertLessEqual(Decimal(b_s["automated_hours"]), Decimal(s_s["automated_hours"]))
            self.assertLessEqual(Decimal(s_s["automated_hours"]), Decimal(r_s["automated_hours"]))
            self.assertGreaterEqual(Decimal(b_s["crew_hours"]), Decimal(s_s["crew_hours"]))
            self.assertGreaterEqual(Decimal(s_s["crew_hours"]), Decimal(r_s["crew_hours"]))
            if sid == "orbital-station":
                self.assertEqual(r_s["residual_s2_and_below_crew_hours"], "10.3125")
                self.assertEqual(site_entry["s3_crew_floor_hours"], "22.5")
            else:
                self.assertEqual(r_s["residual_s2_and_below_crew_hours"], "0", sid)

        # Exact humanoid-gaps.csv parity
        ranked = doc["gap_evolution_and_cap_inc_mapping"]["ranked_increments"]
        self.assertEqual(len(ranked), 6)
        for csv_row, item in zip(gap_rows, ranked):
            self.assertEqual(item["rank"], int(csv_row["rank"]))
            self.assertEqual(item["skill_id"], csv_row["skill_id"])
            self.assertEqual(
                item["settlement_004_gap_hours_per_week"],
                csv_row["crew_and_unallocated_hours_per_week"],
            )
            self.assertEqual(item["site_count"], int(csv_row["site_count"]))
            self.assertEqual(item["sites"], csv_row["sites"].split(";"))
            self.assertEqual(item["task_count"], int(csv_row["task_count"]))
            self.assertEqual(item["task_ids"], csv_row["task_ids"].split(";"))

    # 4. Orbital-station spotlight, simulated payback ratio & OCE fab handoff

    def test_orbital_overflow_spotlight_and_simulated_payback_ratio(self):
        doc = json.loads(IMPACT_PATH.read_text(encoding="utf-8"))

        orb = doc["saturation_and_overflow_findings"]["with_fleet_relief_residual_overflow"][
            "orbital_station_spotlight"
        ]
        self.assertEqual(orb["site_id"], "orbital-station")
        self.assertEqual(orb["post_relief_humanoid_capacity_hours"], "42")
        self.assertEqual(orb["post_relief_humanoid_allocated_hours"], "42")
        self.assertIs(orb["post_relief_humanoid_saturated"], True)
        self.assertEqual(orb["post_relief_crew_hours"], "32.8125")
        self.assertEqual(orb["s3_crew_floor_hours"], "22.5")
        self.assertEqual(orb["residual_s2_and_below_overflow_hours"], "10.3125")
        self.assertEqual(orb["residual_s2_longevity_overflow_hours"], "4.8125")
        self.assertEqual(orb["residual_s2_non_longevity_overflow_hours"], "5.5")

        payback = doc["simulated_payback_and_oce_fab_handoff"]
        self.assertEqual(payback["status"], "synthetic_r0_bookkeeping_only")
        self.assertEqual(payback["one_time_oce_fab_build_hours_settlement_003_7_site_study"], "373")
        self.assertEqual(payback["portfolio_crew_hours_freed_per_week_with_fleet_relief"], "334.875")
        self.assertEqual(payback["portfolio_crew_hours_freed_per_week_same_fleet"], "233.88001")
        self.assertEqual(
            payback["simulated_payback_weeks_equivalent_with_fleet_relief"],
            fmt_decimal(Decimal("373") / Decimal("334.875")),
        )
        self.assertEqual(payback["simulated_payback_weeks_equivalent_with_fleet_relief"], "1.113848")
        self.assertEqual(
            payback["simulated_payback_weeks_equivalent_same_fleet"],
            fmt_decimal(Decimal("373") / Decimal("233.88001")),
        )
        self.assertEqual(payback["simulated_payback_weeks_equivalent_same_fleet"], "1.594835")
        self.assertEqual(payback["deep_space_ship_optional_kit_fab_hours_reference"], "45")
        self.assertEqual(payback["extended_8_site_fab_build_hours_reference"], "418")
        self.assertEqual(
            payback["simulated_payback_weeks_equivalent_with_deep_space_kit_reference"],
            "1.248227",
        )

        # Caveats explicitly exclude unmodeled R1-R5 qualification, testing, and hardware mass
        caveats_blob = " ".join(payback["caveats"]).lower()
        for token in ("r1-r5", "qualification", "mass", "bg-001..015", "sterile_fluid_path=false"):
            self.assertIn(token, caveats_blob)

        handoff = payback["oce_fab_handoff"]
        self.assertEqual(handoff["target_repo"], "open-construction-equipment")
        self.assertIs(handoff["fabrication_release"], False)
        self.assertIs(handoff["eligible_for_fabrication"], False)
        self.assertIs(handoff["manufacturing_release"], False)
        self.assertIs(handoff["physical_operation_authorized"], False)
        self.assertIs(handoff["sterile_fluid_path"], False)
        self.assertIsNone(handoff["part_mass_kg"])
        self.assertIsNone(handoff["consumable_mass_kg"])

    # 5. Governance flags & validator tamper detection

    def test_r0_governance_flags_and_validator_tamper_detection(self):
        doc = json.loads(IMPACT_PATH.read_text(encoding="utf-8"))
        b = doc["boundaries"]
        self.assertEqual(b["readiness"], "R0")
        self.assertEqual(b["bg_gates_status"], "UNRESOLVED")
        self.assertEqual(len(b["unresolved_gate_ids"]), 15)
        self.assertEqual(b["unresolved_gate_ids"][0], "BG-001")
        self.assertEqual(b["unresolved_gate_ids"][-1], "BG-015")
        self.assertEqual(b["sustainability"], "not_assessed")
        self.assertEqual(b["checked_poses"], 0)
        self.assertIs(b["simulation_only"], True)
        self.assertIs(b["counterfactual_simulation_only"], True)
        self.assertIs(b["human_review_required"], True)
        self.assertIs(b["gates_unresolved"], True)
        self.assertIs(b["physical_operation_authorized"], False)
        self.assertIs(b["sterile_fluid_path"], False)
        self.assertIs(b["sterile_fluid_path_verified"], False)
        self.assertIs(b["manufacturing_release"], False)
        self.assertIs(b["fabrication_release"], False)
        self.assertIs(b["eligible_for_fabrication"], False)
        self.assertIs(b["physical_flight_ready"], False)
        self.assertIs(b["habitability_assessed"], False)

        for sc in doc["portfolio_scenarios"]:
            gov = sc["governance"]
            self.assertEqual(gov["readiness"], "R0")
            self.assertIs(gov["simulation_only"], True)
            self.assertIs(gov["counterfactual_simulation_only"], True)
            self.assertIs(gov["physical_operation_authorized"], False)
            self.assertIs(gov["sterile_fluid_path"], False)
            self.assertIs(gov["manufacturing_release"], False)
            self.assertEqual(gov["bg_gates_status"], "UNRESOLVED")

        for item in doc["gap_evolution_and_cap_inc_mapping"]["ranked_increments"]:
            self.assertEqual(item["readiness"], "R0")
            self.assertIs(item["simulation_only"], True)
            self.assertIs(item["physical_operation_authorized"], False)
            self.assertIs(item["sterile_fluid_path"], False)
            self.assertIs(item["manufacturing_release"], False)
            self.assertIs(item["fabrication_release"], False)
            self.assertIs(item["eligible_for_fabrication"], False)

        # Validator rejects tampered governance flags, monotonicity violations, and payback edits
        bad_flag = copy.deepcopy(doc)
        bad_flag["boundaries"]["sterile_fluid_path"] = True
        self.assertTrue(validate_cap_inc_simulation_impact(bad_flag))

        bad_sc_flag = copy.deepcopy(doc)
        bad_sc_flag["portfolio_scenarios"][2]["governance"]["physical_operation_authorized"] = True
        self.assertTrue(validate_cap_inc_simulation_impact(bad_sc_flag))

        bad_mono = copy.deepcopy(doc)
        bad_mono["portfolio_scenarios"][2]["automated_hours"] = "100"
        self.assertTrue(validate_cap_inc_simulation_impact(bad_mono))

        bad_payback = copy.deepcopy(doc)
        bad_payback["simulated_payback_and_oce_fab_handoff"][
            "simulated_payback_weeks_equivalent_with_fleet_relief"
        ] = "0.5"
        self.assertTrue(validate_cap_inc_simulation_impact(bad_payback))

    # 6. Symlink/overwrite guards & fail-closed tampered inputs

    def test_symlink_and_overwrite_guards_on_emit_cap_inc_impact(self):
        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        self._assert_cli_fails(("emit-cap-inc-impact", "--out", str(dangling_link)), "symlink")
        self.assertFalse(dangling_target.exists())

        real_target = self.root / "real-target.json"
        real_target.write_text("keep", encoding="utf-8")
        existing_link = self.root / "existing-link.json"
        existing_link.symlink_to(real_target)
        self._assert_cli_fails(
            ("emit-cap-inc-impact", "--out", str(existing_link), "--force"), "symlink"
        )
        self.assertEqual(real_target.read_text(encoding="utf-8"), "keep")

        real_dir = self.root / "real-dir"
        real_dir.mkdir()
        link_dir = self.root / "link-dir"
        link_dir.symlink_to(real_dir)
        nested = link_dir / "nested.json"
        with self.assertRaisesRegex(TaskContractError, "symlink parent"):
            check_safe_output_path(nested, force=True)
        self._assert_cli_fails(
            ("emit-cap-inc-impact", "--out", str(nested), "--force"), "symlink parent"
        )

        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails(
            ("emit-cap-inc-impact", "--out", str(regular)), "refusing to overwrite"
        )
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli("emit-cap-inc-impact", "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), IMPACT_PATH.read_bytes())

    def test_tampered_inputs_fail_closed(self):
        # Tampered counterfactual CSV: sterile_fluid_path flipped to true rejected
        bad_cf_text = COUNTERFACTUAL_CSV_PATH.read_text(encoding="utf-8").replace(
            ",false,BG-001..015 UNRESOLVED", ",true,BG-001..015 UNRESOLVED", 1
        )
        bad_cf = self.root / "bad-sterile.csv"
        bad_cf.write_text(bad_cf_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "sterile_fluid_path"):
            build_cap_inc_simulation_impact(repo_root=REPO_ROOT, counterfactual_csv_path=bad_cf)

        # Tampered counterfactual CSV: readiness flipped to R1 rejected
        bad_r1_text = COUNTERFACTUAL_CSV_PATH.read_text(encoding="utf-8").replace(",R0,", ",R1,", 1)
        bad_r1 = self.root / "bad-r1.csv"
        bad_r1.write_text(bad_r1_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "readiness"):
            build_cap_inc_simulation_impact(repo_root=REPO_ROOT, counterfactual_csv_path=bad_r1)

        # Tampered site-summary CSV: baseline parity mismatch rejected
        bad_ss_text = SITE_SUMMARY_V4_CSV_PATH.read_text(encoding="utf-8").replace(
            ",4,4,0,0,1,0,4,0,0,0,0,", ",4,3,1,0,0.75,1,3,0,0,0,0,", 1
        )
        bad_ss = self.root / "bad-summary.csv"
        bad_ss.write_text(bad_ss_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "site-summary"):
            build_cap_inc_simulation_impact(repo_root=REPO_ROOT, site_summary_csv_path=bad_ss)

        # Tampered roadmap: fabrication_release=True rejected
        rm = json.loads(ROADMAP_V3_PATH.read_text(encoding="utf-8"))
        rm["boundaries"]["fabrication_release"] = True
        bad_rm = self.root / "bad-roadmap.json"
        bad_rm.write_text(json.dumps(rm), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "capability roadmap"):
            build_cap_inc_simulation_impact(repo_root=REPO_ROOT, capability_roadmap_path=bad_rm)

    # 7. Frozen Phase 2 & prior settlement waves non-regression

    def test_frozen_phase2_and_prior_waves_remain_completely_untouched(self):
        for relpath, expected_sha in FROZEN_NON_REGRESSION_PINS.items():
            path = REPO_ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, relpath)

    # 8. Documentation coverage

    def test_docs_and_readme_reference_phase4_impact_and_pins(self):
        impact_docs = DOCS_IMPACT_PATH.read_text(encoding="utf-8")
        for token in (
            HUB_ALLOCATION_V4_COMMIT,
            PINNED_COUNTERFACTUAL_CSV_SHA256,
            PINNED_HUMANOID_GAPS_V4_CSV_SHA256,
            PINNED_SITE_SUMMARY_V4_CSV_SHA256,
            IMPACT_SHA256,
            "44.0568%",
            "69.7274%",
            "80.8126%",
            "233.88001",
            "334.875",
            "10.3125",
            "164.5",
            "1.113848",
            "373",
        ):
            self.assertIn(token, impact_docs)

        v4_docs = DOCS_V4_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-cap-inc-impact", v4_docs)
        self.assertIn(IMPACT_SHA256, v4_docs)
        self.assertIn("settlement-004-cap-inc-impact.md", v4_docs)

        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-cap-inc-impact", readme)
        self.assertIn("docs/settlement-004-cap-inc-impact.md", readme)


if __name__ == "__main__":
    unittest.main()
