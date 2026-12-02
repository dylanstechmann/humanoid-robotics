"""Tests for settlement-006 Phase 4.2 matched-payback, burst-thermal & R0 readiness audit.

Checked-in fixtures are read in place, read-only; every generated, symlinked, or
tampered output is written strictly inside a temporary directory.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import (
    SETTLEMENT_006_AUDIT_SCHEMA,
    TaskContractError,
    build_settlement_006_audit,
    canonical_json_bytes,
    check_safe_output_path,
    validate_settlement_006_audit,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_006 import (
    PINNED_CONTRACT_V6_BYTES,
    PINNED_CONTRACT_V6_SHA256,
    PINNED_CONTRIBUTION_V6_BYTES,
    PINNED_CONTRIBUTION_V6_SHA256,
    PINNED_SCENARIO_V6_BYTES,
    PINNED_SCENARIO_V6_SHA256,
)
from humanoid_robotics.settlement_006_audit import (
    ACTIVE_CAP_INC_IDS,
    DEEP_SPACE_SINK_CASES,
    EXPECTED_ACTIVE_PART_COUNT,
    HUB_PHASE3_COMMIT,
    PASSIVE_RADIATOR_EMISSIVITY,
    PASSIVE_RADIATOR_TEMP_K,
    PINNED_AUDIT_V6_BYTES,
    PINNED_AUDIT_V6_SHA256,
    PINNED_CLOSURE_TRADE_V6_CSV_BYTES,
    PINNED_CLOSURE_TRADE_V6_CSV_SHA256,
    PINNED_COUNTERFACTUAL_V6_CSV_BYTES,
    PINNED_COUNTERFACTUAL_V6_CSV_SHA256,
    PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256,
    PINNED_ENERGY_THERMAL_V6_CSV_BYTES,
    PINNED_ENERGY_THERMAL_V6_CSV_SHA256,
    PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256,
    PINNED_HUB_ALLOCATION_V6_JSON_SHA256,
    PINNED_SITE_SUMMARY_V6_CSV_BYTES,
    PINNED_SITE_SUMMARY_V6_CSV_SHA256,
    RETIRED_CAP_INC_IDS,
    STAGE_IDS,
    STEFAN_BOLTZMANN_SIGMA,
    main as audit_main,
    verify_vendored_hub_phase3_csvs,
)
from humanoid_robotics.settlement_006_contract import fmt_decimal

REPO_ROOT = Path(__file__).resolve().parent.parent

HUB_DIR = REPO_ROOT / "examples/settlement-006/hub"
SITE_SUMMARY_V6_PATH = HUB_DIR / "site-summary.csv"
COUNTERFACTUAL_V6_PATH = HUB_DIR / "counterfactual-cap-inc.csv"
ENERGY_THERMAL_V6_PATH = HUB_DIR / "energy-thermal-overlay.csv"
CLOSURE_TRADE_V6_PATH = HUB_DIR / "closure-trade-summary.csv"

AUDIT_V6_PATH = REPO_ROOT / "examples/settlement-006/matched-payback-burst-thermal-and-readiness.json"
CONTRIBUTION_V6_PATH = REPO_ROOT / "examples/settlement-006/operations-contribution.json"
SCENARIO_V6_PATH = REPO_ROOT / "examples/settlement-006/scenario.json"
CONTRACT_V6_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_006_contract.py"
EMITTER_AUDIT_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_006_audit.py"
DOCS_AUDIT_PATH = REPO_ROOT / "docs/settlement-006-audit.md"
README_PATH = REPO_ROOT / "README.md"


class Settlement006AuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _run_cli(self, *argv):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(list(argv))
        return rc, stdout.getvalue()

    def _run_audit_cli(self, *argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = audit_main(list(argv))
        return rc, stdout.getvalue(), stderr.getvalue()

    def _assert_cli_fails(self, argv, reason):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            cli_main(list(argv))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(reason, stderr.getvalue())

    # 1. Exact Hub Phase-3 vendored CSV pins & frozen Phase-2 preservation

    def test_vendored_hub_phase3_csv_pins_and_frozen_phase2_untouched(self):
        expected_csvs = (
            (SITE_SUMMARY_V6_PATH, PINNED_SITE_SUMMARY_V6_CSV_BYTES, PINNED_SITE_SUMMARY_V6_CSV_SHA256),
            (COUNTERFACTUAL_V6_PATH, PINNED_COUNTERFACTUAL_V6_CSV_BYTES, PINNED_COUNTERFACTUAL_V6_CSV_SHA256),
            (ENERGY_THERMAL_V6_PATH, PINNED_ENERGY_THERMAL_V6_CSV_BYTES, PINNED_ENERGY_THERMAL_V6_CSV_SHA256),
            (CLOSURE_TRADE_V6_PATH, PINNED_CLOSURE_TRADE_V6_CSV_BYTES, PINNED_CLOSURE_TRADE_V6_CSV_SHA256),
        )
        for path, exp_bytes, exp_sha in expected_csvs:
            self.assertTrue(path.is_file(), str(path))
            raw = path.read_bytes()
            self.assertEqual(len(raw), exp_bytes, path.name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha, path.name)

        verified = verify_vendored_hub_phase3_csvs(repo_root=REPO_ROOT, verify_pin=True)
        self.assertEqual(len(verified), 4)
        self.assertEqual(verified["site_summary_csv"]["sha256"], PINNED_SITE_SUMMARY_V6_CSV_SHA256)
        self.assertEqual(
            verified["counterfactual_cap_inc_csv"]["sha256"], PINNED_COUNTERFACTUAL_V6_CSV_SHA256
        )
        self.assertEqual(
            verified["energy_thermal_overlay_csv"]["sha256"], PINNED_ENERGY_THERMAL_V6_CSV_SHA256
        )
        self.assertEqual(
            verified["closure_trade_summary_csv"]["sha256"], PINNED_CLOSURE_TRADE_V6_CSV_SHA256
        )

        # Closure-trade CSV rows & audit provenance must reflect synced Phase-5 Hub study SHAs
        ct_text = CLOSURE_TRADE_V6_PATH.read_text(encoding="utf-8")
        self.assertIn(PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256, ct_text)
        self.assertIn(PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256, ct_text)
        audit_doc = json.loads(AUDIT_V6_PATH.read_text(encoding="utf-8"))
        hub_ref = audit_doc["source_inputs"]["hub_phase3_reference"]
        self.assertEqual(hub_ref["hub_commit"], HUB_PHASE3_COMMIT)
        self.assertEqual(hub_ref["allocation_json_sha256"], PINNED_HUB_ALLOCATION_V6_JSON_SHA256)
        self.assertEqual(
            hub_ref["deep_space_closure_json_sha256"], PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256
        )
        self.assertEqual(
            hub_ref["habitat_bus_closure_json_sha256"], PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256
        )

        # Frozen Phase-2 settlement-006 files MUST remain byte-untouched
        for path, exp_bytes, exp_sha in (
            (CONTRIBUTION_V6_PATH, PINNED_CONTRIBUTION_V6_BYTES, PINNED_CONTRIBUTION_V6_SHA256),
            (SCENARIO_V6_PATH, PINNED_SCENARIO_V6_BYTES, PINNED_SCENARIO_V6_SHA256),
            (CONTRACT_V6_PATH, PINNED_CONTRACT_V6_BYTES, PINNED_CONTRACT_V6_SHA256),
        ):
            raw = path.read_bytes()
            self.assertEqual(len(raw), exp_bytes, path.name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha, path.name)

    # 2. Byte-exact determinism, committed pin, top-level CLI & module CLI check

    def test_emit_and_check_match_committed_pin_deterministically(self):
        committed = AUDIT_V6_PATH.read_bytes()
        self.assertEqual(len(committed), PINNED_AUDIT_V6_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), PINNED_AUDIT_V6_SHA256)
        self.assertNotIn(b"\r\n", committed)
        self.assertTrue(committed.endswith(b"\n"))

        fresh_1 = build_settlement_006_audit(repo_root=REPO_ROOT, verify_pins=True)
        fresh_2 = build_settlement_006_audit(repo_root=REPO_ROOT, verify_pins=True)
        self.assertEqual(canonical_json_bytes(fresh_1), committed)
        self.assertEqual(canonical_json_bytes(fresh_2), committed)
        self.assertEqual(validate_settlement_006_audit(fresh_1), [])

        # Top-level CLI emit-settlement-006-audit
        out = self.root / "audit.json"
        rc, stdout = self._run_cli("emit-settlement-006-audit", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], SETTLEMENT_006_AUDIT_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], PINNED_AUDIT_V6_BYTES)
        self.assertEqual(receipt["sha256"], PINNED_AUDIT_V6_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-settlement-006-audit")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

        # Module CLI: check, emit, --check, and drift detection
        rc_chk, out_chk, err_chk = self._run_audit_cli("check")
        self.assertEqual(rc_chk, 0, err_chk)
        self.assertIn(PINNED_AUDIT_V6_SHA256, out_chk)
        self.assertIn("payback_7site=1.471883wk", out_chk)
        self.assertIn("payback_8site=1.57631wk", out_chk)
        self.assertIn("5.872071/7.58209/11.050543", out_chk)
        self.assertIn("parts=10", out_chk)

        mod_out = self.root / "mod-audit.json"
        rc_emit, _, err_emit = self._run_audit_cli("emit", "--out", str(mod_out))
        self.assertEqual(rc_emit, 0, err_emit)
        self.assertEqual(mod_out.read_bytes(), committed)
        rc_emit_chk, _, _ = self._run_audit_cli("emit", "--out", str(mod_out), "--check")
        self.assertEqual(rc_emit_chk, 0)

        mod_out.write_text("{}\n", encoding="utf-8")
        rc_drift, _, _ = self._run_audit_cli("emit", "--out", str(mod_out), "--check")
        self.assertEqual(rc_drift, 2)
        rc_chk_drift, _, _ = self._run_audit_cli("check", "--audit", str(mod_out))
        self.assertEqual(rc_chk_drift, 2)

    # 3. Site-matched payback reconciliation & least-displacement policy verification

    def test_site_matched_payback_and_least_displacement_invariants(self):
        doc = json.loads(AUDIT_V6_PATH.read_text(encoding="utf-8"))
        pb = doc["site_matched_payback_reconciliation"]
        scopes = pb["scopes"]

        # 7-site OCE-supported scope
        s7 = scopes["oce_supported_7_site_scope"]
        self.assertEqual(s7["site_count"], 7)
        self.assertNotIn("deep-space-ship", s7["site_ids"])
        self.assertNotIn("satellite-platform", s7["site_ids"])
        self.assertEqual(s7["one_time_fab_hours"], "301")
        self.assertEqual(s7["additive_fabrication_hours"], "161")
        self.assertEqual(s7["machining_welding_hours"], "140")
        self.assertEqual(s7["crew_hours_freed_per_week_targeted_fleet_relief"], "204.5")
        self.assertEqual(s7["crew_hours_freed_per_week_same_fleet"], "180.680007")
        self.assertEqual(s7["simulated_payback_weeks_targeted_fleet_relief"], "1.471883")
        self.assertEqual(s7["simulated_payback_weeks_same_fleet"], "1.665929")
        self.assertEqual(
            fmt_decimal(Decimal("301") / Decimal("204.5")),
            s7["simulated_payback_weeks_targeted_fleet_relief"],
        )
        self.assertEqual(
            fmt_decimal(Decimal("301") / Decimal("180.680007")),
            s7["simulated_payback_weeks_same_fleet"],
        )

        # 8-site full scope including deep-space-ship
        s8 = scopes["full_8_site_scope_including_deep_space_ship"]
        self.assertEqual(s8["site_count"], 8)
        self.assertIn("deep-space-ship", s8["site_ids"])
        self.assertNotIn("satellite-platform", s8["site_ids"])
        self.assertEqual(s8["one_time_fab_hours"], "346")
        self.assertEqual(s8["oce_7_site_fab_hours"], "301")
        self.assertEqual(s8["deep_space_ship_kit_fab_hours"], "45")
        self.assertEqual(s8["crew_hours_freed_per_week_targeted_fleet_relief"], "219.5")
        self.assertEqual(s8["crew_hours_freed_per_week_same_fleet"], "195.680007")
        self.assertEqual(s8["simulated_payback_weeks_targeted_fleet_relief"], "1.57631")
        self.assertEqual(s8["simulated_payback_weeks_same_fleet"], "1.768193")

        # Standalone deep-space-ship kit
        s1 = scopes["deep_space_ship_standalone_kit_scope"]
        self.assertEqual(s1["one_time_fab_hours"], "45")
        self.assertEqual(s1["crew_hours_freed_per_week_targeted_fleet_relief"], "15")
        self.assertEqual(s1["simulated_payback_weeks_targeted_fleet_relief"], "3")
        self.assertEqual(s1["simulated_payback_weeks_same_fleet"], "3")

        # Cross-scope mismatch explicitly reconciled
        mm = pb["cross_scope_mismatch_eliminated"]
        self.assertEqual(mm["settlement_005_mismatched_targeted_weeks"], "1.371298")
        self.assertEqual(mm["settlement_005_mismatched_same_fleet_weeks"], "1.538226")
        self.assertEqual(mm["reconciled_7_site_oce_targeted_weeks"], "1.471883")
        self.assertEqual(mm["reconciled_7_site_oce_same_fleet_weeks"], "1.665929")
        self.assertEqual(mm["targeted_understatement_corrected_weeks"], "0.100584")
        self.assertEqual(mm["same_fleet_understatement_corrected_weeks"], "0.127703")

        # Least-displacement policy verification
        ld = pb["least_displacement_policy_verification"]
        inv = ld["invariants"]
        self.assertEqual(
            inv["charging_saved_vs_legacy_standard_sequence_kwh_per_week"],
            ["65", "0", "6", "102"],
        )
        self.assertEqual(inv["fabrication_bay_invariant_hours_per_week"], "80.652354")
        self.assertTrue(inv["zero_fabrication_bay_to_humanoid_displacement"])
        self.assertEqual(inv["humanoid_invariant_targeted_and_full_hours_per_week"], "295.5")
        self.assertEqual(inv["pocket_pal_alloc_invariant_targeted_and_full_kwh_per_week"], "591")
        self.assertTrue(inv["zero_crew_loss_all_sites_and_scenarios"])
        self.assertEqual(inv["targeted_vs_full_capacity_charging_saved_kwh_per_week"], "378")
        self.assertEqual(inv["targeted_vs_full_allocated_charging_delta_kwh_per_week"], "0")

    # 4. Staggered vs simultaneous burst-thermal radiator smoothing physics

    def test_deep_space_burst_thermal_radiator_smoothing_physics(self):
        doc = json.loads(AUDIT_V6_PATH.read_text(encoding="utf-8"))
        th = doc["deep_space_burst_thermal_radiator_smoothing"]
        upm = th["unit_power_model"]

        self.assertEqual(upm["simultaneous_2_unit_burst_kw"], "4")
        self.assertEqual(upm["staggered_1_unit_burst_kw"], "2")
        self.assertEqual(upm["peak_power_reduction_kw"], "2")
        self.assertEqual(upm["peak_power_reduction_factor"], "2")
        self.assertEqual(upm["peak_power_reduction_pct"], "50")

        expected_saved_6dp = {
            "50": ("5.872071", "5.87", "11.744142", "53.926833"),
            "200": ("7.58209", "7.58", "15.164181", "69.630994"),
            "240": ("11.050543", "11.05", "22.101086", "101.483921"),
        }
        cases = th["sink_temperature_cases"]
        self.assertEqual(len(cases), 3)
        for row, (exp_cid, exp_tsink) in zip(cases, DEEP_SPACE_SINK_CASES):
            self.assertEqual(row["case_id"], exp_cid)
            ts_str = row["sink_temperature_k"]
            exp_sav, exp_2dp, exp_sim, exp_base = expected_saved_6dp[ts_str]
            self.assertEqual(row["baseline_augmented_required_area_m2"], exp_base)
            self.assertEqual(row["simultaneous_2_unit_burst_area_m2"], exp_sim)
            self.assertEqual(row["staggered_1_unit_burst_area_m2"], exp_sav)
            self.assertEqual(row["radiator_area_saved_by_staggering_m2"], exp_sav)
            self.assertEqual(row["radiator_area_saved_rounded_2dp_m2"], exp_2dp)

            # Independent Stefan-Boltzmann CODATA check
            q_flux = (
                PASSIVE_RADIATOR_EMISSIVITY
                * STEFAN_BOLTZMANN_SIGMA
                * (PASSIVE_RADIATOR_TEMP_K**4 - exp_tsink**4)
            )
            saved_exact = Decimal("2000") / q_flux
            self.assertEqual(fmt_decimal(saved_exact), exp_sav)
            self.assertEqual(
                format(saved_exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN), "f"),
                exp_2dp,
            )

        self.assertFalse(th["governance"]["physical_flight_ready"])
        self.assertFalse(th["governance"]["habitability_assessed"])
        self.assertFalse(th["governance"]["physical_operation_authorized"])
        self.assertTrue(th["governance"]["simulation_only"])

    # 5. CAP-INC-01/02/03/05 (10 parts) Stage-0 -> Stage-4 R0 readiness checklist

    def test_cap_inc_10_part_stage_0_to_4_r0_readiness_checklist(self):
        doc = json.loads(AUDIT_V6_PATH.read_text(encoding="utf-8"))
        chk = doc["cap_inc_r0_readiness_checklist"]

        self.assertEqual(chk["current_readiness"], "R0")
        self.assertEqual(chk["checked_poses"], 0)
        self.assertFalse(chk["sterile_fluid_path"])
        self.assertFalse(chk["physical_operation_authorized"])
        self.assertTrue(chk["simulation_only"])
        self.assertFalse(chk["manufacturing_release"])
        self.assertFalse(chk["fabrication_release"])
        self.assertFalse(chk["eligible_for_fabrication"])
        self.assertTrue(chk["human_review_required"])
        self.assertEqual(chk["active_increment_ids"], list(ACTIVE_CAP_INC_IDS))
        self.assertEqual(chk["retired_increment_ids"], list(RETIRED_CAP_INC_IDS))
        self.assertEqual(chk["active_increment_count"], 4)
        self.assertEqual(chk["active_part_count"], EXPECTED_ACTIVE_PART_COUNT)

        stage_defs = chk["stage_gate_definitions"]
        self.assertEqual(tuple(s["stage_id"] for s in stage_defs), STAGE_IDS)
        for st in stage_defs:
            self.assertFalse(st["gate_passed"])

        parts = chk["parts"]
        self.assertEqual(len(parts), 10)
        part_ids = [p["part_id"] for p in parts]
        self.assertEqual(
            part_ids,
            [
                "CAP01-PART-01",
                "CAP01-PART-02",
                "CAP01-PART-03",
                "CAP02-PART-01",
                "CAP02-PART-02",
                "CAP02-PART-03",
                "CAP03-PART-01",
                "CAP03-PART-02",
                "CAP05-PART-01",
                "CAP05-PART-02",
            ],
        )
        for p in parts:
            self.assertEqual(p["current_readiness"], "R0")
            self.assertEqual(p["checked_poses"], 0)
            self.assertFalse(p["sterile_fluid_path"])
            self.assertFalse(p["physical_operation_authorized"])
            self.assertTrue(p["simulation_only"])
            self.assertIsNone(p["highest_passed_stage"])
            self.assertIsNone(p["part_mass_kg"])
            self.assertEqual(tuple(s["stage_id"] for s in p["stage_gates"]), STAGE_IDS)
            for ps in p["stage_gates"]:
                self.assertFalse(ps["gate_passed"])
                self.assertTrue(ps["part_specific_blocker"].strip())

    # 6. Validator fail-closed tamper detection & tampered inputs

    def test_validator_and_builder_fail_closed_on_tampering(self):
        base = json.loads(AUDIT_V6_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_settlement_006_audit(base), [])

        # Tamper readiness to R1
        t1 = copy.deepcopy(base)
        t1["cap_inc_r0_readiness_checklist"]["parts"][0]["current_readiness"] = "R1"
        self.assertTrue(any("current_readiness" in e for e in validate_settlement_006_audit(t1)))

        # Tamper checked_poses to 1
        t2 = copy.deepcopy(base)
        t2["cap_inc_r0_readiness_checklist"]["checked_poses"] = 1
        self.assertTrue(any("checked_poses" in e for e in validate_settlement_006_audit(t2)))

        # Tamper sterile_fluid_path to True
        t3 = copy.deepcopy(base)
        t3["cap_inc_r0_readiness_checklist"]["parts"][3]["sterile_fluid_path"] = True
        self.assertTrue(any("sterile_fluid_path" in e for e in validate_settlement_006_audit(t3)))

        # Tamper a stage gate to passed
        t4 = copy.deepcopy(base)
        t4["cap_inc_r0_readiness_checklist"]["parts"][0]["stage_gates"][0]["gate_passed"] = True
        self.assertTrue(any("gate_passed" in e for e in validate_settlement_006_audit(t4)))

        # Tamper 7-site payback back to mismatched settlement-005 value
        t5 = copy.deepcopy(base)
        t5["site_matched_payback_reconciliation"]["scopes"]["oce_supported_7_site_scope"][
            "simulated_payback_weeks_targeted_fleet_relief"
        ] = "1.371298"
        self.assertTrue(any("7-site targeted payback" in e for e in validate_settlement_006_audit(t5)))

        # Tamper radiator area saved
        t6 = copy.deepcopy(base)
        t6["deep_space_burst_thermal_radiator_smoothing"]["sink_temperature_cases"][0][
            "radiator_area_saved_by_staggering_m2"
        ] = "1.0"
        self.assertTrue(
            any("radiator_area_saved_by_staggering_m2" in e for e in validate_settlement_006_audit(t6))
        )

        # Inject forbidden host workspace path
        t7 = copy.deepcopy(base)
        t7["disclaimer"] += " /" + "workspace/leak"
        self.assertTrue(any("forbidden host path" in e for e in validate_settlement_006_audit(t7)))

        # Tamper vendored counterfactual CSV (physical_operation_authorized=true) -> builder rejects
        bad_cf = self.root / "bad-cf.csv"
        bad_cf.write_text(
            COUNTERFACTUAL_V6_PATH.read_text(encoding="utf-8").replace(",false,false,BG-001", ",true,false,BG-001", 1),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(TaskContractError, "physical_operation_authorized"):
            build_settlement_006_audit(repo_root=REPO_ROOT, counterfactual_csv_path=bad_cf)

        # Tamper CSV pin check
        bad_ss = self.root / "bad-ss.csv"
        bad_ss.write_text(SITE_SUMMARY_V6_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "byte-size mismatch"):
            verify_vendored_hub_phase3_csvs(
                repo_root=REPO_ROOT, site_summary_csv_path=bad_ss, verify_pin=True
            )

    # 7. Symlink/overwrite guards, docs coverage, and zero host paths

    def test_symlink_and_overwrite_guards_on_emit_settlement_006_audit(self):
        expected_bytes = AUDIT_V6_PATH.read_bytes()
        cmd = "emit-settlement-006-audit"

        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        self._assert_cli_fails((cmd, "--out", str(dangling_link)), "symlink")
        self.assertFalse(dangling_target.exists())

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
        self.assertEqual(regular.read_bytes(), expected_bytes)

    def test_docs_markers_and_zero_host_workspace_paths(self):
        docs_text = DOCS_AUDIT_PATH.read_text(encoding="utf-8")
        for token in (
            "1.471883",
            "1.665929",
            "1.57631",
            "1.768193",
            "65 / 0 / 6 / 102",
            "80.652354",
            "295.5",
            "5.872071",
            "7.58209",
            "11.050543",
            "5.87",
            "7.58",
            "11.05",
            "CAP01-PART-01",
            "CAP05-PART-02",
            "STAGE-0",
            "STAGE-4",
            "+0.25 kW",
            HUB_PHASE3_COMMIT,
            PINNED_HUB_ALLOCATION_V6_JSON_SHA256,
            PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256,
            PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256,
            PINNED_AUDIT_V6_SHA256,
            PINNED_SITE_SUMMARY_V6_CSV_SHA256,
            PINNED_COUNTERFACTUAL_V6_CSV_SHA256,
            PINNED_ENERGY_THERMAL_V6_CSV_SHA256,
            PINNED_CLOSURE_TRADE_V6_CSV_SHA256,
            PINNED_CONTRIBUTION_V6_SHA256,
        ):
            self.assertIn(token, docs_text, token)

        readme_text = README_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-settlement-006-audit", readme_text)
        self.assertIn("docs/settlement-006-audit.md", readme_text)

        forbidden_host_prefix = "/" + "workspace/"
        for path in (
            EMITTER_AUDIT_PATH,
            AUDIT_V6_PATH,
            DOCS_AUDIT_PATH,
            README_PATH,
            SITE_SUMMARY_V6_PATH,
            COUNTERFACTUAL_V6_PATH,
            ENERGY_THERMAL_V6_PATH,
            CLOSURE_TRADE_V6_PATH,
            Path(__file__).resolve(),
        ):
            self.assertNotIn(
                forbidden_host_prefix,
                path.read_text(encoding="utf-8"),
                f"host path leaked in {path.name}",
            )


if __name__ == "__main__":
    unittest.main()
