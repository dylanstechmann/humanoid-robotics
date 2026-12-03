"""Tests for settlement-007 Phase 4.3 CAP-INC Stage-0->Stage-1 GD&T, R0 envelope & metrology spec.

Checked-in fixtures are read in place, read-only; every generated, symlinked, or
tampered output is written strictly inside a temporary directory.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import (
    STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA,
    TaskContractError,
    build_stage0_stage1_envelope_spec,
    canonical_json_bytes,
    check_safe_output_path,
    validate_stage0_stage1_envelope_spec,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_006_audit import (
    ACTIVE_CAP_INC_IDS,
    EXPECTED_ACTIVE_PART_COUNT,
    RETIRED_CAP_INC_IDS,
)
from humanoid_robotics.settlement_007 import (
    PINNED_CONTRACT_V7_BYTES,
    PINNED_CONTRACT_V7_SHA256,
    PINNED_CONTRIBUTION_V7_BYTES,
    PINNED_CONTRIBUTION_V7_SHA256,
    PINNED_SCENARIO_V7_BYTES,
    PINNED_SCENARIO_V7_SHA256,
)
from humanoid_robotics.stage0_stage1_envelope_spec import (
    EXPECTED_APPROACH_CORRIDOR_COUNT,
    EXPECTED_FEATURE_TOLERANCE_COUNT,
    EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT,
    EXPECTED_METROLOGY_TEST_COUNT,
    EXPECTED_PART_IDS,
    HUB_PHASE3_ALLOCATION_V7_REF,
    HUB_PHASE3_V7_COMMIT,
    PINNED_COUNTERFACTUAL_V7_CSV_BYTES,
    PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
    PINNED_HUB_ALLOCATION_V7_JSON_BYTES,
    PINNED_HUB_ALLOCATION_V7_JSON_SHA256,
    PINNED_SKILL_GAPS_V7_CSV_BYTES,
    PINNED_SKILL_GAPS_V7_CSV_SHA256,
    PINNED_STAGE0_STAGE1_SPEC_BYTES,
    PINNED_STAGE0_STAGE1_SPEC_SHA256,
    main as spec_main,
    verify_vendored_hub_phase3_v7_csvs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

HUB_V7_DIR = REPO_ROOT / "examples/settlement-007/hub"
COUNTERFACTUAL_V7_PATH = HUB_V7_DIR / "counterfactual-cap-inc.csv"
SKILL_GAPS_V7_PATH = HUB_V7_DIR / "humanoid-skill-gaps.csv"

SPEC_V7_PATH = REPO_ROOT / "examples/settlement-007/cap-inc-stage0-stage1-spec.json"
CONTRIBUTION_V7_PATH = REPO_ROOT / "examples/settlement-007/operations-contribution.json"
SCENARIO_V7_PATH = REPO_ROOT / "examples/settlement-007/scenario.json"
CONTRACT_V7_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_007_contract.py"
EMITTER_SPEC_PATH = REPO_ROOT / "src/humanoid_robotics/stage0_stage1_envelope_spec.py"
DOCS_SPEC_PATH = REPO_ROOT / "docs/settlement-007-stage0-stage1-spec.md"
README_PATH = REPO_ROOT / "README.md"


class Stage0Stage1EnvelopeSpecTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _run_cli(self, *argv):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(list(argv))
        return rc, stdout.getvalue()

    def _run_spec_cli(self, *argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = spec_main(list(argv))
        return rc, stdout.getvalue(), stderr.getvalue()

    def _assert_cli_fails(self, argv, reason):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            cli_main(list(argv))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(reason, stderr.getvalue())

    # 1. Hub Phase-3 SHA-256 pins & frozen Phase-2 preservation

    def test_hub_phase3_pins_and_frozen_phase2_untouched(self):
        for path, exp_bytes, exp_sha in (
            (COUNTERFACTUAL_V7_PATH, PINNED_COUNTERFACTUAL_V7_CSV_BYTES, PINNED_COUNTERFACTUAL_V7_CSV_SHA256),
            (SKILL_GAPS_V7_PATH, PINNED_SKILL_GAPS_V7_CSV_BYTES, PINNED_SKILL_GAPS_V7_CSV_SHA256),
        ):
            self.assertTrue(path.is_file(), str(path))
            raw = path.read_bytes()
            self.assertEqual(len(raw), exp_bytes, path.name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha, path.name)

        verified = verify_vendored_hub_phase3_v7_csvs(repo_root=REPO_ROOT, verify_pin=True)
        self.assertEqual(len(verified), 2)
        self.assertEqual(
            verified["counterfactual_cap_inc_csv"]["sha256"],
            PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
        )
        self.assertEqual(
            verified["humanoid_skill_gaps_csv"]["sha256"],
            PINNED_SKILL_GAPS_V7_CSV_SHA256,
        )

        # Frozen Phase-2 settlement-007 files MUST remain byte-untouched.
        for path, exp_bytes, exp_sha in (
            (CONTRIBUTION_V7_PATH, PINNED_CONTRIBUTION_V7_BYTES, PINNED_CONTRIBUTION_V7_SHA256),
            (SCENARIO_V7_PATH, PINNED_SCENARIO_V7_BYTES, PINNED_SCENARIO_V7_SHA256),
            (CONTRACT_V7_PATH, PINNED_CONTRACT_V7_BYTES, PINNED_CONTRACT_V7_SHA256),
        ):
            raw = path.read_bytes()
            self.assertEqual(len(raw), exp_bytes, path.name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha, path.name)

    # 2. Byte-exact determinism, committed pin, module CLI & top-level CLI

    def test_emit_and_check_match_committed_pin_deterministically(self):
        committed = SPEC_V7_PATH.read_bytes()
        self.assertEqual(len(committed), PINNED_STAGE0_STAGE1_SPEC_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), PINNED_STAGE0_STAGE1_SPEC_SHA256)
        self.assertNotIn(b"\r\n", committed)
        self.assertTrue(committed.endswith(b"\n"))

        fresh_1 = build_stage0_stage1_envelope_spec(repo_root=REPO_ROOT, verify_pins=True)
        fresh_2 = build_stage0_stage1_envelope_spec(repo_root=REPO_ROOT, verify_pins=True)
        self.assertEqual(canonical_json_bytes(fresh_1), committed)
        self.assertEqual(canonical_json_bytes(fresh_2), committed)
        self.assertEqual(validate_stage0_stage1_envelope_spec(fresh_1), [])

        # Top-level CLI emit-stage0-stage1-spec
        out = self.root / "spec.json"
        rc, stdout = self._run_cli("emit-stage0-stage1-spec", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], PINNED_STAGE0_STAGE1_SPEC_BYTES)
        self.assertEqual(receipt["sha256"], PINNED_STAGE0_STAGE1_SPEC_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-stage0-stage1-spec")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

        # Module CLI: check, emit, --check, and drift detection
        rc_chk, out_chk, err_chk = self._run_spec_cli("check")
        self.assertEqual(rc_chk, 0, err_chk)
        self.assertIn(PINNED_STAGE0_STAGE1_SPEC_SHA256, out_chk)
        self.assertIn("groups=4", out_chk)
        self.assertIn("parts=10", out_chk)
        self.assertIn("features=30", out_chk)
        self.assertIn("metrology_tests=20", out_chk)
        self.assertIn("readiness=R0", out_chk)
        self.assertIn("checked_poses=0", out_chk)
        self.assertIn("parts_with_null_mass=10/10", out_chk)

        mod_out = self.root / "mod-spec.json"
        rc_emit, _, err_emit = self._run_spec_cli("emit", "--out", str(mod_out))
        self.assertEqual(rc_emit, 0, err_emit)
        self.assertEqual(mod_out.read_bytes(), committed)
        rc_emit_chk, _, _ = self._run_spec_cli("emit", "--out", str(mod_out), "--check")
        self.assertEqual(rc_emit_chk, 0)

        mod_out.write_text("{}\n", encoding="utf-8")
        rc_drift, _, _ = self._run_spec_cli("emit", "--out", str(mod_out), "--check")
        self.assertEqual(rc_drift, 2)
        rc_chk_drift, _, _ = self._run_spec_cli("check", "--spec", str(mod_out))
        self.assertEqual(rc_chk_drift, 2)

    # 3. Hub Phase-3 anchor parity & least-displacement invariants

    def test_hub_phase3_allocation_anchor_and_least_displacement_parity(self):
        doc = json.loads(SPEC_V7_PATH.read_text(encoding="utf-8"))
        hub_ref = doc["source_inputs"]["hub_phase3_reference"]
        self.assertEqual(hub_ref["hub_commit"], HUB_PHASE3_V7_COMMIT)
        self.assertEqual(hub_ref["allocation_json_ref"], HUB_PHASE3_ALLOCATION_V7_REF)
        self.assertEqual(hub_ref["allocation_json_bytes"], PINNED_HUB_ALLOCATION_V7_JSON_BYTES)
        self.assertEqual(hub_ref["allocation_json_sha256"], PINNED_HUB_ALLOCATION_V7_JSON_SHA256)
        self.assertEqual(
            hub_ref["counterfactual_cap_inc_csv_sha256"],
            PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
        )
        self.assertEqual(
            hub_ref["humanoid_skill_gaps_csv_sha256"],
            PINNED_SKILL_GAPS_V7_CSV_SHA256,
        )

        anchor = doc["hub_phase3_allocation_anchor"]
        self.assertEqual(anchor["primary_tie_break_mode"], "prefer_non_humanoid_stationary_first")
        self.assertEqual(anchor["legacy_comparison_tie_break_mode"], "standard")
        inv = anchor["invariants"]
        self.assertEqual(inv["fabrication_bay_to_humanoid_displacement_hours_per_week"], "0")
        self.assertEqual(inv["fabrication_bay_invariant_hours_per_week"], "80.652354")
        self.assertEqual(inv["humanoid_allocated_targeted_and_full_hours_per_week"], "295.5")
        self.assertEqual(inv["pocket_pal_allocated_charging_targeted_and_full_kwh_per_week"], "591")
        self.assertEqual(
            inv["charging_saved_vs_legacy_standard_sequence_kwh_per_week"],
            ["65", "0", "6", "102"],
        )
        self.assertTrue(inv["zero_crew_loss_vs_legacy_standard"])
        self.assertEqual(inv["targeted_vs_full_capacity_charging_saved_kwh_per_week"], "378")
        self.assertEqual(inv["non_disjoint_gap_sum_hours_per_week"], "221.5")
        self.assertEqual(inv["unique_s2_and_below_gap_ceiling_hours_per_week"], "219.5")
        self.assertEqual(inv["multi_skill_overlap_hours_per_week"], "2")

        self.assertEqual(len(anchor["counterfactual_scenarios"]), 4)
        self.assertEqual(len(anchor["ranked_skill_gaps"]), 4)

    # 4. All 4 CAP-INC groups, 10 parts, GD&T, R0 limits, envelope & 20 metrology tests

    def test_cap_inc_4_groups_10_parts_r0_limits_and_20_metrology_tests(self):
        doc = json.loads(SPEC_V7_PATH.read_text(encoding="utf-8"))

        # Top-level honest R0 boundaries
        b = doc["boundaries"]
        self.assertEqual(b["readiness_level"], "R0")
        self.assertEqual(b["checked_poses"], 0)
        self.assertTrue(b["all_part_masses_null"])
        self.assertFalse(b["sterile_fluid_path"])
        self.assertFalse(b["physical_fabrication_authorized"])
        self.assertFalse(b["physical_operation_authorized"])
        self.assertFalse(b["clinical_or_live_tissue_authorized"])
        self.assertFalse(b["ik_solver_executed"])
        self.assertFalse(b["urdf_poses_verified"])

        # Stage-0 4 groups & 10 parts
        gdt = doc["stage0_parametric_gdt_specification"]
        self.assertEqual(gdt["active_increment_ids"], list(ACTIVE_CAP_INC_IDS))
        self.assertEqual(gdt["retired_increment_ids"], list(RETIRED_CAP_INC_IDS))
        self.assertEqual(gdt["active_increment_count"], 4)
        self.assertEqual(gdt["part_count"], EXPECTED_ACTIVE_PART_COUNT)
        self.assertEqual(gdt["total_feature_tolerances"], EXPECTED_FEATURE_TOLERANCE_COUNT)

        parts = gdt["parts"]
        self.assertEqual(len(parts), 10)
        self.assertEqual(tuple(p["part_id"] for p in parts), EXPECTED_PART_IDS)
        for p in parts:
            self.assertEqual(p["readiness_level"], "R0")
            self.assertEqual(p["checked_poses"], 0)
            self.assertIsNone(p["part_mass_kg"])
            self.assertFalse(p["sterile_fluid_path"])
            self.assertFalse(p["physical_fabrication_authorized"])
            self.assertFalse(p["physical_operation_authorized"])
            self.assertFalse(p["clinical_or_live_tissue_authorized"])
            self.assertFalse(p["stage_0_passed"])
            self.assertFalse(p["stage_1_passed"])
            self.assertEqual(p["datum_reference_frame"]["datum_precedence"], "A | B | C")
            self.assertEqual(len(p["feature_tolerances"]), 3)
            self.assertEqual(len(p["stage1_test_ids"]), 2)

        # Analytical R0 kinematic workstation envelope
        env = doc["r0_kinematic_workstation_envelope"]
        self.assertEqual(env["target_reach_box_mm"]["reach_box_volume_liters"], "46.8")
        self.assertEqual(len(env["approach_corridors"]), EXPECTED_APPROACH_CORRIDOR_COUNT)
        self.assertEqual(len(env["fixture_clearance_zones"]), EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT)
        self.assertEqual(len(env["payload_class_bounds"]["compact_r0_end_effector_target_classes"]), 4)
        lim = env["honest_r0_limits"]
        self.assertEqual(lim["readiness_level"], "R0")
        self.assertEqual(lim["checked_poses"], 0)
        self.assertTrue(lim["part_mass_kg_all_null"])
        self.assertFalse(lim["sterile_fluid_path"])
        self.assertFalse(lim["physical_fabrication_authorized"])
        self.assertFalse(lim["clinical_or_live_tissue_authorized"])

        # Stage-1 inert bench-fixture metrology test matrix (20 cases covering all 10 parts)
        mat = doc["stage1_bench_fixture_metrology_matrix"]
        self.assertEqual(mat["test_case_count"], EXPECTED_METROLOGY_TEST_COUNT)
        self.assertEqual(mat["covered_part_count"], 10)
        self.assertEqual(mat["tests_executed"], 0)
        self.assertEqual(mat["tests_passed"], 0)
        self.assertTrue(mat["all_tests_inert_only"])
        self.assertFalse(mat["sterile_fluid_path"])
        self.assertFalse(mat["physical_fabrication_authorized"])
        self.assertFalse(mat["clinical_or_live_tissue_authorized"])
        tcs = mat["test_cases"]
        self.assertEqual(len(tcs), 20)
        covered_parts = {tc["part_id"] for tc in tcs}
        self.assertEqual(covered_parts, set(EXPECTED_PART_IDS))
        for tc in tcs:
            self.assertEqual(tc["test_article_scope"], "inert_bench_coupon_only")
            self.assertFalse(tc["passed"])
            self.assertFalse(tc["sterile_or_live_tissue_involved"])
            self.assertTrue(tc["required_mass_recording"])

    # 5. Fail-closed validator tamper detection

    def test_validator_and_builder_fail_closed_on_tampering(self):
        base = json.loads(SPEC_V7_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_stage0_stage1_envelope_spec(base), [])

        # Tamper readiness_level to R1
        t1 = copy.deepcopy(base)
        t1["stage0_parametric_gdt_specification"]["parts"][0]["readiness_level"] = "R1"
        self.assertTrue(any("readiness_level" in e for e in validate_stage0_stage1_envelope_spec(t1)))

        # Tamper checked_poses to 1
        t2 = copy.deepcopy(base)
        t2["r0_kinematic_workstation_envelope"]["honest_r0_limits"]["checked_poses"] = 1
        self.assertTrue(any("checked_poses" in e for e in validate_stage0_stage1_envelope_spec(t2)))

        # Fabricate part_mass_kg on a single part
        t3 = copy.deepcopy(base)
        t3["stage0_parametric_gdt_specification"]["parts"][4]["part_mass_kg"] = "0.25"
        self.assertTrue(any("part_mass_kg" in e for e in validate_stage0_stage1_envelope_spec(t3)))

        # Flip sterile_fluid_path / physical_fabrication_authorized / clinical_or_live_tissue_authorized
        for flag in ("sterile_fluid_path", "physical_fabrication_authorized", "clinical_or_live_tissue_authorized"):
            tf = copy.deepcopy(base)
            tf["stage0_parametric_gdt_specification"]["parts"][3][flag] = True
            self.assertTrue(any(flag in e for e in validate_stage0_stage1_envelope_spec(tf)), flag)

        # Flip metrology test passed=True
        t4 = copy.deepcopy(base)
        t4["stage1_bench_fixture_metrology_matrix"]["test_cases"][0]["passed"] = True
        self.assertTrue(any("passed" in e for e in validate_stage0_stage1_envelope_spec(t4)))

        # Invert radial clearance bounds (min >= max)
        t5 = copy.deepcopy(base)
        t5["stage0_parametric_gdt_specification"]["parts"][0]["interface_and_fastener_clearances"][
            "radial_clearance_min_mm"
        ] = "0.5"
        self.assertTrue(any("radial_clearance" in e for e in validate_stage0_stage1_envelope_spec(t5)))

        # Corrupt reach box volume
        t6 = copy.deepcopy(base)
        t6["r0_kinematic_workstation_envelope"]["target_reach_box_mm"]["reach_box_volume_liters"] = "99.9"
        self.assertTrue(any("reach_box_volume_liters" in e for e in validate_stage0_stage1_envelope_spec(t6)))

        # Corrupt Hub allocation SHA-256
        t7 = copy.deepcopy(base)
        t7["source_inputs"]["hub_phase3_reference"]["allocation_json_sha256"] = "0" * 64
        self.assertTrue(any("allocation_json_sha256" in e for e in validate_stage0_stage1_envelope_spec(t7)))

        # Inject forbidden absolute host path prefixes
        for bad_prefix in ("/" + "workspace/leak", "/" + "home/" + "vscode/leak"):
            th = copy.deepcopy(base)
            th["disclaimer"] += f" {bad_prefix}"
            self.assertTrue(any("forbidden host path" in e for e in validate_stage0_stage1_envelope_spec(th)))

        # Tamper vendored counterfactual CSV (physical_operation_authorized=true) -> builder rejects
        bad_cf = self.root / "bad-cf.csv"
        bad_cf.write_text(
            COUNTERFACTUAL_V7_PATH.read_text(encoding="utf-8").replace(",false,false,BG-001", ",true,false,BG-001", 1),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(TaskContractError, "physical_operation_authorized"):
            build_stage0_stage1_envelope_spec(
                repo_root=REPO_ROOT, counterfactual_csv_path=bad_cf, verify_pins=False
            )

        # Pin mismatch on vendored skill-gaps CSV rejected
        bad_gaps = self.root / "bad-gaps.csv"
        bad_gaps.write_text(SKILL_GAPS_V7_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "byte-size mismatch"):
            verify_vendored_hub_phase3_v7_csvs(
                repo_root=REPO_ROOT, skill_gaps_csv_path=bad_gaps, verify_pin=True
            )

    # 6. Symlink/overwrite guards, docs markers, and zero host-path leaks

    def test_symlink_and_overwrite_guards_on_emit_stage0_stage1_spec(self):
        expected_bytes = SPEC_V7_PATH.read_bytes()
        cmd = "emit-stage0-stage1-spec"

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

    def test_docs_markers_and_zero_host_path_leaks(self):
        docs_text = DOCS_SPEC_PATH.read_text(encoding="utf-8")
        for token in (
            HUB_PHASE3_V7_COMMIT,
            PINNED_HUB_ALLOCATION_V7_JSON_SHA256,
            PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
            PINNED_SKILL_GAPS_V7_CSV_SHA256,
            PINNED_STAGE0_STAGE1_SPEC_SHA256,
            PINNED_CONTRIBUTION_V7_SHA256,
            "prefer_non_humanoid_stationary_first",
            "65 / 0 / 6 / 102",
            "295.5",
            "80.652354",
            "CAP01-PART-01",
            "CAP05-PART-02",
            "46.8",
            "MET-01",
            "MET-20",
            "checked_poses: 0",
            "part_mass_kg: null",
            "sterile_fluid_path: false",
            "physical_fabrication_authorized: false",
            "clinical_or_live_tissue_authorized: false",
        ):
            self.assertIn(token, docs_text, token)

        readme_text = README_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-stage0-stage1-spec", readme_text)
        self.assertIn("docs/settlement-007-stage0-stage1-spec.md", readme_text)

        forbidden_prefixes = (
            "/" + "workspace/",
            "/" + "home/" + "vscode/",
        )
        for path in (
            EMITTER_SPEC_PATH,
            SPEC_V7_PATH,
            DOCS_SPEC_PATH,
            README_PATH,
            COUNTERFACTUAL_V7_PATH,
            SKILL_GAPS_V7_PATH,
            Path(__file__).resolve(),
        ):
            text = path.read_text(encoding="utf-8")
            for forbidden in forbidden_prefixes:
                self.assertNotIn(forbidden, text, f"host path leaked in {path.name}")


if __name__ == "__main__":
    unittest.main()
