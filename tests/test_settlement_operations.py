"""Tests for settlement-003 operations-contribution/1 emitter and 14-op skill mapping.

Checked-in fixtures are read in place, read-only; every generated, symlinked, or
tampered output is written strictly inside a temporary directory.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import (
    OPERATION_SKILL_MAPPING,
    TaskContractError,
    build_settlement_operations_contribution,
    canonical_json_bytes,
    check_safe_output_path,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_003 import (
    CREWED_ACTIVE_SITES,
    EXPLICIT_NON_CLAIMED_SKILLS,
    FABRICATION_BAY_SITES,
    MICROGRAVITY_SITES,
    PINNED_SCENARIO_V3_BYTES,
    PINNED_SCENARIO_V3_SHA256,
    PINNED_VALIDATOR_BYTES,
    PINNED_VALIDATOR_SHA256,
    SETTLEMENT_002_SITES,
)
from humanoid_robotics.settlement_operations import (
    CONTRIBUTION_SCHEMA,
    fmt_decimal,
    load_scenario,
    validate_contribution,
    validate_scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SCENARIO_V3_PATH = REPO_ROOT / "examples/settlement-003/scenario.json"
CONTRIBUTION_V3_PATH = REPO_ROOT / "examples/settlement-003/operations-contribution.json"
VENDORED_VALIDATOR_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_operations.py"
DOCS_V3_PATH = REPO_ROOT / "docs/settlement-003.md"

REGISTRY_PATH = REPO_ROOT / "examples/robot-operations-registry.json"
PROFILE_PATH = REPO_ROOT / "robots/pocket-pal/profile.json"
CONTRIBUTION_V2_PATH = REPO_ROOT / "examples/settlement-002/contribution.json"
SPARES_LEDGER_PATH = REPO_ROOT / "examples/settlement-002/spares-requests.json"

CONTRIBUTION_V3_BYTES = 14485
CONTRIBUTION_V3_SHA256 = (
    "6fa4d5221a02deea49f2bac3296798a40f910b4d008e919510c3b81d57607be3"
)

# Pinned settlement-001 and settlement-002 digests that MUST remain untouched.
UNTOUCHED_PRIOR_PINS = {
    "examples/settlement-001/scenario.json": "7f0afd3e4553a3ba2560fba8256aba6ba68c4c8fb0c75b495e51cb2317f73e00",
    "examples/settlement-001/contribution.json": "1cc00f5c613f776061736ba26a16925565142b673b617b6878c73fb8436d3e61",
    "examples/settlement-001/robot-labor-requests.json": "c7d7bea1d9a62c002bed7f52b319af477932fe07274bb92bfbe2ede2db9835d6",
    "examples/settlement-001/robot-labor-allocation.json": "fc81dd06e2704d5d4599faa3a7f3128bd2625b52933544f56dc1ae8f944dc23f",
    "examples/settlement-002/scenario.json": "6ea84242c01b3dfdb44ce62723e6de99651c0ccab531f7f120cfd0ea1b35e9ea",
    "examples/settlement-002/contribution.json": "692db7ffabc3f8b3ebd01fa485d72b997a527f3aabf3c48f103105d66e888d45",
    "examples/settlement-002/spares-requests.json": "3ad39720c0bb1ca0698c0b534fb013a7a119c02260619343d765fcd631e23a29",
}


class SettlementOperationsTests(unittest.TestCase):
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

    # Vendored contract & committed artifact byte/SHA-256 pins

    def test_vendored_scenario_v3_and_validator_match_hub_pins(self):
        scen_raw = SCENARIO_V3_PATH.read_bytes()
        self.assertEqual(len(scen_raw), PINNED_SCENARIO_V3_BYTES)
        self.assertEqual(hashlib.sha256(scen_raw).hexdigest(), PINNED_SCENARIO_V3_SHA256)

        scen_obj, scen_sha = load_scenario(SCENARIO_V3_PATH)
        self.assertEqual(scen_sha, PINNED_SCENARIO_V3_SHA256)
        self.assertEqual(validate_scenario(scen_obj), [])
        self.assertEqual(len(scen_obj["sites"]), 9)
        self.assertEqual(len(scen_obj["skills"]), 22)

        val_raw = VENDORED_VALIDATOR_PATH.read_bytes()
        self.assertEqual(len(val_raw), PINNED_VALIDATOR_BYTES)
        self.assertEqual(hashlib.sha256(val_raw).hexdigest(), PINNED_VALIDATOR_SHA256)

    def test_committed_operations_contribution_matches_reemit_and_sha256_pin(self):
        committed = CONTRIBUTION_V3_PATH.read_bytes()
        self.assertEqual(len(committed), CONTRIBUTION_V3_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), CONTRIBUTION_V3_SHA256)

        fresh_obj = build_settlement_operations_contribution(repo_root=REPO_ROOT)
        self.assertEqual(canonical_json_bytes(fresh_obj), committed)

        out = self.root / "fresh-operations-contribution.json"
        rc, stdout = self._run_cli("emit-settlement-003", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], CONTRIBUTION_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], CONTRIBUTION_V3_BYTES)
        self.assertEqual(receipt["sha256"], CONTRIBUTION_V3_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-settlement-003")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    def test_validate_contribution_passes_with_repo_root_source_ref_checks(self):
        scenario, scenario_sha = load_scenario(SCENARIO_V3_PATH)
        contrib = json.loads(CONTRIBUTION_V3_PATH.read_text(encoding="utf-8"))
        errors = validate_contribution(contrib, scenario, scenario_sha, repo_root=REPO_ROOT)
        self.assertEqual(errors, [])

    # Exact 7x derivation from settlement-002 and one-capability-per-site invariant

    def test_capabilities_derive_exact_7x_hours_from_settlement_002_without_double_counting(self):
        scenario, _ = load_scenario(SCENARIO_V3_PATH)
        expected_sites = [s["site_id"] for s in scenario["sites"]]
        contrib = json.loads(CONTRIBUTION_V3_PATH.read_text(encoding="utf-8"))
        contrib_v2 = json.loads(CONTRIBUTION_V2_PATH.read_text(encoding="utf-8"))

        # Build ground-truth robot_hours_per_day map directly from settlement-002 contribution.
        s2_robot_day = {}
        for sp in contrib_v2["site_profiles"]:
            matches = [
                r
                for r in sp["resources"]
                if r["resource"] == "robot_hours_per_day" and r["direction"] == "supply"
            ]
            self.assertEqual(len(matches), 1, sp["site_id"])
            s2_robot_day[sp["site_id"]] = Decimal(str(matches[0]["value"]))

        caps = contrib["capabilities"]
        self.assertEqual(len(caps), 9)

        seen_sites = set()
        by_site = {}
        for cap in caps:
            self.assertEqual(cap["performer_class"], "humanoid")
            self.assertEqual(cap["readiness"], "R0")
            self.assertEqual(cap["max_safety_class"], "S2_human_in_loop")
            self.assertEqual(len(cap["site_ids"]), 1)
            sid = cap["site_ids"][0]
            self.assertNotIn(sid, seen_sites, f"double-counted capability for site {sid}")
            seen_sites.add(sid)
            by_site[sid] = cap
            self.assertEqual(cap["capability_id"], f"humanoid-robotics:humanoid-{sid}")

        self.assertEqual(seen_sites, set(expected_sites))

        for sid in SETTLEMENT_002_SITES:
            cap = by_site[sid]
            expected_weekly = fmt_decimal(s2_robot_day[sid] * Decimal(7))
            self.assertEqual(cap["hours_per_week"], expected_weekly, sid)
            self.assertEqual(cap["status"], "derived", sid)
            self.assertEqual(cap["source_ref"], "examples/settlement-002/contribution.json", sid)

        fl_cap = by_site["earth-surface-rural-florida"]
        self.assertEqual(fl_cap["hours_per_week"], "28")
        self.assertEqual(fl_cap["status"], "declared_assumption")
        self.assertEqual(fl_cap["source_ref"], "examples/robot-operations-registry.json")

        ship_cap = by_site["deep-space-ship"]
        self.assertEqual(ship_cap["hours_per_week"], "0")
        self.assertEqual(ship_cap["status"], "declared_assumption")
        self.assertEqual(ship_cap["source_ref"], "examples/multisite-rehearsal-matrix.json")

    # 14-operation honest skill mapping in code and docs + real Phase 3/4 skill gaps

    def test_all_14_registry_operations_are_mapped_in_code_and_documented(self):
        scenario, _ = load_scenario(SCENARIO_V3_PATH)
        all_22_skills = {s["skill_id"] for s in scenario["skills"]}
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        docs_text = DOCS_V3_PATH.read_text(encoding="utf-8")

        ops = registry["operations"]
        self.assertEqual(len(ops), 14)
        registry_ids = {op["operation_id"] for op in ops}
        self.assertEqual(set(OPERATION_SKILL_MAPPING.keys()), registry_ids)

        mapped_union = set()
        for op in ops:
            op_id = op["operation_id"]
            mapping = OPERATION_SKILL_MAPPING[op_id]
            self.assertEqual(op["domain"], mapping["domain"], op_id)
            self.assertEqual(op["platform_id"], mapping["platform_id"], op_id)
            self.assertIn(op_id, docs_text, f"{op_id} missing from docs/settlement-003.md")
            mapped_union.update(mapping["base_skills"])
            mapped_union.update(mapping["microgravity_skills"])

        self.assertEqual(
            mapped_union,
            {
                "eva_microgravity_servicing",
                "fine_manipulation_bench",
                "machine_maintenance",
                "manipulation_general",
                "material_transport",
            },
        )
        non_claimed = set(EXPLICIT_NON_CLAIMED_SKILLS)
        self.assertEqual(mapped_union & non_claimed, set())
        self.assertEqual(mapped_union | non_claimed, all_22_skills)

        # Verify no capability overclaims wet-lab, diagnostics, or live-crop skills.
        contrib = json.loads(CONTRIBUTION_V3_PATH.read_text(encoding="utf-8"))
        forbidden_overclaims = {
            "liquid_handling",
            "sterile_technique",
            "instrument_operation",
            "planting_harvesting",
            "irrigation_maintenance",
            "crop_scouting",
            "additive_fabrication",
            "machining_welding",
        }
        for cap in contrib["capabilities"]:
            sid = cap["site_ids"][0]
            cap_skills = set(cap["skills"])
            self.assertEqual(cap_skills & forbidden_overclaims, set(), sid)
            if sid in MICROGRAVITY_SITES:
                self.assertIn("eva_microgravity_servicing", cap_skills, sid)
            else:
                self.assertNotIn("eva_microgravity_servicing", cap_skills, sid)
            if sid == "satellite-platform":
                self.assertNotIn("fine_manipulation_bench", cap_skills)
            else:
                self.assertIn("fine_manipulation_bench", cap_skills, sid)

    # Tasks, spares derivation, longevity boundary, and simulation-only gates

    def test_tasks_spares_derivation_and_simulation_only_gates(self):
        contrib = json.loads(CONTRIBUTION_V3_PATH.read_text(encoding="utf-8"))
        spares = json.loads(SPARES_LEDGER_PATH.read_text(encoding="utf-8"))
        spares_by_site = {
            row["site_id"]: Decimal(str(row["fabrication_bay_hours_per_week"]))
            for row in spares["cross_site_summary"]["by_site"]
        }

        tasks = contrib["tasks"]
        self.assertEqual(len(tasks), 8)
        by_tid = {t["task_id"]: t for t in tasks}

        for task in tasks:
            self.assertTrue(task["task_id"].startswith("humanoid-robotics:"))
            self.assertEqual(task["zone_id"], "robotics-bay")
            self.assertEqual(task["longevity_hallmarks"], [])
            self.assertNotIn("deep-space-ship", task["site_ids"])

        maint = by_tid["humanoid-robotics:actuator-seal-maintenance"]
        self.assertEqual(maint["required_skills"], ["machine_maintenance"])
        self.assertEqual(maint["safety_class"], "S2_human_in_loop")
        self.assertEqual(maint["site_ids"], sorted(CREWED_ACTIVE_SITES))
        self.assertEqual(maint["hours_per_week"], "3")

        sat_maint = by_tid["humanoid-robotics:satellite-actuator-seal-inspection"]
        self.assertEqual(sat_maint["required_skills"], ["machine_maintenance"])
        self.assertEqual(sat_maint["safety_class"], "S2_human_in_loop")
        self.assertEqual(sat_maint["site_ids"], ["satellite-platform"])
        self.assertEqual(sat_maint["hours_per_week"], "1")

        for sid in FABRICATION_BAY_SITES:
            tid = f"humanoid-robotics:wear-part-spares-fabrication-{sid}"
            self.assertIn(tid, by_tid)
            t = by_tid[tid]
            self.assertEqual(t["site_ids"], [sid])
            self.assertEqual(t["required_skills"], ["additive_fabrication"])
            self.assertEqual(t["safety_class"], "S1_supervised_low_risk")
            self.assertEqual(t["status"], "derived")
            self.assertEqual(t["hours_per_week"], fmt_decimal(spares_by_site[sid]))
            self.assertEqual(t["source_ref"], "examples/settlement-002/spares-requests.json")

        # Longevity boundary and simulation-only gates
        self.assertEqual(contrib["longevity_links"], [])
        self.assertTrue(contrib["longevity_note"].strip())
        self.assertIn("inert", contrib["longevity_note"].lower())

        gates_blob = "\n".join(contrib["gates"])
        for marker in (
            "BG-001..015",
            "digital_concept",
            "R0",
            "simulation_only=true",
            "physical_operation_authorized=false",
            "human_review_required=true",
            "manufacturing_release=false",
            "deep-space-ship",
        ):
            self.assertIn(marker, gates_blob)
            self.assertIn(marker, contrib["disclaimer"])

    # Safe --out symlink and overwrite guards

    def test_symlink_and_overwrite_guards_on_emit_settlement_003(self):
        # 1. Dangling symlink refused without creating target
        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        self._assert_cli_fails(("emit-settlement-003", "--out", str(dangling_link)), "symlink")
        self.assertTrue(dangling_link.is_symlink())
        self.assertFalse(dangling_target.exists())

        # 2. Existing symlink refused even with --force
        real_target = self.root / "real-target.json"
        real_target.write_text("keep-me", encoding="utf-8")
        existing_link = self.root / "existing-link.json"
        existing_link.symlink_to(real_target)
        self._assert_cli_fails(
            ("emit-settlement-003", "--out", str(existing_link), "--force"), "symlink"
        )
        self.assertEqual(real_target.read_text(encoding="utf-8"), "keep-me")

        # 3. Symlinked parent directory refused even with --force
        real_dir = self.root / "real-dir"
        real_dir.mkdir()
        link_dir = self.root / "link-dir"
        link_dir.symlink_to(real_dir)
        nested = link_dir / "nested.json"
        with self.assertRaisesRegex(TaskContractError, "symlink parent"):
            check_safe_output_path(nested, force=True)
        self._assert_cli_fails(
            ("emit-settlement-003", "--out", str(nested), "--force"), "symlink parent"
        )
        self.assertFalse((real_dir / "nested.json").exists())

        # 4. Directory path refused
        dir_path = self.root / "out-dir"
        dir_path.mkdir()
        self._assert_cli_fails(("emit-settlement-003", "--out", str(dir_path)), "is a directory")

        # 5. Existing file refused without --force, overwritten with --force
        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails(
            ("emit-settlement-003", "--out", str(regular)), "refusing to overwrite"
        )
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli("emit-settlement-003", "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), CONTRIBUTION_V3_PATH.read_bytes())

    # Strict JSON & fail-closed boundary tampering tests

    def test_strict_json_and_tampered_inputs_fail_closed(self):
        # Duplicate JSON key rejected
        dup_scen = self.root / "dup-scenario.json"
        dup_scen.write_text('{"schema": "settlement-operations-scenario/1", "schema": "dup"}', encoding="utf-8")
        self._assert_cli_fails(
            ("emit-settlement-003", "--scenario", str(dup_scen)),
            "duplicate JSON object key",
        )

        # NaN constant rejected
        nan_scen = self.root / "nan-scenario.json"
        nan_scen.write_text('{"schema": "settlement-operations-scenario/1", "x": NaN}', encoding="utf-8")
        self._assert_cli_fails(
            ("emit-settlement-003", "--scenario", str(nan_scen)),
            "non-finite JSON constant",
        )

        # Tampered registry physical_operation_authorized=True rejected
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg["operations"][0]["physical_operation_authorized"] = True
        bad_reg = self.root / "bad-registry.json"
        bad_reg.write_text(json.dumps(reg), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "forbidden true flags"):
            build_settlement_operations_contribution(repo_root=REPO_ROOT, registry_path=bad_reg)

        # Missing operation in registry rejected
        reg_missing = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg_missing["operations"] = reg_missing["operations"][1:]
        missing_reg = self.root / "missing-op-registry.json"
        missing_reg.write_text(json.dumps(reg_missing), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "missing mapped operations"):
            build_settlement_operations_contribution(repo_root=REPO_ROOT, registry_path=missing_reg)

        # Tampered Pocket Pal stage != digital_concept rejected
        prof = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        prof["stage"] = "hardware_prototype"
        bad_prof = self.root / "bad-profile.json"
        bad_prof.write_text(json.dumps(prof), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "digital_concept"):
            build_settlement_operations_contribution(repo_root=REPO_ROOT, profile_path=bad_prof)

        # Tampered spares fabrication_release=True rejected
        spares = json.loads(SPARES_LEDGER_PATH.read_text(encoding="utf-8"))
        spares["boundaries"]["fabrication_release"] = True
        bad_spares = self.root / "bad-spares.json"
        bad_spares.write_text(json.dumps(spares), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "fabrication_release"):
            build_settlement_operations_contribution(
                repo_root=REPO_ROOT, spares_requests_path=bad_spares
            )

    # Prior settlement-001 and settlement-002 pins untouched

    def test_settlement_001_and_002_artifacts_remain_untouched(self):
        for relpath, expected_sha in UNTOUCHED_PRIOR_PINS.items():
            path = REPO_ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, relpath)


if __name__ == "__main__":
    unittest.main()
