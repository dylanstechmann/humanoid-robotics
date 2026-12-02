"""Tests for Phase 4 settlement-003 humanoid capability gap roadmap (`emit-capability-roadmap`).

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
    CAPABILITY_INCREMENT_SPECS,
    ROADMAP_SCHEMA,
    TaskContractError,
    build_capability_roadmap,
    canonical_json_bytes,
    check_safe_output_path,
    validate_capability_roadmap,
)
from humanoid_robotics.capability_roadmap import (
    HUB_ALLOCATION_COMMIT,
    PHASE_3_UNIQUE_S2_AND_BELOW_HOURS_PER_WEEK,
    PINNED_HUMANOID_GAPS_CSV_BYTES,
    PINNED_HUMANOID_GAPS_CSV_SHA256,
    PINNED_OPERATIONS_CONTRIBUTION_BYTES,
    PINNED_OPERATIONS_CONTRIBUTION_SHA256,
    PINNED_SITE_SUMMARY_CSV_BYTES,
    PINNED_SITE_SUMMARY_CSV_SHA256,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_003 import (
    PINNED_SCENARIO_V3_BYTES,
    PINNED_SCENARIO_V3_SHA256,
)
from humanoid_robotics.settlement_operations import canonical_json, fmt_decimal

REPO_ROOT = Path(__file__).resolve().parent.parent

GAPS_CSV_PATH = REPO_ROOT / "examples/settlement-003/allocation/humanoid-gaps.csv"
SITE_SUMMARY_CSV_PATH = REPO_ROOT / "examples/settlement-003/allocation/site-summary.csv"
ROADMAP_PATH = REPO_ROOT / "examples/settlement-003/capability-roadmap.json"
SCENARIO_V3_PATH = REPO_ROOT / "examples/settlement-003/scenario.json"
CONTRIBUTION_V3_PATH = REPO_ROOT / "examples/settlement-003/operations-contribution.json"
SPARES_LEDGER_PATH = REPO_ROOT / "examples/settlement-002/spares-requests.json"
PROFILE_PATH = REPO_ROOT / "robots/pocket-pal/profile.json"
DOCS_ROADMAP_PATH = REPO_ROOT / "docs/settlement-003-capability-roadmap.md"

ROADMAP_BYTES = 51697
ROADMAP_SHA256 = "ab1434ba09064fe0dbc0df20cedf1034f9dba9afd232d2c0e269aa2d592ebae4"

FROZEN_ARTIFACTS = {
    "examples/settlement-001/scenario.json": "7f0afd3e4553a3ba2560fba8256aba6ba68c4c8fb0c75b495e51cb2317f73e00",
    "examples/settlement-001/contribution.json": "1cc00f5c613f776061736ba26a16925565142b673b617b6878c73fb8436d3e61",
    "examples/settlement-001/robot-labor-requests.json": "c7d7bea1d9a62c002bed7f52b319af477932fe07274bb92bfbe2ede2db9835d6",
    "examples/settlement-001/robot-labor-allocation.json": "fc81dd06e2704d5d4599faa3a7f3128bd2625b52933544f56dc1ae8f944dc23f",
    "examples/settlement-002/scenario.json": "6ea84242c01b3dfdb44ce62723e6de99651c0ccab531f7f120cfd0ea1b35e9ea",
    "examples/settlement-002/contribution.json": "692db7ffabc3f8b3ebd01fa485d72b997a527f3aabf3c48f103105d66e888d45",
    "examples/settlement-002/spares-requests.json": "3ad39720c0bb1ca0698c0b534fb013a7a119c02260619343d765fcd631e23a29",
    "examples/settlement-003/scenario.json": PINNED_SCENARIO_V3_SHA256,
    "examples/settlement-003/operations-contribution.json": PINNED_OPERATIONS_CONTRIBUTION_SHA256,
}


class Settlement003CapabilityRoadmapTests(unittest.TestCase):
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
        gaps_raw = GAPS_CSV_PATH.read_bytes()
        self.assertEqual(len(gaps_raw), PINNED_HUMANOID_GAPS_CSV_BYTES)
        self.assertEqual(hashlib.sha256(gaps_raw).hexdigest(), PINNED_HUMANOID_GAPS_CSV_SHA256)

        summary_raw = SITE_SUMMARY_CSV_PATH.read_bytes()
        self.assertEqual(len(summary_raw), PINNED_SITE_SUMMARY_CSV_BYTES)
        self.assertEqual(hashlib.sha256(summary_raw).hexdigest(), PINNED_SITE_SUMMARY_CSV_SHA256)

        roadmap = json.loads(ROADMAP_PATH.read_text(encoding="utf-8"))
        inputs = roadmap["source_inputs"]
        self.assertEqual(inputs["hub_repo"], "habitat-resource-sandbox")
        self.assertEqual(inputs["hub_allocation_commit"], HUB_ALLOCATION_COMMIT)
        self.assertEqual(inputs["humanoid_gaps_csv"]["bytes"], PINNED_HUMANOID_GAPS_CSV_BYTES)
        self.assertEqual(inputs["humanoid_gaps_csv"]["sha256"], PINNED_HUMANOID_GAPS_CSV_SHA256)
        self.assertEqual(inputs["site_summary_csv"]["bytes"], PINNED_SITE_SUMMARY_CSV_BYTES)
        self.assertEqual(inputs["site_summary_csv"]["sha256"], PINNED_SITE_SUMMARY_CSV_SHA256)
        self.assertEqual(inputs["scenario_json"]["bytes"], PINNED_SCENARIO_V3_BYTES)
        self.assertEqual(inputs["scenario_json"]["sha256"], PINNED_SCENARIO_V3_SHA256)
        self.assertEqual(
            inputs["operations_contribution_json"]["bytes"], PINNED_OPERATIONS_CONTRIBUTION_BYTES
        )
        self.assertEqual(
            inputs["operations_contribution_json"]["sha256"], PINNED_OPERATIONS_CONTRIBUTION_SHA256
        )

    # 2. Re-emit byte-equality + SHA-256 pin (Python API, --out, stdout)

    def test_reemit_capability_roadmap_matches_committed_bytes_and_sha256(self):
        committed = ROADMAP_PATH.read_bytes()
        self.assertEqual(len(committed), ROADMAP_BYTES)
        self.assertEqual(hashlib.sha256(committed).hexdigest(), ROADMAP_SHA256)

        fresh = build_capability_roadmap(repo_root=REPO_ROOT)
        self.assertEqual(validate_capability_roadmap(fresh), [])
        self.assertEqual(canonical_json(fresh).encode("utf-8"), committed)
        self.assertEqual(canonical_json_bytes(fresh), committed)

        out = self.root / "fresh-capability-roadmap.json"
        rc, stdout = self._run_cli("emit-capability-roadmap", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], ROADMAP_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], ROADMAP_BYTES)
        self.assertEqual(receipt["sha256"], ROADMAP_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-capability-roadmap")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    # 3. Exact rank order, exact crew hours, and multi-skill overlap reconciliation

    def test_exact_rank_order_crew_hours_and_multi_skill_overlap_match_csv(self):
        roadmap = json.loads(ROADMAP_PATH.read_text(encoding="utf-8"))
        increments = roadmap["capability_increments"]

        with GAPS_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))

        self.assertEqual(len(csv_rows), 6)
        self.assertEqual(len(increments), 6)

        for idx, (csv_row, inc) in enumerate(zip(csv_rows, increments), start=1):
            self.assertEqual(inc["rank"], int(csv_row["rank"]))
            self.assertEqual(inc["rank"], idx)
            self.assertEqual(inc["increment_id"], f"CAP-INC-0{idx}")
            self.assertEqual(inc["target_skills"], [csv_row["skill_id"]])
            self.assertEqual(
                inc["crew_hours_freed_per_week"],
                csv_row["crew_and_unallocated_hours_per_week"],
            )
            self.assertEqual(inc["site_count"], int(csv_row["site_count"]))
            self.assertEqual(inc["sites"], csv_row["sites"].split(";"))
            self.assertEqual(inc["task_count"], int(csv_row["task_count"]))
            self.assertEqual(inc["task_ids"], csv_row["task_ids"].split(";"))
            self.assertEqual(
                inc["longevity_linked_task_count"], int(csv_row["longevity_linked_task_count"])
            )
            expected_longevity = (
                csv_row["longevity_linked_task_ids"].split(";")
                if csv_row["longevity_linked_task_ids"].strip()
                else []
            )
            self.assertEqual(inc["longevity_linked_task_ids"], expected_longevity)
            self.assertTrue(inc["multi_skill_overlap_note"].strip())

        # Exact multi-skill overlap & 330.1875 ceiling check
        summary = roadmap["portfolio_gap_summary"]
        self.assertEqual(summary["non_disjoint_skill_row_sum_hours_per_week"], "375.1875")
        self.assertEqual(summary["multi_skill_overlap_hours_per_week"], "45")
        self.assertEqual(
            Decimal(summary["unique_s2_and_below_crew_hours_ceiling_per_week"]),
            PHASE_3_UNIQUE_S2_AND_BELOW_HOURS_PER_WEEK,
        )
        self.assertEqual(summary["s3_crew_judgement_only_excluded_hours_per_week"], "117.5")
        self.assertEqual(summary["total_crew_hours_across_sites_per_week"], "447.6875")
        self.assertEqual(
            [inc["cumulative_unique_crew_hours_freed_in_rank_order"] for inc in increments],
            ["128.1875", "188.1875", "246.1875", "281.1875", "309.1875", "330.1875"],
        )

        # Rank 4 (CAP-INC-04) is honestly a software/governance boundary with 0 fab hours
        inc4 = increments[3]
        self.assertEqual(inc4["target_skills"], ["data_review_evidence"])
        self.assertEqual(inc4["total_fabrication_bay_hours"], "0")
        self.assertEqual(inc4["fabrication_bay_hours_per_site"], "0")
        self.assertEqual(len(inc4["required_fabricated_parts"]), 1)
        self.assertEqual(inc4["required_fabricated_parts"][0]["process"], "software_only")
        self.assertEqual(inc4["required_fabricated_parts"][0]["units_per_site"], 0)

        # Rank 6 (CAP-INC-06) explicitly documents bio-containment barrier & sterile_fluid_path=false
        inc6 = increments[5]
        self.assertEqual(inc6["target_skills"], ["sterile_technique"])
        self.assertIs(inc6["sterile_fluid_path"], False)
        self.assertEqual(inc6["standalone_crew_hours_freed_per_week"], "0")
        self.assertIn("sterile_fluid_path=false", " ".join(inc6["governance_and_safety_notes"]))

    # 4. Conservation of total_fabrication_bay_hours and OCE fab-bay coupling

    def test_conservation_of_fabrication_bay_hours_and_oce_coupling(self):
        roadmap = json.loads(ROADMAP_PATH.read_text(encoding="utf-8"))
        increments = roadmap["capability_increments"]
        coupling = roadmap["fab_bay_coupling_summary"]

        total_across_increments = Decimal("0")
        by_process = {
            "additive_fabrication": Decimal("0"),
            "machining_welding": Decimal("0"),
            "software_only": Decimal("0"),
        }
        by_slot: dict[str, Decimal] = {}
        expected_by_site: dict[str, Decimal] = {}

        for inc in increments:
            site_count = Decimal(inc["site_count"])
            inc_per_site = Decimal("0")
            inc_across = Decimal("0")
            for part in inc["required_fabricated_parts"]:
                per_unit = Decimal(part["fabrication_bay_hours_per_unit"])
                units = Decimal(part["units_per_site"])
                per_site = per_unit * units
                across = per_site * site_count
                self.assertEqual(Decimal(part["fabrication_bay_hours_per_site"]), per_site)
                self.assertEqual(Decimal(part["total_fabrication_bay_hours_across_sites"]), across)
                self.assertIsNone(part["part_mass_kg"])
                self.assertEqual(part["part_mass_status"], "not_assessed")
                inc_per_site += per_site
                inc_across += across
                by_process[part["process"]] += across
                slot = part["oce_fab_schedule_slot_category"]
                by_slot[slot] = by_slot.get(slot, Decimal("0")) + across
            self.assertEqual(Decimal(inc["fabrication_bay_hours_per_site"]), inc_per_site)
            self.assertEqual(Decimal(inc["total_fabrication_bay_hours"]), inc_across)
            total_across_increments += inc_across
            for sid in inc["sites"]:
                expected_by_site[sid] = expected_by_site.get(sid, Decimal("0")) + inc_per_site

        totals = coupling["totals"]
        self.assertEqual(total_across_increments, Decimal("373"))
        self.assertEqual(
            Decimal(totals["total_roadmap_fabrication_bay_hours_across_sites"]),
            total_across_increments,
        )
        for proc, expected in by_process.items():
            self.assertEqual(Decimal(totals["by_process_hours_across_sites"][proc]), expected)
        for slot, expected in by_slot.items():
            self.assertEqual(
                Decimal(totals["by_oce_slot_category_hours_across_sites"][slot]), expected
            )
        self.assertIsNone(coupling["consumable_mass_kg"])
        self.assertEqual(coupling["consumable_mass_status"], "not_assessed")

        # Verify OCE weekly schedule reference constants
        oce_ref = coupling["oce_weekly_schedule_reference"]
        self.assertEqual(oce_ref["earth_terrestrial_hours_per_week"], "35")
        self.assertEqual(oce_ref["moon_subsurface_hours_per_week"], "42")
        self.assertEqual(oce_ref["mars_subsurface_hours_per_week"], "40.25")
        self.assertEqual(oce_ref["compact_indoor_hours_per_week"], "29.75")
        self.assertEqual(oce_ref["bay_fab_01_weekly_hours_per_active_site"], "17.5")
        self.assertEqual(oce_ref["wo_rob_001_robotics_bay_weekly_hours_per_active_site"], "5.25")

        # Cross-check by_site against site-summary.csv and spares-requests.json
        with SITE_SUMMARY_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            site_csv = {r["site_id"]: r for r in csv.DictReader(handle)}
        spares = json.loads(SPARES_LEDGER_PATH.read_text(encoding="utf-8"))
        spares_by_site = {
            r["site_id"]: Decimal(str(r["fabrication_bay_hours_per_week"]))
            for r in spares["cross_site_summary"]["by_site"]
        }

        site_build_sum = Decimal("0")
        self.assertEqual(len(coupling["by_site"]), 9)
        for site_row in coupling["by_site"]:
            sid = site_row["site_id"]
            build_h = Decimal(site_row["roadmap_one_time_fabrication_bay_hours"])
            self.assertEqual(build_h, expected_by_site.get(sid, Decimal("0")), sid)
            site_build_sum += build_h
            self.assertEqual(
                site_row["phase3_allocated_fabrication_bay_hours_per_week"],
                site_csv[sid]["fabrication_bay_hours"],
                sid,
            )
            self.assertEqual(
                site_row["settlement_002_crosscheck_status"],
                site_csv[sid]["settlement_002_crosscheck_status"],
                sid,
            )
            weekly_cap = Decimal(site_row["oce_fabrication_bay_weekly_capacity_hours"])
            phase3_fab = Decimal(site_row["phase3_allocated_fabrication_bay_hours_per_week"])
            self.assertEqual(
                Decimal(site_row["remaining_weekly_fab_bay_headroom_hours"]),
                weekly_cap - phase3_fab,
                sid,
            )
            if sid in spares_by_site and sid != "satellite-platform":
                self.assertEqual(
                    site_row["humanoid_recurring_spares_hours_per_week"],
                    fmt_decimal(spares_by_site[sid]),
                    sid,
                )
            if sid == "satellite-platform":
                self.assertEqual(site_row["humanoid_recurring_spares_hours_per_week"], "0")
                self.assertEqual(
                    site_row["cargo_resupplied_spares_hours_per_week"],
                    fmt_decimal(spares_by_site["satellite-platform"]),
                )
                self.assertIsNone(site_row["weeks_to_fabricate_at_full_site_headroom"])
            if sid == "deep-space-ship":
                self.assertEqual(site_row["roadmap_one_time_fabrication_bay_hours"], "0")
                self.assertIsNone(site_row["weeks_to_fabricate_at_full_site_headroom"])

        self.assertEqual(site_build_sum, total_across_increments)

    # 5. Governance flags across boundaries and all 6 increments

    def test_all_governance_flags_and_r0_boundaries_hold(self):
        roadmap = json.loads(ROADMAP_PATH.read_text(encoding="utf-8"))
        boundaries = roadmap["boundaries"]
        self.assertEqual(boundaries["readiness"], "R0")
        self.assertEqual(boundaries["bg_gates_status"], "UNRESOLVED")
        self.assertEqual(len(boundaries["unresolved_gate_ids"]), 15)
        self.assertEqual(boundaries["unresolved_gate_ids"][0], "BG-001")
        self.assertEqual(boundaries["unresolved_gate_ids"][-1], "BG-015")
        self.assertEqual(boundaries["sustainability"], "not_assessed")
        self.assertEqual(boundaries["deep_space_ship_status"], "exploratory_deferred")
        self.assertIs(boundaries["simulation_only"], True)
        self.assertIs(boundaries["human_review_required"], True)
        self.assertIs(boundaries["gates_unresolved"], True)
        self.assertIs(boundaries["physical_operation_authorized"], False)
        self.assertIs(boundaries["manufacturing_release"], False)
        self.assertIs(boundaries["fabrication_release"], False)
        self.assertIs(boundaries["eligible_for_fabrication"], False)
        self.assertIs(boundaries["sterile_fluid_path_verified"], False)

        for inc in roadmap["capability_increments"]:
            inc_id = inc["increment_id"]
            self.assertEqual(inc["readiness"], "R0", inc_id)
            self.assertIs(inc["simulation_only"], True, inc_id)
            self.assertIs(inc["physical_operation_authorized"], False, inc_id)
            self.assertIs(inc["human_review_required"], True, inc_id)
            self.assertIs(inc["manufacturing_release"], False, inc_id)
            self.assertIs(inc["fabrication_release"], False, inc_id)
            self.assertIs(inc["eligible_for_fabrication"], False, inc_id)
            self.assertIs(inc["sterile_fluid_path"], False, inc_id)
            self.assertEqual(inc["bg_gates_status"], "UNRESOLVED", inc_id)

        # validate_capability_roadmap must catch tampered flags or broken conservation
        bad_flag = copy.deepcopy(roadmap)
        bad_flag["capability_increments"][0]["manufacturing_release"] = True
        self.assertTrue(validate_capability_roadmap(bad_flag))

        bad_sum = copy.deepcopy(roadmap)
        bad_sum["capability_increments"][0]["total_fabrication_bay_hours"] = "999"
        self.assertTrue(validate_capability_roadmap(bad_sum))

    # 6. Non-regression of frozen Phase 2 & prior settlement-001 / settlement-002 artifacts

    def test_frozen_phase2_and_prior_settlement_artifacts_remain_untouched(self):
        for relpath, expected_sha in FROZEN_ARTIFACTS.items():
            path = REPO_ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, relpath)
        self.assertEqual(len(CONTRIBUTION_V3_PATH.read_bytes()), PINNED_OPERATIONS_CONTRIBUTION_BYTES)
        self.assertEqual(len(SCENARIO_V3_PATH.read_bytes()), PINNED_SCENARIO_V3_BYTES)

    # 7. Symlink/overwrite guards & fail-closed tampered inputs

    def test_symlink_and_overwrite_guards_on_emit_capability_roadmap(self):
        # Dangling symlink refused
        dangling_target = self.root / "dangling-target.json"
        dangling_link = self.root / "dangling-link.json"
        dangling_link.symlink_to(dangling_target)
        self._assert_cli_fails(("emit-capability-roadmap", "--out", str(dangling_link)), "symlink")
        self.assertFalse(dangling_target.exists())

        # Existing symlink refused even with --force
        real_target = self.root / "real-target.json"
        real_target.write_text("keep", encoding="utf-8")
        existing_link = self.root / "existing-link.json"
        existing_link.symlink_to(real_target)
        self._assert_cli_fails(
            ("emit-capability-roadmap", "--out", str(existing_link), "--force"), "symlink"
        )
        self.assertEqual(real_target.read_text(encoding="utf-8"), "keep")

        # Symlinked parent refused
        real_dir = self.root / "real-dir"
        real_dir.mkdir()
        link_dir = self.root / "link-dir"
        link_dir.symlink_to(real_dir)
        nested = link_dir / "nested.json"
        with self.assertRaisesRegex(TaskContractError, "symlink parent"):
            check_safe_output_path(nested, force=True)
        self._assert_cli_fails(
            ("emit-capability-roadmap", "--out", str(nested), "--force"), "symlink parent"
        )

        # Existing file refused without --force, overwritten with --force
        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails(
            ("emit-capability-roadmap", "--out", str(regular)), "refusing to overwrite"
        )
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli("emit-capability-roadmap", "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), ROADMAP_PATH.read_bytes())

    def test_tampered_inputs_fail_closed(self):
        # Tampered gaps CSV: already-claimed skill ("machine_maintenance") rejected
        bad_gaps_text = GAPS_CSV_PATH.read_text(encoding="utf-8").replace(
            "sterile_technique", "machine_maintenance"
        )
        bad_gaps = self.root / "bad-gaps.csv"
        bad_gaps.write_text(bad_gaps_text, encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "already claimed"):
            build_capability_roadmap(repo_root=REPO_ROOT, gaps_csv_path=bad_gaps)

        # Tampered gaps CSV: unsorted hours rejected
        lines = GAPS_CSV_PATH.read_text(encoding="utf-8").splitlines()
        swapped = [lines[0], lines[2].replace("2,", "1,", 1), lines[1].replace("1,", "2,", 1)] + lines[3:]
        unsorted_gaps = self.root / "unsorted-gaps.csv"
        unsorted_gaps.write_text("\n".join(swapped) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "not sorted"):
            build_capability_roadmap(repo_root=REPO_ROOT, gaps_csv_path=unsorted_gaps)

        # Tampered site-summary CSV: missing a site rejected
        summary_lines = SITE_SUMMARY_CSV_PATH.read_text(encoding="utf-8").splitlines()
        short_summary = self.root / "short-summary.csv"
        short_summary.write_text("\n".join(summary_lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "missing declared site"):
            build_capability_roadmap(repo_root=REPO_ROOT, site_summary_csv_path=short_summary)

        # Tampered profile stage != digital_concept rejected
        prof = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        prof["stage"] = "field_deployed"
        bad_prof = self.root / "bad-profile.json"
        bad_prof.write_text(json.dumps(prof), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "digital_concept"):
            build_capability_roadmap(repo_root=REPO_ROOT, profile_path=bad_prof)

        # Tampered spares fabrication_release=True rejected
        spares = json.loads(SPARES_LEDGER_PATH.read_text(encoding="utf-8"))
        spares["boundaries"]["fabrication_release"] = True
        bad_spares = self.root / "bad-spares.json"
        bad_spares.write_text(json.dumps(spares), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "fabrication_release"):
            build_capability_roadmap(repo_root=REPO_ROOT, spares_requests_path=bad_spares)

    # 8. Documentation coverage

    def test_docs_reference_all_increments_skills_and_pins(self):
        docs_text = DOCS_ROADMAP_PATH.read_text(encoding="utf-8")
        for skill, spec in CAPABILITY_INCREMENT_SPECS.items():
            self.assertIn(skill, docs_text)
            self.assertIn(spec["increment_id"], docs_text)
        for token in (
            "330.1875",
            "373",
            "sterile_fluid_path",
            PINNED_HUMANOID_GAPS_CSV_SHA256,
            PINNED_SITE_SUMMARY_CSV_SHA256,
            ROADMAP_SHA256,
            PINNED_OPERATIONS_CONTRIBUTION_SHA256,
        ):
            self.assertIn(token, docs_text)


if __name__ == "__main__":
    unittest.main()
