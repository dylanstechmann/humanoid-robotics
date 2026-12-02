"""Tests for settlement-005 operations-contribution/3 emitter and v3 contract.

Checked-in fixtures are read in place, read-only; every generated, symlinked, or
tampered output is written strictly inside a temporary directory.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import (
    SETTLEMENT_005_ACTIVE_DEPENDENCIES,
    TaskContractError,
    build_settlement_005_contribution,
    canonical_json_bytes,
    check_safe_output_path,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_003 import (
    EXPLICIT_NON_CLAIMED_SKILLS,
    PINNED_SCENARIO_V3_SHA256,
    PINNED_VALIDATOR_SHA256,
)
from humanoid_robotics.settlement_004 import (
    PINNED_CONTRACT_V4_SHA256,
    PINNED_SCENARIO_V4_SHA256,
)
from humanoid_robotics.settlement_005 import (
    DROPPED_RETIRED_DEPENDENCIES,
    EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK,
    PINNED_CONTRACT_V5_BYTES,
    PINNED_CONTRACT_V5_SHA256,
    PINNED_DEEP_SPACE_LEDGERS_SHA256,
    PINNED_S4_ALLOCATION_SHA256,
    PINNED_SCENARIO_V5_BYTES,
    PINNED_SCENARIO_V5_SHA256,
)
from humanoid_robotics.settlement_005_contract import (
    CONTRIBUTION_SCHEMA,
    ContractError,
    RETIRED_REPOS,
    SCENARIO_SCHEMA,
    load_scenario,
    validate_contribution,
    validate_scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SCENARIO_V5_PATH = REPO_ROOT / "examples/settlement-005/scenario.json"
CONTRACT_V5_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_005_contract.py"
EMITTER_V5_PATH = REPO_ROOT / "src/humanoid_robotics/settlement_005.py"
CONTRIBUTION_V5_PATH = REPO_ROOT / "examples/settlement-005/operations-contribution.json"
DOCS_V5_PATH = REPO_ROOT / "docs/settlement-005.md"
README_PATH = REPO_ROOT / "README.md"

CONTRIBUTION_V4_PATH = REPO_ROOT / "examples/settlement-004/operations-contribution.json"
FLEET_RELIEF_V4_PATH = REPO_ROOT / "examples/settlement-004/fleet-relief-analysis.json"
PROFILE_PATH = REPO_ROOT / "robots/pocket-pal/profile.json"
REGISTRY_PATH = REPO_ROOT / "examples/robot-operations-registry.json"

CONTRIBUTION_V5_BYTES = 16659
CONTRIBUTION_V5_SHA256 = (
    "3f6b1a3c3f39d2541d4e30654e9d9a42c540683af22f149d58886838a3904dc0"
)

# Frozen prior settlement-001..004 artifacts, contracts, and modules that MUST stay untouched.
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
    "examples/settlement-004/scenario.json": PINNED_SCENARIO_V4_SHA256,
    "examples/settlement-004/fleet-relief-analysis.json": "fb7c85e9f906e94247d39d94aa9dc43efa4baf068e39b3d8821ec1f7dc0c0f89",
    "examples/settlement-004/operations-contribution.json": "c243654677ad27f87a828e32302cdc852876332722f772db21de208bae757629",
    "examples/settlement-004/cap-inc-simulation-impact.json": "605a1b909733c90e34646ac5174e24ea4bd9b415b48ee46679afa559065a28c8",
    "examples/settlement-004/allocation/counterfactual-cap-inc.csv": "dda2488f7ee05d3e9878482934e469fc5c8245400f486cda65e166008ebf0776",
    "examples/settlement-004/allocation/humanoid-gaps.csv": "defe90eb3ca043705a3e7e70615d07c49797d7683213d4c200d59b37da5a3624",
    "examples/settlement-004/allocation/site-summary.csv": "14bfa63719dc28f845a0505269a60aeffb91675e274f39c168cc789db6f5aac2",
    "src/humanoid_robotics/settlement_operations.py": PINNED_VALIDATOR_SHA256,
    "src/humanoid_robotics/settlement_004.py": "4387bec4cbb9a6db6594c446f4a00c7687e648780275305c256957cac96d86c3",
    "src/humanoid_robotics/settlement_004_contract.py": PINNED_CONTRACT_V4_SHA256,
    "src/humanoid_robotics/cap_inc_impact.py": "63f817e4f453097e103a0a717ee003501d5d19b5e6a8f68b5f4e5f62c9932550",
}


class Settlement005Tests(unittest.TestCase):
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

    # 1. Vendored scenario.json & settlement_005_contract.py pins

    def test_vendored_scenario_v5_and_contract_match_hub_pins(self):
        scen_raw = SCENARIO_V5_PATH.read_bytes()
        self.assertEqual(len(scen_raw), PINNED_SCENARIO_V5_BYTES)
        self.assertEqual(hashlib.sha256(scen_raw).hexdigest(), PINNED_SCENARIO_V5_SHA256)

        scen_obj, scen_sha = load_scenario(SCENARIO_V5_PATH)
        self.assertEqual(scen_sha, PINNED_SCENARIO_V5_SHA256)
        self.assertEqual(validate_scenario(scen_obj, raise_on_error=False), [])
        self.assertEqual(scen_obj["schema"], SCENARIO_SCHEMA)
        self.assertEqual(scen_obj["scenario_id"], "settlement-005")
        self.assertEqual(len(scen_obj["sites"]), 9)
        self.assertEqual(len(scen_obj["zones"]), 10)
        self.assertEqual(len(scen_obj["contributing_repos"]), 14)
        self.assertEqual(len(scen_obj["retired_repos"]), 6)
        self.assertEqual(scen_obj["base_scenario"]["scenario_id"], "settlement-004")
        self.assertEqual(scen_obj["base_scenario"]["sha256"], PINNED_SCENARIO_V4_SHA256)
        self.assertEqual(
            scen_obj["base_scenario"]["allocation_sha256"],
            PINNED_S4_ALLOCATION_SHA256,
        )
        self.assertEqual(
            scen_obj["base_scenario"]["deep_space_ledgers_sha256"],
            PINNED_DEEP_SPACE_LEDGERS_SHA256,
        )
        ship = next(s for s in scen_obj["sites"] if s["site_id"] == "deep-space-ship")
        self.assertEqual(ship["tier"], "comparative_transit_ledger")

        retired_names = {r["repo"] for r in scen_obj["retired_repos"]}
        self.assertEqual(retired_names, set(RETIRED_REPOS))
        self.assertIn("organoid-phenotyping", retired_names)
        self.assertNotIn("organoid-phenotyping", scen_obj["contributing_repos"])

        contract_raw = CONTRACT_V5_PATH.read_bytes()
        self.assertEqual(len(contract_raw), PINNED_CONTRACT_V5_BYTES)
        self.assertEqual(
            hashlib.sha256(contract_raw).hexdigest(), PINNED_CONTRACT_V5_SHA256
        )

    # 2. Byte-equality + SHA-256 pin for emit-settlement-005

    def test_emit_settlement_005_matches_committed_bytes_and_sha256_pin(self):
        committed = CONTRIBUTION_V5_PATH.read_bytes()
        self.assertEqual(len(committed), CONTRIBUTION_V5_BYTES)
        self.assertEqual(
            hashlib.sha256(committed).hexdigest(), CONTRIBUTION_V5_SHA256
        )

        fresh_obj = build_settlement_005_contribution(repo_root=REPO_ROOT)
        self.assertEqual(canonical_json_bytes(fresh_obj), committed)

        out = self.root / "fresh-operations-contribution-v5.json"
        rc, stdout = self._run_cli("emit-settlement-005", "--out", str(out))
        self.assertEqual(rc, 0)
        receipt = json.loads(stdout)
        self.assertEqual(receipt["schema"], CONTRIBUTION_SCHEMA)
        self.assertEqual(receipt["status"], "exported")
        self.assertEqual(receipt["bytes"], CONTRIBUTION_V5_BYTES)
        self.assertEqual(receipt["sha256"], CONTRIBUTION_V5_SHA256)
        self.assertEqual(out.read_bytes(), committed)

        rc_stdout, text_stdout = self._run_cli("emit-settlement-005")
        self.assertEqual(rc_stdout, 0)
        self.assertEqual(text_stdout.encode("utf-8"), committed)

    def test_validate_contribution_passes_with_repo_root_source_ref_checks(self):
        scenario, scenario_sha = load_scenario(SCENARIO_V5_PATH)
        contrib = json.loads(CONTRIBUTION_V5_PATH.read_text(encoding="utf-8"))
        errors = validate_contribution(
            contrib, scenario, scenario_sha, repo_root=REPO_ROOT, raise_on_error=False
        )
        self.assertEqual(errors, [])
        # Also verify raise_on_error=True (default) succeeds without raising
        self.assertEqual(
            validate_contribution(contrib, scenario, scenario_sha, repo_root=REPO_ROOT),
            [],
        )

    # 3. Capabilities, tasks, baseline 300.38001 h/wk, and parity with settlement-004

    def test_retains_all_9_site_humanoid_pools_tasks_and_honest_longevity_boundary(self):
        v4 = json.loads(CONTRIBUTION_V4_PATH.read_text(encoding="utf-8"))
        v5 = json.loads(CONTRIBUTION_V5_PATH.read_text(encoding="utf-8"))

        self.assertEqual(v5["schema"], "operations-contribution/3")
        self.assertEqual(v5["scenario_id"], "settlement-005")
        self.assertEqual(v5["scenario_sha256"], PINNED_SCENARIO_V5_SHA256)
        self.assertEqual(v5["repo"], "humanoid-robotics")
        self.assertEqual(v5["zone_id"], "robotics-bay")

        # All 9 capabilities match settlement-004 exactly and sum to 300.38001 h/wk
        self.assertEqual(len(v5["capabilities"]), 9)
        self.assertEqual(v5["capabilities"], v4["capabilities"])
        total_hours = sum(
            (Decimal(cap["hours_per_week"]) for cap in v5["capabilities"]),
            Decimal("0"),
        )
        self.assertEqual(total_hours, EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK)

        non_claimed = set(EXPLICIT_NON_CLAIMED_SKILLS)
        for cap in v5["capabilities"]:
            self.assertEqual(cap["performer_class"], "humanoid")
            self.assertEqual(cap["readiness"], "R0")
            self.assertEqual(cap["max_safety_class"], "S2_human_in_loop")
            self.assertEqual(set(cap["skills"]) & non_claimed, set(), cap["capability_id"])

        ship_cap = next(
            c
            for c in v5["capabilities"]
            if c["capability_id"] == "humanoid-robotics:humanoid-deep-space-ship"
        )
        self.assertEqual(ship_cap["hours_per_week"], "21")
        self.assertEqual(ship_cap["site_ids"], ["deep-space-ship"])
        self.assertEqual(ship_cap["readiness"], "R0")
        self.assertEqual(
            ship_cap["source_ref"], "examples/settlement-004/fleet-relief-analysis.json"
        )

        # All 10 tasks match settlement-004 (including 7 wear-part spares fabrication tasks)
        self.assertEqual(len(v5["tasks"]), 10)
        self.assertEqual(v5["tasks"], v4["tasks"])
        spares_tasks = [
            t
            for t in v5["tasks"]
            if t["task_id"].startswith("humanoid-robotics:wear-part-spares-fabrication-")
        ]
        self.assertEqual(len(spares_tasks), 7)
        for task in v5["tasks"]:
            self.assertEqual(task["longevity_hallmarks"], [])

        # Honest empty longevity_links with explicit note
        self.assertEqual(v5["longevity_links"], [])
        self.assertTrue(v5["longevity_note"].strip())
        self.assertIn("inert", v5["longevity_note"].lower())
        self.assertIn("sterile_fluid_path=false", v5["longevity_note"])

    # 4. Strict live-dependency hygiene (retired organoid-phenotyping dropped!)

    def test_live_dependencies_drop_retired_organoid_phenotyping_and_enforce_contract(self):
        scenario, scenario_sha = load_scenario(SCENARIO_V5_PATH)
        v5 = json.loads(CONTRIBUTION_V5_PATH.read_text(encoding="utf-8"))

        dep_repos = tuple(dep["on_repo"] for dep in v5["dependencies"])
        self.assertEqual(dep_repos, SETTLEMENT_005_ACTIVE_DEPENDENCIES)
        self.assertEqual(len(dep_repos), 7)

        active_set = set(scenario["contributing_repos"])
        retired_set = {entry["repo"] for entry in scenario["retired_repos"]}

        for dep_repo in dep_repos:
            self.assertIn(dep_repo, active_set)
            self.assertNotIn(dep_repo, retired_set)
            self.assertNotEqual(dep_repo, "humanoid-robotics")

        for dropped in DROPPED_RETIRED_DEPENDENCIES:
            self.assertNotIn(dropped, dep_repos)
        self.assertNotIn("organoid-phenotyping", dep_repos)
        self.assertNotIn("machine-cad-agent", dep_repos)

        # Injecting retired organoid-phenotyping fails strict contract validation
        bad_retired = copy.deepcopy(v5)
        bad_retired["dependencies"].append(
            {
                "on_repo": "organoid-phenotyping",
                "reason": "Retired repo should be rejected by settlement_005_contract.",
            }
        )
        retired_errors = validate_contribution(
            bad_retired, scenario, scenario_sha, repo_root=REPO_ROOT, raise_on_error=False
        )
        self.assertTrue(retired_errors)
        self.assertTrue(any("retired" in err for err in retired_errors))
        with self.assertRaises(ContractError):
            validate_contribution(
                bad_retired, scenario, scenario_sha, repo_root=REPO_ROOT
            )

        # Injecting non-contributing external repo machine-cad-agent also fails
        bad_ext = copy.deepcopy(v5)
        bad_ext["dependencies"].append(
            {
                "on_repo": "machine-cad-agent",
                "reason": "Non-contributing repo should be rejected.",
            }
        )
        ext_errors = validate_contribution(
            bad_ext, scenario, scenario_sha, repo_root=REPO_ROOT, raise_on_error=False
        )
        self.assertTrue(ext_errors)
        with self.assertRaises(ContractError):
            validate_contribution(bad_ext, scenario, scenario_sha, repo_root=REPO_ROOT)

    # 5. R0 governance markers, docs/README coverage, and zero host paths

    def test_r0_governance_markers_docs_and_zero_host_paths(self):
        v5 = json.loads(CONTRIBUTION_V5_PATH.read_text(encoding="utf-8"))
        gates_blob = "\n".join(v5["gates"])
        for marker in (
            "BG-001..015",
            "R0",
            "simulation_only=true",
            "physical_operation_authorized=false",
            "sterile_fluid_path=false",
            "human_review_required=true",
            "manufacturing_release=false",
            "fabrication_release=false",
            "eligible_for_fabrication=false",
            "physical_flight_ready=false",
            "habitability_assessed=false",
            "deep-space-ship",
            "300.38001",
            "organoid-phenotyping",
        ):
            self.assertIn(marker, gates_blob, marker)
            self.assertIn(marker, v5["disclaimer"], marker)

        docs_text = DOCS_V5_PATH.read_text(encoding="utf-8")
        for token in (
            PINNED_SCENARIO_V5_SHA256,
            PINNED_CONTRACT_V5_SHA256,
            CONTRIBUTION_V5_SHA256,
            "operations-contribution/3",
            "300.38001",
            "sterile_fluid_path=false",
            "organoid-phenotyping",
            "emit-settlement-005",
        ):
            self.assertIn(token, docs_text)

        readme_text = README_PATH.read_text(encoding="utf-8")
        self.assertIn("emit-settlement-005", readme_text)
        self.assertIn("docs/settlement-005.md", readme_text)

        forbidden_host_prefix = "/" + "workspace/"
        for path in (
            EMITTER_V5_PATH,
            CONTRACT_V5_PATH,
            SCENARIO_V5_PATH,
            CONTRIBUTION_V5_PATH,
            DOCS_V5_PATH,
            Path(__file__).resolve(),
        ):
            self.assertNotIn(
                forbidden_host_prefix,
                path.read_text(encoding="utf-8"),
                f"host path leaked in {path.name}",
            )

    # 6. Symlink/overwrite guards & fail-closed tampered inputs

    def test_symlink_and_overwrite_guards_on_emit_settlement_005(self):
        expected_bytes = CONTRIBUTION_V5_PATH.read_bytes()
        cmd = "emit-settlement-005"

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
        self._assert_cli_fails(
            (cmd, "--out", str(nested), "--force"), "symlink parent"
        )

        regular = self.root / "existing.json"
        regular.write_text("preserve", encoding="utf-8")
        self._assert_cli_fails(
            (cmd, "--out", str(regular)), "refusing to overwrite"
        )
        self.assertEqual(regular.read_text(encoding="utf-8"), "preserve")
        rc, _ = self._run_cli(cmd, "--out", str(regular), "--force")
        self.assertEqual(rc, 0)
        self.assertEqual(regular.read_bytes(), expected_bytes)

    def test_tampered_inputs_fail_closed(self):
        # Duplicate JSON key rejected on scenario
        dup_scen = self.root / "dup-scenario.json"
        dup_scen.write_text(
            '{"schema": "settlement-operations-scenario/3", "schema": "dup"}',
            encoding="utf-8",
        )
        self._assert_cli_fails(
            ("emit-settlement-005", "--scenario", str(dup_scen)),
            "duplicate JSON object key",
        )

        # Tampered fleet-relief readiness=R1 rejected
        bad_relief = json.loads(FLEET_RELIEF_V4_PATH.read_text(encoding="utf-8"))
        bad_relief["deep_space_ship_unit"]["governance"]["readiness"] = "R1"
        bad_relief_path = self.root / "bad-fleet-relief.json"
        bad_relief_path.write_text(json.dumps(bad_relief), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "readiness"):
            build_settlement_005_contribution(
                repo_root=REPO_ROOT, fleet_relief_path=bad_relief_path
            )

        # Tampered fleet-relief scenario_sha256 mismatch with base_scenario.sha256 rejected
        bad_sha_relief = json.loads(FLEET_RELIEF_V4_PATH.read_text(encoding="utf-8"))
        bad_sha_relief["scenario_sha256"] = "0" * 64
        bad_sha_path = self.root / "bad-sha-fleet-relief.json"
        bad_sha_path.write_text(json.dumps(bad_sha_relief), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "scenario_sha256 mismatch"):
            build_settlement_005_contribution(
                repo_root=REPO_ROOT, fleet_relief_path=bad_sha_path
            )

        # Tampered Pocket Pal profile rejected
        prof = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        prof["stage"] = "hardware_prototype"
        bad_prof = self.root / "bad-profile.json"
        bad_prof.write_text(json.dumps(prof), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "digital_concept"):
            build_settlement_005_contribution(
                repo_root=REPO_ROOT, profile_path=bad_prof
            )

        # Tampered registry physical_operation_authorized=True rejected
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg["operations"][0]["physical_operation_authorized"] = True
        bad_reg = self.root / "bad-reg.json"
        bad_reg.write_text(json.dumps(reg), encoding="utf-8")
        with self.assertRaisesRegex(TaskContractError, "forbidden true flags"):
            build_settlement_005_contribution(
                repo_root=REPO_ROOT, registry_path=bad_reg
            )

    # 7. Non-regression of ALL frozen settlement-001..004 artifacts and modules

    def test_frozen_prior_settlement_001_through_004_files_remain_untouched(self):
        for relpath, expected_sha in FROZEN_PRIOR_PINS.items():
            path = REPO_ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha, relpath
            )


if __name__ == "__main__":
    unittest.main()
