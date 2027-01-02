"""Milestone 39 verification tests: dual-arch cross-CPU tennis_rally ES &
promoted M28 cross-CPU policy parity, opt-in stand-balance reg_smooth /
nursery_v4_mars Mars sapling ablation, opt-in non-overlapping 4-sided printable
lunar_pocket_v1 + lunar_v4_pocket lunar assembly layout/teacher, Gate 1
fail-closed receipt (experiments/offworld_manip_sweep_m39.json), bit-exact
default invariance, and pure ASCII / zero-host-path hygiene.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / NumPy tests run in CI's physics job and skip cleanly when MuJoCo
or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import recurrent_actor as ra  # noqa: E402
from tools.anthro import (  # noqa: E402
    modular_plastic_assembly_qp as mpa,
    offworld_manip_sweep as oms,
    sapling_planting_qp as spp,
)

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M39_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "tools" / "anthro" / "stand_balance_qp.py",
    REPO_ROOT / "tools" / "anthro" / "unwelded_manipulation_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "modular_plastic_assembly_qp.py",
    REPO_ROOT / "tools" / "anthro" / "offworld_manip_sweep.py",
    REPO_ROOT / "experiments" / "offworld_manip_sweep_m39.json",
    REPO_ROOT / "tests" / "test_anthro_m37.py",
    REPO_ROOT / "tests" / "test_anthro_m39.py",
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
    REPO_ROOT / "README.md",
    REPO_ROOT / "rl" / "README.md",
    REPO_ROOT / "docs" / "anthro-01-model-audit.md",
    REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
)


def _extract_top_level_literal(path: Path, name: str) -> object:
    """Safely evaluate a top-level constant from a Python file without importing NumPy."""
    tree = ast.parse(path.read_text(encoding="ascii"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name and node.value is not None:
                return ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"Constant {name!r} not found in {path.name}")


class AnthroM39StdlibTests(unittest.TestCase):
    """Pure-stdlib verification of Milestone 39 contracts, parity, and receipts."""

    def test_m39_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M39_HYGIENE_FILES:
            self.assertTrue(path.is_file(), f"Missing expected M39 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m39_track_a_tennis_es_contract_and_promoted_parity(self) -> None:
        es_path = REPO_ROOT / "rl" / "finetune_recurrent_es.py"
        supported = _extract_top_level_literal(es_path, "SUPPORTED_ES_TASKS")
        ckpt_steps = _extract_top_level_literal(es_path, "DEFAULT_CHECKPOINT_STEPS")
        train_seeds = _extract_top_level_literal(es_path, "DEFAULT_TRAIN_SEEDS")
        select_seeds = _extract_top_level_literal(es_path, "DEFAULT_SELECT_SEEDS")
        assert isinstance(supported, tuple)
        assert isinstance(ckpt_steps, dict)
        assert isinstance(train_seeds, dict)
        assert isinstance(select_seeds, dict)

        self.assertIn("tennis_rally", supported)
        self.assertEqual(ckpt_steps["tennis_rally"], 0)
        self.assertNotEqual(train_seeds["tennis_rally"], select_seeds["tennis_rally"])
        self.assertNotIn(train_seeds["tennis_rally"], (9001, 7777))
        self.assertNotIn(select_seeds["tennis_rally"], (9001, 7777))

        es_src = es_path.read_text(encoding="ascii")
        self.assertIn('"--dual-arch-eval"', es_src)
        self.assertIn('"--dual-arch-train"', es_src)

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_tennis_rally_gru_colab.json"
        )
        fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_tennis_rally_gru_colab_parity_fixture.json"
        )
        pol_text = pol_path.read_text(encoding="utf-8")
        fix_text = fix_path.read_text(encoding="utf-8")
        self.assertTrue(pol_text.isascii())
        self.assertTrue(fix_text.isascii())

        pol = json.loads(pol_text)
        fix = json.loads(fix_text)
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(pol["task"], "tennis_rally")
        self.assertEqual(pol["policy_quality"], "distilled_qp_tennis_rally_gru_colab_m28")
        self.assertTrue(pol["simulation_only"])
        self.assertFalse(pol["physical_operation_authorized"])
        self.assertFalse(pol["manufacturing_release"])
        self.assertFalse(pol["protective_functions_qualified"])

        max_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
        self.assertLess(float(max_err), 1e-5, f"Tennis parity fixture err={max_err}")

    def test_m39_track_b_c_profiles_layouts_and_gate1_receipt(self) -> None:
        # Track B: Mars sapling nursery_v4_mars opt-in profile preserving all prior profiles.
        self.assertIn("nursery_v4_mars", spp.VALID_SAPLING_TEACHER_PROFILES)
        self.assertEqual(
            spp.resolve_sapling_teacher_profile("nursery_v4_mars"), "nursery_v4_mars"
        )
        for existing in ("v1", "nursery_v2", "nursery_v2_mars", "nursery_v3_mars"):
            self.assertIn(existing, spp.VALID_SAPLING_TEACHER_PROFILES)

        # Track C: Lunar non-overlapping 4-sided pocket layout and lunar_v4_pocket profile.
        self.assertEqual(mpa.DEFAULT_ASSEMBLY_SCENE_LAYOUT, "v1")
        self.assertIn("v1", mpa.VALID_ASSEMBLY_SCENE_LAYOUTS)
        self.assertIn("lunar_pocket_v1", mpa.VALID_ASSEMBLY_SCENE_LAYOUTS)
        self.assertEqual(
            mpa.resolve_assembly_scene_layout("lunar_pocket_v1"), "lunar_pocket_v1"
        )
        with self.assertRaises(ValueError):
            mpa.resolve_assembly_scene_layout("lunar_pocket_v99")

        sep_x = float(mpa.LUNAR_POCKET_PANEL_STAGE_XY[0]) - float(
            mpa.LUNAR_POCKET_JIG_SLOT_XY[0]
        )
        self.assertGreater(sep_x, 2.0 * float(mpa.PANEL_HALF_X_M) + 0.04)

        self.assertIn("lunar_v4_pocket", mpa.VALID_MODULAR_TEACHER_PROFILES)
        self.assertEqual(
            mpa.resolve_modular_teacher_profile("lunar_v4_pocket"), "lunar_v4_pocket"
        )
        for existing_m in ("v1", "offworld_v2", "lunar_v3"):
            self.assertIn(existing_m, mpa.VALID_MODULAR_TEACHER_PROFILES)

        # Pre-registered M39 Gate 1 fail-closed sweep receipt.
        rec_path = REPO_ROOT / "experiments" / "offworld_manip_sweep_m39.json"
        rec = json.loads(rec_path.read_text(encoding="ascii"))
        self.assertEqual(rec["schema"], oms.OFFWORLD_SWEEP_SCHEMA)
        self.assertTrue(rec["simulation_only"])
        self.assertFalse(rec["physical_operation_authorized"])
        self.assertFalse(rec["manufacturing_release"])
        self.assertFalse(rec["protective_functions_qualified"])
        self.assertFalse(rec["wood_used"])
        self.assertFalse(rec["bioprinted_skin_used"])
        self.assertEqual(rec["seeds"], [36101, 36201])
        self.assertNotIn(9001, rec["seeds"])
        self.assertNotIn(7777, rec["seeds"])
        self.assertEqual(rec["gate1_passing_slots"], [])
        self.assertIn("modular_plastic_assembly_moon", rec["gate1_failed_slots"])
        self.assertIn("sapling_planting_mars", rec["gate1_failed_slots"])

        moon = rec["slots"]["modular_plastic_assembly_moon"]
        self.assertEqual(moon["scene_layout"], "lunar_pocket_v1")
        self.assertEqual(moon["teacher_profile"], "lunar_v4_pocket")
        self.assertAlmostEqual(float(moon["gravity_g"]), 0.165, places=4)
        self.assertEqual(moon["covering"], "elastomer_rubber")
        self.assertFalse(moon["gate1_passed"])
        self.assertTrue(moon["blocked_rejected"])
        self.assertTrue(moon["limp_arrested"])
        self.assertEqual(int(moon["canonical_passed"]), 2)
        self.assertEqual(int(moon["canonical_total"]), 3)
        self.assertEqual(int(moon["sweep_total"]), 48)
        self.assertEqual(int(moon["sweep_passed"]), 25)
        self.assertLessEqual(float(moon["median_xy_err_mm"]), 8.0)

        mars = rec["slots"]["sapling_planting_mars"]
        self.assertEqual(mars["teacher_profile"], "nursery_v4_mars")
        self.assertEqual(mars["scene_layout"], "ergo_t0_pinch24_well")
        self.assertAlmostEqual(float(mars["gravity_g"]), 0.378, places=4)
        self.assertEqual(mars["covering"], "printed_polymer")
        self.assertFalse(mars["gate1_passed"])
        self.assertTrue(mars["blocked_rejected"])
        self.assertTrue(mars["limp_arrested"])
        self.assertEqual(int(mars["canonical_passed"]), 0)
        self.assertEqual(int(mars["canonical_total"]), 3)
        self.assertEqual(int(mars["sweep_total"]), 48)
        self.assertEqual(int(mars["sweep_passed"]), 30)


try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    mujoco = None
    np = None


@unittest.skipIf(mujoco is None or np is None, "mujoco and numpy are required")
class AnthroM39MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 verification of M39 invariance, lunar pocket, and tennis."""

    def test_m39_default_invariance_and_reg_smooth_validation(self) -> None:
        from tools.anthro import (
            env_covering_suite as ecs,
            stand_balance_qp as sbq,
            workbench_reach_qp as wqp,
        )

        topo = wqp.build_coupling_topology()

        # 1. StandBalanceController reg_smooth default=5e-3 and fail-closed validation.
        spec_m, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=0.378,
            covering="printed_polymer",
            scene_layout="ergo_t0_pinch24_well",
            lod="lod0",
        )
        mm = spec_m.compile()
        ecs.apply_non_bio_covering_and_gravity(mm, covering="printed_polymer", gravity_g=0.378)
        dm = mujoco.MjData(mm)
        mujoco.mj_resetDataKeyframe(mm, dm, 0)
        mujoco.mj_forward(mm, dm)

        sb_default = sbq.UnweldedStandBalanceController(mm, topo, data_ref=dm)
        self.assertAlmostEqual(sb_default.reg_smooth, 5e-3, places=9)
        with self.assertRaises(ValueError):
            sbq.UnweldedStandBalanceController(mm, topo, data_ref=dm, reg_smooth=-0.01)

        # 2. nursery_v3_mars leaves leg reg_smooth at 5e-3; nursery_v4_mars opts into 0.05.
        c_v3 = spp.UnweldedSaplingPlantingController(
            mm,
            topo,
            data_ref=dm,
            covering="printed_polymer",
            gravity_g=0.378,
            teacher_profile="nursery_v3_mars",
        )
        c_v4 = spp.UnweldedSaplingPlantingController(
            mm,
            topo,
            data_ref=dm,
            covering="printed_polymer",
            gravity_g=0.378,
            teacher_profile="nursery_v4_mars",
        )
        self.assertAlmostEqual(c_v3.stage1.stand_balance.reg_smooth, 5e-3, places=9)
        self.assertAlmostEqual(c_v4.stage1.stand_balance.reg_smooth, 0.05, places=9)

        # 3. Modular assembly default "v1" vs opt-in 4-sided "lunar_pocket_v1" geometry.
        spec_v1, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=0.165,
            covering="elastomer_rubber",
            include_pin_stage=False,
            scene_layout="v1",
            lod="lod0",
        )
        m_v1 = spec_v1.compile()
        self.assertEqual(
            mujoco.mj_name2id(m_v1, mujoco.mjtObj.mjOBJ_GEOM, "jig_gasket_px"), -1
        )
        d_v1 = mujoco.MjData(m_v1)
        mujoco.mj_resetDataKeyframe(m_v1, d_v1, 0)
        mujoco.mj_forward(m_v1, d_v1)
        self.assertAlmostEqual(
            float(d_v1.site(mpa.JIG_SLOT_SITE).xpos[0]),
            float(mpa.JIG_SLOT_XY[0]),
            places=5,
        )

        spec_lp, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=0.165,
            covering="elastomer_rubber",
            include_pin_stage=False,
            scene_layout="lunar_pocket_v1",
            lod="lod0",
        )
        m_lp = spec_lp.compile()
        for wname in ("jig_gasket_nx", "jig_gasket_px", "jig_gasket_ny", "jig_gasket_py"):
            gid = int(mujoco.mj_name2id(m_lp, mujoco.mjtObj.mjOBJ_GEOM, wname))
            self.assertGreaterEqual(gid, 0, f"Missing funnel wall {wname}")
            self.assertAlmostEqual(float(m_lp.geom_friction[gid, 0]), 0.04, places=5)
        bgid = int(
            mujoco.mj_name2id(m_lp, mujoco.mjtObj.mjOBJ_GEOM, "assembly_jig_baseplate")
        )
        self.assertGreaterEqual(bgid, 0)
        self.assertAlmostEqual(float(m_lp.geom_friction[bgid, 0]), 1.50, places=5)

    def test_m39_lunar_pocket_v1_nominal_seating_and_blocked_fail_closed(self) -> None:
        from rl import distill_assembly_policy as dap
        from tools.anthro import (
            env_covering_suite as ecs,
            safety_harness_rig as shr,
            workbench_reach_qp as wqp,
        )

        topo = wqp.build_coupling_topology()
        spec, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=0.165,
            covering="elastomer_rubber",
            include_pin_stage=False,
            scene_layout="lunar_pocket_v1",
            lod="lod0",
        )
        m = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(m, covering="elastomer_rubber", gravity_g=0.165)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        rcfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            court_protection=True,
            court_covering="elastomer_rubber",
            gravity_g=0.165,
        )
        mon = shr.SafetyRigMonitor(m, rcfg)
        mon.reset()
        ctrl = mpa.UnweldedModularAssemblyController(
            m,
            topo,
            data_ref=d,
            covering="elastomer_rubber",
            gravity_g=0.165,
            include_pin_stage=False,
            use_initial_pose_feedback=True,
            teacher_profile="lunar_v4_pocket",
        )
        ctrl.reset(0.02, 0.0, data=d)
        res = dap._step_assembly_episode(
            task="modular_plastic_assembly",
            model=m,
            data=d,
            monitor=mon,
            compiled=None,
            teacher=ctrl,
            beta=1.0,
            total_steps=int(ctrl.total_steps) + 40,
            gravity_g=0.165,
            covering="elastomer_rubber",
            collect=False,
        )
        self.assertTrue(res["passed"], f"lunar_pocket_v1 nominal failed: {res}")
        self.assertLessEqual(float(res["xy_err_mm"]), 8.0)
        self.assertGreaterEqual(float(res["upright_cos"]), 0.99)
        self.assertEqual(float(res["peak_tether_tension_n"]), 0.0)
        self.assertEqual(int(res["non_rubber_floor_contacts"]), 0)

        blk = mpa.run_modular_assembly_trial(
            mpa.ModularAssemblyTrialSpec(
                name="m39_lunar_pocket_v1_blocked_reject",
                gravity_g=0.165,
                covering="elastomer_rubber",
                include_pin_stage=False,
                slot_obstructed=True,
                expect_pass=False,
                expect_tether_arrest=False,
                teacher_profile="lunar_v4_pocket",
                use_initial_pose_feedback=True,
                scene_layout="lunar_pocket_v1",
            )
        )
        self.assertFalse(blk["passed"])
        self.assertTrue(blk["expectation_met"])

    def test_m39_promoted_tennis_rally_canonical_and_es_registry(self) -> None:
        from rl import distill_sports_policy as dsp, finetune_recurrent_es as fres

        self.assertIn("tennis_rally", fres.SUPPORTED_ES_TASKS)
        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_tennis_rally_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        ev = dsp.evaluate_neural_tennis_rally(pol)
        self.assertTrue(ev["all_canonical_passed"], f"Tennis canonical failed: {ev}")
        self.assertEqual(int(ev["canonical_passed"]), 3)
        self.assertEqual(int(ev["canonical_total"]), 3)
        for tname, tres in ev["trials"].items():
            self.assertEqual(
                float(tres["tether_peak_tension_n"]),
                0.0,
                f"Non-zero tether on {tname}: {tres}",
            )
            self.assertEqual(
                int(tres["racket_floor_scrapes"]),
                0,
                f"Racket scrape on {tname}: {tres}",
            )
            self.assertEqual(
                int(tres["non_rubber_floor_contacts"]),
                0,
                f"Non-rubber floor contact on {tname}: {tres}",
            )

        parity = ra.verify_recurrent_policy_parity(pol, seq_steps=16)
        self.assertTrue(parity["passed"], f"Tennis live parity failed: {parity}")
        self.assertLess(float(parity["max_abs_diff_stdlib_vs_numpy"]), 1e-5)


if __name__ == "__main__":
    unittest.main()
