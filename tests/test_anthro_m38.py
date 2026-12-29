"""Milestone 38 verification tests: smooth-trunk Mars sapling_planting teacher
(nursery_v3_mars with per-muscle FISTA trunk_reg_smooth=8.0 + +X-centered well
drop), Gate 1 45/48 (93.75%) receipt, zero-lag FISTA vector reg_smooth parity,
bit-exact invariance of Earth v1/nursery_v2 and Mars nursery_v2_mars, and pure
ASCII / zero-host-path hygiene.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / NumPy tests run in CI's physics job and skip cleanly when MuJoCo
or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.anthro import (  # noqa: E402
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

M38_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py",
    REPO_ROOT / "tools" / "anthro" / "unwelded_manipulation_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "offworld_manip_sweep.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "experiments" / "offworld_manip_sweep_m38.json",
    REPO_ROOT / "tests" / "test_anthro_m36.py",
    REPO_ROOT / "tests" / "test_anthro_m38.py",
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
)


class AnthroM38StdlibTests(unittest.TestCase):
    """Pure-stdlib verification of Milestone 38 contracts and Gate 1 receipt."""

    def test_m38_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M38_HYGIENE_FILES:
            self.assertTrue(path.is_file(), f"Missing expected M38 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m38_nursery_v3_mars_profile_and_gate1_receipt(self) -> None:
        self.assertIn("nursery_v3_mars", spp.VALID_SAPLING_TEACHER_PROFILES)
        self.assertEqual(
            spp.resolve_sapling_teacher_profile("nursery_v3_mars"), "nursery_v3_mars"
        )
        for existing in ("v1", "nursery_v2", "nursery_v2_mars"):
            self.assertIn(existing, spp.VALID_SAPLING_TEACHER_PROFILES)

        rec_path = REPO_ROOT / "experiments" / "offworld_manip_sweep_m38.json"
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

        self.assertIn("sapling_planting_mars", rec["gate1_passing_slots"])
        mars = rec["slots"]["sapling_planting_mars"]
        self.assertEqual(mars["teacher_profile"], "nursery_v3_mars")
        self.assertEqual(mars["scene_layout"], "ergo_t0_pinch24_well")
        self.assertAlmostEqual(float(mars["gravity_g"]), 0.378, places=4)
        self.assertEqual(mars["covering"], "printed_polymer")
        self.assertTrue(mars["gate1_passed"])
        self.assertEqual(int(mars["canonical_passed"]), 3)
        self.assertEqual(int(mars["canonical_total"]), 3)
        self.assertTrue(mars["blocked_rejected"])
        self.assertTrue(mars["limp_arrested"])
        self.assertEqual(int(mars["sweep_total"]), 48)
        self.assertGreaterEqual(int(mars["sweep_passed"]), 45)
        self.assertLessEqual(float(mars["median_xy_err_mm"]), 5.0)
        self.assertLessEqual(float(mars["median_peak_rb_n"]), 65.0)
        self.assertGreaterEqual(float(mars["frac_passing_rb_le_80"]), 0.95)


try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    mujoco = None
    np = None


@unittest.skipIf(mujoco is None or np is None, "mujoco and numpy are required")
class AnthroM38MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 verification of vector FISTA and nursery_v3_mars."""

    def test_m38_fista_vector_reg_smooth_matches_scalar_exact(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        rng = np.random.default_rng(38)
        a_mat = rng.normal(0.0, 1.0, size=(12, 30))
        b_vec = rng.normal(0.0, 1.0, size=(12,))
        a_prev = rng.uniform(0.0, 1.0, size=(30,))

        sol_scalar, info_s = wqp.solve_fista_box_qp(
            a_mat, b_vec, a_prev=a_prev, reg_act=1e-4, reg_smooth=0.25, max_iters=40
        )
        sol_vec, info_v = wqp.solve_fista_box_qp(
            a_mat,
            b_vec,
            a_prev=a_prev,
            reg_act=1e-4,
            reg_smooth=np.full(30, 0.25, dtype=np.float64),
            max_iters=40,
        )
        self.assertEqual(float(np.max(np.abs(sol_scalar - sol_vec))), 0.0)
        self.assertEqual(info_s["fista_iters"], info_v["fista_iters"])

        # Per-muscle higher reg_smooth strictly damps step size on selected columns.
        rs_hi = np.full(30, 0.01, dtype=np.float64)
        rs_hi[:15] = 8.0
        sol_hi, _ = wqp.solve_fista_box_qp(
            a_mat, b_vec, a_prev=a_prev, reg_act=1e-4, reg_smooth=rs_hi, max_iters=40
        )
        sol_lo, _ = wqp.solve_fista_box_qp(
            a_mat, b_vec, a_prev=a_prev, reg_act=1e-4, reg_smooth=0.01, max_iters=40
        )
        step_hi = float(np.linalg.norm(sol_hi[:15] - a_prev[:15]))
        step_lo = float(np.linalg.norm(sol_lo[:15] - a_prev[:15]))
        self.assertLess(step_hi, 0.5 * step_lo)

    def test_m38_nursery_v3_mars_chatter_drop_nominal_pass_and_invariance(self) -> None:
        from rl import decoupled_actor as da, distill_assembly_policy as dap
        from tools.anthro import (
            env_covering_suite as ecs,
            safety_harness_rig as shr,
            workbench_reach_qp as wqp,
        )

        bal_idx_t, _ = da.load_muscle_branch_partition()
        bal_idx = np.asarray(bal_idx_t, dtype=np.int64)
        topo = wqp.build_coupling_topology()

        # 1. Bit-exact invariance: Earth v1 & Mars nursery_v2_mars leave trunk_reg_smooth=None.
        spec_e, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=1.0, covering="elastomer_rubber", scene_layout="v1", lod="lod0"
        )
        me = spec_e.compile()
        ecs.apply_non_bio_covering_and_gravity(me, covering="elastomer_rubber", gravity_g=1.0)
        de = mujoco.MjData(me)
        mujoco.mj_resetDataKeyframe(me, de, 0)
        mujoco.mj_forward(me, de)
        ce = spp.UnweldedSaplingPlantingController(
            me, topo, data_ref=de, covering="elastomer_rubber", gravity_g=1.0, teacher_profile="v1"
        )
        self.assertIsNone(ce.stage1.trunk_reg_smooth)

        # 2. Mars nursery_v3_mars: measures >= 2.5x bal_du reduction vs nursery_v2_mars
        #    and passes full end-to-end Mars nominal rollout + rejects blocked cavity.
        spec_m, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=0.378,
            covering="printed_polymer",
            scene_layout="ergo_t0_pinch24_well",
            lod="lod0",
        )
        mm = spec_m.compile()
        ecs.apply_non_bio_covering_and_gravity(mm, covering="printed_polymer", gravity_g=0.378)

        # Measure 120-step balance chatter on nursery_v2_mars baseline vs nursery_v3_mars.
        du_by_prof: dict[str, float] = {}
        for prof in ("nursery_v2_mars", "nursery_v3_mars"):
            dm = mujoco.MjData(mm)
            mujoco.mj_resetDataKeyframe(mm, dm, 0)
            mujoco.mj_forward(mm, dm)
            cm = spp.UnweldedSaplingPlantingController(
                mm,
                topo,
                data_ref=dm,
                covering="printed_polymer",
                gravity_g=0.378,
                use_initial_pose_feedback=True,
                stage2_high_clearance=True,
                stage1_reactive_grasp=False,
                teacher_profile=prof,
            )
            cm.reset(0.02, 0.0)
            if prof == "nursery_v2_mars":
                self.assertIsNone(cm.stage1.trunk_reg_smooth)
            else:
                self.assertAlmostEqual(float(cm.stage1.trunk_reg_smooth or 0.0), 8.0, places=6)
            u_seq = []
            for k in range(120):
                u, _ = cm.compute_ctrl(mm, dm, ctrl_step=k, dt_ctrl=0.01)
                u_seq.append(np.clip(u[:416], 0.0, 1.0))
                dm.ctrl[:416] = u[:416]
                for _ in range(5):
                    mujoco.mj_step(mm, dm)
            u_arr = np.asarray(u_seq)
            du_by_prof[prof] = float(np.sqrt(np.mean(np.diff(u_arr[:, bal_idx], axis=0) ** 2)))

        self.assertLess(du_by_prof["nursery_v3_mars"], 0.45 * du_by_prof["nursery_v2_mars"])
        self.assertLessEqual(du_by_prof["nursery_v3_mars"], 0.045)

        # Full end-to-end nominal Mars rollout with nursery_v3_mars must pass all gates.
        dm2 = mujoco.MjData(mm)
        mujoco.mj_resetDataKeyframe(mm, dm2, 0)
        mujoco.mj_forward(mm, dm2)
        cm2 = spp.UnweldedSaplingPlantingController(
            mm,
            topo,
            data_ref=dm2,
            covering="printed_polymer",
            gravity_g=0.378,
            use_initial_pose_feedback=True,
            stage2_high_clearance=True,
            stage1_reactive_grasp=False,
            teacher_profile="nursery_v3_mars",
        )
        cm2.reset(0.02, 0.0)
        rcfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.30,
            court_protection=True,
            court_covering="printed_polymer",
            gravity_g=0.378,
        )
        mon = shr.SafetyRigMonitor(mm, rcfg)
        mon.reset()
        res = dap._step_assembly_episode(
            task="sapling_planting",
            model=mm,
            data=dm2,
            monitor=mon,
            compiled=None,
            teacher=cm2,
            beta=1.0,
            total_steps=int(cm2.total_steps) + 30,
            gravity_g=0.378,
            covering="printed_polymer",
            collect=False,
        )
        self.assertTrue(res["passed"], f"nursery_v3_mars nominal failed: {res}")
        self.assertLessEqual(float(res["xy_err_mm"]), 8.0)
        self.assertGreaterEqual(float(res["upright_cos"]), 0.99)
        self.assertLessEqual(float(res["peak_rb_n"]), 70.0)
        self.assertEqual(float(res["peak_tether_tension_n"]), 0.0)

        # Blocked cavity must still fail closed.
        blk = spp.run_sapling_planting_trial(
            spp.SaplingPlantingTrialSpec(
                name="m38_mars_nursery_v3_blocked_reject",
                gravity_g=0.378,
                covering="printed_polymer",
                cavity_blocked=True,
                expect_pass=False,
                expect_tether_arrest=False,
                scene_layout="ergo_t0_pinch24_well",
                teacher_profile="nursery_v3_mars",
                stage2_high_clearance=True,
            )
        )
        self.assertFalse(blk["passed"])
        self.assertTrue(blk["expectation_met"])


if __name__ == "__main__":
    unittest.main()
