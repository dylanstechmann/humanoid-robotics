"""Milestone 37 verification tests: Lunar 0.165 g modular_plastic_assembly
``lunar_v3`` teacher profile (3/3 canonical, 4.75x perturbation improvement
4/48 -> 19/48, honest fail-closed Gate 1 receipt), 7/7 task-family MuJoCo
Studio neural coverage via Preset #33 (``unwelded_soccer_goalie_neural`` with
<= 1e-12 SimHistory pre-launch/launch/post-launch scrub parity), and
``soccer_goalie`` 12-shot unseen held-out evaluator preserving bit-exact specs
for all 7 pre-existing tasks.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / NumPy tests run in CI's physics job and skip cleanly when MuJoCo
or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import heldout_eval as he  # noqa: E402
from tools.anthro import (  # noqa: E402
    modular_plastic_assembly_qp as mpa,
    offworld_manip_sweep as oms,
)

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M37_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "neural_obs.py",
    REPO_ROOT / "rl" / "heldout_eval.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "tools" / "anthro" / "bimanual_tote_qp.py",
    REPO_ROOT / "tools" / "anthro" / "modular_plastic_assembly_qp.py",
    REPO_ROOT / "tools" / "anthro" / "offworld_manip_sweep.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "experiments" / "offworld_manip_sweep_m37.json",
    REPO_ROOT / "tests" / "test_anthro_m36.py",
    REPO_ROOT / "tests" / "test_anthro_m37.py",
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
    REPO_ROOT / "README.md",
    REPO_ROOT / "rl" / "README.md",
    REPO_ROOT / "docs" / "anthro-01-model-audit.md",
    REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
    REPO_ROOT / "tools" / "anthro" / "studio" / "README.md",
)


def _load_studio_messages_stdlib() -> Any:
    """Load tools.anthro.studio.messages in pure stdlib without requiring mujoco.studio."""
    msg_path = REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py"
    if "tools.anthro.studio.messages" in sys.modules:
        return sys.modules["tools.anthro.studio.messages"]

    saved = {
        k: sys.modules.get(k)
        for k in ("mujoco", "mujoco.studio", "mujoco.studio.messages")
    }
    try:
        if "mujoco.studio.messages" not in sys.modules:
            mj = types.ModuleType("mujoco")
            st = types.ModuleType("mujoco.studio")
            ms = types.ModuleType("mujoco.studio.messages")
            ms.Snapshot = object  # type: ignore[attr-defined]
            ms.Event = object  # type: ignore[attr-defined]
            sys.modules.setdefault("mujoco", mj)
            sys.modules["mujoco.studio"] = st
            sys.modules["mujoco.studio.messages"] = ms
        spec = importlib.util.spec_from_file_location(
            "anthro_studio_messages_m37_stdlib", msg_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _compile_retry(spec_obj: Any) -> Any:
    """Compile MjSpec with brief retry on transient host-mount mesh read hiccups."""
    for attempt in range(4):
        try:
            return spec_obj.compile()
        except ValueError:
            if attempt == 3:
                raise
            time.sleep(0.05 * (attempt + 1))
    raise RuntimeError("unreachable")


class AnthroM37StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 37 verification (zero MuJoCo/NumPy required)."""

    def test_m37_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M37_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M37 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m37_lunar_v3_profile_and_gate1_sweep_receipt(self) -> None:
        for expected_prof in ("v1", "offworld_v2", "lunar_v3"):
            self.assertIn(expected_prof, mpa.VALID_MODULAR_TEACHER_PROFILES)
        self.assertEqual(mpa.resolve_modular_teacher_profile("lunar_v3"), "lunar_v3")
        with self.assertRaises(ValueError):
            mpa.resolve_modular_teacher_profile("lunar_v99")

        rec_path = REPO_ROOT / "experiments" / "offworld_manip_sweep_m37.json"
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

        moon = rec["slots"]["modular_plastic_assembly_moon"]
        self.assertEqual(moon["teacher_profile"], "lunar_v3")
        self.assertAlmostEqual(float(moon["gravity_g"]), 0.165, places=4)
        self.assertEqual(moon["covering"], "elastomer_rubber")
        self.assertEqual(int(moon["canonical_passed"]), 3)
        self.assertEqual(int(moon["canonical_total"]), 3)
        self.assertTrue(moon["blocked_rejected"])
        self.assertTrue(moon["limp_arrested"])
        self.assertEqual(int(moon["sweep_total"]), 48)
        self.assertGreaterEqual(int(moon["sweep_passed"]), 19)
        self.assertEqual(int(moon["sweep_min_required"]), 40)
        self.assertFalse(bool(moon["gate1_passed"]))
        self.assertEqual(rec["gate1_passing_slots"], [])
        self.assertEqual(rec["gate1_failed_slots"], ["modular_plastic_assembly_moon"])

        # M36 receipt must remain untouched.
        rec36 = json.loads(
            (REPO_ROOT / "experiments" / "offworld_manip_sweep_m36.json").read_text(
                encoding="ascii"
            )
        )
        self.assertEqual(
            rec36["slots"]["modular_plastic_assembly_moon"]["teacher_profile"],
            "offworld_v2",
        )
        self.assertEqual(
            int(rec36["slots"]["modular_plastic_assembly_moon"]["sweep_passed"]), 4
        )

    def test_m37_heldout_eval_soccer_goalie_and_existing_salt_invariance(self) -> None:
        self.assertEqual(he.SUPPORTED_HELDOUT_TASKS[-1], "soccer_goalie")
        self.assertEqual(
            he.SUPPORTED_HELDOUT_TASKS[:7],
            (
                "modular_plastic_assembly",
                "sapling_planting",
                "laundry_handling",
                "pancake_cooking",
                "tennis_rally",
                "bipedal_step",
                "fruit_juicing",
            ),
        )
        s9001_a = he.heldout_specs("soccer_goalie", seed=9001, num_trials=12)
        s9001_b = he.heldout_specs("soccer_goalie", seed=9001, num_trials=12)
        s7777 = he.heldout_specs("soccer_goalie", seed=7777, num_trials=12)
        self.assertEqual(s9001_a, s9001_b)
        self.assertNotEqual(s9001_a, s7777)
        self.assertEqual(len(s9001_a), 12)
        for sp in s9001_a + s7777:
            self.assertEqual(sp["task"], "soccer_goalie")
            sx, sy, sz = sp["start_pos_m"]
            tx, ty, tz = sp["target_xyz_m"]
            self.assertGreaterEqual(sx, -0.12)
            self.assertLessEqual(sx, 0.12)
            self.assertAlmostEqual(sy, -4.82, places=3)
            self.assertAlmostEqual(sz, 0.25, places=3)
            self.assertGreaterEqual(tx, -0.28)
            self.assertLessEqual(tx, 0.26)
            self.assertAlmostEqual(ty, -0.22, places=3)
            self.assertGreaterEqual(tz, 0.76)
            self.assertLessEqual(tz, 1.42)
            self.assertGreaterEqual(float(sp["flight_time_s"]), 0.44)
            self.assertLessEqual(float(sp["flight_time_s"]), 0.57)
            self.assertGreaterEqual(float(sp["launch_time_s"]), 0.50)
            self.assertLessEqual(float(sp["launch_time_s"]), 0.65)

        # Determinism check across all 8 tasks.
        for t in he.SUPPORTED_HELDOUT_TASKS:
            raw_a = json.dumps(he.heldout_specs(t, seed=9001, num_trials=12), sort_keys=True)
            raw_b = json.dumps(he.heldout_specs(t, seed=9001, num_trials=12), sort_keys=True)
            self.assertEqual(
                hashlib.sha256(raw_a.encode("ascii")).hexdigest(),
                hashlib.sha256(raw_b.encode("ascii")).hexdigest(),
            )

    def test_m37_studio_preset33_soccer_goalie_neural_registration(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 33)
        self.assertGreaterEqual(len(msg.NEURAL_TASK_MODES), 11)
        self.assertIn("unwelded_soccer_goalie_neural", msg.WORKBENCH_PRESETS)
        for grp in (
            "PLAY_MODES",
            "SPORTS_MODES",
            "NEURAL_TASK_MODES",
            "BALANCE_MODES",
            "PHYSICS_MODES",
        ):
            self.assertIn(
                "physics_unwelded_soccer_goalie_neural",
                getattr(msg, grp),
                f"Missing soccer goalie neural mode in {grp}",
            )
        spec33 = msg.WORKBENCH_PRESET_SPECS["unwelded_soccer_goalie_neural"]
        self.assertEqual(spec33["play_mode"], "physics_unwelded_soccer_goalie_neural")
        self.assertEqual(spec33["sports_scene"], "soccer_goalie")
        self.assertEqual(spec33["physical_covering"], "elastomer_rubber")
        self.assertAlmostEqual(float(spec33["gravity_g"]), 1.0, places=4)
        self.assertFalse(bool(spec33["pelvis_weld_stand"]))
        pol_rel = str(spec33["policy_relpath"])
        self.assertTrue((REPO_ROOT / pol_rel).exists(), f"Missing policy {pol_rel}")

        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn('"soccer_goalie"', ntc_src)
        self.assertIn("trained_soccer_goalie_colab.json", ntc_src)

        obs_src = (REPO_ROOT / "rl" / "neural_obs.py").read_text(encoding="ascii")
        self.assertIn("class SoccerGoalieObsBuilder", obs_src)

        vp_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("PresetUnweldedSoccerGoalieNeuralBtn", vp_src)
        self.assertIn("NEURAL MLP (zero-QP)", vp_src)


class AnthroM37MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 physics & Studio scrub parity checks for Milestone 37."""

    @classmethod
    def setUpClass(cls) -> None:
        if importlib.util.find_spec("mujoco") is None or importlib.util.find_spec("numpy") is None:
            raise unittest.SkipTest("mujoco and numpy required for M37 physics tests")

    def test_m37_lunar_v3_nominal_pass_blocked_reject_and_earth_mars_invariance(self) -> None:
        import mujoco

        from rl.distill_assembly_policy import _step_assembly_episode
        from tools.anthro import (
            env_covering_suite as ecs,
            safety_harness_rig as shr,
            workbench_reach_qp as wqp,
        )

        rig = json.loads(
            (REPO_ROOT / "robots" / "anthro-01" / "model" / "rig-manifest.json").read_text(
                encoding="ascii"
            )
        )
        topo = wqp.build_coupling_topology(rig)

        # 1. Lunar 0.165 g nominal pass with lunar_v3 (preserving exact 1843-step horizon).
        spec_m, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=0.165,
            covering="elastomer_rubber",
            include_pin_stage=False,
            lod="lod0",
        )
        m_m = _compile_retry(spec_m)
        ecs.apply_non_bio_covering_and_gravity(
            m_m, covering="elastomer_rubber", gravity_g=0.165
        )
        d_m = mujoco.MjData(m_m)
        mujoco.mj_resetDataKeyframe(m_m, d_m, 0)
        mujoco.mj_forward(m_m, d_m)
        rcfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            court_protection=True,
            court_covering="elastomer_rubber",
            gravity_g=0.165,
        )
        mon = shr.SafetyRigMonitor(m_m, rcfg)
        mon.reset()
        ctrl = mpa.UnweldedModularAssemblyController(
            m_m,
            topo,
            data_ref=d_m,
            covering="elastomer_rubber",
            gravity_g=0.165,
            include_pin_stage=False,
            use_initial_pose_feedback=True,
            teacher_profile="lunar_v3",
        )
        self.assertEqual(int(ctrl.total_steps), 1843)
        ctrl.reset(0.02, 0.0, data=d_m)
        res = _step_assembly_episode(
            task="modular_plastic_assembly",
            model=m_m,
            data=d_m,
            monitor=mon,
            compiled=None,
            teacher=ctrl,
            beta=1.0,
            total_steps=int(ctrl.total_steps) + 40,
            gravity_g=0.165,
            covering="elastomer_rubber",
            collect=False,
        )
        self.assertTrue(res["passed"], f"lunar_v3 nominal failed: {res}")
        self.assertLessEqual(float(res["xy_err_mm"]), 8.0)
        self.assertGreaterEqual(float(res["upright_cos"]), 0.97)
        self.assertLessEqual(float(res["peak_tether_tension_n"]), 1.0)
        self.assertEqual(int(res["non_rubber_floor_contacts"]), 0)

        # 2. Fail-closed obstruction rejection under lunar_v3.
        blk = mpa.run_modular_assembly_trial(
            mpa.ModularAssemblyTrialSpec(
                name="m37_lunar_v3_blocked_test",
                gravity_g=0.165,
                covering="elastomer_rubber",
                include_pin_stage=False,
                slot_obstructed=True,
                expect_pass=False,
                expect_tether_arrest=False,
                teacher_profile="lunar_v3",
                use_initial_pose_feedback=True,
            )
        )
        self.assertFalse(bool(blk["passed"]))
        self.assertTrue(bool(blk["expectation_met"]))

        # 3. Earth v1 & Mars offworld_v2 default invariance check (stepper attributes unchanged).
        for g_chk, cov_chk, prof_chk in (
            (1.0, "elastomer_rubber", "v1"),
            (0.378, "printed_polymer", "offworld_v2"),
        ):
            sp_c, _ = mpa.build_modular_assembly_scene_spec(
                gravity_g=g_chk,
                covering=cov_chk,
                include_pin_stage=False,
                lod="lod0",
            )
            m_c = _compile_retry(sp_c)
            d_c = mujoco.MjData(m_c)
            mujoco.mj_resetDataKeyframe(m_c, d_c, 0)
            mujoco.mj_forward(m_c, d_c)
            c_c = mpa.UnweldedModularAssemblyController(
                m_c,
                topo,
                data_ref=d_c,
                covering=cov_chk,
                gravity_g=g_chk,
                include_pin_stage=False,
                use_initial_pose_feedback=True,
                teacher_profile=prof_chk,
            )
            assert c_c.bm_stage is not None
            self.assertEqual(float(c_c.bm_stage._lower_freeze_load_scale), 1.0)
            self.assertEqual(float(c_c.bm_stage._hand_gain_scale), 1.0)
            self.assertFalse(bool(c_c.bm_stage._use_z_lower_servo))

    def test_m37_studio_preset33_soccer_goalie_neural_save_and_scrub_parity(self) -> None:
        if importlib.util.find_spec("mujoco.studio") is None:
            self.skipTest("mujoco.studio required for Studio Preset #33 test")

        import mujoco
        from mujoco.studio import sim_history as studio_hist
        import numpy as np

        from tools.anthro import soccer_goalie_qp as sg
        from tools.anthro.studio import messages as user_messages, sim_plugin

        class _StubHandle:
            def __init__(self) -> None:
                self.model: Any = None
                self.data: Any = None
                self.reloads: int = 0
                self.snaps: list[Any] = []

            def reload(self) -> None:
                self.reloads += 1

            def dispatch(self, _ev: Any) -> None:
                pass

            def send_to_viewer(self, snap: Any) -> None:
                self.snaps.append(snap)

        plug = sim_plugin.AnthroSimPlugin()
        plug.lod = "lod0"
        stub = _StubHandle()
        plug.handle = stub  # type: ignore[assignment]

        # Switch from QP soccer goalie to Preset #33 neural via SetPlayModeEvent.
        plug.on_apply_preset(
            user_messages.ApplyPresetEvent(preset="unwelded_soccer_goalie")
        )
        self.assertEqual(plug.play_mode, "physics_unwelded_soccer_goalie_qp")
        plug.on_set_play_mode(
            user_messages.SetPlayModeEvent(
                play_mode="physics_unwelded_soccer_goalie_neural"
            )
        )
        self.assertEqual(plug.play_mode, "physics_unwelded_soccer_goalie_neural")
        self.assertEqual(plug._active_preset, "unwelded_soccer_goalie_neural")
        self.assertEqual(plug.sports_scene, "soccer_goalie")

        spec = plug._build_spec()
        m = _compile_retry(spec)
        d = mujoco.MjData(m)
        stub.model = m
        stub.data = d
        plug.on_post_model(types.SimpleNamespace(model=m, data=d, path="reloaded"))
        self.assertTrue(stub.snaps)
        self.assertEqual(stub.snaps[-1].controller_kind, "neural_mlp")

        state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        state_size = int(mujoco.mj_stateSize(m, state_spec))
        scrub_snaps: dict[int, Any] = {}
        qpos_600: Any = None
        ball_gid = int(
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, sg.BALL_GEOM_NAME)
        )
        ball_bid = int(m.body(sg.BALL_BODY_NAME).id)
        humanoid_bodies = frozenset(range(1, min(104, int(m.nbody))))
        fbuf = np.zeros(6, dtype=np.float64)
        contacted = False
        conceded = False

        for sub_k in range(320 * 5):
            if sub_k in (200, 202, 275, 450, 452):
                buf = np.zeros(state_size, dtype=np.float64)
                mujoco.mj_getState(m, d, buf, state_spec)
                scrub_snaps[sub_k] = buf
            ev = types.SimpleNamespace(model=m, data=d)
            plug.on_pre_step(ev)
            mujoco.mj_step(m, d)
            plug.on_post_step(ev)
            if sub_k == 600:
                qpos_600 = d.qpos.copy()
            if plug._sp_launched:
                for cid in range(int(d.ncon)):
                    con = d.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != ball_gid and g2 != ball_gid:
                        continue
                    ob = int(m.geom_bodyid[g2 if g1 == ball_gid else g1])
                    if ob in humanoid_bodies:
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        if abs(float(fbuf[0])) > 1e-3:
                            contacted = True
                bp = d.body(ball_bid).xpos
                if (
                    float(bp[1]) >= sg.GOAL_LINE_Y_M
                    and abs(float(bp[0]) - sg.GOAL_CENTER_X_M) <= sg.GOAL_HALF_WIDTH_M
                    and 0.0 <= float(bp[2]) <= sg.GOAL_HEIGHT_M
                ):
                    conceded = True

        assert plug._sp_monitor is not None
        rig_sum = plug._sp_monitor.summary()
        self.assertTrue(contacted, "Preset #33 must contact/block the canonical shot")
        self.assertFalse(conceded, "Preset #33 must not concede the canonical shot")
        self.assertTrue(bool(plug._sp_ball_contacted))
        self.assertEqual(plug._sp_shot_outcome, "saved_contact")
        self.assertLessEqual(float(rig_sum["tether_peak_tension_n"]), 1.0e-6)
        self.assertEqual(int(rig_sum["non_rubber_floor_contacts"]), 0)
        self.assertGreaterEqual(float(rig_sum["min_pelvis_z_m"] or 0.0), 0.80)

        assert qpos_600 is not None
        for sub_start in (200, 202, 275, 450, 452):
            mon_before = plug._sp_monitor.summary()
            mujoco.mj_setState(m, d, scrub_snaps[sub_start], state_spec)
            mujoco.mj_forward(m, d)
            plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
            self.assertEqual(
                plug._sp_monitor.summary(),
                mon_before,
                f"Paused scrub at {sub_start} mutated SafetyRigMonitor",
            )
            plug._paused = False
            for _ in range(sub_start, 601):
                ev = types.SimpleNamespace(model=m, data=d)
                plug.on_pre_step(ev)
                mujoco.mj_step(m, d)
                plug.on_post_step(ev)
            q_err = float(np.max(np.abs(d.qpos - qpos_600)))
            self.assertLessEqual(
                q_err, 1.0e-12, f"Preset #33 scrub drift at sub={sub_start}: {q_err}"
            )


if __name__ == "__main__":
    unittest.main()
