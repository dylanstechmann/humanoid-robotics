"""Milestone 26 verification tests: physics-informed ML utilities, Track A adaptive
teachers & held-out extensions, promoted Moon (0.165 g) zero-QP bipedal GRU, Studio
lunar neural preset scrub/resume parity, and 11-clip showcase bundle validation.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / Gymnasium / Studio tests run in CI's physics job and skip cleanly
when MuJoCo or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import heldout_eval as he, physics_ml_utils as pmu  # noqa: E402
from tools.anthro import promote_recurrent_policy as prp  # noqa: E402

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M26_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "physics_ml_utils.py",
    REPO_ROOT / "rl" / "recurrent_actor.py",
    REPO_ROOT / "rl" / "heldout_eval.py",
    REPO_ROOT / "rl" / "neural_obs.py",
    REPO_ROOT / "rl" / "distill_qp_policy.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "distill_sports_policy.py",
    REPO_ROOT / "tools" / "anthro" / "promote_recurrent_policy.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "tools" / "anthro" / "pancake_cooking_qp.py",
    REPO_ROOT / "tools" / "anthro" / "modular_plastic_assembly_qp.py",
    REPO_ROOT / "tools" / "anthro" / "fruit_juicing_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m26.py",
)


def _load_studio_messages_stdlib() -> types.ModuleType:
    """Import studio/messages.py using a minimal stdlib stub when mujoco.studio is absent."""
    stub_added: list[str] = []
    if (
        importlib.util.find_spec("mujoco") is None
        or importlib.util.find_spec("mujoco.studio") is None
    ):
        m_root = sys.modules.get("mujoco") or types.ModuleType("mujoco")
        m_st = types.ModuleType("mujoco.studio")
        m_msg = types.ModuleType("mujoco.studio.messages")

        class _Base:
            pass

        m_msg.Event = _Base
        m_msg.Snapshot = _Base
        m_st.messages = m_msg
        m_root.studio = m_st
        for name, mod in (
            ("mujoco", m_root),
            ("mujoco.studio", m_st),
            ("mujoco.studio.messages", m_msg),
        ):
            if name not in sys.modules:
                sys.modules[name] = mod
                stub_added.append(name)
    try:
        spec = importlib.util.spec_from_file_location(
            "_anthro_m26_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m26_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m26_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM26StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 26 tests: physics-ML math, held-out specs, Moon GRU, Studio."""

    def test_m26_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M26_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M26 file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_physics_ml_utils_analytical_solvers_stdlib(self) -> None:
        kin = pmu.compute_pancake_flip_kinematics(
            drop_height_m=0.14,
            initial_vz_mps=0.60,
            gravity_mps2=9.81,
        )
        self.assertGreater(kin["airtime_s"], 0.20)
        self.assertGreater(kin["required_omega_radps"], 5.0)
        self.assertAlmostEqual(kin["drop_height_m"], 0.14, places=5)

        earth = pmu.compute_froude_gravity_cadence(gravity_g=1.0)
        mars = pmu.compute_froude_gravity_cadence(gravity_g=0.378)
        moon = pmu.compute_froude_gravity_cadence(gravity_g=0.165)
        self.assertAlmostEqual(earth["cadence_scale"], 1.0, places=5)
        self.assertGreater(mars["cadence_scale"], earth["cadence_scale"])
        self.assertGreater(moon["cadence_scale"], mars["cadence_scale"])
        self.assertLess(moon["static_torque_scale"], earth["static_torque_scale"])
        self.assertGreater(moon["scaled_period_s"], earth["scaled_period_s"])

        in_margin = pmu.compute_zmp_margin_2d(
            com_xy=(0.0, 0.0),
            com_acc_xy=(0.0, 0.0),
            com_z_m=0.92,
            support_x_bounds=(-0.12, 0.12),
            support_y_bounds=(-0.10, 0.10),
        )
        self.assertGreater(in_margin["min_margin_m"], 0.09)

        out_margin = pmu.compute_zmp_margin_2d(
            com_xy=(0.0, 0.0),
            com_acc_xy=(3.5, 0.0),
            com_z_m=0.92,
            support_x_bounds=(-0.12, 0.12),
            support_y_bounds=(-0.10, 0.10),
        )
        self.assertLess(out_margin["min_margin_m"], 0.0)

    def test_heldout_eval_fruit_juicing_and_multigravity_specs(self) -> None:
        self.assertIn("fruit_juicing", he.SUPPORTED_HELDOUT_TASKS)
        self.assertGreaterEqual(len(he.SUPPORTED_HELDOUT_TASKS), 7)
        fj_a = he.heldout_specs("fruit_juicing", seed=9001, num_trials=12)
        fj_b = he.heldout_specs("fruit_juicing", seed=9001, num_trials=12)
        self.assertEqual(fj_a, fj_b)
        self.assertEqual(len(fj_a), 12)
        for item in fj_a:
            self.assertEqual(item["task"], "fruit_juicing")
            self.assertLessEqual(abs(item["dx_m"]), 0.003 + 1e-9)
            self.assertLessEqual(abs(item["dy_m"]), 0.003 + 1e-9)

        mg_a = he.multigravity_bipedal_specs(
            seed=9001, gravities=(1.0, 0.378, 0.165), trials_per_gravity=4
        )
        mg_b = he.multigravity_bipedal_specs(
            seed=9001, gravities=(1.0, 0.378, 0.165), trials_per_gravity=4
        )
        self.assertEqual(mg_a, mg_b)
        self.assertEqual(len(mg_a), 12)
        moon_pushes = [s["push_force_n"] for s in mg_a if abs(s["gravity_g"] - 0.165) < 1e-6]
        earth_pushes = [s["push_force_n"] for s in mg_a if abs(s["gravity_g"] - 1.0) < 1e-6]
        self.assertGreater(max(earth_pushes), 10.0)
        self.assertLess(max(moon_pushes), 5.0)
        self.assertGreater(max(moon_pushes), 1.0)

    def test_studio_messages_registers_lunar_neural_preset(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 26)
        self.assertIn("unwelded_lunar_step_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_lunar_step_neural", msg.PLAY_MODES)
        spec = msg.WORKBENCH_PRESET_SPECS["unwelded_lunar_step_neural"]
        self.assertEqual(spec["play_mode"], "physics_unwelded_lunar_step_neural")
        self.assertAlmostEqual(float(spec["gravity_g"]), 0.165, places=4)
        self.assertEqual(spec["physical_covering"], "none")
        self.assertFalse(spec["pelvis_weld_stand"])
        self.assertEqual(
            spec["policy_relpath"],
            "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
        )
        viewer_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("unwelded_lunar_step_neural", viewer_src)
        self.assertTrue(msg.is_bipedal_step_mode("physics_unwelded_lunar_step_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_lunar_step_neural"))
        self.assertIn("user_messages.is_bipedal_step_mode(", viewer_src)
        self.assertIn("user_messages.is_balance_mode(", viewer_src)

    def test_promoted_moon_gru_policy_fixture_and_11_clip_showcase(self) -> None:
        from rl import recurrent_actor as ra
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_moon_gru_colab.json"
        )
        fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_moon_gru_colab_parity_fixture.json"
        )
        self.assertTrue(pol_path.exists(), f"Missing promoted Moon GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing Moon GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(int(pol["obs_dim"]), 1515)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(pol["task_family"], "locomotion")
        self.assertTrue(pol["simulation_only"])
        self.assertFalse(pol["physical_operation_authorized"])
        self.assertFalse(pol["manufacturing_release"])
        self.assertFalse(pol["protective_functions_qualified"])
        self.assertFalse(pol["wood_used"])
        self.assertFalse(pol["bioprinted_skin_used"])

        fix = json.loads(fix_path.read_text(encoding="ascii"))
        replay_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
        self.assertLess(replay_err, 1e-5)

        # Verify M24/M25 promoted policies remain intact alongside Moon GRU.
        for rel in (
            "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
            "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
            "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
            "robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json",
        ):
            self.assertTrue((REPO_ROOT / rel).exists(), f"Promoted policy missing: {rel}")

        raw_sc = esc.DEFAULT_SHOWCASE_PATH.read_bytes()
        sc_sum = esc.validate_showcase_clips_bundle(
            json.loads(raw_sc.decode("ascii")),
            raw_bytes=len(raw_sc),
            raw_text=raw_sc.decode("ascii"),
        )
        self.assertTrue(sc_sum["valid"])
        self.assertGreaterEqual(sc_sum["clip_count"], 11)
        self.assertLessEqual(sc_sum["size_bytes"], esc.MAX_BUNDLE_BYTES)
        self.assertIn("bipedal_step_moon_gru", sc_sum["clips"])
        self.assertTrue(sc_sum["clips"]["bipedal_step_moon_gru"]["passed"])
        self.assertEqual(
            sc_sum["clips"]["bipedal_step_moon_gru"]["controller_type"],
            "neural_decoupled_gru",
        )

    def test_adaptive_teachers_default_opt_in_and_torque_loss_hooks(self) -> None:
        for rel in (
            "tools/anthro/pancake_cooking_qp.py",
            "tools/anthro/modular_plastic_assembly_qp.py",
            "tools/anthro/fruit_juicing_qp.py",
            "tools/anthro/sapling_planting_qp.py",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="ascii")
            self.assertIn(
                "use_initial_pose_feedback: bool = False",
                src,
                f"{rel} must default use_initial_pose_feedback=False to preserve canonical M22/M23",
            )
        for rel in (
            "rl/recurrent_actor.py",
            "rl/distill_qp_policy.py",
            "rl/distill_domestic_policy.py",
            "rl/distill_assembly_policy.py",
            "rl/distill_sports_policy.py",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="ascii")
            self.assertIn("torque_loss_weight", src, f"{rel} missing torque_loss_weight")
        prp_src = (REPO_ROOT / "tools" / "anthro" / "promote_recurrent_policy.py").read_text(
            encoding="ascii"
        )
        self.assertIn("--gravity-g", prp_src)


class AnthroM26PhysicsAndStudioTests(unittest.TestCase):
    """MuJoCo 4.1.0 physics-ML operator, obs builder, and Moon GRU Studio tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.has_mujoco = (
            importlib.util.find_spec("mujoco") is not None
            and importlib.util.find_spec("numpy") is not None
        )

    def test_muscle_torque_operator_unit_rms_and_shapes(self) -> None:
        if not self.has_mujoco:
            self.skipTest("mujoco/numpy not installed")
        import mujoco
        import numpy as np

        from rl.export_policy import DEFAULT_PHYSICS_XML_PATH

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML_PATH))
        ops = pmu.build_muscle_torque_operator(model)
        bal_op = ops["bal_op"]
        man_op = ops["man_op"]
        self.assertEqual(bal_op.shape[0], 290)
        self.assertEqual(man_op.shape[0], 126)
        self.assertGreater(bal_op.shape[1], 10)
        self.assertGreater(man_op.shape[1], 10)
        self.assertTrue(np.all(np.isfinite(bal_op)))
        self.assertTrue(np.all(np.isfinite(man_op)))
        # Unit-RMS scaling check on random unit-variance activations
        rng = np.random.default_rng(26)
        u_b = rng.standard_normal((128, 290)).astype(np.float32)
        u_m = rng.standard_normal((128, 126)).astype(np.float32)
        ratio_b = float(np.mean((u_b @ bal_op) ** 2) / np.mean(u_b**2))
        ratio_m = float(np.mean((u_m @ man_op) ** 2) / np.mean(u_m**2))
        self.assertTrue(0.75 <= ratio_b <= 1.25, f"Unexpected bal_op RMS ratio {ratio_b}")
        self.assertTrue(0.75 <= ratio_m <= 1.25, f"Unexpected man_op RMS ratio {ratio_m}")

    def test_neural_obs_builders_m26_extensions(self) -> None:
        if not self.has_mujoco:
            self.skipTest("mujoco/numpy not installed")
        if importlib.util.find_spec("gymnasium") is None:
            self.skipTest("gymnasium not installed")
        import mujoco
        import numpy as np

        from rl import neural_obs
        from tools.anthro import (
            fruit_juicing_qp as fj,
            pancake_cooking_qp as pk,
            safety_harness_rig as shr,
            tennis_rally_qp as tr,
        )

        # Pancake griddle Z fix check
        spec_pk, _ = pk.build_pancake_cooking_scene_spec(lod="lod0")
        m_pk = spec_pk.compile()
        d_pk = mujoco.MjData(m_pk)
        mujoco.mj_resetDataKeyframe(m_pk, d_pk, 0)
        mujoco.mj_forward(m_pk, d_pk)
        ob_pk = neural_obs.make_task_obs_builder("pancake_cooking", m_pk, d_pk)
        o_pk = ob_pk.build(m_pk, d_pk, None, 0)
        self.assertEqual(o_pk.shape, (1531,))
        self.assertTrue(np.all(np.isfinite(o_pk)))
        # Place pancake onto the griddle surface (Z = 0.885 + 0.0095 = 0.8945 m)
        # and verify side_a_s accumulates (regression test for M26 griddle Z fix).
        pk_jid = int(mujoco.mj_name2id(m_pk, mujoco.mjtObj.mjOBJ_JOINT, "pancake_freejoint"))
        pk_qadr = int(m_pk.jnt_qposadr[pk_jid])
        d_pk.qpos[pk_qadr : pk_qadr + 3] = [
            pk.GRIDDLE_CENTER_XY[0],
            pk.GRIDDLE_CENTER_XY[1],
            pk.GRIDDLE_SURFACE_Z + pk.PANCAKE_HALF_H_M,
        ]
        d_pk.qpos[pk_qadr + 3 : pk_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(m_pk, d_pk)
        d_pk.time += 0.10
        ob_pk.build(m_pk, d_pk, None, 10)
        self.assertGreater(ob_pk.side_a_s, 0.05)

        # Fruit juicing obs builder
        spec_fj, _ = fj.build_fruit_juicing_scene_spec(lod="lod0")
        m_fj = spec_fj.compile()
        d_fj = mujoco.MjData(m_fj)
        mujoco.mj_resetDataKeyframe(m_fj, d_fj, 0)
        mujoco.mj_forward(m_fj, d_fj)
        ob_fj = neural_obs.make_task_obs_builder("fruit_juicing", m_fj, d_fj)
        o_fj = ob_fj.build(m_fj, d_fj, None, 0)
        self.assertEqual(o_fj.shape, (1531,))
        self.assertTrue(np.all(np.isfinite(o_fj)))
        st_fj = ob_fj.capture_state()
        ob_fj.restore_state(st_fj)

        # Tennis obs builder
        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=True,
            racket_weld_enabled=True,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        spec_tr, _ = tr.build_tennis_rally_scene_spec(rig_config=cfg, lod="lod0")
        m_tr = spec_tr.compile()
        shr.apply_safety_rig_runtime(m_tr, cfg)
        d_tr = mujoco.MjData(m_tr)
        mujoco.mj_resetDataKeyframe(m_tr, d_tr, 0)
        mujoco.mj_forward(m_tr, d_tr)
        mon_tr = shr.SafetyRigMonitor(m_tr, cfg)
        mon_tr.sample_substep(m_tr, d_tr)
        ob_tr = neural_obs.make_task_obs_builder("tennis_rally", m_tr, d_tr)
        o_tr = ob_tr.build(m_tr, d_tr, mon_tr, 0)
        self.assertEqual(o_tr.shape, (1531,))
        self.assertTrue(np.all(np.isfinite(o_tr)))

    def test_studio_lunar_neural_preset_scrub_resume_parity_and_rollout(self) -> None:
        if not self.has_mujoco:
            self.skipTest("mujoco/numpy not installed")
        import mujoco
        import numpy as np

        studio_dir = str(REPO_ROOT / "tools" / "anthro" / "studio")
        added_path = False
        if studio_dir not in sys.path:
            sys.path.insert(0, studio_dir)
            added_path = True

        stub_added: list[str] = []
        if importlib.util.find_spec("mujoco.studio") is None:
            m_st = types.ModuleType("mujoco.studio")
            m_msg = types.ModuleType("mujoco.studio.messages")
            m_plug = types.ModuleType("mujoco.studio.plugin")
            m_sim = types.ModuleType("mujoco.studio.sim")
            m_hist = types.ModuleType("mujoco.studio.sim_history")

            class _Base:
                pass

            class _Priority:
                USER = 0

            class _PauseState:
                UNPAUSED = 0
                PAUSED = 1

            class _SimPlugin:
                def send_if_changes(self, snap: object) -> None:
                    h = getattr(self, "handle", None)
                    if h is not None and callable(getattr(h, "send_to_viewer", None)):
                        h.send_to_viewer(snap)

            m_msg.Event = _Base
            m_msg.Snapshot = _Base
            m_msg.Priority = _Priority
            m_msg.handler = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
            for attr in (
                "LoadModelEvent",
                "PostModelEvent",
                "HotReloadEvent",
                "StepControlSnapshot",
                "SingleStepEvent",
                "StateEvent",
                "ResetEvent",
                "PreStepEvent",
                "StepEvent",
                "PostStepEvent",
            ):
                setattr(m_msg, attr, _Base)
            m_msg.RequestPauseEvent = lambda **kw: types.SimpleNamespace(**kw)
            m_plug.SimPlugin = _SimPlugin
            m_sim.PauseState = _PauseState
            m_hist.SimHistorySnapshot = _Base
            m_st.messages = m_msg
            m_st.plugin = m_plug
            m_st.sim = m_sim
            m_st.sim_history = m_hist
            mujoco.studio = m_st
            for name, mod in (
                ("mujoco.studio", m_st),
                ("mujoco.studio.messages", m_msg),
                ("mujoco.studio.plugin", m_plug),
                ("mujoco.studio.sim", m_sim),
                ("mujoco.studio.sim_history", m_hist),
            ):
                if name not in sys.modules:
                    sys.modules[name] = mod
                    stub_added.append(name)

        try:
            import messages as um
            import sim_plugin as sp
            from mujoco.studio import sim_history as studio_hist
            from rl.reference_gait import (
                DEFAULT_RIG_MANIFEST_PATH,
                build_standing_qpos,
                load_rig_manifest,
            )
            from tools.anthro import stand_balance_qp as sbq
            from tools.anthro.studio import neural_task_controller as ntc

            plug = sp.AnthroSimPlugin()
            snaps: list[object] = []

            class _Handle:
                model = None
                data = None

                def reload(self) -> None:
                    pass

                def dispatch(self, ev: object) -> None:
                    del ev

                def send_to_viewer(self, s: object) -> None:
                    snaps.append(s)

            plug.handle = _Handle()
            plug.lod = "lod0"
            plug.on_apply_preset(um.ApplyPresetEvent(preset="unwelded_lunar_step_neural"))
            spec = plug._build_spec()
            model = spec.compile()
            data = mujoco.MjData(model)
            mujoco.mj_resetData(model, data)
            data.qpos[:129] = np.asarray(
                build_standing_qpos(load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)),
                dtype=np.float64,
            )
            mujoco.mj_forward(model, data)
            plug.handle.model = model
            plug.handle.data = data
            plug.on_post_model(
                types.SimpleNamespace(
                    model=model, data=data, path="unwelded_lunar_step_neural"
                )
            )
            self.assertAlmostEqual(float(model.opt.gravity[2]), -9.81 * 0.165, places=3)

            state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
            state_size = int(mujoco.mj_stateSize(model, state_spec))
            buf_ongrid = np.zeros(state_size, dtype=np.float64)
            buf_midhold = np.zeros(state_size, dtype=np.float64)

            pel_id = int(model.body("pelvis").id)
            min_pz = math.inf
            max_tilt = 0.0
            for sub_k in range(50):
                if sub_k == 25:
                    mujoco.mj_getState(model, data, buf_ongrid, state_spec)
                if sub_k == 27:
                    mujoco.mj_getState(model, data, buf_midhold, state_spec)
                ev = types.SimpleNamespace(model=model, data=data)
                plug.on_pre_step(ev)
                mujoco.mj_step(model, data)
                plug.on_post_step(ev)
                min_pz = min(min_pz, float(data.body(pel_id).xpos[2]))
                max_tilt = max(max_tilt, sbq.compute_pelvis_tilt_deg(data, pel_id))

            qpos_ref = data.qpos.copy()
            self.assertTrue(snaps)
            self.assertEqual(getattr(snaps[-1], "controller_kind", ""), "neural_gru")
            self.assertIsInstance(plug._st_controller, ntc.NeuralTaskController)
            self.assertGreaterEqual(min_pz, 0.85)
            self.assertLessEqual(max_tilt, 15.0)

            # Mid-hold scrub/resume parity <= 1e-12
            mujoco.mj_setState(model, data, buf_midhold, state_spec)
            mujoco.mj_forward(model, data)
            plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
            plug._paused = False
            for _ in range(27, 50):
                ev = types.SimpleNamespace(model=model, data=data)
                plug.on_pre_step(ev)
                mujoco.mj_step(model, data)
                plug.on_post_step(ev)
            self.assertLessEqual(float(np.max(np.abs(data.qpos - qpos_ref))), 1e-12)

            # On-grid scrub/resume parity <= 1e-12
            mujoco.mj_setState(model, data, buf_ongrid, state_spec)
            mujoco.mj_forward(model, data)
            plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
            plug._paused = False
            for _ in range(25, 50):
                ev = types.SimpleNamespace(model=model, data=data)
                plug.on_pre_step(ev)
                mujoco.mj_step(model, data)
                plug.on_post_step(ev)
            self.assertLessEqual(float(np.max(np.abs(data.qpos - qpos_ref))), 1e-12)
        finally:
            if added_path and studio_dir in sys.path:
                sys.path.remove(studio_dir)
            for name in reversed(stub_added):
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
