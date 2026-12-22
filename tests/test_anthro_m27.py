"""Milestone 27 verification tests: per-step window-weighted BPTT, hierarchical
2-skill recurrent GRU schema/parity/scrub, promoted Mars (0.378 g) zero-QP
bipedal GRU completing the Earth/Mars/Moon triad, Studio Martian neural preset
scrub/resume parity, and 12-clip showcase bundle validation.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / Gymnasium / Studio tests run in CI's physics job and skip cleanly
when MuJoCo or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import recurrent_actor as ra  # noqa: E402
from tools.anthro import promote_recurrent_policy as prp  # noqa: E402

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M27_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "recurrent_actor.py",
    REPO_ROOT / "rl" / "neural_obs.py",
    REPO_ROOT / "rl" / "distill_qp_policy.py",
    REPO_ROOT / "rl" / "distill_sports_policy.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "heldout_eval.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m27.py",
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
            "_anthro_m27_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m27_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m27_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM27StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 27 tests: hierarchical schema, Mars GRU triad, Studio, showcase."""

    def test_m27_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M27_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M27 file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_hierarchical_recurrent_policy_schema_validation_and_stdlib_step(self) -> None:
        pol = ra.make_synthetic_hierarchical_recurrent_policy_stdlib(
            obs_dim=1531,
            handoff_step=1070,
            bal_dim=12,
            man_dim=12,
            task="fruit_juicing",
            task_family="domestic",
            seed=27,
        )
        self.assertEqual(pol["schema"], ra.HIERARCHICAL_RECURRENT_POLICY_SCHEMA)
        self.assertTrue(ra.is_hierarchical_recurrent_policy(pol))
        self.assertTrue(ra.is_recurrent_policy(pol))
        ra.validate_hierarchical_recurrent_policy_dict(pol)
        ra.validate_recurrent_policy_dict(pol)
        raw = json.dumps(pol, sort_keys=True)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw, pol), [])

        # Step across handoff_step=1070 in pure stdlib Python.
        state = ra.init_hierarchical_recurrent_state_stdlib(pol, start_step=1068)
        obs = [0.05 * math.sin(0.1 * i) for i in range(1531)]
        for expected_step in (1068, 1069, 1070, 1071):
            self.assertEqual(int(state["step_idx"]), expected_step)
            act, state = ra.infer_hierarchical_recurrent_step_stdlib(pol, obs, state)
            self.assertEqual(len(act), 416)
            for v in act:
                self.assertTrue(math.isfinite(v) and 0.0 <= v <= 1.0)
        self.assertEqual(int(state["step_idx"]), 1072)

        # Fail-closed validation checks.
        bad_schema = copy.deepcopy(pol)
        bad_schema["schema"] = "wrong/schema/1"
        with self.assertRaises(ValueError):
            ra.validate_hierarchical_recurrent_policy_dict(bad_schema)

        bad_handoff = copy.deepcopy(pol)
        bad_handoff["handoff_step"] = 0
        with self.assertRaises(ValueError):
            ra.validate_hierarchical_recurrent_policy_dict(bad_handoff)

        missing_s2 = copy.deepcopy(pol)
        del missing_s2["skills"]["stage2"]
        with self.assertRaises(ValueError):
            ra.validate_hierarchical_recurrent_policy_dict(missing_s2)

        bad_obs = copy.deepcopy(pol)
        bad_obs["skills"]["stage2"]["obs_dim"] = 1515
        with self.assertRaises(ValueError):
            ra.validate_hierarchical_recurrent_policy_dict(bad_obs)

        bad_safety = copy.deepcopy(pol)
        bad_safety["physical_operation_authorized"] = True
        with self.assertRaises(ValueError):
            ra.validate_hierarchical_recurrent_policy_dict(bad_safety)

    def test_m27_distiller_window_weight_and_hierarchical_hooks(self) -> None:
        sig = inspect.signature(ra.DecoupledGRUSequenceTrainer.train_episodes)
        self.assertIn("ep_step_weights", sig.parameters)
        self.assertIsNone(sig.parameters["ep_step_weights"].default)

        qp_src = (REPO_ROOT / "rl" / "distill_qp_policy.py").read_text(encoding="ascii")
        self.assertIn("--late-window-weight", qp_src)
        self.assertIn("--lr-decay", qp_src)
        self.assertIn("ep_step_weights", qp_src)

        sp_src = (REPO_ROOT / "rl" / "distill_sports_policy.py").read_text(encoding="ascii")
        self.assertIn("--strike-window-weight", sp_src)
        self.assertIn("--lr-decay", sp_src)
        self.assertIn("--ep-batch-size", sp_src)
        self.assertIn("--beta-min", sp_src)

        dom_src = (REPO_ROOT / "rl" / "distill_domestic_policy.py").read_text(encoding="ascii")
        self.assertIn("--flip-window-weight", dom_src)
        self.assertIn("--hierarchical", dom_src)
        self.assertIn("_distill_hierarchical_fruit_juicing", dom_src)

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        self.assertIn("--hierarchical", asm_src)
        self.assertIn("_distill_hierarchical_sapling_planting", asm_src)

        he_src = (REPO_ROOT / "rl" / "heldout_eval.py").read_text(encoding="ascii")
        self.assertIn("_compile_retry", he_src)

        nobs_src = (REPO_ROOT / "rl" / "neural_obs.py").read_text(encoding="ascii")
        self.assertIn("FRUIT_HALF_CYL_M", nobs_src)
        self.assertIn("0.088", nobs_src)

    def test_studio_messages_registers_martian_neural_preset(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 27)
        self.assertIn("unwelded_martian_step_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_martian_step_neural", msg.PLAY_MODES)
        spec = msg.WORKBENCH_PRESET_SPECS["unwelded_martian_step_neural"]
        self.assertEqual(spec["play_mode"], "physics_unwelded_martian_step_neural")
        self.assertAlmostEqual(float(spec["gravity_g"]), 0.378, places=4)
        self.assertEqual(spec["physical_covering"], "none")
        self.assertFalse(spec["pelvis_weld_stand"])
        self.assertEqual(
            spec["policy_relpath"],
            "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
        )
        viewer_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("unwelded_martian_step_neural", viewer_src)
        self.assertTrue(msg.is_bipedal_step_mode("physics_unwelded_martian_step_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_martian_step_neural"))
        self.assertIn("user_messages.is_bipedal_step_mode(", viewer_src)
        self.assertIn("user_messages.is_balance_mode(", viewer_src)
        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn("bipedal_step_mars", ntc_src)
        self.assertIn("trained_bipedal_step_mars_gru_colab.json", ntc_src)

    def test_promoted_mars_gru_policy_planetary_triad_and_12_clip_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_mars_gru_colab.json"
        )
        fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_mars_gru_colab_parity_fixture.json"
        )
        self.assertTrue(pol_path.exists(), f"Missing promoted Mars GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing Mars GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(int(pol["obs_dim"]), 1515)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(pol["task_family"], "locomotion")
        self.assertEqual(int(pol["branches"]["balance"]["hidden_dim"]), 256)
        self.assertEqual(int(pol["branches"]["manip"]["hidden_dim"]), 256)
        self.assertTrue(pol["simulation_only"])
        self.assertFalse(pol["physical_operation_authorized"])
        self.assertFalse(pol["manufacturing_release"])
        self.assertFalse(pol["protective_functions_qualified"])
        self.assertFalse(pol["wood_used"])
        self.assertFalse(pol["bioprinted_skin_used"])

        fix = json.loads(fix_path.read_text(encoding="ascii"))
        self.assertTrue(fix["passed"])
        self.assertEqual(int(fix["seq_steps"]), 16)
        replay_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
        self.assertLess(replay_err, 1e-5)

        # Verify zero demotions: Earth / Mars / Moon triad + all M20-M26 promoted policies intact.
        for rel in (
            "robots/anthro-01/policies/smoke_untrained.json",
            "robots/anthro-01/policies/trained_stand_balance_colab.json",
            "robots/anthro-01/policies/trained_stand_balance_multigrav_colab.json",
            "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
            "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
            "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
            "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
            "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
            "robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json",
        ):
            self.assertTrue((REPO_ROOT / rel).exists(), f"Promoted policy missing: {rel}")

        raw_sc = esc.DEFAULT_SHOWCASE_PATH.read_bytes()
        bundle = json.loads(raw_sc.decode("ascii"))
        sc_sum = esc.validate_showcase_clips_bundle(
            bundle,
            raw_bytes=len(raw_sc),
            raw_text=raw_sc.decode("ascii"),
        )
        self.assertTrue(sc_sum["valid"])
        self.assertGreaterEqual(sc_sum["clip_count"], 12)
        self.assertLessEqual(sc_sum["size_bytes"], esc.MAX_BUNDLE_BYTES)
        self.assertIn("bipedal_step_mars_gru", sc_sum["clips"])
        self.assertTrue(sc_sum["clips"]["bipedal_step_mars_gru"]["passed"])
        self.assertEqual(
            sc_sum["clips"]["bipedal_step_mars_gru"]["controller_type"],
            "neural_decoupled_gru",
        )
        mars_clip = next(c for c in bundle["clips"] if c["clip_id"] == "bipedal_step_mars_gru")
        self.assertAlmostEqual(float(mars_clip["gravity_g"]), 0.378, places=4)
        self.assertEqual(mars_clip["venue_tag"], "martian_regolith_walkway")
        self.assertEqual(mars_clip["milestone"], "M27")


class AnthroM27PhysicsAndStudioTests(unittest.TestCase):
    """MuJoCo 4.1.0 hierarchical parity/scrub, obs alignment, and Mars GRU Studio tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.has_mujoco = (
            importlib.util.find_spec("mujoco") is not None
            and importlib.util.find_spec("numpy") is not None
        )

    def test_hierarchical_recurrent_parity_and_cross_handoff_scrub_resume(self) -> None:
        if not self.has_mujoco:
            self.skipTest("mujoco/numpy not installed")
        import numpy as np

        pol = ra.make_synthetic_hierarchical_recurrent_policy_stdlib(
            obs_dim=1531,
            handoff_step=1070,
            bal_dim=16,
            man_dim=16,
            task="sapling_planting",
            task_family="assembly",
            seed=2707,
        )
        fix = ra.verify_recurrent_policy_parity(pol, seq_steps=16, seed=27)
        self.assertEqual(fix["schema"], ra.HIERARCHICAL_RECURRENT_PARITY_FIXTURE_SCHEMA)
        self.assertTrue(fix["passed"])
        self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1e-5)
        self.assertEqual(len(fix["steps"]), 16)
        self.assertEqual(
            [s["active_skill"] for s in fix["steps"][:8]],
            ["stage1"] * 8,
        )
        self.assertEqual(
            [s["active_skill"] for s in fix["steps"][8:]],
            ["stage2"] * 8,
        )
        replay_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
        self.assertLess(replay_err, 1e-5)

        # Cross-handoff capture_state / restore_state bit-exact scrub/resume parity.
        compiled = ra.compile_any_policy_numpy(pol)
        compiled.reset(start_step=1066)
        self.assertEqual(compiled.active_skill, "stage1")
        snap = compiled.capture_state()

        rng = np.random.default_rng(27)
        obs_seq = [rng.normal(0.0, 0.4, size=(1531,)).astype(np.float32) for _ in range(10)]
        out_a = [compiled.step(o).copy() for o in obs_seq]
        self.assertEqual(compiled.active_skill, "stage2")

        compiled.restore_state(snap)
        self.assertEqual(compiled.active_skill, "stage1")
        out_b = [compiled.step(o).copy() for o in obs_seq]
        self.assertEqual(compiled.active_skill, "stage2")
        max_scrub_err = max(float(np.max(np.abs(a - b))) for a, b in zip(out_a, out_b, strict=True))
        self.assertEqual(max_scrub_err, 0.0)

    def test_fruit_juicing_obs_builder_aligned_and_scrub_safe(self) -> None:
        if not self.has_mujoco:
            self.skipTest("mujoco/numpy not installed")
        if importlib.util.find_spec("gymnasium") is None:
            self.skipTest("gymnasium not installed")
        import mujoco
        import numpy as np

        from rl import neural_obs
        from tools.anthro import fruit_juicing_qp as fjq

        spec, _ = fjq.build_fruit_juicing_scene_spec(lod="lod0")
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        ob = neural_obs.make_task_obs_builder("fruit_juicing", model, data)
        o0 = ob.build(model, data, None, 0)
        self.assertEqual(o0.shape, (1531,))
        self.assertTrue(np.all(np.isfinite(o0)))
        snap = ob.capture_state()
        ob.restore_state(snap)
        o1 = ob.build(model, data, None, 0)
        self.assertEqual(float(np.max(np.abs(o0 - o1))), 0.0)

    def test_studio_martian_neural_preset_scrub_resume_parity_and_rollout(self) -> None:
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
            plug.on_apply_preset(um.ApplyPresetEvent(preset="unwelded_martian_step_neural"))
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
                    model=model, data=data, path="unwelded_martian_step_neural"
                )
            )
            self.assertAlmostEqual(float(model.opt.gravity[2]), -9.81 * 0.378, places=3)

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
