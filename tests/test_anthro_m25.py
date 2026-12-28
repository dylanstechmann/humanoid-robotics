"""Milestone 25 verification tests: Track 0 hygiene/held-out/promotion, Track A Studio
zero-QP neural GRU playback & scrub/resume parity, and Track B distiller upgrades.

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
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import heldout_eval as he  # noqa: E402
from tools.anthro import promote_recurrent_policy as prp  # noqa: E402

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M25_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "heldout_eval.py",
    REPO_ROOT / "rl" / "neural_obs.py",
    REPO_ROOT / "tools" / "anthro" / "promote_recurrent_policy.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m25.py",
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
            "_anthro_m25_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m25_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m25_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM25StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 25 hygiene, held-out spec, promotion, and Studio checks."""

    def test_m25_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M25_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M25 file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_heldout_specs_determinism_and_seed_disjointness(self) -> None:
        self.assertNotIn(he.HELDOUT_SEED_DEFAULT, he.RESERVED_TRAINING_SEEDS)
        for task in he.SUPPORTED_HELDOUT_TASKS:
            s1 = he.heldout_specs(task, seed=he.HELDOUT_SEED_DEFAULT, num_trials=12)
            s2 = he.heldout_specs(task, seed=he.HELDOUT_SEED_DEFAULT, num_trials=12)
            s_other = he.heldout_specs(task, seed=he.HELDOUT_SEED_DEFAULT + 1, num_trials=12)
            self.assertEqual(len(s1), 12)
            self.assertEqual(s1, s2, f"Non-deterministic heldout_specs for {task}")
            self.assertNotEqual(s1, s_other, f"Seed did not change specs for {task}")
            for item in s1:
                self.assertEqual(item["task"], task)

    def test_studio_messages_registers_25_presets_and_neural_modes(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 25)
        self.assertEqual(
            msg.DEFAULT_POLICY_REL,
            "robots/anthro-01/policies/smoke_untrained.json",
        )
        for preset, mode in (
            ("unwelded_bipedal_step_neural", "physics_unwelded_bipedal_step_neural"),
            ("unwelded_laundry_handling_neural", "physics_unwelded_laundry_handling_neural"),
            ("unwelded_modular_assembly_neural", "physics_unwelded_modular_assembly_neural"),
        ):
            self.assertIn(preset, msg.WORKBENCH_PRESETS)
            self.assertIn(mode, msg.PLAY_MODES)
            spec = msg.WORKBENCH_PRESET_SPECS[preset]
            self.assertEqual(spec["play_mode"], mode)
            self.assertFalse(spec["pelvis_weld_stand"])
            self.assertTrue(spec["policy_relpath"].endswith("_gru_colab.json"))

        self.assertIs(
            msg.WORKBENCH_PRESET_SPECS["unwelded_modular_assembly"].get(
                "assembly_include_pin_stage", True
            ),
            True,
        )
        self.assertIs(
            msg.WORKBENCH_PRESET_SPECS["unwelded_modular_assembly_neural"].get(
                "assembly_include_pin_stage"
            ),
            False,
        )
        snap = msg.PlaybackStateSnapshot()
        self.assertEqual(snap.controller_kind, "qp")

        viewer_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("Status: SIMULATION ONLY / smoke_untrained", viewer_src)
        self.assertIn("NEURAL GRU (zero-QP)", viewer_src)
        self.assertIn("unwelded_bipedal_step_neural", viewer_src)
        self.assertIn("unwelded_modular_assembly_neural", viewer_src)
        self.assertIn("unwelded_laundry_handling_neural", viewer_src)

    def test_promoted_bipedal_step_gru_policy_and_parity_fixture_stdlib(self) -> None:
        from rl import recurrent_actor as ra
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_gru_colab.json"
        )
        fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_gru_colab_parity_fixture.json"
        )
        self.assertTrue(pol_path.is_file(), f"Missing promoted bipedal GRU: {pol_path}")
        self.assertTrue(fix_path.is_file(), f"Missing bipedal GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        raw_fix = fix_path.read_text(encoding="utf-8")
        self.assertTrue(raw_pol.isascii())
        self.assertTrue(raw_fix.isascii())
        pol = json.loads(raw_pol)
        fix = json.loads(raw_fix)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["obs_dim"], 1515)
        self.assertEqual(pol["action_dim"], 416)
        self.assertEqual(pol["branches"]["balance"]["hidden_dim"], 256)
        self.assertEqual(pol["branches"]["manip"]["hidden_dim"], 256)
        self.assertTrue(fix["passed"])
        self.assertEqual(int(fix["seq_steps"]), 16)
        max_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
        self.assertLess(max_err, 1e-5, f"Bipedal GRU stdlib parity {max_err:.3e} >= 1e-5")

        raw_sc = esc.DEFAULT_SHOWCASE_PATH.read_bytes()
        sc_sum = esc.validate_showcase_clips_bundle(
            json.loads(raw_sc.decode("ascii")),
            raw_bytes=len(raw_sc),
            raw_text=raw_sc.decode("ascii"),
        )
        self.assertTrue(sc_sum["valid"])
        self.assertIn("bipedal_step_gru", sc_sum["clips"])
        self.assertTrue(sc_sum["clips"]["bipedal_step_gru"]["passed"])
        self.assertGreaterEqual(sc_sum["clip_count"], 10)
        self.assertLessEqual(sc_sum["size_bytes"], esc.MAX_BUNDLE_BYTES)

    def test_promote_cli_hygiene_rejects_bad_policies_fail_closed(self) -> None:
        src_pol = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_modular_plastic_assembly_gru_colab.json"
        )
        raw_ok = src_pol.read_text(encoding="ascii")
        base_ok = json.loads(raw_ok)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_ok, base_ok), [])

        bad_sim = dict(base_ok, simulation_only=False)
        self.assertTrue(prp.validate_policy_hygiene_stdlib(json.dumps(bad_sim), bad_sim))

        bad_wood = dict(base_ok, wood_used=True)
        self.assertTrue(prp.validate_policy_hygiene_stdlib(json.dumps(bad_wood), bad_wood))

        bad_path_text = raw_ok.replace("modular_plastic_assembly", "/ho" + "me/user/pol", 1)
        self.assertTrue(prp.validate_policy_hygiene_stdlib(bad_path_text, base_ok))

        self.assertTrue(prp.validate_policy_hygiene_stdlib(raw_ok + "\u2014", base_ok))


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 + NumPy required for M25 physics & Studio tests",
)
class AnthroM25PhysicsAndStudioTests(unittest.TestCase):
    """MuJoCo 4.1.0 Studio neural playback, scrub/resume parity, and promotion gate tests."""

    def test_studio_neural_presets_zero_qp_playback_and_scrub_resume_parity(self) -> None:
        import mujoco
        import numpy as np

        studio_dir = str(REPO_ROOT / "tools" / "anthro" / "studio")
        if studio_dir not in sys.path:
            sys.path.insert(0, studio_dir)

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
            m_msg.LoadModelEvent = _Base
            m_msg.PostModelEvent = _Base
            m_msg.HotReloadEvent = _Base
            m_msg.StepControlSnapshot = _Base
            m_msg.RequestPauseEvent = lambda **kw: types.SimpleNamespace(**kw)
            m_msg.SingleStepEvent = _Base
            m_msg.StateEvent = _Base
            m_msg.ResetEvent = _Base
            m_msg.PreStepEvent = _Base
            m_msg.StepEvent = _Base
            m_msg.PostStepEvent = _Base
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
            from tools.anthro.studio import neural_task_controller as ntc

            avail = sp.discover_available_policies(REPO_ROOT)
            self.assertGreaterEqual(len(avail), 1)
            self.assertEqual(avail[0], um.DEFAULT_POLICY_REL)

            for preset_name in (
                "unwelded_bipedal_step_neural",
                "unwelded_modular_assembly_neural",
                "unwelded_laundry_handling_neural",
            ):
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
                plug.on_apply_preset(um.ApplyPresetEvent(preset=preset_name))
                if preset_name == "unwelded_modular_assembly_neural":
                    self.assertFalse(plug.assembly_include_pin_stage)
                spec = plug._build_spec()
                model = spec.compile()
                data = mujoco.MjData(model)
                if preset_name == "unwelded_bipedal_step_neural":
                    from rl.reference_gait import (
                        DEFAULT_RIG_MANIFEST_PATH,
                        build_standing_qpos,
                        load_rig_manifest,
                    )

                    mujoco.mj_resetData(model, data)
                    data.qpos[:129] = np.asarray(
                        build_standing_qpos(load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)),
                        dtype=np.float64,
                    )
                else:
                    mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                plug.handle.model = model
                plug.handle.data = data
                plug.on_post_model(
                    types.SimpleNamespace(model=model, data=data, path=preset_name)
                )

                state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
                state_size = int(mujoco.mj_stateSize(model, state_spec))
                buf_ongrid = np.zeros(state_size, dtype=np.float64)
                buf_midhold = np.zeros(state_size, dtype=np.float64)

                # Step 50 physics substeps (10 control steps) uninterrupted
                for sub_k in range(50):
                    if sub_k == 25:
                        mujoco.mj_getState(model, data, buf_ongrid, state_spec)
                    if sub_k == 27:
                        mujoco.mj_getState(model, data, buf_midhold, state_spec)
                    ev = types.SimpleNamespace(model=model, data=data)
                    plug.on_pre_step(ev)
                    mujoco.mj_step(model, data)
                    plug.on_post_step(ev)

                qpos_uninterrupted = data.qpos.copy()
                self.assertTrue(snaps)
                last_snap = snaps[-1]
                self.assertEqual(getattr(last_snap, "controller_kind", ""), "neural_gru")
                if preset_name == "unwelded_bipedal_step_neural":
                    self.assertIsInstance(plug._st_controller, ntc.NeuralTaskController)
                elif preset_name == "unwelded_modular_assembly_neural":
                    self.assertIsInstance(plug._asm_controller, ntc.NeuralTaskController)
                else:
                    self.assertIsInstance(plug._dom_controller, ntc.NeuralTaskController)

                # Scrub back to MID-HOLD (substep 27) and resume to 50
                mujoco.mj_setState(model, data, buf_midhold, state_spec)
                mujoco.mj_forward(model, data)
                plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
                plug._paused = False
                for _ in range(27, 50):
                    ev = types.SimpleNamespace(model=model, data=data)
                    plug.on_pre_step(ev)
                    mujoco.mj_step(model, data)
                    plug.on_post_step(ev)
                diff_mid = float(np.max(np.abs(data.qpos - qpos_uninterrupted)))
                self.assertLessEqual(
                    diff_mid,
                    1e-12,
                    f"{preset_name} mid-hold scrub parity {diff_mid:.3e} > 1e-12",
                )

                # Scrub back to ON-GRID (substep 25) and resume to 50
                mujoco.mj_setState(model, data, buf_ongrid, state_spec)
                mujoco.mj_forward(model, data)
                plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
                plug._paused = False
                for _ in range(25, 50):
                    ev = types.SimpleNamespace(model=model, data=data)
                    plug.on_pre_step(ev)
                    mujoco.mj_step(model, data)
                    plug.on_post_step(ev)
                diff_grid = float(np.max(np.abs(data.qpos - qpos_uninterrupted)))
                self.assertLessEqual(
                    diff_grid,
                    1e-12,
                    f"{preset_name} on-grid scrub parity {diff_grid:.3e} > 1e-12",
                )
        finally:
            for name in reversed(stub_added):
                sys.modules.pop(name, None)

    def test_promote_cli_fail_closed_when_gate_fails(self) -> None:
        src_pol = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_modular_plastic_assembly_gru_colab.json"
        )
        pol = json.loads(src_pol.read_text(encoding="ascii"))
        # Shift obs_mean dramatically so canonical rollout must fail while schema stays valid.
        pol["obs_mean"] = [500.0 for _ in pol["obs_mean"]]
        with tempfile.TemporaryDirectory() as td:
            cand = Path(td) / "bad_cand.json"
            dest_dir = Path(td) / "out_dir"
            dest = dest_dir / "should_not_exist.json"
            cand.write_text(json.dumps(pol, indent=2) + "\n", encoding="ascii")
            rep = prp.run_promotion_gate(
                policy_path=cand,
                task="modular_plastic_assembly",
                family="assembly",
                dest_name="should_not_exist.json",
                dest_dir=dest_dir,
                min_heldout=9,
                heldout_trials=1,
                workers=1,
            )
            self.assertFalse(rep["all_gates_passed"])
            self.assertFalse(rep["promoted"])
            self.assertTrue(rep["failures"])
            self.assertFalse(dest.exists(), "Failed promotion MUST NOT write destination JSON")
            self.assertFalse(
                dest.with_name(dest.stem + "_parity_fixture.json").exists(),
                "Failed promotion MUST NOT write parity fixture",
            )

    def test_promoted_bipedal_step_gru_full_7p2s_zero_qp_rollout(self) -> None:
        from rl import distill_qp_policy as dqp
        from rl.export_policy import DEFAULT_PHYSICS_XML_PATH

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_bipedal_step_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        rep = dqp._evaluate_student_closed_loop(
            pol,
            task="bipedal_step",
            physics_xml=DEFAULT_PHYSICS_XML_PATH,
            eval_episodes=1,
            eval_steps=720,
            frame_skip=5,
            seed=25,
            gait_period_s=7.2,
            push_force_n=0.0,
        )
        self.assertTrue(rep["all_finite"])
        self.assertEqual(int(rep["collapsed_episodes"]), 0)
        self.assertEqual(int(rep["min_survival_steps"]), 720)
        self.assertGreaterEqual(float(rep["min_pelvis_z_m"]), 0.85)
        self.assertLessEqual(float(rep["mean_max_tilt_deg"]), 15.0)
        self.assertGreaterEqual(float(rep["mean_forward_progress_m"]), 0.15)

    def test_track_b_cli_flags_and_transition_weight_registered(self) -> None:
        import subprocess

        for script, expected_flags in (
            (
                "rl/distill_assembly_policy.py",
                ("--transition-weight", "--select-heldout", "--gru-dim"),
            ),
            (
                "rl/distill_domestic_policy.py",
                ("--transition-weight", "--select-heldout", "--gru-dim"),
            ),
            (
                "rl/distill_sports_policy.py",
                ("--arch", "--transition-weight", "--select-heldout", "--gru-dim"),
            ),
            (
                "rl/distill_qp_policy.py",
                ("--transition-weight", "--rescue-tilt-deg", "--rescue-steps"),
            ),
        ):
            r = subprocess.run(
                [sys.executable, str(REPO_ROOT / script), "--help"],
                capture_output=True,
                text=True,
                check=True,
            )
            for flag in expected_flags:
                self.assertIn(flag, r.stdout, f"{script} missing flag {flag}")


if __name__ == "__main__":
    unittest.main()
