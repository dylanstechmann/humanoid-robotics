"""Milestone 21 modular unit & integration tests (Tracks A, B, C, D, E).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0 / Gymnasium / Studio tests run
automatically whenever those optional dependencies are installed.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.export_policy import ACTION_DIM, OBS_DIM, decode_f32_b64, infer_policy_stdlib  # noqa: E402

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    HAS_MUJOCO = True
except ImportError:
    mujoco = None
    np = None
    HAS_MUJOCO = False

try:
    import gymnasium  # type: ignore[import-not-found]

    HAS_GYMNASIUM = True
except ImportError:
    gymnasium = None
    HAS_GYMNASIUM = False

FORBIDDEN_PATH_RE = re.compile(
    "|".join(
        (
            "/work" + "space/",
            "/ho" + "me/",
            "/Us" + "ers/",
            r"[A-Za-z]:\\",
        )
    )
)

M21_SOURCE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "safety_harness_rig.py",
    REPO_ROOT / "tools" / "anthro" / "soccer_goalie_qp.py",
    REPO_ROOT / "tools" / "anthro" / "tennis_rally_qp.py",
    REPO_ROOT / "rl" / "sports_env.py",
    REPO_ROOT / "rl" / "distill_sports_policy.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m21.py",
)


def _load_studio_messages_stdlib() -> types.ModuleType:
    """Import studio/messages.py using a minimal stdlib stub when mujoco.studio is absent."""
    stub_added: list[str] = []
    if (
        importlib.util.find_spec("mujoco") is None
        or importlib.util.find_spec("mujoco.studio") is None
    ):
        m_root = types.ModuleType("mujoco")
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
            "_anthro_m21_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m21_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m21_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM21StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 21 hygiene, safety-boundary, and Studio schema checks."""

    def test_m21_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M21_SOURCE_FILES:
            self.assertTrue(path.is_file(), f"Missing M21 file: {path}")
            text = path.read_text(encoding="utf-8")
            try:
                text.encode("ascii")
            except UnicodeEncodeError as exc:
                self.fail(f"Non-ASCII byte in {path.name}: {exc}")
            self.assertIsNone(
                FORBIDDEN_PATH_RE.search(text),
                f"Host-specific path leaked into {path.name}",
            )

    def test_canonical_obs_and_action_dims_unchanged(self) -> None:
        self.assertEqual(OBS_DIM, 1515)
        self.assertEqual(ACTION_DIM, 416)

    def test_simulation_only_guardrails_present(self) -> None:
        for rel in (
            "tools/anthro/safety_harness_rig.py",
            "tools/anthro/soccer_goalie_qp.py",
            "tools/anthro/tennis_rally_qp.py",
            "rl/sports_env.py",
            "rl/distill_sports_policy.py",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="ascii")
            self.assertIn("simulation_only", text)
            self.assertIn("physical_operation_authorized", text)
            ast.parse(text, filename=rel)
        viewer_text = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("SIMULATION ONLY / smoke_untrained", viewer_text)

    def test_studio_messages_registers_17_presets_and_sports_modes(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 17)
        for preset, mode, scene in (
            ("unwelded_soccer_goalie", "physics_unwelded_soccer_goalie_qp", "soccer_goalie"),
            ("unwelded_tennis_rally", "physics_unwelded_tennis_rally_qp", "tennis_rally"),
        ):
            self.assertIn(preset, msg.WORKBENCH_PRESETS)
            self.assertIn(mode, msg.PLAY_MODES)
            spec = msg.WORKBENCH_PRESET_SPECS[preset]
            self.assertFalse(bool(spec["pelvis_weld_stand"]))
            self.assertEqual(spec["play_mode"], mode)
            self.assertEqual(spec["physical_covering"], "elastomer_rubber")
            self.assertEqual(spec["sports_scene"], scene)

    def test_promoted_m21_policies_ascii_schema_and_stdlib_parity(self) -> None:
        # 1. Multi-gravity standing policy (1515 -> 192 -> 192 -> 416)
        mg_pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_stand_balance_multigrav_colab.json"
        )
        mg_fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_stand_balance_multigrav_colab_parity_fixture.json"
        )
        for p in (mg_pol_path, mg_fix_path):
            self.assertTrue(p.is_file(), f"Missing promoted M21 file: {p}")
            raw = p.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII in {p.name}")
            self.assertIsNone(FORBIDDEN_PATH_RE.search(raw))
        mg_pol = json.loads(mg_pol_path.read_text(encoding="ascii"))
        mg_fix = json.loads(mg_fix_path.read_text(encoding="ascii"))
        self.assertEqual(mg_pol["obs_dim"], OBS_DIM)
        self.assertEqual(mg_pol["action_dim"], ACTION_DIM)
        self.assertEqual(mg_pol["quality"], "trained_stand_balance_multigrav_colab")
        self.assertEqual(mg_fix["policy_file"], mg_pol_path.name)
        max_err = 0.0
        for case in mg_fix["cases"]:
            out = infer_policy_stdlib(mg_pol, case["obs"])
            self.assertEqual(len(out), ACTION_DIM)
            for a, b in zip(out, case["expected_action"], strict=True):
                self.assertTrue(math.isfinite(a) and 0.0 <= a <= 1.0)
                max_err = max(max_err, abs(a - float(b)))
        self.assertLess(max_err, 1e-5)

        # 2. Floating-base neural soccer goalie (1531 -> 256 -> 256 -> 416)
        sg_pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_soccer_goalie_colab.json"
        )
        sg_fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_soccer_goalie_colab_parity_fixture.json"
        )
        for p in (sg_pol_path, sg_fix_path):
            self.assertTrue(p.is_file(), f"Missing promoted M21 sports file: {p}")
            raw = p.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII in {p.name}")
            self.assertIsNone(FORBIDDEN_PATH_RE.search(raw))
        sg_pol = json.loads(sg_pol_path.read_text(encoding="ascii"))
        sg_fix = json.loads(sg_fix_path.read_text(encoding="ascii"))
        self.assertEqual(sg_pol["schema"], "humanoid-robotics/anthro-sports-policy/1")
        self.assertEqual(sg_pol["task"], "soccer_goalie")
        self.assertEqual(sg_pol["obs_dim"], 1531)
        self.assertEqual(sg_pol["action_dim"], ACTION_DIM)
        self.assertTrue(sg_pol["simulation_only"])
        self.assertFalse(sg_pol["physical_operation_authorized"])
        self.assertFalse(sg_pol["manufacturing_release"])
        self.assertFalse(sg_pol["protective_functions_qualified"])
        self.assertTrue(sg_fix["passed"])
        self.assertLess(sg_fix["max_abs_diff_stdlib_vs_numpy"], 1e-5)
        for sample in sg_fix["samples"]:
            obs_vec = decode_f32_b64(sample["obs_f32_b64"], 1531)
            expected_act = decode_f32_b64(sample["action_f32_b64"], ACTION_DIM)
            out = infer_policy_stdlib(sg_pol, obs_vec)
            self.assertEqual(len(out), ACTION_DIM)
            for a, b in zip(out, expected_act, strict=True):
                self.assertTrue(math.isfinite(a) and 0.0 <= a <= 1.0)
                self.assertLess(abs(a - float(b)), 1e-5)


@unittest.skipUnless(HAS_MUJOCO, "MuJoCo 4.1.0 and NumPy required")
class AnthroM21PhysicsTests(unittest.TestCase):
    """Floating-base MuJoCo 4.1.0 Milestone 21 Tracks A, B, C, and E verification."""

    def test_track_a_safety_harness_rig_suite_6_of_6(self) -> None:
        from tools.anthro import safety_harness_rig as shr

        report = shr.run_safety_harness_suite()
        self.assertTrue(report["passed"], f"Safety rig failures: {report['failure_reasons']}")
        self.assertEqual(len(report["checks"]), 6)
        self.assertTrue(all(report["checks"].values()))
        # Verify deferred bioprinted_skin is strictly rejected.
        from tools.anthro import compose_anthro_scene

        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod0",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            pelvis_weld_stand=False,
        )
        with self.assertRaises(ValueError):
            shr.attach_safety_harness_rig(
                spec, shr.SafetyHarnessConfig(court_covering="bioprinted_skin")
            )

    def test_track_b_soccer_goalie_suite_8_of_8(self) -> None:
        from tools.anthro import soccer_goalie_qp as sg

        report = sg.run_soccer_goalie_suite()
        self.assertTrue(report["passed"], f"Soccer goalie failures: {report['failure_reasons']}")
        self.assertEqual(len(report["checks"]), 8)
        self.assertTrue(all(report["checks"].values()))
        for name in (
            "save_center_mid_9mps",
            "save_left_mid_10mps",
            "save_right_mid_10mps",
            "save_low_shot_8mps",
            "save_high_center_11mps",
        ):
            s = report["trials"][name]["summary"]
            self.assertTrue(s["saved"])
            self.assertEqual(s["tether_peak_tension_n"], 0.0)
            self.assertEqual(s["non_rubber_floor_contacts"], 0)
            self.assertGreaterEqual(s["min_pelvis_z_m"], 0.80)

    def test_track_c_tennis_rally_suite_7_of_7(self) -> None:
        from tools.anthro import tennis_rally_qp as tr

        report = tr.run_tennis_rally_suite()
        self.assertTrue(report["passed"], f"Tennis rally failures: {report['failure_reasons']}")
        self.assertEqual(len(report["checks"]), 7)
        self.assertTrue(all(report["checks"].values()))
        cal = report["bounce_calibration"]
        self.assertGreaterEqual(cal["restitution_e"], 0.68)
        self.assertLessEqual(cal["restitution_e"], 0.82)
        rally = report["trials"]["three_ball_consecutive_rally"]["summary"]
        self.assertEqual(rally["feeds_returned"], 3)
        self.assertEqual(rally["tether_peak_tension_n"], 0.0)
        self.assertEqual(rally["racket_floor_scrapes"], 0)
        self.assertEqual(rally["non_rubber_floor_contacts"], 0)
        self.assertFalse(rally["racket_released"])

    def test_track_e_studio_sports_presets_sim_history_parity(self) -> None:
        studio_dir = REPO_ROOT / "tools" / "anthro" / "studio"
        if str(studio_dir) not in sys.path:
            sys.path.insert(0, str(studio_dir))

        stub_added: list[str] = []
        if (
        importlib.util.find_spec("mujoco") is None
        or importlib.util.find_spec("mujoco.studio") is None
    ):
            st = types.ModuleType("mujoco.studio")
            msg_m = types.ModuleType("mujoco.studio.messages")

            class _Evt:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    for k, v in kwargs.items():
                        setattr(self, k, v)

            class _Snap(_Evt):
                pass

            msg_m.Event = _Evt
            msg_m.Snapshot = _Snap
            for nm in (
                "LoadModelEvent",
                "PostModelEvent",
                "HotReloadEvent",
                "StepControlSnapshot",
                "RequestPauseEvent",
                "SingleStepEvent",
                "StateEvent",
                "ResetEvent",
                "PreStepEvent",
                "StepEvent",
                "PostStepEvent",
                "BuildGuiEvent",
            ):
                setattr(msg_m, nm, _Evt)
            msg_m.Priority = types.SimpleNamespace(USER=0)
            msg_m.handler = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
            plug_m = types.ModuleType("mujoco.studio.plugin")
            plug_m.SimPlugin = object
            plug_m.ViewerPlugin = object
            sim_m = types.ModuleType("mujoco.studio.sim")
            sim_m.PauseState = types.SimpleNamespace(UNPAUSED=0, PAUSED=1)
            hist_m = types.ModuleType("mujoco.studio.sim_history")
            hist_m.SimHistorySnapshot = _Snap
            st.messages = msg_m
            st.plugin = plug_m
            st.sim = sim_m
            st.sim_history = hist_m
            for name, mod in (
                ("mujoco.studio", st),
                ("mujoco.studio.messages", msg_m),
                ("mujoco.studio.plugin", plug_m),
                ("mujoco.studio.sim", sim_m),
                ("mujoco.studio.sim_history", hist_m),
            ):
                sys.modules[name] = mod
                stub_added.append(name)

        try:
            import messages as um
            import sim_plugin as sp
            from mujoco.studio import sim_history as studio_hist

            for preset_name in ("unwelded_soccer_goalie", "unwelded_tennis_rally"):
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
                plug.on_apply_preset(um.ApplyPresetEvent(preset=preset_name))
                spec = plug._build_spec()
                model = spec.compile()
                data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                plug.handle.model = model
                plug.handle.data = data
                plug.on_post_model(
                    types.SimpleNamespace(model=model, data=data, path=preset_name)
                )

                frame_skip = 10 if preset_name == "unwelded_tennis_rally" else 5
                # Standalone t=0 harness parity reference.
                from tools.anthro import (
                    safety_harness_rig as shr,
                    soccer_goalie_qp as sg,
                    tennis_rally_qp as tr,
                    workbench_reach_qp as wqp,
                )

                m_ref = plug._build_spec().compile()
                shr.apply_safety_rig_runtime(m_ref, plug._sp_rig_cfg)
                d_ref = mujoco.MjData(m_ref)
                mujoco.mj_resetDataKeyframe(m_ref, d_ref, 0)
                mujoco.mj_forward(m_ref, d_ref)
                topo = wqp.build_coupling_topology()
                if preset_name == "unwelded_soccer_goalie":
                    ref_ctrl_obj = sg.UnweldedSoccerGoalieController(m_ref, topo, data_ref=d_ref)
                else:
                    ref_ctrl_obj = tr.UnweldedTennisRallyController(m_ref, topo, data_ref=d_ref)
                ref_ctrl_obj.reset(0.05, 0.0)
                ref_u0, _ = ref_ctrl_obj.compute_ctrl(m_ref, d_ref)

                state_spec = int(mujoco.mjtState.mjSTATE_FULLPHYSICS) | int(
                    mujoco.mjtState.mjSTATE_WARMSTART
                )
                state_size = int(mujoco.mj_stateSize(model, state_spec))
                hist_buf = np.zeros(state_size, dtype=np.float64)
                hist_ctrl = np.zeros(int(model.nu), dtype=np.float64)
                for k in range(70):
                    if k == 35:
                        mujoco.mj_getState(model, data, hist_buf, state_spec)
                        hist_ctrl[:] = data.ctrl
                    for s_i in range(frame_skip):
                        plug.on_pre_step(types.SimpleNamespace(model=model, data=data))
                        if k == 0 and s_i == 0:
                            t0_diff = float(np.max(np.abs(data.ctrl[:416] - ref_u0[:416])))
                            self.assertLessEqual(
                                t0_diff,
                                1e-12,
                                f"{preset_name} t=0 harness parity mismatch: {t0_diff}",
                            )
                        mujoco.mj_step(model, data)
                        plug.on_post_step(types.SimpleNamespace(model=model, data=data))
                ref_qpos = data.qpos.copy()

                mujoco.mj_setState(model, data, hist_buf, state_spec)
                data.ctrl[:] = hist_ctrl
                plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
                plug._paused = False
                for _ in range(35, 70):
                    for _ in range(frame_skip):
                        plug.on_pre_step(types.SimpleNamespace(model=model, data=data))
                        mujoco.mj_step(model, data)
                        plug.on_post_step(types.SimpleNamespace(model=model, data=data))

                diff = float(np.max(np.abs(data.qpos - ref_qpos)))
                self.assertLessEqual(
                    diff,
                    1e-12,
                    f"{preset_name} SimHistory scrub/resume drifted by {diff}",
                )
                last_snap = snaps[-1]
                self.assertEqual(getattr(last_snap, "active_preset"), preset_name)
                self.assertEqual(getattr(last_snap, "sports_tether_tension_n"), 0.0)
                self.assertEqual(getattr(last_snap, "sports_non_rubber_contacts"), 0)
        finally:
            for name in reversed(stub_added):
                sys.modules.pop(name, None)


@unittest.skipUnless(HAS_MUJOCO and HAS_GYMNASIUM, "MuJoCo 4.1.0 and Gymnasium required")
class AnthroM21SportsRLTests(unittest.TestCase):
    """Gymnasium sports env and DAgger sports distillation smoke verification."""

    def test_sports_env_reset_step_both_tasks(self) -> None:
        from rl.sports_env import ACTION_DIM as ACT_D, SPORTS_OBS_DIM, AnthroSportsEnv

        for task in ("soccer_goalie", "tennis_rally"):
            env = AnthroSportsEnv(task=task, max_episode_steps=20, randomize_shots=False, seed=11)
            obs, info = env.reset(seed=11)
            self.assertEqual(obs.shape, (SPORTS_OBS_DIM,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(bool(np.all(np.isfinite(obs))))
            self.assertEqual(info["task"], task)
            obs2, rew, term, trunc, info2 = env.step(np.full((ACT_D,), 0.05, dtype=np.float32))
            self.assertEqual(obs2.shape, (SPORTS_OBS_DIM,))
            self.assertTrue(bool(np.all(np.isfinite(obs2))))
            self.assertIsInstance(rew, float)
            self.assertFalse(term)
            self.assertFalse(trunc)
            self.assertEqual(info2["rig_step"]["tether_tension_n"], 0.0)

    def test_sports_dagger_numpy_smoke_and_parity(self) -> None:
        from rl.distill_sports_policy import run_sports_dagger_distillation

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_out = tdir / "smoke_goalie.json"
            par_out = tdir / "smoke_goalie_parity.json"
            met_out = tdir / "smoke_goalie_metrics.json"
            rep = run_sports_dagger_distillation(
                task="soccer_goalie",
                rounds=1,
                episodes_per_round=1,
                horizon_steps=20,
                net_arch=[32],
                epochs_per_round=2,
                batch_size=16,
                seed=17,
                backend="numpy",
                workers=1,
                num_random_eval=0,
                eval_shots_limit=1,
                out_policy_path=p_out,
                out_parity_path=par_out,
                out_metrics_path=met_out,
            )
            self.assertTrue(p_out.is_file())
            self.assertTrue(par_out.is_file())
            self.assertTrue(met_out.is_file())
            self.assertTrue(rep["parity"]["passed"])
            self.assertLess(rep["parity"]["max_abs_diff_stdlib_vs_numpy"], 1e-5)

            # Also smoke-check tennis_rally evaluator path cleanly.
            from rl.distill_sports_policy import evaluate_neural_tennis_rally

            smoke_pol = json.loads(p_out.read_text(encoding="ascii"))
            ten_ev = evaluate_neural_tennis_rally(smoke_pol, eval_trials_limit=1)
            self.assertEqual(ten_ev["canonical_total"], 1)
            first_trial = next(iter(ten_ev["trials"].values()))
            self.assertIn("racket_floor_scrapes", first_trial)

    def test_promoted_m21_neural_policies_float64_rollouts(self) -> None:
        from rl.batch_rollout import evaluate_policy_batch
        from rl.distill_sports_policy import evaluate_neural_soccer_goalie

        mg_pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "trained_stand_balance_multigrav_colab.json"
        )
        for grav in (1.0, 0.378, 0.165):
            rep = evaluate_policy_batch(
                mg_pol_path,
                task="stand_balance",
                n_envs=2,
                steps=300,
                nthread=2,
                terminate_on_collapse=True,
                gravity_g=grav,
                covering="none",
                seed=42,
            )
            self.assertTrue(rep["all_finite"])
            self.assertEqual(rep["collapsed_envs"], 0, f"Collapsed at gravity={grav}")
            self.assertEqual(rep["mean_episode_length"], 300.0)

        sg_pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_soccer_goalie_colab.json"
        )
        sg_pol = json.loads(sg_pol_path.read_text(encoding="ascii"))
        ev = evaluate_neural_soccer_goalie(sg_pol, num_random_shots=0)
        self.assertTrue(ev["all_canonical_passed"], f"Goalie eval failed: {ev}")
        self.assertEqual(ev["canonical_passed"], 5)
        for shot_name, shot_res in ev["shots"].items():
            self.assertTrue(shot_res["saved"], f"{shot_name} not saved")
            self.assertEqual(shot_res["tether_peak_tension_n"], 0.0, f"{shot_name} loaded tether")
            self.assertEqual(shot_res["non_rubber_floor_contacts"], 0, f"{shot_name} floor contact")


if __name__ == "__main__":
    unittest.main()
