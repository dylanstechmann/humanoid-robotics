"""Milestone 28 verification tests: opt-in center-court tennis teacher,
promoted zero-QP floating-base tennis_rally recurrent GRU (3/3 canonical,
9/12 unseen seed=9001 held-out), MuJoCo Studio unwelded_tennis_rally_neural
preset with <= 1e-12 SimHistory scrub/resume parity, and 13-clip showcase
bundle validation.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / Gymnasium / Studio tests run in CI's physics job and skip cleanly
when MuJoCo or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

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

M28_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "distill_qp_policy.py",
    REPO_ROOT / "rl" / "distill_sports_policy.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "neural_obs.py",
    REPO_ROOT / "tools" / "anthro" / "tennis_rally_qp.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m28.py",
)

ALL_PROMOTED_RECURRENT_POLICIES: tuple[str, ...] = (
    "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
    "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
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
            "_anthro_m28_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m28_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m28_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM28StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 28 tests: promoted tennis GRU, Studio preset, 13-clip showcase."""

    def test_m28_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M28_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M28 file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m28_teacher_distiller_and_obs_hooks(self) -> None:
        tr_src = (REPO_ROOT / "tools" / "anthro" / "tennis_rally_qp.py").read_text(
            encoding="ascii"
        )
        self.assertIn("aim_center_court: bool = False", tr_src)

        sp_src = (REPO_ROOT / "rl" / "distill_sports_policy.py").read_text(encoding="ascii")
        self.assertIn("--aim-center-court", sp_src)
        self.assertIn("min_stop_round", sp_src)

        dom_src = (REPO_ROOT / "rl" / "distill_domestic_policy.py").read_text(encoding="ascii")
        for flag in (
            "--pinch-window-weight",
            "--ep-batch-size",
            "--stage1-gru-dim",
            "--stage1-gate-min",
        ):
            self.assertIn(flag, dom_src)

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        for flag in (
            "--pinch-window-weight",
            "--ep-batch-size",
            "--stage1-gru-dim",
            "--stage1-gate-min",
        ):
            self.assertIn(flag, asm_src)

        from rl import neural_obs

        sig = inspect.signature(neural_obs.TennisObsBuilder.__init__)
        self.assertAlmostEqual(float(sig.parameters["launch_time_s"].default), 0.80, places=4)
        self.assertEqual(int(sig.parameters["total_steps"].default), 350)

    def test_studio_messages_registers_tennis_rally_neural_preset(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 28)
        self.assertIn("unwelded_tennis_rally_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_tennis_rally_neural", msg.PLAY_MODES)
        spec = msg.WORKBENCH_PRESET_SPECS["unwelded_tennis_rally_neural"]
        self.assertEqual(spec["play_mode"], "physics_unwelded_tennis_rally_neural")
        self.assertEqual(spec["sports_scene"], "tennis_rally")
        self.assertEqual(spec["physical_covering"], "elastomer_rubber")
        self.assertAlmostEqual(float(spec["gravity_g"]), 1.0, places=4)
        self.assertFalse(spec["pelvis_weld_stand"])
        self.assertEqual(
            spec["policy_relpath"],
            "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
        )
        viewer_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("unwelded_tennis_rally_neural", viewer_src)
        self.assertTrue(msg.is_sports_mode("physics_unwelded_tennis_rally_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_tennis_rally_neural"))
        self.assertIn("user_messages.is_sports_mode(", viewer_src)
        self.assertIn("user_messages.is_balance_mode(", viewer_src)
        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn('"tennis_rally"', ntc_src)
        self.assertIn("trained_tennis_rally_gru_colab.json", ntc_src)

    def test_promoted_tennis_rally_gru_policy_zero_demotions_and_13_clip_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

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
        self.assertTrue(pol_path.exists(), f"Missing promoted tennis GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing tennis GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(int(pol["obs_dim"]), 1531)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(pol["task"], "tennis_rally")
        self.assertEqual(pol["task_family"], "sports")
        self.assertEqual(pol["policy_quality"], "distilled_qp_tennis_rally_gru_colab_m28")
        self.assertEqual(int(pol["branches"]["balance"]["hidden_dim"]), 192)
        self.assertEqual(int(pol["branches"]["manip"]["hidden_dim"]), 192)
        self.assertTrue(pol["simulation_only"])
        self.assertFalse(pol["physical_operation_authorized"])
        self.assertFalse(pol["manufacturing_release"])
        self.assertFalse(pol["protective_functions_qualified"])
        self.assertFalse(pol["wood_used"])
        self.assertFalse(pol["bioprinted_skin_used"])

        fix = json.loads(fix_path.read_text(encoding="ascii"))
        self.assertEqual(fix["schema"], ra.RECURRENT_PARITY_FIXTURE_SCHEMA)
        self.assertTrue(fix["simulation_only"])
        self.assertFalse(fix["physical_operation_authorized"])
        self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)
        self.assertGreaterEqual(len(fix["steps"]), 16)

        # Zero demotions: all 6 M24-M28 promoted recurrent policies + fixtures intact.
        for rel in ALL_PROMOTED_RECURRENT_POLICIES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Promoted policy missing: {rel}")
            f = p.with_name(f"{p.stem}_parity_fixture.json")
            self.assertTrue(f.exists(), f"Parity fixture missing: {f.name}")

        # 13-clip showcase bundle <= 250 KiB including tennis_rally_gru.
        self.assertIn("tennis_rally_gru", esc.REQUIRED_CLIP_IDS)
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        sc_sum = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(sc_sum["valid"])
        self.assertLessEqual(sc_sum["size_bytes"], esc.MAX_BUNDLE_BYTES)
        self.assertGreaterEqual(sc_sum["clip_count"], 13)
        self.assertIn("tennis_rally_gru", sc_sum["clips"])
        tclip = sc_sum["clips"]["tennis_rally_gru"]
        self.assertTrue(tclip["passed"])
        self.assertEqual(tclip["controller_type"], "neural_decoupled_gru")
        self.assertEqual(tclip["venue_tag"], "recreation_court")


def _has_mujoco_and_numpy() -> bool:
    return (
        importlib.util.find_spec("mujoco") is not None
        and importlib.util.find_spec("numpy") is not None
    )


@unittest.skipUnless(_has_mujoco_and_numpy(), "mujoco and numpy required")
class AnthroM28MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 tests for M28 tennis center-court teacher, GRU policy & Studio."""

    def test_tennis_center_court_teacher_and_default_invariance(self) -> None:
        from tools.anthro import tennis_rally_qp as tr

        trial = tr.build_default_tennis_trials()[0]  # forehand_straight_return
        res_def = tr.run_tennis_rally_trial(trial, aim_center_court=False)
        res_ctr = tr.run_tennis_rally_trial(trial, aim_center_court=True)

        self.assertTrue(res_def["passed"])
        self.assertTrue(res_ctr["passed"])
        self.assertEqual(int(res_def["summary"]["racket_floor_scrapes"]), 0)
        self.assertEqual(int(res_ctr["summary"]["racket_floor_scrapes"]), 0)
        self.assertLessEqual(float(res_def["summary"]["tether_peak_tension_n"]), 1e-6)
        self.assertLessEqual(float(res_ctr["summary"]["tether_peak_tension_n"]), 1e-6)
        # Opt-in aim_center_court shifts forehand landing X closer to court center (x = 0).
        self.assertLess(
            abs(float(res_ctr["feeds"][0]["landing_xy_m"][0])),
            abs(float(res_def["feeds"][0]["landing_xy_m"][0])),
        )

    def test_promoted_tennis_rally_gru_canonical_3_of_3_and_parity(self) -> None:
        from rl import distill_sports_policy as dsp

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "sports"
            / "trained_tennis_rally_gru_colab.json"
        )
        policy = json.loads(pol_path.read_text(encoding="ascii"))
        parity = ra.verify_recurrent_policy_parity(policy, seq_steps=16, seed=28)
        self.assertLess(float(parity["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        ev = dsp.evaluate_neural_tennis_rally(policy)
        self.assertEqual(int(ev["canonical_passed"]), 3)
        self.assertEqual(int(ev["canonical_total"]), 3)
        for name, row in ev["trials"].items():
            self.assertTrue(row["passed"], f"Canonical trial failed: {name} -> {row}")
            self.assertLessEqual(float(row["tether_peak_tension_n"]), 1e-6)
            self.assertEqual(int(row["racket_floor_scrapes"]), 0)
            self.assertEqual(int(row["non_rubber_floor_contacts"]), 0)
            self.assertGreaterEqual(float(row["min_pelvis_z_m"]), 0.80)

    def test_studio_tennis_rally_neural_preset_rollout_and_scrub_parity(self) -> None:
        import mujoco
        import numpy as np

        studio_dir = str(REPO_ROOT / "tools" / "anthro" / "studio")
        added_path = False
        if studio_dir not in sys.path:
            sys.path.insert(0, studio_dir)
            added_path = True

        stub_added: list[str] = []
        if not hasattr(mujoco, "studio"):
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
            from tools.anthro import stand_balance_qp as sbq, tennis_rally_qp as tr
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
            plug.on_apply_preset(um.ApplyPresetEvent(preset="unwelded_tennis_rally_neural"))
            spec = plug._build_spec()
            model = spec.compile()
            data = mujoco.MjData(model)
            plug.handle.model = model
            plug.handle.data = data
            plug.on_post_model(
                types.SimpleNamespace(
                    model=model, data=data, path="unwelded_tennis_rally_neural"
                )
            )

            ball_bid = int(model.body(tr.TENNIS_BALL_BODY_NAME).id)
            ball_gid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_BALL_GEOM_NAME)
            )
            racket_gids = frozenset(
                int(gid)
                for gid in range(int(model.ngeom))
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(
                    "racket_"
                )
            )
            net_gid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_NET_GEOM_NAME)
            )
            floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
            pel_id = int(model.body("pelvis").id)

            state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
            state_size = int(mujoco.mj_stateSize(model, state_spec))
            buf_launch = np.zeros(state_size, dtype=np.float64)
            buf_ongrid = np.zeros(state_size, dtype=np.float64)
            buf_midhold = np.zeros(state_size, dtype=np.float64)
            qpos_at_1700 = None

            struck = False
            hit_net = False
            crossed_net = False
            net_cross_z = None
            landed_xy = None
            prev_y = float(data.body(ball_bid).xpos[1])
            fbuf = np.zeros(6, dtype=np.float64)
            min_pz = math.inf

            for sub_k in range(350 * int(tr.TENNIS_FRAME_SKIP)):
                if sub_k == 800:
                    mujoco.mj_getState(model, data, buf_launch, state_spec)
                if sub_k == 1200:
                    mujoco.mj_getState(model, data, buf_ongrid, state_spec)
                if sub_k == 1203:
                    mujoco.mj_getState(model, data, buf_midhold, state_spec)
                ev = types.SimpleNamespace(model=model, data=data)
                plug.on_pre_step(ev)
                mujoco.mj_step(model, data)
                plug.on_post_step(ev)
                if sub_k == 1700:
                    qpos_at_1700 = data.qpos.copy()

                min_pz = min(min_pz, float(data.body(pel_id).xpos[2]))
                bp = data.body(ball_bid).xpos
                if plug._sp_launched:
                    for cid in range(int(data.ncon)):
                        con = data.contact[cid]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if g1 != ball_gid and g2 != ball_gid:
                            continue
                        og = g2 if g1 == ball_gid else g1
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(model, data, cid, fbuf)
                        fn = abs(float(fbuf[0]))
                        if og in racket_gids and fn > 1e-3:
                            struck = True
                        elif struck and og == net_gid and fn > 1e-3:
                            hit_net = True
                        elif struck and og == floor_gid and landed_xy is None and fn > 1e-3:
                            if float(bp[1]) <= tr.TENNIS_NET_Y_M:
                                landed_xy = (float(bp[0]), float(bp[1]))
                    if struck and not crossed_net and prev_y > tr.TENNIS_NET_Y_M >= float(bp[1]):
                        crossed_net = True
                        net_cross_z = float(bp[2])
                    prev_y = float(bp[1])

            rig_sum = plug._sp_monitor.summary()
            end_tilt = sbq.compute_pelvis_tilt_deg(data, pel_id)
            self.assertTrue(snaps)
            self.assertEqual(getattr(snaps[-1], "controller_kind", ""), "neural_gru")
            self.assertTrue(getattr(snaps[-1], "sports_ball_contacted", False))
            self.assertEqual(getattr(snaps[-1], "sports_shot_outcome", ""), "forehand_struck")
            self.assertIsInstance(plug._sp_controller, ntc.NeuralTaskController)
            self.assertTrue(struck)
            self.assertTrue(crossed_net)
            self.assertFalse(hit_net)
            self.assertIsNotNone(net_cross_z)
            self.assertGreater(float(net_cross_z), tr.TENNIS_NET_HEIGHT_M)
            self.assertIsNotNone(landed_xy)
            assert landed_xy is not None
            self.assertGreaterEqual(landed_xy[0], tr.OPPONENT_BOX_X_MIN)
            self.assertLessEqual(landed_xy[0], tr.OPPONENT_BOX_X_MAX)
            self.assertGreaterEqual(landed_xy[1], tr.OPPONENT_BOX_Y_MIN)
            self.assertLessEqual(landed_xy[1], tr.OPPONENT_BOX_Y_MAX)
            self.assertLessEqual(float(rig_sum["tether_peak_tension_n"]), 1e-6)
            self.assertEqual(int(rig_sum["racket_floor_scrapes"]), 0)
            self.assertEqual(int(rig_sum["non_rubber_floor_contacts"]), 0)
            self.assertGreaterEqual(min_pz, 0.80)
            self.assertLessEqual(end_tilt, 16.0)

            assert qpos_at_1700 is not None
            for start_k, buf in (
                (1203, buf_midhold),
                (1200, buf_ongrid),
                (800, buf_launch),
            ):
                mujoco.mj_setState(model, data, buf, state_spec)
                mujoco.mj_forward(model, data)
                plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
                plug._paused = False
                for _ in range(start_k, 1701):
                    ev = types.SimpleNamespace(model=model, data=data)
                    plug.on_pre_step(ev)
                    mujoco.mj_step(model, data)
                    plug.on_post_step(ev)
                self.assertLessEqual(
                    float(np.max(np.abs(data.qpos - qpos_at_1700))),
                    1e-12,
                    f"Scrub parity exceeded 1e-12 at start_k={start_k}",
                )
        finally:
            if added_path and studio_dir in sys.path:
                sys.path.remove(studio_dir)
            for name in reversed(stub_added):
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
