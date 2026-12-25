"""Milestone 22 modular unit & integration tests (Tracks A, B, C, D, E).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0 / Gymnasium / mujoco_warp / Studio
tests run automatically whenever those optional dependencies are installed.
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

try:
    import mujoco_warp  # type: ignore[import-not-found]

    HAS_MJWARP = True
except ImportError:
    mujoco_warp = None
    HAS_MJWARP = False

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

M22_SOURCE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "fruit_juicing_qp.py",
    REPO_ROOT / "tools" / "anthro" / "pancake_cooking_qp.py",
    REPO_ROOT / "tools" / "anthro" / "laundry_handling_qp.py",
    REPO_ROOT / "rl" / "domestic_env.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m22.py",
)

DOMESTIC_POLICIES_DIR = REPO_ROOT / "robots" / "anthro-01" / "policies" / "domestic"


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
            "_anthro_m22_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m22_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m22_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM22StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 22 hygiene, safety-boundary, and Studio schema checks."""

    def test_m22_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M22_SOURCE_FILES:
            self.assertTrue(path.is_file(), f"Missing M22 file: {path}")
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
            "tools/anthro/fruit_juicing_qp.py",
            "tools/anthro/pancake_cooking_qp.py",
            "tools/anthro/laundry_handling_qp.py",
            "rl/domestic_env.py",
            "rl/distill_domestic_policy.py",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="ascii")
            self.assertIn("simulation_only", text)
            self.assertIn("physical_operation_authorized", text)
            ast.parse(text, filename=rel)
        viewer_text = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("SIMULATION ONLY / smoke_untrained", viewer_text)

    def test_studio_messages_registers_20_presets_and_domestic_modes(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 20)
        for preset, mode, scene in (
            (
                "unwelded_fruit_juicing",
                "physics_unwelded_fruit_juicing_qp",
                "fruit_juicing",
            ),
            (
                "unwelded_pancake_cooking",
                "physics_unwelded_pancake_cooking_qp",
                "pancake_cooking",
            ),
            (
                "unwelded_laundry_handling",
                "physics_unwelded_laundry_handling_qp",
                "laundry_handling",
            ),
        ):
            self.assertIn(preset, msg.WORKBENCH_PRESETS)
            self.assertIn(mode, msg.PLAY_MODES)
            spec = msg.WORKBENCH_PRESET_SPECS[preset]
            self.assertFalse(bool(spec["pelvis_weld_stand"]))
            self.assertEqual(spec["play_mode"], mode)
            self.assertEqual(spec["physical_covering"], "elastomer_rubber")
            self.assertEqual(spec["domestic_scene"], scene)

    def test_promoted_domestic_policies_ascii_and_stdlib_parity(self) -> None:
        if not DOMESTIC_POLICIES_DIR.is_dir():
            return
        policy_files = sorted(
            p
            for p in DOMESTIC_POLICIES_DIR.glob("*.json")
            if not p.name.endswith("_parity_fixture.json")
        )
        for pol_path in policy_files:
            fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
            self.assertTrue(fix_path.is_file(), f"Missing parity fixture for {pol_path.name}")
            for p in (pol_path, fix_path):
                raw = p.read_text(encoding="utf-8")
                self.assertTrue(raw.isascii(), f"Non-ASCII in {p.name}")
                self.assertIsNone(FORBIDDEN_PATH_RE.search(raw))
            pol = json.loads(pol_path.read_text(encoding="ascii"))
            fix = json.loads(fix_path.read_text(encoding="ascii"))
            self.assertIn(
                pol["schema"],
                (
                    "humanoid-robotics/anthro-domestic-policy/1",
                    "humanoid-robotics/anthro-recurrent-policy/1",
                    "humanoid-robotics/anthro-hierarchical-recurrent-policy/1",
                ),
            )
            self.assertTrue(pol["simulation_only"])
            self.assertFalse(pol["physical_operation_authorized"])
            self.assertEqual(pol["obs_dim"], OBS_DIM + 16)
            self.assertEqual(pol["action_dim"], ACTION_DIM)
            self.assertTrue(fix["passed"])
            if pol["schema"] == "humanoid-robotics/anthro-hierarchical-recurrent-policy/1":
                from rl.recurrent_actor import verify_hierarchical_recurrent_parity_fixture_stdlib

                max_err = verify_hierarchical_recurrent_parity_fixture_stdlib(pol, fix)
                self.assertLess(max_err, 1e-5)
            elif pol["schema"] == "humanoid-robotics/anthro-recurrent-policy/1":
                from rl.recurrent_actor import verify_recurrent_parity_fixture_stdlib

                max_err = verify_recurrent_parity_fixture_stdlib(pol, fix)
                self.assertLess(max_err, 1e-5)
            else:
                max_err = 0.0
                for sample in fix["samples"]:
                    obs = decode_f32_b64(sample["obs_f32_b64"], OBS_DIM + 16)
                    expected = decode_f32_b64(sample["action_f32_b64"], ACTION_DIM)
                    out = infer_policy_stdlib(pol, obs)
                    self.assertEqual(len(out), ACTION_DIM)
                    for a, b in zip(out, expected, strict=True):
                        self.assertTrue(math.isfinite(a) and 0.0 <= a <= 1.0)
                        max_err = max(max_err, abs(a - float(b)))
                self.assertLess(max_err, 1e-5)


@unittest.skipUnless(HAS_MUJOCO, "MuJoCo 4.1.0 required")
class AnthroM22PhysicsAndStudioTests(unittest.TestCase):
    """MuJoCo 4.1.0 Track A/B/C physics verification and Studio parity tests."""

    def test_track_a_fruit_juicing_nominal_and_missing_fail_closed(self) -> None:
        from tools.anthro import fruit_juicing_qp as fjq

        by_name = {t.name: t for t in fjq.build_default_fruit_juicing_trials()}
        nom = fjq.run_fruit_juicing_trial(by_name["nominal_citrus_juice_press"], lod="lod0")
        self.assertTrue(nom["passed"], f"Nominal fruit juicing failed: {nom}")
        self.assertTrue(nom["summary"]["fruit_loaded_in_cup"])
        self.assertGreaterEqual(nom["summary"]["juice_yield_ml"], 30.0)
        self.assertGreaterEqual(nom["summary"]["max_crush_force_n"], 20.0)
        self.assertEqual(nom["summary"]["finger_pinch_penetrations"], 0)
        self.assertEqual(nom["summary"]["tether_peak_tension_n"], 0.0)
        self.assertEqual(nom["summary"]["non_rubber_floor_contacts"], 0)

        # Fail-closed tonic limp arrests safely on overhead tether.
        limp = fjq.run_fruit_juicing_trial(by_name["fail_closed_tonic_limp_collapse"], lod="lod0")
        self.assertTrue(limp["passed"], f"Fruit juicing limp check failed: {limp}")
        self.assertGreater(limp["summary"]["tether_peak_tension_n"], 50.0)
        self.assertGreaterEqual(limp["summary"]["min_pelvis_z_m"], 0.60)

        # Fail-closed missing fruit produces zero crush force and zero juice yield.
        missing = fjq.run_fruit_juicing_trial(
            by_name["fail_closed_missing_fruit_zero_yield"], lod="lod0"
        )
        self.assertFalse(missing["passed"])
        self.assertEqual(missing["summary"]["juice_yield_ml"], 0.0)
        self.assertEqual(missing["summary"]["max_crush_force_n"], 0.0)

    def test_track_b_pancake_cooking_nominal_two_sided_and_hot_zone_probe(self) -> None:
        from tools.anthro import pancake_cooking_qp as pcq

        trials = pcq.build_default_pancake_trials()
        nom = pcq.run_pancake_cooking_trial(trials[0], lod="lod0")
        self.assertTrue(nom["passed"], f"Nominal pancake cooking failed: {nom}")
        self.assertLessEqual(nom["summary"]["end_pancake_up_cos"], -0.95)
        self.assertTrue(nom["summary"]["end_on_plate"])
        self.assertEqual(nom["summary"]["hot_zone_hand_contacts"], 0)
        self.assertEqual(nom["summary"]["tether_peak_tension_n"], 0.0)

        two = pcq.run_pancake_cooking_trial(trials[1], lod="lod0")
        self.assertTrue(two["passed"], f"Two-sided pancake cooking failed: {two}")
        self.assertTrue(two["summary"]["end_on_griddle"])
        self.assertGreaterEqual(two["summary"]["side_b_cook_s"], pcq.COOK_TARGET_SIDE_B_S)

        hot = pcq.run_pancake_cooking_trial(trials[5], lod="lod0")
        self.assertFalse(hot["passed"])
        self.assertGreater(hot["summary"]["hot_zone_hand_contacts"], 0)
        self.assertIn("hot_zone_hand_contact", hot["failure_reasons"])

    def test_track_c_laundry_tier1_tier2_flexcomp_and_fail_closed(self) -> None:
        from tools.anthro import laundry_handling_qp as lhq

        trials = lhq.build_default_laundry_trials()
        t1 = lhq.run_laundry_handling_trial(trials[0], lod="lod0")
        self.assertTrue(t1["passed"], f"Tier 1 hinged laundry failed: {t1}")
        self.assertLessEqual(t1["summary"]["min_folded_area_ratio"], 0.50)
        self.assertGreaterEqual(t1["summary"]["end_in_basket_fraction"], 0.99)
        self.assertFalse(t1["summary"]["floor_drop"])
        self.assertEqual(t1["summary"]["tether_peak_tension_n"], 0.0)

        t2 = lhq.run_laundry_handling_trial(trials[2], lod="lod0")
        self.assertTrue(t2["passed"], f"Tier 2 flexcomp laundry failed: {t2}")
        self.assertEqual(t2["summary"]["nflexvert"], 36)
        self.assertLessEqual(t2["summary"]["min_folded_area_ratio"], 0.72)
        self.assertGreaterEqual(t2["summary"]["end_in_basket_fraction"], 0.88)
        self.assertEqual(t2["summary"]["tether_peak_tension_n"], 0.0)

        idle = lhq.run_laundry_handling_trial(trials[4], lod="lod0")
        self.assertFalse(idle["passed"])
        self.assertEqual(idle["summary"]["end_in_basket_fraction"], 0.0)

    @unittest.skipUnless(HAS_MJWARP, "mujoco_warp 4.1.0 required")
    def test_track_c_tier2_flexcomp_mjwarp_zero_overflow(self) -> None:
        from tools.anthro import laundry_handling_qp as lhq

        rep = lhq.run_flexcomp_mjwarp_capacity_check(lod="lod0")
        self.assertTrue(rep["passed"], f"MJWarp flexcomp check failed: {rep}")
        self.assertEqual(rep["overflow_bits"], 0)
        self.assertEqual(rep["nflexvert"], 36)
        self.assertGreaterEqual(rep["nconmax"], 350)
        self.assertGreaterEqual(rep["njmax"], 1800)

    def test_studio_domestic_presets_exact_t0_and_sim_history_scrub_parity(self) -> None:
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
            from tools.anthro import (
                fruit_juicing_qp as fjq,
                laundry_handling_qp as lhq,
                pancake_cooking_qp as pcq,
                safety_harness_rig as shr,
                workbench_reach_qp as wqp,
            )

            for preset_name in (
                "unwelded_fruit_juicing",
                "unwelded_pancake_cooking",
                "unwelded_laundry_handling",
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

                frame_skip = 5
                m_ref = plug._build_spec().compile()
                shr.apply_safety_rig_runtime(m_ref, plug._dom_rig_cfg)
                d_ref = mujoco.MjData(m_ref)
                mujoco.mj_resetDataKeyframe(m_ref, d_ref, 0)
                mujoco.mj_forward(m_ref, d_ref)
                topo = wqp.build_coupling_topology()
                if preset_name == "unwelded_fruit_juicing":
                    ref_ctrl_obj: object = fjq.UnweldedFruitJuicingController(
                        m_ref, topo, data_ref=d_ref
                    )
                elif preset_name == "unwelded_pancake_cooking":
                    ref_ctrl_obj = pcq.UnweldedPancakeCookingController(
                        m_ref, topo, data_ref=d_ref, flip_target="plate"
                    )
                else:
                    ref_ctrl_obj = lhq.UnweldedLaundryHandlingController(
                        m_ref, topo, data_ref=d_ref, garment_tier="hinged_garment"
                    )
                ref_ctrl_obj.reset(0.05, 0.0)
                ref_u0, _ = ref_ctrl_obj.compute_ctrl(m_ref, d_ref)

                state_spec = int(mujoco.mjtState.mjSTATE_FULLPHYSICS) | int(
                    mujoco.mjtState.mjSTATE_WARMSTART
                )
                state_size = int(mujoco.mj_stateSize(model, state_spec))
                hist_buf = np.zeros(state_size, dtype=np.float64)
                hist_ctrl = np.zeros(int(model.nu), dtype=np.float64)
                for k in range(50):
                    if k == 25:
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
                for _ in range(25, 50):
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
                self.assertEqual(getattr(last_snap, "domestic_tether_tension_n"), 0.0)
                self.assertEqual(getattr(last_snap, "domestic_non_rubber_contacts"), 0)
        finally:
            for name in reversed(stub_added):
                sys.modules.pop(name, None)


@unittest.skipUnless(HAS_MUJOCO and HAS_GYMNASIUM, "MuJoCo 4.1.0 and Gymnasium required")
class AnthroM22DomesticRLTests(unittest.TestCase):
    """Gymnasium domestic env, DAgger smoke, and promoted neural rollout tests."""

    def test_domestic_env_reset_step_all_tasks(self) -> None:
        from rl.domestic_env import (
            ACTION_DIM as ACT_D,
            DOMESTIC_OBS_DIM,
            AnthroDomesticEnv,
        )

        for task in ("fruit_juicing", "pancake_cooking", "laundry_handling"):
            env = AnthroDomesticEnv(task=task, max_episode_steps=20, seed=22)
            obs, info = env.reset(seed=22)
            self.assertEqual(obs.shape, (DOMESTIC_OBS_DIM,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(bool(np.all(np.isfinite(obs))))
            self.assertEqual(info["task"], task)
            obs2, rew, term, trunc, info2 = env.step(
                np.full((ACT_D,), 0.05, dtype=np.float32)
            )
            self.assertEqual(obs2.shape, (DOMESTIC_OBS_DIM,))
            self.assertTrue(bool(np.all(np.isfinite(obs2))))
            self.assertIsInstance(rew, float)
            self.assertFalse(term)
            self.assertFalse(trunc)
            self.assertEqual(info2["tether_tension_n"], 0.0)

    def test_domestic_dagger_numpy_smoke_and_parity(self) -> None:
        from rl.distill_domestic_policy import distill_domestic_policy

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_out = tdir / "smoke_laundry.json"
            par_out = tdir / "smoke_laundry_parity.json"
            rep = distill_domestic_policy(
                task="laundry_handling",
                rounds=1,
                episodes_per_round=1,
                hidden_dims=(32,),
                epochs=2,
                batch_size=128,
                workers=1,
                device="numpy",
                out_path=p_out,
                parity_out_path=par_out,
                seed=22,
            )
            self.assertTrue(p_out.is_file())
            self.assertTrue(par_out.is_file())
            self.assertTrue(rep["parity"]["passed"])
            self.assertLess(rep["parity"]["max_abs_diff_stdlib_vs_numpy"], 1e-5)

    def test_promoted_domestic_neural_policies_float64_rollouts(self) -> None:
        if not DOMESTIC_POLICIES_DIR.is_dir():
            return
        from rl.distill_domestic_policy import evaluate_domestic_policy_float64

        for pol_path in sorted(
            p
            for p in DOMESTIC_POLICIES_DIR.glob("*.json")
            if not p.name.endswith("_parity_fixture.json")
        ):
            pol = json.loads(pol_path.read_text(encoding="ascii"))
            if pol.get("schema") != "humanoid-robotics/anthro-domestic-policy/1":
                continue
            task = str(pol["task"])
            ev = evaluate_domestic_policy_float64(pol, task=task)
            self.assertTrue(ev["passed"], f"Promoted {pol_path.name} failed float64 eval: {ev}")


if __name__ == "__main__":
    unittest.main()
