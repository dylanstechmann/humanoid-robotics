"""Milestone 23 modular unit & integration tests (Tracks A, B, C, D, E).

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

from rl import decoupled_actor as da  # noqa: E402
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

M23_SOURCE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "modular_plastic_assembly_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "rl" / "decoupled_actor.py",
    REPO_ROOT / "rl" / "assembly_env.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_qp_policy.py",
    REPO_ROOT / "rl" / "train_mjwarp_ppo.py",
    REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tests" / "test_anthro_m23.py",
)

ASSEMBLY_POLICIES_DIR = REPO_ROOT / "robots" / "anthro-01" / "policies" / "assembly"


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
            "_anthro_m23_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_anthro_m23_studio_messages"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_anthro_m23_studio_messages", None)
        for name in reversed(stub_added):
            sys.modules.pop(name, None)


class AnthroM23StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 23 hygiene, zero-wood, decoupled-actor, and Studio checks."""

    def test_m23_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M23_SOURCE_FILES:
            self.assertTrue(path.is_file(), f"Missing M23 file: {path}")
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

    def test_simulation_only_and_zero_wood_guardrails(self) -> None:
        for rel in (
            "tools/anthro/modular_plastic_assembly_qp.py",
            "tools/anthro/sapling_planting_qp.py",
            "rl/assembly_env.py",
            "rl/distill_assembly_policy.py",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="ascii")
            self.assertIn("simulation_only", text)
            self.assertIn("physical_operation_authorized", text)
            ast.parse(text, filename=rel)
        text_a = (REPO_ROOT / "tools/anthro/modular_plastic_assembly_qp.py").read_text(encoding="ascii")
        self.assertIn("WOOD_USED: bool = False", text_a)
        text_b = (REPO_ROOT / "tools/anthro/sapling_planting_qp.py").read_text(encoding="ascii")
        self.assertIn("WOOD_CUTTING_USED: bool = False", text_b)
        self.assertIn("NON_DESTRUCTIVE_STEWARDSHIP: bool = True", text_b)
        for text in (text_a, text_b):
            self.assertIn("manufacturing_release", text)
            self.assertIn("protective_functions_qualified", text)
            self.assertNotIn("chainsaw", text.lower())
        viewer_text = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py"
        ).read_text(encoding="ascii")
        self.assertIn("SIMULATION ONLY / smoke_untrained", viewer_text)

    def test_studio_messages_registers_22_presets_and_assembly_modes(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 22)
        for preset, mode, scene in (
            (
                "unwelded_modular_assembly",
                "physics_unwelded_modular_assembly_qp",
                "modular_plastic_assembly",
            ),
            (
                "unwelded_sapling_planting",
                "physics_unwelded_sapling_planting_qp",
                "sapling_planting",
            ),
        ):
            self.assertIn(preset, msg.WORKBENCH_PRESETS)
            self.assertIn(mode, msg.PLAY_MODES)
            spec = msg.WORKBENCH_PRESET_SPECS[preset]
            self.assertFalse(bool(spec["pelvis_weld_stand"]))
            self.assertEqual(spec["play_mode"], mode)
            self.assertEqual(spec["physical_covering"], "elastomer_rubber")
            self.assertEqual(spec["assembly_scene"], scene)

    def test_decoupled_actor_partition_pure_stdlib(self) -> None:
        bal_idx, man_idx = da.load_muscle_branch_partition()
        self.assertEqual(len(bal_idx), da.BALANCE_MUSCLE_COUNT)
        self.assertEqual(len(man_idx), da.MANIP_MUSCLE_COUNT)
        self.assertEqual(len(bal_idx) + len(man_idx), ACTION_DIM)
        self.assertEqual(set(bal_idx) & set(man_idx), set())
        self.assertEqual(set(bal_idx) | set(man_idx), set(range(ACTION_DIM)))
        self.assertEqual(da.classify_actuator_branch("DELT1_r"), "manip")
        self.assertEqual(da.classify_actuator_branch("FPL_l"), "manip")
        self.assertEqual(da.classify_actuator_branch("soleus_r"), "balance")

    def test_promoted_assembly_policies_ascii_and_stdlib_parity(self) -> None:
        if not ASSEMBLY_POLICIES_DIR.is_dir():
            return
        policy_files = sorted(
            p
            for p in ASSEMBLY_POLICIES_DIR.glob("*.json")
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
                    "humanoid-robotics/anthro-assembly-policy/1",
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
class AnthroM23PhysicsAndStudioTests(unittest.TestCase):
    """MuJoCo 4.1.0 Track A/B physics verification, covering guard, and Studio parity tests."""

    def test_bioprinted_skin_deferred_raises_value_error(self) -> None:
        from tools.anthro import modular_plastic_assembly_qp as mpa
        from tools.anthro import sapling_planting_qp as spp

        with self.assertRaises(ValueError):
            mpa.build_modular_assembly_scene_spec(covering="bioprinted_skin", lod="lod0")
        with self.assertRaises(ValueError):
            spp.build_sapling_planting_scene_spec(covering="bioprinted_skin", lod="lod0")

    def test_track_a_modular_assembly_nominal_and_fail_closed(self) -> None:
        from tools.anthro import modular_plastic_assembly_qp as mpa

        self.assertFalse(mpa.WOOD_USED)
        by_name = {t.name: t for t in mpa.default_modular_assembly_suite_trials()}

        nom = mpa.run_modular_assembly_trial(by_name["nominal_earth_panel_and_pin"])
        self.assertTrue(nom["passed"], f"Nominal modular assembly failed: {nom}")
        self.assertFalse(nom["wood_used"])
        self.assertTrue(nom["simulation_only"])
        self.assertFalse(nom["physical_operation_authorized"])
        self.assertLessEqual(nom["panel_xy_err_mm"], 8.0)
        self.assertLessEqual(nom["panel_z_err_mm"], 15.0)
        self.assertGreaterEqual(nom["panel_upright_cos"], 0.97)
        self.assertGreaterEqual(nom["pin_upright_cos"], 0.94)
        self.assertTrue(nom["pin_seated_in_bore"])
        self.assertEqual(nom["peak_tether_tension_n"], 0.0)
        self.assertEqual(nom["non_rubber_floor_contacts"], 0)

        limp = mpa.run_modular_assembly_trial(by_name["fail_closed_tonic_limp_collapse"])
        self.assertFalse(limp["passed"])
        self.assertTrue(limp["expectation_met"])
        self.assertGreater(limp["peak_tether_tension_n"], 50.0)
        self.assertGreaterEqual(limp["min_pelvis_z_m"], 0.60)

        obstr = mpa.run_modular_assembly_trial(by_name["fail_closed_obstructed_slot_misaligned"])
        self.assertFalse(obstr["passed"])
        self.assertTrue(obstr["expectation_met"])
        self.assertGreater(obstr["panel_xy_err_mm"], 8.0)

    def test_track_b_sapling_planting_nominal_and_fail_closed(self) -> None:
        from tools.anthro import sapling_planting_qp as spp

        self.assertFalse(spp.WOOD_CUTTING_USED)
        self.assertTrue(spp.NON_DESTRUCTIVE_STEWARDSHIP)
        by_name = {t.name: t for t in spp.default_sapling_planting_suite_trials()}

        nom = spp.run_sapling_planting_trial(by_name["nominal_earth_sapling_plant"])
        self.assertTrue(nom["passed"], f"Nominal sapling planting failed: {nom}")
        self.assertFalse(nom["wood_cutting_used"])
        self.assertTrue(nom["non_destructive_stewardship"])
        self.assertTrue(nom["simulation_only"])
        self.assertFalse(nom["physical_operation_authorized"])
        self.assertLessEqual(nom["cavity_xy_err_mm"], 36.0)
        self.assertGreaterEqual(nom["stem_upright_cos"], 0.96)
        self.assertGreater(nom["tamp_contact_substeps_l"], 0)
        self.assertGreater(nom["tamp_contact_substeps_r"], 0)
        self.assertGreaterEqual(nom["crouch_drop_mm"], 12.0)
        self.assertEqual(nom["peak_tether_tension_n"], 0.0)
        self.assertEqual(nom["non_rubber_floor_contacts"], 0)

        limp = spp.run_sapling_planting_trial(by_name["fail_closed_tonic_limp_collapse"])
        self.assertFalse(limp["passed"])
        self.assertTrue(limp["expectation_met"])
        self.assertGreater(limp["peak_tether_tension_n"], 50.0)
        self.assertGreaterEqual(limp["min_pelvis_z_m"], 0.60)

        blocked = spp.run_sapling_planting_trial(by_name["fail_closed_blocked_cavity_reject"])
        self.assertFalse(blocked["passed"])
        self.assertTrue(blocked["expectation_met"])

    @unittest.skipUnless(HAS_MJWARP, "mujoco_warp 4.1.0 required")
    def test_track_a_mjwarp_zero_overflow(self) -> None:
        from tools.anthro import modular_plastic_assembly_qp as mpa

        rep = mpa.run_modular_assembly_mjwarp_check(nworld=2, steps=10)
        self.assertTrue(rep["passed"], f"MJWarp modular assembly check failed: {rep}")
        self.assertEqual(rep["overflow_bits"], 0)
        self.assertTrue(rep["nan_free"])

    def test_studio_assembly_presets_exact_t0_and_sim_history_scrub_parity(self) -> None:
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
                env_covering_suite as ecs,
                modular_plastic_assembly_qp as mpa,
                sapling_planting_qp as spp,
                workbench_reach_qp as wqp,
            )

            for preset_name in (
                "unwelded_modular_assembly",
                "unwelded_sapling_planting",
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
                ecs.apply_non_bio_covering_and_gravity(
                    m_ref, covering="elastomer_rubber", gravity_g=1.0
                )
                d_ref = mujoco.MjData(m_ref)
                mujoco.mj_resetDataKeyframe(m_ref, d_ref, 0)
                mujoco.mj_forward(m_ref, d_ref)
                topo = wqp.build_coupling_topology()
                if preset_name == "unwelded_modular_assembly":
                    ref_ctrl_obj: object = mpa.UnweldedModularAssemblyController(
                        m_ref,
                        topo,
                        data_ref=d_ref,
                        covering="elastomer_rubber",
                        gravity_g=1.0,
                        include_pin_stage=True,
                    )
                    ref_ctrl_obj.reset(0.05, 0.0, data=d_ref)
                else:
                    ref_ctrl_obj = spp.UnweldedSaplingPlantingController(
                        m_ref,
                        topo,
                        data_ref=d_ref,
                        covering="elastomer_rubber",
                        gravity_g=1.0,
                    )
                    ref_ctrl_obj.reset(0.05, 0.0)
                dt_ctrl = float(m_ref.opt.timestep) * frame_skip
                ref_u0, _ = ref_ctrl_obj.compute_ctrl(m_ref, d_ref, ctrl_step=0, dt_ctrl=dt_ctrl)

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
                self.assertEqual(getattr(last_snap, "assembly_tether_tension_n"), 0.0)
                self.assertEqual(getattr(last_snap, "assembly_non_rubber_contacts"), 0)
        finally:
            for name in reversed(stub_added):
                sys.modules.pop(name, None)


@unittest.skipUnless(HAS_MUJOCO and HAS_GYMNASIUM, "MuJoCo 4.1.0 and Gymnasium required")
class AnthroM23AssemblyRLTests(unittest.TestCase):
    """Gymnasium assembly env, decoupled block-diagonal sparsity, DAgger smoke, and rollout tests."""

    def test_assembly_env_reset_step_all_tasks(self) -> None:
        from rl.assembly_env import (
            ACTION_DIM as ACT_D,
            ASSEMBLY_OBS_DIM,
            AnthroAssemblyEnv,
        )

        for task in ("modular_plastic_assembly", "sapling_planting"):
            env = AnthroAssemblyEnv(task=task, max_episode_steps=20, seed=23)
            obs, info = env.reset(seed=23)
            self.assertEqual(obs.shape, (ASSEMBLY_OBS_DIM,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(bool(np.all(np.isfinite(obs))))
            self.assertEqual(info["task"], task)
            obs2, rew, term, trunc, info2 = env.step(
                np.full((ACT_D,), 0.05, dtype=np.float32)
            )
            self.assertEqual(obs2.shape, (ASSEMBLY_OBS_DIM,))
            self.assertTrue(bool(np.all(np.isfinite(obs2))))
            self.assertIsInstance(rew, float)
            self.assertFalse(term)
            self.assertFalse(trunc)
            self.assertEqual(info2["tether_tension_n"], 0.0)

    def test_decoupled_actor_block_diagonal_sparsity_and_parity(self) -> None:
        from rl.assembly_env import ASSEMBLY_OBS_DIM, build_assembly_policy_dict, verify_assembly_policy_parity

        bal_idx, man_idx = da.load_muscle_branch_partition()
        rng = np.random.default_rng(23)
        hb = (32, 24)
        hm = (28, 20)
        bal_w = [
            rng.normal(0.0, 0.05, size=(hb[0], ASSEMBLY_OBS_DIM)).astype(np.float32),
            rng.normal(0.0, 0.10, size=(hb[1], hb[0])).astype(np.float32),
            rng.normal(0.0, 0.10, size=(len(bal_idx), hb[1])).astype(np.float32),
        ]
        bal_b = [
            np.zeros(hb[0], dtype=np.float32),
            np.zeros(hb[1], dtype=np.float32),
            np.full(len(bal_idx), 0.1, dtype=np.float32),
        ]
        man_w = [
            rng.normal(0.0, 0.05, size=(hm[0], ASSEMBLY_OBS_DIM)).astype(np.float32),
            rng.normal(0.0, 0.10, size=(hm[1], hm[0])).astype(np.float32),
            rng.normal(0.0, 0.10, size=(len(man_idx), hm[1])).astype(np.float32),
        ]
        man_b = [
            np.zeros(hm[0], dtype=np.float32),
            np.zeros(hm[1], dtype=np.float32),
            np.full(len(man_idx), 0.15, dtype=np.float32),
        ]
        layers = da.pack_decoupled_layers_to_standard_mlp(
            obs_dim=ASSEMBLY_OBS_DIM,
            bal_weights=bal_w,
            bal_biases=bal_b,
            man_weights=man_w,
            man_biases=man_b,
            bal_indices=bal_idx,
            man_indices=man_idx,
        )
        sp_rep = da.verify_block_diagonal_sparsity(
            layers, bal_hidden=hb, man_hidden=hm, bal_indices=bal_idx, man_indices=man_idx
        )
        self.assertTrue(sp_rep["strictly_block_diagonal"])
        self.assertEqual(sp_rep["max_offdiag_l1"], 0.0)
        self.assertEqual(sp_rep["max_offdiag_l2"], 0.0)

        pol = build_assembly_policy_dict(
            task="modular_plastic_assembly",
            layers=layers,
            obs_mean=np.zeros(ASSEMBLY_OBS_DIM, dtype=np.float32),
            obs_std=np.ones(ASSEMBLY_OBS_DIM, dtype=np.float32),
            policy_quality="unit_test_decoupled",
        )
        par = verify_assembly_policy_parity(pol)
        self.assertTrue(par["passed"])
        self.assertLess(par["max_abs_diff_stdlib_vs_numpy"], 1e-5)

    def test_assembly_dagger_numpy_smoke_and_parity(self) -> None:
        from rl.distill_assembly_policy import distill_assembly_policy

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_out = tdir / "smoke_assembly.json"
            par_out = tdir / "smoke_assembly_parity.json"
            rep = distill_assembly_policy(
                task="modular_plastic_assembly",
                arch="mlp",
                rounds=1,
                episodes_per_round=1,
                bal_hidden=(24, 24),
                man_hidden=(24, 24),
                epochs=2,
                batch_size=32,
                workers=1,
                device="cpu",
                max_steps=40,
                out_path=p_out,
                parity_out_path=par_out,
                seed=23,
            )
            self.assertTrue(p_out.is_file())
            self.assertTrue(par_out.is_file())
            self.assertTrue(rep["parity"]["passed"])
            self.assertLess(rep["parity"]["max_abs_diff_stdlib_vs_numpy"], 1e-5)

    def test_promoted_assembly_neural_policies_float64_rollouts(self) -> None:
        if not ASSEMBLY_POLICIES_DIR.is_dir():
            return
        from rl.distill_assembly_policy import evaluate_assembly_policy

        for pol_path in sorted(
            p
            for p in ASSEMBLY_POLICIES_DIR.glob("*.json")
            if not p.name.endswith("_parity_fixture.json")
        ):
            pol = json.loads(pol_path.read_text(encoding="ascii"))
            task = str(pol["task"])
            ev = evaluate_assembly_policy(pol, task=task)
            self.assertTrue(ev["passed"], f"Promoted {pol_path.name} failed float64 eval: {ev}")


if __name__ == "__main__":
    unittest.main()
