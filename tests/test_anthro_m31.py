"""Milestone 31 verification tests: hand-finger weight boost (62 muscles),
unclamped man_weight_cap, Stage-2 manip EMA chatter suppression, low-rank
recurrent gru_w_hh ES adaptation, promoted zero-QP floating-base
pancake_cooking recurrent GRU (3/3 canonical, 9/12 = 75.0% unseen seed=9001,
11/12 plate landings, 12/12 upright 0.0 N tether, 3.159e-6 16-step parity),
MuJoCo Studio Preset #29 (unwelded_pancake_cooking_neural with <= 1e-12
on-grid and mid-hold SimHistory scrub/resume parity), and 14-clip <= 250 KiB
showcase bundle validation.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / Gymnasium tests run in CI's physics job and skip cleanly when
MuJoCo or NumPy is unavailable.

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
from typing import Any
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

M31_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "physics_ml_utils.py",
    REPO_ROOT / "rl" / "recurrent_actor.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "tests" / "test_anthro_m31.py",
    REPO_ROOT / "README.md",
    REPO_ROOT / "rl" / "README.md",
    REPO_ROOT / "docs" / "anthro-01-model-audit.md",
    REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "README.md",
    REPO_ROOT / "tools" / "anthro" / "studio" / "README.md",
)

ALL_PROMOTED_RECURRENT_POLICIES: tuple[str, ...] = (
    "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
    "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
)


def _load_studio_messages_stdlib() -> Any:
    """Import ``tools/anthro/studio/messages.py`` in pure stdlib with a minimal stub."""
    studio_dir = str(REPO_ROOT / "tools" / "anthro" / "studio")
    added_path = False
    if studio_dir not in sys.path:
        sys.path.insert(0, studio_dir)
        added_path = True
    stubbed: list[str] = []
    if "mujoco.studio.messages" not in sys.modules:
        m_mj = sys.modules.get("mujoco") or types.ModuleType("mujoco")
        m_st = types.ModuleType("mujoco.studio")
        m_msg = types.ModuleType("mujoco.studio.messages")

        class _Base:
            pass

        m_msg.Event = _Base
        m_msg.Snapshot = _Base
        m_st.messages = m_msg
        m_mj.studio = m_st
        for nm, mod in (
            ("mujoco", m_mj),
            ("mujoco.studio", m_st),
            ("mujoco.studio.messages", m_msg),
        ):
            if nm not in sys.modules:
                sys.modules[nm] = mod
                stubbed.append(nm)
    try:
        import messages as studio_messages  # type: ignore[import-not-found]

        return studio_messages
    finally:
        if added_path and studio_dir in sys.path:
            sys.path.remove(studio_dir)
        for nm in reversed(stubbed):
            sys.modules.pop(nm, None)


class AnthroM31StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 31 tests: hygiene, API contracts, pancake GRU, Studio #29 & 14 clips."""

    def test_m31_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M31_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M31 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m31_hand_boost_ema_and_gru_hh_api_contracts(self) -> None:
        from rl import physics_ml_utils as pmu

        self.assertEqual(len(pmu.HAND_FINGER_MUSCLE_BASE_NAMES), 31)
        pmu_src = (REPO_ROOT / "rl" / "physics_ml_utils.py").read_text(encoding="ascii")
        self.assertIn("def apply_hand_muscle_weight_boost(", pmu_src)

        ra_src = (REPO_ROOT / "rl" / "recurrent_actor.py").read_text(encoding="ascii")
        self.assertIn("man_weight_cap: float = 1.8", ra_src)

        dom_src = (REPO_ROOT / "rl" / "distill_domestic_policy.py").read_text(encoding="ascii")
        for token in (
            "--hand-muscle-weight",
            "--bal-pinch-weight",
            "--resume-stage1",
            "--stage2-man-ema-alpha",
        ):
            self.assertIn(token, dom_src, f"Missing domestic token {token!r}")

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        for token in ("--hand-muscle-weight", "--bal-pinch-weight", "--resume-stage1"):
            self.assertIn(token, asm_src, f"Missing assembly token {token!r}")

        es_src = (REPO_ROOT / "rl" / "finetune_recurrent_es.py").read_text(encoding="ascii")
        for token in ("--adapt-gru-hh", "--sigma-hh"):
            self.assertIn(token, es_src, f"Missing ES token {token!r}")

    def test_studio_preset_29_pancake_cooking_neural_contract(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 29)
        self.assertIn("unwelded_pancake_cooking_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_pancake_cooking_neural", msg.PLAY_MODES)
        spec = msg.WORKBENCH_PRESET_SPECS["unwelded_pancake_cooking_neural"]
        self.assertFalse(spec["pelvis_weld_stand"])
        self.assertEqual(spec["domestic_scene"], "pancake_cooking")
        self.assertEqual(spec["play_mode"], "physics_unwelded_pancake_cooking_neural")
        self.assertEqual(
            spec["policy_relpath"],
            "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json",
        )

        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn('"pancake_cooking"', ntc_src)
        self.assertIn("trained_pancake_cooking_gru_colab.json", ntc_src)

    def test_promoted_m31_pancake_gru_zero_demotions_and_14clip_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_pancake_cooking_gru_colab.json"
        )
        fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
        self.assertTrue(pol_path.exists(), f"Missing promoted pancake GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing pancake GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(int(pol["obs_dim"]), 1531)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(pol["task"], "pancake_cooking")
        self.assertEqual(pol["task_family"], "domestic")
        self.assertEqual(
            pol["policy_quality"],
            "distilled_es_pancake_cooking_gru_colab_m31",
        )
        self.assertEqual(int(pol["branches"]["balance"]["hidden_dim"]), 224)
        self.assertEqual(int(pol["branches"]["manip"]["hidden_dim"]), 224)
        self.assertIn("m30_closed_loop_es", pol.get("training_metadata", {}))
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

        # Zero demotions: all 7 M24-M31 promoted recurrent policies + fixtures intact.
        for rel in ALL_PROMOTED_RECURRENT_POLICIES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Promoted policy missing: {rel}")
            f = p.with_name(f"{p.stem}_parity_fixture.json")
            self.assertTrue(f.exists(), f"Parity fixture missing: {f.name}")

        # 14-clip showcase bundle <= 250 KiB including pancake_cooking_gru.
        self.assertIn("pancake_cooking_gru", esc.REQUIRED_CLIP_IDS)
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        summary = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(int(summary["clip_count"]), 14)
        self.assertLessEqual(int(summary["size_bytes"]), esc.MAX_BUNDLE_BYTES)
        self.assertIn("pancake_cooking_gru", summary["clips"])
        pclip = summary["clips"]["pancake_cooking_gru"]
        self.assertTrue(pclip["passed"])
        self.assertEqual(pclip["controller_type"], "neural_decoupled_gru")
        self.assertEqual(pclip["venue_tag"], "habitat_kitchen")


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M31 physics tests",
)
class AnthroM31MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 CPU verification of M31 hand boost, gru_hh ES, pancake GRU & Studio #29."""

    def test_m31_hand_muscle_weight_boost_and_adapt_gru_hh_folding_parity(self) -> None:
        import mujoco
        import numpy as np

        from rl import decoupled_actor as da, finetune_recurrent_es as fes, physics_ml_utils as pmu
        from rl.export_policy import DEFAULT_PHYSICS_XML_PATH

        m = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML_PATH))
        bal_idx, _ = da.load_muscle_branch_partition()
        base_w = np.ones((416,), dtype=np.float32)

        # 1. Zero boost is exact no-op; hand_weight=6.0 boosts exact 62 finger/thumb muscles.
        w_noop = pmu.apply_hand_muscle_weight_boost(m, base_w, hand_weight=0.0)
        self.assertEqual(float(np.max(np.abs(w_noop - base_w))), 0.0)

        w_boost = pmu.apply_hand_muscle_weight_boost(m, base_w, hand_weight=6.0)
        boosted_mask = w_boost > 1.0 + 1e-6
        self.assertEqual(int(np.sum(boosted_mask)), 62)
        self.assertTrue(np.allclose(w_boost[boosted_mask], 6.0))
        self.assertEqual(int(np.sum(boosted_mask[list(bal_idx)])), 0)

        # 2. Low-rank gru_w_hh ES adaptation (936 dims) folds cleanly with frozen balance.
        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_pancake_cooking_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        sc_list = fes._build_training_scenarios(
            "pancake_cooking", train_seed=31001, num_rand=0, include_canonical=True
        )
        b0 = fes._build_scene_bundle(sc_list[0])
        man_idx = [int(i) for i in pol["branches"]["manip"]["actuator_indices"]]
        u24 = pmu.build_manip_torque_synergy_basis(b0["model"], rank=24, man_indices=man_idx)[
            "u_torque"
        ]
        mb = fes.build_gru_manifold_bases(pol, b0, hidden_rank=12, enc_rank=12)
        layout = fes.compute_es_param_layout(
            rank=24,
            hidden_dim=224,
            enc_dim=224,
            hidden_rank=12,
            enc_rank=12,
            adapt_gru_hh=True,
        )
        self.assertEqual(int(layout["total_dim"]), 936)
        rng = np.random.default_rng(31)
        theta = rng.normal(0.0, 0.005, size=(936,)).astype(np.float32)
        folded = fes.fold_manip_es_delta_into_policy(
            pol,
            theta,
            u24,
            layout,
            v_h=mb["v_h"],
            v_enc=mb["v_enc"],
            policy_quality="m31_unit_test_fold_hh",
        )
        self.assertEqual(folded["branches"]["balance"], pol["branches"]["balance"])
        self.assertNotEqual(
            folded["branches"]["manip"]["gru_w_hh_f32_b64"],
            pol["branches"]["manip"]["gru_w_hh_f32_b64"],
        )
        par = ra.verify_recurrent_policy_parity(folded, seq_steps=16, seed=31)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

    def test_promoted_m31_pancake_gru_float64_canonical_and_unseen_heldout(self) -> None:
        from rl import distill_domestic_policy as ddp, heldout_eval as he

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_pancake_cooking_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        par = ra.verify_recurrent_policy_parity(pol, seq_steps=16, seed=25)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        evc = ddp.evaluate_domestic_policy_float64(pol, task="pancake_cooking")
        self.assertTrue(evc["passed"], f"Canonical pancake failed: {evc}")
        self.assertEqual(int(evc["passed_count"]), 3)
        for nm, r in evc["trials"].items():
            self.assertTrue(r["passed"], f"Canonical trial failed: {nm} -> {r}")
            self.assertTrue(r["end_on_plate"])
            self.assertLessEqual(float(r["end_pancake_up_cos"]), -0.95)
            self.assertLessEqual(float(r["tether_peak_tension_n"]), 1e-6)
            self.assertEqual(int(r["hot_zone_hand_contacts"]), 0)
            self.assertFalse(bool(r["floor_drop"]))

        evh = he.evaluate_heldout(pol, "pancake_cooking", seed=9001, num_trials=12, workers=1)
        self.assertGreaterEqual(int(evh["passed_count"]), 9)
        for nm, r in evh["trials"].items():
            self.assertLessEqual(float(r["tether_peak_tension_n"]), 1e-6, f"Tether on {nm}")
            self.assertEqual(int(r["hot_zone_hand_contacts"]), 0, f"Hot contact on {nm}")
            self.assertFalse(bool(r["floor_drop"]), f"Floor drop on {nm}")

    def test_studio_pancake_cooking_neural_preset_rollout_and_scrub_parity(self) -> None:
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
            from tools.anthro import pancake_cooking_qp as pcq, stand_balance_qp as sbq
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
            plug.on_apply_preset(um.ApplyPresetEvent(preset="unwelded_pancake_cooking_neural"))
            spec = plug._build_spec()
            model = spec.compile()
            data = mujoco.MjData(model)
            plug.handle.model = model
            plug.handle.data = data
            plug.on_post_model(
                types.SimpleNamespace(
                    model=model, data=data, path="unwelded_pancake_cooking_neural"
                )
            )

            pel_id = int(model.body("pelvis").id)
            pk_bid = int(model.body(pcq.PANCAKE_BODY_NAME).id)
            px, py = pcq.PLATE_CENTER_XY

            state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
            state_size = int(mujoco.mj_stateSize(model, state_spec))
            buf_ongrid = np.zeros(state_size, dtype=np.float64)
            buf_midhold = np.zeros(state_size, dtype=np.float64)
            qpos_at_3500 = None
            min_pz = math.inf

            for sub_k in range(1150 * 5):
                if sub_k == 3000:
                    mujoco.mj_getState(model, data, buf_ongrid, state_spec)
                if sub_k == 3003:
                    mujoco.mj_getState(model, data, buf_midhold, state_spec)
                ev = types.SimpleNamespace(model=model, data=data)
                plug.on_pre_step(ev)
                mujoco.mj_step(model, data)
                plug.on_post_step(ev)
                if sub_k == 3500:
                    qpos_at_3500 = data.qpos.copy()
                min_pz = min(min_pz, float(data.body(pel_id).xpos[2]))

            rig_sum = plug._dom_monitor.summary()
            end_tilt = sbq.compute_pelvis_tilt_deg(data, pel_id)
            pk_xyz = data.body(pk_bid).xpos
            pk_cos = float(data.body(pk_bid).xmat[8])
            on_plate = (
                math.hypot(float(pk_xyz[0]) - px, float(pk_xyz[1]) - py) <= 0.138
                and abs(float(pk_xyz[2]) - (pcq.PLATE_SURFACE_Z + pcq.PANCAKE_HALF_H_M)) <= 0.025
            )
            self.assertTrue(snaps)
            self.assertEqual(getattr(snaps[-1], "controller_kind", ""), "neural_gru")
            self.assertEqual(getattr(snaps[-1], "domestic_status", ""), "inverted")
            self.assertIsInstance(plug._dom_controller, ntc.NeuralTaskController)
            self.assertTrue(on_plate)
            self.assertLessEqual(pk_cos, -0.95)
            self.assertLessEqual(float(rig_sum["tether_peak_tension_n"]), 1e-6)
            self.assertEqual(int(rig_sum["non_rubber_floor_contacts"]), 0)
            self.assertGreaterEqual(min_pz, 0.80)
            self.assertLessEqual(end_tilt, 16.0)

            assert qpos_at_3500 is not None
            for start_k, buf in ((3003, buf_midhold), (3000, buf_ongrid)):
                mujoco.mj_setState(model, data, buf, state_spec)
                mujoco.mj_forward(model, data)
                plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
                plug._paused = False
                for _ in range(start_k, 3501):
                    ev = types.SimpleNamespace(model=model, data=data)
                    plug.on_pre_step(ev)
                    mujoco.mj_step(model, data)
                    plug.on_post_step(ev)
                self.assertLessEqual(
                    float(np.max(np.abs(data.qpos - qpos_at_3500))),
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
