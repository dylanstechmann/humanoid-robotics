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
MuJoCo or NumPy is unavailable. PyTorch-specific trainer assertions gate cleanly
on ``torch`` availability so CI's non-Torch physics job passes.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Any, Iterator
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import recurrent_actor as ra  # noqa: E402
from tools.anthro import promote_recurrent_policy as prp  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
_MISSING = object()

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


def _restore_sys_modules(saved: dict[str, Any]) -> None:
    for key, val in saved.items():
        if val is _MISSING:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = val


def _load_isolated_module(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_studio_messages_stdlib() -> Any:
    """Import ``tools/anthro/studio/messages.py`` in pure stdlib with isolated stubs."""
    keys = (
        "mujoco",
        "mujoco.studio",
        "mujoco.studio.messages",
    )
    need_stub = (
        importlib.util.find_spec("mujoco") is None
        or importlib.util.find_spec("mujoco.studio") is None
    )
    saved: dict[str, Any] = {}
    attached_studio = False
    mj_parent: Any = None
    if need_stub:
        saved = {k: sys.modules.get(k, _MISSING) for k in keys}
        existing_mj = sys.modules.get("mujoco")
        m_mj = existing_mj if existing_mj is not None else types.ModuleType("mujoco")
        m_st = types.ModuleType("mujoco.studio")
        m_msg = types.ModuleType("mujoco.studio.messages")

        class _Base:
            pass

        m_msg.Event = _Base
        m_msg.Snapshot = _Base
        m_st.messages = m_msg
        if existing_mj is not None and not hasattr(existing_mj, "studio"):
            attached_studio = True
            mj_parent = existing_mj
        m_mj.studio = m_st
        sys.modules["mujoco"] = m_mj
        sys.modules["mujoco.studio"] = m_st
        sys.modules["mujoco.studio.messages"] = m_msg
    try:
        return _load_isolated_module(
            "_anthro_m31_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
    finally:
        sys.modules.pop("_anthro_m31_studio_messages", None)
        if attached_studio and mj_parent is not None and hasattr(mj_parent, "studio"):
            delattr(mj_parent, "studio")
        if saved:
            _restore_sys_modules(saved)


class _RecordingImgui:
    """Lightweight Dear ImGui recording stub for viewer GUI telemetry/tooltip checks."""

    class TableFlags:
        SizingStretchSame = 1
        NoPadOuterX = 2
        BordersInnerH = 4
        RowBg = 8
        SizingStretchProp = 16
        Borders = 32
        ScrollY = 64

    class TableColumnFlags:
        WidthFixed = 1
        WidthStretch = 2

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.tooltips: list[str] = []
        self.button_tooltips: dict[str, str] = {}
        self._last_button: str | None = None

    @staticmethod
    def Vec2(x: float, y: float) -> tuple[float, float]:
        return (float(x), float(y))

    def TextUnformatted(self, text: str) -> None:
        self.texts.append(str(text))
        self._last_button = None

    def SetItemTooltip(self, tooltip: str) -> None:
        tip = str(tooltip)
        self.tooltips.append(tip)
        if self._last_button is not None:
            self.button_tooltips[self._last_button] = tip
            self._last_button = None

    def Button(self, label: str, size: object = None) -> bool:
        del size
        self._last_button = str(label)
        return False

    @staticmethod
    def BeginTable(table_id: str, cols: int, flags: int = 0, size: object = None) -> bool:
        del table_id, cols, flags, size
        return True

    @staticmethod
    def EndTable() -> None:
        pass

    @staticmethod
    def TableSetupColumn(label: str, flags: int = 0, init_width: float = 0.0) -> None:
        del label, flags, init_width

    @staticmethod
    def TableNextRow() -> None:
        pass

    @staticmethod
    def TableNextColumn() -> None:
        pass

    @staticmethod
    def AlignTextToFramePadding() -> None:
        pass

    @staticmethod
    def SameLine() -> None:
        pass


@contextmanager
def _studio_plugin_env(*, need_viewer: bool = False) -> Iterator[tuple[Any, Any, Any]]:
    """Load Studio messages, sim_plugin, and optional viewer_plugin with full isolation."""
    import mujoco

    studio_dir_path = REPO_ROOT / "tools" / "anthro" / "studio"
    studio_dir = str(studio_dir_path)
    added_path = False
    if studio_dir not in sys.path:
        sys.path.insert(0, studio_dir)
        added_path = True

    local_keys = [
        "messages",
        "sim_plugin",
        "viewer_plugin",
        "_anthro_m31_studio_messages",
        "_anthro_m31_sim_plugin",
        "_anthro_m31_viewer_plugin",
    ]
    saved = {k: sys.modules.get(k, _MISSING) for k in local_keys}
    stub_saved: dict[str, Any] = {}
    attached_studio_attr = False

    if importlib.util.find_spec("mujoco.studio") is None:
        stub_keys = [
            "mujoco.studio",
            "mujoco.studio.messages",
            "mujoco.studio.plugin",
            "mujoco.studio.sim",
            "mujoco.studio.sim_history",
        ]
        if need_viewer:
            stub_keys.extend(
                (
                    "mujoco.studio.app",
                    "mujoco.studio.app.plugins",
                    "mujoco.studio.implot",
                )
            )
        stub_saved = {k: sys.modules.get(k, _MISSING) for k in stub_keys}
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

        class _ViewerPlugin:
            pass

        m_msg.Event = _Base
        m_msg.Snapshot = _Base
        m_msg.BuildGuiEvent = _Base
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
        m_plug.ViewerPlugin = _ViewerPlugin
        m_sim.PauseState = _PauseState
        m_hist.SimHistorySnapshot = _Base
        m_st.messages = m_msg
        m_st.plugin = m_plug
        m_st.sim = m_sim
        m_st.sim_history = m_hist

        if need_viewer:
            m_app = types.ModuleType("mujoco.studio.app")
            m_app_plug = types.ModuleType("mujoco.studio.app.plugins")
            m_implot_mod = types.ModuleType("mujoco.studio.implot")
            m_app_plug.imgui = _RecordingImgui()
            m_implot_mod.implot = types.SimpleNamespace()
            m_app.plugins = m_app_plug
            m_st.app = m_app
            m_st.implot = m_implot_mod
            sys.modules["mujoco.studio.app"] = m_app
            sys.modules["mujoco.studio.app.plugins"] = m_app_plug
            sys.modules["mujoco.studio.implot"] = m_implot_mod

        if not hasattr(mujoco, "studio"):
            attached_studio_attr = True
        mujoco.studio = m_st
        sys.modules["mujoco.studio"] = m_st
        sys.modules["mujoco.studio.messages"] = m_msg
        sys.modules["mujoco.studio.plugin"] = m_plug
        sys.modules["mujoco.studio.sim"] = m_sim
        sys.modules["mujoco.studio.sim_history"] = m_hist

    try:
        um = _load_isolated_module(
            "_anthro_m31_studio_messages", studio_dir_path / "messages.py"
        )
        sys.modules["messages"] = um
        sp = _load_isolated_module(
            "_anthro_m31_sim_plugin", studio_dir_path / "sim_plugin.py"
        )
        vp = (
            _load_isolated_module(
                "_anthro_m31_viewer_plugin", studio_dir_path / "viewer_plugin.py"
            )
            if need_viewer
            else None
        )
        yield um, sp, vp
    finally:
        if added_path and studio_dir in sys.path:
            sys.path.remove(studio_dir)
        if attached_studio_attr and hasattr(mujoco, "studio"):
            delattr(mujoco, "studio")
        if stub_saved:
            _restore_sys_modules(stub_saved)
        _restore_sys_modules(saved)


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
        from rl import decoupled_actor as da, physics_ml_utils as pmu

        self.assertEqual(len(pmu.HAND_FINGER_MUSCLE_BASE_NAMES), 31)
        self.assertEqual(len(pmu.WRIST_MUSCLE_BASE_NAMES), 6)
        self.assertEqual(len(pmu.HAND_MUSCLE_BASE_NAMES), 37)
        self.assertIs(da._HAND_MUSCLE_BASES, pmu.HAND_MUSCLE_BASE_NAMES)
        pmu_src = (REPO_ROOT / "rl" / "physics_ml_utils.py").read_text(encoding="ascii")
        self.assertIn("def apply_hand_muscle_weight_boost(", pmu_src)
        self.assertIn("def remap_step_window_weights(", pmu_src)

        ra_src = (REPO_ROOT / "rl" / "recurrent_actor.py").read_text(encoding="ascii")
        self.assertIn("man_weight_cap: float = 1.8", ra_src)

        dom_src = (REPO_ROOT / "rl" / "distill_domestic_policy.py").read_text(encoding="ascii")
        for token in (
            "--hand-muscle-weight",
            "--bal-pinch-weight",
            "--resume-stage1",
            "--stage2-man-ema-alpha",
            "--stage2-bal-handoff-weight",
        ):
            self.assertIn(token, dom_src, f"Missing domestic token {token!r}")

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        for token in (
            "--hand-muscle-weight",
            "--bal-pinch-weight",
            "--resume-stage1",
            "--stage2-man-ema-alpha",
            "--stage2-bal-handoff-weight",
        ):
            self.assertIn(token, asm_src, f"Missing assembly token {token!r}")

        es_src = (REPO_ROOT / "rl" / "finetune_recurrent_es.py").read_text(encoding="ascii")
        for token in ("--adapt-gru-hh", "--sigma-hh"):
            self.assertIn(token, es_src, f"Missing ES token {token!r}")

    def test_studio_preset_29_pancake_cooking_neural_contract(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 29)
        self.assertIn("unwelded_pancake_cooking_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_pancake_cooking_neural", msg.PLAY_MODES)
        self.assertTrue(msg.is_domestic_mode("physics_unwelded_pancake_cooking_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_pancake_cooking_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_martian_step_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_tennis_rally_neural"))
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

        # 14-clip showcase bundle <= 250 KiB including pancake_cooking_gru safety metrics.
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
        raw_pclip = next(c for c in sc_bundle["clips"] if c["clip_id"] == "pancake_cooking_gru")
        pmet = raw_pclip["metrics"]
        self.assertEqual(int(pmet["non_rubber_floor_contacts"]), 0)
        self.assertEqual(int(pmet["hot_zone_hand_contacts"]), 0)
        self.assertFalse(bool(pmet["floor_drop"]))

        # Backward compatibility: pre-M31 bundle without pancake_cooking_gru passes with explicit/None required_clip_ids.
        pre_m31_ids = tuple(cid for cid in esc.REQUIRED_CLIP_IDS if cid != "pancake_cooking_gru")
        b_pre = dict(sc_bundle)
        b_pre["clips"] = [c for c in sc_bundle["clips"] if c["clip_id"] != "pancake_cooking_gru"]
        with self.assertRaises(ValueError):
            esc.validate_showcase_clips_bundle(b_pre)
        sum_pre_explicit = esc.validate_showcase_clips_bundle(
            b_pre, required_clip_ids=pre_m31_ids
        )
        self.assertTrue(sum_pre_explicit["valid"])
        self.assertEqual(int(sum_pre_explicit["clip_count"]), len(pre_m31_ids))
        sum_pre_none = esc.validate_showcase_clips_bundle(b_pre, required_clip_ids=None)
        self.assertTrue(sum_pre_none["valid"])
        self.assertEqual(int(sum_pre_none["clip_count"]), len(pre_m31_ids))


def _qr_orthonormal(rows: int, cols: int, seed: int) -> Any:
    import numpy as np

    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((rows, cols)))
    return q[:, :cols].astype(np.float32)


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M31 physics tests",
)
class AnthroM31MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 CPU verification of M31 hand boost, gru_hh ES, pancake GRU & Studio #29."""

    def test_distiller_upfront_validation(self) -> None:
        from rl import distill_assembly_policy as dap, distill_domestic_policy as ddp

        with self.assertRaises(ValueError):
            ddp.distill_domestic_policy(
                task="fruit_juicing",
                hierarchical=False,
                resume_stage1_path="dummy_s1.json",
            )
        with self.assertRaises(ValueError):
            ddp.distill_domestic_policy(
                task="pancake_cooking",
                hierarchical=True,
                arch="decoupled_gru",
                resume_stage1_path="dummy_s1.json",
            )
        for bad_alpha in (0.0, -0.25, 1.05, float("nan")):
            with self.assertRaises(ValueError):
                ddp.distill_domestic_policy(
                    task="fruit_juicing",
                    stage2_man_ema_alpha=bad_alpha,
                )
        for bad_w in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                ddp.distill_domestic_policy(
                    task="fruit_juicing",
                    stage2_bal_handoff_weight=bad_w,
                )

        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="sapling_planting",
                hierarchical=False,
                resume_stage1_path="dummy_s1.json",
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="modular_plastic_assembly",
                hierarchical=True,
                arch="decoupled_gru",
                resume_stage1_path="dummy_s1.json",
            )
        for bad_alpha in (0.0, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                dap.distill_assembly_policy(
                    task="sapling_planting",
                    stage2_man_ema_alpha=bad_alpha,
                )
        for bad_w in (0.0, -2.0, float("nan")):
            with self.assertRaises(ValueError):
                dap.distill_assembly_policy(
                    task="sapling_planting",
                    stage2_bal_handoff_weight=bad_w,
                )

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

        # 2. Low-rank gru_w_hh ES adaptation (936 dims) with synthetic QR bases:
        #    fold_manip_es_delta_into_policy matches _apply_theta_to_compiled (< 1e-6),
        #    preserves multi-round ES lineage, and keeps balance branch untouched.
        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_pancake_cooking_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        u24 = _qr_orthonormal(126, 24, 3101)
        v_h = _qr_orthonormal(224, 12, 3102)
        v_enc = _qr_orthonormal(224, 12, 3103)
        layout = fes.compute_es_param_layout(
            rank=24,
            hidden_dim=224,
            enc_dim=224,
            hidden_rank=12,
            enc_rank=12,
            adapt_gru_hh=True,
        )
        self.assertEqual(int(layout["total_dim"]), 936)
        self.assertEqual(int(layout["n_hh"]), 432)
        rng = np.random.default_rng(31)
        theta = rng.normal(0.0, 0.005, size=(936,)).astype(np.float32)

        folded = fes.fold_manip_es_delta_into_policy(
            pol,
            theta,
            u24,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            policy_quality="m31_unit_test_fold_hh",
            es_metadata={
                "algorithm": "frozen_balance_bilateral_svd_ars_es",
                "generation": 99,
                "sigma_hh": 0.015,
                "n_hh": int(layout["n_hh"]),
                "best_theta_l2": round(float(np.linalg.norm(theta)), 4),
            },
        )
        self.assertEqual(folded["branches"]["balance"], pol["branches"]["balance"])
        self.assertNotEqual(
            folded["branches"]["manip"]["gru_w_hh_f32_b64"],
            pol["branches"]["manip"]["gru_w_hh_f32_b64"],
        )
        par = ra.verify_recurrent_policy_parity(folded, seq_steps=16, seed=31)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        # Verify _apply_theta_to_compiled matches fold_manip_es_delta_into_policy (< 1e-6).
        c_folded = ra.compile_recurrent_policy_numpy(folded)
        c_inplace = ra.compile_recurrent_policy_numpy(pol)
        man_base = c_inplace._br["manip"]
        base_hw = man_base["head_w"].copy()
        base_hb = man_base["head_b"].copy()
        base_enc = man_base["enc_w"].copy()
        base_hh = man_base["w_hh"].copy()
        fes._apply_theta_to_compiled(
            c_inplace,
            base_hw,
            base_hb,
            base_enc,
            theta,
            u24,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            base_w_hh=base_hh,
        )
        c_folded.reset()
        c_inplace.reset()
        obs_rng = np.random.default_rng(311)
        for _ in range(8):
            obs = obs_rng.normal(0.0, 0.4, size=(int(pol["obs_dim"]),)).astype(np.float32)
            diff = float(np.max(np.abs(c_folded.step(obs) - c_inplace.step(obs))))
            self.assertLess(diff, 1.0e-6)

        # Multi-round ES lineage preservation: Round 1 -> Round 2 pushes prior into history.
        prior_es = dict(pol["training_metadata"]["m30_closed_loop_es"])
        hist = folded["training_metadata"].get("m30_closed_loop_es_history", [])
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0], prior_es)
        self.assertEqual(folded["training_metadata"]["m30_closed_loop_es"]["generation"], 99)
        self.assertEqual(folded["training_metadata"]["m30_closed_loop_es"]["n_hh"], 432)
        self.assertAlmostEqual(
            float(folded["training_metadata"]["m30_closed_loop_es"]["sigma_hh"]),
            0.015,
            places=6,
        )
        theta2 = rng.normal(0.0, 0.004, size=(936,)).astype(np.float32)
        folded_r2 = fes.fold_manip_es_delta_into_policy(
            folded,
            theta2,
            u24,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            es_metadata={
                "algorithm": "frozen_balance_bilateral_svd_ars_es",
                "generation": 100,
                "sigma_hh": 0.020,
                "n_hh": int(layout["n_hh"]),
                "best_theta_l2": round(float(np.linalg.norm(theta2)), 4),
            },
        )
        hist2 = folded_r2["training_metadata"]["m30_closed_loop_es_history"]
        self.assertEqual(len(hist2), 2)
        self.assertEqual(hist2[0], prior_es)
        self.assertEqual(hist2[1]["generation"], 99)
        self.assertEqual(folded_r2["training_metadata"]["m30_closed_loop_es"]["generation"], 100)

        # ValueError guards for --adapt-gru-hh edge cases.
        with self.assertRaises(ValueError):
            fes.finetune_recurrent_es(
                base_policy_path=pol_path,
                task="pancake_cooking",
                out_path=pol_path,
                adapt_gru_hh=True,
                hidden_rank=0,
            )
        with self.assertRaises(ValueError):
            fes._apply_theta_to_compiled(
                c_inplace,
                base_hw,
                base_hb,
                base_enc,
                theta,
                u24,
                layout,
                v_h=v_h,
                v_enc=v_enc,
                base_w_hh=None,
            )

    def test_remap_step_window_weights_and_es_metadata_fields(self) -> None:
        import numpy as np

        from rl import finetune_recurrent_es as fes, physics_ml_utils as pmu

        remapped = pmu.remap_step_window_weights(
            [np.array([0.5, 1.0, 2.0, 3.0, 4.5], dtype=np.float32)],
            source_peak_weight=3.0,
            target_weight=1.5,
        )
        self.assertEqual(len(remapped), 1)
        self.assertTrue(
            np.allclose(remapped[0], np.array([1.0, 1.0, 1.25, 1.5, 1.5], dtype=np.float32))
        )

        # Verify finetune_recurrent_es populates sigma_hh, n_hh, best_theta_l2 in es_metadata.
        syn_pol = ra.make_synthetic_recurrent_policy_stdlib(
            obs_dim=1531, bal_dim=8, man_dim=8, seed=3109
        )
        syn_pol["task"] = "pancake_cooking"
        syn_pol["task_family"] = "domestic"
        u4 = _qr_orthonormal(126, 4, 3110)
        v_h = _qr_orthonormal(8, 4, 3111)
        v_enc = _qr_orthonormal(8, 4, 3112)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            base_p = tdir / "base.json"
            out_p = tdir / "out.json"
            base_p.write_text(json.dumps(syn_pol), encoding="ascii")
            fake_ev_gen0 = {
                "canon_passed": 0,
                "canon_total": 3,
                "canon_ok": False,
                "sel_passed": 0,
                "sel_total": 0,
                "sel_pass_rate": 0.0,
            }
            fake_ev_gen1 = {
                "canon_passed": 3,
                "canon_total": 3,
                "canon_ok": True,
                "sel_passed": 0,
                "sel_total": 0,
                "sel_pass_rate": 0.0,
            }

            def _fake_pair(job: dict[str, Any]) -> dict[str, Any]:
                return {
                    "cand_seed": job["cand_seed"],
                    "pos": {"fitness": 1.2, "passed_count": 1},
                    "neg": {"fitness": 0.2, "passed_count": 0},
                }

            with (
                mock.patch.object(
                    fes,
                    "_build_training_scenarios",
                    return_value=[{"name": "canon_0", "task": "pancake_cooking"}],
                ),
                mock.patch.object(fes, "_build_scene_bundle", return_value={"model": None}),
                mock.patch.object(
                    pmu,
                    "build_manip_torque_synergy_basis",
                    return_value={
                        "rank": 4,
                        "u_torque": u4,
                        "explained_variance_ratio": 0.9,
                    },
                ),
                mock.patch.object(
                    fes,
                    "build_gru_manifold_bases",
                    return_value={
                        "v_h": v_h,
                        "v_enc": v_enc,
                        "hidden_rank": 4,
                        "enc_rank": 4,
                        "hidden_var_ratio": 0.95,
                        "enc_var_ratio": 0.95,
                    },
                ),
                mock.patch.object(
                    fes,
                    "_evaluate_full_horizon",
                    side_effect=[fake_ev_gen0, fake_ev_gen1, fake_ev_gen1],
                ),
                mock.patch.object(fes, "_init_es_worker", return_value=None),
                mock.patch.object(fes, "_eval_es_pair_worker", side_effect=_fake_pair),
            ):
                rep = fes.finetune_recurrent_es(
                    base_policy_path=base_p,
                    task="pancake_cooking",
                    out_path=out_p,
                    generations=1,
                    num_pairs=2,
                    elite_pairs=1,
                    rank=4,
                    hidden_rank=4,
                    enc_rank=4,
                    sigma_hh=0.017,
                    adapt_gru_hh=True,
                    select_trials=0,
                    eval_every=1,
                    workers=1,
                    seed=31,
                )
            self.assertTrue(rep["passed"])
            out_pol = json.loads(out_p.read_text(encoding="ascii"))
            es_meta = out_pol["training_metadata"]["m30_closed_loop_es"]
            self.assertAlmostEqual(float(es_meta["sigma_hh"]), 0.017, places=6)
            self.assertEqual(int(es_meta["n_hh"]), 48)
            self.assertGreater(float(es_meta["best_theta_l2"]), 0.0)

    def test_stage2_man_ema_filtering_domestic_and_assembly(self) -> None:
        import mujoco
        import numpy as np

        from rl import (
            decoupled_actor as da,
            distill_assembly_policy as dap,
            distill_domestic_policy as ddp,
        )
        from tools.anthro import (
            fruit_juicing_qp as fjq,
            safety_harness_rig as shr,
            sapling_planting_qp as spp,
        )

        bal_idx, man_idx = da.load_muscle_branch_partition()
        raw_u = np.full((416,), 0.25, dtype=np.float64)
        raw_u[list(man_idx)] = 0.85

        class _ConstTeacher:
            def __init__(self) -> None:
                self._step_k = 0

            def compute_ctrl(
                self, model: object, data: object, **kw: object
            ) -> tuple[np.ndarray, dict[str, Any]]:
                del model, data, kw
                return raw_u.copy(), {"phase": "s2"}

        # 1. Domestic (_step_domestic_episode on fruit_juicing)
        s1_dom = ra.make_synthetic_recurrent_policy_stdlib(
            obs_dim=ddp.DOMESTIC_OBS_DIM, bal_dim=8, man_dim=8, seed=3121
        )
        s1_dom["task"] = "fruit_juicing"
        s1_dom["task_family"] = "domestic"
        s1_dom_c = ra.compile_any_policy_numpy(s1_dom)

        cfg_fj = shr.SafetyHarnessConfig()
        spec_fj, _ = fjq.build_fruit_juicing_scene_spec(
            rig_config=cfg_fj, lod="lod0", covering="none"
        )
        m_fj = spec_fj.compile()
        d_fj = mujoco.MjData(m_fj)
        mon_fj = shr.SafetyRigMonitor(m_fj, cfg_fj)

        def _run_dom(alpha: float) -> np.ndarray:
            mujoco.mj_resetDataKeyframe(m_fj, d_fj, 0)
            mujoco.mj_forward(m_fj, d_fj)
            mon_fj.reset()
            res = ddp._step_domestic_episode(
                task="fruit_juicing",
                model=m_fj,
                data=d_fj,
                monitor=mon_fj,
                compiled=None,
                teacher=_ConstTeacher(),
                beta=1.0,
                total_steps=6,
                collect=True,
                stage1_compiled=s1_dom_c,
                handoff_step=3,
                collect_range=(3, 6),
                stage2_man_ema_alpha=alpha,
            )
            return res["act"]

        act_dom_noop = _run_dom(1.0)
        act_dom_ema = _run_dom(0.30)
        self.assertEqual(act_dom_noop.shape, (3, 416))
        self.assertEqual(act_dom_ema.shape, (3, 416))
        self.assertTrue(np.allclose(act_dom_noop, raw_u[None, :], atol=1e-6))
        self.assertTrue(np.allclose(act_dom_ema[:, list(bal_idx)], raw_u[list(bal_idx)], atol=1e-6))
        # Verify recurrence on manip indices: a[t] = 0.7 * a[t-1] + 0.3 * raw_u
        self.assertFalse(np.allclose(act_dom_ema[0, list(man_idx)], raw_u[list(man_idx)], atol=1e-3))
        self.assertTrue(
            np.allclose(
                act_dom_ema[1, list(man_idx)],
                0.70 * act_dom_ema[0, list(man_idx)] + 0.30 * raw_u[list(man_idx)],
                atol=1e-5,
            )
        )
        self.assertTrue(
            np.allclose(
                act_dom_ema[2, list(man_idx)],
                0.70 * act_dom_ema[1, list(man_idx)] + 0.30 * raw_u[list(man_idx)],
                atol=1e-5,
            )
        )

        # 2. Assembly (_step_assembly_episode on sapling_planting)
        s1_asm = ra.make_synthetic_recurrent_policy_stdlib(
            obs_dim=dap.ASSEMBLY_OBS_DIM, bal_dim=8, man_dim=8, seed=3122
        )
        s1_asm["task"] = "sapling_planting"
        s1_asm["task_family"] = "assembly"
        s1_asm_c = ra.compile_any_policy_numpy(s1_asm)

        cfg_sp = shr.SafetyHarnessConfig(enable_tether=True, tether_slack_m=0.30)
        spec_sp, _ = spp.build_sapling_planting_scene_spec(
            rig_config=cfg_sp, lod="lod0", covering="elastomer_rubber"
        )
        m_sp = spec_sp.compile()
        d_sp = mujoco.MjData(m_sp)
        mon_sp = shr.SafetyRigMonitor(m_sp, cfg_sp)

        def _run_asm(alpha: float) -> np.ndarray:
            mujoco.mj_resetDataKeyframe(m_sp, d_sp, 0)
            mujoco.mj_forward(m_sp, d_sp)
            mon_sp.reset()
            res = dap._step_assembly_episode(
                task="sapling_planting",
                model=m_sp,
                data=d_sp,
                monitor=mon_sp,
                compiled=None,
                teacher=_ConstTeacher(),
                beta=1.0,
                total_steps=6,
                collect=True,
                stage1_compiled=s1_asm_c,
                handoff_step=3,
                collect_range=(3, 6),
                stage2_man_ema_alpha=alpha,
            )
            return res["act"]

        act_asm_noop = _run_asm(1.0)
        act_asm_ema = _run_asm(0.30)
        self.assertEqual(act_asm_noop.shape, (3, 416))
        self.assertEqual(act_asm_ema.shape, (3, 416))
        self.assertTrue(np.allclose(act_asm_noop, raw_u[None, :], atol=1e-6))
        self.assertTrue(np.allclose(act_asm_ema[:, list(bal_idx)], raw_u[list(bal_idx)], atol=1e-6))
        self.assertFalse(np.allclose(act_asm_ema[0, list(man_idx)], raw_u[list(man_idx)], atol=1e-3))
        self.assertTrue(
            np.allclose(
                act_asm_ema[1, list(man_idx)],
                0.70 * act_asm_ema[0, list(man_idx)] + 0.30 * raw_u[list(man_idx)],
                atol=1e-5,
            )
        )
        self.assertTrue(
            np.allclose(
                act_asm_ema[2, list(man_idx)],
                0.70 * act_asm_ema[1, list(man_idx)] + 0.30 * raw_u[list(man_idx)],
                atol=1e-5,
            )
        )

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for trainer cap & Stage-2 weighting checks")
    def test_man_weight_cap_torch_trainers_and_stage2_resume_weighting(self) -> None:
        import numpy as np

        from rl import (
            decoupled_actor as da,
            distill_assembly_policy as dap,
            distill_domestic_policy as ddp,
            physics_ml_utils as pmu,
        )

        bal_idx, man_idx = da.load_muscle_branch_partition()
        finger_pos = [
            pos
            for pos, act_i in enumerate(man_idx)
            if pos % 2 == 0 and act_i >= 0
        ][:30]
        del finger_pos
        # Boost first 31 manip entries to 6.0 and keep remaining manip entries at 1.0.
        f0_w = np.ones((416,), dtype=np.float32)
        boosted_act = list(man_idx)[:31]
        f0_w[boosted_act] = 6.0

        obs_dim = 64
        x_ep = [np.random.default_rng(1).normal(0.0, 0.5, size=(16, obs_dim)).astype(np.float32)]
        y_ep = [np.random.default_rng(2).uniform(0.1, 0.9, size=(16, 416)).astype(np.float32)]

        # 1. DecoupledGRUSequenceTrainer man_weight_cap=1.8 vs 6.0
        t_cap18 = ra.DecoupledGRUSequenceTrainer(obs_dim, bal_dim=8, man_dim=8, seed=7, device="cpu")
        t_cap60 = ra.DecoupledGRUSequenceTrainer(obs_dim, bal_dim=8, man_dim=8, seed=7, device="cpu")
        t_cap18.train_episodes(
            x_ep, y_ep, f0_w, epochs=2, ep_batch_size=1, chunk_len=16, lr=1e-2,
            man_weight_cap=1.8, rng=np.random.default_rng(9),
        )
        t_cap60.train_episodes(
            x_ep, y_ep, f0_w, epochs=2, ep_batch_size=1, chunk_len=16, lr=1e-2,
            man_weight_cap=6.0, rng=np.random.default_rng(9),
        )
        hw18 = t_cap18.model.man_branch.head.weight.detach().numpy()
        hw60 = t_cap60.model.man_branch.head.weight.detach().numpy()
        bw18 = t_cap18.model.bal_branch.head.weight.detach().numpy()
        bw60 = t_cap60.model.bal_branch.head.weight.detach().numpy()
        self.assertTrue(np.allclose(bw18, bw60, atol=1e-6))
        self.assertGreater(float(np.max(np.abs(hw60[:31] - hw18[:31]))), 1e-4)

        # 2. _DecoupledDomesticTorchMLP man_weight_cap=1.8 vs 6.0
        dm18 = ddp._DecoupledDomesticTorchMLP(
            obs_dim, (16, 16), (16, 16), seed=7, device="cpu", lr=1e-2
        )
        dm60 = ddp._DecoupledDomesticTorchMLP(
            obs_dim, (16, 16), (16, 16), seed=7, device="cpu", lr=1e-2
        )
        dm18.train_epochs(
            x_ep[0], y_ep[0], f0_w, epochs=3, batch_size=8, lr=1e-2, weight_decay=1e-5,
            rng=np.random.default_rng(9), man_weight_cap=1.8,
        )
        dm60.train_epochs(
            x_ep[0], y_ep[0], f0_w, epochs=3, batch_size=8, lr=1e-2, weight_decay=1e-5,
            rng=np.random.default_rng(9), man_weight_cap=6.0,
        )
        self.assertTrue(
            np.allclose(
                dm18.model.bal_net[-1].weight.detach().numpy(),
                dm60.model.bal_net[-1].weight.detach().numpy(),
                atol=1e-6,
            )
        )
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        dm60.model.man_net[-1].weight.detach().numpy()[:31]
                        - dm18.model.man_net[-1].weight.detach().numpy()[:31]
                    )
                )
            ),
            1e-4,
        )

        # 3. _DecoupledTorchTrainer (assembly) man_weight_cap=1.8 vs 6.0
        am18 = dap._DecoupledTorchTrainer(
            obs_dim, bal_hidden=(16, 16), man_hidden=(16, 16), seed=7, device="cpu"
        )
        am60 = dap._DecoupledTorchTrainer(
            obs_dim, bal_hidden=(16, 16), man_hidden=(16, 16), seed=7, device="cpu"
        )
        am18.train_epochs(
            x_ep[0], y_ep[0], f0_w, epochs=3, batch_size=8, lr=1e-2,
            rng=np.random.default_rng(9), man_weight_cap=1.8,
        )
        am60.train_epochs(
            x_ep[0], y_ep[0], f0_w, epochs=3, batch_size=8, lr=1e-2,
            rng=np.random.default_rng(9), man_weight_cap=6.0,
        )
        self.assertTrue(
            np.allclose(
                am18.model.bal_net[-1].weight.detach().numpy(),
                am60.model.bal_net[-1].weight.detach().numpy(),
                atol=1e-6,
            )
        )
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        am60.model.man_net[-1].weight.detach().numpy()[:31]
                        - am18.model.man_net[-1].weight.detach().numpy()[:31]
                    )
                )
            ),
            1e-4,
        )

        # 4. Hierarchical resume validation (task/obs_dim mismatch), s1_logs/s1_hist resumed entry,
        #    and Stage-2 default ep_step_weights vs opt-in stage2_bal_handoff_weight.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bad_task_s1 = ra.make_synthetic_recurrent_policy_stdlib(
                obs_dim=ddp.DOMESTIC_OBS_DIM, bal_dim=24, man_dim=24, seed=11
            )
            bad_task_s1["task"] = "pancake_cooking"
            bad_task_p = tdir / "bad_task.json"
            bad_task_p.write_text(json.dumps(bad_task_s1), encoding="ascii")
            with self.assertRaises(ValueError):
                ddp.distill_domestic_policy(
                    task="fruit_juicing",
                    arch="decoupled_gru",
                    hierarchical=True,
                    resume_stage1_path=bad_task_p,
                )
            with self.assertRaises(ValueError):
                dap.distill_assembly_policy(
                    task="sapling_planting",
                    arch="decoupled_gru",
                    hierarchical=True,
                    resume_stage1_path=bad_task_p,
                )

            bad_obs_s1 = ra.make_synthetic_recurrent_policy_stdlib(
                obs_dim=1515, bal_dim=24, man_dim=24, seed=12
            )
            bad_obs_s1["task"] = "fruit_juicing"
            bad_obs_p = tdir / "bad_obs.json"
            bad_obs_p.write_text(json.dumps(bad_obs_s1), encoding="ascii")
            with self.assertRaises(ValueError):
                ddp.distill_domestic_policy(
                    task="fruit_juicing",
                    arch="decoupled_gru",
                    hierarchical=True,
                    resume_stage1_path=bad_obs_p,
                )

            valid_dom_s1 = ra.make_synthetic_recurrent_policy_stdlib(
                obs_dim=ddp.DOMESTIC_OBS_DIM, bal_dim=24, man_dim=24, seed=13
            )
            valid_dom_s1["task"] = "fruit_juicing"
            valid_dom_s1["task_family"] = "domestic"
            dom_s1_p = tdir / "valid_dom_s1.json"
            dom_s1_p.write_text(json.dumps(valid_dom_s1), encoding="ascii")

            valid_asm_s1 = ra.make_synthetic_recurrent_policy_stdlib(
                obs_dim=dap.ASSEMBLY_OBS_DIM, bal_dim=24, man_dim=24, seed=14
            )
            valid_asm_s1["task"] = "sapling_planting"
            valid_asm_s1["task_family"] = "assembly"
            asm_s1_p = tdir / "valid_asm_s1.json"
            asm_s1_p.write_text(json.dumps(valid_asm_s1), encoding="ascii")

            captured: list[dict[str, Any]] = []

            class _MockTrainer:
                def __init__(self, obs_d: int, *, bal_dim: int, man_dim: int, **kw: Any) -> None:
                    del kw
                    self._rec = ra.make_synthetic_recurrent_policy_stdlib(
                        obs_dim=obs_d, bal_dim=bal_dim, man_dim=man_dim, seed=15
                    )

                def train_episodes(self, *args: Any, **kwargs: Any) -> tuple[float, float]:
                    del args
                    captured.append(dict(kwargs))
                    return 0.01, 0.02

                def export_branches(self) -> dict[str, Any]:
                    return self._rec["branches"]

            fake_w = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            fake_dom_ep = {
                "obs": np.zeros((3, ddp.DOMESTIC_OBS_DIM), dtype=np.float32),
                "act": np.zeros((3, 416), dtype=np.float32),
                "step_weights": fake_w,
            }
            fake_asm_ep = (
                np.zeros((3, dap.ASSEMBLY_OBS_DIM), dtype=np.float32),
                np.zeros((3, 416), dtype=np.float32),
                {"step_weights": fake_w, "passed": True},
            )
            fake_ev = {
                "passed": True,
                "passed_count": 3,
                "total_trials": 3,
                "trials": {
                    "t0": {"tether_peak_tension_n": 0.0, "min_pelvis_z_m": 0.94, "xy_err_mm": 1.0}
                },
            }

            with (
                mock.patch.object(ra, "DecoupledGRUSequenceTrainer", _MockTrainer),
                mock.patch.object(ddp, "_collect_domestic_episode", return_value=fake_dom_ep),
                mock.patch.object(ddp, "evaluate_fruit_juicing_stage1_hybrid", return_value=fake_ev),
                mock.patch.object(ddp, "evaluate_domestic_policy_float64", return_value=fake_ev),
                mock.patch.object(
                    ra,
                    "verify_hierarchical_recurrent_policy_parity",
                    return_value={"passed": True, "max_abs_diff_stdlib_vs_numpy": 1e-7},
                ),
            ):
                dom_out_def = tdir / "dom_def.json"
                rep_dom_def = ddp.distill_domestic_policy(
                    task="fruit_juicing",
                    arch="decoupled_gru",
                    hierarchical=True,
                    stage2_rounds=1,
                    episodes_per_round=1,
                    stage1_gru_dim=128,
                    stage2_gru_dim=16,
                    resume_stage1_path=dom_s1_p,
                    stage2_man_ema_alpha=0.35,
                    hand_muscle_weight=4.0,
                    bal_pinch_weight=1.5,
                    workers=1,
                    device="cpu",
                    out_path=dom_out_def,
                    seed=31,
                )
                dom_out_opt = tdir / "dom_opt.json"
                ddp.distill_domestic_policy(
                    task="fruit_juicing",
                    arch="decoupled_gru",
                    hierarchical=True,
                    stage2_rounds=1,
                    episodes_per_round=1,
                    stage1_gru_dim=128,
                    stage2_gru_dim=16,
                    resume_stage1_path=dom_s1_p,
                    stage2_man_ema_alpha=0.35,
                    stage2_bal_handoff_weight=1.5,
                    workers=1,
                    device="cpu",
                    out_path=dom_out_opt,
                    seed=31,
                )
            self.assertTrue(rep_dom_def["stage1_rounds"][0]["resumed"])
            self.assertEqual(rep_dom_def["stage1_rounds"][0]["path"], dom_s1_p.name)
            dom_pol_def = json.loads(dom_out_def.read_text(encoding="ascii"))
            dom_meta = dom_pol_def["training_metadata"]
            self.assertEqual(int(dom_meta["stage1_gru_dim"]), 24)
            self.assertEqual(dom_meta["resumed_stage1"], dom_s1_p.name)
            self.assertAlmostEqual(float(dom_meta["stage2_man_ema_alpha"]), 0.35, places=6)
            self.assertIsNone(dom_meta["stage2_bal_handoff_weight"])
            self.assertIsNotNone(captured[0]["ep_step_weights"])
            self.assertIsNone(captured[0]["ep_bal_step_weights"])
            self.assertIsNone(captured[0]["ep_man_step_weights"])
            self.assertIsNone(captured[1]["ep_step_weights"])
            self.assertTrue(
                np.allclose(
                    captured[1]["ep_bal_step_weights"][0],
                    pmu.remap_step_window_weights(
                        [fake_w], source_peak_weight=3.0, target_weight=1.5
                    )[0],
                )
            )
            self.assertIsNotNone(captured[1]["ep_man_step_weights"])
            captured.clear()

            with (
                mock.patch.object(ra, "DecoupledGRUSequenceTrainer", _MockTrainer),
                mock.patch.object(dap, "_collect_worker", return_value=fake_asm_ep),
                mock.patch.object(dap, "evaluate_sapling_stage1_hybrid", return_value=fake_ev),
                mock.patch.object(dap, "evaluate_assembly_policy", return_value=fake_ev),
                mock.patch.object(
                    ra,
                    "verify_hierarchical_recurrent_policy_parity",
                    return_value={"passed": True, "max_abs_diff_stdlib_vs_numpy": 1e-7},
                ),
            ):
                asm_out_def = tdir / "asm_def.json"
                rep_asm_def = dap.distill_assembly_policy(
                    task="sapling_planting",
                    arch="decoupled_gru",
                    hierarchical=True,
                    stage2_rounds=1,
                    episodes_per_round=1,
                    stage1_gru_dim=128,
                    stage2_gru_dim=16,
                    resume_stage1_path=asm_s1_p,
                    stage2_man_ema_alpha=0.40,
                    hand_muscle_weight=4.0,
                    bal_pinch_weight=1.5,
                    workers=1,
                    device="cpu",
                    out_path=asm_out_def,
                    seed=31,
                )
                asm_out_opt = tdir / "asm_opt.json"
                dap.distill_assembly_policy(
                    task="sapling_planting",
                    arch="decoupled_gru",
                    hierarchical=True,
                    stage2_rounds=1,
                    episodes_per_round=1,
                    stage1_gru_dim=128,
                    stage2_gru_dim=16,
                    resume_stage1_path=asm_s1_p,
                    stage2_man_ema_alpha=0.40,
                    stage2_bal_handoff_weight=1.5,
                    workers=1,
                    device="cpu",
                    out_path=asm_out_opt,
                    seed=31,
                )
            self.assertTrue(rep_asm_def["stage1_history"][0]["resumed"])
            self.assertEqual(rep_asm_def["stage1_history"][0]["path"], asm_s1_p.name)
            asm_pol_def = json.loads(asm_out_def.read_text(encoding="ascii"))
            asm_meta = asm_pol_def["training_metadata"]
            self.assertEqual(int(asm_meta["stage1_gru_dim"]), 24)
            self.assertEqual(asm_meta["resumed_stage1"], asm_s1_p.name)
            self.assertAlmostEqual(float(asm_meta["stage2_man_ema_alpha"]), 0.40, places=6)
            self.assertIsNone(asm_meta["stage2_bal_handoff_weight"])
            self.assertIsNotNone(captured[0]["ep_step_weights"])
            self.assertIsNone(captured[0]["ep_bal_step_weights"])
            self.assertIsNone(captured[0]["ep_man_step_weights"])
            self.assertIsNone(captured[1]["ep_step_weights"])
            self.assertTrue(
                np.allclose(
                    captured[1]["ep_bal_step_weights"][0],
                    pmu.remap_step_window_weights(
                        [fake_w], source_peak_weight=3.0, target_weight=1.5
                    )[0],
                )
            )
            self.assertIsNotNone(captured[1]["ep_man_step_weights"])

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

        thread_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in thread_vars}
        try:
            for k in thread_vars:
                os.environ[k] = "1"
            evh = he.evaluate_heldout(
                pol,
                "pancake_cooking",
                seed=9001,
                num_trials=12,
                workers=min(4, os.cpu_count() or 1),
            )
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        self.assertGreaterEqual(int(evh["passed_count"]), 9)
        for nm, r in evh["trials"].items():
            self.assertLessEqual(float(r["tether_peak_tension_n"]), 1e-6, f"Tether on {nm}")
            self.assertEqual(int(r["hot_zone_hand_contacts"]), 0, f"Hot contact on {nm}")
            self.assertFalse(bool(r["floor_drop"]), f"Floor drop on {nm}")

    def test_record_pancake_cooking_gru_safety_metrics(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        clip = esc._record_pancake_cooking_gru(4)
        met = clip["metrics"]
        self.assertTrue(met["passed"])
        self.assertEqual(int(met["non_rubber_floor_contacts"]), 0)
        self.assertEqual(int(met["hot_zone_hand_contacts"]), 0)
        self.assertFalse(bool(met["floor_drop"]))

    def test_studio_preset_29_viewer_telemetry_and_tooltips(self) -> None:
        with _studio_plugin_env(need_viewer=True) as (um, sp, vp):
            del sp
            self.assertIsNotNone(vp)
            rec_imgui = _RecordingImgui()
            with mock.patch.object(vp, "imgui", rec_imgui):
                viewer = vp.AnthroViewerPlugin()
                snap = um.PlaybackStateSnapshot(
                    play_mode="physics_unwelded_pancake_cooking_neural",
                    active_preset="unwelded_pancake_cooking_neural",
                    controller_kind="neural_gru",
                    policy_quality="distilled_es_pancake_cooking_gru_colab_m31",
                    domestic_scene="pancake_cooking",
                    domestic_phase="s2_spatula_flip_invert",
                    domestic_primary_metric=1.0,
                    domestic_secondary_metric=-0.985,
                    domestic_status="inverted",
                    domestic_tether_tension_n=0.0,
                    domestic_hazard_count=0,
                    domestic_non_rubber_contacts=0,
                    pelvis_tilt_deg=5.2,
                    balance_upright=True,
                    balance_bilateral_support=True,
                    com_z=0.942,
                    r_foot_force_n=390.0,
                    l_foot_force_n=390.0,
                    peak_act=0.45,
                    sim_time=5.75,
                )
                viewer.on_state_snapshot(snap)
                viewer.build_header_gui()
                viewer.build_presets_gui()
                viewer.build_telemetry_gui()

            for label in (
                "Domestic Phase",
                "Primary / Secondary",
                "Domestic Status",
                "Tether Tension",
                "Hazards / Non-Rubber",
                "Pelvis Tilt",
                "Balance Upright",
                "Bilateral Support",
                "Controller",
                "Policy Quality",
                "NEURAL GRU (zero-QP)",
                "distilled_es_pancake_cooking_gru_colab_m31",
            ):
                self.assertIn(label, rec_imgui.texts, f"Missing telemetry text {label!r}")

            header_tip = rec_imgui.tooltips[0]
            self.assertIn("distilled_es_pancake_cooking_gru_colab_m31", header_tip)
            self.assertNotIn("smoke_untrained", header_tip)

            p29_btn = "Pancake Cooking (Neural GRU)###PresetUnweldedPancakeNeuralBtn"
            self.assertIn(p29_btn, rec_imgui.button_tooltips)
            self.assertNotIn("DecoupledAnthroGRU", rec_imgui.button_tooltips[p29_btn])

    def test_studio_pancake_cooking_neural_preset_rollout_and_scrub_parity(self) -> None:
        import mujoco
        import numpy as np

        with _studio_plugin_env(need_viewer=False) as (um, sp, _):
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
            self.assertEqual(
                getattr(snaps[-1], "policy_quality", ""),
                "distilled_es_pancake_cooking_gru_colab_m31",
            )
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


if __name__ == "__main__":
    unittest.main()
