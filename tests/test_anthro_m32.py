"""Milestone 32 verification tests: 290-muscle balance torque-synergy SVD basis,
full-body Balance+Manip bilateral-SVD ES for hierarchical Stage-2 policies,
branch-weight warm-start loader (load_branches_from_policy), opt-in
stage2_high_clearance sapling teacher, promoted zero-QP floating-base 18.6 s
hierarchical 2-skill fruit_juicing GRU (3/3 canonical, 9/12 = 75.0% unseen
seed=9001, 12/12 loaded & juiced 85.0 mL, 12/12 upright 0.0 N tether,
3.64e-6 cross-handoff 16-step parity), MuJoCo Studio Preset #30
(unwelded_fruit_juicing_neural with <= 1e-12 on-grid and mid-hold
cross-handoff SimHistory scrub/resume parity), and 15-clip <= 250 KiB showcase
bundle validation.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / Gymnasium tests run in CI's physics job and skip cleanly when
MuJoCo or NumPy is unavailable. PyTorch-specific assertions gate cleanly on
``torch`` availability so CI's non-Torch physics job passes.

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

M32_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "physics_ml_utils.py",
    REPO_ROOT / "rl" / "recurrent_actor.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "tests" / "test_anthro_m32.py",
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
    "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json",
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
            "_anthro_m32_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
    finally:
        sys.modules.pop("_anthro_m32_studio_messages", None)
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
        "_anthro_m32_studio_messages",
        "_anthro_m32_sim_plugin",
        "_anthro_m32_viewer_plugin",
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
            "_anthro_m32_studio_messages", studio_dir_path / "messages.py"
        )
        sys.modules["messages"] = um
        sp = _load_isolated_module(
            "_anthro_m32_sim_plugin", studio_dir_path / "sim_plugin.py"
        )
        vp = (
            _load_isolated_module(
                "_anthro_m32_viewer_plugin", studio_dir_path / "viewer_plugin.py"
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


class AnthroM32StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 32 tests: hygiene, API contracts, fruit juicing GRU, Studio #30 & 15 clips."""

    def test_m32_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M32_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M32 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m32_full_body_svd_warmstart_and_high_clearance_api_contracts(self) -> None:
        pmu_src = (REPO_ROOT / "rl" / "physics_ml_utils.py").read_text(encoding="ascii")
        self.assertIn("def build_balance_torque_synergy_basis(", pmu_src)

        ra_src = (REPO_ROOT / "rl" / "recurrent_actor.py").read_text(encoding="ascii")
        self.assertIn("def load_branches_from_policy(", ra_src)

        dom_src = (REPO_ROOT / "rl" / "distill_domestic_policy.py").read_text(encoding="ascii")
        for token in ("--init-stage1", "--init-stage2", "def _sync_teacher_aprev("):
            self.assertIn(token, dom_src, f"Missing domestic token {token!r}")

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        for token in ("--init-stage1", "--init-stage2", "--stage2-high-clearance"):
            self.assertIn(token, asm_src, f"Missing assembly token {token!r}")

        spp_src = (REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py").read_text(
            encoding="ascii"
        )
        self.assertIn("stage2_high_clearance: bool = False", spp_src)

        es_src = (REPO_ROOT / "rl" / "finetune_recurrent_es.py").read_text(encoding="ascii")
        for token in (
            "--adapt-balance",
            "--bal-rank",
            "--bal-hidden-rank",
            "--bal-enc-rank",
            "--adapt-bal-extra-enc",
            "--sigma-bal-head",
            "--sigma-bal-bias",
            "--sigma-bal-enc",
            "def _capture_single_ckpt_worker(",
        ):
            self.assertIn(token, es_src, f"Missing ES token {token!r}")

    def test_studio_preset_30_fruit_juicing_neural_contract(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 30)
        self.assertIn("unwelded_fruit_juicing_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_fruit_juicing_neural", msg.PLAY_MODES)
        self.assertTrue(msg.is_domestic_mode("physics_unwelded_fruit_juicing_neural"))
        self.assertTrue(msg.is_balance_mode("physics_unwelded_fruit_juicing_neural"))
        spec = msg.WORKBENCH_PRESET_SPECS["unwelded_fruit_juicing_neural"]
        self.assertFalse(spec["pelvis_weld_stand"])
        self.assertEqual(spec["domestic_scene"], "fruit_juicing")
        self.assertEqual(spec["play_mode"], "physics_unwelded_fruit_juicing_neural")
        self.assertEqual(
            spec["policy_relpath"],
            "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json",
        )

        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn('"fruit_juicing"', ntc_src)
        self.assertIn("trained_fruit_juicing_gru_colab.json", ntc_src)

    def test_promoted_m32_fruit_juicing_hier_gru_zero_demotions_and_15clip_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_fruit_juicing_gru_colab.json"
        )
        fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
        self.assertTrue(pol_path.exists(), f"Missing promoted fruit juicing GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing fruit juicing GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.HIERARCHICAL_RECURRENT_POLICY_SCHEMA)
        self.assertTrue(ra.is_hierarchical_recurrent_policy(pol))
        self.assertEqual(int(pol["obs_dim"]), 1531)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(int(pol["handoff_step"]), 1070)
        self.assertEqual(pol["task"], "fruit_juicing")
        self.assertEqual(pol["task_family"], "domestic")
        self.assertEqual(
            pol["policy_quality"],
            "distilled_es_fruit_juicing_hier_gru_m32",
        )
        for sk in ("stage1", "stage2"):
            sub = pol["skills"][sk]
            self.assertEqual(int(sub["branches"]["balance"]["hidden_dim"]), 224)
            self.assertEqual(int(sub["branches"]["manip"]["hidden_dim"]), 224)
        self.assertIn("m30_closed_loop_es", pol["skills"]["stage2"].get("training_metadata", {}))
        self.assertTrue(pol["simulation_only"])
        self.assertFalse(pol["physical_operation_authorized"])
        self.assertFalse(pol["manufacturing_release"])
        self.assertFalse(pol["protective_functions_qualified"])
        self.assertFalse(pol["wood_used"])
        self.assertFalse(pol["bioprinted_skin_used"])

        fix = json.loads(fix_path.read_text(encoding="ascii"))
        self.assertEqual(fix["schema"], ra.HIERARCHICAL_RECURRENT_PARITY_FIXTURE_SCHEMA)
        self.assertTrue(fix["simulation_only"])
        self.assertFalse(fix["physical_operation_authorized"])
        self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)
        self.assertGreaterEqual(len(fix["steps"]), 16)
        self.assertLess(ra.verify_hierarchical_recurrent_parity_fixture_stdlib(pol, fix), 1.0e-5)

        # Zero demotions: all 8 M24-M32 promoted recurrent policies + fixtures intact.
        for rel in ALL_PROMOTED_RECURRENT_POLICIES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Promoted policy missing: {rel}")
            f = p.with_name(f"{p.stem}_parity_fixture.json")
            self.assertTrue(f.exists(), f"Parity fixture missing: {f.name}")

        # 15-clip showcase bundle <= 250 KiB including fruit_juicing_gru safety metrics.
        self.assertIn("fruit_juicing_gru", esc.REQUIRED_CLIP_IDS)
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        summary = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(int(summary["clip_count"]), 15)
        self.assertLessEqual(int(summary["size_bytes"]), esc.MAX_BUNDLE_BYTES)
        self.assertIn("fruit_juicing_gru", summary["clips"])
        fclip = summary["clips"]["fruit_juicing_gru"]
        self.assertTrue(fclip["passed"])
        self.assertEqual(fclip["controller_type"], "neural_hierarchical_gru")
        self.assertEqual(fclip["venue_tag"], "habitat_kitchen")
        raw_fclip = next(c for c in sc_bundle["clips"] if c["clip_id"] == "fruit_juicing_gru")
        fmet = raw_fclip["metrics"]
        self.assertGreaterEqual(float(fmet["juice_yield_ml"]), 30.0)
        self.assertGreaterEqual(float(fmet["min_base_upright_cos"]), 0.96)
        self.assertEqual(int(fmet["finger_pinch_penetrations"]), 0)
        self.assertEqual(int(fmet["non_rubber_floor_contacts"]), 0)
        self.assertLessEqual(float(fmet["tether_peak_tension_n"]), 1e-6)

        # Backward compatibility: pre-M32 14-clip bundle passes with explicit/None required_clip_ids.
        pre_m32_ids = tuple(cid for cid in esc.REQUIRED_CLIP_IDS if cid != "fruit_juicing_gru")
        b14 = dict(sc_bundle)
        b14["clips"] = [c for c in sc_bundle["clips"] if c["clip_id"] != "fruit_juicing_gru"]
        with self.assertRaises(ValueError):
            esc.validate_showcase_clips_bundle(b14)
        sum14_explicit = esc.validate_showcase_clips_bundle(b14, required_clip_ids=pre_m32_ids)
        self.assertTrue(sum14_explicit["valid"])
        self.assertEqual(int(sum14_explicit["clip_count"]), len(pre_m32_ids))
        sum14_none = esc.validate_showcase_clips_bundle(b14, required_clip_ids=None)
        self.assertTrue(sum14_none["valid"])
        self.assertEqual(int(sum14_none["clip_count"]), len(pre_m32_ids))


def _qr_orthonormal(rows: int, cols: int, seed: int) -> Any:
    import numpy as np

    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((rows, cols)))
    return q[:, :cols].astype(np.float32)


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M32 physics tests",
)
class AnthroM32MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 CPU verification of M32 balance SVD, hier ES, fruit juicing GRU & Studio #30."""

    def test_distiller_warmstart_mutual_exclusion_and_sapling_high_clearance_invariance(self) -> None:
        import mujoco
        import numpy as np

        from rl import distill_assembly_policy as dap, distill_domestic_policy as ddp
        from tools.anthro import (
            env_covering_suite as ecs,
            sapling_planting_qp as spp,
            workbench_reach_qp as wqp,
        )

        # Mutual-exclusion & hierarchical-only validation for --init-stage1 / --init-stage2.
        with self.assertRaises(ValueError):
            ddp.distill_domestic_policy(
                task="fruit_juicing",
                arch="decoupled_gru",
                hierarchical=True,
                resume_stage1_path="a.json",
                init_stage1_path="b.json",
            )
        with self.assertRaises(ValueError):
            ddp.distill_domestic_policy(
                task="fruit_juicing",
                hierarchical=False,
                init_stage1_path="a.json",
            )
        with self.assertRaises(ValueError):
            ddp.distill_domestic_policy(
                task="pancake_cooking",
                hierarchical=True,
                arch="decoupled_gru",
                init_stage2_path="a.json",
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="sapling_planting",
                arch="decoupled_gru",
                hierarchical=True,
                resume_stage1_path="a.json",
                init_stage1_path="b.json",
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="sapling_planting",
                hierarchical=False,
                init_stage1_path="a.json",
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="modular_plastic_assembly",
                hierarchical=True,
                arch="decoupled_gru",
                init_stage2_path="a.json",
            )

        # Opt-in stage2_high_clearance=True alters Stage-2 lift-clear keyframe while default False is unchanged.
        spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=1.0, covering="elastomer_rubber", lod="lod0"
        )
        m = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(m, covering="elastomer_rubber", gravity_g=1.0)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        topo = wqp.build_coupling_topology()
        c_def = spp.UnweldedSaplingPlantingController(
            m, topo, data_ref=d, covering="elastomer_rubber", gravity_g=1.0
        )
        c_hi = spp.UnweldedSaplingPlantingController(
            m,
            topo,
            data_ref=d,
            covering="elastomer_rubber",
            gravity_g=1.0,
            stage2_high_clearance=True,
        )
        self.assertFalse(c_def.stage2_high_clearance)
        self.assertTrue(c_hi.stage2_high_clearance)
        self.assertGreater(
            float(np.max(np.abs(c_hi._s2_q["s2_lift_clear"] - c_def._s2_q["s2_lift_clear"]))),
            0.05,
        )

    def test_balance_torque_synergy_basis_and_full_body_hierarchical_es_folding(self) -> None:
        import mujoco
        import numpy as np

        from rl import finetune_recurrent_es as fes, physics_ml_utils as pmu
        from rl.export_policy import DEFAULT_PHYSICS_XML_PATH

        m = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML_PATH))
        b_info = pmu.build_balance_torque_synergy_basis(m, rank=24)
        u_bal = b_info["u_torque"]
        self.assertEqual(u_bal.shape, (290, 24))
        self.assertEqual(int(b_info["bal_muscle_count"]), 290)
        ortho_err = float(np.max(np.abs(u_bal.T @ u_bal - np.eye(24, dtype=np.float32))))
        self.assertLess(ortho_err, 1.0e-5)
        self.assertGreater(float(b_info["explained_variance_ratio"]), 0.70)

        # Full-body hierarchical Stage-2 Balance+Manip bilateral-SVD ES folding parity.
        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_fruit_juicing_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        u_man = _qr_orthonormal(126, 24, 3201)
        v_h = _qr_orthonormal(224, 12, 3202)
        v_enc = _qr_orthonormal(224, 12, 3203)
        v_hb = _qr_orthonormal(224, 12, 3204)
        v_enc_b = _qr_orthonormal(224, 12, 3205)

        layout = fes.compute_es_param_layout(
            rank=24,
            hidden_dim=224,
            enc_dim=224,
            hidden_rank=12,
            enc_rank=12,
            adapt_balance=True,
            bal_rank=24,
            bal_hidden_dim=224,
            bal_enc_dim=224,
            bal_hidden_rank=12,
            bal_enc_rank=12,
            adapt_bal_extra_enc=True,
        )
        self.assertEqual(int(layout["total_dim"]), 1008)
        self.assertEqual(int(layout["bal_offset"]), 504)
        self.assertEqual(int(layout["n_bal_z"]), 288)
        self.assertEqual(int(layout["n_bal_b"]), 24)
        self.assertEqual(int(layout["n_bal_enc"]), 192)

        rng = np.random.default_rng(32)
        theta = rng.normal(0.0, 0.004, size=(1008,)).astype(np.float32)

        folded = fes.fold_manip_es_delta_into_policy(
            pol,
            theta,
            u_man,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            u_bal_torque=u_bal,
            v_hb=v_hb,
            v_enc_b=v_enc_b,
            target_skill="stage2",
            policy_quality="m32_unit_test_fold_full_body_s2",
            es_metadata={
                "algorithm": "full_body_bilateral_svd_ars_es",
                "generation": 42,
                "adapt_balance": True,
                "best_theta_l2": round(float(np.linalg.norm(theta)), 4),
            },
        )
        # Stage-1 must remain 100% bit-for-bit untouched while Stage-2 balance + manip update.
        self.assertEqual(folded["skills"]["stage1"], pol["skills"]["stage1"])
        self.assertNotEqual(
            folded["skills"]["stage2"]["branches"]["balance"]["head_w_f32_b64"],
            pol["skills"]["stage2"]["branches"]["balance"]["head_w_f32_b64"],
        )
        self.assertNotEqual(
            folded["skills"]["stage2"]["branches"]["manip"]["head_w_f32_b64"],
            pol["skills"]["stage2"]["branches"]["manip"]["head_w_f32_b64"],
        )
        par = ra.verify_hierarchical_recurrent_policy_parity(folded, seq_steps=16, seed=32)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        # Verify _apply_theta_to_compiled matches fold_manip_es_delta_into_policy across handoff (< 1e-6).
        c_folded = ra.compile_any_policy_numpy(folded)
        c_inplace = ra.compile_any_policy_numpy(pol)
        s2_man = c_inplace.stage2._br["manip"]
        s2_bal = c_inplace.stage2._br["balance"]
        fes._apply_theta_to_compiled(
            c_inplace.stage2,
            s2_man["head_w"].copy(),
            s2_man["head_b"].copy(),
            s2_man["enc_w"].copy(),
            theta,
            u_man,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            base_bal_hw=s2_bal["head_w"].copy(),
            base_bal_hb=s2_bal["head_b"].copy(),
            base_bal_enc_w=s2_bal["enc_w"].copy(),
            u_bal_torque=u_bal,
            v_hb=v_hb,
            v_enc_b=v_enc_b,
        )
        c_folded.reset()
        c_inplace.reset()
        c_folded.step_idx = 1066
        c_inplace.step_idx = 1066
        obs_rng = np.random.default_rng(321)
        for _ in range(10):
            obs = obs_rng.normal(0.0, 0.4, size=(1531,)).astype(np.float32)
            diff = float(np.max(np.abs(c_folded.step(obs) - c_inplace.step(obs))))
            self.assertLess(diff, 1.0e-6)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for load_branches_from_policy roundtrip test")
    def test_load_branches_from_policy_torch_roundtrip(self) -> None:
        import numpy as np

        src_trainer = ra.DecoupledGRUSequenceTrainer(
            obs_dim=1531, bal_dim=16, man_dim=16, seed=32, device="cpu"
        )
        exported = src_trainer.export_branches()
        pol = ra.build_recurrent_policy_dict(
            task="fruit_juicing",
            task_family="domestic",
            obs_dim=1531,
            branches=exported,
            obs_mean=np.zeros((1531,), dtype=np.float32),
            obs_std=np.ones((1531,), dtype=np.float32),
            policy_quality="m32_unit_test_warmstart",
        )
        dst_trainer = ra.DecoupledGRUSequenceTrainer(
            obs_dim=1531, bal_dim=16, man_dim=16, seed=99, device="cpu"
        )
        dst_trainer.load_branches_from_policy(pol)
        reexported = dst_trainer.export_branches()
        for br in ("balance", "manip"):
            self.assertEqual(reexported[br], exported[br])

    def test_promoted_m32_fruit_juicing_hier_gru_float64_canonical_and_unseen_heldout(self) -> None:
        from rl import distill_domestic_policy as ddp, heldout_eval as he

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_fruit_juicing_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        par = ra.verify_hierarchical_recurrent_policy_parity(pol, seq_steps=16, seed=25)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        evc = ddp.evaluate_domestic_policy_float64(pol, task="fruit_juicing")
        self.assertTrue(evc["passed"], f"Canonical fruit juicing failed: {evc}")
        self.assertEqual(int(evc["passed_count"]), 3)
        for nm, r in evc["trials"].items():
            self.assertTrue(r["passed"], f"Canonical trial failed: {nm} -> {r}")
            self.assertTrue(r["fruit_loaded_in_cup"])
            self.assertGreaterEqual(float(r["juice_yield_ml"]), 30.0)
            self.assertGreaterEqual(float(r["min_base_upright_cos"]), 0.96)
            self.assertEqual(int(r["finger_pinch_penetrations"]), 0)
            self.assertLessEqual(float(r["tether_peak_tension_n"]), 1e-6)

        thread_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in thread_vars}
        try:
            for k in thread_vars:
                os.environ[k] = "1"
            evh = he.evaluate_heldout(
                pol,
                "fruit_juicing",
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
            self.assertTrue(r["fruit_loaded_in_cup"], f"Fruit not loaded on {nm}")
            self.assertGreaterEqual(float(r["juice_yield_ml"]), 30.0, f"Low juice on {nm}")
            self.assertGreaterEqual(float(r["min_base_upright_cos"]), 0.96, f"Base tip on {nm}")
            self.assertLessEqual(float(r["tether_peak_tension_n"]), 1e-6, f"Tether on {nm}")

    def test_record_fruit_juicing_gru_safety_metrics(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        clip = esc._record_fruit_juicing_gru(4)
        met = clip["metrics"]
        self.assertTrue(met["passed"])
        self.assertEqual(clip["controller_type"], "neural_hierarchical_gru")
        self.assertGreaterEqual(float(met["juice_yield_ml"]), 30.0)
        self.assertGreaterEqual(float(met["min_base_upright_cos"]), 0.96)
        self.assertEqual(int(met["finger_pinch_penetrations"]), 0)
        self.assertEqual(int(met["non_rubber_floor_contacts"]), 0)
        self.assertLessEqual(float(met["tether_peak_tension_n"]), 1e-6)

    def test_studio_preset_30_viewer_telemetry_and_tooltips(self) -> None:
        with _studio_plugin_env(need_viewer=True) as (um, sp, vp):
            del sp
            self.assertIsNotNone(vp)
            rec_imgui = _RecordingImgui()
            with mock.patch.object(vp, "imgui", rec_imgui):
                viewer = vp.AnthroViewerPlugin()
                snap = um.PlaybackStateSnapshot(
                    play_mode="physics_unwelded_fruit_juicing_neural",
                    active_preset="unwelded_fruit_juicing_neural",
                    controller_kind="neural_hierarchical_gru",
                    policy_quality="distilled_es_fruit_juicing_hier_gru_m32",
                    domestic_scene="fruit_juicing",
                    domestic_phase="stage2",
                    domestic_primary_metric=85.0,
                    domestic_secondary_metric=0.63,
                    domestic_status="juiced",
                    domestic_tether_tension_n=0.0,
                    domestic_hazard_count=0,
                    domestic_non_rubber_contacts=0,
                    pelvis_tilt_deg=4.8,
                    balance_upright=True,
                    balance_bilateral_support=True,
                    com_z=0.942,
                    r_foot_force_n=395.0,
                    l_foot_force_n=395.0,
                    peak_act=0.48,
                    sim_time=12.0,
                )
                viewer.on_state_snapshot(snap)
                viewer.build_header_gui()
                viewer.build_presets_gui()
                viewer.build_telemetry_gui()

            for label in (
                "Status: SIMULATION ONLY / NEURAL HIER GRU (zero-QP)",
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
                "NEURAL HIER GRU (zero-QP)",
                "distilled_es_fruit_juicing_hier_gru_m32",
            ):
                self.assertIn(label, rec_imgui.texts, f"Missing telemetry text {label!r}")

            header_tip = rec_imgui.tooltips[0]
            self.assertIn("distilled_es_fruit_juicing_hier_gru_m32", header_tip)
            self.assertNotIn("smoke_untrained", header_tip)

            p30_btn = "Fruit Juicing (Neural Hier GRU)###PresetUnweldedFruitJuicingNeuralBtn"
            self.assertIn(p30_btn, rec_imgui.button_tooltips)
            self.assertNotIn("DecoupledAnthroGRU", rec_imgui.button_tooltips[p30_btn])

    def test_studio_fruit_juicing_neural_preset_rollout_and_cross_handoff_scrub_parity(
        self,
    ) -> None:
        import mujoco
        import numpy as np

        with _studio_plugin_env(need_viewer=False) as (um, sp, _):
            from mujoco.studio import sim_history as studio_hist
            from tools.anthro import (
                compose_anthro_scene,
                fruit_juicing_qp as fj,
                stand_balance_qp as sbq,
            )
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
            plug.on_apply_preset(um.ApplyPresetEvent(preset="unwelded_fruit_juicing_neural"))
            spec = plug._build_spec()
            model = spec.compile()
            data = mujoco.MjData(model)
            plug.handle.model = model
            plug.handle.data = data
            plug.on_post_model(
                types.SimpleNamespace(
                    model=model, data=data, path="unwelded_fruit_juicing_neural"
                )
            )

            pel_id = int(model.body("pelvis").id)
            fruit_bid = int(model.body(fj.FRUIT_BODY_NAME).id)
            fruit_gid = int(model.geom(fj.FRUIT_GEOM_NAME).id)
            plunger_gid = int(model.geom(fj.JUICER_PLUNGER_GEOM).id)
            cup_sid = int(model.site("juicer_press_cup_site").id)
            lever_jid = int(model.joint(fj.JUICER_LEVER_JOINT).id)
            lever_qadr = int(model.jnt_qposadr[lever_jid])
            dt_sub = float(model.opt.timestep)
            fbuf = np.zeros(6, dtype=np.float64)
            state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
            state_size = int(mujoco.mj_stateSize(model, state_spec))
            buf_ongrid = np.zeros(state_size, dtype=np.float64)
            buf_midhold = np.zeros(state_size, dtype=np.float64)
            qpos_at_5400 = None
            skill_before_handoff = None
            skill_after_handoff = None
            min_pz = math.inf
            max_lever_rad = 0.0
            fruit_loaded_in_cup = False
            juice_yield_ml = 0.0

            for sub_k in range(1860 * 5):
                if sub_k == 5340:
                    mujoco.mj_getState(model, data, buf_ongrid, state_spec)
                if sub_k == 5343:
                    mujoco.mj_getState(model, data, buf_midhold, state_spec)
                ev = types.SimpleNamespace(model=model, data=data)
                plug.on_pre_step(ev)
                mujoco.mj_step(model, data)
                plug.on_post_step(ev)
                if sub_k == 1069 * 5:
                    skill_before_handoff = str(plug._dom_controller.last_info.get("active_skill", ""))
                if sub_k == 1070 * 5:
                    skill_after_handoff = str(plug._dom_controller.last_info.get("active_skill", ""))
                if sub_k == 5400:
                    qpos_at_5400 = data.qpos.copy()
                min_pz = min(min_pz, float(data.body(pel_id).xpos[2]))
                max_lever_rad = max(max_lever_rad, float(data.qpos[lever_qadr]))
                f_xyz = data.body(fruit_bid).xpos
                cup_xyz = data.site_xpos[cup_sid]
                f_center = f_xyz + fj.FRUIT_HALF_CYL_M * data.body(fruit_bid).xmat.reshape(3, 3)[:, 2]
                in_cup_now = bool(
                    math.hypot(float(f_center[0] - cup_xyz[0]), float(f_center[1] - cup_xyz[1])) < 0.088
                    and (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.030)
                    <= float(f_center[2])
                    <= (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.185)
                )
                if in_cup_now:
                    fruit_loaded_in_cup = True
                    crush_now = 0.0
                    for cid in range(int(data.ncon)):
                        con = data.contact[cid]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if (g1 == plunger_gid and g2 == fruit_gid) or (
                            g2 == plunger_gid and g1 == fruit_gid
                        ):
                            fbuf.fill(0.0)
                            mujoco.mj_contactForce(model, data, cid, fbuf)
                            crush_now += abs(float(fbuf[0]))
                    if crush_now > fj.CRUSH_FORCE_THRESHOLD_N:
                        juice_yield_ml = min(
                            fj.MAX_CITRUS_YIELD_ML,
                            juice_yield_ml
                            + fj.YIELD_ML_PER_NS
                            * (crush_now - fj.CRUSH_FORCE_THRESHOLD_N)
                            * dt_sub,
                        )

            rig_sum = plug._dom_monitor.summary()
            end_tilt = sbq.compute_pelvis_tilt_deg(data, pel_id)
            self.assertTrue(snaps)
            self.assertEqual(getattr(snaps[-1], "controller_kind", ""), "neural_hierarchical_gru")
            self.assertEqual(
                getattr(snaps[-1], "policy_quality", ""),
                "distilled_es_fruit_juicing_hier_gru_m32",
            )
            self.assertEqual(skill_before_handoff, "stage1")
            self.assertEqual(skill_after_handoff, "stage2")
            self.assertEqual(plug._dom_status, "stage2")
            self.assertIsInstance(plug._dom_controller, ntc.NeuralTaskController)
            self.assertTrue(fruit_loaded_in_cup)
            self.assertGreaterEqual(max_lever_rad, 0.45)
            self.assertGreaterEqual(juice_yield_ml, 30.0)
            self.assertEqual(int(plug._dom_hazard_count), 0)
            self.assertLessEqual(float(rig_sum["tether_peak_tension_n"]), 1e-6)
            self.assertEqual(int(rig_sum["non_rubber_floor_contacts"]), 0)
            self.assertGreaterEqual(min_pz, 0.80)
            self.assertLessEqual(end_tilt, 16.0)

            assert qpos_at_5400 is not None
            for start_k, buf in ((5343, buf_midhold), (5340, buf_ongrid)):
                mujoco.mj_setState(model, data, buf, state_spec)
                mujoco.mj_forward(model, data)
                plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
                plug._paused = False
                for _ in range(start_k, 5401):
                    ev = types.SimpleNamespace(model=model, data=data)
                    plug.on_pre_step(ev)
                    mujoco.mj_step(model, data)
                    plug.on_post_step(ev)
                self.assertLessEqual(
                    float(np.max(np.abs(data.qpos - qpos_at_5400))),
                    1e-12,
                    f"Cross-handoff scrub parity exceeded 1e-12 at start_k={start_k}",
                )


if __name__ == "__main__":
    unittest.main()
