"""Acceptance tests for Anthro-01 showcase rendering and MuJoCo Studio workspace (R3).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0, showcase rendering, and
``studiod.py`` headless tests run whenever required packages are importable.
"""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RENDER_SCRIPT_PATH = REPO_ROOT / "tools" / "anthro" / "render_anthro_visuals.py"
STUDIO_DIR = REPO_ROOT / "tools" / "anthro" / "studio"
MESSAGES_PATH = STUDIO_DIR / "messages.py"
SIM_PLUGIN_PATH = STUDIO_DIR / "sim_plugin.py"
VIEWER_PLUGIN_PATH = STUDIO_DIR / "viewer_plugin.py"
STUDIO_README_PATH = STUDIO_DIR / "README.md"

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

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    HAS_MUJOCO_NUMPY = True
except ImportError:
    mujoco = None
    np = None
    HAS_MUJOCO_NUMPY = False

try:
    from absl import flags  # type: ignore[import-not-found]  # noqa: F401
    import av  # type: ignore[import-not-found]  # noqa: F401
    from PIL import Image  # type: ignore[import-not-found]

    HAS_RENDER_DEPS = HAS_MUJOCO_NUMPY
except ImportError:
    Image = None
    HAS_RENDER_DEPS = False

try:
    from mujoco.studio import launch_thread as studio_launch_thread  # type: ignore[import-not-found]
    from mujoco.studio import messages as studio_messages  # type: ignore[import-not-found]
    from mujoco.studio import plugin as studio_plugin  # type: ignore[import-not-found]  # noqa: F401
    from mujoco.studio import sim as studio_sim  # type: ignore[import-not-found]
    from mujoco.studio import sim_history as studio_sim_history  # type: ignore[import-not-found]
    from mujoco.studio import step_control as studio_step_control  # type: ignore[import-not-found]
    from mujoco.studio import ux as studio_ux  # type: ignore[import-not-found]
    from mujoco.studio import viewer_handle as studio_viewer_handle  # type: ignore[import-not-found]
    from mujoco.studio import web_viewer as studio_web_viewer  # type: ignore[import-not-found]
    from mujoco.studio.app import plugins as studio_app_plugins  # type: ignore[import-not-found]
    from mujoco.studio.implot import implot as studio_implot  # type: ignore[import-not-found]
    from mujoco.studio.web import headless_ui as studio_headless_ui  # type: ignore[import-not-found]

    HAS_STUDIO_DEPS = HAS_MUJOCO_NUMPY
except ImportError:
    studio_launch_thread = None
    studio_messages = None
    studio_sim = None
    studio_sim_history = None
    studio_step_control = None
    studio_ux = None
    studio_viewer_handle = None
    studio_web_viewer = None
    studio_app_plugins = None
    studio_implot = None
    studio_headless_ui = None
    HAS_STUDIO_DEPS = False


def _extract_pep723_deps(py_path: Path) -> list[str]:
    text = py_path.read_text(encoding="utf-8")
    block = re.search(r"# /// script\n(.*?)# ///", text, flags=re.DOTALL)
    if block is None:
        return []
    return re.findall(r'#\s+"([^"]+)"', block.group(1))


def _resolve_studiod_script() -> Path | None:
    cand = (
        Path.home()
        / ".gemini"
        / "config"
        / "plugins"
        / "robotics"
        / "skills"
        / "mujoco-studio-sidecar"
        / "scripts"
        / "studiod.py"
    )
    return cand if cand.is_file() else None


class AnthroStudioAndRenderStdlibTests(unittest.TestCase):
    def test_m3_files_exist_pure_ascii_and_zero_host_paths(self) -> None:
        paths = (
            RENDER_SCRIPT_PATH,
            MESSAGES_PATH,
            SIM_PLUGIN_PATH,
            VIEWER_PLUGIN_PATH,
            STUDIO_README_PATH,
            Path(__file__).resolve(),
        )
        for path in paths:
            self.assertTrue(path.is_file(), f"Missing expected M3 file: {path}")
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII character in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(
                match, f"Forbidden host path substring in {path.name}: {match}"
            )

    def test_studio_plugin_event_boundaries_and_safety_markers(self) -> None:
        sim_src = SIM_PLUGIN_PATH.read_text(encoding="utf-8")
        self.assertNotIn(
            "UpdateEvent",
            sim_src,
            "SimPlugin must never subscribe to viewer-thread UpdateEvent",
        )
        sim_tree = ast.parse(sim_src, filename=str(SIM_PLUGIN_PATH))
        handler_events: set[str] = set()
        for node in ast.walk(sim_tree):
            if isinstance(node, ast.FunctionDef):
                is_handler = any(
                    (
                        isinstance(dec, ast.Attribute)
                        and dec.attr == "handler"
                    )
                    or (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr == "handler"
                    )
                    for dec in node.decorator_list
                )
                if is_handler and len(node.args.args) >= 2:
                    ann = node.args.args[1].annotation
                    if ann is not None:
                        handler_events.add(ast.unparse(ann))

        for required_event in (
            "messages.LoadModelEvent",
            "messages.PostModelEvent",
            "messages.HotReloadEvent",
            "messages.ResetEvent",
            "messages.StepControlSnapshot",
            "messages.RequestPauseEvent",
            "messages.SingleStepEvent",
            "studio_sim_history.SimHistorySnapshot",
            "messages.StateEvent",
            "messages.PreStepEvent",
            "messages.StepEvent",
            "messages.PostStepEvent",
            "user_messages.SetPolicyEvent",
            "user_messages.RefreshPoliciesEvent",
        ):
            self.assertIn(required_event, handler_events)

        viewer_src = VIEWER_PLUGIN_PATH.read_text(encoding="utf-8")
        for token in (
            "class AnthroViewerPlugin",
            "BuildGuiEvent",
            "def build_gui",
            "def build_traces_gui",
            "BeginTable",
            "ListClipper",
            "implot.BeginPlot",
            "implot.PlotLine",
            "implot.EndPlot",
            "SIMULATION ONLY / smoke_untrained",
            "Workbench Table:",
            "Calibration Vial:",
            "Pelvis Weld Stand:",
            "Dynamic Props:",
            "Muscle Group:",
            "Search:",
            "Policy:",
            "0.0, 0.999",
        ):
            self.assertIn(token, viewer_src, f"viewer_plugin.py missing {token}")
        self.assertNotIn("###MuscleCountLabel", viewer_src)

        msg_src = MESSAGES_PATH.read_text(encoding="utf-8")
        for token in ("physics_workbench_qp", "MUSCLE_GROUPS", "classify_muscle_group"):
            self.assertIn(token, msg_src, f"messages.py missing {token}")

        readme_src = STUDIO_README_PATH.read_text(encoding="utf-8")
        for token in (
            "SIMULATION ONLY / smoke_untrained",
            "studiod.py",
            "--headless_test_steps=3",
        ):
            self.assertIn(token, readme_src)

    def test_m15_studio_preset_and_vial_to_tote_tokens(self) -> None:
        msg_src = MESSAGES_PATH.read_text(encoding="utf-8")
        for token in (
            "physics_vial_to_tote_qp",
            "WORKBENCH_PRESETS",
            "WORKBENCH_PRESET_SPECS",
            "class ApplyPresetEvent",
            "class ReplayPickPlaceEvent",
            "active_preset",
            "pick_place_wrist_local_slip_mm",
            "pick_place_peak_wrist_local_slip_mm",
        ):
            self.assertIn(token, msg_src, f"messages.py missing {token}")

        sim_src = SIM_PLUGIN_PATH.read_text(encoding="utf-8")
        for token in (
            "user_messages.ApplyPresetEvent",
            "user_messages.ReplayPickPlaceEvent",
            "physics_vial_to_tote_qp",
            "for_vial_to_tote",
        ):
            self.assertIn(token, sim_src, f"sim_plugin.py missing {token}")

        viewer_src = VIEWER_PLUGIN_PATH.read_text(encoding="utf-8")
        for token in (
            "def build_presets_gui",
            "PresetKinematicStandBtn",
            "PresetWorkbenchReachBtn",
            "PresetPickPlaceTabletopBtn",
            "PresetVialToToteBtn",
            "ReplayPickPlaceBtn",
            "Wrist-Local Slip",
            "Peak Wrist Slip",
        ):
            self.assertIn(token, viewer_src, f"viewer_plugin.py missing {token}")

        readme_src = STUDIO_README_PATH.read_text(encoding="utf-8")
        for token in (
            "ApplyPresetEvent",
            "ReplayPickPlaceEvent",
            "physics_vial_to_tote_qp",
            "pick_place_vial_to_tote",
        ):
            self.assertIn(token, readme_src, f"studio README missing {token}")

    def test_m17_studio_bimanual_and_unwelded_balance_tokens(self) -> None:
        msg_src = MESSAGES_PATH.read_text(encoding="utf-8")
        for token in (
            "physics_bimanual_tote_qp",
            "physics_stand_balance_qp",
            "bimanual_tote_lift",
            "unwelded_stand_balance",
            "bimanual_phase",
            "bimanual_grasp_retained",
            "bimanual_right_force_n",
            "bimanual_left_force_n",
            "bimanual_tote_lift_mm",
            "bimanual_tote_shift_mm",
            "pelvis_tilt_deg",
            "balance_upright",
            "balance_bilateral_support",
        ):
            self.assertIn(token, msg_src, f"messages.py missing {token}")

        sim_src = SIM_PLUGIN_PATH.read_text(encoding="utf-8")
        for token in (
            "physics_bimanual_tote_qp",
            "physics_stand_balance_qp",
            "bimanual_tote_qp",
            "stand_balance_qp",
            "bimanual_tote_lift",
            "unwelded_stand_balance",
        ):
            self.assertIn(token, sim_src, f"sim_plugin.py missing {token}")

        viewer_src = VIEWER_PLUGIN_PATH.read_text(encoding="utf-8")
        for token in (
            "PresetBimanualToteBtn",
            "PresetUnweldedBalanceBtn",
            "Bimanual Phase",
            "Bilateral Grasp",
            "Right Hand Force",
            "Left Hand Force",
            "Tote Lift",
            "Tote Shift X",
            "Pelvis Tilt",
            "AnthroPelvisTiltPlot",
            "Balance Upright",
            "Bilateral Support",
        ):
            self.assertIn(token, viewer_src, f"viewer_plugin.py missing {token}")

        readme_src = STUDIO_README_PATH.read_text(encoding="utf-8")
        for token in (
            "bimanual_tote_lift",
            "unwelded_stand_balance",
            "physics_bimanual_tote_qp",
            "physics_stand_balance_qp",
        ):
            self.assertIn(token, readme_src, f"studio README missing {token}")

    def test_render_script_pep723_and_default_out_dir(self) -> None:
        deps = _extract_pep723_deps(RENDER_SCRIPT_PATH)
        self.assertIn("mujoco==4.1.0", deps)
        self.assertTrue(any(d.startswith("absl-py") for d in deps))
        self.assertTrue(any(d.startswith("av") for d in deps))
        self.assertTrue(any(d.startswith("Pillow") for d in deps))
        self.assertTrue(any(d.startswith("numpy") for d in deps))

        src = RENDER_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("tempfile.gettempdir()", src)
        self.assertIn('os.environ["MUJOCO_GL"] = "osmesa"', src)
        self.assertIn('os.environ["MUJOCO_GL"] = "egl"', src)
        self.assertIn("def configure_headless_gl", src)
        self.assertIn("def render_repo_rgb_and_depth", src)

    def test_m18_studio_tactile_centering_and_unwelded_tokens(self) -> None:
        msg_src = MESSAGES_PATH.read_text(encoding="utf-8")
        sim_src = SIM_PLUGIN_PATH.read_text(encoding="utf-8")
        viewer_src = VIEWER_PLUGIN_PATH.read_text(encoding="utf-8")
        readme_src = STUDIO_README_PATH.read_text(encoding="utf-8")

        for token in (
            "physics_tactile_bimanual_tote_qp",
            "physics_unwelded_pick_place_qp",
            "physics_unwelded_vial_to_tote_qp",
            "physics_unwelded_bimanual_tote_qp",
            "tactile_bimanual_tote",
            "unwelded_pick_place",
            "unwelded_vial_to_tote",
            "unwelded_bimanual_tote",
            "bimanual_tactile_xc_mm",
            "bimanual_tactile_yc_mm",
            "bimanual_tactile_dw_r_mm",
            "bimanual_tactile_dw_l_mm",
            "bimanual_tactile_dz_sag_mm",
            "bimanual_tactile_dz_diff_mm",
            "bimanual_right_tip_load_n",
            "bimanual_left_tip_load_n",
            "bimanual_both_seated",
        ):
            self.assertIn(token, msg_src, f"messages.py missing {token}")

        for token in (
            "_get_fresh_unwelded",
            "UnweldedPickPlaceStepper",
            "UnweldedBimanualToteStepper",
            "_capture_bm_state",
            "_restore_bm_state",
            "_capture_pp_state",
            "_restore_pp_state",
            "_resync_pick_place_from_history_or_data",
        ):
            self.assertIn(token, sim_src, f"sim_plugin.py missing {token}")

        for token in (
            "PresetTactileBimanualBtn",
            "PresetUnweldedPickPlaceBtn",
            "PresetUnweldedVialToToteBtn",
            "PresetUnweldedBimanualBtn",
            "Tactile Center X/Y",
            "Width Adj R / L",
            "Compl. Sag / Diff",
            "Hands Seated",
        ):
            self.assertIn(token, viewer_src, f"viewer_plugin.py missing {token}")

        for token in (
            "tactile_bimanual_tote",
            "unwelded_pick_place",
            "unwelded_vial_to_tote",
            "unwelded_bimanual_tote",
            "physics_tactile_bimanual_tote_qp",
            "physics_unwelded_pick_place_qp",
            "physics_unwelded_vial_to_tote_qp",
            "physics_unwelded_bimanual_tote_qp",
        ):
            self.assertIn(token, readme_src, f"studio README missing {token}")

    def test_m19_studio_chained_and_bipedal_step_tokens(self) -> None:
        msg_src = MESSAGES_PATH.read_text(encoding="utf-8")
        sim_src = SIM_PLUGIN_PATH.read_text(encoding="utf-8")
        viewer_src = VIEWER_PLUGIN_PATH.read_text(encoding="utf-8")
        readme_src = STUDIO_README_PATH.read_text(encoding="utf-8")

        for token in (
            "physics_unwelded_chained_workflow_qp",
            "physics_unwelded_bipedal_step_qp",
            "unwelded_chained_workflow",
            "unwelded_bipedal_step",
            "chained_stage",
            "chained_phase",
            "chained_vial_inside_cavity",
            "chained_vial_upright_cos",
            "chained_tote_upright_cos",
            "chained_tote_airborne",
            "chained_tote_lift_mm",
            "chained_tote_shift_mm",
            "step_phase",
            "step_index",
            "step_completed_steps",
            "step_support_leg",
            "step_swing_leg",
            "step_r_foot_clearance_mm",
            "step_l_foot_clearance_mm",
            "step_swing_foot_clearance_mm",
            "step_forward_progress_m",
            "step_com_forward_progress_m",
        ):
            self.assertIn(token, msg_src, f"messages.py missing {token}")

        for token in (
            "_get_fresh_step",
            "UnweldedChainedWorkflowStepper",
            "UnweldedBipedalStepController",
            "_compute_chained_workflow_qp_ctrl",
            "_compute_bipedal_step_qp_ctrl",
            "_resync_chained_from_history_or_data",
            "_resync_step_from_history_or_data",
        ):
            self.assertIn(token, sim_src, f"sim_plugin.py missing {token}")

        for token in (
            "PresetUnweldedChainedBtn",
            "PresetUnweldedBipedalStepBtn",
            "Workflow Stage",
            "Vial In Cavity",
            "Tote Airborne",
            "Step Phase",
            "Completed Steps",
            "Support / Swing Leg",
            "Swing Clearance",
            "Forward Progress",
            "AnthroSwingClearancePlot",
        ):
            self.assertIn(token, viewer_src, f"viewer_plugin.py missing {token}")

        for token in (
            "unwelded_chained_workflow",
            "unwelded_bipedal_step",
            "physics_unwelded_chained_workflow_qp",
            "physics_unwelded_bipedal_step_qp",
            "Swing Foot Clearance",
        ):
            self.assertIn(token, readme_src, f"studio README missing {token}")


@unittest.skipUnless(
    HAS_MUJOCO_NUMPY,
    "mujoco and numpy are required",
)
class AnthroRepoOffscreenRenderTests(unittest.TestCase):
    """CI-native repo-local mujoco.Renderer RGB + depth & GL backend fallback tests."""

    def test_configure_headless_gl_osmesa_and_egl_fallback(self) -> None:
        from tools.anthro import render_anthro_visuals

        # 1. Explicit MUJOCO_GL is preserved untouched.
        env_explicit = {"MUJOCO_GL": "glfw"}
        self.assertEqual(
            render_anthro_visuals.configure_headless_gl(env_explicit), "glfw"
        )
        self.assertEqual(env_explicit["MUJOCO_GL"], "glfw")

        # 2. DISPLAY or WAYLAND_DISPLAY set -> leaves MUJOCO_GL unset for native display.
        env_display = {"DISPLAY": ":0"}
        self.assertIsNone(
            render_anthro_visuals.configure_headless_gl(env_display, platform="linux")
        )
        self.assertNotIn("MUJOCO_GL", env_display)

        env_wayland = {"WAYLAND_DISPLAY": "wayland-0"}
        self.assertIsNone(
            render_anthro_visuals.configure_headless_gl(env_wayland, platform="linux")
        )
        self.assertNotIn("MUJOCO_GL", env_wayland)

        # 2b. Non-Linux platforms (Windows/macOS) -> never force Linux-only osmesa/egl.
        for non_linux in ("win32", "darwin"):
            env_other: dict[str, str] = {}
            self.assertIsNone(
                render_anthro_visuals.configure_headless_gl(
                    env_other, platform=non_linux
                )
            )
            self.assertNotIn("MUJOCO_GL", env_other)

        # 3. Headless Linux with OSMesa available -> selects osmesa.
        env_osmesa: dict[str, str] = {}
        with mock.patch.object(
            render_anthro_visuals,
            "_library_loadable",
            side_effect=lambda _so, name: name == "OSMesa",
        ):
            self.assertEqual(
                render_anthro_visuals.configure_headless_gl(
                    env_osmesa, platform="linux"
                ),
                "osmesa",
            )
        self.assertEqual(env_osmesa["MUJOCO_GL"], "osmesa")

        # 4. Headless Linux without OSMesa but with EGL -> falls back cleanly to egl.
        env_egl: dict[str, str] = {}
        with mock.patch.object(
            render_anthro_visuals,
            "_library_loadable",
            side_effect=lambda _so, name: name == "EGL",
        ):
            self.assertEqual(
                render_anthro_visuals.configure_headless_gl(env_egl, platform="linux"),
                "egl",
            )
        self.assertEqual(env_egl["MUJOCO_GL"], "egl")

    def test_repo_local_offscreen_rgb_and_depth_smoke(self) -> None:
        from tools.anthro import render_anthro_visuals

        try:
            rgb, depth_m = render_anthro_visuals.render_repo_rgb_and_depth(
                lod="lod1",
                covering="bioprinted_skin",
                hair_pigment="obsidian_black",
                iris_pigment="cyan_sensor",
                include_workbench=True,
                include_tote=True,
                include_prop=True,
                width=160,
                height=120,
                clip="work_reach",
                phase=0.25,
                hand_posture="power_grasp",
            )
        except Exception as exc:
            if os.environ.get("ANTHRO_REQUIRE_RENDER") == "1":
                raise
            self.skipTest(f"Offscreen GL renderer unavailable: {exc}")
            return

        self.assertEqual(rgb.shape, (120, 160, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertGreater(float(np.std(rgb)), 0.0)

        self.assertEqual(depth_m.shape, (120, 160))
        self.assertEqual(depth_m.dtype, np.float32)
        valid_depth = depth_m[np.isfinite(depth_m) & (depth_m > 0.1) & (depth_m < 10.0)]
        self.assertGreater(valid_depth.size, 100)
        self.assertGreater(float(np.std(valid_depth)), 0.0)

        depth_rgb = render_anthro_visuals._depth_meters_to_rgb(depth_m)
        self.assertEqual(depth_rgb.shape, (120, 160, 3))
        self.assertEqual(depth_rgb.dtype, np.uint8)
        self.assertGreater(float(np.std(depth_rgb)), 0.0)

    def test_repo_local_render_respects_anthro_require_render_env(self) -> None:
        from tools.anthro import render_anthro_visuals

        with (
            mock.patch.dict(os.environ, {"ANTHRO_REQUIRE_RENDER": "1"}, clear=False),
            mock.patch.object(
                render_anthro_visuals,
                "render_repo_rgb_and_depth",
                side_effect=RuntimeError("simulated offscreen GL error"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated offscreen GL error"):
                self.test_repo_local_offscreen_rgb_and_depth_smoke()


@unittest.skipUnless(
    HAS_RENDER_DEPS,
    "mujoco, absl-py, av, Pillow, and numpy are required",
)
class AnthroRenderMuJoCoTests(unittest.TestCase):
    def test_render_anthro_visuals_quick_produces_nonempty_outputs(self) -> None:
        from tools.anthro import render_anthro_visuals

        try:
            render_anthro_visuals.resolve_showcase_script()
        except FileNotFoundError as exc:
            self.skipTest(f"render_showcase_shot.py not available: {exc}")
            return

        with tempfile.TemporaryDirectory(prefix="test_anthro_vis_") as tmpdir:
            out_dir = Path(tmpdir)
            env = os.environ.copy()
            if not env.get("DISPLAY") and "MUJOCO_GL" not in env:
                env["MUJOCO_GL"] = "osmesa"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RENDER_SCRIPT_PATH),
                    "--quick",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"render_anthro_visuals.py failed ({proc.returncode}) STDOUT={proc.stdout} STDERR={proc.stderr}",
            )
            summary = json.loads(proc.stdout)
            self.assertGreater(summary["tote_frames"], 0)
            self.assertGreater(summary["anthro_frames"], 0)

            for fname in render_anthro_visuals.EXPECTED_OUTPUTS:
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing output {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty output {fname}")
                if fname.endswith(".png"):
                    with Image.open(fpath) as img:
                        arr = np.asarray(img)
                    self.assertGreater(arr.size, 0, fname)
                    self.assertGreater(float(np.std(arr)), 0.0, f"Blank image {fname}")


@unittest.skipUnless(
    HAS_STUDIO_DEPS,
    "mujoco, numpy, and mujoco.studio are required",
)
class AnthroStudioMuJoCoTests(unittest.TestCase):
    def _load_studio_modules(self) -> tuple[object, object, object]:
        orig_sys_path = list(sys.path)
        sentinel = object()
        tracked_names = (
            "messages",
            "anthro_studio_sim_plugin",
            "anthro_studio_viewer_plugin",
        )
        orig_modules = {name: sys.modules.get(name, sentinel) for name in tracked_names}

        def _restore() -> None:
            sys.path[:] = orig_sys_path
            for name, prev in orig_modules.items():
                if prev is sentinel:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev  # type: ignore[assignment]

        self.addCleanup(_restore)

        studio_dir_str = str(STUDIO_DIR)
        if studio_dir_str not in sys.path:
            sys.path.insert(0, studio_dir_str)

        msg_spec = importlib.util.spec_from_file_location(
            "messages", str(MESSAGES_PATH)
        )
        assert msg_spec is not None and msg_spec.loader is not None
        msg_mod = importlib.util.module_from_spec(msg_spec)
        sys.modules["messages"] = msg_mod
        msg_spec.loader.exec_module(msg_mod)

        sim_spec = importlib.util.spec_from_file_location(
            "anthro_studio_sim_plugin", str(SIM_PLUGIN_PATH)
        )
        assert sim_spec is not None and sim_spec.loader is not None
        sim_mod = importlib.util.module_from_spec(sim_spec)
        sys.modules["anthro_studio_sim_plugin"] = sim_mod
        sim_spec.loader.exec_module(sim_mod)

        viewer_spec = importlib.util.spec_from_file_location(
            "anthro_studio_viewer_plugin", str(VIEWER_PLUGIN_PATH)
        )
        assert viewer_spec is not None and viewer_spec.loader is not None
        viewer_mod = importlib.util.module_from_spec(viewer_spec)
        sys.modules["anthro_studio_viewer_plugin"] = viewer_mod
        viewer_spec.loader.exec_module(viewer_mod)

        return msg_mod, sim_mod, viewer_mod

    def test_sim_plugin_anthro_model_all_play_modes_and_regressions(self) -> None:
        from tools.anthro import compose_anthro_scene

        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()
        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1", covering="none", include_tote=True
        )
        model = spec.compile()
        data = mujoco.MjData(model)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        plugin_inst = sim_mod.AnthroSimPlugin()
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle

        # Initial PostModelEvent applies kinematic standing pose and emits snapshot.
        plugin_inst.on_post_model(
            studio_messages.PostModelEvent(model=model, data=data)
        )
        self.assertEqual(len(dummy_handle.sent_snapshots), 1)
        init_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(init_snap.r_foot_force_n, 0.0)
        self.assertEqual(init_snap.l_foot_force_n, 0.0)
        self.assertEqual(len(init_snap.muscle_preview_rows), 416)

        # 1. kinematic_play
        plugin_inst.on_set_clip(msg_mod.SetClipEvent(clip="walk"))
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="kinematic_play")
        )
        plugin_inst.on_pre_step(
            studio_messages.PreStepEvent(model=model, data=data)
        )
        self.assertTrue(
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
        )
        plugin_inst.on_post_step(
            studio_messages.PostStepEvent(model=model, data=data)
        )

        # 2. kinematic_scrub
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="kinematic_scrub")
        )
        plugin_inst.on_set_phase(msg_mod.SetPhaseEvent(phase=1.25))
        self.assertAlmostEqual(plugin_inst.phase, 0.25)
        plugin_inst.on_set_hand_posture(
            msg_mod.SetHandPostureEvent(hand_posture="power_grasp")
        )
        plugin_inst.on_pre_step(
            studio_messages.PreStepEvent(model=model, data=data)
        )
        self.assertTrue(
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
        )
        plugin_inst.on_post_step(
            studio_messages.PostStepEvent(model=model, data=data)
        )

        # 3. physics_tonic
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_tonic")
        )
        plugin_inst.on_pre_step(
            studio_messages.PreStepEvent(model=model, data=data)
        )
        self.assertFalse(
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
        )
        self.assertTrue(np.allclose(data.ctrl, plugin_inst.tonic_level))
        mujoco.mj_step(model, data)
        plugin_inst.on_post_step(
            studio_messages.PostStepEvent(model=model, data=data)
        )

        # 4. physics_smoke_untrained: step to build non-zero touch forces.
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_smoke_untrained")
        )
        for _ in range(10):
            plugin_inst.on_pre_step(
                studio_messages.PreStepEvent(model=model, data=data)
            )
            self.assertFalse(
                plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            )
            mujoco.mj_step(model, data)
        plugin_inst.on_post_step(
            studio_messages.PostStepEvent(model=model, data=data)
        )
        phys_snap = dummy_handle.sent_snapshots[-1]
        self.assertGreater(phys_snap.sim_time, 0.0)
        self.assertGreater(
            max(phys_snap.r_foot_force_n, phys_snap.l_foot_force_n), 0.0
        )

        # Regression: on_post_model during physics mode with time > 0 preserves state.
        saved_time = float(data.time)
        data.qpos[2] = 0.88
        plugin_inst.on_post_model(
            studio_messages.PostModelEvent(model=model, data=data)
        )
        self.assertAlmostEqual(float(data.time), saved_time)
        self.assertAlmostEqual(float(data.qpos[2]), 0.88)

        # Regression: switching back to kinematic_scrub zeroes foot touch forces.
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="kinematic_scrub")
        )
        plugin_inst.on_pre_step(
            studio_messages.PreStepEvent(model=model, data=data)
        )
        self.assertTrue(
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
        )
        plugin_inst.on_post_step(
            studio_messages.PostStepEvent(model=model, data=data)
        )
        kin_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(kin_snap.r_foot_force_n, 0.0)
        self.assertEqual(kin_snap.l_foot_force_n, 0.0)

        # Scene options reload & ResetEvent / ResetPoseEvent handlers.
        plugin_inst.on_set_scene_options(
            msg_mod.SetSceneOptionsEvent(covering="printed_polymer", include_tote=False)
        )
        self.assertEqual(plugin_inst.covering, "printed_polymer")
        self.assertFalse(plugin_inst.include_tote)
        self.assertEqual(dummy_handle.reloaded, 1)

        plugin_inst.on_set_phase(msg_mod.SetPhaseEvent(phase=0.5))
        plugin_inst.on_reset(studio_messages.ResetEvent())
        self.assertEqual(plugin_inst.phase, 0.0)
        plugin_inst.on_set_phase(msg_mod.SetPhaseEvent(phase=0.5))
        plugin_inst.on_reset_pose(msg_mod.ResetPoseEvent())
        self.assertEqual(plugin_inst.phase, 0.0)

        # Viewer plugin snapshot synchronization across [0, 1) phase domain.
        viewer_inst = viewer_mod.AnthroViewerPlugin()
        snap_999 = msg_mod.PlaybackStateSnapshot(
            clip="walk",
            phase=0.999,
            hand_posture="pinch",
            covering="printed_polymer",
            include_tote=False,
            play_mode="kinematic_scrub",
            com_z=0.94,
            r_foot_force_n=0.0,
            l_foot_force_n=0.0,
            peak_act=0.1,
            sim_time=0.02,
            muscle_preview_rows=(("act0", 0.05, 0.12),),
        )
        viewer_inst.on_state_snapshot(snap_999)
        self.assertEqual(viewer_inst.clip_idx, msg_mod.CLIP_NAMES.index("walk"))
        self.assertAlmostEqual(viewer_inst.phase, 0.999)
        self.assertEqual(
            viewer_inst.hand_idx, msg_mod.HAND_POSTURES.index("pinch")
        )
        self.assertEqual(
            viewer_inst.covering_idx, msg_mod.COVERING_MODES.index("printed_polymer")
        )
        self.assertFalse(viewer_inst.include_tote)
        self.assertEqual(
            viewer_inst.play_mode_idx, msg_mod.PLAY_MODES.index("kinematic_scrub")
        )

    def test_sim_plugin_pause_compiled_policy_tonic_init_and_sim_history(self) -> None:
        from rl import export_policy
        from tools.anthro import compose_anthro_scene

        msg_mod, sim_mod, _ = self._load_studio_modules()
        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1", covering="none", include_tote=False
        )
        model = spec.compile()
        data = mujoco.MjData(model)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                pass

        plugin_inst = sim_mod.AnthroSimPlugin()
        plugin_inst.kinematic_step_sleep_s = 0.0
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle
        plugin_inst.on_post_model(
            studio_messages.PostModelEvent(model=model, data=data)
        )

        # 1. Compiled policy parity matches infer_policy_numpy bit-for-bit.
        raw_policy = plugin_inst._ensure_policy()
        compiled_policy = plugin_inst._ensure_compiled_policy()
        obs0 = plugin_inst._compute_obs_for_policy(model, data)
        ref_ctrl = export_policy.infer_policy_numpy(raw_policy, obs0)
        fast_ctrl = export_policy.infer_compiled_policy_numpy(compiled_policy, obs0)
        self.assertTrue(np.array_equal(ref_ctrl, fast_ctrl))

        # 2. Pause / StepControl stops kinematic_play phase progression & snapshot churn.
        plugin_inst.on_set_clip(msg_mod.SetClipEvent(clip="walk"))
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="kinematic_play")
        )
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        self.assertFalse(
            plugin_inst.on_step_control(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.NORMAL_PAUSED,
                    speed=100.0,
                )
            )
        )
        paused_phase = plugin_inst.phase
        time.sleep(0.02)
        with mock.patch.object(
            plugin_inst, "_build_snapshot", wraps=plugin_inst._build_snapshot
        ) as snap_spy:
            for _ in range(5):
                plugin_inst.on_pre_step(
                    studio_messages.PreStepEvent(model=model, data=data)
                )
                self.assertTrue(
                    plugin_inst.on_step(
                        studio_messages.StepEvent(model=model, data=data)
                    )
                )
                plugin_inst.on_post_step(
                    studio_messages.PostStepEvent(model=model, data=data)
                )
            self.assertEqual(plugin_inst.phase, paused_phase)
            self.assertEqual(snap_spy.call_count, 0)

            # SingleStepEvent advances exactly one kinematic step while paused and
            # consumes the event so StepControl does not latch a stale physics step.
            self.assertTrue(
                plugin_inst.on_single_step(studio_messages.SingleStepEvent())
            )
            plugin_inst.on_pre_step(
                studio_messages.PreStepEvent(model=model, data=data)
            )
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            plugin_inst.on_post_step(
                studio_messages.PostStepEvent(model=model, data=data)
            )
            self.assertGreater(plugin_inst.phase, paused_phase)
            self.assertEqual(snap_spy.call_count, 1)

        # 3. SimHistory scrub preserves scrubbed pose in both kinematic_play & kinematic_scrub.
        for kin_mode in ("kinematic_play", "kinematic_scrub"):
            plugin_inst.on_set_play_mode(
                msg_mod.SetPlayModeEvent(play_mode=kin_mode)
            )
            plugin_inst.on_pre_step(
                studio_messages.PreStepEvent(model=model, data=data)
            )
            plugin_inst.on_post_step(
                studio_messages.PostStepEvent(model=model, data=data)
            )
            data.qpos[2] = 0.777
            data.time = 0.125
            self.assertFalse(
                plugin_inst.on_sim_history_scrub(
                    studio_sim_history.SimHistorySnapshot(index=-5)
                )
            )
            self.assertFalse(
                plugin_inst.on_pause(
                    studio_messages.RequestPauseEvent(
                        pause_state=studio_sim.PauseState.NORMAL_PAUSED
                    )
                )
            )
            with mock.patch.object(
                plugin_inst, "_build_snapshot", wraps=plugin_inst._build_snapshot
            ) as scrub_snap_spy:
                for _ in range(5):
                    plugin_inst.on_pre_step(
                        studio_messages.PreStepEvent(model=model, data=data)
                    )
                    plugin_inst.on_step(
                        studio_messages.StepEvent(model=model, data=data)
                    )
                    plugin_inst.on_post_step(
                        studio_messages.PostStepEvent(model=model, data=data)
                    )
                self.assertAlmostEqual(float(data.qpos[2]), 0.777, places=6)
                self.assertEqual(scrub_snap_spy.call_count, 1)

        # 4. Kinematic -> physics switch initializes data.act and data.ctrl to tonic_level.
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="kinematic_scrub")
        )
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        self.assertTrue(np.allclose(data.act, 0.0))

        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_tonic")
        )
        self.assertTrue(np.allclose(data.act, plugin_inst.tonic_level))
        self.assertTrue(np.allclose(data.ctrl, plugin_inst.tonic_level))

        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="kinematic_play")
        )
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        self.assertTrue(np.allclose(data.act, 0.0))

        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_smoke_untrained")
        )
        self.assertTrue(np.allclose(data.act, plugin_inst.tonic_level))
        self.assertTrue(np.allclose(data.ctrl, plugin_inst.tonic_level))

        # Reset pose while in physics mode preserves tonic activation initialization.
        data.act[:] = 0.42
        plugin_inst.on_reset_pose(msg_mod.ResetPoseEvent())
        self.assertTrue(np.allclose(data.act, plugin_inst.tonic_level))
        self.assertTrue(np.allclose(data.ctrl, plugin_inst.tonic_level))

        # 5. Physics smoke policy uses compiled weights (0 b64decode), respects control rate
        #    (policy_frame_skip=5), and does 0 inference / 0 snapshot rebuilds while paused.
        self.assertFalse(
            plugin_inst.on_step_control(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.UNPAUSED,
                    speed=100.0,
                )
            )
        )
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        with (
            mock.patch.object(
                base64, "b64decode", wraps=base64.b64decode
            ) as b64_spy,
            mock.patch.object(
                export_policy,
                "infer_compiled_policy_numpy",
                wraps=export_policy.infer_compiled_policy_numpy,
            ) as infer_spy,
        ):
            for _ in range(10):
                plugin_inst.on_pre_step(
                    studio_messages.PreStepEvent(model=model, data=data)
                )
                self.assertFalse(
                    plugin_inst.on_step(
                        studio_messages.StepEvent(model=model, data=data)
                    )
                )
                mujoco.mj_step(model, data)
                plugin_inst.on_post_step(
                    studio_messages.PostStepEvent(model=model, data=data)
                )
            self.assertEqual(b64_spy.call_count, 0)
            self.assertEqual(infer_spy.call_count, 2)

            # Pause physics: 10 idle ticks do zero inference and zero 416-row snapshot builds.
            self.assertFalse(
                plugin_inst.on_pause(
                    studio_messages.RequestPauseEvent(
                        pause_state=studio_sim.PauseState.NORMAL_PAUSED
                    )
                )
            )
            infer_spy.reset_mock()
            with mock.patch.object(
                plugin_inst, "_build_snapshot", wraps=plugin_inst._build_snapshot
            ) as paused_snap_spy:
                for _ in range(10):
                    plugin_inst.on_pre_step(
                        studio_messages.PreStepEvent(model=model, data=data)
                    )
                    self.assertFalse(
                        plugin_inst.on_step(
                            studio_messages.StepEvent(model=model, data=data)
                        )
                    )
                    plugin_inst.on_post_step(
                        studio_messages.PostStepEvent(model=model, data=data)
                    )
                self.assertEqual(infer_spy.call_count, 0)
                self.assertEqual(paused_snap_spy.call_count, 0)
                self.assertEqual(b64_spy.call_count, 0)

    def test_sim_plugin_real_viewer_handle_step_control_and_sim_history_integration(
        self,
    ) -> None:
        from rl import export_policy

        msg_mod, sim_mod, _ = self._load_studio_modules()
        viewer_ep, sim_ep = studio_launch_thread.make_thread_endpoints()
        sc = studio_step_control.StepControl()
        sh = studio_sim_history.SimHistory()
        anthro = sim_mod.AnthroSimPlugin()
        anthro.kinematic_step_sleep_s = 0.0

        handle = studio_viewer_handle.ViewerHandle(
            sim_ep, sim_plugins=[anthro, sc, sh]
        )
        try:
            handle.dispatch(studio_messages.LoadModelEvent(path=""))
            self.assertIsNotNone(handle.model)
            self.assertIsNotNone(handle.data)
            handle.sync()

            # 1. SingleStepEvent in paused kinematic_play must NOT leak a stale
            #    physics step into StepControl when switching to physics while paused.
            viewer_ep.send_to_sim(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.NORMAL_PAUSED,
                    speed=100.0,
                )
            )
            handle.sync()
            phase_before = anthro.phase
            viewer_ep.send_to_sim(studio_messages.SingleStepEvent())
            handle.sync()
            self.assertGreater(anthro.phase, phase_before)
            self.assertEqual(float(handle.data.time), 0.0)

            viewer_ep.send_to_sim(
                msg_mod.SetPlayModeEvent(play_mode="physics_tonic")
            )
            handle.sync()
            handle.sync()
            self.assertEqual(float(handle.data.time), 0.0)
            self.assertTrue(np.allclose(handle.data.act, anthro.tonic_level))
            self.assertTrue(np.allclose(handle.data.ctrl, anthro.tonic_level))

            # 2. Simultaneous ResetEvent + SimHistorySnapshot must NOT desync
            #    AnthroSimPlugin._paused from StepControl when SimHistory ignores scrub.
            viewer_ep.send_to_sim(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.UNPAUSED,
                    speed=100.0,
                )
            )
            for _ in range(5):
                time.sleep(0.004)
                handle.sync()
            self.assertGreater(float(handle.data.time), 0.0)
            self.assertGreater(sh.sim_history.size(), 1)

            viewer_ep.send_to_sim(studio_messages.ResetEvent())
            viewer_ep.send_to_sim(studio_sim_history.SimHistorySnapshot(index=-1))
            handle.sync()
            self.assertEqual(
                sc.step_control.get_pause_state(), studio_sim.PauseState.UNPAUSED
            )
            self.assertFalse(anthro._paused)

            # 3. ResetPoseEvent dispatches ResetEvent, resetting SimHistory so
            #    scrubbing cannot jump back to pre-reset frames.
            for _ in range(5):
                time.sleep(0.004)
                handle.sync()
            pre_reset_time = float(handle.data.time)
            self.assertGreater(pre_reset_time, 0.0)

            viewer_ep.send_to_sim(msg_mod.ResetPoseEvent())
            handle.sync()
            self.assertLess(float(handle.data.time), pre_reset_time)
            self.assertEqual(sh.sim_history.size(), 1)
            self.assertTrue(np.allclose(handle.data.act, anthro.tonic_level))

            # 4. Paused physics_smoke_untrained: idle ticks do 0 snapshot builds,
            #    StateEvent refreshes telemetry on edit, SimHistory scrub preserves
            #    pose in physics & kinematic modes, and SingleStep respects frame_skip.
            viewer_ep.send_to_sim(
                msg_mod.SetPlayModeEvent(play_mode="physics_smoke_untrained")
            )
            for _ in range(8):
                time.sleep(0.004)
                handle.sync()
            self.assertGreater(sh.sim_history.size(), 2)

            viewer_ep.send_to_sim(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.NORMAL_PAUSED,
                    speed=100.0,
                )
            )
            handle.sync()
            _ = viewer_ep.get_sim_snapshots()

            with mock.patch.object(
                anthro, "_build_snapshot", wraps=anthro._build_snapshot
            ) as snap_spy:
                for _ in range(10):
                    handle.sync()
                self.assertEqual(snap_spy.call_count, 0)

                # User edits a state value while paused -> telemetry refreshes once.
                sig = int(mujoco.mjtState.mjSTATE_CTRL)
                ctrl_state = np.full(
                    mujoco.mj_stateSize(handle.model, sig), 0.33, dtype=np.float64
                )
                viewer_ep.send_to_sim(
                    studio_messages.StateEvent(state=ctrl_state, state_sig=sig)
                )
                handle.sync()
                self.assertEqual(snap_spy.call_count, 1)
                self.assertTrue(np.allclose(handle.data.ctrl, 0.33))

            # Scrub backward in physics mode: snapshot reflects scrubbed sim_time.
            _ = viewer_ep.get_sim_snapshots()
            t_before_scrub = float(handle.data.time)
            viewer_ep.send_to_sim(studio_sim_history.SimHistorySnapshot(index=-2))
            handle.sync()
            t_after_scrub = float(handle.data.time)
            self.assertLess(t_after_scrub, t_before_scrub)
            snaps = [
                s
                for s in viewer_ep.get_sim_snapshots()
                if isinstance(s, msg_mod.PlaybackStateSnapshot)
            ]
            self.assertEqual(len(snaps), 1)
            self.assertAlmostEqual(snaps[0].sim_time, round(t_after_scrub, 4))

            # Single-step 6 times from paused physics_smoke_untrained -> 2 inferences.
            viewer_ep.send_to_sim(studio_messages.ResetEvent())
            handle.sync()
            with mock.patch.object(
                export_policy,
                "infer_compiled_policy_numpy",
                wraps=export_policy.infer_compiled_policy_numpy,
            ) as infer_spy:
                for _ in range(6):
                    viewer_ep.send_to_sim(studio_messages.SingleStepEvent())
                    handle.sync()
                self.assertEqual(infer_spy.call_count, 2)
                self.assertAlmostEqual(
                    float(handle.data.time),
                    6.0 * float(handle.model.opt.timestep),
                    places=9,
                )
        finally:
            handle.close()
            viewer_ep.close()

    def test_studiod_headless_workspace_verification(self) -> None:
        studiod_path = _resolve_studiod_script()
        if studiod_path is None:
            self.skipTest("studiod.py skill script not installed on this host")
            return

        with tempfile.TemporaryDirectory(prefix="test_anthro_studio_") as tmpdir:
            runtime_dir = Path(tmpdir) / "runtime"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            session_file = runtime_dir / "session.json"
            env = os.environ.copy()
            if not env.get("DISPLAY") and "MUJOCO_GL" not in env:
                env["MUJOCO_GL"] = "osmesa"

            cmd = [
                sys.executable,
                str(studiod_path),
                "--workspace_dir=tools/anthro/studio",
                "--headless_test_steps=3",
                f"--session_file={session_file}",
                f"--runtime_dir={runtime_dir}",
            ]
            if "--trust_workspace_plugins" in studiod_path.read_text(
                encoding="utf-8", errors="ignore"
            ):
                cmd.append("--trust_workspace_plugins")

            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"studiod.py failed ({proc.returncode}) STDOUT={proc.stdout} STDERR={proc.stderr}",
            )
            status_path = runtime_dir / "status.json"
            self.assertTrue(status_path.is_file(), "studiod did not write status.json")
            status = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertTrue(status.get("ok"), f"Unexpected status.json: {status}")

    def test_sim_plugin_policy_selector_coverings_and_workbench_scene_options(self) -> None:
        from tools.anthro import compose_anthro_scene

        msg_mod, sim_mod, _ = self._load_studio_modules()
        discovered = sim_mod.discover_available_policies(REPO_ROOT)
        self.assertGreaterEqual(len(discovered), 1)
        self.assertEqual(discovered[0], msg_mod.DEFAULT_POLICY_REL)
        for rel in discovered:
            self.assertIsNone(FORBIDDEN_PATH_RE.search(rel))
            self.assertFalse(rel.startswith("/"))
            self.assertNotIn("..", rel)

        # Reject path traversal and absolute paths in policy resolver.
        self.assertIsNone(sim_mod.resolve_policy_rel_path("../README.md", REPO_ROOT))
        self.assertIsNone(sim_mod.resolve_policy_rel_path("/etc/passwd", REPO_ROOT))
        self.assertIsNotNone(
            sim_mod.resolve_policy_rel_path(msg_mod.DEFAULT_POLICY_REL, REPO_ROOT)
        )

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="bioprinted_skin",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
        )
        model = spec.compile()
        data = mujoco.MjData(model)

        plugin_inst = sim_mod.AnthroSimPlugin()
        plugin_inst.kinematic_step_sleep_s = 0.0
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle
        plugin_inst.on_post_model(studio_messages.PostModelEvent(model=model, data=data))

        # Scene options support all 5 coverings, hair/iris pigments, workbench, tote, prop.
        plugin_inst.on_set_scene_options(
            msg_mod.SetSceneOptionsEvent(
                covering="bioprinted_skin",
                include_tote=True,
                include_workbench=True,
                include_prop=True,
                hair_pigment="golden_blonde",
                iris_pigment="emerald_green",
            )
        )
        self.assertEqual(plugin_inst.covering, "bioprinted_skin")
        self.assertTrue(plugin_inst.include_workbench)
        self.assertTrue(plugin_inst.include_prop)
        self.assertEqual(plugin_inst.hair_pigment, "golden_blonde")
        self.assertEqual(plugin_inst.iris_pigment, "emerald_green")
        self.assertEqual(dummy_handle.reloaded, 1)

        # Policy selector & physics_policy mode execute compiled policy cleanly.
        plugin_inst.on_refresh_policies(msg_mod.RefreshPoliciesEvent())
        plugin_inst.on_set_policy(
            msg_mod.SetPolicyEvent(policy_path=msg_mod.DEFAULT_POLICY_REL)
        )
        self.assertEqual(plugin_inst.selected_policy, msg_mod.DEFAULT_POLICY_REL)
        self.assertEqual(plugin_inst.policy_quality, "smoke_untrained")

        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_policy")
        )
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        self.assertFalse(
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
        )
        mujoco.mj_step(model, data)
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(snap.selected_policy, msg_mod.DEFAULT_POLICY_REL)
        self.assertEqual(snap.policy_quality, "smoke_untrained")
        self.assertIn(msg_mod.DEFAULT_POLICY_REL, snap.available_policies)

        # Regression: nested rl/runs/**/*.json discovery, malformed/corrupt JSON
        # resilience, deleted-policy quality reset, and play_mode honesty.
        smoke_raw = json.loads(
            (REPO_ROOT / msg_mod.DEFAULT_POLICY_REL).read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory(prefix="test_policy_disc_") as tmpdir:
            tmp_root = Path(tmpdir)
            pol_dir = tmp_root / "robots" / "anthro-01" / "policies"
            runs_dir = tmp_root / "rl" / "runs"
            pol_dir.mkdir(parents=True)
            runs_dir.mkdir(parents=True)
            (pol_dir / "smoke_untrained.json").write_text(
                json.dumps(smoke_raw), encoding="utf-8"
            )
            nested_cand = dict(smoke_raw)
            nested_cand["quality"] = "trained_candidate"
            nested_path = runs_dir / "exp1" / "stage2" / "cand.json"
            nested_path.parent.mkdir(parents=True)
            nested_path.write_text(json.dumps(nested_cand), encoding="utf-8")

            # Malformed null obs_dim and header-only corrupt JSON must not crash or list.
            (runs_dir / "bad_null.json").write_text(
                json.dumps(
                    {
                        "schema": "humanoid-robotics/anthro-policy/1",
                        "obs_dim": None,
                        "action_dim": 416,
                    }
                ),
                encoding="utf-8",
            )
            (runs_dir / "corrupt_header_only.json").write_text(
                json.dumps(
                    {
                        "schema": "humanoid-robotics/anthro-policy/1",
                        "obs_dim": 1515,
                        "action_dim": 416,
                    }
                ),
                encoding="utf-8",
            )

            disc = sim_mod.discover_available_policies(tmp_root)
            self.assertEqual(
                disc,
                (msg_mod.DEFAULT_POLICY_REL, "rl/runs/exp1/stage2/cand.json"),
            )

            with (
                mock.patch.object(sim_mod, "REPO_ROOT", tmp_root),
                mock.patch.object(
                    sim_mod,
                    "DEFAULT_SMOKE_POLICY_PATH",
                    pol_dir / "smoke_untrained.json",
                ),
            ):
                p2 = sim_mod.AnthroSimPlugin()
                p2.play_mode = "physics_smoke_untrained"
                p2.on_set_policy(
                    msg_mod.SetPolicyEvent(policy_path="rl/runs/exp1/stage2/cand.json")
                )
                self.assertEqual(p2.selected_policy, "rl/runs/exp1/stage2/cand.json")
                self.assertEqual(p2.policy_quality, "trained_candidate")
                # Selecting a non-default policy promotes physics_smoke_untrained -> physics_policy.
                self.assertEqual(p2.play_mode, "physics_policy")

                # Explicitly switching back to physics_smoke_untrained restores default smoke policy.
                p2.on_set_play_mode(
                    msg_mod.SetPlayModeEvent(play_mode="physics_smoke_untrained")
                )
                self.assertEqual(p2.selected_policy, msg_mod.DEFAULT_POLICY_REL)
                self.assertEqual(p2.policy_quality, "smoke_untrained")

                # Re-select candidate, delete it on disk, then refresh -> quality resets cleanly.
                p2.on_set_policy(
                    msg_mod.SetPolicyEvent(policy_path="rl/runs/exp1/stage2/cand.json")
                )
                self.assertEqual(p2.policy_quality, "trained_candidate")
                nested_path.unlink()
                p2.on_refresh_policies(msg_mod.RefreshPoliciesEvent())
                self.assertEqual(p2.selected_policy, msg_mod.DEFAULT_POLICY_REL)
                self.assertEqual(p2.policy_quality, "smoke_untrained")

    def test_viewer_plugin_build_gui_and_implot_traces_smoke(self) -> None:
        msg_mod, _, viewer_mod = self._load_studio_modules()
        imgui = studio_app_plugins.imgui

        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()

        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerSmoke", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())

            # Frame 1: Initial empty-trace kinematic frame
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()

            # Feed bioprinted_skin + workbench + prop physics snapshots to populate ImPlot traces.
            rows = tuple((f"muscle_{i}", 0.05 + 0.001 * i, 0.15) for i in range(416))
            for step in range(5):
                snap = msg_mod.PlaybackStateSnapshot(
                    clip="work_reach",
                    phase=0.25,
                    hand_posture="power_grasp",
                    covering="bioprinted_skin",
                    include_tote=True,
                    include_workbench=True,
                    include_prop=True,
                    hair_pigment="auburn_copper",
                    iris_pigment="cyan_sensor",
                    play_mode="physics_policy",
                    selected_policy=msg_mod.DEFAULT_POLICY_REL,
                    policy_quality="smoke_untrained",
                    available_policies=(
                        msg_mod.DEFAULT_POLICY_REL,
                        "rl/runs/demo_candidate.json",
                    ),
                    com_z=0.94 - 0.01 * step,
                    r_foot_force_n=210.0 + 5.0 * step,
                    l_foot_force_n=205.0 - 4.0 * step,
                    peak_act=0.12,
                    sim_time=0.01 * (step + 1),
                    muscle_preview_rows=rows,
                )
                viewer_inst.on_state_snapshot(snap)
                imgui.NewFrame()
                viewer_inst.build_gui()
                imgui.EndFrame()

            self.assertEqual(len(viewer_inst._trace_x), 5)
            self.assertEqual(len(viewer_inst._trace_com_z), 5)
            self.assertEqual(len(viewer_inst._trace_r_force), 5)
            self.assertEqual(len(viewer_inst._trace_l_force), 5)
            self.assertEqual(
                viewer_inst.covering_idx,
                msg_mod.COVERING_MODES.index("bioprinted_skin"),
            )
            self.assertTrue(viewer_inst.include_workbench)
            self.assertTrue(viewer_inst.include_prop)

            # Reset sim_time backward clears traces cleanly and renders 1-sample ImPlot frame.
            viewer_inst.on_state_snapshot(
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_policy",
                    sim_time=0.0,
                    com_z=0.945,
                )
            )
            self.assertEqual(len(viewer_inst._trace_x), 1)
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()

            # Frame with window closed is a clean no-op.
            viewer_inst.window_open = False
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()
        finally:
            ui.close()

    def test_m13_studio_dynamic_props_slicing_qp_mode_and_muscle_filters(self) -> None:
        from rl import export_policy
        from tools.anthro import compose_anthro_scene

        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()
        imgui = studio_app_plugins.imgui

        # 1. Verify muscle group classifier covers all 416 real Anthro-01 actuators cleanly.
        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        self.assertEqual(model.nq, 143)
        self.assertEqual(model.nv, 140)
        self.assertEqual(model.nu, 416)

        counts: dict[str, int] = {}
        real_rows: list[tuple[str, float, float]] = []
        for idx in range(model.nu):
            aname = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), idx)
            grp = msg_mod.classify_muscle_group(aname)
            counts[grp] = counts.get(grp, 0) + 1
            real_rows.append((aname, 0.05, 0.15))
        self.assertEqual(counts, {"Trunk": 210, "Arm": 52, "Hand": 74, "Leg": 80})

        # 2. Dynamic-props DOF slicing preserves kinematic posing & OBS_DIM=1515 invariant.
        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        plugin_inst = sim_mod.AnthroSimPlugin()
        plugin_inst.kinematic_step_sleep_s = 0.0
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle

        plugin_inst.on_set_scene_options(
            msg_mod.SetSceneOptionsEvent(
                covering="none",
                include_tote=True,
                include_workbench=True,
                include_prop=True,
                pelvis_weld_stand=True,
                dynamic_props=True,
            )
        )
        self.assertTrue(plugin_inst.pelvis_weld_stand)
        self.assertTrue(plugin_inst.dynamic_props)
        self.assertEqual(dummy_handle.reloaded, 1)

        plugin_inst.on_post_model(studio_messages.PostModelEvent(model=model, data=data))
        self.assertAlmostEqual(float(data.body("pelvis").xpos[2]), 0.9455, delta=0.002)
        self.assertAlmostEqual(
            float(data.body("prop_calibration_vial").xpos[2]),
            compose_anthro_scene.WORKBENCH_SURFACE_Z,
            places=4,
        )

        obs = plugin_inst._compute_obs_for_policy(model, data)
        self.assertEqual(obs.shape, (export_policy.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(obs)))

        # 3. physics_workbench_qp mode runs cleanly through lifted transit ramp,
        #    keeps dynamic calibration_vial upright with 0 substep hand-vial contacts,
        #    and converges wrist tracking tightly.
        from tools.anthro import workbench_reach_qp as wqp

        vial_init_pos = data.body("prop_calibration_vial").xpos.copy()
        tote_init_pos = data.body("tote_calibration_tote").xpos.copy()
        all_hand_ids = {
            int(model.body(b).id)
            for b in (wqp.HAND_COLLISION_BODIES_L + wqp.HAND_COLLISION_BODIES_R)
        }
        vial_ids = {int(model.body("prop_calibration_vial").id)}
        tote_ids = {int(model.body("tote_calibration_tote").id)}
        wb_ids = {int(model.body("workbench_workbench_table").id)}
        all_robot_ids = set(range(1, model.nbody)) - vial_ids - tote_ids - wb_ids
        vial_contacts = 0
        wb_contacts = 0
        scrub_saved: dict[str, object] = {}

        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_workbench_qp")
        )
        for step_idx in range(1300):
            if step_idx == 1000:
                scrub_saved["qpos"] = data.qpos.copy()
                scrub_saved["qvel"] = data.qvel.copy()
                scrub_saved["act"] = data.act.copy()
                scrub_saved["time"] = float(data.time)
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            self.assertFalse(
                plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            )
            mujoco.mj_step(model, data)
            vial_contacts += wqp._count_body_contacts(model, data, all_hand_ids, vial_ids)
            wb_contacts += wqp._count_body_contacts(model, data, all_hand_ids, wb_ids)
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        self.assertIsNotNone(plugin_inst._qp_q_via)
        self.assertTrue(np.all(np.isfinite(data.ctrl)))
        self.assertGreaterEqual(float(np.min(data.ctrl)), 0.0)
        self.assertLessEqual(float(np.max(data.ctrl)), 1.0)
        self.assertEqual(vial_contacts, 0)
        self.assertEqual(wb_contacts, 0)
        self.assertGreater(float(data.body("prop_calibration_vial").xmat[8]), 0.8)
        vial_disp_mm = (
            float(np.linalg.norm(data.body("prop_calibration_vial").xpos - vial_init_pos))
            * 1000.0
        )
        self.assertLess(vial_disp_mm, 1.0)
        qp_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(qp_snap.play_mode, "physics_workbench_qp")
        self.assertTrue(qp_snap.pelvis_weld_stand)
        self.assertTrue(qp_snap.dynamic_props)
        self.assertGreater(qp_snap.qp_wrist_error_mm, 0.0)
        self.assertLessEqual(qp_snap.qp_wrist_error_mm, 10.0)

        # 3b. SimHistory scrub backward at hover (2.6s -> 2.0s) and resume must NOT
        #     snap back to q_stand or knock calibration_vial over.
        qp_start_before_scrub = plugin_inst._qp_start_time
        data.qpos[:] = scrub_saved["qpos"]
        data.qvel[:] = scrub_saved["qvel"]
        data.act[:] = scrub_saved["act"]
        data.time = float(scrub_saved["time"])
        mujoco.mj_forward(model, data)
        plugin_inst.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-300))
        plugin_inst.on_step_control(
            studio_messages.StepControlSnapshot(
                pause_state=studio_sim.PauseState.UNPAUSED, speed=100.0
            )
        )
        scrub_vial_contacts = 0
        scrub_wb_contacts = 0
        for _ in range(300):
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            mujoco.mj_step(model, data)
            scrub_vial_contacts += wqp._count_body_contacts(
                model, data, all_hand_ids, vial_ids
            )
            scrub_wb_contacts += wqp._count_body_contacts(
                model, data, all_hand_ids, wb_ids
            )
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        self.assertEqual(scrub_vial_contacts, 0)
        self.assertEqual(scrub_wb_contacts, 0)
        self.assertAlmostEqual(
            float(plugin_inst._qp_start_time), float(qp_start_before_scrub), places=9
        )
        self.assertGreater(float(data.body("prop_calibration_vial").xmat[8]), 0.8)
        self.assertLess(
            float(np.linalg.norm(data.body("prop_calibration_vial").xpos - vial_init_pos))
            * 1000.0,
            1.0,
        )
        self.assertLessEqual(plugin_inst._qp_wrist_error_mm, 10.0)

        # 3c. Transition from kinematic work_reach@0.5 directly into physics_workbench_qp
        #     anchors from actual pose and keeps both dynamic props upright with 0 contacts.
        wr_data = mujoco.MjData(model)
        wr_plugin = sim_mod.AnthroSimPlugin()
        wr_plugin.kinematic_step_sleep_s = 0.0
        wr_plugin.include_workbench = True
        wr_plugin.include_tote = True
        wr_plugin.include_prop = True
        wr_plugin.pelvis_weld_stand = True
        wr_plugin.dynamic_props = True
        wr_plugin.handle = _DummyHandle(model, wr_data)
        wr_plugin.on_post_model(studio_messages.PostModelEvent(model=model, data=wr_data))
        wr_plugin.on_set_clip(msg_mod.SetClipEvent(clip="work_reach"))
        wr_plugin.on_set_phase(msg_mod.SetPhaseEvent(phase=0.5))
        wr_plugin.on_set_play_mode(msg_mod.SetPlayModeEvent(play_mode="kinematic_scrub"))
        wr_plugin.on_pre_step(studio_messages.PreStepEvent(model=model, data=wr_data))
        wr_plugin.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_workbench_qp")
        )
        wr_vial_c = 0
        wr_tote_c = 0
        wr_wb_c = 0
        for _ in range(1300):
            wr_plugin.on_pre_step(studio_messages.PreStepEvent(model=model, data=wr_data))
            wr_plugin.on_step(studio_messages.StepEvent(model=model, data=wr_data))
            mujoco.mj_step(model, wr_data)
            wr_vial_c += wqp._count_body_contacts(model, wr_data, all_robot_ids, vial_ids)
            wr_tote_c += wqp._count_body_contacts(model, wr_data, all_robot_ids, tote_ids)
            wr_wb_c += wqp._count_body_contacts(model, wr_data, all_robot_ids, wb_ids)
            wr_plugin.on_post_step(studio_messages.PostStepEvent(model=model, data=wr_data))
        self.assertEqual(wr_vial_c, 0)
        self.assertEqual(wr_tote_c, 0)
        self.assertEqual(wr_wb_c, 0)
        self.assertGreater(float(wr_data.body("prop_calibration_vial").xmat[8]), 0.8)
        self.assertGreater(float(wr_data.body("tote_calibration_tote").xmat[8]), 0.8)
        self.assertLess(
            float(np.linalg.norm(wr_data.body("prop_calibration_vial").xpos - vial_init_pos))
            * 1000.0,
            1.0,
        )
        self.assertLess(
            float(np.linalg.norm(wr_data.body("tote_calibration_tote").xpos - tote_init_pos))
            * 1000.0,
            1.0,
        )
        self.assertLessEqual(wr_plugin._qp_wrist_error_mm, 10.0)

        # 4. Viewer plugin muscle group & search filters + headless ImGui render pass.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        viewer_inst.on_state_snapshot(
            msg_mod.PlaybackStateSnapshot(
                play_mode="physics_workbench_qp",
                include_workbench=True,
                include_tote=True,
                include_prop=True,
                pelvis_weld_stand=True,
                dynamic_props=True,
                qp_wrist_error_mm=11.5,
                com_z=0.94,
                sim_time=0.05,
                muscle_preview_rows=tuple(real_rows),
            )
        )
        self.assertTrue(viewer_inst.pelvis_weld_stand)
        self.assertTrue(viewer_inst.dynamic_props)

        for grp_idx, expected_n in ((0, 416), (1, 74), (2, 52), (3, 210), (4, 80)):
            viewer_inst.muscle_group_idx = grp_idx
            viewer_inst.muscle_search = ""
            self.assertEqual(len(viewer_inst._filtered_muscle_rows()), expected_n)

        viewer_inst.muscle_group_idx = msg_mod.MUSCLE_GROUPS.index("Arm")
        viewer_inst.muscle_search = "delt"
        self.assertEqual(len(viewer_inst._filtered_muscle_rows()), 6)

        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM13", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()

            # Zero matching rows in virtualized ListClipper must render cleanly.
            viewer_inst.muscle_search = "zzzz_no_match"
            self.assertEqual(len(viewer_inst._filtered_muscle_rows()), 0)
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()
        finally:
            ui.close()

        # 5. Floor-prop (include_workbench=False, include_prop=True) QP mode must not
        #    target a floor prop under a contradictory workbench-height clearance barrier.
        floor_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=True,
            include_prop=True,
            dynamic_props=False,
            pelvis_weld_stand=True,
        )
        floor_m = floor_spec.compile()
        floor_d = mujoco.MjData(floor_m)
        floor_plugin = sim_mod.AnthroSimPlugin()
        floor_plugin.include_workbench = False
        floor_plugin.include_prop = True
        floor_plugin.pelvis_weld_stand = True
        floor_plugin.handle = _DummyHandle(floor_m, floor_d)
        floor_plugin.on_post_model(studio_messages.PostModelEvent(model=floor_m, data=floor_d))
        floor_plugin.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_workbench_qp")
        )
        _, _, _, _, q_t_floor, tgt_floor = floor_plugin._ensure_workbench_qp(floor_m, floor_d)
        check_d = mujoco.MjData(floor_m)
        check_d.qpos[:129] = q_t_floor
        mujoco.mj_fwdPosition(floor_m, check_d)
        floor_ik_err_mm = float(np.linalg.norm(tgt_floor - check_d.body("lunate_l").xpos)) * 1000.0
        self.assertLess(floor_ik_err_mm, 1.0)

        # 6. Real ViewerHandle + StepControl + SimHistory integration for physics_workbench_qp:
        #    0 QP solves / 0 snapshot rebuilds while paused, clean scrub/single-step, and
        #    mid-reach SetHandPostureEvent preserves _qp_start_time without snap-back.
        viewer_ep, sim_ep = studio_launch_thread.make_thread_endpoints()
        sc = studio_step_control.StepControl()
        sh = studio_sim_history.SimHistory()
        qp_anthro = sim_mod.AnthroSimPlugin()
        qp_anthro.kinematic_step_sleep_s = 0.0
        qp_anthro.include_workbench = True
        qp_anthro.include_tote = True
        qp_anthro.include_prop = True
        qp_anthro.pelvis_weld_stand = True
        qp_anthro.dynamic_props = True
        qp_handle = studio_viewer_handle.ViewerHandle(
            sim_ep, sim_plugins=[qp_anthro, sc, sh]
        )
        try:
            qp_handle.dispatch(studio_messages.LoadModelEvent(path=""))
            qp_handle.sync()
            viewer_ep.send_to_sim(
                msg_mod.SetPlayModeEvent(play_mode="physics_workbench_qp")
            )
            for _ in range(10):
                time.sleep(0.005)
                qp_handle.sync()
            self.assertGreater(float(qp_handle.data.time), 0.0)
            self.assertGreater(sh.sim_history.size(), 1)

            # Mid-reach SetHandPostureEvent keeps _qp_start_time unchanged (no snap-back)
            # and updates _qp_q_via cleanly.
            start_before = qp_anthro._qp_start_time
            self.assertIsNotNone(start_before)
            self.assertIsNotNone(qp_anthro._qp_q_via)
            via_before = qp_anthro._qp_q_via.copy()
            viewer_ep.send_to_sim(msg_mod.SetHandPostureEvent(hand_posture="pinch"))
            for _ in range(4):
                time.sleep(0.005)
                qp_handle.sync()
            self.assertAlmostEqual(float(qp_anthro._qp_start_time), float(start_before), places=9)
            self.assertIsNotNone(qp_anthro._qp_q_via)
            self.assertFalse(np.allclose(qp_anthro._qp_q_via, via_before))

            # Pause: 10 idle ticks do zero QP solves and zero snapshot rebuilds.
            viewer_ep.send_to_sim(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.NORMAL_PAUSED,
                    speed=100.0,
                )
            )
            qp_handle.sync()
            _ = viewer_ep.get_sim_snapshots()
            with (
                mock.patch.object(
                    qp_anthro,
                    "_compute_workbench_qp_ctrl",
                    wraps=qp_anthro._compute_workbench_qp_ctrl,
                ) as qp_spy,
                mock.patch.object(
                    qp_anthro, "_build_snapshot", wraps=qp_anthro._build_snapshot
                ) as snap_spy,
            ):
                for _ in range(10):
                    qp_handle.sync()
                self.assertEqual(qp_spy.call_count, 0)
                self.assertEqual(snap_spy.call_count, 0)

            # Scrub backward and single-step cleanly in QP mode without wiping _qp_q_via.
            t_pre_scrub = float(qp_handle.data.time)
            start_pre_scrub = qp_anthro._qp_start_time
            viewer_ep.send_to_sim(studio_sim_history.SimHistorySnapshot(index=-2))
            qp_handle.sync()
            t_post_scrub = float(qp_handle.data.time)
            self.assertLess(t_post_scrub, t_pre_scrub)
            self.assertIsNotNone(qp_anthro._qp_q_via)
            self.assertAlmostEqual(
                float(qp_anthro._qp_start_time), float(start_pre_scrub), places=9
            )
            viewer_ep.send_to_sim(studio_messages.SingleStepEvent())
            qp_handle.sync()
            self.assertGreater(float(qp_handle.data.time), t_post_scrub)
        finally:
            qp_handle.close()
            viewer_ep.close()

    def test_m14_studio_physics_pick_place_qp_mode_and_ui(self) -> None:
        from rl import export_policy
        from tools.anthro import compose_anthro_scene

        imgui = studio_app_plugins.imgui
        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()
        self.assertIn("physics_pick_place_qp", msg_mod.PLAY_MODES)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        plugin_inst = sim_mod.AnthroSimPlugin()
        plugin_inst.kinematic_step_sleep_s = 0.0
        plugin_inst.include_workbench = True
        plugin_inst.include_tote = True
        plugin_inst.include_prop = True
        plugin_inst.pelvis_weld_stand = True
        plugin_inst.dynamic_props = True
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle
        plugin_inst.on_post_model(studio_messages.PostModelEvent(model=model, data=data))
        plugin_inst.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_pick_place_qp")
        )

        # Step across hover into pre_grasp (> 160 control steps * 5 substeps = 800)
        # and verify finite controls, OBS_DIM=1515 invariance, and scrub/reset safety.
        scrub_saved: dict[str, object] | None = None
        for step_idx in range(825):
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            mujoco.mj_step(model, data)
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
            if step_idx == 100:
                scrub_saved = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                }

        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertTrue(np.all(np.isfinite(data.ctrl[:416])))
        self.assertGreaterEqual(float(np.min(data.ctrl[:416])), 0.0)
        self.assertLessEqual(float(np.max(data.ctrl[:416])), 1.0)
        obs = plugin_inst._compute_obs_for_policy(model, data)
        self.assertEqual(obs.shape, (export_policy.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(obs)))

        last_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(last_snap.play_mode, "physics_pick_place_qp")
        self.assertEqual(last_snap.pick_place_phase, "pre_grasp")
        self.assertIsInstance(last_snap.pick_place_grasp_retained, bool)
        self.assertGreaterEqual(float(last_snap.qp_wrist_error_mm), 0.0)

        # Backward SimHistory scrub + single step + reset must remain finite and clean.
        assert scrub_saved is not None
        data.qpos[:] = scrub_saved["qpos"]
        data.qvel[:] = scrub_saved["qvel"]
        data.act[:] = scrub_saved["act"]
        data.time = float(scrub_saved["time"])
        mujoco.mj_forward(model, data)
        plugin_inst.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-10))
        plugin_inst.on_single_step(studio_messages.SingleStepEvent())
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        mujoco.mj_step(model, data)
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        self.assertEqual(dummy_handle.sent_snapshots[-1].pick_place_phase, "hover")
        plugin_inst.on_step_control(
            studio_messages.StepControlSnapshot(
                pause_state=studio_sim.PauseState.UNPAUSED, speed=100.0
            )
        )
        plugin_inst.on_reset(studio_messages.ResetEvent())
        self.assertIsNone(plugin_inst._pp_stepper)
        self.assertEqual(plugin_inst._pp_phase, "")

        # Scene without workbench or prop must still step without KeyError.
        floor_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=True,
        )
        floor_m = floor_spec.compile()
        floor_d = mujoco.MjData(floor_m)
        floor_plugin = sim_mod.AnthroSimPlugin()
        floor_plugin.include_workbench = False
        floor_plugin.include_tote = False
        floor_plugin.include_prop = False
        floor_plugin.pelvis_weld_stand = True
        floor_plugin.handle = _DummyHandle(floor_m, floor_d)
        floor_plugin.on_post_model(
            studio_messages.PostModelEvent(model=floor_m, data=floor_d)
        )
        floor_plugin.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_pick_place_qp")
        )
        for _ in range(10):
            floor_plugin.on_pre_step(
                studio_messages.PreStepEvent(model=floor_m, data=floor_d)
            )
            mujoco.mj_step(floor_m, floor_d)
            floor_plugin.on_post_step(
                studio_messages.PostStepEvent(model=floor_m, data=floor_d)
            )
        self.assertEqual(floor_plugin._pp_phase, "hover")
        self.assertFalse(floor_plugin._pp_grasp_retained)

        # Headless Dear ImGui render pass in physics_pick_place_qp mode.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        viewer_inst.on_state_snapshot(
            msg_mod.PlaybackStateSnapshot(
                play_mode="physics_pick_place_qp",
                include_workbench=True,
                include_tote=True,
                include_prop=True,
                pelvis_weld_stand=True,
                dynamic_props=True,
                qp_wrist_error_mm=4.2,
                pick_place_phase="lift",
                pick_place_grasp_retained=True,
                com_z=0.94,
                sim_time=5.1,
                muscle_preview_rows=last_snap.muscle_preview_rows,
            )
        )
        self.assertEqual(
            viewer_inst.play_mode_idx,
            msg_mod.PLAY_MODES.index("physics_pick_place_qp"),
        )
        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM14", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()
        finally:
            ui.close()

    def test_m15_studio_one_click_presets_replay_slip_and_vial_to_tote_mode(self) -> None:
        from rl import export_policy
        from tools.anthro import compose_anthro_scene

        imgui = studio_app_plugins.imgui
        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()
        self.assertIn("physics_vial_to_tote_qp", msg_mod.PLAY_MODES)
        self.assertEqual(
            msg_mod.WORKBENCH_PRESETS[:4],
            (
                "kinematic_stand",
                "workbench_reach_qp",
                "pick_place_tabletop",
                "pick_place_vial_to_tote",
            ),
        )

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        model = spec.compile()
        data = mujoco.MjData(model)

        # 1. One-click ApplyPresetEvent applies all 5 scene toggles + play mode +
        #    stand_neutral clip reset in exactly ONE scene reload.
        plugin_inst = sim_mod.AnthroSimPlugin()
        plugin_inst.kinematic_step_sleep_s = 0.0
        plugin_inst.clip = "walk"
        plugin_inst.phase = 0.4
        plugin_inst.hand_posture = "pinch"
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle
        plugin_inst.on_apply_preset(
            msg_mod.ApplyPresetEvent(preset="pick_place_tabletop")
        )
        self.assertEqual(dummy_handle.reloaded, 1)
        self.assertTrue(plugin_inst.include_workbench)
        self.assertTrue(plugin_inst.include_tote)
        self.assertTrue(plugin_inst.include_prop)
        self.assertTrue(plugin_inst.pelvis_weld_stand)
        self.assertTrue(plugin_inst.dynamic_props)
        self.assertEqual(plugin_inst.play_mode, "physics_pick_place_qp")
        self.assertEqual(plugin_inst.clip, "stand_neutral")
        self.assertEqual(plugin_inst.hand_posture, "open")
        self.assertEqual(plugin_inst.phase, 0.0)

        # Simulate reload completion via PostModelEvent.
        plugin_inst.on_post_model(studio_messages.PostModelEvent(model=model, data=data))
        self.assertEqual(
            dummy_handle.sent_snapshots[-1].active_preset, "pick_place_tabletop"
        )

        # 2. Switching to pick_place_vial_to_tote uses identical 5 scene toggles ->
        #    ZERO extra reloads, resets cleanly to t=0, and updates play_mode.
        plugin_inst.on_apply_preset(
            msg_mod.ApplyPresetEvent(preset="pick_place_vial_to_tote")
        )
        self.assertEqual(dummy_handle.reloaded, 1)
        self.assertEqual(plugin_inst.play_mode, "physics_vial_to_tote_qp")
        self.assertEqual(float(data.time), 0.0)
        self.assertEqual(
            dummy_handle.sent_snapshots[-1].active_preset, "pick_place_vial_to_tote"
        )

        # 3. Step into lift (> 460 ctrl steps * 5 substeps = 2300) and verify live
        #    grasp retention, wrist-local slip telemetry, and OBS_DIM=1515 invariance.
        scrub_hover: dict[str, object] | None = None
        scrub_early_lift: dict[str, object] | None = None
        for step_idx in range(2500):
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            mujoco.mj_step(model, data)
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
            if step_idx == 100:
                scrub_hover = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                }
            elif step_idx == 2315:
                scrub_early_lift = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                    "peak_slip": dummy_handle.sent_snapshots[-1].pick_place_peak_wrist_local_slip_mm,
                }

        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertTrue(np.all(np.isfinite(data.ctrl[:416])))
        obs = plugin_inst._compute_obs_for_policy(model, data)
        self.assertEqual(obs.shape, (export_policy.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(obs)))

        lift_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(lift_snap.play_mode, "physics_vial_to_tote_qp")
        self.assertEqual(lift_snap.active_preset, "pick_place_vial_to_tote")
        self.assertEqual(lift_snap.pick_place_phase, "lift")
        self.assertTrue(lift_snap.pick_place_grasp_retained)
        self.assertIsNotNone(lift_snap.pick_place_wrist_local_slip_mm)
        self.assertIsNotNone(lift_snap.pick_place_peak_wrist_local_slip_mm)
        self.assertGreaterEqual(float(lift_snap.pick_place_wrist_local_slip_mm), 0.0)
        self.assertLess(float(lift_snap.pick_place_peak_wrist_local_slip_mm), 35.0)

        # 4a. Backward SimHistory scrub WITHIN lift while paused immediately prunes
        #     future peak slip and resync clears stepper integrators on resume.
        assert scrub_early_lift is not None
        later_peak_slip = float(lift_snap.pick_place_peak_wrist_local_slip_mm)
        self.assertGreater(later_peak_slip, float(scrub_early_lift["peak_slip"]) + 2.0)
        data.qpos[:] = scrub_early_lift["qpos"]
        data.qvel[:] = scrub_early_lift["qvel"]
        data.act[:] = scrub_early_lift["act"]
        data.time = float(scrub_early_lift["time"])
        mujoco.mj_forward(model, data)
        plugin_inst.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-185))
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        mid_scrub_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(mid_scrub_snap.pick_place_phase, "lift")
        self.assertIsNotNone(mid_scrub_snap.pick_place_peak_wrist_local_slip_mm)
        self.assertLess(
            float(mid_scrub_snap.pick_place_peak_wrist_local_slip_mm),
            later_peak_slip - 1.0,
        )
        plugin_inst.on_single_step(studio_messages.SingleStepEvent())
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        self.assertEqual(float(np.linalg.norm(plugin_inst._pp_stepper.ijnt)), 0.0)
        self.assertEqual(float(np.linalg.norm(plugin_inst._pp_stepper.iti)), 0.0)
        mujoco.mj_step(model, data)
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))

        # 4b. Backward SimHistory scrub before lift anchor updates telemetry IMMEDIATELY
        #     while paused (before any single-step) and stays safe on single-step.
        assert scrub_hover is not None
        data.qpos[:] = scrub_hover["qpos"]
        data.qvel[:] = scrub_hover["qvel"]
        data.act[:] = scrub_hover["act"]
        data.time = float(scrub_hover["time"])
        mujoco.mj_forward(model, data)
        plugin_inst.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-10))
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        paused_scrub_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(paused_scrub_snap.pick_place_phase, "hover")
        self.assertFalse(paused_scrub_snap.pick_place_grasp_retained)
        self.assertIsNone(paused_scrub_snap.pick_place_wrist_local_slip_mm)
        self.assertIsNone(paused_scrub_snap.pick_place_peak_wrist_local_slip_mm)
        plugin_inst.on_single_step(studio_messages.SingleStepEvent())
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        mujoco.mj_step(model, data)
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        scrub_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(scrub_snap.pick_place_phase, "hover")
        self.assertIsNone(scrub_snap.pick_place_wrist_local_slip_mm)
        self.assertIsNone(scrub_snap.pick_place_peak_wrist_local_slip_mm)

        # 5. ReplayPickPlaceEvent unpauses, resets t=0, clears stepper/slip, and
        #    replays cleanly from hover.
        self.assertTrue(plugin_inst._paused)
        plugin_inst.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
        self.assertFalse(plugin_inst._paused)
        self.assertEqual(float(data.time), 0.0)
        self.assertIsNone(plugin_inst._pp_stepper)
        self.assertEqual(plugin_inst.play_mode, "physics_vial_to_tote_qp")
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        mujoco.mj_step(model, data)
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        self.assertEqual(dummy_handle.sent_snapshots[-1].pick_place_phase, "hover")

        # 6. Fallback scene without workbench/tote/prop must step without KeyError.
        bare_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=True,
        )
        bare_m = bare_spec.compile()
        bare_d = mujoco.MjData(bare_m)
        bare_plugin = sim_mod.AnthroSimPlugin()
        bare_plugin.include_workbench = False
        bare_plugin.include_tote = False
        bare_plugin.include_prop = False
        bare_plugin.pelvis_weld_stand = True
        bare_plugin.handle = _DummyHandle(bare_m, bare_d)
        bare_plugin.on_post_model(
            studio_messages.PostModelEvent(model=bare_m, data=bare_d)
        )
        bare_plugin.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_vial_to_tote_qp")
        )
        for _ in range(10):
            bare_plugin.on_pre_step(
                studio_messages.PreStepEvent(model=bare_m, data=bare_d)
            )
            mujoco.mj_step(bare_m, bare_d)
            bare_plugin.on_post_step(
                studio_messages.PostStepEvent(model=bare_m, data=bare_d)
            )
        self.assertEqual(bare_plugin._pp_phase, "hover")
        self.assertIsNone(bare_plugin._pp_wrist_local_slip_mm)
        # ReplayPickPlaceEvent on a bare scene restores the matching workbench preset toggles.
        bare_plugin.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
        self.assertEqual(bare_plugin.handle.reloaded, 1)
        self.assertTrue(bare_plugin.include_workbench)
        self.assertTrue(bare_plugin.include_tote)
        self.assertTrue(bare_plugin.include_prop)
        self.assertTrue(bare_plugin.pelvis_weld_stand)
        self.assertTrue(bare_plugin.dynamic_props)
        self.assertEqual(bare_plugin.play_mode, "physics_vial_to_tote_qp")

        # 7. Real ViewerHandle + StepControl + SimHistory integration for ApplyPresetEvent
        #    and ReplayPickPlaceEvent (including applying a preset while paused).
        viewer_ep, sim_ep = studio_launch_thread.make_thread_endpoints()
        sc = studio_step_control.StepControl()
        sh = studio_sim_history.SimHistory()
        live_anthro = sim_mod.AnthroSimPlugin()
        live_anthro.kinematic_step_sleep_s = 0.0
        live_handle = studio_viewer_handle.ViewerHandle(
            sim_ep, sim_plugins=[live_anthro, sc, sh]
        )
        try:
            live_handle.dispatch(studio_messages.LoadModelEvent(path=""))
            live_handle.sync()
            viewer_ep.send_to_sim(
                msg_mod.ApplyPresetEvent(preset="pick_place_vial_to_tote")
            )
            for _ in range(12):
                time.sleep(0.005)
                live_handle.sync()
            self.assertTrue(live_anthro.include_workbench)
            self.assertTrue(live_anthro.pelvis_weld_stand)
            self.assertTrue(live_anthro.dynamic_props)
            self.assertEqual(live_anthro.play_mode, "physics_vial_to_tote_qp")
            self.assertGreater(float(live_handle.data.time), 0.0)

            t_before_replay = float(live_handle.data.time)
            viewer_ep.send_to_sim(msg_mod.ReplayPickPlaceEvent())
            live_handle.sync()
            time.sleep(0.005)
            live_handle.sync()
            self.assertLess(float(live_handle.data.time), t_before_replay)

            # Pause, then switch preset with matching scene toggles -> unpauses and advances.
            viewer_ep.send_to_sim(
                studio_messages.StepControlSnapshot(
                    pause_state=studio_sim.PauseState.NORMAL_PAUSED, speed=100.0
                )
            )
            live_handle.sync()
            time.sleep(0.01)
            live_handle.sync()
            self.assertTrue(live_anthro._paused)
            viewer_ep.send_to_sim(
                msg_mod.ApplyPresetEvent(preset="pick_place_tabletop")
            )
            for _ in range(10):
                time.sleep(0.005)
                live_handle.sync()
            self.assertFalse(live_anthro._paused)
            self.assertEqual(live_anthro.play_mode, "physics_pick_place_qp")
            self.assertGreater(float(live_handle.data.time), 0.0)
        finally:
            live_handle.close()
            viewer_ep.close()

        # 8. Headless Dear ImGui render pass in physics_vial_to_tote_qp mode with
        #    preset grid, replay button, and live/peak slip rows.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        viewer_inst.on_state_snapshot(
            msg_mod.PlaybackStateSnapshot(
                play_mode="physics_vial_to_tote_qp",
                active_preset="pick_place_vial_to_tote",
                include_workbench=True,
                include_tote=True,
                include_prop=True,
                pelvis_weld_stand=True,
                dynamic_props=True,
                qp_wrist_error_mm=3.8,
                pick_place_phase="transport",
                pick_place_grasp_retained=True,
                pick_place_wrist_local_slip_mm=29.4,
                pick_place_peak_wrist_local_slip_mm=31.2,
                com_z=0.94,
                sim_time=7.5,
                muscle_preview_rows=lift_snap.muscle_preview_rows,
            )
        )
        self.assertEqual(
            viewer_inst.play_mode_idx,
            msg_mod.PLAY_MODES.index("physics_vial_to_tote_qp"),
        )
        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM15", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            imgui.NewFrame()
            viewer_inst.build_gui()
            imgui.EndFrame()
        finally:
            ui.close()

    def test_m16_studio_live_contact_and_reactive_grasp_telemetry(self) -> None:
        from rl import export_policy
        from tools.anthro import compose_anthro_scene

        imgui = studio_app_plugins.imgui
        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()

        # Defaults-preserving snapshot schema contract.
        default_snap = msg_mod.PlaybackStateSnapshot()
        self.assertIsNone(default_snap.pick_place_thumb_force_n)
        self.assertIsNone(default_snap.pick_place_index_force_n)
        self.assertIsNone(default_snap.pick_place_max_shear_ratio)
        self.assertIsNone(default_snap.pick_place_reactive_squeeze_boost_n)
        self.assertFalse(default_snap.pick_place_reactive_active)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        model = spec.compile()
        data = mujoco.MjData(model)

        plugin_inst = sim_mod.AnthroSimPlugin()
        plugin_inst.kinematic_step_sleep_s = 0.0
        dummy_handle = _DummyHandle(model, data)
        plugin_inst.handle = dummy_handle
        plugin_inst.on_apply_preset(
            msg_mod.ApplyPresetEvent(preset="pick_place_tabletop")
        )
        plugin_inst.on_post_model(studio_messages.PostModelEvent(model=model, data=data))

        # Step through hover, pre_grasp, pinch_close, and into lift (2500 substeps = 5.0 s).
        hover_frame: dict[str, object] | None = None
        pinch_frame: dict[str, object] | None = None
        pre_interval_frame: dict[str, object] | None = None
        early_lift_frame: dict[str, object] | None = None
        saw_reactive_active = False
        peak_thumb_seen = 0.0
        peak_index_seen = 0.0
        peak_boost_seen = 0.0
        for step_idx in range(2500):
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            mujoco.mj_step(model, data)
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
            snap = dummy_handle.sent_snapshots[-1]
            if snap.pick_place_thumb_force_n is not None:
                peak_thumb_seen = max(peak_thumb_seen, float(snap.pick_place_thumb_force_n))
            if snap.pick_place_index_force_n is not None:
                peak_index_seen = max(peak_index_seen, float(snap.pick_place_index_force_n))
            if snap.pick_place_reactive_squeeze_boost_n is not None:
                peak_boost_seen = max(
                    peak_boost_seen, float(snap.pick_place_reactive_squeeze_boost_n)
                )
            if snap.pick_place_reactive_active:
                saw_reactive_active = True
            if step_idx == 100:
                hover_frame = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                }
            elif step_idx == 2175:
                pinch_frame = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                    "boost": snap.pick_place_reactive_squeeze_boost_n,
                    "active": snap.pick_place_reactive_active,
                }
            elif step_idx == 2314:
                pre_interval_frame = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                    "boost": snap.pick_place_reactive_squeeze_boost_n,
                    "active": snap.pick_place_reactive_active,
                }
            elif step_idx == 2315:
                early_lift_frame = {
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "act": data.act.copy(),
                    "time": float(data.time),
                    "boost": snap.pick_place_reactive_squeeze_boost_n,
                    "active": snap.pick_place_reactive_active,
                }

        obs = plugin_inst._compute_obs_for_policy(model, data)
        self.assertEqual(obs.shape, (export_policy.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertGreater(peak_thumb_seen, 0.5)
        self.assertGreater(peak_index_seen, 1.0)
        self.assertTrue(saw_reactive_active)
        self.assertGreater(peak_boost_seen, 0.0)

        lift_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(lift_snap.pick_place_phase, "lift")
        self.assertIsNotNone(lift_snap.pick_place_thumb_force_n)
        self.assertIsNotNone(lift_snap.pick_place_index_force_n)
        self.assertIsNotNone(lift_snap.pick_place_max_shear_ratio)
        self.assertIsNotNone(lift_snap.pick_place_reactive_squeeze_boost_n)
        self.assertGreaterEqual(float(lift_snap.pick_place_max_shear_ratio), 0.0)

        # Paused backward SimHistory scrub within lift restores exact reactive
        # samples at both start (step 2315) and end (step 2314) of a control interval.
        assert early_lift_frame is not None
        assert pre_interval_frame is not None
        for idx_offset, frame_ref in ((-185, early_lift_frame), (-186, pre_interval_frame)):
            data.qpos[:] = frame_ref["qpos"]
            data.qvel[:] = frame_ref["qvel"]
            data.act[:] = frame_ref["act"]
            data.time = float(frame_ref["time"])
            mujoco.mj_forward(model, data)
            plugin_inst.on_sim_history_scrub(
                studio_sim_history.SimHistorySnapshot(index=idx_offset)
            )
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
            mid_scrub_snap = dummy_handle.sent_snapshots[-1]
            self.assertEqual(mid_scrub_snap.pick_place_phase, "lift")
            self.assertIsNotNone(mid_scrub_snap.pick_place_thumb_force_n)
            self.assertIsNotNone(mid_scrub_snap.pick_place_index_force_n)
            self.assertEqual(
                mid_scrub_snap.pick_place_reactive_squeeze_boost_n,
                frame_ref["boost"],
            )
            self.assertEqual(
                mid_scrub_snap.pick_place_reactive_active,
                frame_ref["active"],
            )

        # Backward scrub into late pinch_close (step 2175) and unpausing preserves
        # seated thumb opposition without collapsing thumb muscle activation.
        assert pinch_frame is not None
        data.qpos[:] = pinch_frame["qpos"]
        data.qvel[:] = pinch_frame["qvel"]
        data.act[:] = pinch_frame["act"]
        data.time = float(pinch_frame["time"])
        mujoco.mj_forward(model, data)
        plugin_inst.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-325))
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        plugin_inst.on_pause(
            studio_messages.RequestPauseEvent(pause_state=studio_sim.PauseState.UNPAUSED)
        )
        min_th_ctrl_resumed = 1.0
        for resume_i in range(250):
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            mujoco.mj_step(model, data)
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
            if resume_i < 50:
                min_th_ctrl_resumed = min(
                    min_th_ctrl_resumed,
                    float(np.mean(data.ctrl[plugin_inst._pp_stepper.th_musc_ids])),
                )
        self.assertGreater(min_th_ctrl_resumed, 0.45)

        # Backward scrub to hover while paused immediately zeros tactile contact
        # forces, clears reactive status, and resets stepper reactive boosts.
        assert hover_frame is not None
        data.qpos[:] = hover_frame["qpos"]
        data.qvel[:] = hover_frame["qvel"]
        data.act[:] = hover_frame["act"]
        data.time = float(hover_frame["time"])
        mujoco.mj_forward(model, data)
        plugin_inst.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-10))
        plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
        plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
        hover_scrub_snap = dummy_handle.sent_snapshots[-1]
        self.assertEqual(hover_scrub_snap.pick_place_phase, "hover")
        self.assertEqual(hover_scrub_snap.pick_place_thumb_force_n, 0.0)
        self.assertEqual(hover_scrub_snap.pick_place_index_force_n, 0.0)
        self.assertEqual(hover_scrub_snap.pick_place_max_shear_ratio, 0.0)
        self.assertEqual(hover_scrub_snap.pick_place_reactive_squeeze_boost_n, 0.0)
        self.assertFalse(hover_scrub_snap.pick_place_reactive_active)
        self.assertEqual(plugin_inst._pp_stepper._epl_boost, 0.0)
        self.assertEqual(plugin_inst._pp_stepper._sq_th_boost, 0.0)
        self.assertEqual(plugin_inst._pp_stepper._sq_ix_boost, 0.0)

        # ReplayPickPlaceEvent resets contact and reactive telemetry cleanly.
        plugin_inst.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
        self.assertEqual(float(data.time), 0.0)
        self.assertIsNone(plugin_inst._pp_thumb_force_n)
        self.assertFalse(plugin_inst._pp_reactive_active)

        # Vial-into-tote preset also emits live tactile contact and reactive telemetry.
        plugin_inst.on_apply_preset(
            msg_mod.ApplyPresetEvent(preset="pick_place_vial_to_tote")
        )
        v2t_peak_thumb = 0.0
        v2t_peak_index = 0.0
        v2t_saw_active = False
        for _ in range(2400):
            plugin_inst.on_pre_step(studio_messages.PreStepEvent(model=model, data=data))
            plugin_inst.on_step(studio_messages.StepEvent(model=model, data=data))
            mujoco.mj_step(model, data)
            plugin_inst.on_post_step(studio_messages.PostStepEvent(model=model, data=data))
            v2t_snap = dummy_handle.sent_snapshots[-1]
            if v2t_snap.pick_place_thumb_force_n is not None:
                v2t_peak_thumb = max(v2t_peak_thumb, float(v2t_snap.pick_place_thumb_force_n))
            if v2t_snap.pick_place_index_force_n is not None:
                v2t_peak_index = max(v2t_peak_index, float(v2t_snap.pick_place_index_force_n))
            if v2t_snap.pick_place_reactive_active:
                v2t_saw_active = True
        self.assertEqual(dummy_handle.sent_snapshots[-1].play_mode, "physics_vial_to_tote_qp")
        self.assertGreater(v2t_peak_thumb, 0.5)
        self.assertGreater(v2t_peak_index, 1.0)
        self.assertTrue(v2t_saw_active)

        # Bare scene without workbench/tote/prop steps safely without KeyError.
        bare_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=True,
        )
        bare_m = bare_spec.compile()
        bare_d = mujoco.MjData(bare_m)
        bare_plugin = sim_mod.AnthroSimPlugin()
        bare_plugin.include_workbench = False
        bare_plugin.include_tote = False
        bare_plugin.include_prop = False
        bare_plugin.pelvis_weld_stand = True
        bare_plugin.handle = _DummyHandle(bare_m, bare_d)
        bare_plugin.on_post_model(
            studio_messages.PostModelEvent(model=bare_m, data=bare_d)
        )
        bare_plugin.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_pick_place_qp")
        )
        for _ in range(10):
            bare_plugin.on_pre_step(
                studio_messages.PreStepEvent(model=bare_m, data=bare_d)
            )
            mujoco.mj_step(bare_m, bare_d)
            bare_plugin.on_post_step(
                studio_messages.PostStepEvent(model=bare_m, data=bare_d)
            )
        bare_snap = bare_plugin.handle.sent_snapshots[-1]
        self.assertEqual(bare_snap.pick_place_thumb_force_n, 0.0)
        self.assertEqual(bare_snap.pick_place_index_force_n, 0.0)
        self.assertFalse(bare_snap.pick_place_reactive_active)

        # Headless Dear ImGui render pass renders new contact & reactive rows in
        # both active and standby states.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM16", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            for snap_case in (
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_pick_place_qp",
                    active_preset="pick_place_tabletop",
                    include_workbench=True,
                    include_tote=True,
                    include_prop=True,
                    pelvis_weld_stand=True,
                    dynamic_props=True,
                    qp_wrist_error_mm=4.1,
                    pick_place_phase="lift",
                    pick_place_grasp_retained=True,
                    pick_place_wrist_local_slip_mm=14.2,
                    pick_place_peak_wrist_local_slip_mm=18.5,
                    pick_place_thumb_force_n=2.65,
                    pick_place_index_force_n=12.40,
                    pick_place_max_shear_ratio=0.312,
                    pick_place_reactive_squeeze_boost_n=3.45,
                    pick_place_reactive_active=True,
                    com_z=0.94,
                    sim_time=5.0,
                    muscle_preview_rows=lift_snap.muscle_preview_rows,
                ),
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_pick_place_qp",
                    active_preset="pick_place_tabletop",
                    include_workbench=True,
                    include_tote=True,
                    include_prop=True,
                    pelvis_weld_stand=True,
                    dynamic_props=True,
                    qp_wrist_error_mm=3.8,
                    pick_place_phase="pinch_close",
                    pick_place_grasp_retained=True,
                    pick_place_thumb_force_n=2.10,
                    pick_place_index_force_n=14.50,
                    pick_place_max_shear_ratio=0.220,
                    pick_place_reactive_squeeze_boost_n=0.0,
                    pick_place_reactive_active=True,
                    com_z=0.94,
                    sim_time=4.35,
                    muscle_preview_rows=lift_snap.muscle_preview_rows,
                ),
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_vial_to_tote_qp",
                    active_preset="pick_place_vial_to_tote",
                    include_workbench=True,
                    include_tote=True,
                    include_prop=True,
                    pelvis_weld_stand=True,
                    dynamic_props=True,
                    qp_wrist_error_mm=3.2,
                    pick_place_phase="hover",
                    pick_place_grasp_retained=False,
                    pick_place_thumb_force_n=0.0,
                    pick_place_index_force_n=0.0,
                    pick_place_max_shear_ratio=0.0,
                    pick_place_reactive_squeeze_boost_n=0.0,
                    pick_place_reactive_active=False,
                    com_z=0.94,
                    sim_time=0.5,
                    muscle_preview_rows=lift_snap.muscle_preview_rows,
                ),
            ):
                viewer_inst.on_state_snapshot(snap_case)
                imgui.NewFrame()
                viewer_inst.build_gui()
                imgui.EndFrame()
                if snap_case.play_mode == "physics_stand_balance_qp":
                    self.assertTrue(viewer_inst._trace_pelvis_tilt)
        finally:
            ui.close()

    def test_m17_studio_bimanual_tote_and_unwelded_balance_presets(self) -> None:
        from rl import export_policy
        from tools.anthro import compose_anthro_scene

        imgui = studio_app_plugins.imgui
        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()

        # 1. Preset / play-mode tables and backward-compatible snapshot defaults.
        self.assertEqual(
            msg_mod.WORKBENCH_PRESETS[:6],
            (
                "kinematic_stand",
                "workbench_reach_qp",
                "pick_place_tabletop",
                "pick_place_vial_to_tote",
                "bimanual_tote_lift",
                "unwelded_stand_balance",
            ),
        )
        self.assertIn("physics_bimanual_tote_qp", msg_mod.PLAY_MODES)
        self.assertIn("physics_stand_balance_qp", msg_mod.PLAY_MODES)

        default_snap = msg_mod.PlaybackStateSnapshot()
        self.assertEqual(default_snap.bimanual_phase, "")
        self.assertFalse(default_snap.bimanual_grasp_retained)
        self.assertIsNone(default_snap.bimanual_right_force_n)
        self.assertIsNone(default_snap.bimanual_left_force_n)
        self.assertIsNone(default_snap.bimanual_tote_lift_mm)
        self.assertIsNone(default_snap.bimanual_tote_shift_mm)
        self.assertEqual(default_snap.pelvis_tilt_deg, 0.0)
        self.assertTrue(default_snap.balance_upright)
        self.assertFalse(default_snap.balance_bilateral_support)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.sent_snapshots: list[object] = []
                self.reloaded = 0
                self.model = m
                self.data = d

            def send_to_viewer(self, msg: object) -> None:
                self.sent_snapshots.append(msg)

            def reload(self) -> None:
                self.reloaded += 1

        # 2. Bimanual Tote Lift preset: single reload, live bilateral forces &
        #    lift telemetry, paused SimHistory backward scrub, ReplayPickPlace,
        #    OBS_DIM=1515 invariance, and bare-scene safety.
        bm_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=False,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        bm_m = bm_spec.compile()
        bm_d = mujoco.MjData(bm_m)

        bm_plugin = sim_mod.AnthroSimPlugin()
        bm_plugin.kinematic_step_sleep_s = 0.0
        bm_handle = _DummyHandle(bm_m, bm_d)
        bm_plugin.handle = bm_handle
        bm_plugin.on_apply_preset(msg_mod.ApplyPresetEvent(preset="bimanual_tote_lift"))
        self.assertEqual(bm_handle.reloaded, 1)
        self.assertTrue(bm_plugin.include_workbench)
        self.assertTrue(bm_plugin.include_tote)
        self.assertFalse(bm_plugin.include_prop)
        self.assertTrue(bm_plugin.pelvis_weld_stand)
        self.assertTrue(bm_plugin.dynamic_props)
        self.assertEqual(bm_plugin.play_mode, "physics_bimanual_tote_qp")
        bm_plugin.on_post_model(studio_messages.PostModelEvent(model=bm_m, data=bm_d))

        # Step through approach (700) + pre_grasp (400) + grasp_close (550) + lift (700) = 2350 substeps
        # while recording real MuJoCo Studio SimHistory frames.
        bm_hist = studio_sim.SimHistory()
        bm_ux_state = studio_ux.UxState()
        studio_ux.reset_history(bm_hist, bm_ux_state, bm_m, bm_d)
        peak_bm_r = 0.0
        peak_bm_l = 0.0
        saw_bm_grasp = False
        for _ in range(2350):
            bm_plugin.on_pre_step(studio_messages.PreStepEvent(model=bm_m, data=bm_d))
            bm_plugin.on_step(studio_messages.StepEvent(model=bm_m, data=bm_d))
            mujoco.mj_step(bm_m, bm_d)
            bm_plugin.on_post_step(studio_messages.PostStepEvent(model=bm_m, data=bm_d))
            studio_ux.record_history(bm_hist, bm_ux_state, bm_m, bm_d)
            snap = bm_handle.sent_snapshots[-1]
            if snap.bimanual_right_force_n is not None:
                peak_bm_r = max(peak_bm_r, float(snap.bimanual_right_force_n))
            if snap.bimanual_left_force_n is not None:
                peak_bm_l = max(peak_bm_l, float(snap.bimanual_left_force_n))
            if snap.bimanual_grasp_retained:
                saw_bm_grasp = True

        bm_obs = bm_plugin._compute_obs_for_policy(bm_m, bm_d)
        self.assertEqual(bm_obs.shape, (export_policy.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(bm_obs)))
        bm_lift_snap = bm_handle.sent_snapshots[-1]
        self.assertEqual(bm_lift_snap.active_preset, "bimanual_tote_lift")
        self.assertEqual(bm_lift_snap.bimanual_phase, "lift")
        self.assertTrue(saw_bm_grasp)
        self.assertGreater(peak_bm_r, 5.0)
        self.assertGreater(peak_bm_l, 5.0)
        self.assertIsNotNone(bm_lift_snap.bimanual_tote_lift_mm)
        self.assertGreaterEqual(float(bm_lift_snap.bimanual_tote_lift_mm), 40.0)
        self.assertIsNotNone(bm_lift_snap.bimanual_tote_shift_mm)

        # Paused backward SimHistory scrub to an UNALIGNED mid-interval frame
        # restores bimanual_phase AND resumes cleanly back through lift without
        # losing grasp or phase-shifting the control grid.
        scrub_back = 1249  # t = 2.202s (mid-interval in grasp_close)
        studio_ux.load_history_frame(bm_hist, bm_m, bm_d, -scrub_back)
        bm_plugin.on_sim_history_scrub(
            studio_sim_history.SimHistorySnapshot(index=-scrub_back)
        )
        bm_plugin.on_pre_step(studio_messages.PreStepEvent(model=bm_m, data=bm_d))
        bm_plugin.on_post_step(studio_messages.PostStepEvent(model=bm_m, data=bm_d))
        bm_scrub_snap = bm_handle.sent_snapshots[-1]
        self.assertEqual(bm_scrub_snap.bimanual_phase, "grasp_close")

        bm_plugin.on_pause(
            studio_messages.RequestPauseEvent(
                pause_state=studio_sim.PauseState.UNPAUSED
            )
        )
        for _ in range(scrub_back):
            bm_plugin.on_pre_step(studio_messages.PreStepEvent(model=bm_m, data=bm_d))
            bm_plugin.on_step(studio_messages.StepEvent(model=bm_m, data=bm_d))
            mujoco.mj_step(bm_m, bm_d)
            bm_plugin.on_post_step(studio_messages.PostStepEvent(model=bm_m, data=bm_d))
        bm_resumed_snap = bm_handle.sent_snapshots[-1]
        self.assertEqual(bm_resumed_snap.bimanual_phase, "lift")
        self.assertTrue(bm_resumed_snap.bimanual_grasp_retained)
        self.assertIsNotNone(bm_resumed_snap.bimanual_tote_lift_mm)
        self.assertGreaterEqual(float(bm_resumed_snap.bimanual_tote_lift_mm), 40.0)

        # Scrubbing earlier than _bm_start_time resets stale qp_wrist_error_mm to 0.0.
        bm_plugin._bm_start_time = 1.0
        bm_d.time = 0.2
        bm_plugin.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-10))
        bm_plugin.on_pre_step(studio_messages.PreStepEvent(model=bm_m, data=bm_d))
        bm_plugin.on_post_step(studio_messages.PostStepEvent(model=bm_m, data=bm_d))
        bm_early_snap = bm_handle.sent_snapshots[-1]
        self.assertEqual(bm_early_snap.bimanual_phase, "")
        self.assertEqual(bm_early_snap.qp_wrist_error_mm, 0.0)

        # ReplayPickPlaceEvent replays bimanual mode cleanly from t = 0 without extra reload.
        reloads_before = bm_handle.reloaded
        bm_plugin.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
        self.assertEqual(bm_handle.reloaded, reloads_before)
        self.assertEqual(float(bm_d.time), 0.0)
        self.assertEqual(bm_plugin.play_mode, "physics_bimanual_tote_qp")

        # Bare scene without workbench/tote steps safely in bimanual mode without KeyError.
        bare_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=True,
        )
        bare_m = bare_spec.compile()
        bare_d = mujoco.MjData(bare_m)
        bare_plugin = sim_mod.AnthroSimPlugin()
        bare_plugin.include_workbench = False
        bare_plugin.include_tote = False
        bare_plugin.include_prop = False
        bare_plugin.pelvis_weld_stand = True
        bare_plugin.handle = _DummyHandle(bare_m, bare_d)
        bare_plugin.on_post_model(studio_messages.PostModelEvent(model=bare_m, data=bare_d))
        bare_plugin.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_bimanual_tote_qp")
        )
        for _ in range(10):
            bare_plugin.on_pre_step(studio_messages.PreStepEvent(model=bare_m, data=bare_d))
            mujoco.mj_step(bare_m, bare_d)
            bare_plugin.on_post_step(studio_messages.PostStepEvent(model=bare_m, data=bare_d))
        bare_bm_snap = bare_plugin.handle.sent_snapshots[-1]
        self.assertEqual(bare_bm_snap.bimanual_phase, "approach")
        self.assertIsNone(bare_bm_snap.bimanual_tote_lift_mm)
        self.assertFalse(bare_bm_snap.bimanual_grasp_retained)

        # 3. Unwelded Stand Balance preset: zero pelvis_weld_stand equality,
        #    stable floating-base 416-muscle standing telemetry, OBS_DIM=1515.
        bal_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=False,
        )
        bal_m = bal_spec.compile()
        bal_d = mujoco.MjData(bal_m)
        self.assertFalse(
            any(
                (mujoco.mj_id2name(bal_m, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or "")
                == "pelvis_weld_stand"
                for i in range(int(bal_m.neq))
            )
        )
        bal_plugin = sim_mod.AnthroSimPlugin()
        bal_plugin.kinematic_step_sleep_s = 0.0
        bal_handle = _DummyHandle(bal_m, bal_d)
        bal_plugin.handle = bal_handle
        bal_plugin.on_apply_preset(
            msg_mod.ApplyPresetEvent(preset="unwelded_stand_balance")
        )
        self.assertFalse(bal_plugin.pelvis_weld_stand)
        self.assertFalse(bal_plugin.include_workbench)
        self.assertFalse(bal_plugin.include_tote)
        self.assertEqual(bal_plugin.play_mode, "physics_stand_balance_qp")
        bal_plugin.on_post_model(studio_messages.PostModelEvent(model=bal_m, data=bal_d))

        bal_hist = studio_sim.SimHistory()
        bal_ux_state = studio_ux.UxState()
        studio_ux.reset_history(bal_hist, bal_ux_state, bal_m, bal_d)
        for _ in range(500):
            bal_plugin.on_pre_step(studio_messages.PreStepEvent(model=bal_m, data=bal_d))
            bal_plugin.on_step(studio_messages.StepEvent(model=bal_m, data=bal_d))
            mujoco.mj_step(bal_m, bal_d)
            bal_plugin.on_post_step(studio_messages.PostStepEvent(model=bal_m, data=bal_d))
            studio_ux.record_history(bal_hist, bal_ux_state, bal_m, bal_d)

        bal_obs = bal_plugin._compute_obs_for_policy(bal_m, bal_d)
        self.assertEqual(bal_obs.shape, (export_policy.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(bal_obs)))
        bal_snap = bal_handle.sent_snapshots[-1]
        self.assertEqual(bal_snap.active_preset, "unwelded_stand_balance")
        self.assertEqual(bal_snap.play_mode, "physics_stand_balance_qp")
        self.assertGreaterEqual(bal_snap.com_z, 0.78)
        self.assertLessEqual(bal_snap.pelvis_tilt_deg, 15.0)
        self.assertTrue(bal_snap.balance_upright)
        self.assertTrue(bal_snap.balance_bilateral_support)

        # Unaligned SimHistory scrub + resume in unwelded balance stays upright.
        studio_ux.load_history_frame(bal_hist, bal_m, bal_d, -251)
        bal_plugin.on_sim_history_scrub(studio_sim_history.SimHistorySnapshot(index=-251))
        bal_plugin.on_pre_step(studio_messages.PreStepEvent(model=bal_m, data=bal_d))
        bal_plugin.on_post_step(studio_messages.PostStepEvent(model=bal_m, data=bal_d))
        bal_plugin.on_pause(
            studio_messages.RequestPauseEvent(
                pause_state=studio_sim.PauseState.UNPAUSED
            )
        )
        for _ in range(251):
            bal_plugin.on_pre_step(studio_messages.PreStepEvent(model=bal_m, data=bal_d))
            bal_plugin.on_step(studio_messages.StepEvent(model=bal_m, data=bal_d))
            mujoco.mj_step(bal_m, bal_d)
            bal_plugin.on_post_step(studio_messages.PostStepEvent(model=bal_m, data=bal_d))
        bal_resumed_snap = bal_handle.sent_snapshots[-1]
        self.assertGreaterEqual(bal_resumed_snap.com_z, 0.78)
        self.assertLessEqual(bal_resumed_snap.pelvis_tilt_deg, 15.0)
        self.assertTrue(bal_resumed_snap.balance_upright)

        bal_reloads_before = bal_handle.reloaded
        bal_plugin.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
        self.assertEqual(bal_handle.reloaded, bal_reloads_before)
        self.assertEqual(float(bal_d.time), 0.0)
        self.assertEqual(bal_plugin.play_mode, "physics_stand_balance_qp")

        # 4. Headless Dear ImGui render pass renders both M17 preset buttons and
        #    telemetry rows cleanly.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM17", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            for snap_case in (
                bm_lift_snap,
                bal_snap,
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_bimanual_tote_qp",
                    active_preset="bimanual_tote_lift",
                    include_workbench=True,
                    include_tote=True,
                    include_prop=False,
                    pelvis_weld_stand=True,
                    dynamic_props=True,
                    bimanual_phase="shift",
                    bimanual_grasp_retained=True,
                    bimanual_right_force_n=45.0,
                    bimanual_left_force_n=48.5,
                    bimanual_tote_lift_mm=34.2,
                    bimanual_tote_shift_mm=57.4,
                    com_z=0.94,
                    sim_time=5.5,
                    muscle_preview_rows=bm_lift_snap.muscle_preview_rows,
                ),
            ):
                viewer_inst.on_state_snapshot(snap_case)
                imgui.NewFrame()
                viewer_inst.build_gui()
                imgui.EndFrame()
                if snap_case.play_mode == "physics_stand_balance_qp":
                    self.assertTrue(viewer_inst._trace_pelvis_tilt)
        finally:
            ui.close()

    def test_m18_studio_tactile_centering_unwelded_presets_and_sim_history(self) -> None:
        from rl import export_policy

        imgui = studio_app_plugins.imgui
        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()

        for preset in (
            "tactile_bimanual_tote",
            "unwelded_pick_place",
            "unwelded_vial_to_tote",
            "unwelded_bimanual_tote",
        ):
            self.assertIn(preset, msg_mod.WORKBENCH_PRESETS)
            self.assertIn(preset, msg_mod.WORKBENCH_PRESET_SPECS)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.model = m
                self.data = d
                self.sent_snapshots: list[object] = []
                self.reloaded = 0

            def send_to_viewer(self, snap: object) -> None:
                self.sent_snapshots.append(snap)

            def reload(self) -> None:
                self.reloaded += 1

            def set_model(self, spec: object, watch: object = None) -> None:
                del spec, watch

        # 1. Real SimHistory backward/forward/mid-interval scrub & exact resume across M18 presets.
        def _snapshot_dict(snap: object) -> dict[str, object]:
            return {
                "sim_time": getattr(snap, "sim_time", None),
                "pick_place_phase": getattr(snap, "pick_place_phase", None),
                "bimanual_phase": getattr(snap, "bimanual_phase", None),
                "bimanual_tactile_xc_mm": getattr(snap, "bimanual_tactile_xc_mm", None),
                "bimanual_tactile_yc_mm": getattr(snap, "bimanual_tactile_yc_mm", None),
                "bimanual_tactile_dw_r_mm": getattr(snap, "bimanual_tactile_dw_r_mm", None),
                "bimanual_tactile_dw_l_mm": getattr(snap, "bimanual_tactile_dw_l_mm", None),
                "bimanual_tactile_dz_sag_mm": getattr(snap, "bimanual_tactile_dz_sag_mm", None),
                "bimanual_tactile_dz_diff_mm": getattr(snap, "bimanual_tactile_dz_diff_mm", None),
                "bimanual_right_tip_load_n": getattr(snap, "bimanual_right_tip_load_n", None),
                "bimanual_left_tip_load_n": getattr(snap, "bimanual_left_tip_load_n", None),
                "bimanual_both_seated": getattr(snap, "bimanual_both_seated", None),
                "pick_place_reactive_boost_n": getattr(snap, "pick_place_reactive_boost_n", None),
                "pick_place_reactive_active": getattr(snap, "pick_place_reactive_active", None),
                "unwelded_bilateral_support": getattr(snap, "unwelded_bilateral_support", None),
            }

        snap_bm = None
        unpause_ev = studio_messages.StepControlSnapshot(
            pause_state=studio_sim.PauseState.UNPAUSED, speed=100.0
        )
        for preset in (
            "tactile_bimanual_tote",
            "unwelded_pick_place",
            "unwelded_vial_to_tote",
            "unwelded_bimanual_tote",
        ):
            plugin_s = sim_mod.AnthroSimPlugin()
            handle_s = _DummyHandle(None, None)
            plugin_s.handle = handle_s
            plugin_s.on_apply_preset(msg_mod.ApplyPresetEvent(preset=preset))
            plugin_s.on_step_control(unpause_ev)
            if preset == "tactile_bimanual_tote":
                self.assertTrue(plugin_s.include_workbench)
                self.assertTrue(plugin_s.include_tote)
                self.assertFalse(plugin_s.include_prop)
                self.assertTrue(plugin_s.pelvis_weld_stand)
                self.assertTrue(plugin_s.dynamic_props)
                self.assertEqual(plugin_s.play_mode, "physics_tactile_bimanual_tote_qp")
            m_s = plugin_s._build_spec().compile()
            d_s = mujoco.MjData(m_s)
            mujoco.mj_resetDataKeyframe(m_s, d_s, 0)
            mujoco.mj_forward(m_s, d_s)
            self.assertEqual(
                plugin_s._compute_obs_for_policy(m_s, d_s).shape,
                (export_policy.OBS_DIM,),
            )
            handle_s.model = m_s
            handle_s.data = d_s
            plugin_s.on_post_model(studio_messages.PostModelEvent(model=m_s, data=d_s))
            hist = studio_sim.SimHistory()
            uxs = studio_ux.UxState()
            studio_ux.reset_history(hist, uxs, m_s, d_s)

            sub_snaps: list[dict[str, object]] = []
            ctrl_qpos: list[object] = []
            n_ctrl = 250
            for _c in range(n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
                    studio_ux.record_history(hist, uxs, m_s, d_s)
                    sub_snaps.append(_snapshot_dict(handle_s.sent_snapshots[-1]))
                ctrl_qpos.append(d_s.qpos.copy())

            if preset == "tactile_bimanual_tote":
                snap_bm = handle_s.sent_snapshots[-1]
                self.assertEqual(snap_bm.play_mode, "physics_tactile_bimanual_tote_qp")
                self.assertIsNotNone(snap_bm.bimanual_tactile_xc_mm)
                self.assertIsNotNone(snap_bm.bimanual_tactile_dw_r_mm)
                self.assertIsNotNone(snap_bm.bimanual_right_tip_load_n)

            head_idx = len(sub_snaps) - 1

            def _scrub_to(abs_sub: int) -> dict[str, object]:
                rel_idx = abs_sub - head_idx
                studio_ux.load_history_frame(hist, m_s, d_s, rel_idx)
                plugin_s.on_sim_history_scrub(
                    studio_sim_history.SimHistorySnapshot(
                        size=hist.size(),
                        head_time=uxs.sim_head_time,
                        tail_time=0.0,
                        index=rel_idx,
                    )
                )
                plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
                return _snapshot_dict(handle_s.sent_snapshots[-1])

            sub_bwd = 220 * 5 + 4
            sub_fwd = 240 * 5 + 4
            sub_mid = 220 * 5 + 2
            self.assertEqual(_scrub_to(sub_bwd), sub_snaps[sub_bwd])
            self.assertEqual(_scrub_to(sub_fwd), sub_snaps[sub_fwd])
            self.assertEqual(_scrub_to(sub_mid), sub_snaps[sub_mid])

            _scrub_to(sub_bwd)
            plugin_s.on_step_control(unpause_ev)
            for _c in range(221, n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            self.assertLessEqual(float(np.max(np.abs(d_s.qpos - ctrl_qpos[-1]))), 1e-12)

            _scrub_to(sub_mid)
            plugin_s.on_step_control(unpause_ev)
            for _s in (3, 4):
                plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                mujoco.mj_step(m_s, d_s)
                plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            for _c in range(221, n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            self.assertLessEqual(float(np.max(np.abs(d_s.qpos - ctrl_qpos[-1]))), 1e-12)
        assert snap_bm is not None

        # 2. Unwelded Pick & Place and Unwelded Vial-to-Tote presets + live balance/grip telemetry.
        for preset, mode, exp_prop in (
            ("unwelded_pick_place", "physics_unwelded_pick_place_qp", True),
            ("unwelded_vial_to_tote", "physics_unwelded_vial_to_tote_qp", True),
            ("unwelded_bimanual_tote", "physics_unwelded_bimanual_tote_qp", False),
        ):
            p = sim_mod.AnthroSimPlugin()
            h = _DummyHandle(None, None)
            p.handle = h
            p.on_apply_preset(msg_mod.ApplyPresetEvent(preset=preset))
            self.assertFalse(p.pelvis_weld_stand)
            self.assertTrue(p.dynamic_props)
            self.assertEqual(p.include_prop, exp_prop)
            self.assertEqual(p.play_mode, mode)
            m = p._build_spec().compile()
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            eq_names = [
                mujoco.mj_id2name(m, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or ""
                for i in range(m.neq)
            ]
            self.assertFalse(any("pelvis" in nm for nm in eq_names))
            self.assertEqual(p._compute_obs_for_policy(m, d).shape, (export_policy.OBS_DIM,))
            h.model = m
            h.data = d
            p.on_post_model(studio_messages.PostModelEvent(model=m, data=d))
            for _ in range(15):
                p.on_pre_step(studio_messages.PreStepEvent(model=m, data=d))
                mujoco.mj_step(m, d)
                p.on_post_step(studio_messages.PostStepEvent(model=m, data=d))
            snap = h.sent_snapshots[-1]
            self.assertEqual(snap.play_mode, mode)
            self.assertFalse(snap.pelvis_weld_stand)
            self.assertTrue(snap.balance_upright)
            self.assertTrue(snap.balance_bilateral_support)
            self.assertGreater(float(snap.r_foot_force_n) + float(snap.l_foot_force_n), 50.0)
            p.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
            self.assertEqual(h.reloaded, 1)

        # 3. Real ViewerHandle + StepControl + SimHistory integration for unwelded preset switching.
        viewer_ep, sim_ep = studio_launch_thread.make_thread_endpoints()
        sc = studio_step_control.StepControl()
        sh = studio_sim_history.SimHistory()
        live_anthro = sim_mod.AnthroSimPlugin()
        live_anthro.kinematic_step_sleep_s = 0.0
        live_handle = studio_viewer_handle.ViewerHandle(
            sim_ep, sim_plugins=[live_anthro, sc, sh]
        )
        try:
            live_handle.dispatch(studio_messages.LoadModelEvent(path=""))
            live_handle.sync()
            viewer_ep.send_to_sim(msg_mod.ApplyPresetEvent(preset="unwelded_pick_place"))
            for _ in range(10):
                time.sleep(0.005)
                live_handle.sync()
            self.assertFalse(live_anthro.pelvis_weld_stand)
            self.assertEqual(live_anthro.play_mode, "physics_unwelded_pick_place_qp")
            self.assertGreater(float(live_handle.data.time), 0.0)
        finally:
            live_handle.close()
            viewer_ep.close()

        # 4. Headless Dear ImGui render pass across all 4 M18 play modes & tactile telemetry rows.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM18", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            for mode in (
                "physics_tactile_bimanual_tote_qp",
                "physics_unwelded_pick_place_qp",
                "physics_unwelded_vial_to_tote_qp",
                "physics_unwelded_bimanual_tote_qp",
            ):
                viewer_inst.on_state_snapshot(
                    msg_mod.PlaybackStateSnapshot(
                        play_mode=mode,
                        include_workbench=True,
                        include_tote=True,
                        include_prop=("vial" in mode or "pick_place" in mode),
                        pelvis_weld_stand=("tactile" in mode),
                        dynamic_props=True,
                        com_z=0.90,
                        r_foot_force_n=420.0,
                        l_foot_force_n=410.0,
                        pelvis_tilt_deg=6.4,
                        balance_upright=True,
                        balance_bilateral_support=True,
                        bimanual_phase="lift",
                        bimanual_grasp_retained=True,
                        bimanual_both_seated=True,
                        bimanual_right_force_n=38.0,
                        bimanual_left_force_n=39.0,
                        bimanual_right_tip_load_n=12.4,
                        bimanual_left_tip_load_n=11.9,
                        bimanual_tactile_xc_mm=0.8,
                        bimanual_tactile_yc_mm=-0.4,
                        bimanual_tactile_dw_r_mm=1.2,
                        bimanual_tactile_dw_l_mm=-1.1,
                        bimanual_tactile_dz_sag_mm=-2.4,
                        bimanual_tactile_dz_diff_mm=0.3,
                        bimanual_tote_lift_mm=85.0,
                        bimanual_tote_shift_mm=18.0,
                        pick_place_phase="hold",
                        pick_place_grasp_retained=True,
                        sim_time=3.2,
                        muscle_preview_rows=snap_bm.muscle_preview_rows,
                    )
                )
                imgui.NewFrame()
                viewer_inst.build_gui()
                imgui.EndFrame()
                if "unwelded" in mode:
                    self.assertTrue(viewer_inst._trace_pelvis_tilt)
        finally:
            ui.close()

    def test_m19_studio_chained_workflow_bipedal_step_and_sim_history(self) -> None:
        from rl import export_policy

        imgui = studio_app_plugins.imgui
        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()

        for preset in ("unwelded_chained_workflow", "unwelded_bipedal_step"):
            self.assertIn(preset, msg_mod.WORKBENCH_PRESETS)
            self.assertIn(preset, msg_mod.WORKBENCH_PRESET_SPECS)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.model = m
                self.data = d
                self.sent_snapshots: list[object] = []
                self.reloaded = 0

            def send_to_viewer(self, snap: object) -> None:
                self.sent_snapshots.append(snap)

            def reload(self) -> None:
                self.reloaded += 1

            def set_model(self, spec: object, watch: object = None) -> None:
                del spec, watch

        def _m19_snapshot_dict(snap: object) -> dict[str, object]:
            return {
                "sim_time": getattr(snap, "sim_time", None),
                "active_preset": getattr(snap, "active_preset", None),
                "chained_stage": getattr(snap, "chained_stage", None),
                "chained_phase": getattr(snap, "chained_phase", None),
                "chained_vial_inside_cavity": getattr(snap, "chained_vial_inside_cavity", None),
                "chained_vial_upright_cos": getattr(snap, "chained_vial_upright_cos", None),
                "chained_tote_upright_cos": getattr(snap, "chained_tote_upright_cos", None),
                "chained_tote_airborne": getattr(snap, "chained_tote_airborne", None),
                "chained_tote_lift_mm": getattr(snap, "chained_tote_lift_mm", None),
                "chained_tote_shift_mm": getattr(snap, "chained_tote_shift_mm", None),
                "chained_grasp_retained": getattr(snap, "chained_grasp_retained", None),
                "chained_thumb_force_n": getattr(snap, "chained_thumb_force_n", None),
                "chained_index_force_n": getattr(snap, "chained_index_force_n", None),
                "chained_right_hand_force_n": getattr(
                    snap, "chained_right_hand_force_n", None
                ),
                "chained_left_hand_force_n": getattr(
                    snap, "chained_left_hand_force_n", None
                ),
                "chained_right_tip_load_n": getattr(
                    snap, "chained_right_tip_load_n", None
                ),
                "chained_left_tip_load_n": getattr(snap, "chained_left_tip_load_n", None),
                "step_phase": getattr(snap, "step_phase", None),
                "step_index": getattr(snap, "step_index", None),
                "step_completed_steps": getattr(snap, "step_completed_steps", None),
                "step_support_leg": getattr(snap, "step_support_leg", None),
                "step_swing_leg": getattr(snap, "step_swing_leg", None),
                "step_r_foot_clearance_mm": getattr(snap, "step_r_foot_clearance_mm", None),
                "step_l_foot_clearance_mm": getattr(snap, "step_l_foot_clearance_mm", None),
                "step_swing_foot_clearance_mm": getattr(
                    snap, "step_swing_foot_clearance_mm", None
                ),
                "step_forward_progress_m": getattr(snap, "step_forward_progress_m", None),
                "step_com_forward_progress_m": getattr(
                    snap, "step_com_forward_progress_m", None
                ),
            }

        unpause_ev = studio_messages.StepControlSnapshot(
            pause_state=studio_sim.PauseState.UNPAUSED, speed=100.0
        )
        saved_snaps: dict[str, object] = {}

        # 1. Preset switching, OBS_DIM=1515, zero pelvis weld, exact t=0 parity
        #    with standalone harnesses (preserving calibrated a_f_bg), and real
        #    SimHistory backward/forward/mid-interval/t=0 scrub + <= 1e-12 qpos parity.
        from tools.anthro import (
            bipedal_step_qp as bsq,
            unwelded_manipulation_qp as uq,
            workbench_reach_qp as wqp,
        )

        for preset, mode, n_ctrl in (
            ("unwelded_chained_workflow", "physics_unwelded_chained_workflow_qp", 60),
            ("unwelded_bipedal_step", "physics_unwelded_bipedal_step_qp", 200),
        ):
            plugin_s = sim_mod.AnthroSimPlugin()
            handle_s = _DummyHandle(None, None)
            plugin_s.handle = handle_s
            plugin_s.on_apply_preset(msg_mod.ApplyPresetEvent(preset=preset))
            plugin_s.on_step_control(unpause_ev)
            self.assertFalse(plugin_s.pelvis_weld_stand)
            self.assertEqual(plugin_s.play_mode, mode)
            if preset == "unwelded_chained_workflow":
                self.assertEqual(plugin_s.tote_pos, (-0.025, -0.480, 0.800))
            else:
                self.assertIsNone(plugin_s.tote_pos)

            m_s = plugin_s._build_spec().compile()
            d_s = mujoco.MjData(m_s)
            mujoco.mj_resetDataKeyframe(m_s, d_s, 0)
            mujoco.mj_forward(m_s, d_s)
            eq_names = [
                mujoco.mj_id2name(m_s, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or ""
                for i in range(m_s.neq)
            ]
            self.assertFalse(any("pelvis" in nm for nm in eq_names))
            self.assertEqual(
                plugin_s._compute_obs_for_policy(m_s, d_s).shape,
                (export_policy.OBS_DIM,),
            )

            # Compute standalone reference step-0 control to guard against t=0 resync drift.
            d_ref0 = mujoco.MjData(m_s)
            mujoco.mj_resetDataKeyframe(m_s, d_ref0, 0)
            mujoco.mj_forward(m_s, d_ref0)
            topo_ref = wqp.build_coupling_topology()
            if preset == "unwelded_chained_workflow":
                ref_wf = uq.UnweldedChainedWorkflowStepper(m_s, topo_ref, d_ref0)
                ref_wf.reset_state(0.0)
                ref_ctrl0, _ = ref_wf.step_at(m_s, d_ref0, 0, 0.01)
            else:
                ref_st = bsq.UnweldedBipedalStepController(
                    m_s, topo_ref, data_ref=d_ref0
                )
                ref_st.reset(0.05, data=d_ref0)
                ref_ctrl0, _ = ref_st.step_at(m_s, d_ref0, 0, 0.01)

            handle_s.model = m_s
            handle_s.data = d_s
            plugin_s.on_post_model(studio_messages.PostModelEvent(model=m_s, data=d_s))
            hist = studio_sim.SimHistory()
            uxs = studio_ux.UxState()
            studio_ux.reset_history(hist, uxs, m_s, d_s)

            sub_snaps: list[dict[str, object]] = []
            ctrl_qpos: list[object] = []
            peak_sw_clr_seen = 0.0
            for _c in range(n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    if _c == 0 and _s == 0:
                        self.assertLessEqual(
                            float(np.max(np.abs(d_s.ctrl[:416] - ref_ctrl0[:416]))),
                            1e-12,
                        )
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
                    studio_ux.record_history(hist, uxs, m_s, d_s)
                    snap_now = handle_s.sent_snapshots[-1]
                    sub_snaps.append(_m19_snapshot_dict(snap_now))
                    if (
                        preset == "unwelded_bipedal_step"
                        and snap_now.step_swing_foot_clearance_mm is not None
                    ):
                        peak_sw_clr_seen = max(
                            peak_sw_clr_seen, float(snap_now.step_swing_foot_clearance_mm)
                        )
                ctrl_qpos.append(d_s.qpos.copy())

            last_snap = handle_s.sent_snapshots[-1]
            saved_snaps[preset] = last_snap
            self.assertEqual(last_snap.active_preset, preset)
            self.assertEqual(last_snap.play_mode, mode)
            self.assertFalse(last_snap.pelvis_weld_stand)
            self.assertTrue(last_snap.balance_upright)
            if preset == "unwelded_chained_workflow":
                self.assertEqual(last_snap.chained_stage, 1)
                self.assertEqual(last_snap.chained_phase, "s1_hover")
                self.assertIsNotNone(last_snap.chained_vial_upright_cos)
                self.assertIsNotNone(last_snap.chained_tote_upright_cos)
                self.assertIsNotNone(last_snap.chained_thumb_force_n)
                self.assertIsNotNone(last_snap.chained_index_force_n)
                self.assertIsNotNone(last_snap.chained_right_hand_force_n)
                self.assertIsNotNone(last_snap.chained_left_hand_force_n)
                self.assertIsNotNone(last_snap.chained_right_tip_load_n)
                self.assertIsNotNone(last_snap.chained_left_tip_load_n)
            else:
                self.assertEqual(last_snap.step_phase, "swing_r1")
                self.assertEqual(last_snap.step_support_leg, "left")
                self.assertEqual(last_snap.step_swing_leg, "right")
                self.assertGreater(peak_sw_clr_seen, 5.0)
                self.assertIsNotNone(last_snap.step_r_foot_clearance_mm)
                self.assertIsNotNone(last_snap.step_l_foot_clearance_mm)
                self.assertIsNotNone(last_snap.step_forward_progress_m)

            head_idx = len(sub_snaps) - 1

            def _scrub_to(abs_sub: int) -> dict[str, object]:
                rel_idx = abs_sub - head_idx
                studio_ux.load_history_frame(hist, m_s, d_s, rel_idx)
                plugin_s.on_sim_history_scrub(
                    studio_sim_history.SimHistorySnapshot(
                        size=hist.size(),
                        head_time=uxs.sim_head_time,
                        tail_time=0.0,
                        index=rel_idx,
                    )
                )
                plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
                return _m19_snapshot_dict(handle_s.sent_snapshots[-1])

            c_bwd = n_ctrl - 25
            c_fwd = n_ctrl - 10
            sub_bwd = c_bwd * 5 + 4
            sub_fwd = c_fwd * 5 + 4
            sub_mid = c_bwd * 5 + 2
            sub_s0 = c_bwd * 5 + 0
            self.assertEqual(_scrub_to(sub_bwd), sub_snaps[sub_bwd])
            self.assertEqual(_scrub_to(sub_fwd), sub_snaps[sub_fwd])
            self.assertEqual(_scrub_to(sub_mid), sub_snaps[sub_mid])
            self.assertEqual(_scrub_to(sub_s0), sub_snaps[sub_s0])

            _scrub_to(sub_bwd)
            plugin_s.on_step_control(unpause_ev)
            for _c in range(c_bwd + 1, n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            self.assertLessEqual(float(np.max(np.abs(d_s.qpos - ctrl_qpos[-1]))), 1e-12)

            _scrub_to(sub_mid)
            plugin_s.on_step_control(unpause_ev)
            for _s in (3, 4):
                plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                mujoco.mj_step(m_s, d_s)
                plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            for _c in range(c_bwd + 1, n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            self.assertLessEqual(float(np.max(np.abs(d_s.qpos - ctrl_qpos[-1]))), 1e-12)

            # Also verify exact resume from t = 0 initial history frame.
            _scrub_to(-1)
            self.assertAlmostEqual(float(d_s.time), 0.0, places=9)
            plugin_s.on_step_control(unpause_ev)
            for _c in range(n_ctrl):
                for _s in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            self.assertLessEqual(float(np.max(np.abs(d_s.qpos - ctrl_qpos[-1]))), 1e-12)

            reloads_before = handle_s.reloaded
            plugin_s.on_replay_pick_place(msg_mod.ReplayPickPlaceEvent())
            self.assertEqual(handle_s.reloaded, reloads_before)
            self.assertEqual(float(d_s.time), 0.0)
            self.assertEqual(plugin_s.play_mode, mode)

            # Switching from unwelded_chained_workflow back to unwelded_vial_to_tote
            # triggers a reload so custom tote_pos resets cleanly to default None.
            if preset == "unwelded_chained_workflow":
                plugin_s.on_apply_preset(
                    msg_mod.ApplyPresetEvent(preset="unwelded_vial_to_tote")
                )
                self.assertIsNone(plugin_s.tote_pos)
                self.assertEqual(handle_s.reloaded, reloads_before + 1)

        # 2. Bare-scene safety for chained workflow mode (no KeyError when props off).
        bare_p = sim_mod.AnthroSimPlugin()
        bare_p.include_workbench = False
        bare_p.include_tote = False
        bare_p.include_prop = False
        bare_p.pelvis_weld_stand = False
        bare_m = bare_p._build_spec().compile()
        bare_d = mujoco.MjData(bare_m)
        bare_h = _DummyHandle(bare_m, bare_d)
        bare_p.handle = bare_h
        bare_p.on_post_model(studio_messages.PostModelEvent(model=bare_m, data=bare_d))
        bare_p.on_set_play_mode(
            msg_mod.SetPlayModeEvent(play_mode="physics_unwelded_chained_workflow_qp")
        )
        for _ in range(10):
            bare_p.on_pre_step(studio_messages.PreStepEvent(model=bare_m, data=bare_d))
            mujoco.mj_step(bare_m, bare_d)
            bare_p.on_post_step(studio_messages.PostStepEvent(model=bare_m, data=bare_d))
        self.assertEqual(bare_h.sent_snapshots[-1].chained_phase, "s1_hover")

        # 3. Real ViewerHandle + StepControl + SimHistory preset switch to bipedal stepping.
        viewer_ep, sim_ep = studio_launch_thread.make_thread_endpoints()
        sc = studio_step_control.StepControl()
        sh = studio_sim_history.SimHistory()
        live_anthro = sim_mod.AnthroSimPlugin()
        live_anthro.kinematic_step_sleep_s = 0.0
        live_handle = studio_viewer_handle.ViewerHandle(
            sim_ep, sim_plugins=[live_anthro, sc, sh]
        )
        try:
            live_handle.dispatch(studio_messages.LoadModelEvent(path=""))
            live_handle.sync()
            viewer_ep.send_to_sim(msg_mod.ApplyPresetEvent(preset="unwelded_bipedal_step"))
            for _ in range(10):
                time.sleep(0.005)
                live_handle.sync()
            self.assertFalse(live_anthro.pelvis_weld_stand)
            self.assertEqual(live_anthro.play_mode, "physics_unwelded_bipedal_step_qp")
            self.assertGreater(float(live_handle.data.time), 0.0)
        finally:
            live_handle.close()
            viewer_ep.close()

        # 4. Headless Dear ImGui + ImPlot build_gui() across both M19 play modes.
        class _DummyViewer:
            def __init__(self) -> None:
                self.sent_events: list[object] = []

            def send_to_sim(self, event: object) -> None:
                self.sent_events.append(event)

        viewer_inst = viewer_mod.AnthroViewerPlugin()
        viewer_inst.viewer = _DummyViewer()
        ui = studio_headless_ui.HeadlessUi(
            "AnthroViewerM19", studio_web_viewer._find_assets_dir()
        )
        try:
            ctx = ui.get_context()
            imgui.SetCurrentContext(ctx)
            studio_ux.set_imgui_context(ctx)
            studio_ux.set_implot_context(ui.get_implot_context())
            studio_implot.set_imgui_context(ctx)
            studio_implot.set_implot_context(ui.get_implot_context())
            for snap_case in (
                saved_snaps["unwelded_chained_workflow"],
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_unwelded_chained_workflow_qp",
                    active_preset="unwelded_chained_workflow",
                    include_workbench=True,
                    include_tote=True,
                    include_prop=True,
                    pelvis_weld_stand=False,
                    dynamic_props=True,
                    com_z=0.895,
                    r_foot_force_n=410.0,
                    l_foot_force_n=415.0,
                    pelvis_tilt_deg=9.4,
                    balance_upright=True,
                    balance_bilateral_support=True,
                    chained_stage=2,
                    chained_phase="s2_shift",
                    chained_vial_inside_cavity=True,
                    chained_vial_upright_cos=0.996,
                    chained_tote_upright_cos=0.992,
                    chained_tote_airborne=True,
                    chained_tote_lift_mm=130.0,
                    chained_tote_shift_mm=45.0,
                    chained_grasp_retained=True,
                    chained_right_hand_force_n=42.5,
                    chained_left_hand_force_n=44.0,
                    chained_right_tip_load_n=14.2,
                    chained_left_tip_load_n=13.8,
                    sim_time=19.5,
                    muscle_preview_rows=saved_snaps["unwelded_chained_workflow"].muscle_preview_rows,
                ),
                saved_snaps["unwelded_bipedal_step"],
                msg_mod.PlaybackStateSnapshot(
                    play_mode="physics_unwelded_bipedal_step_qp",
                    active_preset="unwelded_bipedal_step",
                    pelvis_weld_stand=False,
                    com_z=0.925,
                    r_foot_force_n=0.0,
                    l_foot_force_n=760.0,
                    pelvis_tilt_deg=8.9,
                    balance_upright=True,
                    balance_bilateral_support=False,
                    step_phase="swing_r1",
                    step_index=1,
                    step_completed_steps=0,
                    step_support_leg="left",
                    step_swing_leg="right",
                    step_r_foot_clearance_mm=22.4,
                    step_l_foot_clearance_mm=0.0,
                    step_swing_foot_clearance_mm=22.4,
                    step_forward_progress_m=0.085,
                    step_com_forward_progress_m=0.078,
                    sim_time=2.5,
                    muscle_preview_rows=saved_snaps["unwelded_bipedal_step"].muscle_preview_rows,
                ),
            ):
                viewer_inst.on_state_snapshot(snap_case)
                imgui.NewFrame()
                viewer_inst.build_gui()
                imgui.EndFrame()
                self.assertTrue(viewer_inst._trace_pelvis_tilt)
                if snap_case.play_mode == "physics_unwelded_bipedal_step_qp":
                    self.assertTrue(viewer_inst._trace_swing_clr)
        finally:
            ui.close()


if __name__ == "__main__":
    unittest.main()
