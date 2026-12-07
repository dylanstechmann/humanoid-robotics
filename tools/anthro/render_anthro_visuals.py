#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "absl-py>=2.0.0",
#   "av>=12.0.0",
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
#   "Pillow>=10.0.0",
# ]
# ///
"""Render Anthro-01 and calibration_tote showcase turntables and headless snapshots.

Produces:
- ``<out_dir>/calibration_tote_turntable.mp4``
- ``<out_dir>/calibration_tote_turntable_keyframes.png``
- ``<out_dir>/anthro01_visual_turntable.mp4``
- ``<out_dir>/anthro01_visual_turntable_keyframes.png``
- ``<out_dir>/anthro01_stand_rgb.png``
- ``<out_dir>/anthro01_walk_phase0_rgb.png``
- ``<out_dir>/anthro01_work_reach_tote_rgb.png``
- ``<out_dir>/anthro01_depth.png``

Selects ``MUJOCO_GL=osmesa`` (falling back cleanly to ``egl`` when OSMesa is
absent and EGL is available) before importing ``mujoco`` whenever ``DISPLAY``
and ``MUJOCO_GL`` are unset on headless Linux hosts.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from typing import MutableMapping


def _library_loadable(sonames: tuple[str, ...], find_name: str) -> bool:
    """Return True if a shared GL backend library can be located or loaded."""
    if ctypes.util.find_library(find_name):
        return True
    for name in sonames:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def configure_headless_gl(
    environ: MutableMapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> str | None:
    """Configure ``MUJOCO_GL`` (``osmesa`` -> ``egl`` fallback) on headless Linux."""
    env = os.environ if environ is None else environ
    existing = env.get("MUJOCO_GL")
    if existing:
        return existing
    target_platform = sys.platform if platform is None else platform
    if not target_platform.startswith("linux"):
        return None
    if env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"):
        return None
    if _library_loadable(("libOSMesa.so.8", "libOSMesa.so.6", "libOSMesa.so"), "OSMesa"):
        if env is os.environ:
            os.environ["MUJOCO_GL"] = "osmesa"
        else:
            env["MUJOCO_GL"] = "osmesa"
        return "osmesa"
    if _library_loadable(("libEGL.so.1", "libEGL.so"), "EGL"):
        if env is os.environ:
            os.environ["MUJOCO_GL"] = "egl"
        else:
            env["MUJOCO_GL"] = "egl"
        return "egl"
    if env is os.environ:
        os.environ["MUJOCO_GL"] = "osmesa"
    else:
        env["MUJOCO_GL"] = "osmesa"
    return "osmesa"


configure_headless_gl()

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import tempfile  # noqa: E402
from typing import Any  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import reference_gait  # noqa: E402
from tools.anthro import compose_anthro_scene  # noqa: E402

CALIBRATION_TOTE_XML = (
    REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote" / "model.xml"
)

EXPECTED_OUTPUTS: tuple[str, ...] = (
    "calibration_tote_turntable.mp4",
    "calibration_tote_turntable_keyframes.png",
    "anthro01_visual_turntable.mp4",
    "anthro01_visual_turntable_keyframes.png",
    "anthro01_stand_rgb.png",
    "anthro01_walk_phase0_rgb.png",
    "anthro01_work_reach_tote_rgb.png",
    "anthro01_depth.png",
)


def resolve_showcase_script(explicit_path: Path | None = None) -> Path:
    """Locate ``render_showcase_shot.py`` without hardcoding host paths."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    env_override = os.environ.get("MUJOCO_SHOWCASE_SCRIPT")
    if env_override:
        candidates.append(Path(env_override))
    candidates.append(
        Path.home()
        / ".gemini"
        / "config"
        / "plugins"
        / "robotics"
        / "skills"
        / "mujoco-showcase-shot"
        / "scripts"
        / "render_showcase_shot.py"
    )
    candidates.append(
        Path(mujoco.__file__).resolve().parent
        / "doc"
        / "skills"
        / "mujoco-showcase-shot"
        / "scripts"
        / "render_showcase_shot.py"
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Unable to locate render_showcase_shot.py; pass --showcase-script or set "
        "MUJOCO_SHOWCASE_SCRIPT."
    )


def _load_showcase_module(
    script_path: Path,
    *,
    force_osmesa_fallback: bool = True,
    width: int = 640,
    height: int = 480,
    quick: bool = False,
) -> tuple[Any, list[Any]]:
    """Dynamically load ``render_showcase_shot`` and configure headless fallback."""
    from absl import flags

    script_dir = str(script_path.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    spec = importlib.util.spec_from_file_location("render_showcase_shot", str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["render_anthro_visuals"])

    created_bundles: list[Any] = []
    if force_osmesa_fallback:
        module._create_filament_context = lambda: None
        orig_prepare = module._prepare_studio_spec

        def _osmesa_prepare(asset_path: str, **kwargs: Any) -> tuple[Any, str, str]:
            studio_spec, base_dir, asset_name = orig_prepare(asset_path, **kwargs)
            studio_spec.visual.quality.shadowsize = 512 if quick else 1024
            studio_spec.visual.quality.numslices = 16 if quick else 24
            studio_spec.visual.quality.numstacks = 8 if quick else 12
            studio_spec.visual.global_.offwidth = max(int(width), 640)
            studio_spec.visual.global_.offheight = max(int(height), 480)
            return studio_spec, base_dir, asset_name

        module._prepare_studio_spec = _osmesa_prepare

    orig_create_renderer = module._create_filament_renderer

    def _tracked_create_renderer(*args: Any, **kwargs: Any) -> dict[str, Any]:
        bundle = orig_create_renderer(*args, **kwargs)
        created_bundles.append(bundle)
        return bundle

    module._create_filament_renderer = _tracked_create_renderer
    orig_draw_hud = module._draw_hud_overlay

    def _compact_draw_hud(*args: Any, **kwargs: Any) -> np.ndarray:
        jinfo = kwargs.get("joint_info")
        if isinstance(jinfo, list) and len(jinfo) > 4:
            kwargs["joint_info"] = jinfo[:4]
        return orig_draw_hud(*args, **kwargs)

    module._draw_hud_overlay = _compact_draw_hud
    return module, created_bundles


def _close_renderer_bundles(bundles: list[Any]) -> None:
    for bundle in bundles:
        gl_cache = bundle.get("gl_renderers_cache") or {}
        for gl_renderer in gl_cache.values():
            try:
                gl_renderer.close()
            except Exception:
                pass
        gl_cache.clear()


def _depth_meters_to_rgb(
    depth_m: np.ndarray,
    *,
    near_m: float = 0.4,
    far_m: float = 4.5,
) -> np.ndarray:
    """Convert a float32 metric depth buffer to a readable uint8 RGB image."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 1e-4) & (arr < far_m)
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    rgb[:, :] = (12, 16, 22)
    if not np.any(valid):
        return rgb

    d_vals = arr[valid]
    d_lo = max(near_m * 0.5, float(np.percentile(d_vals, 2)))
    d_hi = max(d_lo + 0.25, min(far_m, float(np.percentile(d_vals, 98))))
    norm = np.clip((d_hi - arr) / max(d_hi - d_lo, 1e-4), 0.0, 1.0)
    # Near surfaces render bright warm-cyan; distant surfaces fade toward slate-blue.
    r = np.round(30.0 + 205.0 * (norm ** 1.4)).astype(np.uint8)
    g = np.round(50.0 + 195.0 * norm).astype(np.uint8)
    b = np.round(90.0 + 160.0 * np.sqrt(norm)).astype(np.uint8)
    rgb[valid, 0] = r[valid]
    rgb[valid, 1] = g[valid]
    rgb[valid, 2] = b[valid]
    return rgb


def _render_snapshot(
    spec: mujoco.MjSpec,
    qpos: np.ndarray,
    *,
    width: int,
    height: int,
    lookat: tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
    capture_depth: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Render an offscreen RGB (and optional metric depth) snapshot via ``mujoco.Renderer``."""
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), int(width))
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), int(height))

    model = spec.compile()
    data = mujoco.MjData(model)
    if len(qpos) != model.nq:
        raise ValueError(f"qpos length {len(qpos)} != model.nq {model.nq}")
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)

    vcam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, vcam)
    vcam.lookat[:] = lookat
    vcam.distance = float(distance)
    vcam.azimuth = float(azimuth)
    vcam.elevation = float(elevation)

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    # Render world floor/defaults (0) + visual meshes (2); hide tendon wraps (3) & hulls (4).
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=vcam, scene_option=opt)
        rgb = renderer.render().copy()
        depth_m: np.ndarray | None = None
        if capture_depth:
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=vcam, scene_option=opt)
            depth_m = renderer.render().copy()
            renderer.disable_depth_rendering()

    return rgb, depth_m


def render_repo_rgb_and_depth(
    *,
    lod: str = "lod1",
    covering: str = "none",
    hair_pigment: str = "obsidian_black",
    iris_pigment: str = "cyan_sensor",
    include_workbench: bool = False,
    include_tote: bool = False,
    include_prop: bool = False,
    width: int = 160,
    height: int = 120,
    clip: str = "stand_neutral",
    phase: float = 0.0,
    hand_posture: str = "open",
) -> tuple[np.ndarray, np.ndarray]:
    """Repo-local offscreen RGB + metric depth render with zero external skill scripts."""
    rig_manifest = reference_gait.load_rig_manifest()
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering=covering,
        hair_pigment=hair_pigment,
        iris_pigment=iris_pigment,
        include_workbench=include_workbench,
        include_tote=include_tote,
        include_prop=include_prop,
        include_floor=True,
    )
    qpos = np.asarray(
        reference_gait.sample_reference_qpos(
            rig_manifest, clip, phase, hand_posture=hand_posture
        ),
        dtype=np.float64,
    )
    rgb, depth_m = _render_snapshot(
        spec,
        qpos,
        width=width,
        height=height,
        lookat=(0.0, -0.18 if include_workbench else 0.0, 0.90),
        distance=2.45,
        azimuth=135.0,
        elevation=-15.0,
        capture_depth=True,
    )
    if depth_m is None:
        raise RuntimeError("Depth renderer returned None")
    return rgb, depth_m


def render_all_visuals(
    out_dir: Path,
    *,
    quick: bool = False,
    lod: str = "lod1",
    covering: str = "none",
    hair_pigment: str = "obsidian_black",
    iris_pigment: str = "cyan_sensor",
    include_workbench: bool = False,
    include_prop: bool = False,
    showcase_script: Path | None = None,
    try_filament: bool = False,
) -> dict[str, Any]:
    """Generate showcase turntables and headless RGB/depth snapshots in ``out_dir``."""
    from PIL import Image

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    if quick:
        vid_w, vid_h, vid_fps, vid_dur = 320, 240, 8, 1.0
        snap_w, snap_h = 320, 240
    else:
        vid_w, vid_h, vid_fps, vid_dur = 960, 720, 12, 3.0
        snap_w, snap_h = 800, 600

    script_path = resolve_showcase_script(showcase_script)
    is_headless_linux = sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    force_osmesa = (not try_filament) and (
        os.environ.get("MUJOCO_GL") in ("osmesa", "egl") or is_headless_linux
    )
    rss, renderer_bundles = _load_showcase_module(
        script_path,
        force_osmesa_fallback=force_osmesa,
        width=vid_w,
        height=vid_h,
        quick=quick,
    )

    if not CALIBRATION_TOTE_XML.is_file():
        raise FileNotFoundError(f"Missing calibration_tote XML: {CALIBRATION_TOTE_XML}")

    try:
        tote_mp4 = out_path / "calibration_tote_turntable.mp4"
        tote_info = rss.render_showcase_shot_video(
            asset_path=str(CALIBRATION_TOTE_XML),
            output_mp4=str(tote_mp4),
            width=vid_w,
            height=vid_h,
            fps=vid_fps,
            duration=vid_dur,
            articulation_cycles=1.0,
        )

        anthro_mp4 = out_path / "anthro01_visual_turntable.mp4"
        with tempfile.TemporaryDirectory(prefix="anthro_turntable_") as tmp_dir_str:
            tmp_xml = Path(tmp_dir_str) / "anthro01_visual_turntable.xml"
            compose_anthro_scene.write_composed_xml(
                tmp_xml,
                lod=lod,
                covering=covering,
                hair_pigment=hair_pigment,
                iris_pigment=iris_pigment,
                include_workbench=False,
                include_tote=False,
                include_prop=False,
                include_floor=False,
                strip_freejoint=True,
            )
            anthro_info = rss.render_showcase_shot_video(
                asset_path=str(tmp_xml),
                output_mp4=str(anthro_mp4),
                width=vid_w,
                height=vid_h,
                fps=vid_fps,
                duration=vid_dur,
                articulation_cycles=1.0,
            )
    finally:
        _close_renderer_bundles(renderer_bundles)

    rig_manifest = reference_gait.load_rig_manifest()

    # 1. Stand neutral RGB
    stand_spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering=covering,
        hair_pigment=hair_pigment,
        iris_pigment=iris_pigment,
        include_workbench=include_workbench,
        include_tote=False,
        include_prop=include_prop,
        include_floor=True,
    )
    q_stand = np.asarray(
        reference_gait.sample_reference_qpos(
            rig_manifest, "stand_neutral", 0.0, hand_posture="open"
        ),
        dtype=np.float64,
    )
    stand_rgb, _ = _render_snapshot(
        stand_spec,
        q_stand,
        width=snap_w,
        height=snap_h,
        lookat=(0.0, -0.14 if include_workbench else 0.0, 0.92),
        distance=2.55,
        azimuth=135.0,
        elevation=-14.0,
    )
    Image.fromarray(stand_rgb).save(out_path / "anthro01_stand_rgb.png")

    # 2. Walk phase 0.0 RGB
    walk_spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering=covering,
        hair_pigment=hair_pigment,
        iris_pigment=iris_pigment,
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        include_floor=True,
    )
    q_walk0 = np.asarray(
        reference_gait.sample_reference_qpos(
            rig_manifest, "walk", 0.0, hand_posture="open"
        ),
        dtype=np.float64,
    )
    walk_rgb, _ = _render_snapshot(
        walk_spec,
        q_walk0,
        width=snap_w,
        height=snap_h,
        lookat=(0.0, 0.0, 0.92),
        distance=2.55,
        azimuth=125.0,
        elevation=-14.0,
    )
    Image.fromarray(walk_rgb).save(out_path / "anthro01_walk_phase0_rgb.png")

    # 3 & 4. Work reach + workbench/tote/prop RGB & metric depth
    work_spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering="printed_polymer" if covering == "none" else covering,
        hair_pigment=hair_pigment,
        iris_pigment=iris_pigment,
        include_workbench=include_workbench,
        include_tote=True,
        include_prop=include_prop,
        include_floor=True,
    )
    q_work = np.asarray(
        reference_gait.sample_reference_qpos(
            rig_manifest, "work_reach", 0.25, hand_posture="power_grasp"
        ),
        dtype=np.float64,
    )
    work_rgb, work_depth_m = _render_snapshot(
        work_spec,
        q_work,
        width=snap_w,
        height=snap_h,
        lookat=(0.0, -0.22, 0.88 if include_workbench else 0.78),
        distance=2.45 if include_workbench else 2.35,
        azimuth=130.0,
        elevation=-18.0,
        capture_depth=True,
    )
    Image.fromarray(work_rgb).save(out_path / "anthro01_work_reach_tote_rgb.png")
    if work_depth_m is None:
        raise RuntimeError("Depth renderer returned None")
    depth_rgb = _depth_meters_to_rgb(work_depth_m)
    Image.fromarray(depth_rgb).save(out_path / "anthro01_depth.png")

    outputs: dict[str, int] = {}
    for fname in EXPECTED_OUTPUTS:
        fpath = out_path / fname
        if not fpath.is_file() or fpath.stat().st_size <= 0:
            raise RuntimeError(f"Expected non-empty render output missing: {fpath}")
        outputs[fname] = int(fpath.stat().st_size)

    return {
        "out_dir": str(out_path),
        "quick": bool(quick),
        "lod": lod,
        "covering": covering,
        "hair_pigment": hair_pigment,
        "iris_pigment": iris_pigment,
        "include_workbench": bool(include_workbench),
        "include_prop": bool(include_prop),
        "gl_backend": os.environ.get("MUJOCO_GL", "native"),
        "tote_frames": int(tote_info["frames"]),
        "anthro_frames": int(anthro_info["frames"]),
        "depth_min_m": float(np.nanmin(work_depth_m)),
        "depth_max_m": float(np.nanmax(work_depth_m)),
        "outputs": outputs,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_out = Path(tempfile.gettempdir()) / "anthro_visuals"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help="Directory for rendered .mp4 and .png outputs (default: <tmp>/anthro_visuals).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Render compact/fast frames for automated test verification.",
    )
    parser.add_argument(
        "--lod",
        choices=compose_anthro_scene.VALID_LODS,
        default="lod1",
        help="Visual bone mesh LOD level.",
    )
    parser.add_argument(
        "--covering",
        choices=compose_anthro_scene.COVERING_MODES,
        default="none",
        help="Covering mode for turntable and stand/walk snapshots (all 5 coverings.json modes).",
    )
    parser.add_argument(
        "--hair-pigment",
        choices=compose_anthro_scene.HAIR_PIGMENTS,
        default="obsidian_black",
        help="Anagen hair pigment when --covering bioprinted_skin.",
    )
    parser.add_argument(
        "--iris-pigment",
        choices=compose_anthro_scene.IRIS_PIGMENTS,
        default="cyan_sensor",
        help="Reversible iris pigment when --covering bioprinted_skin.",
    )
    parser.add_argument(
        "--include-workbench",
        action="store_true",
        help="Attach calibrated workbench_table (0.80 m height) and place tote/prop at waist height.",
    )
    parser.add_argument(
        "--include-prop",
        action="store_true",
        help="Attach calibrated inert calibration_vial grasp prop.",
    )
    parser.add_argument(
        "--showcase-script",
        type=Path,
        default=None,
        help="Optional explicit path to render_showcase_shot.py.",
    )
    parser.add_argument(
        "--try-filament",
        action="store_true",
        help="Attempt native Filament GPU context instead of OSMesa/EGL fallback.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = render_all_visuals(
        args.out_dir,
        quick=bool(args.quick),
        lod=args.lod,
        covering=args.covering,
        hair_pigment=args.hair_pigment,
        iris_pigment=args.iris_pigment,
        include_workbench=bool(args.include_workbench),
        include_prop=bool(args.include_prop),
        showcase_script=args.showcase_script,
        try_filament=bool(args.try_filament),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
