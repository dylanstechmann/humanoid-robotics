#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
#   "Pillow>=10.0.0",
#   "scipy>=1.10.0",
#   "trimesh>=4.0.0",
# ]
# ///
"""Headless Blender 4.0.2 + MuJoCo asset builder for ``calibration_tote``.

Builds the physically calibrated open calibration tote under
``robots/anthro-01/assets/calibration_tote/``:
  - ``model.xml`` (canonical +Z up, +X front, -Y right, resting base at z=0)
  - ``meshes/tote_vis.obj`` (group="2" visual mesh, mass=0, contype=0)
  - ``meshes/*_col.obj`` (11 hand-authored <=64-vertex convex hulls, group="3")
  - ``textures/tote_{basecolor,roughness,normal}.png`` (PBR maps)

Usage:
  PYTHONDONTWRITEBYTECODE=1 blender -b -P tools/anthro/build_anthro_workbench_asset.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote"
TOTAL_MASS_KG = 1.20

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

# Named geometric parameters (meters, SI) for the 0.36 m x 0.26 m x 0.18 m tote.
TOTE_PARAMS = {
    "length_x": 0.360,          # +X front to -X back
    "width_y": 0.260,           # +Y left to -Y right
    "height_z": 0.180,          # resting base z=0.000 to top rim z=0.180
    "wall_t": 0.012,            # wall thickness
    "base_t": 0.012,            # floor slab thickness
    "handle_width_x": 0.116,    # open handle slot span along X
    "handle_z_lo": 0.118,       # bottom edge of handle slot
    "handle_z_hi": 0.154,       # top edge of handle slot (26 mm top bridge)
    "bevel_outer": 0.0020,      # crisp chamfer bevel on outer edges
    "plaque_x": 0.090,          # front calibration badge width
    "plaque_z": 0.044,          # front calibration badge height
    "plaque_depth": 0.0016,     # front calibration badge relief
}

# Semantic <=64-vertex convex collision hull clip bounds around cavity & handle openings.
# Adjacent parts overlap by 1-2 mm at internal seams to eliminate needle gaps.
COLLISION_HULL_SPECS: list[dict[str, object]] = [
    {
        "name": "tote_base_col",
        "clip": ((-0.182, -0.132, -0.001), (0.182, 0.132, 0.013)),
        "rgba": "0.20 0.75 0.35 0.50",
    },
    {
        "name": "tote_wall_front_col",
        "clip": ((0.167, -0.132, 0.011), (0.182, 0.132, 0.181)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_wall_back_col",
        "clip": ((-0.182, -0.132, 0.011), (-0.167, 0.132, 0.181)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    # Left (+Y) wall decomposed around the handle slot
    {
        "name": "tote_wall_left_lower_col",
        "clip": ((-0.169, 0.117, 0.011), (0.169, 0.132, 0.119)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_wall_left_front_col",
        "clip": ((0.057, 0.117, 0.117), (0.169, 0.132, 0.155)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_wall_left_back_col",
        "clip": ((-0.169, 0.117, 0.117), (-0.057, 0.132, 0.155)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_handle_left_rim_col",
        "clip": ((-0.169, 0.117, 0.153), (0.169, 0.132, 0.181)),
        "rgba": "0.90 0.80 0.15 0.55",
    },
    # Right (-Y) wall decomposed around the handle slot
    {
        "name": "tote_wall_right_lower_col",
        "clip": ((-0.169, -0.132, 0.011), (0.169, -0.117, 0.119)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_wall_right_front_col",
        "clip": ((0.057, -0.132, 0.117), (0.169, -0.117, 0.155)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_wall_right_back_col",
        "clip": ((-0.169, -0.132, 0.117), (-0.057, -0.117, 0.155)),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "tote_handle_right_rim_col",
        "clip": ((-0.169, -0.132, 0.153), (0.169, -0.117, 0.181)),
        "rgba": "0.90 0.80 0.15 0.55",
    },
]


def _find_robotics_scripts_dir() -> Path:
    env_dir = os.environ.get("ROBOTICS_PLUGIN_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir) / "skills" / "blender-creation" / "scripts")
    candidates.append(
        Path.home() / ".gemini" / "config" / "plugins" / "robotics" / "skills" / "blender-creation" / "scripts"
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        "Unable to locate blender-creation/scripts directory; set ROBOTICS_PLUGIN_DIR."
    )


def _assert_clean_text(text: str, label: str) -> None:
    if not text.isascii():
        raise ValueError(f"{label} contains non-ASCII characters")
    match = FORBIDDEN_PATH_RE.search(text)
    if match:
        raise ValueError(f"{label} contains forbidden host path: {match.group(0)!r}")


def _sanitize_obj_file(obj_path: Path, header_label: str) -> None:
    raw = obj_path.read_text(encoding="utf-8")
    cleaned_lines: list[str] = [f"# {header_label}\n"]
    for line in raw.splitlines():
        if line.startswith("#"):
            continue
        if FORBIDDEN_PATH_RE.search(line):
            continue
        ascii_line = line.encode("ascii", errors="ignore").decode("ascii")
        cleaned_lines.append(ascii_line + "\n")
    out_text = "".join(cleaned_lines)
    _assert_clean_text(out_text, obj_path.name)
    obj_path.write_text(out_text, encoding="ascii")


def _write_model_xml(out_dir: Path, col_masses: dict[str, float]) -> Path:
    default_attrs = (
        'group="3" type="mesh" contype="1" conaffinity="1" condim="4" '
        'friction="0.80 0.02 0.005" solref="0.004 1" solimp="0.95 0.99 0.001" '
        'margin="0" rgba="0.25 0.55 0.90 0.45"'
    )
    lines = [
        '<mujoco model="calibration_tote">',
        '  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>',
        "",
        "  <default>",
        '    <default class="calibration_tote">',
        '      <default class="visual">',
        '        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>',
        "      </default>",
        '      <default class="collision">',
        f"        <geom {default_attrs}/>",
        "      </default>",
        "    </default>",
        "  </default>",
        "",
        "  <asset>",
        '    <texture name="tote_basecolor" type="2d" file="tote_basecolor.png" colorspace="sRGB"/>',
        '    <texture name="tote_roughness" type="2d" file="tote_roughness.png" colorspace="linear"/>',
        '    <texture name="tote_normal" type="2d" file="tote_normal.png" colorspace="linear"/>',
        '    <material name="tote_polymer" rgba="1 1 1 1" metallic="0.0" roughness="1.0">',
        '      <layer texture="tote_basecolor" role="rgb"/>',
        '      <layer texture="tote_roughness" role="roughness"/>',
        '      <layer texture="tote_normal" role="normal"/>',
        "    </material>",
        '    <mesh name="tote_vis" file="tote_vis.obj" inertia="shell"/>',
    ]

    for spec in COLLISION_HULL_SPECS:
        cname = str(spec["name"])
        lines.append(f'    <mesh name="{cname}" file="{cname}.obj" maxhullvert="64"/>')

    lines.extend(
        [
            "  </asset>",
            "",
            "  <worldbody>",
            '    <body name="calibration_tote" childclass="calibration_tote" pos="0 0 0" quat="1 0 0 0">',
            '      <geom name="tote_visual" class="visual" mesh="tote_vis" material="tote_polymer"/>',
        ]
    )

    for spec in COLLISION_HULL_SPECS:
        cname = str(spec["name"])
        rgba = str(spec["rgba"])
        mass_kg = float(col_masses[cname])
        lines.append(
            f'      <geom name="{cname}" class="collision" mesh="{cname}" '
            f'mass="{mass_kg:.6f}" rgba="{rgba}"/>'
        )

    hx = 0.5 * TOTE_PARAMS["length_x"]
    hy = 0.5 * TOTE_PARAMS["width_y"]
    wt = TOTE_PARAMS["wall_t"]
    bt = TOTE_PARAMS["base_t"]
    hz_top = 0.5 * (TOTE_PARAMS["handle_z_hi"] + TOTE_PARAMS["height_z"])
    handle_y = hy - 0.5 * wt
    cav_z = 0.5 * (bt + TOTE_PARAMS["height_z"])
    cav_sz_x = hx - wt - 0.004
    cav_sz_y = hy - wt - 0.004
    cav_sz_z = 0.5 * (TOTE_PARAMS["height_z"] - bt) - 0.004

    lines.extend(
        [
            f'      <site name="left_handle_site" group="4" type="box" '
            f'pos="0.000000 {handle_y:.6f} {hz_top:.6f}" size="0.045000 0.007000 0.013000" '
            f'rgba="0.95 0.25 0.25 0.35"/>',
            f'      <site name="right_handle_site" group="4" type="box" '
            f'pos="0.000000 {-handle_y:.6f} {hz_top:.6f}" size="0.045000 0.007000 0.013000" '
            f'rgba="0.95 0.25 0.25 0.35"/>',
            f'      <site name="interior_center_site" group="4" type="box" '
            f'pos="0.000000 0.000000 {cav_z:.6f}" size="{cav_sz_x:.6f} {cav_sz_y:.6f} {cav_sz_z:.6f}" '
            f'rgba="0.15 0.80 0.85 0.30"/>',
            "    </body>",
            "  </worldbody>",
            "",
            "  <sensor>",
            '    <subtreecom name="calibration_tote_com" body="calibration_tote"/>',
            "  </sensor>",
            "</mujoco>",
            "",
        ]
    )

    xml_text = "\n".join(lines)
    _assert_clean_text(xml_text, "model.xml")
    xml_path = out_dir / "model.xml"
    xml_path.write_text(xml_text, encoding="ascii")
    return xml_path


def _bmesh_hull_volume(col_obj) -> float:
    import bmesh  # type: ignore[import-not-found]

    bm = bmesh.new()
    bm.from_mesh(col_obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    if len(bm.verts) < 4:
        bm.free()
        return 1e-9
    ref = bm.verts[0].co
    vol6 = 0.0
    for face in bm.faces:
        if len(face.verts) == 3:
            v0 = face.verts[0].co - ref
            v1 = face.verts[1].co - ref
            v2 = face.verts[2].co - ref
            vol6 += float(v0.dot(v1.cross(v2)))
    bm.free()
    return max(abs(vol6) / 6.0, 1e-9)


def _create_box_obj(name: str, bounds_min: tuple[float, float, float], bounds_max: tuple[float, float, float]):
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx = bounds_max[0] - bounds_min[0]
    sy = bounds_max[1] - bounds_min[1]
    sz = bounds_max[2] - bounds_min[2]
    cx = 0.5 * (bounds_min[0] + bounds_max[0])
    cy = 0.5 * (bounds_min[1] + bounds_max[1])
    cz = 0.5 * (bounds_min[2] + bounds_max[2])
    for v in bm.verts:
        v.co.x = v.co.x * sx + cx
        v.co.y = v.co.y * sy + cy
        v.co.z = v.co.z * sz + cz
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _apply_boolean_exact(target_obj, operand_obj, operation: str = "DIFFERENCE") -> None:
    import bpy  # type: ignore[import-not-found]

    bpy.context.view_layer.objects.active = target_obj
    for o in bpy.data.objects:
        o.select_set(o == target_obj)
    mod = target_obj.modifiers.new(name="_BoolExact", type="BOOLEAN")
    mod.operation = operation
    mod.solver = "EXACT"
    if hasattr(mod, "use_self"):
        mod.use_self = True
    mod.object = operand_obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    target_obj.data.update()


def _build_in_blender(out_dir: Path) -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]

    scripts_dir = _find_robotics_scripts_dir()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import blender_mesh_utils as bmu  # type: ignore[import-not-found]

    meshes_dir = out_dir / "meshes"
    textures_dir = out_dir / "textures"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    textures_dir.mkdir(parents=True, exist_ok=True)

    bmu.clear_scene()

    lx = TOTE_PARAMS["length_x"]
    wy = TOTE_PARAMS["width_y"]
    hz = TOTE_PARAMS["height_z"]
    wt = TOTE_PARAMS["wall_t"]
    bt = TOTE_PARAMS["base_t"]
    hx = 0.5 * lx
    hy = 0.5 * wy
    h_wx = 0.5 * TOTE_PARAMS["handle_width_x"]

    # 1. Outer shell block resting flush at z = 0.000
    tote_obj = _create_box_obj("tote_vis", (-hx, -hy, 0.0), (hx, hy, hz))

    # 2. Carve interior cavity (open top, 12 mm walls and base)
    cavity_cutter = _create_box_obj(
        "_cavity_cutter",
        (-(hx - wt), -(hy - wt), bt),
        (hx - wt, hy - wt, hz + 0.020),
    )
    _apply_boolean_exact(tote_obj, cavity_cutter, operation="DIFFERENCE")
    bpy.data.objects.remove(cavity_cutter, do_unlink=True)

    # 3. Carve side handle slots through +Y (left) and -Y (right) walls
    handle_cutter = _create_box_obj(
        "_handle_cutter",
        (-h_wx, -(hy + 0.020), TOTE_PARAMS["handle_z_lo"]),
        (h_wx, hy + 0.020, TOTE_PARAMS["handle_z_hi"]),
    )
    _apply_boolean_exact(tote_obj, handle_cutter, operation="DIFFERENCE")
    bpy.data.objects.remove(handle_cutter, do_unlink=True)

    # 4. Add subtle front (+X) calibration fiducial bezel ridge
    px = 0.5 * TOTE_PARAMS["plaque_x"]
    pz = 0.5 * TOTE_PARAMS["plaque_z"]
    plaque_cz = 0.5 * (bt + hz)
    plaque_obj = _create_box_obj(
        "_front_plaque",
        (hx - 0.002, -px, plaque_cz - pz),
        (hx + TOTE_PARAMS["plaque_depth"], px, plaque_cz + pz),
    )
    _apply_boolean_exact(tote_obj, plaque_obj, operation="UNION")
    bpy.data.objects.remove(plaque_obj, do_unlink=True)

    # 5. Clean manifold mesh, add crisp chamfers, and compute weighted normals
    bm = bmesh.new()
    bm.from_mesh(tote_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # Bevel sharp perimeter edges for realistic molded corner highlights
    sharp_edges = [
        e for e in bm.edges
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(40.0)
    ]
    if sharp_edges:
        bmesh.ops.bevel(
            bm,
            geom=sharp_edges,
            offset=TOTE_PARAMS["bevel_outer"],
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for face in bm.faces:
        face.smooth = True
    thresh = math.radians(35.0)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > thresh:
            edge.smooth = False
    bm.to_mesh(tote_obj.data)
    bm.free()
    tote_obj.data.update()

    # Clamp z_min precisely to 0.000000 in case bevel shifted bottom verts by 0
    min_z = min(v.co.z for v in tote_obj.data.vertices)
    if abs(min_z) > 1e-7:
        for v in tote_obj.data.vertices:
            v.co.z -= min_z
        tote_obj.data.update()

    # Blender 4.0.2 compatibility: pre-bake Weighted Normal with auto_smooth=True
    if hasattr(tote_obj.data, "use_auto_smooth"):
        tote_obj.data.use_auto_smooth = True
        tote_obj.data.auto_smooth_angle = math.radians(35.0)
    bpy.context.view_layer.objects.active = tote_obj
    tote_obj.select_set(True)
    wn = tote_obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
    wn.weight = 100
    wn.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=wn.name)

    # 6. UV unwrap, assign industrial polymer PBR shader, and bake PBR maps
    bmu.smart_uv_project([tote_obj], angle_limit_deg=66.0, island_margin=0.015)
    bmu.assign_pbr_material(
        [tote_obj],
        name="tote_polymer",
        base_color_srgb=(54, 96, 134),
        roughness=0.52,
        metallic=0.0,
        bump_height_mm=0.08,
        bump_scale=320.0,
    )
    baked = bmu.bake_pbr_maps(
        str(textures_dir),
        material_groups={"tote": [tote_obj]},
        resolution=512,
        samples=4,
    )
    # Keep only basecolor, roughness, normal (metallic=0.0 is scalar on material)
    metallic_png = Path(baked["tote"]["metallic"])
    if metallic_png.exists():
        metallic_png.unlink()

    # 7. Export visual mesh OBJ (crease_deg=None preserves our custom weighted normals)
    vis_obj_path = meshes_dir / "tote_vis.obj"
    bmu.finalize_and_export_obj(
        tote_obj,
        str(vis_obj_path),
        crease_deg=None,
        ensure_uvs=True,
    )
    _sanitize_obj_file(vis_obj_path, "calibration_tote tote_vis")

    # 8. Export 11 hand-authored <=64-vertex convex collision hulls
    hull_vols: dict[str, float] = {}
    for spec in COLLISION_HULL_SPECS:
        cname = str(spec["name"])
        col_path = meshes_dir / f"{cname}.obj"
        col_obj = bmu.export_convex_hull_col(
            tote_obj,
            str(col_path),
            clip_bounds_world_m=spec["clip"],
            max_verts=64,
            name=cname,
        )
        _sanitize_obj_file(col_path, f"calibration_tote {cname}")
        hull_vols[cname] = _bmesh_hull_volume(col_obj)

    total_vol = sum(hull_vols.values())
    col_masses = {
        cname: TOTAL_MASS_KG * (vol / total_vol)
        for cname, vol in hull_vols.items()
    }
    _write_model_xml(out_dir, col_masses)

    # 9. Finalize volume-weighted hull masses & static MuJoCo validation via asset_build_utils
    uv_bin = shutil.which("uv")
    if uv_bin:
        subprocess.run(
            [
                uv_bin,
                "run",
                "--no-project",
                str(Path(__file__).resolve()),
                "--finalize-masses",
                "--out-dir",
                str(out_dir),
            ],
            check=True,
        )


def _finalize_masses_with_abu(out_dir: Path) -> None:
    import mujoco  # type: ignore[import-not-found]

    scripts_dir = _find_robotics_scripts_dir()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import asset_build_utils as abu  # type: ignore[import-not-found]

    col_names = [f"{spec['name']}.obj" for spec in COLLISION_HULL_SPECS]
    masses_raw = abu.compute_volume_weighted_hull_masses(
        str(out_dir / "meshes"),
        col_names,
        TOTAL_MASS_KG,
    )
    col_masses = {
        fname[:-4]: float(mass) for fname, mass in masses_raw.items()
    }
    xml_path = _write_model_xml(out_dir, col_masses)

    # Compile and verify static mass/inertia invariants in MuJoCo 4.1.0
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    total_mass = float(model.body_mass[1:].sum())
    if abs(total_mass - TOTAL_MASS_KG) > 1e-4:
        raise AssertionError(f"Expected {TOTAL_MASS_KG} kg, compiled {total_mass:.6f} kg")
    print(
        json.dumps(
            {
                "status": "built",
                "model": "calibration_tote",
                "out_dir": xml_path.parent.relative_to(REPO_ROOT).as_posix()
                if xml_path.is_relative_to(REPO_ROOT)
                else xml_path.parent.name,
                "n_collision_hulls": len(COLLISION_HULL_SPECS),
                "total_mass_kg": round(total_mass, 6),
            },
            sort_keys=True,
        )
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination asset directory (default: robots/anthro-01/assets/calibration_tote)",
    )
    parser.add_argument(
        "--finalize-masses",
        action="store_true",
        help="Run asset_build_utils volume-weighted mass assignment and MuJoCo compile check.",
    )
    return parser.parse_args(argv)


def main() -> int:
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    elif any("blender" in Path(arg).name.lower() for arg in sys.argv[:1]):
        # Strip Blender flags when invoked as `blender -b -P script.py`
        argv = []

    args = _parse_args(argv)
    if args.finalize_masses:
        _finalize_masses_with_abu(args.out_dir.resolve())
        return 0

    try:
        import bpy  # type: ignore[import-not-found]  # noqa: F401
        in_blender = True
    except ImportError:
        in_blender = False

    if in_blender:
        _build_in_blender(args.out_dir.resolve())
        return 0

    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("Blender executable not found on PATH.")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [
            blender_bin,
            "-b",
            "-P",
            str(Path(__file__).resolve()),
            "--",
            "--out-dir",
            str(args.out_dir.resolve()),
        ],
        env=env,
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
