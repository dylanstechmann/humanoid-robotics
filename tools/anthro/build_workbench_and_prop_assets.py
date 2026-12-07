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
"""Headless Blender 4.0.2 + MuJoCo asset builder for Anthro-01 manipulation props.

Builds two self-contained, MJZ-ready, physically calibrated assets under
``robots/anthro-01/assets/`` (strictly +Z up, +X front, -Y right, resting base
flush at z = 0.000 m, zero root-body transform, no root freejoint):

1. ``workbench_table`` (~0.800 m height, 0.560 m depth x 0.900 m width):
   - Two-material visual meshes (laminated lab worktop + steel tubular frame)
   - 12 hand-authored <=64-vertex convex collision hulls (group="3", 24.0 kg)
   - Baked PBR maps (256x256 basecolor, roughness, normal)
   - Semantic tabletop & placement sites (group="4")

2. ``calibration_vial`` (0.060 m diameter x 0.140 m height inert grasp prop):
   - Two-material visual meshes (matte lab vessel body + anodized cap)
   - 3 coaxial <=64-vertex convex collision hulls (group="3", 0.220 kg, condim=6)
   - Baked PBR maps (256x256 basecolor, roughness, normal)
   - Semantic grasp & cap sites (group="4")

Usage:
  PYTHONDONTWRITEBYTECODE=1 blender -b -P tools/anthro/build_workbench_and_prop_assets.py
  python3 tools/anthro/build_workbench_and_prop_assets.py --asset all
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
ASSETS_ROOT = REPO_ROOT / "robots" / "anthro-01" / "assets"

WORKBENCH_TOTAL_MASS_KG = 24.0
VIAL_TOTAL_MASS_KG = 0.220
TEXTURE_RES = 256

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

# Named SI parameters (meters) for the 0.560 m x 0.900 m x 0.800 m workbench table.
WORKBENCH_PARAMS: dict[str, float] = {
    "depth_x": 0.560,          # +X front to -X back
    "width_y": 0.900,          # +Y left to -Y right
    "height_z": 0.800,         # resting base z=0.000 to tabletop surface z=0.800
    "top_t": 0.036,            # tabletop slab thickness (z = 0.764..0.800)
    "leg_w": 0.044,            # square tubular steel leg width
    "leg_inset_x": 0.048,      # leg centerline inset from +/-X tabletop edges
    "leg_inset_y": 0.052,      # leg centerline inset from +/-Y tabletop edges
    "apron_h": 0.048,          # upper apron rail height (z = 0.716..0.764)
    "apron_t": 0.026,          # upper apron rail thickness
    "stretcher_z_lo": 0.160,   # lower H-stretcher bottom Z
    "stretcher_z_hi": 0.196,   # lower H-stretcher top Z
    "stretcher_t": 0.030,      # lower H-stretcher thickness
    "bevel_top": 0.0030,       # tabletop edge chamfer
    "bevel_frame": 0.0018,     # steel tube edge chamfer
}

# Named SI parameters (meters) for the 0.060 m x 0.140 m inert calibration vial.
VIAL_PARAMS: dict[str, float] = {
    "outer_r": 0.0300,         # 60 mm outer diameter
    "grip_r": 0.0282,          # subtle ergonomic mid-section waist radius
    "neck_r": 0.0235,          # shoulder-to-cap neck radius
    "cap_r": 0.0255,           # anodized screw cap radius
    "height_z": 0.1400,        # resting base z=0.000 to cap top z=0.140
    "cap_z_lo": 0.1140,        # cap bottom Z
    "radial_segs": 32,         # smooth Filament visual revolution segments
    "col_radial_segs": 20,     # 20-gon frustums -> <=40 verts per convex hull (<=64)
}


def _find_robotics_scripts_dir() -> Path:
    env_dir = os.environ.get("ROBOTICS_PLUGIN_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir) / "skills" / "blender-creation" / "scripts")
    candidates.append(
        Path.home()
        / ".gemini"
        / "config"
        / "plugins"
        / "robotics"
        / "skills"
        / "blender-creation"
        / "scripts"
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


def _workbench_box_specs() -> list[dict[str, object]]:
    """Return structural box bounds for all 12 workbench collision parts."""
    p = WORKBENCH_PARAMS
    hx = 0.5 * p["depth_x"]
    hy = 0.5 * p["width_y"]
    hz = p["height_z"]
    top_z0 = hz - p["top_t"]
    lx = hx - p["leg_inset_x"]
    ly = hy - p["leg_inset_y"]
    lw = 0.5 * p["leg_w"]
    ap_z0 = top_z0 - p["apron_h"]
    ap_h = 0.5 * p["apron_t"]
    st_z0 = p["stretcher_z_lo"]
    st_z1 = p["stretcher_z_hi"]
    st_h = 0.5 * p["stretcher_t"]
    ov = 0.0015  # 1.5 mm overlap at internal seams so zero needle gaps exist

    return [
        # Tabletop slab (flush top at z = 0.800)
        {
            "name": "workbench_top_col",
            "bounds": ((-hx, -hy, top_z0 - ov), (hx, hy, hz)),
            "vis_bounds": ((-hx, -hy, top_z0), (hx, hy, hz)),
            "part": "top",
            "rgba": "0.20 0.75 0.35 0.50",
        },
        # Four legs (flush resting feet at z = 0.000)
        {
            "name": "workbench_leg_fl_col",
            "bounds": ((lx - lw, ly - lw, 0.0), (lx + lw, ly + lw, top_z0 + ov)),
            "vis_bounds": ((lx - lw, ly - lw, 0.0), (lx + lw, ly + lw, top_z0)),
            "part": "frame",
            "rgba": "0.25 0.55 0.90 0.45",
        },
        {
            "name": "workbench_leg_fr_col",
            "bounds": ((lx - lw, -ly - lw, 0.0), (lx + lw, -ly + lw, top_z0 + ov)),
            "vis_bounds": ((lx - lw, -ly - lw, 0.0), (lx + lw, -ly + lw, top_z0)),
            "part": "frame",
            "rgba": "0.25 0.55 0.90 0.45",
        },
        {
            "name": "workbench_leg_bl_col",
            "bounds": ((-lx - lw, ly - lw, 0.0), (-lx + lw, ly + lw, top_z0 + ov)),
            "vis_bounds": ((-lx - lw, ly - lw, 0.0), (-lx + lw, ly + lw, top_z0)),
            "part": "frame",
            "rgba": "0.25 0.55 0.90 0.45",
        },
        {
            "name": "workbench_leg_br_col",
            "bounds": ((-lx - lw, -ly - lw, 0.0), (-lx + lw, -ly + lw, top_z0 + ov)),
            "vis_bounds": ((-lx - lw, -ly - lw, 0.0), (-lx + lw, -ly + lw, top_z0)),
            "part": "frame",
            "rgba": "0.25 0.55 0.90 0.45",
        },
        # Four upper apron beams spanning between legs
        {
            "name": "workbench_apron_front_col",
            "bounds": ((lx - ap_h, -ly + lw - ov, ap_z0), (lx + ap_h, ly - lw + ov, top_z0 + ov)),
            "vis_bounds": ((lx - ap_h, -ly + lw, ap_z0), (lx + ap_h, ly - lw, top_z0)),
            "part": "frame",
            "rgba": "0.95 0.55 0.15 0.50",
        },
        {
            "name": "workbench_apron_back_col",
            "bounds": ((-lx - ap_h, -ly + lw - ov, ap_z0), (-lx + ap_h, ly - lw + ov, top_z0 + ov)),
            "vis_bounds": ((-lx - ap_h, -ly + lw, ap_z0), (-lx + ap_h, ly - lw, top_z0)),
            "part": "frame",
            "rgba": "0.95 0.55 0.15 0.50",
        },
        {
            "name": "workbench_apron_left_col",
            "bounds": ((-lx + lw - ov, ly - ap_h, ap_z0), (lx - lw + ov, ly + ap_h, top_z0 + ov)),
            "vis_bounds": ((-lx + lw, ly - ap_h, ap_z0), (lx - lw, ly + ap_h, top_z0)),
            "part": "frame",
            "rgba": "0.95 0.55 0.15 0.50",
        },
        {
            "name": "workbench_apron_right_col",
            "bounds": ((-lx + lw - ov, -ly - ap_h, ap_z0), (lx - lw + ov, -ly + ap_h, top_z0 + ov)),
            "vis_bounds": ((-lx + lw, -ly - ap_h, ap_z0), (lx - lw, -ly + ap_h, top_z0)),
            "part": "frame",
            "rgba": "0.95 0.55 0.15 0.50",
        },
        # Three lower H-stretcher tie bars (front +X kept open for foot/knee clearance)
        {
            "name": "workbench_stretcher_left_col",
            "bounds": ((-lx + lw - ov, ly - st_h, st_z0), (lx - lw + ov, ly + st_h, st_z1)),
            "vis_bounds": ((-lx + lw, ly - st_h, st_z0), (lx - lw, ly + st_h, st_z1)),
            "part": "frame",
            "rgba": "0.90 0.80 0.15 0.55",
        },
        {
            "name": "workbench_stretcher_right_col",
            "bounds": ((-lx + lw - ov, -ly - st_h, st_z0), (lx - lw + ov, -ly + st_h, st_z1)),
            "vis_bounds": ((-lx + lw, -ly - st_h, st_z0), (lx - lw, -ly + st_h, st_z1)),
            "part": "frame",
            "rgba": "0.90 0.80 0.15 0.55",
        },
        {
            "name": "workbench_stretcher_back_col",
            "bounds": ((-lx - st_h, -ly + lw - ov, st_z0), (-lx + st_h, ly - lw + ov, st_z1)),
            "vis_bounds": ((-lx - st_h, -ly + lw, st_z0), (-lx + st_h, ly - lw, st_z1)),
            "part": "frame",
            "rgba": "0.90 0.80 0.15 0.55",
        },
    ]


VIAL_COL_SPECS: tuple[dict[str, object], ...] = (
    {
        "name": "vial_lower_col",
        "rings": (
            (0.0000, 0.0285),
            (0.0030, 0.0300),
            (0.0380, 0.0300),
        ),
        "rgba": "0.20 0.75 0.35 0.50",
    },
    {
        "name": "vial_upper_col",
        "rings": (
            (0.0365, 0.0294),
            (0.0950, 0.0300),
            (0.1145, 0.0240),
        ),
        "rgba": "0.25 0.55 0.90 0.45",
    },
    {
        "name": "vial_cap_col",
        "rings": (
            (0.1130, 0.0255),
            (0.1380, 0.0255),
            (0.1400, 0.0242),
        ),
        "rgba": "0.90 0.80 0.15 0.55",
    },
)


def _create_beveled_box_bm(
    bm,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    bevel_offset: float,
    bevel_segments: int = 2,
) -> None:
    import bmesh  # type: ignore[import-not-found]

    sub = bmesh.new()
    bmesh.ops.create_cube(sub, size=1.0)
    sx = bounds_max[0] - bounds_min[0]
    sy = bounds_max[1] - bounds_min[1]
    sz = bounds_max[2] - bounds_min[2]
    cx = 0.5 * (bounds_min[0] + bounds_max[0])
    cy = 0.5 * (bounds_min[1] + bounds_max[1])
    cz = 0.5 * (bounds_min[2] + bounds_max[2])
    for v in sub.verts:
        v.co.x = v.co.x * sx + cx
        v.co.y = v.co.y * sy + cy
        v.co.z = v.co.z * sz + cz
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces[:])
    if bevel_offset > 0.0:
        bmesh.ops.bevel(
            sub,
            geom=sub.edges[:],
            offset=bevel_offset,
            segments=bevel_segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.remove_doubles(sub, verts=sub.verts[:], dist=1e-6)
    bmesh.ops.triangulate(sub, faces=sub.faces[:])
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces[:])

    vert_map = {}
    for v in sub.verts:
        vert_map[v.index] = bm.verts.new(v.co.copy())
    for f in sub.faces:
        try:
            bm.faces.new([vert_map[v.index] for v in f.verts])
        except ValueError:
            pass
    sub.free()


def _create_lathe_bm(
    rings: tuple[tuple[float, float], ...],
    radial_segs: int,
    *,
    front_flat_z_range: tuple[float, float] | None = None,
    front_flat_x: float | None = None,
):
    """Build a watertight axisymmetric lathe solid from ordered (z, r) rings."""
    import bmesh  # type: ignore[import-not-found]

    bm = bmesh.new()
    ring_verts: list[list[object]] = []
    for z_val, r_val in rings:
        row = []
        for seg in range(radial_segs):
            theta = (2.0 * math.pi * seg) / radial_segs
            x = r_val * math.cos(theta)
            y = r_val * math.sin(theta)
            if (
                front_flat_z_range is not None
                and front_flat_x is not None
                and front_flat_z_range[0] <= z_val <= front_flat_z_range[1]
                and x > front_flat_x
            ):
                x = front_flat_x
            row.append(bm.verts.new((x, y, z_val)))
        ring_verts.append(row)

    for r_idx in range(len(ring_verts) - 1):
        r0 = ring_verts[r_idx]
        r1 = ring_verts[r_idx + 1]
        for seg in range(radial_segs):
            nxt = (seg + 1) % radial_segs
            bm.faces.new((r0[seg], r0[nxt], r1[nxt], r1[seg]))

    # Bottom cap (outward normal -Z) and top cap (outward normal +Z)
    bm.faces.new(list(reversed(ring_verts[0])))
    bm.faces.new(list(ring_verts[-1]))

    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def _finalize_weighted_normals(obj, crease_deg: float = 35.0) -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for face in bm.faces:
        face.smooth = True
    thresh = math.radians(crease_deg)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > thresh:
            edge.smooth = False
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(crease_deg)
    bpy.context.view_layer.objects.active = obj
    for o in bpy.data.objects:
        o.select_set(o == obj)
    wn = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
    wn.weight = 100
    wn.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=wn.name)


def _export_box_hull_obj(
    out_path: Path,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    header_label: str,
) -> float:
    """Write a clean 8-vertex triangulated convex box hull OBJ and return volume."""
    x0, y0, z0 = bounds_min
    x1, y1, z1 = bounds_max
    verts = (
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    )
    # 12 outward-facing triangles (1-indexed OBJ faces)
    faces = (
        (1, 3, 2),
        (1, 4, 3),
        (5, 6, 7),
        (5, 7, 8),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 4, 8),
        (3, 8, 7),
        (4, 1, 5),
        (4, 5, 8),
    )
    lines = [f"# {header_label}"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for a, b, c in faces:
        lines.append(f"f {a} {b} {c}")
    text = "\n".join(lines) + "\n"
    _assert_clean_text(text, out_path.name)
    out_path.write_text(text, encoding="ascii")
    return max((x1 - x0) * (y1 - y0) * (z1 - z0), 1e-9)


def _export_bm_hull_obj(bm, out_path: Path, header_label: str) -> float:
    """Compute convex hull of a bmesh, verify <=64 verts, write OBJ, return volume."""
    import bmesh  # type: ignore[import-not-found]

    ret = bmesh.ops.convex_hull(bm, input=bm.verts[:])
    geom_interior = ret.get("geom_interior", [])
    geom_unused = ret.get("geom_unused", [])
    del_verts = [g for g in (*geom_interior, *geom_unused) if isinstance(g, bmesh.types.BMVert)]
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    if len(bm.verts) > 64:
        raise AssertionError(
            f"Convex hull {out_path.name} has {len(bm.verts)} vertices (> 64)"
        )

    lines = [f"# {header_label}"]
    vert_idx_map: dict[int, int] = {}
    for idx, v in enumerate(bm.verts, start=1):
        vert_idx_map[v.index] = idx
        lines.append(f"v {v.co.x:.6f} {v.co.y:.6f} {v.co.z:.6f}")
    ref = bm.verts[0].co
    vol6 = 0.0
    for f in bm.faces:
        if len(f.verts) == 3:
            a, b, c = f.verts
            lines.append(
                f"f {vert_idx_map[a.index]} {vert_idx_map[b.index]} {vert_idx_map[c.index]}"
            )
            vol6 += float((a.co - ref).dot((b.co - ref).cross(c.co - ref)))
    text = "\n".join(lines) + "\n"
    _assert_clean_text(text, out_path.name)
    out_path.write_text(text, encoding="ascii")
    return max(abs(vol6) / 6.0, 1e-9)


def _write_workbench_xml(out_dir: Path, col_masses: dict[str, float]) -> Path:
    specs = _workbench_box_specs()
    hz = WORKBENCH_PARAMS["height_z"]
    lines = [
        '<mujoco model="workbench_table">',
        '  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>',
        "",
        "  <default>",
        '    <default class="workbench_table">',
        '      <default class="visual">',
        '        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>',
        "      </default>",
        '      <default class="collision">',
        '        <geom group="3" type="mesh" contype="1" conaffinity="1" condim="4" '
        'friction="0.75 0.02 0.005" solref="0.005 1" solimp="0.95 0.99 0.001" '
        'margin="0" rgba="0.25 0.55 0.90 0.45"/>',
        "      </default>",
        "    </default>",
        "  </default>",
        "",
        "  <asset>",
        '    <texture name="workbench_top_basecolor" type="2d" file="workbench_top_basecolor.png" colorspace="sRGB"/>',
        '    <texture name="workbench_top_roughness" type="2d" file="workbench_top_roughness.png" colorspace="linear"/>',
        '    <texture name="workbench_top_normal" type="2d" file="workbench_top_normal.png" colorspace="linear"/>',
        '    <material name="workbench_top_mat" rgba="1 1 1 1" metallic="0.0" roughness="1.0">',
        '      <layer texture="workbench_top_basecolor" role="rgb"/>',
        '      <layer texture="workbench_top_roughness" role="roughness"/>',
        '      <layer texture="workbench_top_normal" role="normal"/>',
        "    </material>",
        '    <texture name="workbench_frame_basecolor" type="2d" file="workbench_frame_basecolor.png" colorspace="sRGB"/>',
        '    <texture name="workbench_frame_roughness" type="2d" file="workbench_frame_roughness.png" colorspace="linear"/>',
        '    <texture name="workbench_frame_normal" type="2d" file="workbench_frame_normal.png" colorspace="linear"/>',
        '    <material name="workbench_frame_mat" rgba="1 1 1 1" metallic="0.65" roughness="1.0">',
        '      <layer texture="workbench_frame_basecolor" role="rgb"/>',
        '      <layer texture="workbench_frame_roughness" role="roughness"/>',
        '      <layer texture="workbench_frame_normal" role="normal"/>',
        "    </material>",
        '    <mesh name="workbench_top_vis" file="workbench_top_vis.obj" inertia="shell"/>',
        '    <mesh name="workbench_frame_vis" file="workbench_frame_vis.obj" inertia="shell"/>',
    ]
    for sp in specs:
        cname = str(sp["name"])
        lines.append(f'    <mesh name="{cname}" file="{cname}.obj" maxhullvert="64"/>')

    lines.extend(
        [
            "  </asset>",
            "",
            "  <worldbody>",
            '    <body name="workbench_table" childclass="workbench_table" pos="0 0 0" quat="1 0 0 0">',
            '      <geom name="workbench_top_visual" class="visual" mesh="workbench_top_vis" material="workbench_top_mat"/>',
            '      <geom name="workbench_frame_visual" class="visual" mesh="workbench_frame_vis" material="workbench_frame_mat"/>',
        ]
    )
    for sp in specs:
        cname = str(sp["name"])
        rgba = str(sp["rgba"])
        mass_kg = float(col_masses[cname])
        lines.append(
            f'      <geom name="{cname}" class="collision" mesh="{cname}" '
            f'mass="{mass_kg:.6f}" rgba="{rgba}"/>'
        )
    lines.extend(
        [
            f'      <site name="tabletop_surface_site" group="4" type="box" '
            f'pos="0.000000 0.000000 {hz + 0.002:.6f}" size="0.260000 0.430000 0.002000" '
            f'rgba="0.15 0.80 0.85 0.30"/>',
            f'      <site name="tote_zone_site" group="4" type="box" '
            f'pos="0.000000 0.160000 {hz + 0.003:.6f}" size="0.180000 0.130000 0.002000" '
            f'rgba="0.15 0.80 0.85 0.30"/>',
            f'      <site name="prop_zone_site" group="4" type="box" '
            f'pos="0.060000 -0.180000 {hz + 0.003:.6f}" size="0.060000 0.060000 0.002000" '
            f'rgba="0.95 0.25 0.25 0.35"/>',
            "    </body>",
            "  </worldbody>",
            "",
            "  <sensor>",
            '    <subtreecom name="workbench_table_com" body="workbench_table"/>',
            "  </sensor>",
            "</mujoco>",
            "",
        ]
    )
    xml_text = "\n".join(lines)
    _assert_clean_text(xml_text, "workbench_table/model.xml")
    xml_path = out_dir / "model.xml"
    xml_path.write_text(xml_text, encoding="ascii")
    return xml_path


def _write_vial_xml(out_dir: Path, col_masses: dict[str, float]) -> Path:
    hz = VIAL_PARAMS["height_z"]
    lines = [
        '<mujoco model="calibration_vial">',
        '  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>',
        "",
        "  <default>",
        '    <default class="calibration_vial">',
        '      <default class="visual">',
        '        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>',
        "      </default>",
        '      <default class="collision">',
        '        <geom group="3" type="mesh" contype="1" conaffinity="1" condim="6" '
        'friction="0.85 0.02 0.005" solref="0.004 1" solimp="0.95 0.99 0.001" '
        'margin="0" rgba="0.25 0.55 0.90 0.45"/>',
        "      </default>",
        "    </default>",
        "  </default>",
        "",
        "  <asset>",
        '    <texture name="vial_body_basecolor" type="2d" file="vial_body_basecolor.png" colorspace="sRGB"/>',
        '    <texture name="vial_body_roughness" type="2d" file="vial_body_roughness.png" colorspace="linear"/>',
        '    <texture name="vial_body_normal" type="2d" file="vial_body_normal.png" colorspace="linear"/>',
        '    <material name="vial_body_mat" rgba="1 1 1 1" metallic="0.0" roughness="1.0">',
        '      <layer texture="vial_body_basecolor" role="rgb"/>',
        '      <layer texture="vial_body_roughness" role="roughness"/>',
        '      <layer texture="vial_body_normal" role="normal"/>',
        "    </material>",
        '    <texture name="vial_cap_basecolor" type="2d" file="vial_cap_basecolor.png" colorspace="sRGB"/>',
        '    <texture name="vial_cap_roughness" type="2d" file="vial_cap_roughness.png" colorspace="linear"/>',
        '    <texture name="vial_cap_normal" type="2d" file="vial_cap_normal.png" colorspace="linear"/>',
        '    <material name="vial_cap_mat" rgba="1 1 1 1" metallic="0.35" roughness="1.0">',
        '      <layer texture="vial_cap_basecolor" role="rgb"/>',
        '      <layer texture="vial_cap_roughness" role="roughness"/>',
        '      <layer texture="vial_cap_normal" role="normal"/>',
        "    </material>",
        '    <mesh name="vial_body_vis" file="vial_body_vis.obj" inertia="shell"/>',
        '    <mesh name="vial_cap_vis" file="vial_cap_vis.obj" inertia="shell"/>',
    ]
    for sp in VIAL_COL_SPECS:
        cname = str(sp["name"])
        lines.append(f'    <mesh name="{cname}" file="{cname}.obj" maxhullvert="64"/>')

    lines.extend(
        [
            "  </asset>",
            "",
            "  <worldbody>",
            '    <body name="calibration_vial" childclass="calibration_vial" pos="0 0 0" quat="1 0 0 0">',
            '      <geom name="vial_body_visual" class="visual" mesh="vial_body_vis" material="vial_body_mat"/>',
            '      <geom name="vial_cap_visual" class="visual" mesh="vial_cap_vis" material="vial_cap_mat"/>',
        ]
    )
    for sp in VIAL_COL_SPECS:
        cname = str(sp["name"])
        rgba = str(sp["rgba"])
        mass_kg = float(col_masses[cname])
        lines.append(
            f'      <geom name="{cname}" class="collision" mesh="{cname}" '
            f'mass="{mass_kg:.6f}" rgba="{rgba}"/>'
        )
    lines.extend(
        [
            '      <site name="grasp_grip_site" group="4" type="cylinder" '
            'pos="0.000000 0.000000 0.066000" size="0.030000 0.028000" '
            'rgba="0.95 0.25 0.25 0.35"/>',
            f'      <site name="cap_top_site" group="4" type="cylinder" '
            f'pos="0.000000 0.000000 {hz:.6f}" size="0.024000 0.002000" '
            f'rgba="0.15 0.80 0.85 0.30"/>',
            "    </body>",
            "  </worldbody>",
            "",
            "  <sensor>",
            '    <subtreecom name="calibration_vial_com" body="calibration_vial"/>',
            "  </sensor>",
            "</mujoco>",
            "",
        ]
    )
    xml_text = "\n".join(lines)
    _assert_clean_text(xml_text, "calibration_vial/model.xml")
    xml_path = out_dir / "model.xml"
    xml_path.write_text(xml_text, encoding="ascii")
    return xml_path


def _build_workbench_in_blender(out_dir: Path) -> None:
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
    specs = _workbench_box_specs()

    # 1. Build beveled laminated worktop visual mesh
    bm_top = bmesh.new()
    top_spec = specs[0]
    bmin, bmax = top_spec["vis_bounds"]  # type: ignore[misc]
    _create_beveled_box_bm(
        bm_top,
        bmin,
        bmax,
        bevel_offset=WORKBENCH_PARAMS["bevel_top"],
        bevel_segments=2,
    )
    top_mesh = bpy.data.meshes.new("workbench_top_vis")
    bm_top.to_mesh(top_mesh)
    bm_top.free()
    top_obj = bpy.data.objects.new("workbench_top_vis", top_mesh)
    bpy.context.scene.collection.objects.link(top_obj)
    _finalize_weighted_normals(top_obj, crease_deg=35.0)

    # 2. Build beveled powder-coated steel tubular frame visual mesh
    bm_frame = bmesh.new()
    for sp in specs[1:]:
        vb_min, vb_max = sp["vis_bounds"]  # type: ignore[misc]
        _create_beveled_box_bm(
            bm_frame,
            vb_min,
            vb_max,
            bevel_offset=WORKBENCH_PARAMS["bevel_frame"],
            bevel_segments=2,
        )
    frame_mesh = bpy.data.meshes.new("workbench_frame_vis")
    bm_frame.to_mesh(frame_mesh)
    bm_frame.free()
    frame_obj = bpy.data.objects.new("workbench_frame_vis", frame_mesh)
    bpy.context.scene.collection.objects.link(frame_obj)
    # Clamp resting feet strictly to z = 0.000000
    min_z = min(v.co.z for v in frame_obj.data.vertices)
    if abs(min_z) > 1e-7:
        for v in frame_obj.data.vertices:
            v.co.z -= min_z
        frame_obj.data.update()
    _finalize_weighted_normals(frame_obj, crease_deg=35.0)

    # 3. UV unwrap and bake PBR maps (256x256 for compact repo footprint)
    bmu.smart_uv_project([top_obj], angle_limit_deg=66.0, island_margin=0.015)
    bmu.smart_uv_project([frame_obj], angle_limit_deg=66.0, island_margin=0.015)

    bmu.assign_pbr_material(
        [top_obj],
        name="workbench_top_mat",
        base_color_srgb=(194, 182, 162),
        roughness=0.58,
        metallic=0.0,
        bump_height_mm=0.06,
        bump_scale=280.0,
    )
    bmu.assign_pbr_material(
        [frame_obj],
        name="workbench_frame_mat",
        base_color_srgb=(62, 68, 76),
        roughness=0.42,
        metallic=0.65,
        bump_height_mm=0.05,
        bump_scale=420.0,
    )
    baked = bmu.bake_pbr_maps(
        str(textures_dir),
        material_groups={
            "workbench_top": [top_obj],
            "workbench_frame": [frame_obj],
        },
        resolution=TEXTURE_RES,
        samples=4,
    )
    for key in ("workbench_top", "workbench_frame"):
        metallic_png = Path(baked[key]["metallic"])
        if metallic_png.exists():
            metallic_png.unlink()

    # 4. Export visual meshes
    top_vis_path = meshes_dir / "workbench_top_vis.obj"
    frame_vis_path = meshes_dir / "workbench_frame_vis.obj"
    bmu.finalize_and_export_obj(top_obj, str(top_vis_path), crease_deg=None, ensure_uvs=True)
    bmu.finalize_and_export_obj(frame_obj, str(frame_vis_path), crease_deg=None, ensure_uvs=True)
    _sanitize_obj_file(top_vis_path, "workbench_table workbench_top_vis")
    _sanitize_obj_file(frame_vis_path, "workbench_table workbench_frame_vis")

    # 5. Export 12 hand-authored 8-vertex convex collision hulls
    hull_vols: dict[str, float] = {}
    for sp in specs:
        cname = str(sp["name"])
        cmin, cmax = sp["bounds"]  # type: ignore[misc]
        col_path = meshes_dir / f"{cname}.obj"
        hull_vols[cname] = _export_box_hull_obj(
            col_path, cmin, cmax, f"workbench_table {cname}"
        )

    total_vol = sum(hull_vols.values())
    col_masses = {
        cname: WORKBENCH_TOTAL_MASS_KG * (vol / total_vol)
        for cname, vol in hull_vols.items()
    }
    _write_workbench_xml(out_dir, col_masses)


def _build_vial_in_blender(out_dir: Path) -> None:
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
    p = VIAL_PARAMS
    segs = int(p["radial_segs"])
    col_segs = int(p["col_radial_segs"])
    r_out = p["outer_r"]
    r_grip = p["grip_r"]
    r_neck = p["neck_r"]
    r_cap = p["cap_r"]
    hz = p["height_z"]
    cap_z0 = p["cap_z_lo"]

    # 1. Build ergonomic inert sample vessel body (flat resting base at z=0.000)
    body_rings = (
        (0.0000, r_out - 0.0018),
        (0.0022, r_out),
        (0.0320, r_out),
        (0.0420, r_grip),
        (0.0880, r_grip),
        (0.0970, r_out),
        (0.1040, r_out - 0.0015),
        (0.1120, r_neck),
        (0.1160, r_neck),
    )
    bm_body = _create_lathe_bm(
        body_rings,
        segs,
        front_flat_z_range=(0.040, 0.090),
        front_flat_x=r_grip - 0.0008,
    )
    body_mesh = bpy.data.meshes.new("vial_body_vis")
    bm_body.to_mesh(body_mesh)
    bm_body.free()
    body_obj = bpy.data.objects.new("vial_body_vis", body_mesh)
    bpy.context.scene.collection.objects.link(body_obj)
    min_z = min(v.co.z for v in body_obj.data.vertices)
    if abs(min_z) > 1e-7:
        for v in body_obj.data.vertices:
            v.co.z -= min_z
        body_obj.data.update()
    _finalize_weighted_normals(body_obj, crease_deg=32.0)

    # 2. Build anodized screw cap (flat chamfered top at z=0.140)
    cap_rings = (
        (cap_z0, r_cap - 0.0012),
        (cap_z0 + 0.0018, r_cap),
        (hz - 0.0022, r_cap),
        (hz, r_cap - 0.0018),
    )
    bm_cap = _create_lathe_bm(cap_rings, segs)
    cap_mesh = bpy.data.meshes.new("vial_cap_vis")
    bm_cap.to_mesh(cap_mesh)
    bm_cap.free()
    cap_obj = bpy.data.objects.new("vial_cap_vis", cap_mesh)
    bpy.context.scene.collection.objects.link(cap_obj)
    _finalize_weighted_normals(cap_obj, crease_deg=32.0)

    # 3. UV unwrap and bake PBR maps
    bmu.smart_uv_project([body_obj], angle_limit_deg=66.0, island_margin=0.015)
    bmu.smart_uv_project([cap_obj], angle_limit_deg=66.0, island_margin=0.015)

    bmu.assign_pbr_material(
        [body_obj],
        name="vial_body_mat",
        base_color_srgb=(218, 224, 230),
        roughness=0.38,
        metallic=0.0,
        bump_height_mm=0.04,
        bump_scale=380.0,
    )
    bmu.assign_pbr_material(
        [cap_obj],
        name="vial_cap_mat",
        base_color_srgb=(44, 122, 138),
        roughness=0.34,
        metallic=0.35,
        bump_height_mm=0.05,
        bump_scale=460.0,
    )
    baked = bmu.bake_pbr_maps(
        str(textures_dir),
        material_groups={
            "vial_body": [body_obj],
            "vial_cap": [cap_obj],
        },
        resolution=TEXTURE_RES,
        samples=4,
    )
    for key in ("vial_body", "vial_cap"):
        metallic_png = Path(baked[key]["metallic"])
        if metallic_png.exists():
            metallic_png.unlink()

    # 4. Export visual meshes
    body_vis_path = meshes_dir / "vial_body_vis.obj"
    cap_vis_path = meshes_dir / "vial_cap_vis.obj"
    bmu.finalize_and_export_obj(body_obj, str(body_vis_path), crease_deg=None, ensure_uvs=True)
    bmu.finalize_and_export_obj(cap_obj, str(cap_vis_path), crease_deg=None, ensure_uvs=True)
    _sanitize_obj_file(body_vis_path, "calibration_vial vial_body_vis")
    _sanitize_obj_file(cap_vis_path, "calibration_vial vial_cap_vis")

    # 5. Export 3 coaxial <=64-vertex convex collision hulls
    hull_vols: dict[str, float] = {}
    for sp in VIAL_COL_SPECS:
        cname = str(sp["name"])
        rings = sp["rings"]  # type: ignore[assignment]
        bm_col = _create_lathe_bm(rings, col_segs)
        col_path = meshes_dir / f"{cname}.obj"
        hull_vols[cname] = _export_bm_hull_obj(bm_col, col_path, f"calibration_vial {cname}")
        bm_col.free()

    total_vol = sum(hull_vols.values())
    col_masses = {
        cname: VIAL_TOTAL_MASS_KG * (vol / total_vol)
        for cname, vol in hull_vols.items()
    }
    _write_vial_xml(out_dir, col_masses)


def _finalize_asset_with_abu(asset: str, out_dir: Path) -> dict[str, object]:
    import mujoco  # type: ignore[import-not-found]

    scripts_dir = _find_robotics_scripts_dir()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import asset_build_utils as abu  # type: ignore[import-not-found]

    if asset == "workbench_table":
        col_specs = _workbench_box_specs()
        col_names = [f"{sp['name']}.obj" for sp in col_specs]
        target_mass = WORKBENCH_TOTAL_MASS_KG
        write_xml_fn = _write_workbench_xml
    elif asset == "calibration_vial":
        col_names = [f"{sp['name']}.obj" for sp in VIAL_COL_SPECS]
        target_mass = VIAL_TOTAL_MASS_KG
        write_xml_fn = _write_vial_xml
    else:
        raise ValueError(f"Unsupported asset {asset!r}")

    masses_raw = abu.compute_volume_weighted_hull_masses(
        str(out_dir / "meshes"),
        col_names,
        target_mass,
    )
    col_masses = {fname[:-4]: float(mass) for fname, mass in masses_raw.items()}
    xml_path = write_xml_fn(out_dir, col_masses)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    total_mass = float(model.body_mass[1:].sum())
    if abs(total_mass - target_mass) > 1e-4:
        raise AssertionError(f"{asset}: expected {target_mass} kg, compiled {total_mass:.6f} kg")

    return {
        "status": "built",
        "model": asset,
        "out_dir": xml_path.parent.relative_to(REPO_ROOT).as_posix()
        if xml_path.is_relative_to(REPO_ROOT)
        else xml_path.parent.name,
        "n_collision_hulls": len(col_names),
        "total_mass_kg": round(total_mass, 6),
    }


def _build_in_blender(asset: str, out_root: Path) -> None:
    targets = ("workbench_table", "calibration_vial") if asset == "all" else (asset,)
    for name in targets:
        dest = out_root / name
        if name == "workbench_table":
            _build_workbench_in_blender(dest)
        elif name == "calibration_vial":
            _build_vial_in_blender(dest)
        else:
            raise ValueError(f"Unsupported asset {name!r}")

    uv_bin = shutil.which("uv")
    if uv_bin:
        subprocess.run(
            [
                uv_bin,
                "run",
                "--no-project",
                str(Path(__file__).resolve()),
                "--finalize-masses",
                "--asset",
                asset,
                "--out-root",
                str(out_root),
            ],
            check=True,
        )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        choices=("workbench_table", "calibration_vial", "all"),
        default="all",
        help="Asset(s) to build (default: all).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=ASSETS_ROOT,
        help="Parent directory containing asset subdirectories (default: robots/anthro-01/assets).",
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
        argv = []

    args = _parse_args(argv)
    out_root = args.out_root.resolve()

    if args.finalize_masses:
        targets = ("workbench_table", "calibration_vial") if args.asset == "all" else (args.asset,)
        results = [_finalize_asset_with_abu(name, out_root / name) for name in targets]
        print(json.dumps(results, indent=2, sort_keys=True))
        return 0

    try:
        import bpy  # type: ignore[import-not-found]  # noqa: F401
        in_blender = True
    except ImportError:
        in_blender = False

    if in_blender:
        _build_in_blender(args.asset, out_root)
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
            "--asset",
            args.asset,
            "--out-root",
            str(out_root),
        ],
        env=env,
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
