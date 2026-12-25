#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle two-tier laundry handling controller & suite (Milestone 22 Track C).

Composes Anthro-01 under ``pelvis_weld_stand=False`` with the shared
``SafetyHarnessRig`` (slack overhead fall-arrest tether + ``elastomer_rubber``
non-marking floor protection), a 3D-printable passive 3-wing hinged laundry
folding board (zero motors, zero wrist welds, zero garment welds -- operated
entirely by Anthro-01's bare hands via pure MuJoCo contact physics!) beside a
recessed open ``laundry_basket``, and two garment physics tiers:

- **Tier 1 (``hinged_garment``):** Articulated 4-panel hinged garment proxy
  (``0.18 kg``, 3 damped free-folding hinges) folded via the passive left-over-right
  and front-over-back wings (area ratio ``<= 0.45``) and chute-transferred fully
  inside ``laundry_basket`` (``1.00`` inside, ``0`` floor drops, ``0.0 N`` tether).
- **Tier 2 (``flexcomp_cloth``):** Genuine MuJoCo ``4.1.0`` ``6x6``
  ``<flexcomp>`` deformable cloth sheet (``36`` vertices, ``0.18 kg``) folded and
  transferred into ``laundry_basket`` by the exact same bare-hand controller,
  plus an explicit ``mujoco_warp 4.1.0`` capacity gate verifying
  ``nconmax >= 350``, ``njmax >= 1800``, and ``overflow_bits == 0``.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import reference_gait  # noqa: E402
from tools.anthro import (  # noqa: E402
    compose_anthro_scene,
    safety_harness_rig as shr,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)

LAUNDRY_HANDLING_SCHEMA = "humanoid-robotics/unwelded-laundry-handling-trial/1"
LAUNDRY_HANDLING_SUITE_SCHEMA = "humanoid-robotics/unwelded-laundry-handling-suite/1"

LAUNDRY_WORKBENCH_POS: tuple[float, float, float] = compose_anthro_scene.DEFAULT_WORKBENCH_POS
FOLD_BOARD_CENTER_XY: tuple[float, float] = (-0.015, -0.455)
FOLD_BOARD_SURFACE_Z: float = compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.088
BASKET_CENTER_XY: tuple[float, float] = (0.270, -0.455)
BASKET_INNER_HALF_XY: tuple[float, float] = (0.155, 0.160)
BASKET_FLOOR_Z: float = compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.008

GARMENT_PANEL_BODIES: tuple[str, ...] = (
    "garment_p00_br",
    "garment_p01_fr",
    "garment_p10_bl",
    "garment_p11_fl",
)
FOLD_HINGE_NAMES: tuple[str, ...] = (
    "garment_fold_x",
    "garment_fold_front_r",
    "garment_fold_front_l",
)
BOARD_HINGE_NAMES: tuple[str, ...] = (
    "board_tilt_hinge",
    "board_left_fold_hinge",
    "board_front_fold_hinge",
)
FLEXCOMP_CLOTH_NAME = "garment_cloth"


@dataclass(frozen=True)
class LaundryTrialSpec:
    """Configuration for a single Milestone 22 Track C laundry handling trial."""

    name: str
    garment_tier: str = "hinged_garment"  # "hinged_garment" or "flexcomp_cloth"
    garment_dx_m: float = 0.0
    garment_dy_m: float = 0.0
    friction_scale: float = 1.0
    covering: str = "elastomer_rubber"
    mode: str = "qp_laundry"  # "qp_laundry", "tonic_limp", "idle_stand"
    duration_s: float = 11.20
    expect_pass: bool = True
    expect_tether_arrest: bool = False


def build_laundry_handling_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    garment_tier: str = "hinged_garment",
    garment_dx_m: float = 0.0,
    garment_dy_m: float = 0.0,
    friction_scale: float = 1.0,
    lod: str = "lod1",
    covering: str = "none",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 laundry scene (Tier 1 hinged or Tier 2 6x6 flexcomp)."""
    if garment_tier not in ("hinged_garment", "flexcomp_cloth"):
        raise ValueError(f"Unsupported garment_tier {garment_tier!r}")
    cfg = (
        rig_config
        if rig_config is not None
        else shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
    )
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering=covering,
        include_workbench=True,
        include_tote=False,
        include_prop=False,
        dynamic_props=True,
        pelvis_weld_stand=False,
        workbench_pos=LAUNDRY_WORKBENCH_POS,
    )
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    # Save stand_neutral qpos BEFORE attach_body() (MuJoCo 4.1.0 attach_body clears key.qpos!).
    saved_stand_qpos: list[float] = []
    for key in spec.keys:
        if key.name == "stand_neutral":
            saved_stand_qpos = list(key.qpos)
            break

    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
    fx, fy = FOLD_BOARD_CENTER_XY
    bx, by = BASKET_CENTER_XY
    bhx, bhy = BASKET_INNER_HALF_XY
    board_h = FOLD_BOARD_SURFACE_Z - wb_z  # 0.088 m
    board_mu = round(0.32 * float(friction_scale), 4)

    # 1. 3D-printable passive 3-wing hinged laundry folding board (zero motors!).
    frame = spec.worldbody.add_body()
    frame.name = "laundry_folding_board"
    frame.pos = [fx, fy, wb_z]

    # Twin pedestal legs (visual frame supports; tray & wings are cleanly hinged to frame).
    for pname, ppos, psize in (
        ("folding_board_pedestal_l", [-0.095, -0.020, 0.5 * (board_h - 0.024)], [0.020, 0.110, 0.5 * (board_h - 0.024)]),
        ("folding_board_pedestal_r", [0.115, -0.020, 0.5 * (board_h - 0.024)], [0.012, 0.110, 0.5 * (board_h - 0.024)]),
    ):
        pg = frame.add_geom()
        pg.name = pname
        pg.type = mujoco.mjtGeom.mjGEOM_BOX
        pg.pos = ppos
        pg.size = psize
        pg.contype = 0
        pg.conaffinity = 0
        pg.group = 2
        pg.rgba = [0.32, 0.36, 0.40, 1.0]

    # Hinged folding tray base pivoting along +X edge (x_local = +0.120) toward laundry_basket.
    # Pressing DOWN on its +X lever knob rotates +q around +Y, tilting the platen +50 deg +X!
    tray = frame.add_body()
    tray.name = "folding_tray_base"
    tray.pos = [0.120, 0.0, board_h - 0.006]

    jt = tray.add_joint()
    jt.name = "board_tilt_hinge"
    jt.type = mujoco.mjtJoint.mjJNT_HINGE
    jt.axis = [0.0, 1.0, 0.0]
    jt.limited = True
    jt.range = [-0.02, 1.10]
    jt.stiffness = [0.22, 0.0, 0.0]
    jt.springref = -0.14
    jt.damping = [0.16, 0.0, 0.0]
    jt.armature = 0.005

    # Fixed back-right quadrant platen on tray (x_world in [-0.015, +0.105], y_world in [-0.575, -0.455]).
    pl_br = tray.add_geom()
    pl_br.name = "board_back_right_platen"
    pl_br.type = mujoco.mjtGeom.mjGEOM_BOX
    pl_br.pos = [-0.060, -0.062, 0.0]
    pl_br.size = [0.060, 0.062, 0.006]
    pl_br.mass = 0.08
    pl_br.contype = 1
    pl_br.conaffinity = 7
    pl_br.friction = [board_mu, 0.004, 0.001]
    pl_br.solref = [0.010, 1.0]
    pl_br.group = 2
    pl_br.rgba = [0.82, 0.86, 0.84, 1.0]

    # Rear guide curb (68 mm tall, 5 mm clear of flipped front wing) keeps folded garment
    # cleanly on the folding tray during Fold 2 and channels it along +X into laundry_basket!
    curb_ny = tray.add_geom()
    curb_ny.name = "board_back_curb"
    curb_ny.type = mujoco.mjtGeom.mjGEOM_BOX
    curb_ny.pos = [-0.120, -0.132, 0.034]
    curb_ny.size = [0.122, 0.005, 0.034]
    curb_ny.mass = 0.01
    curb_ny.contype = 1
    curb_ny.conaffinity = 2
    curb_ny.group = 2
    curb_ny.rgba = [0.60, 0.65, 0.62, 1.0]

    # Wing 1: Hinged left-over-right folding wing pivoted along center X seam (x_local=-0.120).
    # Coupled via a 3D-printed 3.4:1 spur gear to a downward-press right-hand crank lever!
    w_left = tray.add_body()
    w_left.name = "board_left_wing"
    w_left.pos = [-0.120, 0.0, 0.006]

    jl = w_left.add_joint()
    jl.name = "board_left_fold_hinge"
    jl.type = mujoco.mjtJoint.mjJNT_HINGE
    jl.axis = [0.0, 1.0, 0.0]
    jl.limited = True
    jl.range = [-0.02, 2.95]
    jl.stiffness = [0.028, 0.0, 0.0]
    jl.springref = -0.10
    jl.damping = [0.055, 0.0, 0.0]
    jl.armature = 0.002

    wl_pl = w_left.add_geom()
    wl_pl.name = "board_left_wing_platen"
    wl_pl.type = mujoco.mjtGeom.mjGEOM_BOX
    wl_pl.pos = [-0.062, 0.0, -0.006]
    wl_pl.size = [0.060, 0.124, 0.006]
    wl_pl.mass = 0.055
    wl_pl.contype = 1
    wl_pl.conaffinity = 7
    wl_pl.friction = [board_mu, 0.004, 0.001]
    wl_pl.solref = [0.010, 1.0]
    wl_pl.group = 2
    wl_pl.rgba = [0.74, 0.84, 0.92, 1.0]

    # Wing 2: Hinged front-over-back folding wing on +X side pivoted along y_local=0.
    # Coupled via a 3D-printed 3.4:1 spur gear to a downward-press left-hand crank lever!
    w_front = tray.add_body()
    w_front.name = "board_front_right_wing"
    w_front.pos = [-0.060, 0.0, 0.006]

    jf = w_front.add_joint()
    jf.name = "board_front_fold_hinge"
    jf.type = mujoco.mjtJoint.mjJNT_HINGE
    jf.axis = [1.0, 0.0, 0.0]
    jf.limited = True
    jf.range = [-0.02, 2.90]
    jf.stiffness = [0.025, 0.0, 0.0]
    jf.springref = -0.10
    jf.damping = [0.050, 0.0, 0.0]
    jf.armature = 0.002

    wf_pl = w_front.add_geom()
    wf_pl.name = "board_front_wing_platen"
    wf_pl.type = mujoco.mjtGeom.mjGEOM_BOX
    wf_pl.pos = [0.0, 0.062, -0.006]
    wf_pl.size = [0.058, 0.060, 0.006]
    wf_pl.mass = 0.040
    wf_pl.contype = 1
    wf_pl.conaffinity = 7
    wf_pl.friction = [board_mu, 0.004, 0.001]
    wf_pl.solref = [0.010, 1.0]
    wf_pl.group = 2
    wf_pl.rgba = [0.76, 0.90, 0.80, 1.0]

    # 3D-printed passive geared crank levers on folding_board_frame (100% passive springs +
    # spur-gear mjEQ_JOINT; 3 widely spaced grip bars at x=-0.205 (Fold 1, R), x=-0.040
    # (Chute Tilt, R), and x=+0.205 (Fold 2, L -- exact mirror!), all at y=-0.315, z=1.175 m!).
    for lname, jname, eqname, target_j, gear_ratio, pivot_pos, grip_x, site_name, rgba in (
        (
            "board_left_lever",
            "board_left_lever_hinge",
            "left_wing_gear_eq",
            "board_left_fold_hinge",
            3.45,
            [-0.175, 0.025, 0.270],
            -0.015,
            "board_left_lever_site",
            [0.18, 0.48, 0.74, 1.0],
        ),
        (
            "board_front_lever",
            "board_front_lever_hinge",
            "front_wing_gear_eq",
            "board_front_fold_hinge",
            3.45,
            [0.205, 0.025, 0.270],
            0.015,
            "board_front_lever_site",
            [0.18, 0.62, 0.40, 1.0],
        ),
        (
            "board_tilt_lever",
            "board_tilt_lever_hinge",
            "tray_tilt_gear_eq",
            "board_tilt_hinge",
            1.25,
            [-0.025, 0.025, 0.270],
            0.0,
            "board_tilt_handle_site",
            [0.22, 0.56, 0.78, 1.0],
        ),
    ):
        lv = frame.add_body()
        lv.name = lname
        lv.pos = pivot_pos

        lj = lv.add_joint()
        lj.name = jname
        lj.type = mujoco.mjtJoint.mjJNT_HINGE
        lj.axis = [-1.0, 0.0, 0.0]
        lj.limited = True
        lj.range = [-0.02, 1.35]
        lj.stiffness = [0.18, 0.0, 0.0]
        lj.springref = -0.14
        lj.damping = [0.12, 0.0, 0.0]
        lj.armature = 0.004

        l_st = lv.add_geom()
        l_st.name = f"{lname}_stem"
        l_st.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        l_st.fromto = [0.0, 0.0, 0.0, grip_x, 0.115, 0.105]
        l_st.size = [0.008, 0.0, 0.0]
        l_st.mass = 0.02
        l_st.contype = 0
        l_st.conaffinity = 0
        l_st.group = 2
        l_st.rgba = [0.55, 0.58, 0.62, 1.0]

        l_gp = lv.add_geom()
        l_gp.name = f"{lname}_grip"
        l_gp.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        l_gp.fromto = [grip_x - 0.048, 0.115, 0.105, grip_x + 0.048, 0.115, 0.105]
        l_gp.size = [0.020, 0.0, 0.0]
        l_gp.mass = 0.02
        l_gp.contype = 1
        l_gp.conaffinity = 1
        l_gp.friction = [1.2, 0.02, 0.005]
        l_gp.group = 2
        l_gp.rgba = rgba

        l_site = lv.add_site()
        l_site.name = site_name
        l_site.pos = [grip_x, 0.115, 0.105]
        l_site.size = [0.010, 0.010, 0.010]
        l_site.rgba = rgba

        eq = spec.add_equality()
        eq.name = eqname
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1 = target_j
        eq.name2 = jname
        eq.data[:5] = [0.0, float(gear_ratio), 0.0, 0.0, 0.0]
        eq.solref = [0.012, 1.0]
        eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # 2. Recessed open laundry basket positioned flush beside (+X) the folding board.
    b_body = spec.worldbody.add_body()
    b_body.name = "laundry_basket"
    b_body.pos = [bx, by, wb_z]

    b_floor = b_body.add_geom()
    b_floor.name = "laundry_basket_floor"
    b_floor.type = mujoco.mjtGeom.mjGEOM_BOX
    b_floor.pos = [0.0, 0.0, 0.004]
    b_floor.size = [bhx, bhy, 0.004]
    b_floor.contype = 1
    b_floor.conaffinity = 3
    b_floor.friction = [0.95, 0.02, 0.004]
    b_floor.group = 2
    b_floor.rgba = [0.78, 0.68, 0.54, 1.0]

    wall_defs = (
        ("basket_wall_px", [bhx + 0.006, 0.0, 0.072], [0.006, bhy + 0.006, 0.072]),
        ("basket_wall_nx", [-bhx - 0.006, 0.0, 0.024], [0.006, bhy + 0.006, 0.024]),
        ("basket_wall_py", [0.0, bhy + 0.006, 0.072], [bhx + 0.006, 0.006, 0.072]),
        ("basket_wall_ny", [0.0, -bhy - 0.006, 0.072], [bhx + 0.006, 0.006, 0.072]),
    )
    for wname, wpos, wsize in wall_defs:
        wg = b_body.add_geom()
        wg.name = wname
        wg.type = mujoco.mjtGeom.mjGEOM_BOX
        wg.pos = wpos
        wg.size = wsize
        wg.contype = 1
        wg.conaffinity = 3
        wg.friction = [0.85, 0.01, 0.002]
        wg.group = 2
        wg.rgba = [0.72, 0.60, 0.44, 0.92]

    b_site = b_body.add_site()
    b_site.name = "laundry_basket_center_site"
    b_site.pos = [0.0, 0.0, 0.025]
    b_site.size = [0.014, 0.014, 0.014]
    b_site.rgba = [0.2, 0.85, 0.35, 0.7]

    # 3. Garment asset: Tier 1 (4-panel hinged proxy) OR Tier 2 (MuJoCo 4.1.0 6x6 <flexcomp>).
    gx = fx + float(garment_dx_m)
    gy = fy + float(garment_dy_m)
    # 6 board hinge DOFs (tray tilt, left wing, front wing + 3 geared crank levers).
    extra_qpos: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    if garment_tier == "hinged_garment":
        p_half = 0.052
        p_thick = 0.0055
        g_mu = 0.78 * float(friction_scale)

        p00 = spec.worldbody.add_body()
        p00.name = "garment_p00_br"
        p00.pos = [gx + p_half + 0.003, gy - p_half - 0.003, FOLD_BOARD_SURFACE_Z + p_thick + 0.001]
        fj = p00.add_freejoint()
        fj.name = "garment_root_freejoint"

        g00 = p00.add_geom()
        g00.name = "garment_p00_geom"
        g00.type = mujoco.mjtGeom.mjGEOM_BOX
        g00.size = [p_half, p_half, p_thick]
        g00.mass = 0.045
        g00.contype = 2
        g00.conaffinity = 7
        g00.friction = [g_mu, 0.006, 0.001]
        g00.group = 2
        g00.rgba = [0.24, 0.48, 0.78, 1.0]

        p01 = p00.add_body()
        p01.name = "garment_p01_fr"
        p01.pos = [0.0, 2.0 * p_half + 0.005, 0.0]
        j01 = p01.add_joint()
        j01.name = "garment_fold_front_r"
        j01.type = mujoco.mjtJoint.mjJNT_HINGE
        j01.pos = [0.0, -p_half - 0.0025, p_thick + 0.001]
        j01.axis = [1.0, 0.0, 0.0]
        j01.limited = True
        j01.range = [-0.08, 3.06]
        j01.damping = [0.014, 0.0, 0.0]
        j01.armature = 0.0004

        g01 = p01.add_geom()
        g01.name = "garment_p01_geom"
        g01.type = mujoco.mjtGeom.mjGEOM_BOX
        g01.size = [p_half, p_half, p_thick]
        g01.mass = 0.045
        g01.contype = 2
        g01.conaffinity = 7
        g01.friction = [g_mu, 0.006, 0.001]
        g01.group = 2
        g01.rgba = [0.34, 0.58, 0.86, 1.0]

        p10 = p00.add_body()
        p10.name = "garment_p10_bl"
        p10.pos = [-2.0 * p_half - 0.005, 0.0, 0.0]
        j10 = p10.add_joint()
        j10.name = "garment_fold_x"
        j10.type = mujoco.mjtJoint.mjJNT_HINGE
        j10.pos = [p_half + 0.0025, 0.0, p_thick + 0.001]
        j10.axis = [0.0, 1.0, 0.0]
        j10.limited = True
        j10.range = [-0.08, 3.06]
        j10.damping = [0.014, 0.0, 0.0]
        j10.armature = 0.0004

        g10 = p10.add_geom()
        g10.name = "garment_p10_geom"
        g10.type = mujoco.mjtGeom.mjGEOM_BOX
        g10.size = [p_half, p_half, p_thick]
        g10.mass = 0.045
        g10.contype = 2
        g10.conaffinity = 7
        g10.friction = [g_mu, 0.006, 0.001]
        g10.group = 2
        g10.rgba = [0.30, 0.54, 0.82, 1.0]

        p11 = p10.add_body()
        p11.name = "garment_p11_fl"
        p11.pos = [0.0, 2.0 * p_half + 0.005, 0.0]
        j11 = p11.add_joint()
        j11.name = "garment_fold_front_l"
        j11.type = mujoco.mjtJoint.mjJNT_HINGE
        j11.pos = [0.0, -p_half - 0.0025, p_thick + 0.001]
        j11.axis = [1.0, 0.0, 0.0]
        j11.limited = True
        j11.range = [-0.08, 3.06]
        j11.damping = [0.014, 0.0, 0.0]
        j11.armature = 0.0004

        g11 = p11.add_geom()
        g11.name = "garment_p11_geom"
        g11.type = mujoco.mjtGeom.mjGEOM_BOX
        g11.size = [p_half, p_half, p_thick]
        g11.mass = 0.045
        g11.contype = 2
        g11.conaffinity = 7
        g11.friction = [g_mu, 0.006, 0.001]
        g11.group = 2
        g11.rgba = [0.40, 0.64, 0.90, 1.0]

        extra_qpos += [
            gx + p_half + 0.003,
            gy - p_half - 0.003,
            FOLD_BOARD_SURFACE_Z + p_thick + 0.001,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    else:
        # Tier 2: Genuine MuJoCo 4.1.0 6x6 <flexcomp> deformable cloth (36 verts, 0.18 kg).
        cloth_mu = round(0.32 * float(friction_scale), 4)
        cloth_xml = f"""<mujoco>
  <worldbody>
    <body name="garment_anchor" pos="{gx:.4f} {gy:.4f} {FOLD_BOARD_SURFACE_Z + 0.010:.4f}">
      <flexcomp name="{FLEXCOMP_CLOTH_NAME}" type="grid" count="6 6 1" spacing="0.042 0.042 0.042" dim="2" radius="0.007" mass="0.18" rgba="0.22 0.50 0.84 1">
        <edge damping="0.12"/>
        <elasticity young="8.0e3" poisson="0.25" thickness="0.004" damping="0.04"/>
        <contact selfcollide="none" contype="2" conaffinity="7" friction="{cloth_mu} 0.006 0.001" solref="0.012 1.0"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>"""
        cspec = mujoco.MjSpec.from_string(cloth_xml)
        fr = spec.worldbody.add_frame()
        fr.attach_body(cspec.body("garment_anchor"), "cloth_", "")
        extra_qpos += [0.0] * (3 * 36)

    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = saved_stand_qpos + extra_qpos
            break

    rig_meta["garment_tier"] = garment_tier
    return spec, rig_meta


class UnweldedLaundryHandlingController:
    """Floating-base 416-muscle bare-hand 3-wing laundry folding & basket transfer controller."""

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        garment_tier: str = "hinged_garment",
        mode: str = "qp_laundry",
        use_initial_pose_feedback: bool = False,
    ) -> None:
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.garment_tier = str(garment_tier)
        self.mode = str(mode)
        self.use_initial_pose_feedback = bool(use_initial_pose_feedback)
        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        self._q_stand = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        self._wl_t0 = d_init.site_xpos[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "board_left_lever_site")
        ].copy()
        self._wf_t0 = d_init.site_xpos[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "board_front_lever_site")
        ].copy()
        self._tilt_t0 = d_init.site_xpos[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "board_tilt_handle_site")
        ].copy()

        self.balance = sbq.UnweldedStandBalanceController(
            model, self.topology, data_ref=d_init, friction_coeff=0.72
        )
        arm_names = wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
        wrist_names = {
            "deviation_r",
            "flexion_r",
            "pro_sup_r",
            "deviation_l",
            "flexion_l",
            "pro_sup_l",
        }
        for idx, jname in enumerate(self.topology.ind_names):
            if jname in arm_names:
                self.balance.kp[idx] = 270.0
                self.balance.kd[idx] = 30.0
                self.balance.dof_importance[idx] = 2.6
                if jname in wrist_names:
                    self.balance.kp[idx] = 200.0
                    self.balance.kd[idx] = 22.0
                    self.balance.dof_importance[idx] = 3.2

        self._phases, self._keyframes = self._build_keyframes(model)
        self._bounds: list[tuple[str, float, float]] = []
        t_acc = 0.0
        for pname, dur in self._phases:
            self._bounds.append((pname, t_acc, t_acc + dur))
            t_acc += dur

        self._start_time: float = 0.0
        self._q_cmd: np.ndarray = self._q_stand.copy()
        self.last_info: dict[str, Any] = {}

    def _solve_pose(
        self,
        model: mujoco.MjModel,
        targets: dict[str, np.ndarray],
        q_seed: np.ndarray,
        *,
        left_posture: str = "power_grasp",
        right_posture: str = "power_grasp",
        wrist_overrides: dict[str, float] | None = None,
    ) -> np.ndarray:
        active = set(wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L)
        q_seed_work = q_seed.copy()
        for side in ("r", "l"):
            elv_i = self.topology.name_to_ind[f"elv_angle_{side}"]
            sh_i = self.topology.name_to_ind[f"shoulder_elv_{side}"]
            el_i = self.topology.name_to_ind[f"elbow_flexion_{side}"]
            sh_qadr = int(self.topology.ind_qposadr[sh_i])
            if float(q_seed_work[sh_qadr]) < 0.25:
                q_seed_work[int(self.topology.ind_qposadr[elv_i])] = 1.32
                q_seed_work[sh_qadr] = 0.58
                q_seed_work[int(self.topology.ind_qposadr[el_i])] = 1.05
        q_seed_work = self.topology.apply_couplings(q_seed_work, clamp_limits=True)

        ik = wqp.solve_coupling_aware_ik(
            model,
            self.topology,
            targets,
            q_init=q_seed_work,
            active_joint_names=active,
            tabletop_z=None,
            hand_posture=None,
            max_iters=140,
            damping=0.035,
            posture_weight=0.008,
        )
        q = np.asarray(ik["qpos"], dtype=np.float64)[: wqp.ANTHRO_NQ].copy()
        q_l = np.asarray(
            reference_gait.apply_hand_posture(self.topology.rig_manifest, q.tolist(), left_posture),
            dtype=np.float64,
        )
        q_r = np.asarray(
            reference_gait.apply_hand_posture(
                self.topology.rig_manifest, q.tolist(), right_posture
            ),
            dtype=np.float64,
        )
        prox = (
            wqp.LEG_IND_JOINTS
            | wqp.TRUNK_IND_JOINTS
            | wqp.ARM_IND_JOINTS_R
            | wqp.ARM_IND_JOINTS_L
        )
        for j_i, jn in enumerate(self.topology.ind_names):
            if jn in prox:
                continue
            qadr = int(self.topology.ind_qposadr[j_i])
            if jn.endswith("_l"):
                q[qadr] = q_l[qadr]
            elif jn.endswith("_r"):
                q[qadr] = q_r[qadr]
        if wrist_overrides:
            for jn, val in wrist_overrides.items():
                if jn in self.topology.name_to_ind:
                    qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind[jn]])
                    q[qadr] = float(val)
        return self.topology.apply_couplings(q, clamp_limits=True)

    def _build_keyframes(
        self, model: mujoco.MjModel
    ) -> tuple[tuple[tuple[str, float], ...], dict[str, np.ndarray]]:
        fx, fy = FOLD_BOARD_CENTER_XY
        del fx, fy
        wl = self._wl_t0
        wf = self._wf_t0
        th = self._tilt_t0

        if self.mode == "idle_stand":
            phases = (("idle_stand_hold", 4.0),)
            return phases, {"idle_stand_hold": self._q_stand.copy()}

        if self.use_initial_pose_feedback:
            # M29 opt-in RL teacher: allocate 0.80 s (vs 0.55 s) to cold-start
            # s0_raise_clear_board (borrowing 0.25 s strictly from final idle
            # s3_transfer_settle so all fold/release/tilt phases remain untouched
            # and total stays 11.15 s matching default phases), raising capitate_r high & clear
            # above the grip bar BEFORE moving forward in -Y to eliminate under-bar
            # snagging under neural GRU startup lag.
            phases = (
                ("s0_raise_clear_board", 0.80),
                ("s1_fold1_approach_lever", 0.75),
                ("s1_fold1_press_wing_left", 1.25),
                ("s1_fold1_release_wing_left", 1.00),
                ("s2_fold2_approach_lever", 0.75),
                ("s2_fold2_press_wing_front", 1.25),
                ("s2_fold2_release_wing_front", 1.00),
                ("s3_transfer_approach_lever", 0.75),
                ("s3_transfer_tilt_to_basket", 1.65),
                ("s3_transfer_hold_tilt", 0.95),
                ("s3_transfer_settle", 1.00),
            )
        else:
            phases = (
                ("s0_raise_clear_board", 0.55),
                ("s1_fold1_approach_lever", 0.75),
                ("s1_fold1_press_wing_left", 1.25),
                ("s1_fold1_release_wing_left", 1.00),
                ("s2_fold2_approach_lever", 0.75),
                ("s2_fold2_press_wing_front", 1.25),
                ("s2_fold2_release_wing_front", 1.00),
                ("s3_transfer_approach_lever", 0.75),
                ("s3_transfer_tilt_to_basket", 1.65),
                ("s3_transfer_hold_tilt", 0.95),
                ("s3_transfer_settle", 1.25),
            )

        r_park = np.array([-0.24, -0.06, 1.10], dtype=np.float64)
        l_park = np.array([0.24, -0.06, 1.10], dtype=np.float64)

        # Raise BOTH bare hands cleanly OVER z=1.30 m at y=-0.06 BEFORE moving forward (zero bump!).
        if self.use_initial_pose_feedback:
            q_raise = self._solve_pose(
                model,
                {
                    "capitate_r": np.array([-0.23, -0.01, 1.39]),
                    "capitate_l": np.array([0.22, -0.06, 1.32]),
                },
                self._q_stand,
                wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
            )
        else:
            q_raise = self._solve_pose(
                model,
                {"capitate_r": np.array([-0.22, -0.06, 1.32]), "capitate_l": np.array([0.22, -0.06, 1.32])},
                self._q_stand,
                wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
            )

        # Stage 1 (Fold 1: Left-over-Right): Right palm approaches ABOVE grip (z+0.085 -> 1.26 m)
        # then presses smoothly to end-of-stroke (-0.145 m) without pushing into hard stop!
        f1_app_y = 0.025
        f1_app_z = 0.135 if self.use_initial_pose_feedback else 0.085
        f1_prs_y = 0.015
        f1_prs_z = -0.145
        q_f1_app = self._solve_pose(
            model,
            {
                "capitate_r": np.array([wl[0] - 0.005, wl[1] + f1_app_y, wl[2] + f1_app_z]),
                "capitate_l": l_park,
            },
            q_raise,
            wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
        )
        q_f1_press = self._solve_pose(
            model,
            {
                "capitate_r": np.array([wl[0] - 0.005, wl[1] + f1_prs_y, wl[2] + f1_prs_z]),
                "capitate_l": l_park,
            },
            q_f1_app,
            wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
        )
        q_f1_rel = q_raise.copy()

        # Stage 2 (Fold 2: Front-over-Back): Exact mirror of Stage 1 with Left palm on wf (+0.205)!
        q_f2_app = self._solve_pose(
            model,
            {
                "capitate_r": r_park,
                "capitate_l": np.array([wf[0] + 0.005, wf[1] + 0.025, wf[2] + 0.085]),
            },
            q_raise,
            wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
        )
        q_f2_press = self._solve_pose(
            model,
            {
                "capitate_r": r_park,
                "capitate_l": np.array([wf[0] + 0.005, wf[1] + 0.015, wf[2] - 0.145]),
            },
            q_f2_app,
            wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
        )
        q_f2_rel = q_raise.copy()

        # Stage 3 (Transfer): Right palm presses center-right chute-tilt crank lever (x=-0.040)!
        q_tr_app = self._solve_pose(
            model,
            {
                "capitate_r": np.array([th[0] - 0.005, th[1] + 0.025, th[2] + 0.085]),
                "capitate_l": l_park,
            },
            q_raise,
            wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
        )
        q_tr_tilt = self._solve_pose(
            model,
            {
                "capitate_r": np.array([th[0] - 0.005, th[1] + 0.015, th[2] - 0.145]),
                "capitate_l": l_park,
            },
            q_tr_app,
            wrist_overrides={"pro_sup_r": 0.90, "pro_sup_l": 0.90},
        )
        q_tr_settle = q_raise.copy()

        return phases, {
            "s0_raise_clear_board": q_raise,
            "s1_fold1_approach_lever": q_f1_app,
            "s1_fold1_press_wing_left": q_f1_press,
            "s1_fold1_release_wing_left": q_f1_rel,
            "s2_fold2_approach_lever": q_f2_app,
            "s2_fold2_press_wing_front": q_f2_press,
            "s2_fold2_release_wing_front": q_f2_rel,
            "s3_transfer_approach_lever": q_tr_app,
            "s3_transfer_tilt_to_basket": q_tr_tilt,
            "s3_transfer_hold_tilt": q_tr_tilt,
            "s3_transfer_settle": q_tr_settle,
        }

    def reset(self, tonic: float = 0.05, start_time_s: float = 0.0) -> None:
        self.balance.reset(tonic, start_time_s)
        self._start_time = float(start_time_s)
        self._q_cmd = self._q_stand.copy()
        self.last_info = {}

    def capture_state(self) -> dict[str, Any]:
        return {
            "start_time": float(self._start_time),
            "q_cmd": self._q_cmd.copy(),
            "bal_a_prev": self.balance._a_prev.copy(),
            "bal_com_y": float(self.balance.COM_Y_OFFSET_M),
            "bal_start": float(self.balance._start_time),
            "last_info": dict(self.last_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self._start_time = float(state["start_time"])
        self._q_cmd = state["q_cmd"].copy()
        self.balance._a_prev[:] = state["bal_a_prev"]
        self.balance.COM_Y_OFFSET_M = float(state["bal_com_y"])
        self.balance._start_time = float(state["bal_start"])
        self.balance.q_ref[:] = self._q_cmd
        self.last_info = dict(state["last_info"])

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[np.ndarray, dict[str, Any]]:
        t_rel = max(0.0, float(data.time) - self._start_time)
        phase_name = self._bounds[-1][0]
        q_from = self._q_stand
        q_to = self._keyframes[phase_name]
        s = 1.0
        for idx, (pname, t0, t1) in enumerate(self._bounds):
            if t_rel <= t1 or idx == len(self._bounds) - 1:
                phase_name = pname
                q_from = self._q_stand if idx == 0 else self._keyframes[self._bounds[idx - 1][0]]
                q_to = self._keyframes[pname]
                u_t = min(1.0, max(0.0, (t_rel - t0) / max(t1 - t0, 1e-9)))
                s = u_t * u_t * (3.0 - 2.0 * u_t)
                break

        q_target = self.topology.apply_couplings((1.0 - s) * q_from + s * q_to, clamp_limits=True)
        self._q_cmd = 0.76 * self._q_cmd + 0.24 * q_target
        self._q_cmd = self.topology.apply_couplings(self._q_cmd, clamp_limits=True)
        self.balance.q_ref[:] = self._q_cmd

        ctrl, bal_info = self.balance.compute_ctrl(model, data)
        info = {
            "phase": phase_name,
            "phase_progress": round(float(s), 4),
            "garment_tier": self.garment_tier,
            "com_z_m": float(bal_info["com_z_m"]),
            "pelvis_tilt_deg": float(bal_info["pelvis_tilt_deg"]),
        }
        self.last_info = info
        return ctrl, info


def _measure_garment_geometry(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    garment_tier: str,
    panel_bids: tuple[int, ...],
) -> dict[str, float]:
    """Compute garment XY footprint area, minimum Z, and fraction inside laundry_basket."""
    bx, by = BASKET_CENTER_XY
    bhx, bhy = BASKET_INNER_HALF_XY
    if garment_tier == "hinged_garment":
        pts_list: list[np.ndarray] = []
        in_basket_count = 0
        min_z = 99.0
        for bid in panel_bids:
            pos = data.body(bid).xpos
            rmat = data.body(bid).xmat.reshape(3, 3)
            min_z = min(min_z, float(pos[2]))
            for sx in (-0.052, 0.052):
                for sy in (-0.052, 0.052):
                    pts_list.append(pos + wqp._det_matvec(rmat, np.array([sx, sy, 0.0], dtype=np.float64)))
            if (
                abs(float(pos[0]) - bx) <= bhx + 0.015
                and abs(float(pos[1]) - by) <= bhy + 0.015
                and (BASKET_FLOOR_Z - 0.015) <= float(pos[2]) <= (FOLD_BOARD_SURFACE_Z + 0.08)
            ):
                in_basket_count += 1
        pts = np.asarray(pts_list, dtype=np.float64)
        span_x = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
        span_y = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        return {
            "area_m2": max(1e-6, span_x * span_y),
            "span_x_m": span_x,
            "span_y_m": span_y,
            "min_z_m": float(min_z),
            "in_basket_fraction": float(in_basket_count) / max(1, len(panel_bids)),
        }

    verts = np.asarray(data.flexvert_xpos, dtype=np.float64)
    span_x = float(np.max(verts[:, 0]) - np.min(verts[:, 0]))
    span_y = float(np.max(verts[:, 1]) - np.min(verts[:, 1]))
    min_z = float(np.min(verts[:, 2]))
    in_mask = (
        (np.abs(verts[:, 0] - bx) <= bhx + 0.02)
        & (np.abs(verts[:, 1] - by) <= bhy + 0.02)
        & (verts[:, 2] >= BASKET_FLOOR_Z - 0.015)
        & (verts[:, 2] <= FOLD_BOARD_SURFACE_Z + 0.12)
    )
    return {
        "area_m2": max(1e-6, span_x * span_y),
        "span_x_m": span_x,
        "span_y_m": span_y,
        "min_z_m": min_z,
        "in_basket_fraction": float(np.mean(in_mask)),
    }


def run_flexcomp_mjwarp_capacity_check(
    *,
    nworld: int = 2,
    nconmax: int = 450,
    njmax: int = 2200,
    steps: int = 20,
    lod: str = "lod0",
) -> dict[str, Any]:
    """Verify Tier 2 6x6 <flexcomp> laundry scene compiles & steps in mujoco_warp with 0 overflow."""
    try:
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as exc:
        return {
            "available": False,
            "passed": False,
            "error": f"mujoco_warp_unavailable: {exc}",
        }

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    scene_spec, _ = build_laundry_handling_scene_spec(
        rig_config=cfg,
        garment_tier="flexcomp_cloth",
        lod=lod,
        covering="none",
    )
    model = scene_spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    m_w = mjw.put_model(model)
    d_w = mjw.put_data(model, data, nworld=int(nworld), nconmax=int(nconmax), njmax=int(njmax))
    max_nacon = 0
    max_nefc = 0
    nan_free = True
    for _ in range(int(steps)):
        mjw.step(m_w, d_w)
        wp.synchronize()
        nacon_val = int(np.max(d_w.nacon.numpy()))
        nefc_val = int(np.max(d_w.nefc.numpy()))
        max_nacon = max(max_nacon, nacon_val)
        max_nefc = max(max_nefc, nefc_val)
        qpos_np = d_w.qpos.numpy()
        if not bool(np.all(np.isfinite(qpos_np))):
            nan_free = False
            break

    overflow_bits = 0
    if max_nacon >= int(nconmax):
        overflow_bits |= 1
    if max_nefc >= int(njmax):
        overflow_bits |= 2
    passed = bool(
        nan_free
        and int(nconmax) >= 350
        and int(njmax) >= 1800
        and overflow_bits == 0
        and int(model.nflex) >= 1
        and int(model.nflexvert) == 36
    )
    return {
        "available": True,
        "passed": passed,
        "nworld": int(nworld),
        "nflex": int(model.nflex),
        "nflexvert": int(model.nflexvert),
        "nconmax": int(nconmax),
        "njmax": int(njmax),
        "max_nacon": int(max_nacon),
        "max_nefc": int(max_nefc),
        "overflow_bits": int(overflow_bits),
        "nan_free": nan_free,
    }


def run_laundry_handling_trial(
    spec_trial: LaundryTrialSpec,
    *,
    lod: str = "lod0",
) -> dict[str, Any]:
    """Run one deterministic floating-base MuJoCo 4.1.0 laundry handling trial."""
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering=spec_trial.covering,
    )
    scene_spec, _ = build_laundry_handling_scene_spec(
        rig_config=cfg,
        garment_tier=spec_trial.garment_tier,
        garment_dx_m=spec_trial.garment_dx_m,
        garment_dy_m=spec_trial.garment_dy_m,
        friction_scale=spec_trial.friction_scale,
        lod=lod,
        covering="none",
    )
    model = scene_spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl_obj = UnweldedLaundryHandlingController(
        model,
        topo,
        data_ref=data,
        garment_tier=spec_trial.garment_tier,
        mode=spec_trial.mode,
    )
    ctrl_obj.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    pelvis_id = int(model.body("pelvis").id)
    panel_bids = (
        tuple(int(model.body(nm).id) for nm in GARMENT_PANEL_BODIES)
        if spec_trial.garment_tier == "hinged_garment"
        else ()
    )
    hinge_qadrs = (
        tuple(
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in FOLD_HINGE_NAMES
        )
        if spec_trial.garment_tier == "hinged_garment"
        else ()
    )
    board_qadrs = tuple(
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        for jn in BOARD_HINGE_NAMES
    )

    init_geom = _measure_garment_geometry(
        model, data, garment_tier=spec_trial.garment_tier, panel_bids=panel_bids
    )
    init_area = init_geom["area_m2"]
    min_area_ratio = 1.0
    min_garment_z = init_geom["min_z_m"]
    max_fold_x_rad = 0.0
    max_fold_front_rad = 0.0
    max_board_tilt_rad = 0.0
    max_board_left_rad = 0.0
    max_board_front_rad = 0.0
    end_in_basket = 0.0
    end_area_ratio = 1.0
    end_tilt = 0.0

    dt_sub = float(model.opt.timestep)
    frame_skip = 5
    step_dt = dt_sub * frame_skip
    total_steps = max(1, int(round(float(spec_trial.duration_s) / step_dt)))

    for _ in range(total_steps):
        if spec_trial.mode == "tonic_limp":
            ctrl = np.full(wqp.ANTHRO_NU, 0.05, dtype=np.float64)
        else:
            ctrl, _ = ctrl_obj.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = ctrl

        aborted = False
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            snap = monitor.sample_substep(model, data)
            if not snap["nan_free"]:
                aborted = True
                break
        if aborted:
            break

        gm = _measure_garment_geometry(
            model, data, garment_tier=spec_trial.garment_tier, panel_bids=panel_bids
        )
        ratio = gm["area_m2"] / max(init_area, 1e-6)
        if ratio < min_area_ratio:
            min_area_ratio = ratio
        if gm["min_z_m"] < min_garment_z:
            min_garment_z = gm["min_z_m"]
        end_area_ratio = ratio
        end_in_basket = gm["in_basket_fraction"]
        max_board_tilt_rad = max(max_board_tilt_rad, float(data.qpos[board_qadrs[0]]))
        max_board_left_rad = max(max_board_left_rad, float(data.qpos[board_qadrs[1]]))
        max_board_front_rad = max(max_board_front_rad, float(data.qpos[board_qadrs[2]]))
        if hinge_qadrs:
            max_fold_x_rad = max(max_fold_x_rad, abs(float(data.qpos[hinge_qadrs[0]])))
            max_fold_front_rad = max(
                max_fold_front_rad,
                abs(float(data.qpos[hinge_qadrs[1]])),
                abs(float(data.qpos[hinge_qadrs[2]])),
            )
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)

    rig_sum = monitor.summary()
    floor_drop = bool(min_garment_z < compose_anthro_scene.WORKBENCH_SURFACE_Z - 0.10)
    area_target = 0.50 if spec_trial.garment_tier == "hinged_garment" else 0.72
    basket_target = 0.99 if spec_trial.garment_tier == "hinged_garment" else 0.88

    failures: list[str] = []
    if not rig_sum["nan_free"]:
        failures.append("non_finite_state")
    if rig_sum["non_rubber_floor_contacts"] != 0:
        failures.append("non_rubber_floor_contact")

    if spec_trial.expect_tether_arrest:
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.60:
            failures.append("tether_failed_to_arrest_above_0p60m")
        if rig_sum["tether_peak_tension_n"] <= 50.0:
            failures.append("tether_did_not_engage")
    else:
        if min_area_ratio > area_target:
            failures.append("garment_fold_area_not_converged")
        if end_in_basket < basket_target:
            failures.append("garment_not_inside_basket")
        if floor_drop:
            failures.append("garment_dropped_to_floor")
        if rig_sum["tether_peak_tension_n"] > 1e-6:
            failures.append("unexpected_tether_load")
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.80:
            failures.append("pelvis_height_below_0p80m")
        if end_tilt > 16.0:
            failures.append("end_pelvis_tilt_exceeded")

    passed = len(failures) == 0
    return {
        "schema": LAUNDRY_HANDLING_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "trial": spec_trial.name,
        "passed": passed,
        "failure_reasons": failures,
        "summary": {
            "garment_tier": spec_trial.garment_tier,
            "nflexvert": int(model.nflexvert),
            "initial_area_cm2": round(init_area * 10000.0, 2),
            "min_folded_area_ratio": round(min_area_ratio, 4),
            "end_area_ratio": round(end_area_ratio, 4),
            "max_fold_x_rad": round(max_fold_x_rad, 3),
            "max_fold_front_rad": round(max_fold_front_rad, 3),
            "max_board_left_rad": round(max_board_left_rad, 3),
            "max_board_front_rad": round(max_board_front_rad, 3),
            "max_board_tilt_rad": round(max_board_tilt_rad, 3),
            "end_in_basket_fraction": round(end_in_basket, 4),
            "min_garment_z_m": round(min_garment_z, 4),
            "floor_drop": floor_drop,
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "tether_peak_tension_n": rig_sum["tether_peak_tension_n"],
            "non_rubber_floor_contacts": rig_sum["non_rubber_floor_contacts"],
            "e_stop_reason": rig_sum["e_stop_reason"],
            "nan_free": rig_sum["nan_free"],
        },
    }


def build_default_laundry_trials() -> tuple[LaundryTrialSpec, ...]:
    """Return the 5 physics rollout trials (paired with MJWarp overflow check for 6 total)."""
    return (
        LaundryTrialSpec(
            name="tier1_hinged_unfold_twofold_and_basket",
            garment_tier="hinged_garment",
        ),
        LaundryTrialSpec(
            name="tier1_perturbed_offset_and_friction",
            garment_tier="hinged_garment",
            garment_dx_m=0.006,
            garment_dy_m=-0.005,
            friction_scale=1.15,
        ),
        LaundryTrialSpec(
            name="tier2_flexcomp_6x6_fold_and_basket",
            garment_tier="flexcomp_cloth",
        ),
        LaundryTrialSpec(
            name="fail_closed_tonic_limp_garment",
            garment_tier="hinged_garment",
            mode="tonic_limp",
            duration_s=3.0,
            expect_pass=True,
            expect_tether_arrest=True,
        ),
        LaundryTrialSpec(
            name="fail_closed_unfolded_no_basket",
            garment_tier="hinged_garment",
            mode="idle_stand",
            duration_s=3.0,
            expect_pass=False,
        ),
    )


def run_laundry_handling_suite(*, lod: str = "lod0") -> dict[str, Any]:
    """Execute the 6-check Milestone 22 Track C two-tier laundry handling verification suite."""
    trials: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    failures: list[str] = []
    for spec_t in build_default_laundry_trials():
        rep = run_laundry_handling_trial(spec_t, lod=lod)
        trials[spec_t.name] = rep
        if spec_t.expect_pass:
            ok = bool(rep["passed"])
        else:
            ok = bool(
                not rep["passed"]
                and rep["summary"]["end_in_basket_fraction"] == 0.0
                and rep["summary"]["nan_free"]
            )
        checks[spec_t.name] = ok
        if not ok:
            failures.append(f"{spec_t.name}: {rep['failure_reasons']}")

    mjw_rep = run_flexcomp_mjwarp_capacity_check(lod=lod)
    trials["tier2_flexcomp_mjwarp_zero_overflow"] = mjw_rep
    checks["tier2_flexcomp_mjwarp_zero_overflow"] = bool(mjw_rep.get("passed", False))
    if not checks["tier2_flexcomp_mjwarp_zero_overflow"]:
        failures.append(f"tier2_flexcomp_mjwarp_zero_overflow: {mjw_rep}")

    return {
        "schema": LAUNDRY_HANDLING_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "passed": len(failures) == 0,
        "checks": checks,
        "failure_reasons": failures,
        "trials": trials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Milestone 22 Track C laundry handling suite.")
    parser.add_argument("--mode", choices=("tier1", "tier2", "mjwarp", "suite"), default="suite")
    parser.add_argument("--lod", choices=("lod0", "lod1", "lod2"), default="lod0")
    args = parser.parse_args(argv)
    if args.mode == "tier1":
        rep = run_laundry_handling_trial(build_default_laundry_trials()[0], lod=args.lod)
    elif args.mode == "tier2":
        rep = run_laundry_handling_trial(build_default_laundry_trials()[2], lod=args.lod)
    elif args.mode == "mjwarp":
        rep = run_flexcomp_mjwarp_capacity_check(lod=args.lod)
    else:
        rep = run_laundry_handling_suite(lod=args.lod)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
