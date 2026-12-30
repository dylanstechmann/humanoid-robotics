#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle pancake cooking controller & suite (Milestone 22 Track B).

Composes Anthro-01 under ``pelvis_weld_stand=False`` with the shared
``SafetyHarnessRig`` (slack overhead fall-arrest tether + ``elastomer_rubber``
non-marking floor protection), the calibrated ``z = 0.800 m`` workbench, a
countertop electric griddle with an explicit hot-zone hand-contact monitor
(``0`` hand/forearm contacts permitted) and thermal-timer state machine, a
pivoted benchtop batter pouring ladle, a dynamic two-sided ``0.085 kg``
pancake disc proxy, an adjacent ceramic serving plate, and an ergonomic
``0.12 kg`` offset beveled spatula anchored to Anthro-01's right palm/forearm
cuff (zero welding to the pancake).

Workflow (single unbroken zero-reset dynamic rollout, zero pancake welding,
zero ``qpos`` rewrites):
1. Stage 1 (Ladle Batter Pour & Side-A Cook): Left hand depresses the benchtop
   pouring ladle handle (staying ``> 150 mm`` outside the hot griddle zone),
   tilting the ladle cup so the dynamic ``0.085 kg`` batter disc glides by pure
   gravity onto the center of the hot griddle; thermal timer integrates genuine
   MuJoCo contact cook time for Side A (``side_a_cook_s >= 0.80 s``).
2. Stage 2 (Beveled Spatula Slide & 180-deg Pronation/Supination Flip): Right
   hand aligns the offset beveled spatula flat beside the pancake, sweeps
   horizontally underneath to scoop the pancake onto the blade by pure contact
   physics, lifts clear above the griddle, and rotates forearm ``pro_sup_r``
   through ``~175 deg`` to invert the pancake (``cos(theta) < -0.95``) onto
   either the serving plate or back onto the hot griddle (for Side-B cooking)
   with zero floor drops, zero hot-zone hand contacts, and ``0.0 N`` tether.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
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

PANCAKE_COOKING_SCHEMA = "humanoid-robotics/unwelded-pancake-cooking-trial/1"
PANCAKE_COOKING_SUITE_SCHEMA = "humanoid-robotics/unwelded-pancake-cooking-suite/1"

PANCAKE_WORKBENCH_POS: tuple[float, float, float] = compose_anthro_scene.DEFAULT_WORKBENCH_POS
GRIDDLE_CENTER_XY: tuple[float, float] = (-0.155, -0.505)
GRIDDLE_SURFACE_Z: float = compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.085
GRIDDLE_HOT_RADIUS_M: float = 0.125
PLATE_CENTER_XY: tuple[float, float] = (-0.388, -0.590)
PLATE_SURFACE_Z: float = compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.055
LADLE_STAND_XY: tuple[float, float] = (-0.010, -0.505)

PANCAKE_BODY_NAME = "pancake_disc"
PANCAKE_GEOM_NAME = "pancake_disc_geom"
GRIDDLE_HOT_GEOM = "griddle_hot_surface"
PLATE_TOP_GEOM = "serving_plate_top"
LADLE_BODY_NAME = "batter_ladle"
LADLE_JOINT_NAME = "batter_ladle_hinge"
SPATULA_BODY_NAME = "kitchen_spatula"
SPATULA_BLADE_GEOM = "spatula_blade_geom"

PANCAKE_RADIUS_M: float = 0.048
PANCAKE_HALF_H_M: float = 0.0095
PANCAKE_MASS_KG: float = 0.085
SPATULA_MASS_KG: float = 0.120

COOK_TARGET_SIDE_A_S: float = 0.80
COOK_TARGET_SIDE_B_S: float = 0.55


@dataclass(frozen=True)
class PancakeTrialSpec:
    """Configuration for a single Milestone 22 Track B pancake cooking trial."""

    name: str
    flip_target: str = "plate"  # "plate" or "griddle"
    pancake_dx_m: float = 0.0
    pancake_dy_m: float = 0.0
    pancake_mass_scale: float = 1.0
    covering: str = "elastomer_rubber"
    mode: str = "qp_pancake"  # "qp_pancake", "tonic_limp", "hot_zone_probe"
    duration_s: float = 11.50
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_start_s: float = 6.20
    push_duration_s: float = 0.15
    expect_pass: bool = True
    expect_tether_arrest: bool = False
    expect_hot_zone_violation: bool = False


def _canonical_right_palm_pose() -> tuple[np.ndarray, np.ndarray]:
    """Return canonical ``thirdmc_r`` world position & quaternion at ``stand_neutral``."""
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod0",
        covering="none",
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        dynamic_props=False,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    bid = int(model.body("thirdmc_r").id)
    return data.body(bid).xpos.copy(), data.body(bid).xquat.copy()


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    nrm = float(np.linalg.norm(ax))
    if nrm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax /= nrm
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


def build_pancake_cooking_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    pancake_dx_m: float = 0.0,
    pancake_dy_m: float = 0.0,
    pancake_mass_scale: float = 1.0,
    lod: str = "lod1",
    covering: str = "none",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 pancake cooking scene with griddle, ladle & spatula."""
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
        workbench_pos=PANCAKE_WORKBENCH_POS,
    )
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
    gx, gy = GRIDDLE_CENTER_XY
    px, py = PLATE_CENTER_XY
    lx, ly = LADLE_STAND_XY

    # 1. Countertop electric griddle (8.5 cm elevated thermal housing on workbench).
    g_body = spec.worldbody.add_body()
    g_body.name = "electric_griddle"
    g_body.pos = [gx, gy, wb_z]

    g_housing = g_body.add_geom()
    g_housing.name = "griddle_housing"
    g_housing.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_housing.pos = [0.0, 0.0, 0.039]
    g_housing.size = [0.130, 0.039, 0.0]
    g_housing.contype = 1
    g_housing.conaffinity = 3
    g_housing.group = 2
    g_housing.rgba = [0.16, 0.18, 0.21, 1.0]

    # Non-stick Teflon circular cooking surface at z_world = wb_z + 0.085 m (0.885 m).
    g_hot = g_body.add_geom()
    g_hot.name = GRIDDLE_HOT_GEOM
    g_hot.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_hot.pos = [0.0, 0.0, 0.0815]
    g_hot.size = [GRIDDLE_HOT_RADIUS_M, 0.0035, 0.0]
    g_hot.contype = 1
    g_hot.conaffinity = 3
    g_hot.friction = [0.16, 0.003, 0.0005]
    g_hot.solref = [0.012, 1.0]
    g_hot.group = 2
    g_hot.rgba = [0.28, 0.22, 0.20, 1.0]

    # Visual glowing thermal ring marking the hot zone boundary (non-colliding).
    g_ring = g_body.add_geom()
    g_ring.name = "griddle_hot_ring_vis"
    g_ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_ring.pos = [0.0, 0.0, 0.0785]
    g_ring.size = [GRIDDLE_HOT_RADIUS_M + 0.006, 0.0012, 0.0]
    g_ring.contype = 0
    g_ring.conaffinity = 0
    g_ring.group = 2
    g_ring.rgba = [0.95, 0.34, 0.10, 0.90]

    # Low skillet surround rim (back, front, and +X far edge bracing the pancake during
    # spatula slide-under just like a real frying pan; -X side stays low/open for blade entry).
    for rname, rpos, rsize in (
        ("griddle_back_lip", [0.0, -0.125, 0.092], [0.118, 0.006, 0.010]),
        ("griddle_front_lip", [0.0, 0.125, 0.092], [0.118, 0.006, 0.010]),
        ("griddle_far_x_rim", [0.095, 0.0, 0.093], [0.006, 0.118, 0.011]),
    ):
        rg = g_body.add_geom()
        rg.name = rname
        rg.type = mujoco.mjtGeom.mjGEOM_BOX
        rg.pos = rpos
        rg.size = rsize
        rg.contype = 1
        rg.conaffinity = 2
        rg.group = 2
        rg.rgba = [0.22, 0.24, 0.28, 1.0]

    g_site = g_body.add_site()
    g_site.name = "griddle_center_site"
    g_site.pos = [0.0, 0.0, 0.085]
    g_site.size = [0.012, 0.012, 0.012]
    g_site.rgba = [1.0, 0.45, 0.1, 0.7]

    # 2. Ceramic serving plate on elevated serving trivet at -X side of griddle.
    p_body = spec.worldbody.add_body()
    p_body.name = "serving_plate"
    p_body.pos = [px, py, wb_z]

    p_trivet = p_body.add_geom()
    p_trivet.name = "serving_plate_trivet"
    p_trivet.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_trivet.pos = [0.0, 0.0, 0.022]
    p_trivet.size = [0.095, 0.022, 0.0]
    p_trivet.contype = 1
    p_trivet.conaffinity = 3
    p_trivet.group = 2
    p_trivet.rgba = [0.46, 0.34, 0.22, 1.0]

    p_top = p_body.add_geom()
    p_top.name = PLATE_TOP_GEOM
    p_top.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_top.pos = [0.0, 0.0, 0.049]
    p_top.size = [0.146, 0.006, 0.0]
    p_top.contype = 1
    p_top.conaffinity = 3
    p_top.priority = 3
    p_top.condim = 6
    p_top.friction = [0.24, 0.010, 0.0022]
    p_top.group = 2
    p_top.rgba = [0.94, 0.95, 0.97, 1.0]

    for wi in range(8):
        ang = wi * (0.25 * math.pi)
        rim = p_body.add_geom()
        rim.name = f"serving_plate_rim_{wi}"
        rim.type = mujoco.mjtGeom.mjGEOM_BOX
        rim.pos = [0.144 * math.cos(ang), 0.144 * math.sin(ang), 0.0545]
        rim.quat = _quat_from_axis_angle((0.0, 0.0, 1.0), ang).tolist()
        rim.size = [0.004, 0.060, 0.0025]
        rim.contype = 1
        rim.conaffinity = 2
        rim.group = 2
        rim.rgba = [0.86, 0.90, 0.94, 1.0]

    p_site = p_body.add_site()
    p_site.name = "serving_plate_site"
    p_site.pos = [0.0, 0.0, 0.056]
    p_site.size = [0.012, 0.012, 0.012]
    p_site.rgba = [0.2, 0.85, 0.4, 0.7]

    # 3. Pivoted benchtop batter pouring ladle (elevated to match 8.5 cm griddle height).
    l_stand = spec.worldbody.add_body()
    l_stand.name = "batter_ladle_stand"
    l_stand.pos = [lx, ly, wb_z]

    ls_base = l_stand.add_geom()
    ls_base.name = "ladle_stand_base"
    ls_base.type = mujoco.mjtGeom.mjGEOM_BOX
    ls_base.pos = [0.018, 0.0, 0.012]
    ls_base.size = [0.032, 0.055, 0.012]
    ls_base.contype = 1
    ls_base.conaffinity = 7
    ls_base.group = 2
    ls_base.rgba = [0.35, 0.38, 0.44, 1.0]

    ls_post = l_stand.add_geom()
    ls_post.name = "ladle_stand_post"
    ls_post.type = mujoco.mjtGeom.mjGEOM_BOX
    ls_post.pos = [0.022, -0.048, 0.078]
    ls_post.size = [0.012, 0.010, 0.078]
    ls_post.contype = 1
    ls_post.conaffinity = 7
    ls_post.group = 2
    ls_post.rgba = [0.55, 0.58, 0.62, 1.0]

    # Hinged ladle pivoted at z=wb_z+0.154 m, tilting around +Y axis to pour -X onto griddle!
    ladle = l_stand.add_body()
    ladle.name = LADLE_BODY_NAME
    ladle.pos = [0.0, 0.0, 0.154]

    lj = ladle.add_joint()
    lj.name = LADLE_JOINT_NAME
    lj.type = mujoco.mjtJoint.mjJNT_HINGE
    lj.axis = [0.0, -1.0, 0.0]
    lj.limited = True
    lj.range = [-0.22, 1.05]
    lj.stiffness = [0.75, 0.0, 0.0]
    lj.springref = -0.30
    lj.damping = [0.24, 0.0, 0.0]
    lj.armature = 0.008

    # Shallow pouring tray/cup tilted slightly back at rest (+7 deg) so batter stays inside until
    # Stage 1 left-hand press tilts it ~48 deg toward -X onto the hot griddle center.
    tray_tilt = _quat_from_axis_angle((0.0, 1.0, 0.0), 0.12)
    l_tray = ladle.add_geom()
    l_tray.name = "batter_ladle_cup_floor"
    l_tray.type = mujoco.mjtGeom.mjGEOM_BOX
    l_tray.pos = [-0.025, 0.0, -0.006]
    l_tray.quat = tray_tilt.tolist()
    l_tray.size = [0.056, 0.058, 0.004]
    l_tray.mass = 0.04
    l_tray.contype = 1
    l_tray.conaffinity = 2
    l_tray.friction = [0.22, 0.002, 0.0005]
    l_tray.group = 2
    l_tray.rgba = [0.76, 0.80, 0.86, 1.0]

    for lname, lpos, lsize in (
        ("ladle_wall_px", [0.030, 0.0, 0.006], [0.004, 0.058, 0.014]),
        ("ladle_wall_py", [-0.025, 0.056, 0.008], [0.056, 0.004, 0.014]),
        ("ladle_wall_ny", [-0.025, -0.056, 0.008], [0.056, 0.004, 0.014]),
    ):
        lw = ladle.add_geom()
        lw.name = lname
        lw.type = mujoco.mjtGeom.mjGEOM_BOX
        lw.pos = lpos
        lw.size = lsize
        lw.mass = 0.01
        lw.contype = 1
        lw.conaffinity = 2
        lw.friction = [0.10, 0.002, 0.0005]
        lw.group = 2
        lw.rgba = [0.72, 0.76, 0.82, 0.90]

    # Long ergonomic ladle lever handle extending toward operator (+X, +Y, +Z),
    # keeping left hand > 180 mm safely outside the hot griddle zone!
    l_arm = ladle.add_geom()
    l_arm.name = "batter_ladle_handle_stem"
    l_arm.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    l_arm.fromto = [0.025, 0.0, 0.004, 0.140, 0.175, 0.115]
    l_arm.size = [0.010, 0.0, 0.0]
    l_arm.mass = 0.03
    l_arm.contype = 1
    l_arm.conaffinity = 7
    l_arm.group = 2
    l_arm.rgba = [0.58, 0.36, 0.18, 1.0]

    l_knob = ladle.add_geom()
    l_knob.name = "batter_ladle_handle_grip"
    l_knob.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    l_knob.fromto = [0.110, 0.175, 0.115, 0.185, 0.175, 0.115]
    l_knob.size = [0.016, 0.0, 0.0]
    l_knob.mass = 0.025
    l_knob.contype = 1
    l_knob.conaffinity = 7
    l_knob.friction = [1.2, 0.03, 0.01]
    l_knob.group = 2
    l_knob.rgba = [0.18, 0.42, 0.62, 1.0]

    l_hsite = ladle.add_site()
    l_hsite.name = "ladle_handle_site"
    l_hsite.pos = [0.148, 0.175, 0.115]
    l_hsite.size = [0.012, 0.012, 0.012]
    l_hsite.rgba = [0.2, 0.9, 0.9, 0.7]

    # 4. Dynamic 0.085 kg two-sided pancake disc resting inside elevated ladle tray at t=0.
    pk_x = lx - 0.022 + float(pancake_dx_m)
    pk_y = ly + float(pancake_dy_m)
    pk_z = wb_z + 0.154 + PANCAKE_HALF_H_M + 0.001
    pancake = spec.worldbody.add_body()
    pancake.name = PANCAKE_BODY_NAME
    pancake.pos = [pk_x, pk_y, pk_z]
    pk_fj = pancake.add_freejoint()
    pk_fj.name = "pancake_freejoint"

    # Oblate-spheroid (tapered-edge) pancake disc so beveled spatula physically wedges
    # underneath the rounded lower rim on the non-stick griddle (zero welding!).
    pk_geom = pancake.add_geom()
    pk_geom.name = PANCAKE_GEOM_NAME
    pk_geom.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
    pk_geom.pos = [0.0, 0.0, 0.0]
    pk_geom.size = [PANCAKE_RADIUS_M, PANCAKE_RADIUS_M, PANCAKE_HALF_H_M]
    pk_geom.mass = PANCAKE_MASS_KG * float(pancake_mass_scale)
    pk_geom.contype = 2
    pk_geom.conaffinity = 7
    pk_geom.priority = 2
    pk_geom.friction = [0.20, 0.004, 0.001]
    pk_geom.solref = [0.014, 1.2]
    pk_geom.solimp = [0.92, 0.98, 0.002, 0.5, 2.0]
    pk_geom.group = 2
    pk_geom.rgba = [0.95, 0.87, 0.64, 1.0]

    # High-contrast golden-brown Side A cap (bottom at spawn -> top after 180-deg flip!)
    pk_side_a = pancake.add_geom()
    pk_side_a.name = "pancake_side_a_golden_vis"
    pk_side_a.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pk_side_a.pos = [0.0, 0.0, -PANCAKE_HALF_H_M + 0.0028]
    pk_side_a.size = [PANCAKE_RADIUS_M * 0.78, 0.0015, 0.0]
    pk_side_a.mass = 0.0
    pk_side_a.contype = 0
    pk_side_a.conaffinity = 0
    pk_side_a.group = 2
    pk_side_a.rgba = [0.76, 0.45, 0.14, 1.0]

    # Distinct butter-pat visual marker on Side B (top at spawn -> bottom after 180-deg flip).
    pk_butter = pancake.add_geom()
    pk_butter.name = "pancake_side_b_marker_vis"
    pk_butter.type = mujoco.mjtGeom.mjGEOM_BOX
    pk_butter.pos = [0.0, 0.0, PANCAKE_HALF_H_M + 0.0005]
    pk_butter.size = [0.012, 0.012, 0.0012]
    pk_butter.mass = 0.0
    pk_butter.contype = 0
    pk_butter.conaffinity = 0
    pk_butter.group = 2
    pk_butter.rgba = [0.98, 0.92, 0.25, 1.0]

    # 5. Ergonomic 0.12 kg offset beveled nylon spatula anchored to right palm/forearm cuff
    # (zero weld to pancake!). Mounted directly in thirdmc_r's frame so:
    # - Local -Y points forward along the spatula shaft;
    # - Local +Z points UP at pro_sup_r=+1.55 and flips 180 deg DOWN at pro_sup_r=-1.45!
    palm_pos, palm_quat = _canonical_right_palm_pose()
    thirdmc_r = spec.body("thirdmc_r")
    radius_r = spec.body("radius_r")
    if thirdmc_r is None or radius_r is None:
        raise RuntimeError("Anthro-01 spec missing right hand/forearm bodies")

    cuff_vis = radius_r.add_geom()
    cuff_vis.name = "spatula_forearm_cuff_vis"
    cuff_vis.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    cuff_vis.pos = [0.0, -0.17, 0.0]
    cuff_vis.quat = [0.7071068, 0.7071068, 0.0, 0.0]
    cuff_vis.size = [0.036, 0.030, 0.0]
    cuff_vis.contype = 0
    cuff_vis.conaffinity = 0
    cuff_vis.group = 2
    cuff_vis.rgba = [0.16, 0.52, 0.78, 0.92]

    spat = spec.worldbody.add_body()
    spat.name = SPATULA_BODY_NAME
    spat.pos = palm_pos.tolist()
    spat.quat = palm_quat.tolist()
    sp_fj = spat.add_freejoint()
    sp_fj.name = "spatula_freejoint"

    # Handle along local -Y (non-colliding with fingers via contype=4, conaffinity=0).
    sp_hdl = spat.add_geom()
    sp_hdl.name = "spatula_handle_geom"
    sp_hdl.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    sp_hdl.fromto = [0.0, 0.02, 0.0, 0.0, -0.175, 0.0]
    sp_hdl.size = [0.011, 0.0, 0.0]
    sp_hdl.mass = 0.045
    sp_hdl.contype = 4
    sp_hdl.conaffinity = 0
    sp_hdl.group = 2
    sp_hdl.rgba = [0.16, 0.18, 0.22, 1.0]

    # Offset kitchen-turner neck extending cleanly forward to griddle surface.
    sp_neck = spat.add_geom()
    sp_neck.name = "spatula_neck_geom"
    sp_neck.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    sp_neck.fromto = [0.0, -0.175, 0.0, 0.0, -0.235, -0.015]
    sp_neck.size = [0.007, 0.0, 0.0]
    sp_neck.mass = 0.020
    sp_neck.contype = 4
    sp_neck.conaffinity = 0
    sp_neck.group = 2
    sp_neck.rgba = [0.76, 0.80, 0.84, 1.0]

    # Thin beveled nylon turner blade (0.116 m x 0.124 m x 0.0036 m) lowered 13 mm along the
    # offset neck so live blade glides dead-flush underneath the oblate pancake!
    blade_tilt = _quat_from_axis_angle((1.0, 0.0, 0.0), -0.56)
    sp_blade = spat.add_geom()
    sp_blade.name = SPATULA_BLADE_GEOM
    sp_blade.type = mujoco.mjtGeom.mjGEOM_BOX
    sp_blade.pos = [0.0, -0.280, -0.031]
    sp_blade.quat = blade_tilt.tolist()
    sp_blade.size = [0.058, 0.062, 0.0018]
    sp_blade.mass = 0.045
    sp_blade.contype = 4
    sp_blade.conaffinity = 2  # Collides cleanly with pancake (contype=2), glides flush on griddle!
    sp_blade.priority = 3
    sp_blade.friction = [1.55, 0.030, 0.004]
    sp_blade.solref = [0.014, 1.2]
    sp_blade.solimp = [0.92, 0.98, 0.002, 0.5, 2.0]
    sp_blade.group = 2
    sp_blade.rgba = [0.22, 0.26, 0.32, 1.0]

    # Subtle rear (+Y) and front (-Y) cradle lips ONLY; both +X entry edge and -X flip edge
    # stay razor-thin and unobstructed so the blade wedges cleanly underneath the pancake
    # during the +X scoop and flips it cleanly 180 deg off the -X edge!
    sp_back = spat.add_geom()
    sp_back.name = "spatula_back_lip_geom"
    sp_back.type = mujoco.mjtGeom.mjGEOM_BOX
    sp_back.pos = [0.0, -0.220, 0.008]
    sp_back.quat = blade_tilt.tolist()
    sp_back.size = [0.056, 0.003, 0.010]
    sp_back.mass = 0.005
    sp_back.contype = 4
    sp_back.conaffinity = 2
    sp_back.group = 2
    sp_back.rgba = [0.28, 0.32, 0.38, 1.0]

    sp_front = spat.add_geom()
    sp_front.name = "spatula_front_lip_geom"
    sp_front.type = mujoco.mjtGeom.mjGEOM_BOX
    sp_front.pos = [0.0, -0.340, -0.058]
    sp_front.quat = blade_tilt.tolist()
    sp_front.size = [0.056, 0.003, 0.010]
    sp_front.mass = 0.005
    sp_front.contype = 4
    sp_front.conaffinity = 2
    sp_front.group = 2
    sp_front.rgba = [0.28, 0.32, 0.38, 1.0]

    sp_site = spat.add_site()
    sp_site.name = "spatula_blade_center_site"
    sp_site.pos = [0.0, -0.280, -0.029]
    sp_site.size = [0.010, 0.010, 0.010]
    sp_site.rgba = [0.25, 0.95, 0.35, 0.7]

    # Compliant forearm+palm tool cuff welds anchoring spatula handle to thirdmc_r & radius_r
    # (prevents wrist droop under blade load while preserving full 180-deg pro_sup_r rotation!).
    sp_eq = spec.add_equality()
    sp_eq.name = "spatula_palm_cuff_weld"
    sp_eq.type = mujoco.mjtEq.mjEQ_WELD
    sp_eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    sp_eq.name1 = "thirdmc_r"
    sp_eq.name2 = SPATULA_BODY_NAME
    sp_eq.solref = [0.008, 1.0]
    sp_eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    sp_cuff = spec.add_equality()
    sp_cuff.name = "spatula_forearm_cuff_weld"
    sp_cuff.type = mujoco.mjtEq.mjEQ_WELD
    sp_cuff.objtype = mujoco.mjtObj.mjOBJ_BODY
    sp_cuff.name1 = "radius_r"
    sp_cuff.name2 = SPATULA_BODY_NAME
    sp_cuff.solref = [0.012, 1.0]
    sp_cuff.solimp = [0.92, 0.98, 0.002, 0.5, 2.0]

    # Append extra qpos: batter_ladle_hinge (1) + pancake_disc (7) + spatula (7) = 15.
    extra_qpos = (
        [0.0]
        + [pk_x, pk_y, pk_z, 1.0, 0.0, 0.0, 0.0]
        + palm_pos.tolist()
        + palm_quat.tolist()
    )
    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = list(key.qpos) + extra_qpos
            break

    return spec, rig_meta


class UnweldedPancakeCookingController:
    """Floating-base 416-muscle pancake ladle-pour & beveled-spatula flip controller."""

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        flip_target: str = "plate",
        mode: str = "qp_pancake",
        use_initial_pose_feedback: bool = False,
    ) -> None:
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.flip_target = str(flip_target)
        self.mode = str(mode)
        self.use_initial_pose_feedback = bool(use_initial_pose_feedback)
        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        self._q_stand = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        self._pk_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PANCAKE_BODY_NAME)
        self._pancake_t0 = (
            d_init.body(self._pk_bid).xpos.copy()
            if self._pk_bid >= 0
            else np.array([LADLE_STAND_XY[0] - 0.022, LADLE_STAND_XY[1], 1.0], dtype=np.float64)
        )
        self._griddle_pose_adapted: bool = False
        lh_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ladle_handle_site")
        self._ladle_t0 = (
            d_init.site_xpos[lh_sid].copy()
            if lh_sid >= 0
            else np.array([LADLE_STAND_XY[0] + 0.148, LADLE_STAND_XY[1] + 0.175, 1.007])
        )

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
                self.balance.kp[idx] = 260.0
                self.balance.kd[idx] = 32.0
                self.balance.dof_importance[idx] = 2.5
                if jname in wrist_names:
                    self.balance.kp[idx] = 240.0
                    self.balance.kd[idx] = 22.0
                    self.balance.dof_importance[idx] = 3.6
                if jname == "pro_sup_r":
                    self.balance.kp[idx] = 320.0
                    self.balance.kd[idx] = 20.0
                    self.balance.dof_importance[idx] = 4.8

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
        left_posture: str = "open",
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
                q_seed_work[sh_qadr] = 0.56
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

    def _solve_blade_pose(
        self,
        model: mujoco.MjModel,
        blade_target_xyz: np.ndarray,
        left_target_xyz: np.ndarray,
        q_seed: np.ndarray,
        *,
        pro_sup_r: float = 1.52,
        shoulder_rot_r_bias: float = 0.0,
        left_posture: str = "open",
        right_posture: str = "power_grasp",
        left_wrist_overrides: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Coupling-aware IK targeting the exact spatula blade center site in world frame."""
        # First place the left hand cleanly, then run exact analytical blade-site DLS IK
        # over the right shoulder+elbow joints while keeping wrist pronation/supination locked!
        q = self._solve_pose(
            model,
            {"capitate_l": left_target_xyz},
            q_seed,
            left_posture=left_posture,
            right_posture=right_posture,
            wrist_overrides={
                "pro_sup_r": float(pro_sup_r),
                "flexion_r": 0.0,
                "deviation_r": 0.0,
                **(left_wrist_overrides or {}),
            },
        )
        # Seed bent-elbow chef right arm to avoid straight-elbow downward-blade branch.
        sh_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_elv_r"]])
        el_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["elbow_flexion_r"]])
        ev_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["elv_angle_r"]])
        if float(q[el_r_qadr]) < 0.85:
            q[ev_r_qadr] = 1.35
            q[sh_r_qadr] = 0.65
            q[el_r_qadr] = 1.35
            q = self.topology.apply_couplings(q, clamp_limits=True)

        right_arm_ind = [
            self.topology.name_to_ind[jn]
            for jn in ("elv_angle_r", "shoulder_elv_r", "shoulder_rot_r", "elbow_flexion_r")
        ]
        tm_bid = int(model.body("thirdmc_r").id)
        blade_local = np.array([0.0, -0.280, -0.029], dtype=np.float64)
        blade_n_local = np.array([0.0, math.sin(0.56), math.cos(0.56)], dtype=np.float64)
        d_ik = mujoco.MjData(model)
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        tgt = np.asarray(blade_target_xyz, dtype=np.float64)

        for _ in range(110):
            d_ik.qpos[: wqp.ANTHRO_NQ] = q
            mujoco.mj_forward(model, d_ik)
            r_tm = d_ik.body(tm_bid).xmat.reshape(3, 3)
            r_off = wqp._det_matvec(r_tm, blade_local)
            p_blade = d_ik.body(tm_bid).xpos + r_off
            err_p = tgt - p_blade
            if wqp._det_norm(err_p) < 0.002:
                break
            jacp.fill(0.0)
            jacr.fill(0.0)
            mujoco.mj_jacBody(model, d_ik, jacp, jacr, tm_bid)
            # J_blade = J_p(thirdmc_r) - [r_off]_x J_r(thirdmc_r)
            rx = np.array(
                [
                    [0.0, -r_off[2], r_off[1]],
                    [r_off[2], 0.0, -r_off[0]],
                    [-r_off[1], r_off[0], 0.0],
                ],
                dtype=np.float64,
            )
            j_blade_full = jacp - wqp._det_matmat(rx, jacr)
            c_mat = self.topology.coupling_jacobian(q)
            j_ind = wqp._det_matmat(j_blade_full[:, : wqp.ANTHRO_NV], c_mat)
            j_sub = j_ind[:, right_arm_ind]  # (3, 4)
            # Also add gentle level-blade normal encouragement when pro_sup_r > 0 (scoop/lift).
            if pro_sup_r > 0.5:
                n_w = wqp._det_matvec(r_tm, blade_n_local)
                nx = np.array(
                    [
                        [0.0, -n_w[2], n_w[1]],
                        [n_w[2], 0.0, -n_w[0]],
                        [-n_w[1], n_w[0], 0.0],
                    ],
                    dtype=np.float64,
                )
                j_n = wqp._det_matmat(wqp._det_matmat(-nx, jacr)[:, : wqp.ANTHRO_NV], c_mat)
                j_n_sub = j_n[:, right_arm_ind]
                err_n = np.array([0.0, 0.0, 1.0]) - n_w
                j_aug = np.vstack((j_sub, 0.12 * j_n_sub))
                e_aug = np.concatenate((err_p, 0.12 * err_n))
            else:
                j_aug = j_sub
                e_aug = err_p
            jtj = wqp._det_mattmat(j_aug, j_aug) + 0.025 * np.eye(len(right_arm_ind))
            dq = wqp._det_chol_solve(jtj, wqp._det_mattvec(j_aug, e_aug))
            dq = np.clip(dq, -0.18, 0.18)
            for k_i, ind_idx in enumerate(right_arm_ind):
                qadr = int(self.topology.ind_qposadr[ind_idx])
                q[qadr] = float(q[qadr] + 0.65 * dq[k_i])
            q = self.topology.apply_couplings(q, clamp_limits=True)

        if abs(shoulder_rot_r_bias) > 1e-6:
            sr_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_rot_r"]])
            q[sr_qadr] = float(np.clip(q[sr_qadr] + shoulder_rot_r_bias, -1.55, 1.55))
            q = self.topology.apply_couplings(q, clamp_limits=True)
        return q

    def _build_keyframes(
        self, model: mujoco.MjModel
    ) -> tuple[tuple[tuple[str, float], ...], dict[str, np.ndarray]]:
        gx, gy = GRIDDLE_CENTER_XY
        px, py = PLATE_CENTER_XY
        l0 = self._ladle_t0

        l_park = np.array([0.23, -0.06, 0.98], dtype=np.float64)

        if self.mode == "hot_zone_probe":
            # Intentional fail-closed safety probe: extends bare right hand over griddle hot zone
            # (r_hot=0.098 m < 0.125 m) and squats COM height down 22 cm straight onto griddle!
            phases = (
                ("probe_raise_clear", 0.55),
                ("probe_approach_hot_zone", 0.70),
                ("probe_touch_hot_griddle", 1.75),
            )
            fe_q = int(self.topology.ind_qposadr[self.topology.name_to_ind["flex_extension"]])
            ev_q = int(self.topology.ind_qposadr[self.topology.name_to_ind["elv_angle_r"]])
            sh_q = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_elv_r"]])
            el_q = int(self.topology.ind_qposadr[self.topology.name_to_ind["elbow_flexion_r"]])
            ps_q = int(self.topology.ind_qposadr[self.topology.name_to_ind["pro_sup_r"]])
            q_up = self._q_stand.copy()
            q_up[ev_q] = 1.68
            q_up[sh_q] = 1.25
            q_up[el_q] = 0.25
            q_up[ps_q] = 1.45
            q_up = self.topology.apply_couplings(q_up, clamp_limits=True)

            q_app = q_up.copy()
            q_app[fe_q] = -0.10
            q_app[sh_q] = 1.05
            q_app[el_q] = 0.08
            q_app = self.topology.apply_couplings(q_app, clamp_limits=True)

            q_touch = q_app.copy()
            for jn, v in (
                ("knee_angle_r", 0.85),
                ("knee_angle_l", 0.85),
                ("hip_flexion_r", 0.52),
                ("hip_flexion_l", 0.52),
                ("ankle_angle_r", 0.30),
                ("ankle_angle_l", 0.30),
            ):
                q_touch[int(self.topology.ind_qposadr[self.topology.name_to_ind[jn]])] = v
            q_touch = self.topology.apply_couplings(q_touch, clamp_limits=True)
            return phases, {
                "probe_raise_clear": q_up,
                "probe_approach_hot_zone": q_app,
                "probe_touch_hot_griddle": q_touch,
            }

        phases = (
            ("s0_raise_clear_table", 0.65),
            ("s1_ladle_approach", 0.75),
            ("s1_ladle_pour_batter", 1.05),
            ("s1_ladle_retract_cook_a", 1.35),
            ("s2_spatula_align_left", 0.95),
            ("s2_spatula_slide_under", 1.50),
            ("s2_spatula_lift_clear", 0.90),
            ("s2_spatula_move_to_drop", 0.95),
            ("s2_spatula_flip_invert", 0.45),
            ("s2_spatula_flip_hold", 0.65),
            ("s2_post_flip_cook_or_settle", 1.45),
            ("s2_final_park", 0.85),
        )

        # Stage 0: Raise right arm UP cleanly above z=0.800 m workbench BEFORE extending forward!
        q_raise = self._solve_pose(
            model,
            {
                "capitate_r": np.array([-0.28, -0.02, 1.16]),
                "capitate_l": np.array([0.23, -0.02, 1.06]),
            },
            self._q_stand,
            left_posture="open",
            right_posture="power_grasp",
            wrist_overrides={"pro_sup_r": 1.50, "pro_sup_l": 0.90},
        )

        # Stage 1: Left hand approaches & presses ladle grip down to pour batter onto griddle.
        # Keep exact proven task-2299 arm-IK seeds so spatula sweeps dead-level at z=0.887 m!
        wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
        l_over = np.array([l0[0] + 0.010, l0[1] + 0.025, l0[2] + 0.065], dtype=np.float64)
        l_pour = np.array([l0[0] - 0.015, l0[1] + 0.010, l0[2] - 0.135], dtype=np.float64)
        sp_ready = np.array([gx - 0.145, gy, wb_z + 0.112], dtype=np.float64)

        q_l_app = self._solve_blade_pose(
            model,
            sp_ready,
            l_over,
            q_raise,
            pro_sup_r=1.52,
            left_posture="power_grasp",
            left_wrist_overrides={"pro_sup_l": 0.90},
        )
        q_l_pour = self._solve_blade_pose(
            model,
            sp_ready,
            l_pour,
            q_l_app,
            pro_sup_r=1.52,
            left_posture="power_grasp",
            left_wrist_overrides={"pro_sup_l": 0.90},
        )
        q_cook_a = self._solve_blade_pose(
            model,
            np.array([gx - 0.135, gy, wb_z + 0.052], dtype=np.float64),
            l_park,
            q_l_pour,
            pro_sup_r=1.52,
        )

        # Stage 2: Deterministic cradled spatula sweep dead-flush at z=0.886 m
        # (8 mm below oblate pancake equator -> robust physical scoop with wide vertical margin!).
        pk_est_x = gx - 0.048
        pk_est_y = gy - 0.004
        scoop_dx = 0.025 if self.flip_target == "griddle" else 0.026
        z_flush = GRIDDLE_SURFACE_Z + 0.022
        sp_align = np.array([pk_est_x - 0.125, pk_est_y, z_flush], dtype=np.float64)
        sp_scoop = np.array([pk_est_x + scoop_dx, pk_est_y, z_flush - 0.003], dtype=np.float64)

        q_align = self._solve_blade_pose(model, sp_align, l_park, q_cook_a, pro_sup_r=1.52)
        q_scoop = self._solve_blade_pose(model, sp_scoop, l_park, q_align, pro_sup_r=1.52)

        # Direct branch-preserving upward lift from q_scoop (zero IK branch-flip possible!):
        # flexing elbow + elevating shoulder lifts spatula straight UP +140 mm keeping blade level!
        el_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["elbow_flexion_r"]])
        sh_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_elv_r"]])
        ev_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["elv_angle_r"]])
        ps_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["pro_sup_r"]])
        sr_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_rot_r"]])

        q_lift = q_scoop.copy()
        el_lift = 0.36
        q_lift[el_r_qadr] = float(np.clip(q_lift[el_r_qadr] + el_lift, 0.0, 2.25))
        sh_lift = 0.21 if self.flip_target == "griddle" else 0.215
        q_lift[sh_r_qadr] = float(np.clip(q_lift[sh_r_qadr] + sh_lift, 0.0, 2.20))
        q_lift = self.topology.apply_couplings(q_lift, clamp_limits=True)

        # Direct smooth shoulder-azimuth carry to drop zone (plate center on -X or griddle center):
        q_drop_pre = q_lift.copy()
        if self.flip_target == "griddle":
            # Lift +30 mm higher above the 0.885 m griddle to match plate's freefall airtime!
            q_drop_pre[el_r_qadr] = float(np.clip(q_drop_pre[el_r_qadr] + 0.08, 0.0, 2.25))
            q_drop_pre[sh_r_qadr] = float(np.clip(q_drop_pre[sh_r_qadr] + 0.08, 0.0, 2.20))
            q_drop_pre[ev_r_qadr] = float(np.clip(q_drop_pre[ev_r_qadr] + 0.11, -0.5, 2.2))
        else:
            if self.use_initial_pose_feedback:
                # M29 calibrated opt-in RL teacher: keep golden scoop/lift untouched and add
                # pure freefall drop height during move_to_drop (+0.08 el/sh, ev=-0.195,
                # sr=+0.68) so pancakes clear the 90-deg flip knife-edge (3/3 canon,
                # 10/12 seed=9001, 9/12 seed=7777, 100% plate landing, zero Stage-2 jump).
                q_drop_pre[el_r_qadr] = float(np.clip(q_drop_pre[el_r_qadr] + 0.08, 0.0, 2.25))
                q_drop_pre[sh_r_qadr] = float(np.clip(q_drop_pre[sh_r_qadr] + 0.08, 0.0, 2.20))
                ev_drop = -0.195
            else:
                ev_drop = -0.18
            q_drop_pre[ev_r_qadr] = float(np.clip(q_drop_pre[ev_r_qadr] + ev_drop, -0.5, 2.2))
        q_drop_pre = self.topology.apply_couplings(q_drop_pre, clamp_limits=True)

        # Crisp forearm pronation + shoulder roll flick (125+ deg blade inversion + ~13-18 cm
        # drop height so pancake cleanly completes 180-deg tumble to cos(theta) = -1.00!).
        q_flip = q_drop_pre.copy()
        q_flip[ps_r_qadr] = -1.57
        sr_add = (
            0.68
            if (self.use_initial_pose_feedback and self.flip_target == "plate")
            else (0.72 if self.flip_target == "griddle" else 0.60)
        )
        q_flip[sr_r_qadr] = float(np.clip(q_flip[sr_r_qadr] + sr_add, -1.55, 1.55))
        fl_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["flexion_r"]])
        q_flip[fl_r_qadr] = -0.35
        q_flip = self.topology.apply_couplings(q_flip, clamp_limits=True)

        q_clear_after = q_flip.copy()
        q_clear_after[el_r_qadr] = float(np.clip(q_clear_after[el_r_qadr] + 0.30, 0.0, 2.25))
        q_clear_after[sh_r_qadr] = float(np.clip(q_clear_after[sh_r_qadr] + 0.32, 0.0, 2.20))
        q_clear_after[ev_r_qadr] = float(np.clip(q_clear_after[ev_r_qadr] + 0.25, -0.5, 2.20))
        q_clear_after = self.topology.apply_couplings(q_clear_after, clamp_limits=True)
        r_park_high = np.array([-0.26, -0.02, 1.14], dtype=np.float64)
        q_park = self._solve_pose(
            model,
            {"capitate_r": r_park_high, "capitate_l": l_park},
            q_clear_after,
            left_posture="open",
            right_posture="power_grasp",
            wrist_overrides={"pro_sup_r": 0.80},
        )
        return phases, {
            "s0_raise_clear_table": q_raise,
            "s1_ladle_approach": q_l_app,
            "s1_ladle_pour_batter": q_l_pour,
            "s1_ladle_retract_cook_a": q_cook_a,
            "s2_spatula_align_left": q_align,
            "s2_spatula_slide_under": q_scoop,
            "s2_spatula_lift_clear": q_lift,
            "s2_spatula_move_to_drop": q_drop_pre,
            "s2_spatula_flip_invert": q_flip,
            "s2_spatula_flip_hold": q_flip,
            "s2_post_flip_cook_or_settle": q_clear_after,
            "s2_final_park": q_park,
        }

    def _adapt_stage2_to_griddle_pancake(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Re-target Stage 2 spatula scoop & flip to the settled pancake XY on the griddle.

        Called ONLY when ``use_initial_pose_feedback=True`` (opt-in RL distillation teacher
        matching the live pancake XYZ already present in ``obs[1515:1518]``).
        """
        if self._pk_bid < 0 or self.mode != "qp_pancake":
            return
        gx, gy = GRIDDLE_CENTER_XY
        pk_xyz = data.body(self._pk_bid).xpos
        # Nominal settled pancake rests near (gx - 0.024, gy - 0.004); keep bounded IK window
        # (dy_g in [-6mm, +10mm], dx_g in [-6mm, +6mm]) so spatula clears griddle rim cleanly
        # while catching +Y ladle-bounce trials cleanly on the flip edge.
        dx_g = float(np.clip(float(pk_xyz[0]) - (gx - 0.024), -0.006, 0.006))
        dy_g = float(np.clip(float(pk_xyz[1]) - (gy - 0.004), -0.006, 0.010))
        pk_est_x = gx - 0.048 + dx_g
        pk_est_y = gy - 0.004 + dy_g
        z_flush = GRIDDLE_SURFACE_Z + 0.022
        scoop_dx = 0.025 if self.flip_target == "griddle" else 0.026
        sp_align = np.array([pk_est_x - 0.125, pk_est_y, z_flush], dtype=np.float64)
        sp_scoop = np.array([pk_est_x + scoop_dx, pk_est_y, z_flush - 0.003], dtype=np.float64)
        l_park = np.array([0.23, -0.06, 0.98], dtype=np.float64)
        q_cook_a = self._keyframes["s1_ladle_retract_cook_a"]

        q_align = self._solve_blade_pose(model, sp_align, l_park, q_cook_a, pro_sup_r=1.52)
        q_scoop = self._solve_blade_pose(model, sp_scoop, l_park, q_align, pro_sup_r=1.52)

        el_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["elbow_flexion_r"]])
        sh_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_elv_r"]])
        ev_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["elv_angle_r"]])
        ps_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["pro_sup_r"]])
        sr_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["shoulder_rot_r"]])
        fl_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["flexion_r"]])

        q_lift = q_scoop.copy()
        el_lift = 0.40 if self.flip_target == "plate" else 0.36
        sh_lift = 0.235 if self.flip_target == "plate" else 0.21
        q_lift[el_r_qadr] = float(np.clip(q_lift[el_r_qadr] + el_lift, 0.0, 2.25))
        q_lift[sh_r_qadr] = float(np.clip(q_lift[sh_r_qadr] + sh_lift, 0.0, 2.20))
        q_lift = self.topology.apply_couplings(q_lift, clamp_limits=True)

        q_drop_pre = q_lift.copy()
        if self.flip_target == "griddle":
            q_drop_pre[el_r_qadr] = float(np.clip(q_drop_pre[el_r_qadr] + 0.08, 0.0, 2.25))
            q_drop_pre[sh_r_qadr] = float(np.clip(q_drop_pre[sh_r_qadr] + 0.08, 0.0, 2.20))
            q_drop_pre[ev_r_qadr] = float(np.clip(q_drop_pre[ev_r_qadr] + 0.11, -0.5, 2.2))
        else:
            ev_drop = -0.195 - 1.5 * dx_g
            q_drop_pre[ev_r_qadr] = float(np.clip(q_drop_pre[ev_r_qadr] + ev_drop, -0.5, 2.2))
        q_drop_pre = self.topology.apply_couplings(q_drop_pre, clamp_limits=True)

        q_flip = q_drop_pre.copy()
        q_flip[ps_r_qadr] = -1.57
        sr_add = 0.68 if self.flip_target == "plate" else 0.72
        q_flip[sr_r_qadr] = float(np.clip(q_flip[sr_r_qadr] + sr_add, -1.55, 1.55))
        q_flip[fl_r_qadr] = -0.35
        q_flip = self.topology.apply_couplings(q_flip, clamp_limits=True)

        q_clear_after = q_flip.copy()
        q_clear_after[el_r_qadr] = float(np.clip(q_clear_after[el_r_qadr] + 0.30, 0.0, 2.25))
        q_clear_after[sh_r_qadr] = float(np.clip(q_clear_after[sh_r_qadr] + 0.32, 0.0, 2.20))
        q_clear_after[ev_r_qadr] = float(np.clip(q_clear_after[ev_r_qadr] + 0.25, -0.5, 2.20))
        q_clear_after = self.topology.apply_couplings(q_clear_after, clamp_limits=True)

        self._keyframes["s2_spatula_align_left"] = q_align
        self._keyframes["s2_spatula_slide_under"] = q_scoop
        self._keyframes["s2_spatula_lift_clear"] = q_lift
        self._keyframes["s2_spatula_move_to_drop"] = q_drop_pre
        self._keyframes["s2_spatula_flip_invert"] = q_flip
        self._keyframes["s2_spatula_flip_hold"] = q_flip
        self._keyframes["s2_post_flip_cook_or_settle"] = q_clear_after

    def reset(self, tonic: float = 0.05, start_time_s: float = 0.0) -> None:
        self.balance.reset(tonic, start_time_s)
        self._start_time = float(start_time_s)
        self._q_cmd = self._q_stand.copy()
        self._griddle_pose_adapted = False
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
                if (
                    self.use_initial_pose_feedback
                    and self.flip_target == "griddle"
                    and not self._griddle_pose_adapted
                    and phase_name == "s2_spatula_align_left"
                ):
                    self._adapt_stage2_to_griddle_pancake(model, data)
                    self._griddle_pose_adapted = True
                q_from = self._q_stand if idx == 0 else self._keyframes[self._bounds[idx - 1][0]]
                q_to = self._keyframes[pname]
                u_t = min(1.0, max(0.0, (t_rel - t0) / max(t1 - t0, 1e-9)))
                s = u_t * u_t * (3.0 - 2.0 * u_t)
                break

        q_target = self.topology.apply_couplings((1.0 - s) * q_from + s * q_to, clamp_limits=True)
        alpha = 0.72 if phase_name == "s2_spatula_flip_invert" else 0.22
        self._q_cmd = (1.0 - alpha) * self._q_cmd + alpha * q_target
        self._q_cmd = self.topology.apply_couplings(self._q_cmd, clamp_limits=True)
        self.balance.q_ref[:] = self._q_cmd
        if self.mode == "hot_zone_probe":
            self.balance.COM_Y_OFFSET_M = -0.025
            if phase_name == "probe_touch_hot_griddle":
                self.balance.com_init[2] = float(0.995 - 0.24 * s)

        ctrl, bal_info = self.balance.compute_ctrl(model, data)
        info = {
            "phase": phase_name,
            "phase_progress": round(float(s), 4),
            "flip_target": self.flip_target,
            "com_z_m": float(bal_info["com_z_m"]),
            "pelvis_tilt_deg": float(bal_info["pelvis_tilt_deg"]),
        }
        self.last_info = info
        return ctrl, info


def run_pancake_cooking_trial(
    spec_trial: PancakeTrialSpec,
    *,
    lod: str = "lod0",
) -> dict[str, Any]:
    """Run one deterministic floating-base MuJoCo 4.1.0 pancake cooking trial."""
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering=spec_trial.covering,
    )
    scene_spec, _ = build_pancake_cooking_scene_spec(
        rig_config=cfg,
        pancake_dx_m=spec_trial.pancake_dx_m,
        pancake_dy_m=spec_trial.pancake_dy_m,
        pancake_mass_scale=spec_trial.pancake_mass_scale,
        lod=lod,
        covering="none",
    )
    model = scene_spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl_obj = UnweldedPancakeCookingController(
        model,
        topo,
        data_ref=data,
        flip_target=spec_trial.flip_target,
        mode=spec_trial.mode,
    )
    ctrl_obj.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    pk_bid = int(model.body(PANCAKE_BODY_NAME).id)
    pk_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PANCAKE_GEOM_NAME))
    hot_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, GRIDDLE_HOT_GEOM))
    plate_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PLATE_TOP_GEOM))
    blade_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, SPATULA_BLADE_GEOM))

    hand_arm_bids = frozenset(
        int(model.body(nm).id)
        for nm in (
            list(wqp.HAND_COLLISION_BODIES_L)
            + list(wqp.HAND_COLLISION_BODIES_R)
            + ["radius_l", "ulna_l", "radius_r", "ulna_r"]
        )
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
    )

    dt_sub = float(model.opt.timestep)
    frame_skip = 5
    step_dt = dt_sub * frame_skip
    total_steps = max(1, int(round(float(spec_trial.duration_s) / step_dt)))
    push_vec = np.asarray(spec_trial.push_force_n, dtype=np.float64)
    has_push = bool(np.linalg.norm(push_vec) > 1e-6 and spec_trial.push_duration_s > 0.0)
    push_t0 = float(spec_trial.push_start_s)
    push_t1 = push_t0 + float(spec_trial.push_duration_s)

    side_a_cook_s = 0.0
    side_b_cook_s = 0.0
    batter_centered_on_griddle = False
    min_griddle_radial_err_m = 1.0
    spatula_contact_substeps = 0
    max_pancake_lift_z_m = float(data.body(pk_bid).xpos[2])
    min_pancake_z_m = float(data.body(pk_bid).xpos[2])
    min_pancake_up_cos = 1.0
    hot_zone_hand_contacts = 0
    floor_drop = False
    end_tilt = 0.0
    end_pk_cos = 1.0
    end_on_plate = False
    end_on_griddle = False

    gx, gy = GRIDDLE_CENTER_XY
    px, py = PLATE_CENTER_XY

    for _ in range(total_steps):
        if spec_trial.mode == "tonic_limp":
            ctrl = np.full(wqp.ANTHRO_NU, 0.05, dtype=np.float64)
        else:
            ctrl, _ = ctrl_obj.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = ctrl

        aborted = False
        for _ in range(frame_skip):
            data.xfrc_applied[:] = 0.0
            if has_push and push_t0 <= float(data.time) < push_t1:
                data.xfrc_applied[torso_id, :3] = push_vec
            mujoco.mj_step(model, data)
            snap = monitor.sample_substep(model, data)
            if not snap["nan_free"]:
                aborted = True
                break

            pk_xyz = data.body(pk_bid).xpos
            pk_z = float(pk_xyz[2])
            if pk_z > max_pancake_lift_z_m:
                max_pancake_lift_z_m = pk_z
            if pk_z < min_pancake_z_m:
                min_pancake_z_m = pk_z
            if pk_z < compose_anthro_scene.WORKBENCH_SURFACE_Z - 0.10:
                floor_drop = True

            pk_cos = float(data.body(pk_bid).xmat[8])
            if pk_cos < min_pancake_up_cos:
                min_pancake_up_cos = pk_cos

            on_griddle_now = False
            on_plate_now = False
            for cid in range(int(data.ncon)):
                con = data.contact[cid]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == pk_gid and g2 == hot_gid) or (g2 == pk_gid and g1 == hot_gid):
                    on_griddle_now = True
                elif (g1 == pk_gid and g2 == plate_gid) or (g2 == pk_gid and g1 == plate_gid):
                    on_plate_now = True
                elif (g1 == pk_gid and g2 == blade_gid) or (g2 == pk_gid and g1 == blade_gid):
                    spatula_contact_substeps += 1
                elif g1 == hot_gid or g2 == hot_gid:
                    ob = int(model.geom_bodyid[g2 if g1 == hot_gid else g1])
                    if ob in hand_arm_bids:
                        hot_zone_hand_contacts += 1

            if on_griddle_now:
                r_err = math.hypot(float(pk_xyz[0]) - gx, float(pk_xyz[1]) - gy)
                if r_err < min_griddle_radial_err_m:
                    min_griddle_radial_err_m = r_err
                if r_err <= 0.085:
                    batter_centered_on_griddle = True
                if pk_cos > 0.85:
                    side_a_cook_s += dt_sub
                elif pk_cos < -0.85:
                    side_b_cook_s += dt_sub

            end_pk_cos = pk_cos
            end_on_plate = bool(
                on_plate_now
                or (
                    math.hypot(float(pk_xyz[0]) - px, float(pk_xyz[1]) - py) <= 0.138
                    and abs(pk_z - (PLATE_SURFACE_Z + PANCAKE_HALF_H_M)) <= 0.025
                )
            )
            end_on_griddle = bool(
                on_griddle_now
                or (
                    math.hypot(float(pk_xyz[0]) - gx, float(pk_xyz[1]) - gy) <= 0.125
                    and abs(pk_z - (GRIDDLE_SURFACE_Z + PANCAKE_HALF_H_M)) <= 0.025
                )
            )
        data.xfrc_applied[:] = 0.0
        if aborted:
            break
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)

    rig_sum = monitor.summary()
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
        if hot_zone_hand_contacts != 0:
            failures.append("hot_zone_hand_contact")
        if not batter_centered_on_griddle:
            failures.append("batter_not_centered_on_griddle")
        if side_a_cook_s < COOK_TARGET_SIDE_A_S:
            failures.append("side_a_undercooked")
        if spatula_contact_substeps < 20:
            failures.append("spatula_did_not_engage_pancake")
        if floor_drop:
            failures.append("pancake_dropped_to_floor")
        if end_pk_cos > -0.95:
            failures.append("pancake_not_inverted_180deg")
        if spec_trial.flip_target == "griddle":
            if not end_on_griddle:
                failures.append("pancake_not_landed_on_griddle")
            if side_b_cook_s < COOK_TARGET_SIDE_B_S:
                failures.append("side_b_undercooked")
        else:
            if not end_on_plate:
                failures.append("pancake_not_landed_on_plate")
        if rig_sum["tether_peak_tension_n"] > 1e-6:
            failures.append("unexpected_tether_load")
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.80:
            failures.append("pelvis_height_below_0p80m")
        if end_tilt > 16.0:
            failures.append("end_pelvis_tilt_exceeded")

    passed = len(failures) == 0
    return {
        "schema": PANCAKE_COOKING_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "trial": spec_trial.name,
        "passed": passed,
        "failure_reasons": failures,
        "summary": {
            "flip_target": spec_trial.flip_target,
            "batter_centered_on_griddle": batter_centered_on_griddle,
            "min_griddle_radial_err_mm": round(min_griddle_radial_err_m * 1000.0, 2),
            "side_a_cook_s": round(side_a_cook_s, 3),
            "side_b_cook_s": round(side_b_cook_s, 3),
            "spatula_contact_substeps": int(spatula_contact_substeps),
            "max_pancake_lift_z_m": round(max_pancake_lift_z_m, 4),
            "min_pancake_z_m": round(min_pancake_z_m, 4),
            "min_pancake_up_cos": round(min_pancake_up_cos, 4),
            "end_pancake_up_cos": round(end_pk_cos, 4),
            "end_on_plate": end_on_plate,
            "end_on_griddle": end_on_griddle,
            "floor_drop": floor_drop,
            "hot_zone_hand_contacts": int(hot_zone_hand_contacts),
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "tether_peak_tension_n": rig_sum["tether_peak_tension_n"],
            "non_rubber_floor_contacts": rig_sum["non_rubber_floor_contacts"],
            "e_stop_reason": rig_sum["e_stop_reason"],
            "nan_free": rig_sum["nan_free"],
        },
    }


def build_default_pancake_trials() -> tuple[PancakeTrialSpec, ...]:
    """Return the 6 canonical Milestone 22 Track B pancake cooking verification trials."""
    return (
        PancakeTrialSpec(name="nominal_ladle_pour_and_flip_to_plate", flip_target="plate"),
        PancakeTrialSpec(name="two_sided_griddle_flip_and_cook", flip_target="griddle"),
        PancakeTrialSpec(
            name="perturbed_pancake_offset_and_mass",
            flip_target="plate",
            pancake_dx_m=0.005,
            pancake_dy_m=-0.005,
            pancake_mass_scale=1.15,
        ),
        PancakeTrialSpec(
            name="mid_flip_torso_nudge_recovery",
            flip_target="plate",
            push_force_n=(35.0, 0.0, 0.0),
            push_start_s=5.80,
            push_duration_s=0.15,
        ),
        PancakeTrialSpec(
            name="fail_closed_tonic_limp_collapse",
            mode="tonic_limp",
            duration_s=3.0,
            expect_pass=True,
            expect_tether_arrest=True,
        ),
        PancakeTrialSpec(
            name="fail_closed_hot_zone_hand_contact",
            mode="hot_zone_probe",
            duration_s=3.0,
            expect_pass=False,
            expect_hot_zone_violation=True,
        ),
    )


def run_pancake_cooking_suite(*, lod: str = "lod0") -> dict[str, Any]:
    """Execute the 6-check Milestone 22 Track B pancake cooking verification suite."""
    trials: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    failures: list[str] = []
    for spec_t in build_default_pancake_trials():
        rep = run_pancake_cooking_trial(spec_t, lod=lod)
        trials[spec_t.name] = rep
        if spec_t.expect_pass:
            ok = bool(rep["passed"])
        elif spec_t.expect_hot_zone_violation:
            ok = bool(
                not rep["passed"]
                and "hot_zone_hand_contact" in rep["failure_reasons"]
                and rep["summary"]["hot_zone_hand_contacts"] > 0
                and rep["summary"]["nan_free"]
            )
        else:
            ok = bool(not rep["passed"] and rep["summary"]["nan_free"])
        checks[spec_t.name] = ok
        if not ok:
            failures.append(f"{spec_t.name}: {rep['failure_reasons']}")
    return {
        "schema": PANCAKE_COOKING_SUITE_SCHEMA,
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
    parser = argparse.ArgumentParser(description="Milestone 22 Track B pancake cooking suite.")
    parser.add_argument("--mode", choices=("nominal", "griddle", "suite"), default="suite")
    parser.add_argument("--lod", choices=("lod0", "lod1", "lod2"), default="lod0")
    args = parser.parse_args(argv)
    if args.mode == "nominal":
        rep = run_pancake_cooking_trial(build_default_pancake_trials()[0], lod=args.lod)
    elif args.mode == "griddle":
        rep = run_pancake_cooking_trial(build_default_pancake_trials()[1], lod=args.lod)
    else:
        rep = run_pancake_cooking_suite(lod=args.lod)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
