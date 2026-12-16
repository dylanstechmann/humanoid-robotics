#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle whole-citrus fruit juicing controller & suite (Milestone 22 Track A).

Composes Anthro-01 under ``pelvis_weld_stand=False`` with the shared
``SafetyHarnessRig`` (slack overhead fall-arrest tether + ``elastomer_rubber``
non-marking floor protection), the calibrated ``z = 0.800 m`` workbench, a
free-standing weighted manual citrus press (hinged lever arm + press plunger +
conical cup), a dynamic whole citrus fruit proxy, and a collection cup.

Workflow (single unbroken zero-reset dynamic rollout, zero object welding,
zero ``qpos`` rewrites, zero moving-object pose oracle):
1. Stage 1 (``UnweldedPickPlaceStepper``): Left hand acquires the whole citrus
   fruit from the workbench staging pad using zero-oracle tactile fingertip
   feedback, lifts it clear, transports it over the open juicer press cup, and
   releases it cleanly inside the cup.
2. Stage 2 (Bimanual Press & Extract, sharing the same continuous
   ``UnweldedStandBalanceController`` with zero reset): Left hand stabilizes
   the free-standing juicer base collar while the right hand engages the hinged
   press lever and drives a controlled downward stroke, compressing the citrus
   against the cup floor to accumulate real contact-force juice yield (mL)
   without tipping the base or pinching fingers.
3. Lever returns open and Anthro-01 settles upright in bilateral standing
   balance with ``0.0 N`` tether load and ``0`` non-rubber floor contacts.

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
    unwelded_manipulation_qp as ump,
    workbench_reach_qp as wqp,
)

FRUIT_JUICING_SCHEMA = "humanoid-robotics/unwelded-fruit-juicing-trial/1"
FRUIT_JUICING_SUITE_SCHEMA = "humanoid-robotics/unwelded-fruit-juicing-suite/1"

JUICING_WORKBENCH_POS: tuple[float, float, float] = compose_anthro_scene.DEFAULT_WORKBENCH_POS
JUICER_BASE_POS: tuple[float, float, float] = (
    -0.140,
    -0.445,
    compose_anthro_scene.WORKBENCH_SURFACE_Z,
)
FRUIT_STAGE_POS: tuple[float, float, float] = (
    0.175,
    -0.400,
    compose_anthro_scene.WORKBENCH_SURFACE_Z,
)
JUICE_CUP_POS: tuple[float, float, float] = (
    -0.140,
    -0.325,
    compose_anthro_scene.WORKBENCH_SURFACE_Z,
)

# Whole citrus fruit proxy matching Anthro-01 tactile grasp envelope (58 mm diameter x 140 mm tall, 0.18 kg).
FRUIT_RADIUS_M: float = 0.029
FRUIT_HALF_CYL_M: float = 0.070
FRUIT_HEIGHT_M: float = 2.0 * FRUIT_HALF_CYL_M
FRUIT_MASS_KG: float = 0.18
JUICER_BASE_MASS_KG: float = 2.80

FRUIT_BODY_NAME = "citrus_fruit"
FRUIT_GEOM_NAME = "citrus_fruit_geom"
JUICER_BASE_BODY = "juicer_base"
JUICER_LEVER_BODY = "juicer_lever"
JUICER_LEVER_JOINT = "juicer_lever_joint"
JUICER_PLUNGER_GEOM = "juicer_plunger_geom"
JUICE_CUP_BODY = "juice_cup"

CRUSH_FORCE_THRESHOLD_N: float = 9.0
YIELD_ML_PER_NS: float = 3.20
MAX_CITRUS_YIELD_ML: float = 85.0

STAGE1_PHASE_STEPS: dict[str, int] = {
    "hover": 160,
    "pre_grasp": 140,
    "pinch_close": 160,
    "lift": 150,
    "hold": 50,
    "transport": 190,
    "place": 220,
}

STAGE2_PHASES: tuple[tuple[str, float], ...] = (
    ("s2_lift_clear_cup", 0.60),
    ("s2_bimanual_position", 0.90),
    ("s2_press_mid_arc", 0.70),
    ("s2_press_down_stroke", 1.10),
    ("s2_press_hold_extract", 3.15),
    ("s2_lever_return_open", 0.75),
    ("s2_final_settle", 0.65),
)


@dataclass(frozen=True)
class FruitJuicingTrialSpec:
    """Configuration for a single Milestone 22 Track A fruit juicing trial."""

    name: str
    fruit_dx_m: float = 0.0
    fruit_dy_m: float = 0.0
    fruit_mass_scale: float = 1.0
    include_fruit: bool = True
    covering: str = "elastomer_rubber"
    mode: str = "qp_juicing"
    duration_s: float = 18.60
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_start_s: float = 12.60
    push_duration_s: float = 0.15
    expect_pass: bool = True
    expect_tether_arrest: bool = False


def build_fruit_juicing_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    fruit_pos_xyz: tuple[float, float, float] = FRUIT_STAGE_POS,
    fruit_mass_scale: float = 1.0,
    include_fruit: bool = True,
    lod: str = "lod1",
    covering: str = "none",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 fruit juicing scene with manual press & citrus."""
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
        workbench_pos=JUICING_WORKBENCH_POS,
    )
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    # 1. Free-standing weighted manual citrus press (juicer_base + hinged juicer_lever).
    jx, jy, jz = (float(v) for v in JUICER_BASE_POS)
    jbase = spec.worldbody.add_body()
    jbase.name = JUICER_BASE_BODY
    jbase.pos = [jx, jy, jz]
    j_fj = jbase.add_freejoint()
    j_fj.name = "juicer_base_freejoint"

    # Weighted cast-iron non-slip baseplate (0.34 m x 0.27 m x 0.024 m, 4.4 kg)
    # preserving Stage-1/2 clearance while keeping min_base_upright_cos >= 0.997!
    bplate = jbase.add_geom()
    bplate.name = "juicer_base_plate"
    bplate.type = mujoco.mjtGeom.mjGEOM_BOX
    bplate.pos = [-0.025, 0.018, 0.012]
    bplate.size = [0.170, 0.135, 0.012]
    bplate.mass = 4.40
    bplate.friction = [1.5, 0.05, 0.01]
    bplate.solref = [0.014, 1.0]
    bplate.group = 2
    bplate.rgba = [0.22, 0.25, 0.30, 1.0]

    # Rear stanchion column set back at y=-0.116 (giving +38 mm open fingertip clearance behind
    # the press cup during Stage-1 release on low-friction polymer coverings!).
    stanch = jbase.add_geom()
    stanch.name = "juicer_stanchion"
    stanch.type = mujoco.mjtGeom.mjGEOM_BOX
    stanch.pos = [0.0, -0.116, 0.260]
    stanch.size = [0.026, 0.018, 0.245]
    stanch.mass = 0.45
    stanch.group = 2
    stanch.rgba = [0.68, 0.72, 0.77, 1.0]

    # Top bridge arm supporting the vertical rack-and-pinion plunger guide above cup center.
    bridge = jbase.add_geom()
    bridge.name = "juicer_top_bridge"
    bridge.type = mujoco.mjtGeom.mjGEOM_BOX
    bridge.pos = [0.0, -0.052, 0.505]
    bridge.size = [0.026, 0.084, 0.014]
    bridge.mass = 0.15
    bridge.group = 2
    bridge.rgba = [0.68, 0.72, 0.77, 1.0]

    # Left-side (+X) ergonomic stabilization grip bar (clear of Stage 1 y=-0.42 corridor,
    # extending toward the operator at y_world=-0.275 for comfortable bimanual bracing).
    stab = jbase.add_geom()
    stab.name = "juicer_stab_collar"
    stab.type = mujoco.mjtGeom.mjGEOM_BOX
    stab.pos = [0.120, 0.165, 0.115]
    stab.size = [0.032, 0.042, 0.075]
    stab.mass = 0.16
    stab.friction = [1.2, 0.03, 0.01]
    stab.group = 2
    stab.rgba = [0.18, 0.48, 0.62, 1.0]

    stab_site = jbase.add_site()
    stab_site.name = "juicer_stab_site"
    stab_site.pos = [0.120, 0.165, 0.192]
    stab_site.size = [0.012, 0.012, 0.012]
    stab_site.rgba = [0.2, 0.9, 0.9, 0.6]

    # Open press cup centered at (0.0, +0.010, z_floor_top=0.042 -> world 0.842 m).
    cup_y = 0.010
    cup_floor = jbase.add_geom()
    cup_floor.name = "juicer_cup_floor"
    cup_floor.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    cup_floor.pos = [0.0, cup_y, 0.030]
    cup_floor.size = [0.062, 0.012, 0.0]
    cup_floor.mass = 0.08
    cup_floor.friction = [1.0, 0.03, 0.008]
    cup_floor.group = 2
    cup_floor.rgba = [0.76, 0.80, 0.84, 1.0]

    # Four press cup catchment walls (inner opening 0.110 m x 0.110 m, rim z=0.922 m).
    wall_specs = (
        ("juicer_cup_wall_px", [0.061, cup_y, 0.082], [0.006, 0.064, 0.042]),
        ("juicer_cup_wall_nx", [-0.061, cup_y, 0.082], [0.006, 0.064, 0.042]),
        ("juicer_cup_wall_py", [0.0, cup_y + 0.061, 0.082], [0.064, 0.006, 0.042]),
        ("juicer_cup_wall_ny", [0.0, cup_y - 0.061, 0.082], [0.064, 0.006, 0.042]),
    )
    for wname, wpos, wsize in wall_specs:
        wg = jbase.add_geom()
        wg.name = wname
        wg.type = mujoco.mjtGeom.mjGEOM_BOX
        wg.pos = wpos
        wg.size = wsize
        wg.mass = 0.02
        wg.friction = [0.6, 0.01, 0.002]
        wg.group = 2
        wg.rgba = [0.72, 0.76, 0.82, 0.85]

    cup_site = jbase.add_site()
    cup_site.name = "juicer_press_cup_site"
    cup_site.pos = [0.0, cup_y, 0.044]
    cup_site.size = [0.014, 0.014, 0.014]
    cup_site.rgba = [1.0, 0.65, 0.1, 0.7]

    # Visual front spout.
    spout = jbase.add_geom()
    spout.name = "juicer_spout"
    spout.type = mujoco.mjtGeom.mjGEOM_BOX
    spout.pos = [0.0, 0.086, 0.044]
    spout.size = [0.014, 0.024, 0.006]
    spout.mass = 0.01
    spout.contype = 0
    spout.conaffinity = 0
    spout.group = 2
    spout.rgba = [0.80, 0.84, 0.88, 1.0]

    # Hinged side press lever with spring return holding q=0 wide open during Stage 1,
    # and ~1.1:1 mechanical advantage (r_handle=0.34 m vs rack_ratio=0.315 m/rad)
    # requiring only ~4 N spring preload so gentle hand force yields >50 N citrus crush.
    lever = jbase.add_body()
    lever.name = JUICER_LEVER_BODY
    lever.pos = [-0.082, -0.075, 0.255]

    lj = lever.add_joint()
    lj.name = JUICER_LEVER_JOINT
    lj.type = mujoco.mjtJoint.mjJNT_HINGE
    lj.axis = [-1.0, 0.0, 0.0]
    lj.limited = True
    lj.range = [-0.02, 1.55]
    lj.stiffness = [1.42, 0.0, 0.0]
    lj.springref = -0.88
    lj.damping = [0.42, 0.0, 0.0]
    lj.armature = 0.015

    # Lever arm beam extending up & forward (r=0.34 m) to right-hand crossbar handle.
    lbeam = lever.add_geom()
    lbeam.name = "juicer_lever_beam"
    lbeam.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    lbeam.fromto = [0.0, 0.0, 0.0, -0.015, 0.290, 0.175]
    lbeam.size = [0.011, 0.0, 0.0]
    lbeam.mass = 0.08
    lbeam.group = 2
    lbeam.rgba = [0.80, 0.83, 0.87, 1.0]

    # Ergonomic T-bar crossbar handle positioned cleanly inside the -X baseplate footprint.
    lhandle = lever.add_geom()
    lhandle.name = "juicer_lever_handle"
    lhandle.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    lhandle.fromto = [-0.095, 0.290, 0.175, 0.060, 0.290, 0.175]
    lhandle.size = [0.018, 0.0, 0.0]
    lhandle.mass = 0.06
    lhandle.friction = [1.2, 0.03, 0.01]
    lhandle.group = 2
    lhandle.rgba = [0.16, 0.20, 0.26, 1.0]

    hsite = lever.add_site()
    hsite.name = "juicer_handle_site"
    hsite.pos = [-0.035, 0.290, 0.175]
    hsite.size = [0.014, 0.014, 0.014]
    hsite.rgba = [0.2, 0.95, 0.3, 0.7]

    # Vertical rack-and-pinion plunger body coupled to juicer_lever_joint via mjEQ_JOINT.
    # Open z_base=0.475 (world 1.275 m, bottom 1.261 m > 33 mm above Stage 1 thumb apex -> 0 pinches!);
    # at q_lever=0.98 rad, drops 0.315*0.98 = 0.309 m -> disc bottom z_world=0.952 m,
    # firmly compressing the citrus inside the press cup!
    pbody = jbase.add_body()
    pbody.name = "juicer_plunger_body"
    pbody.pos = [0.0, cup_y, 0.475]

    pj = pbody.add_joint()
    pj.name = "juicer_plunger_slide"
    pj.type = mujoco.mjtJoint.mjJNT_SLIDE
    pj.axis = [0.0, 0.0, -1.0]
    pj.limited = True
    pj.range = [-0.01, 0.40]
    pj.damping = [1.0, 0.0, 0.0]
    pj.armature = 0.01

    prod = pbody.add_geom()
    prod.name = "juicer_plunger_strut"
    prod.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    prod.fromto = [0.0, 0.0, 0.0, 0.0, 0.0, 0.12]
    prod.size = [0.009, 0.0, 0.0]
    prod.mass = 0.04
    prod.contype = 0
    prod.conaffinity = 0
    prod.group = 2
    prod.rgba = [0.74, 0.78, 0.82, 1.0]

    plunger = pbody.add_geom()
    plunger.name = JUICER_PLUNGER_GEOM
    plunger.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    plunger.pos = [0.0, 0.0, 0.0]
    plunger.size = [0.054, 0.014, 0.0]
    plunger.mass = 0.08
    plunger.priority = 2
    plunger.friction = [1.10, 0.03, 0.008]
    plunger.solref = [0.024, 1.2]
    plunger.solimp = [0.85, 0.95, 0.012, 0.5, 2.0]
    plunger.group = 2
    plunger.rgba = [0.86, 0.89, 0.92, 1.0]

    # Toggle-cam rack-and-pinion linkage (q_slide = 0.61*q - 0.23*q^2):
    # fast approach through free air + ~1.4:1 toggle mechanical advantage at crush!
    rack_eq = spec.add_equality()
    rack_eq.name = "juicer_rack_pinion_eq"
    rack_eq.type = mujoco.mjtEq.mjEQ_JOINT
    rack_eq.name1 = "juicer_plunger_slide"
    rack_eq.name2 = JUICER_LEVER_JOINT
    rack_eq.data[:5] = [0.0, 0.62, -0.24, 0.0, 0.0]
    rack_eq.solref = [0.010, 1.0]
    rack_eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # 2. Juice collection cup positioned beneath the front spout.
    cx, cy, cz = (float(v) for v in JUICE_CUP_POS)
    jcup = spec.worldbody.add_body()
    jcup.name = JUICE_CUP_BODY
    jcup.pos = [cx, cy, cz]
    jc_fj = jcup.add_freejoint()
    jc_fj.name = "juice_cup_freejoint"

    cbase = jcup.add_geom()
    cbase.name = "juice_cup_base"
    cbase.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    cbase.pos = [0.0, 0.0, 0.006]
    cbase.size = [0.036, 0.006, 0.0]
    cbase.mass = 0.10
    cbase.friction = [1.0, 0.02, 0.005]
    cbase.group = 2
    cbase.rgba = [0.88, 0.92, 0.96, 0.75]

    for wi, ang in enumerate((0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)):
        cw = jcup.add_geom()
        cw.name = f"juice_cup_wall_{wi}"
        cw.type = mujoco.mjtGeom.mjGEOM_BOX
        cw.pos = [0.033 * math.cos(ang), 0.033 * math.sin(ang), 0.036]
        cw.size = [0.004, 0.028, 0.030] if wi % 2 == 0 else [0.028, 0.004, 0.030]
        cw.mass = 0.012
        cw.group = 2
        cw.rgba = [0.88, 0.92, 0.96, 0.55]

    # 3. Staging visual mat + dynamic oblong whole citrus fruit (flat bottom cylinder+dome).
    fx, fy, fz = (
        (float(v) for v in fruit_pos_xyz)
        if include_fruit
        else (0.38, -0.68, compose_anthro_scene.WORKBENCH_SURFACE_Z)
    )
    stage_pad = spec.worldbody.add_geom()
    stage_pad.name = "citrus_stage_pad"
    stage_pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    stage_pad.pos = [FRUIT_STAGE_POS[0], FRUIT_STAGE_POS[1], compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.0015]
    stage_pad.size = [0.040, 0.0015, 0.0]
    stage_pad.contype = 0
    stage_pad.conaffinity = 0
    stage_pad.group = 2
    stage_pad.rgba = [0.22, 0.55, 0.32, 0.85]

    fruit = spec.worldbody.add_body()
    fruit.name = FRUIT_BODY_NAME
    fruit.pos = [fx, fy, fz]
    fr_fj = fruit.add_freejoint()
    fr_fj.name = "citrus_fruit_freejoint"

    # Flat-bottomed cylinder body matches UnweldedPickPlaceStepper grasp envelope (h=0.132 m, r=0.030 m).
    fgeom = fruit.add_geom()
    fgeom.name = FRUIT_GEOM_NAME
    fgeom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    fgeom.pos = [0.0, 0.0, FRUIT_HALF_CYL_M]
    fgeom.size = [FRUIT_RADIUS_M, FRUIT_HALF_CYL_M, 0.0]
    fgeom.mass = FRUIT_MASS_KG * float(fruit_mass_scale)
    fgeom.condim = 6
    fgeom.friction = [0.92, 0.02, 0.005]
    fgeom.solref = [0.004, 1.0]
    fgeom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    fgeom.group = 2
    fgeom.rgba = [0.98, 0.55, 0.06, 1.0]

    # Visual rounded top/bottom citrus poles + green stem leaf (non-colliding).
    for nm_cap, z_cap in (("citrus_top_dome", 0.112), ("citrus_bot_dome", 0.020)):
        cap = fruit.add_geom()
        cap.name = nm_cap
        cap.type = mujoco.mjtGeom.mjGEOM_SPHERE
        cap.pos = [0.0, 0.0, z_cap]
        cap.size = [FRUIT_RADIUS_M * 0.98, 0.0, 0.0]
        cap.mass = 0.0
        cap.contype = 0
        cap.conaffinity = 0
        cap.group = 2
        cap.rgba = [0.98, 0.55, 0.06, 1.0]

    stem = fruit.add_geom()
    stem.name = "citrus_stem_visual"
    stem.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    stem.pos = [0.0, 0.0, 0.140]
    stem.size = [0.005, 0.006, 0.0]
    stem.mass = 0.0
    stem.contype = 0
    stem.conaffinity = 0
    stem.group = 2
    stem.rgba = [0.18, 0.58, 0.16, 1.0]

    # Append qpos: juicer_base (7) + juicer_lever (1) + juicer_plunger_slide (1) + juice_cup (7) + citrus_fruit (7) = 23.
    extra_qpos = (
        [jx, jy, jz, 1.0, 0.0, 0.0, 0.0]
        + [0.0, 0.0]
        + [cx, cy, cz, 1.0, 0.0, 0.0, 0.0]
        + [fx, fy, fz, 1.0, 0.0, 0.0, 0.0]
    )
    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = list(key.qpos) + extra_qpos
            break

    return spec, rig_meta


class UnweldedFruitJuicingController:
    """Zero-reset 2-stage floating-base 416-muscle fruit juicing controller."""

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        covering: str = "elastomer_rubber",
        use_initial_pose_feedback: bool = False,
    ) -> None:
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.covering = str(covering)
        self.use_initial_pose_feedback = bool(use_initial_pose_feedback)
        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        self._q_stand = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        cup_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_press_cup_site")
        stab_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_stab_site")
        hdl_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_handle_site")
        self._cup_t0 = (
            d_init.site_xpos[cup_sid].copy()
            if cup_sid >= 0
            else np.array([JUICER_BASE_POS[0], JUICER_BASE_POS[1] + 0.015, 0.854])
        )
        self._stab_t0 = (
            d_init.site_xpos[stab_sid].copy()
            if stab_sid >= 0
            else np.array([JUICER_BASE_POS[0] + 0.095, JUICER_BASE_POS[1] + 0.050, 0.954])
        )
        self._hdl_t0 = (
            d_init.site_xpos[hdl_sid].copy()
            if hdl_sid >= 0
            else np.array([JUICER_BASE_POS[0] - 0.060, JUICER_BASE_POS[1] + 0.200, 1.235])
        )

        cov_mu = 0.52 if self.covering == "printed_polymer" else 0.70
        cov_com_y = 0.032 if self.covering == "printed_polymer" else 0.044
        s2_mu = 0.52 if self.covering == "printed_polymer" else 0.72

        # Stage 1: zero-oracle tactile UnweldedPickPlaceStepper picking citrus into juicer cup.
        fruit_init = np.asarray(FRUIT_STAGE_POS, dtype=np.float64)
        if self.use_initial_pose_feedback:
            f_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, FRUIT_BODY_NAME)
            if f_bid >= 0:
                fruit_init = np.array(
                    [
                        float(d_init.body(f_bid).xpos[0]),
                        float(d_init.body(f_bid).xpos[1]),
                        float(FRUIT_STAGE_POS[2]),
                    ],
                    dtype=np.float64,
                )
        self.stage1 = ump.UnweldedPickPlaceStepper.for_vial_to_tote(
            model,
            self.topology,
            d_init,
            initial_vial=fruit_init,
            place_object=self._cup_t0.copy() + np.array([-0.012, -0.010, 0.0], dtype=np.float64),
            q_start=self._q_stand,
            lift_height_m=wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M,
            phase_steps=dict(STAGE1_PHASE_STEPS),
            tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
            reactive_grasp=True,
            perturbation_hardened=False,
            com_y_offset_m=cov_com_y,
            friction_coeff=cov_mu,
        )
        self.s1_total_steps = sum(
            int(STAGE1_PHASE_STEPS[p]) for p in wqp.PICK_PLACE_PHASE_NAMES
        )

        # Stage 2: floating-base bimanual juicer stabilization + lever press stroke.
        self.s2_balance = sbq.UnweldedStandBalanceController(
            model, self.topology, data_ref=d_init, friction_coeff=s2_mu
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
                self.s2_balance.kp[idx] = 215.0
                self.s2_balance.kd[idx] = 30.0
                self.s2_balance.dof_importance[idx] = 2.2
                if jname in wrist_names:
                    self.s2_balance.kp[idx] = 175.0
                    self.s2_balance.kd[idx] = 24.0

        self._s2_q = self._build_stage2_keyframes(model)
        self._s2_bounds: list[tuple[str, float, float]] = []
        t_acc = 0.0
        for pname, dur in STAGE2_PHASES:
            self._s2_bounds.append((pname, t_acc, t_acc + dur))
            t_acc += dur

        self._step_k: int = 0
        self._s2_start_time: float = 0.0
        self._s2_entered: bool = False
        self._q_s2_entry: np.ndarray = self._q_stand.copy()
        self._q_cmd: np.ndarray = self._q_stand.copy()
        self.last_info: dict[str, Any] = {}

    def _solve_s2_pose(
        self,
        model: mujoco.MjModel,
        targets: dict[str, np.ndarray],
        q_seed: np.ndarray,
        *,
        left_posture: str = "open",
        right_posture: str = "open",
        allow_trunk_lean: bool = True,
        wrist_overrides: dict[str, float] | None = None,
    ) -> np.ndarray:
        active = set(wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L)
        if allow_trunk_lean:
            active.add("flex_extension")
        q_seed_work = q_seed.copy()
        # Avoid shoulder gimbal singularity at shoulder_elv == 0 when solving forward reach.
        for side in ("r", "l"):
            elv_i = self.topology.name_to_ind[f"elv_angle_{side}"]
            sh_i = self.topology.name_to_ind[f"shoulder_elv_{side}"]
            el_i = self.topology.name_to_ind[f"elbow_flexion_{side}"]
            sh_qadr = int(self.topology.ind_qposadr[sh_i])
            if float(q_seed_work[sh_qadr]) < 0.25:
                q_seed_work[int(self.topology.ind_qposadr[elv_i])] = 1.30
                q_seed_work[sh_qadr] = 0.58
                q_seed_work[int(self.topology.ind_qposadr[el_i])] = 0.95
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
        le_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["flex_extension"]])
        # Positive flex_extension leans gently forward over workbench; never lean backward (< 0).
        q[le_qadr] = float(np.clip(q[le_qadr], 0.0, 0.14))
        q_l = np.asarray(
            reference_gait.apply_hand_posture(self.topology.rig_manifest, q.tolist(), left_posture),
            dtype=np.float64,
        )
        q_r = np.asarray(
            reference_gait.apply_hand_posture(self.topology.rig_manifest, q.tolist(), right_posture),
            dtype=np.float64,
        )
        prox = wqp.LEG_IND_JOINTS | wqp.TRUNK_IND_JOINTS | wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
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

    def _build_stage2_keyframes(self, model: mujoco.MjModel) -> dict[str, np.ndarray]:
        s0 = self._stab_t0
        h0 = self._hdl_t0
        r_park = np.array([-0.24, -0.05, 0.96], dtype=np.float64)
        l_park = np.array([0.21, -0.05, 0.96], dtype=np.float64)

        # Retract left hand BACKWARD (+Y) and SIDEWAYS (+X) at z=1.045 m (cleanly above
        # the 0.922 m cup rim & 0.990 m stab collar and >100 mm below the 1.151 m plunger!)
        # while raising right hand OVER the lever handle (zero plunger contact or pinch!).
        l_clear_up = np.array([self._cup_t0[0] + 0.195, self._cup_t0[1] + 0.235, 1.045], dtype=np.float64)
        r_over_hdl = np.array([h0[0] - 0.015, h0[1] + 0.055, h0[2] + 0.115], dtype=np.float64)
        q_clear_up = self._solve_s2_pose(
            model,
            {"capitate_r": r_over_hdl, "capitate_l": l_clear_up},
            self._q_stand,
            left_posture="open",
            right_posture="open",
            allow_trunk_lean=False,
        )
        q_ready = self._solve_s2_pose(
            model,
            {"capitate_r": r_park, "capitate_l": l_park},
            self._q_stand,
            allow_trunk_lean=False,
        )
        # Compute handle arc points around pivot [-0.222, -0.490, 1.060], R=0.296, alpha0=0.532.
        # Approach stab collar strictly from ABOVE so the base never tilts during contact.
        l_stab_hover = np.array([s0[0] + 0.005, s0[1] + 0.015, s0[2] + 0.032], dtype=np.float64)
        l_stab = np.array([s0[0] + 0.005, s0[1] + 0.015, s0[2] - 0.003], dtype=np.float64)
        r_hdl_top = np.array([h0[0] - 0.005, h0[1] + 0.005, h0[2] + 0.030], dtype=np.float64)
        r_hdl_mid = np.array([h0[0] - 0.005, h0[1] + 0.035, h0[2] - 0.170], dtype=np.float64)
        r_hdl_bot = np.array([h0[0] - 0.005, h0[1] + 0.028, h0[2] - 0.375], dtype=np.float64)

        q_biman = self._solve_s2_pose(
            model,
            {"capitate_r": r_hdl_top, "capitate_l": l_stab_hover},
            q_clear_up,
            left_posture="power_grasp",
            right_posture="power_grasp",
            allow_trunk_lean=False,
            wrist_overrides={"pro_sup_r": 0.90, "flexion_r": -0.10, "pro_sup_l": 0.85},
        )
        q_mid = self._solve_s2_pose(
            model,
            {"capitate_r": r_hdl_mid, "capitate_l": l_stab - np.array([0.0, 0.0, 0.008])},
            q_biman,
            left_posture="power_grasp",
            right_posture="power_grasp",
            allow_trunk_lean=False,
            wrist_overrides={"pro_sup_r": 0.90, "flexion_r": -0.10, "pro_sup_l": 0.85},
        )
        q_press = self._solve_s2_pose(
            model,
            {"capitate_r": r_hdl_bot, "capitate_l": l_stab - np.array([0.0, 0.0, 0.012])},
            q_mid,
            left_posture="power_grasp",
            right_posture="power_grasp",
            allow_trunk_lean=False,
            wrist_overrides={"pro_sup_r": 0.90, "flexion_r": -0.12, "pro_sup_l": 0.85},
        )
        q_open = self._solve_s2_pose(
            model,
            {"capitate_r": r_hdl_top + np.array([0.0, 0.04, 0.07]), "capitate_l": l_park},
            q_press,
            allow_trunk_lean=False,
        )
        return {
            "s2_lift_clear_cup": q_clear_up,
            "s2_bimanual_position": q_biman,
            "s2_press_mid_arc": q_mid,
            "s2_press_down_stroke": q_press,
            "s2_press_hold_extract": q_press,
            "s2_lever_return_open": q_open,
            "s2_final_settle": q_ready,
        }

    def reset(self, tonic: float = 0.05, start_time_s: float = 0.0) -> None:
        self.stage1.reset_state(start_time=float(start_time_s))
        self.s2_balance.reset(tonic, start_time_s)
        self._step_k = 0
        self._s2_start_time = float(start_time_s)
        self._s2_entered = False
        self._q_s2_entry = self._q_stand.copy()
        self._q_cmd = self._q_stand.copy()
        self.last_info = {}

    def _s1_phase_at(self, step_k: int) -> tuple[str, int, int]:
        rem = max(0, int(step_k))
        for pname in wqp.PICK_PLACE_PHASE_NAMES:
            n_st = int(STAGE1_PHASE_STEPS[pname])
            if rem < n_st:
                return pname, rem, n_st
            rem -= n_st
        last_p = wqp.PICK_PLACE_PHASE_NAMES[-1]
        return last_p, int(STAGE1_PHASE_STEPS[last_p]) - 1, int(STAGE1_PHASE_STEPS[last_p])

    def capture_state(self) -> dict[str, Any]:
        return {
            "step_k": int(self._step_k),
            "s2_start_time": float(self._s2_start_time),
            "s2_entered": bool(self._s2_entered),
            "q_s2_entry": self._q_s2_entry.copy(),
            "q_cmd": self._q_cmd.copy(),
            "s2_a_prev": self.s2_balance._a_prev.copy(),
            "s2_com_y": float(self.s2_balance.COM_Y_OFFSET_M),
            "s2_sb_start": float(self.s2_balance._start_time),
            "s1_bal_a_prev": self.stage1.stand_balance._a_prev.copy(),
            "s1_bal_start": float(self.stage1.stand_balance._start_time),
            "s1_bal_com_y": float(self.stage1.stand_balance.COM_Y_OFFSET_M),
            "s1_bal_kd": self.stage1.stand_balance.kd.copy(),
            "s1_ap": self.stage1.ap.copy(),
            "s1_iti": self.stage1.iti.copy(),
            "s1_ijnt": self.stage1.ijnt.copy(),
            "s1_ipos": self.stage1.ipos.copy(),
            "s1_iori": self.stage1.iori.copy(),
            "s1_kd_null": self.stage1.kd_null.copy(),
            "s1_calm_kp_p": float(self.stage1._calm_kp_p),
            "s1_calm_kd_p": float(self.stage1._calm_kd_p),
            "s1_pre_keep": (
                None
                if self.stage1._pre_keep is None
                else (self.stage1._pre_keep[0].copy(), self.stage1._pre_keep[1].copy())
            ),
            "s1_w_h_act": None if self.stage1._w_h_act is None else self.stage1._w_h_act.copy(),
            "s1_q_h_act": None if self.stage1._q_h_act is None else self.stage1._q_h_act.copy(),
            "s1_q_ti_seated": (
                None if self.stage1._q_ti_seated is None else self.stage1._q_ti_seated.copy()
            ),
            "s1_seated_gap_m": self.stage1._seated_gap_m,
            "s1_ix_contact_steps": int(self.stage1._ix_contact_steps),
            "s1_th_ramp_step": int(self.stage1._th_ramp_step),
            "s1_epl_boost": float(self.stage1._epl_boost),
            "s1_sq_th_boost": float(self.stage1._sq_th_boost),
            "s1_sq_ix_boost": float(self.stage1._sq_ix_boost),
            "s1_last_balance_info": dict(self.stage1.last_balance_info),
            "s1_last_tactile": self.stage1.last_tactile_feedback,
            "s1_last_reactive": dict(self.stage1.last_reactive_telemetry),
            "last_info": dict(self.last_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self._step_k = int(state["step_k"])
        self._s2_start_time = float(state["s2_start_time"])
        self._s2_entered = bool(state["s2_entered"])
        self._q_s2_entry = state["q_s2_entry"].copy()
        self._q_cmd = state["q_cmd"].copy()
        self.s2_balance._a_prev[:] = state["s2_a_prev"]
        self.s2_balance.COM_Y_OFFSET_M = float(state["s2_com_y"])
        self.s2_balance._start_time = float(state["s2_sb_start"])
        self.s2_balance.q_ref[:] = self._q_cmd
        self.stage1.stand_balance._a_prev[:] = state["s1_bal_a_prev"]
        self.stage1.stand_balance._start_time = float(state["s1_bal_start"])
        self.stage1.stand_balance.COM_Y_OFFSET_M = float(state["s1_bal_com_y"])
        self.stage1.stand_balance.kd[:] = state["s1_bal_kd"]
        self.stage1.ap[:] = state["s1_ap"]
        self.stage1.iti[:] = state["s1_iti"]
        self.stage1.ijnt[:] = state["s1_ijnt"]
        self.stage1.ipos[:] = state["s1_ipos"]
        self.stage1.iori[:] = state["s1_iori"]
        self.stage1.kd_null[:] = state["s1_kd_null"]
        self.stage1._calm_kp_p = float(state["s1_calm_kp_p"])
        self.stage1._calm_kd_p = float(state["s1_calm_kd_p"])
        pk = state["s1_pre_keep"]
        self.stage1._pre_keep = None if pk is None else (pk[0].copy(), pk[1].copy())
        self.stage1._w_h_act = None if state["s1_w_h_act"] is None else state["s1_w_h_act"].copy()
        self.stage1._q_h_act = None if state["s1_q_h_act"] is None else state["s1_q_h_act"].copy()
        self.stage1._q_ti_seated = (
            None if state["s1_q_ti_seated"] is None else state["s1_q_ti_seated"].copy()
        )
        self.stage1._seated_gap_m = state["s1_seated_gap_m"]
        self.stage1._ix_contact_steps = int(state["s1_ix_contact_steps"])
        self.stage1._th_ramp_step = int(state["s1_th_ramp_step"])
        self.stage1._epl_boost = float(state["s1_epl_boost"])
        self.stage1._sq_th_boost = float(state["s1_sq_th_boost"])
        self.stage1._sq_ix_boost = float(state["s1_sq_ix_boost"])
        self.stage1.last_balance_info = dict(state["s1_last_balance_info"])
        self.stage1.last_tactile_feedback = state["s1_last_tactile"]
        self.stage1.last_reactive_telemetry = dict(state["s1_last_reactive"])
        self.last_info = dict(state["last_info"])

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self._step_k < self.s1_total_steps:
            pname, lstep, nst = self._s1_phase_at(self._step_k)
            dt_ctrl = float(model.opt.timestep) * 5.0
            u, _ = self.stage1.step_phase(model, data, pname, lstep, nst, dt_ctrl)
            # Ensure crisp clean finger extension during final release inside press cup.
            if pname == "place" and lstep >= int(0.55 * nst):
                for mname in ("EDC2_l", "EDC3_l", "EDC4_l", "EDC5_l", "EPL_l", "EPB_l", "EIP_l"):
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, mname)
                    if aid >= 0:
                        u[aid] = max(float(u[aid]), 0.78)
                for mname in ("OP_l", "APL_l", "FPL_l", "FDP2_l", "FDP3_l", "FDS2_l"):
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, mname)
                    if aid >= 0:
                        u[aid] = min(float(u[aid]), 0.02)
            self._step_k += 1
            info = {
                "stage": 1,
                "phase": f"s1_{pname}",
                "pelvis_tilt_deg": float(self.stage1.last_balance_info.get("pelvis_tilt_deg", 0.0)),
            }
            self.last_info = info
            return u, info

        if not self._s2_entered:
            self._s2_entered = True
            self._s2_start_time = float(data.time)
            self._q_s2_entry = self.topology.apply_couplings(
                data.qpos[: wqp.ANTHRO_NQ].copy(), clamp_limits=True
            )
            self._q_cmd = self._q_s2_entry.copy()
            # Continuous muscle activation & COM offset handoff (zero discontinuity).
            self.s2_balance._a_prev[:] = np.clip(data.act[: wqp.ANTHRO_NU].copy(), 0.0, 1.0)
            self.s2_balance.COM_Y_OFFSET_M = float(self.stage1.stand_balance.COM_Y_OFFSET_M)
            self.s2_balance._start_time = float(data.time) - 1.0

        t_rel = max(0.0, float(data.time) - self._s2_start_time)
        phase_name = self._s2_bounds[-1][0]
        q_from = self._q_s2_entry
        q_to = self._s2_q[phase_name]
        s = 1.0
        for idx, (pname, t0, t1) in enumerate(self._s2_bounds):
            if t_rel <= t1 or idx == len(self._s2_bounds) - 1:
                phase_name = pname
                q_from = self._q_s2_entry if idx == 0 else self._s2_q[self._s2_bounds[idx - 1][0]]
                q_to = self._s2_q[pname]
                u_t = min(1.0, max(0.0, (t_rel - t0) / max(t1 - t0, 1e-9)))
                s = u_t * u_t * (3.0 - 2.0 * u_t)
                break

        # Keep COM solidly forward-centered across both elastomer_rubber and printed_polymer.
        press_com = 0.024
        rest_com = 0.038
        com_target = (
            press_com
            if phase_name in ("s2_press_mid_arc", "s2_press_down_stroke", "s2_press_hold_extract")
            else rest_com
        )
        self.s2_balance.COM_Y_OFFSET_M = (
            0.94 * float(self.s2_balance.COM_Y_OFFSET_M) + 0.06 * com_target
        )

        q_target = self.topology.apply_couplings((1.0 - s) * q_from + s * q_to, clamp_limits=True)
        self._q_cmd = 0.78 * self._q_cmd + 0.22 * q_target
        self._q_cmd = self.topology.apply_couplings(self._q_cmd, clamp_limits=True)
        self.s2_balance.q_ref[:] = self._q_cmd
        self._step_k += 1

        ctrl, bal_info = self.s2_balance.compute_ctrl(model, data)
        info = {
            "stage": 2,
            "phase": phase_name,
            "phase_progress": round(float(s), 4),
            "com_z_m": float(bal_info["com_z_m"]),
            "pelvis_tilt_deg": float(bal_info["pelvis_tilt_deg"]),
        }
        self.last_info = info
        return ctrl, info


def run_fruit_juicing_trial(
    spec_trial: FruitJuicingTrialSpec,
    *,
    lod: str = "lod0",
) -> dict[str, Any]:
    """Run one deterministic floating-base MuJoCo 4.1.0 fruit juicing trial."""
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering=spec_trial.covering,
    )
    fpos = (
        FRUIT_STAGE_POS[0] + float(spec_trial.fruit_dx_m),
        FRUIT_STAGE_POS[1] + float(spec_trial.fruit_dy_m),
        FRUIT_STAGE_POS[2],
    )
    scene_spec, _ = build_fruit_juicing_scene_spec(
        rig_config=cfg,
        fruit_pos_xyz=fpos,
        fruit_mass_scale=spec_trial.fruit_mass_scale,
        include_fruit=spec_trial.include_fruit,
        lod=lod,
        covering="none",
    )
    model = scene_spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl_obj = UnweldedFruitJuicingController(
        model, topo, data_ref=data, covering=spec_trial.covering
    )
    ctrl_obj.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    fruit_bid = int(model.body(FRUIT_BODY_NAME).id)
    fruit_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FRUIT_GEOM_NAME))
    plunger_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, JUICER_PLUNGER_GEOM))
    jbase_bid = int(model.body(JUICER_BASE_BODY).id)
    cup_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_press_cup_site"))
    lever_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JUICER_LEVER_JOINT))
    lever_qadr = int(model.jnt_qposadr[lever_jid])
    stab_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "juicer_stab_collar"))
    left_hand_bids = frozenset(
        int(model.body(nm).id)
        for nm in wqp.HAND_COLLISION_BODIES_L
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
    )
    all_hand_bids = left_hand_bids | frozenset(
        int(model.body(nm).id)
        for nm in wqp.HAND_COLLISION_BODIES_R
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

    max_lever_rad = 0.0
    max_crush_force_n = 0.0
    juice_yield_ml = 0.0
    fruit_loaded_in_cup = False
    fruit_ever_lifted = False
    max_fruit_z = float(data.body(fruit_bid).xpos[2])
    min_base_upright_cos = 1.0
    max_base_slide_m = 0.0
    stab_contact_substeps = 0
    finger_pinch_penetrations = 0
    end_tilt = 0.0
    base_xy0 = data.body(jbase_bid).xpos[:2].copy()
    fbuf = np.zeros(6, dtype=np.float64)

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

            q_lev = float(data.qpos[lever_qadr])
            if q_lev > max_lever_rad:
                max_lever_rad = q_lev

            f_xyz = data.body(fruit_bid).xpos
            if float(f_xyz[2]) > max_fruit_z:
                max_fruit_z = float(f_xyz[2])
            if float(f_xyz[2]) > compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.085:
                fruit_ever_lifted = True
            cup_xyz = data.site_xpos[cup_sid]
            # Check citrus center (FRUIT_HALF_CYL_M along body +Z axis) inside press cup opening.
            f_center = f_xyz + FRUIT_HALF_CYL_M * data.body(fruit_bid).xmat.reshape(3, 3)[:, 2]
            in_cup_now = bool(
                spec_trial.include_fruit
                and math.hypot(float(f_center[0] - cup_xyz[0]), float(f_center[1] - cup_xyz[1])) < 0.088
                and (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.030) <= float(f_center[2]) <= (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.185)
            )
            if in_cup_now:
                fruit_loaded_in_cup = True

            xmat = data.body(jbase_bid).xmat.reshape(3, 3)
            min_base_upright_cos = min(min_base_upright_cos, float(xmat[2, 2]))
            slide = float(np.linalg.norm(data.body(jbase_bid).xpos[:2] - base_xy0))
            if slide > max_base_slide_m:
                max_base_slide_m = slide

            crush_now = 0.0
            for cid in range(int(data.ncon)):
                con = data.contact[cid]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == plunger_gid and g2 == fruit_gid) or (g2 == plunger_gid and g1 == fruit_gid):
                    fbuf.fill(0.0)
                    mujoco.mj_contactForce(model, data, cid, fbuf)
                    crush_now += abs(float(fbuf[0]))
                elif g1 == stab_gid or g2 == stab_gid:
                    ob = int(model.geom_bodyid[g2 if g1 == stab_gid else g1])
                    if ob in left_hand_bids:
                        stab_contact_substeps += 1
                elif g1 == plunger_gid or g2 == plunger_gid:
                    ob = int(model.geom_bodyid[g2 if g1 == plunger_gid else g1])
                    if ob in all_hand_bids and float(con.dist) < -0.008:
                        finger_pinch_penetrations += 1

            if crush_now > max_crush_force_n:
                max_crush_force_n = crush_now
            if in_cup_now and crush_now > CRUSH_FORCE_THRESHOLD_N:
                juice_yield_ml = min(
                    MAX_CITRUS_YIELD_ML,
                    juice_yield_ml + YIELD_ML_PER_NS * (crush_now - CRUSH_FORCE_THRESHOLD_N) * dt_sub,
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
        if not fruit_loaded_in_cup:
            failures.append("fruit_not_loaded_in_cup")
        if max_lever_rad < 0.48:
            failures.append("lever_stroke_insufficient")
        if max_crush_force_n < 20.0:
            failures.append("crush_force_insufficient")
        if juice_yield_ml < 30.0:
            failures.append("juice_yield_below_target")
        if min_base_upright_cos < 0.96:
            failures.append("juicer_base_tipped")
        if finger_pinch_penetrations != 0:
            failures.append("finger_pinch_penetration")
        if rig_sum["tether_peak_tension_n"] > 1e-6:
            failures.append("unexpected_tether_load")
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.80:
            failures.append("pelvis_height_below_0p80m")
        if end_tilt > 16.0:
            failures.append("end_pelvis_tilt_exceeded")

    passed = len(failures) == 0
    return {
        "schema": FRUIT_JUICING_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "trial": spec_trial.name,
        "passed": passed,
        "failure_reasons": failures,
        "summary": {
            "fruit_ever_lifted": fruit_ever_lifted,
            "max_fruit_z_m": round(max_fruit_z, 4),
            "fruit_loaded_in_cup": fruit_loaded_in_cup,
            "max_lever_rad": round(max_lever_rad, 4),
            "max_crush_force_n": round(max_crush_force_n, 2),
            "juice_yield_ml": round(juice_yield_ml, 2),
            "min_base_upright_cos": round(min_base_upright_cos, 5),
            "max_base_slide_mm": round(max_base_slide_m * 1000.0, 2),
            "stab_contact_substeps": int(stab_contact_substeps),
            "finger_pinch_penetrations": int(finger_pinch_penetrations),
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "tether_peak_tension_n": rig_sum["tether_peak_tension_n"],
            "non_rubber_floor_contacts": rig_sum["non_rubber_floor_contacts"],
            "e_stop_reason": rig_sum["e_stop_reason"],
            "nan_free": rig_sum["nan_free"],
        },
    }


def build_default_fruit_juicing_trials() -> tuple[FruitJuicingTrialSpec, ...]:
    """Return the 6 canonical Milestone 22 Track A fruit juicing verification trials."""
    return (
        FruitJuicingTrialSpec(name="nominal_citrus_juice_press"),
        FruitJuicingTrialSpec(
            name="perturbed_fruit_offset_and_mass",
            fruit_dx_m=-0.003,
            fruit_dy_m=0.003,
            fruit_mass_scale=1.12,
        ),
        FruitJuicingTrialSpec(
            name="mid_press_torso_nudge_recovery",
            push_force_n=(35.0, 0.0, 0.0),
            push_start_s=14.60,
            push_duration_s=0.15,
        ),
        FruitJuicingTrialSpec(
            name="polymer_covering_juicing",
            covering="printed_polymer",
        ),
        FruitJuicingTrialSpec(
            name="fail_closed_tonic_limp_collapse",
            mode="tonic_limp",
            duration_s=3.0,
            expect_pass=True,
            expect_tether_arrest=True,
        ),
        FruitJuicingTrialSpec(
            name="fail_closed_missing_fruit_zero_yield",
            include_fruit=False,
            expect_pass=False,
        ),
    )


def run_fruit_juicing_suite(*, lod: str = "lod0") -> dict[str, Any]:
    """Execute the 6-check Milestone 22 Track A fruit juicing verification suite."""
    trials: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    failures: list[str] = []
    for spec_t in build_default_fruit_juicing_trials():
        rep = run_fruit_juicing_trial(spec_t, lod=lod)
        trials[spec_t.name] = rep
        if spec_t.expect_pass:
            ok = bool(rep["passed"])
        else:
            ok = bool(
                not rep["passed"]
                and rep["summary"]["juice_yield_ml"] == 0.0
                and rep["summary"]["nan_free"]
            )
        checks[spec_t.name] = ok
        if not ok:
            failures.append(f"{spec_t.name}: {rep['failure_reasons']}")
    return {
        "schema": FRUIT_JUICING_SUITE_SCHEMA,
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
    parser = argparse.ArgumentParser(description="Milestone 22 Track A fruit juicing suite.")
    parser.add_argument("--mode", choices=("nominal", "suite"), default="suite")
    parser.add_argument("--lod", choices=("lod0", "lod1", "lod2"), default="lod0")
    args = parser.parse_args(argv)
    if args.mode == "nominal":
        rep = run_fruit_juicing_trial(build_default_fruit_juicing_trials()[0], lod=args.lod)
    else:
        rep = run_fruit_juicing_suite(lod=args.lod)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
