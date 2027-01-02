#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle printable-material modular habitat assembly (Milestone 23 Track A).

Composes Anthro-01 under ``pelvis_weld_stand=False`` with the shared
``SafetyHarnessRig`` (slack overhead fall-arrest tether + non-marking
``elastomer_rubber`` or selectable non-biological physical coverings), a
calibrated ``z = 0.800 m`` modular assembly bay, and strictly printable /
reusable materials (ZERO wood, ZERO tree felling, ZERO lumber sawing):

- **3D-printed polymer wall/frame module (``polymer_wall_panel``, 1.20-1.80 kg):**
  Ribbed habitat wall panel with ergonomic twin side handle cutouts, bottom
  alignment baseplate, and a central top locking bore.
- **Compliant elastomer/rubber corner gaskets (``assembly_slot_jig``):**
  Four-sided beveled receiver slot with compliant rubber gasket strips
  (``solref=(0.025, 1.2)``, ``friction=0.95``) and four corner printed/CNC metal
  alignment guide posts.
- **Printed/CNC metal captive alignment pin (``metal_alignment_pin``, 0.18 kg):**
  Staged on the workbench shoulder for zero-reset Stage 2 insertion into the
  seated polymer panel's top alignment bore.

Workflows (single unbroken zero-reset dynamic rollouts, zero object welding,
zero ``qpos`` rewrites, zero moving-object pose oracle):
1. **Precision Multi-Material Assembly (``qp_assembly``):** Stage 1 bimanual
   pick, lift, 2D carry, and elastomer-gasket slot seating (``<= 8.0 mm`` XY
   tolerance, ``cos(tilt) >= 0.97``) followed by zero-reset Stage 2 left-hand
   pickup and seating of ``metal_alignment_pin`` into the panel's top bore,
   verified across Earth (``1.000 g``), Mars (``0.378 g``), and Moon
   (``0.165 g``) gravity regimes and non-biological coverings.
2. **Walk-to-Jig Loco-Assembly (``qp_walk_and_assemble``):** 4-step floating-base
   bipedal approach walk -> zero-reset ``bind_arrival_stance`` -> bimanual
   polymer panel pick, carry, and elastomer-gasket slot seating.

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

try:
    import mujoco
    import numpy as np
except ImportError:  # pragma: no cover - pure-stdlib import for profile registry
    mujoco = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if mujoco is not None and np is not None:
    from rl import reference_gait  # noqa: E402
    from tools.anthro import (  # noqa: E402
        bimanual_tote_qp as bq,
        bipedal_step_qp as bsq,
        compose_anthro_scene,
        env_covering_suite as ecs,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        unwelded_manipulation_qp as umq,
        workbench_reach_qp as wqp,
    )
else:  # pragma: no cover - pure-stdlib fallback bindings
    reference_gait = None  # type: ignore[assignment]
    bq = None  # type: ignore[assignment]
    bsq = None  # type: ignore[assignment]
    compose_anthro_scene = None  # type: ignore[assignment]
    ecs = None  # type: ignore[assignment]
    shr = None  # type: ignore[assignment]
    sbq = None  # type: ignore[assignment]
    umq = None  # type: ignore[assignment]
    wqp = None  # type: ignore[assignment]

MODULAR_ASSEMBLY_SCHEMA = "humanoid-robotics/unwelded-modular-assembly-trial/1"
MODULAR_ASSEMBLY_SUITE_SCHEMA = "humanoid-robotics/unwelded-modular-assembly-suite/1"

WOOD_USED: bool = False
PRINTABLE_MATERIALS: tuple[str, ...] = (
    "3d_printed_polymer",
    "compliant_elastomer_rubber",
    "printed_cnc_metal",
)
DEFERRED_COVERINGS: dict[str, str] = (
    dict(ecs.DEFERRED_COVERINGS)
    if ecs is not None
    else {"bioprinted_skin": "deferred_pending_bioprinting_workbench"}
)

ASSEMBLY_WORKBENCH_POS: tuple[float, float, float] = (
    compose_anthro_scene.DEFAULT_WORKBENCH_POS
    if compose_anthro_scene is not None
    else (-0.025, -0.52, 0.0)
)
WALK_APPROACH_DX_M: float = -0.015
WALK_APPROACH_DY_M: float = -0.403
WALK_WORKBENCH_POS: tuple[float, float, float] = (
    ASSEMBLY_WORKBENCH_POS[0] + WALK_APPROACH_DX_M,
    ASSEMBLY_WORKBENCH_POS[1] + WALK_APPROACH_DY_M,
    ASSEMBLY_WORKBENCH_POS[2],
)
WALK_APPROACH_GOAL_XY: tuple[float, float] = (0.0, -0.345)

# Stationary reference XY positions on the z = 0.800 m workbench surface.
# Panel starts centered symmetrically at (-0.025, -0.480) (exact Anthro-01 bimanual
# sweet spot, X in [-0.155, +0.105]). When include_pin_stage=True, Stage 1 pre-inserts
# the 0.18 kg low-CoM steel-base printed-metal alignment pin from (+0.175, -0.400)
# upright into the staged panel's central floor locking bore (z: 0.014..0.070 m), then
# zero-reset Stage 2 bimanually lifts and carries the locked polymer+metal assembly
# -90 mm leftward into the 3-sided compliant elastomer-gasket receiver dock at
# (-0.115, -0.475) (walls strictly at X <= -0.165 m).
PANEL_STAGE_XY: tuple[float, float] = (-0.025, -0.480)
JIG_SLOT_XY: tuple[float, float] = (-0.115, -0.475)
LUNAR_POCKET_PANEL_STAGE_XY: tuple[float, float] = (0.130, -0.480)
LUNAR_POCKET_JIG_SLOT_XY: tuple[float, float] = (-0.180, -0.475)
DEFAULT_ASSEMBLY_SCENE_LAYOUT: str = "v1"
VALID_ASSEMBLY_SCENE_LAYOUTS: tuple[str, ...] = ("v1", "lunar_pocket_v1")
PANEL_PIN_BORE_LOCAL_XY: tuple[float, float] = (0.0, 0.0)
PIN_STAGE_XY: tuple[float, float] = (0.175, -0.400)
PIN_PARK_XY: tuple[float, float] = (0.285, -0.290)

# Polymer panel physical dimensions matching Anthro-01's verified ergonomic handle cutout envelope.
PANEL_HALF_X_M: float = 0.130
PANEL_HALF_Y_M: float = 0.178
PANEL_HANDLE_X_M: float = 0.1235
PANEL_HANDLE_Z_M: float = 0.167
PANEL_HEIGHT_M: float = 0.180
PANEL_BORE_FLOOR_Z_LOCAL_M: float = 0.014
PANEL_DEFAULT_MASS_KG: float = 1.20

# Assembly slot jig dimensions: flush elastomer floor gasket + 3-sided 45-deg self-centering guides.
JIG_BASE_THICKNESS_M: float = 0.004
JIG_INNER_HALF_X_M: float = 0.1335
JIG_INNER_HALF_Y_M: float = 0.1815

# Printed-metal captive alignment pin dimensions (matching calibration_vial exact grasp envelope).
PIN_RADIUS_M: float = 0.029
PIN_HALF_H_M: float = 0.070
PIN_MASS_KG: float = 0.18

PANEL_BODY_NAME = "polymer_wall_panel"
PIN_BODY_NAME = "metal_alignment_pin"
PANEL_LEFT_HANDLE_SITE = "panel_left_handle_site"
PANEL_RIGHT_HANDLE_SITE = "panel_right_handle_site"
PANEL_PIN_BORE_SITE = "panel_pin_bore_site"
JIG_SLOT_SITE = "assembly_jig_slot_site"
PIN_GRIP_SITE = "metal_pin_grip_site"
PIN_TOP_SITE = "metal_pin_top_site"

DEFAULT_STAGE1_PHASE_STEPS: dict[str, int] = (
    dict(bq.DEFAULT_BIMANUAL_PHASE_STEPS) if bq is not None else {}
)

DEFAULT_STAGE2_PIN_PHASE_STEPS: dict[str, int] = {
    "hover": 160,
    "pre_grasp": 140,
    "pinch_close": 160,
    "lift": 150,
    "hold": 50,
    "transport": 190,
    "place": 220,
}

DEFAULT_MODULAR_TEACHER_PROFILE: str = "v1"
VALID_MODULAR_TEACHER_PROFILES: tuple[str, ...] = (
    "v1",
    "offworld_v2",
    "lunar_v3",
    "lunar_v4_pocket",
)


def resolve_assembly_scene_layout(name: str) -> str:
    """Resolve and validate a declared modular_plastic_assembly scene layout."""
    if not isinstance(name, str) or name not in VALID_ASSEMBLY_SCENE_LAYOUTS:
        raise ValueError(
            f"Unknown assembly scene_layout {name!r}; "
            f"expected one of {VALID_ASSEMBLY_SCENE_LAYOUTS!r}"
        )
    return name


def resolve_modular_teacher_profile(name: str) -> str:
    """Resolve and validate a declared modular_plastic_assembly QP teacher profile."""
    if not isinstance(name, str) or name not in VALID_MODULAR_TEACHER_PROFILES:
        raise ValueError(
            f"Unknown modular teacher_profile {name!r}; "
            f"expected one of {VALID_MODULAR_TEACHER_PROFILES!r}"
        )
    return name


@dataclass(frozen=True)
class ModularAssemblyTrialSpec:
    """Configuration for a single Milestone 23 Track A modular assembly trial."""

    name: str
    gravity_g: float = 1.0
    covering: str = "elastomer_rubber"
    panel_mass_kg: float = PANEL_DEFAULT_MASS_KG
    panel_dx_m: float = 0.0
    panel_dy_m: float = 0.0
    include_pin_stage: bool = True
    enable_walk_approach: bool = False
    slot_obstructed: bool = False
    mode: str = "qp_assembly"  # "qp_assembly", "qp_walk_and_assemble", "tonic_limp"
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_start_s: float = 5.40
    push_duration_s: float = 0.15
    duration_s: float | None = None
    expect_pass: bool = True
    expect_tether_arrest: bool = False
    teacher_profile: str = DEFAULT_MODULAR_TEACHER_PROFILE
    use_initial_pose_feedback: bool = False
    scene_layout: str = DEFAULT_ASSEMBLY_SCENE_LAYOUT


def build_modular_assembly_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    gravity_g: float = 1.0,
    covering: str = "elastomer_rubber",
    panel_mass_kg: float = PANEL_DEFAULT_MASS_KG,
    panel_dx_m: float = 0.0,
    panel_dy_m: float = 0.0,
    enable_walk_approach: bool = False,
    slot_obstructed: bool = False,
    include_pin_stage: bool = True,
    scene_layout: str = DEFAULT_ASSEMBLY_SCENE_LAYOUT,
    pocket_bevel_deg: float = 22.0,
    pocket_height_m: float = 0.045,
    pocket_stage_xy: tuple[float, float] | None = None,
    pocket_slot_xy: tuple[float, float] | None = None,
    lod: str = "lod1",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 printable modular assembly scene (zero wood)."""
    layout_name = resolve_assembly_scene_layout(scene_layout)
    if covering in DEFERRED_COVERINGS:
        raise ValueError(
            f"Covering {covering!r} is explicitly deferred ({DEFERRED_COVERINGS[covering]})"
        )
    if covering not in ecs.NON_BIO_COVERING_PROFILES:
        raise ValueError(
            f"Unsupported non-biological covering {covering!r}; expected one of {ecs.NON_BIO_COVERINGS!r}"
        )
    if not math.isfinite(gravity_g) or float(gravity_g) <= 0.0:
        raise ValueError("gravity_g must be positive and finite")
    if not math.isfinite(panel_mass_kg) or float(panel_mass_kg) <= 0.1:
        raise ValueError("panel_mass_kg must be > 0.1 kg and finite")

    dx_app = WALK_APPROACH_DX_M if enable_walk_approach else 0.0
    dy_app = WALK_APPROACH_DY_M if enable_walk_approach else 0.0
    wb_pos = WALK_WORKBENCH_POS if enable_walk_approach else ASSEMBLY_WORKBENCH_POS

    cfg = (
        rig_config
        if rig_config is not None
        else shr.SafetyHarnessConfig(
            enable_tether=True,
            gantry_anchor_xyz=(
                shr.DEFAULT_GANTRY_POS[0] + 0.5 * dx_app,
                shr.DEFAULT_GANTRY_POS[1] + 0.5 * dy_app,
                shr.DEFAULT_GANTRY_POS[2],
            ),
            tether_slack_m=0.36 if enable_walk_approach else 0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering=str(covering),
            gravity_g=float(gravity_g),
        )
    )
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering="none",
        include_workbench=True,
        include_tote=False,
        include_prop=False,
        dynamic_props=True,
        pelvis_weld_stand=False,
        workbench_pos=wb_pos,
    )
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
    if layout_name == "lunar_pocket_v1":
        base_stage_xy = (
            (float(pocket_stage_xy[0]), float(pocket_stage_xy[1]))
            if pocket_stage_xy is not None
            else LUNAR_POCKET_PANEL_STAGE_XY
        )
        base_slot_xy = (
            (float(pocket_slot_xy[0]), float(pocket_slot_xy[1]))
            if pocket_slot_xy is not None
            else LUNAR_POCKET_JIG_SLOT_XY
        )
    else:
        base_stage_xy = PANEL_STAGE_XY
        base_slot_xy = JIG_SLOT_XY
    sx = float(base_stage_xy[0]) + dx_app + float(panel_dx_m)
    sy = float(base_stage_xy[1]) + dy_app + float(panel_dy_m)
    jx = float(base_slot_xy[0]) + dx_app
    jy = float(base_slot_xy[1]) + dy_app
    pin_xy = PIN_STAGE_XY if include_pin_stage else PIN_PARK_XY
    px = float(pin_xy[0]) + dx_app
    py = float(pin_xy[1]) + dy_app

    # 1. Staging cradle alignment mat (non-colliding visual guide on workbench).
    stage_mat = spec.worldbody.add_geom()
    stage_mat.name = "assembly_stage_cradle_visual"
    stage_mat.type = mujoco.mjtGeom.mjGEOM_BOX
    stage_mat.pos = [
        float(base_stage_xy[0]) + dx_app,
        float(base_stage_xy[1]) + dy_app,
        wb_z + 0.0015,
    ]
    stage_mat.size = [PANEL_HALF_X_M + 0.012, PANEL_HALF_Y_M + 0.010, 0.0015]
    stage_mat.contype = 0
    stage_mat.conaffinity = 0
    stage_mat.group = 2
    stage_mat.rgba = [0.22, 0.42, 0.52, 0.78]

    if layout_name == "lunar_pocket_v1":
        # Non-overlapping 4-sided slick-PETG (mu=0.04) tapered funnel pocket above a
        # full-footprint high-grip TPU elastomer floor gasket (mu=1.50). All printable
        # polymer/elastomer, zero wood, >= 65 mm vertical clearance below side handles.
        jig_base = spec.worldbody.add_geom()
        jig_base.name = "assembly_jig_baseplate"
        jig_base.type = mujoco.mjtGeom.mjGEOM_BOX
        jig_base.pos = [jx, jy, wb_z + 0.0008]
        jig_base.size = [JIG_INNER_HALF_X_M, JIG_INNER_HALF_Y_M, 0.0008]
        jig_base.priority = 1
        jig_base.friction = [1.50, 0.030, 0.008]
        jig_base.solref = [0.025, 1.5]
        jig_base.solimp = [0.85, 0.95, 0.004, 0.5, 2.0]
        jig_base.group = 2
        jig_base.rgba = [0.15, 0.18, 0.22, 1.0]

        slot_site = spec.worldbody.add_site()
        slot_site.name = JIG_SLOT_SITE
        slot_site.pos = [jx, jy, wb_z + 0.0016]
        slot_site.size = [0.016, 0.016, 0.016]
        slot_site.rgba = [0.15, 0.90, 0.45, 0.80]

        bevel_rad = math.radians(float(pocket_bevel_deg))
        wall_h = float(pocket_height_m)
        wall_t = 0.005
        half_t = 0.5 * wall_t
        wall_l = wall_h / max(1e-6, math.cos(bevel_rad))
        h_off = 0.5 * wall_l * math.sin(bevel_rad) + half_t * math.cos(bevel_rad)
        z_ctr = wb_z + 0.0016 + 0.5 * wall_l * math.cos(bevel_rad) - half_t * math.sin(bevel_rad)
        flare_span = wall_l * math.sin(bevel_rad) + half_t
        cos_h = math.cos(0.5 * bevel_rad)
        sin_h = math.sin(0.5 * bevel_rad)
        pocket_walls = (
            (
                "jig_gasket_nx",
                [jx - JIG_INNER_HALF_X_M - h_off, jy, z_ctr],
                [half_t, JIG_INNER_HALF_Y_M + flare_span, 0.5 * wall_l],
                [cos_h, 0.0, -sin_h, 0.0],
            ),
            (
                "jig_gasket_px",
                [jx + JIG_INNER_HALF_X_M + h_off, jy, z_ctr],
                [half_t, JIG_INNER_HALF_Y_M + flare_span, 0.5 * wall_l],
                [cos_h, 0.0, sin_h, 0.0],
            ),
            (
                "jig_gasket_ny",
                [jx, jy - JIG_INNER_HALF_Y_M - h_off, z_ctr],
                [JIG_INNER_HALF_X_M + flare_span, half_t, 0.5 * wall_l],
                [cos_h, sin_h, 0.0, 0.0],
            ),
            (
                "jig_gasket_py",
                [jx, jy + JIG_INNER_HALF_Y_M + h_off, z_ctr],
                [JIG_INNER_HALF_X_M + flare_span, half_t, 0.5 * wall_l],
                [cos_h, -sin_h, 0.0, 0.0],
            ),
        )
        for rname, rpos, rsize, rquat in pocket_walls:
            rg = spec.worldbody.add_geom()
            rg.name = rname
            rg.type = mujoco.mjtGeom.mjGEOM_BOX
            rg.pos = rpos
            rg.size = rsize
            rg.quat = rquat
            rg.priority = 1
            rg.friction = [0.04, 0.002, 0.0005]
            rg.solref = [0.045, 2.2]
            rg.solimp = [0.85, 0.95, 0.004, 0.5, 2.0]
            rg.group = 2
            rg.rgba = [0.20, 0.30, 0.38, 1.0]

        for ci, cy_s in enumerate((-1, 1)):
            post = spec.worldbody.add_geom()
            post.name = f"jig_metal_guide_post_{ci}"
            post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            post.pos = [
                jx - JIG_INNER_HALF_X_M - flare_span - 0.012,
                jy + cy_s * (JIG_INNER_HALF_Y_M + flare_span + 0.008),
                wb_z + 0.032,
            ]
            post.size = [0.006, 0.032, 0.0]
            post.contype = 0
            post.conaffinity = 0
            post.group = 2
            post.rgba = [0.78, 0.82, 0.88, 1.0]

        if slot_obstructed:
            obs = spec.worldbody.add_geom()
            obs.name = "jig_slot_obstruction_block"
            obs.type = mujoco.mjtGeom.mjGEOM_BOX
            obs.pos = [jx, jy, wb_z + 0.048]
            obs.size = [JIG_INNER_HALF_X_M - 0.008, JIG_INNER_HALF_Y_M - 0.008, 0.048]
            obs.friction = [0.90, 0.02, 0.005]
            obs.group = 2
            obs.rgba = [0.85, 0.20, 0.16, 1.0]
    else:
        # 2. Modular assembly receiver dock on workbench: flush compliant elastomer/rubber
        #    floor gasket pad (z = wb_z + 0.004 m, high grip mu = 0.95) framed by three
        #    zero-shelf 45-degree beveled alignment guides along -X, -Y, and +Y strictly at
        #    X <= dock_x_max so staged panel at (-0.025, -0.480) has clean 10 mm clearance.
        dock_x_max = float(PANEL_STAGE_XY[0]) + dx_app - PANEL_HALF_X_M - 0.010
        dock_x_min = jx - JIG_INNER_HALF_X_M - 0.032
        dock_cx = 0.5 * (dock_x_min + dock_x_max)
        dock_hx = 0.5 * (dock_x_max - dock_x_min)

        # High-grip compliant elastomer floor gasket pad (z = wb_z + 0.0016 m, priority = 1,
        # mu = 1.15) absorbs slide momentum immediately upon seating so zero rebound on Earth/Mars/Moon.
        jig_base = spec.worldbody.add_geom()
        jig_base.name = "assembly_jig_baseplate"
        jig_base.type = mujoco.mjtGeom.mjGEOM_BOX
        jig_base.pos = [dock_cx, jy, wb_z + 0.0008]
        jig_base.size = [dock_hx, JIG_INNER_HALF_Y_M, 0.0008]
        jig_base.priority = 1
        jig_base.friction = [1.15, 0.025, 0.006]
        jig_base.solref = [0.025, 1.5]
        jig_base.solimp = [0.85, 0.95, 0.004, 0.5, 2.0]
        jig_base.group = 2
        jig_base.rgba = [0.15, 0.18, 0.22, 1.0]

        slot_site = spec.worldbody.add_site()
        slot_site.name = JIG_SLOT_SITE
        slot_site.pos = [jx, jy, wb_z + 0.0016]
        slot_site.size = [0.016, 0.016, 0.016]
        slot_site.rgba = [0.15, 0.90, 0.45, 0.80]

        # Zero-shelf 45-degree overdamped elastomer-backed alignment guides along -X, -Y, +Y.
        # Thickness-compensated inner faces + priority = 1 + mu = 0.20 + overdamped solref = (0.045, 2.2)
        # glides panels smoothly down to z = 0.8016 m with zero ski-jump rebound across 0.165-1.0 g.
        ramp_len = 0.062
        ramp_t = 0.005
        t_comp = 0.0025
        ramp_off = 0.5 * ramp_len * math.sqrt(0.5)
        ramp_z = wb_z + 0.0015 + ramp_off
        rail_x_min = jx - JIG_INNER_HALF_X_M - 2.0 * ramp_off - t_comp
        rail_cx = 0.5 * (rail_x_min + dock_x_max)
        rail_hx = 0.5 * (dock_x_max - rail_x_min)
        cos_a = math.cos(math.radians(45.0) * 0.5)
        sin_a = math.sin(math.radians(45.0) * 0.5)
        gasket_specs = (
            (
                "jig_gasket_nx",
                [jx - JIG_INNER_HALF_X_M - ramp_off - t_comp, jy, ramp_z],
                [0.5 * ramp_t, JIG_INNER_HALF_Y_M + 2.0 * ramp_off, 0.5 * ramp_len],
                [cos_a, 0.0, -sin_a, 0.0],
            ),
            (
                "jig_gasket_ny",
                [rail_cx, jy - JIG_INNER_HALF_Y_M - ramp_off - t_comp, ramp_z],
                [rail_hx, 0.5 * ramp_t, 0.5 * ramp_len],
                [cos_a, sin_a, 0.0, 0.0],
            ),
            (
                "jig_gasket_py",
                [rail_cx, jy + JIG_INNER_HALF_Y_M + ramp_off + t_comp, ramp_z],
                [rail_hx, 0.5 * ramp_t, 0.5 * ramp_len],
                [cos_a, -sin_a, 0.0, 0.0],
            ),
        )
        for rname, rpos, rsize, rquat in gasket_specs:
            rg = spec.worldbody.add_geom()
            rg.name = rname
            rg.type = mujoco.mjtGeom.mjGEOM_BOX
            rg.pos = rpos
            rg.size = rsize
            rg.quat = rquat
            rg.priority = 1
            rg.friction = [0.20, 0.005, 0.001]
            rg.solref = [0.045, 2.2]
            rg.solimp = [0.85, 0.95, 0.004, 0.5, 2.0]
            rg.group = 2
            rg.rgba = [0.18, 0.22, 0.27, 1.0]

        # Printed/CNC metal corner guide posts outside the -X gasket corners.
        for ci, cy_s in enumerate((-1, 1)):
            post = spec.worldbody.add_geom()
            post.name = f"jig_metal_guide_post_{ci}"
            post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            post.pos = [
                jx - JIG_INNER_HALF_X_M - 0.036,
                jy + cy_s * (JIG_INNER_HALF_Y_M + 0.030),
                wb_z + 0.032,
            ]
            post.size = [0.006, 0.032, 0.0]
            post.contype = 0
            post.conaffinity = 0
            post.group = 2
            post.rgba = [0.78, 0.82, 0.88, 1.0]

        # Optional fail-closed slot obstruction block (proves zero silent welding/snapping).
        if slot_obstructed:
            obs = spec.worldbody.add_geom()
            obs.name = "jig_slot_obstruction_block"
            obs.type = mujoco.mjtGeom.mjGEOM_BOX
            obs.pos = [dock_cx, jy, wb_z + 0.048]
            obs.size = [max(0.038, dock_hx - 0.008), JIG_INNER_HALF_Y_M - 0.008, 0.048]
            obs.friction = [0.90, 0.02, 0.005]
            obs.group = 2
            obs.rgba = [0.85, 0.20, 0.16, 1.0]

    # 3. Dynamic 3D-printed polymer wall/frame module (polymer_wall_panel).
    #    Exact ergonomic handle shell geometry matching Anthro-01's verified bimanual
    #    envelope (X: +-0.130, Y: +-0.178, side sills Z: 0.012..0.118, 114 mm Y handle
    #    cutouts Z: 0.118..0.154, top handle rims Z: 0.154..0.180) + central interior
    #    ribbed hub & alignment pin bore (X: +-0.048, Y: +-0.048).
    m_scale = float(panel_mass_kg) / PANEL_DEFAULT_MASS_KG
    panel = spec.worldbody.add_body()
    panel.name = PANEL_BODY_NAME
    panel.pos = [sx, sy, wb_z]
    p_fj = panel.add_freejoint()
    p_fj.name = "polymer_wall_panel_freejoint"

    # Full-width flat polymer baseplate (Z: 0.000..0.014 m).
    p_foot = panel.add_geom()
    p_foot.name = "panel_bottom_baseplate_col"
    p_foot.type = mujoco.mjtGeom.mjGEOM_BOX
    p_foot.pos = [0.0, 0.0, 0.007]
    p_foot.size = [PANEL_HALF_X_M, PANEL_HALF_Y_M, 0.007]
    p_foot.mass = 0.38 * m_scale
    p_foot.condim = 4
    p_foot.friction = [0.80, 0.02, 0.005]
    p_foot.solref = [0.004, 1.0]
    p_foot.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    p_foot.group = 2
    p_foot.rgba = [0.18, 0.46, 0.62, 1.0]

    # Front and back outer structural walls (Y = +-0.1715 m, Z: 0.014..0.180 m).
    for fb_tag, y_sign in (("front", -1.0), ("back", 1.0)):
        beam = panel.add_geom()
        beam.name = f"panel_frame_beam_{fb_tag}_col"
        beam.type = mujoco.mjtGeom.mjGEOM_BOX
        beam.pos = [0.0, y_sign * (PANEL_HALF_Y_M - 0.0065), 0.097]
        beam.size = [PANEL_HALF_X_M, 0.0065, 0.083]
        beam.mass = 0.16 * m_scale
        beam.condim = 4
        beam.friction = [0.80, 0.02, 0.005]
        beam.solref = [0.004, 1.0]
        beam.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        beam.group = 2
        beam.rgba = [0.22, 0.54, 0.70, 1.0]

    # Symmetric central floor locking-bore sleeve resting on the polymer baseplate
    # (local (0, 0), inner +-0.044 m, outer +-0.049 m, z: 0.014..0.070 m, 48 mm below
    # the side handle windows) capturing the low-CoM alignment pin upright through carry.
    bore_cx, bore_cy = float(PANEL_PIN_BORE_LOCAL_XY[0]), float(PANEL_PIN_BORE_LOCAL_XY[1])
    bore_inner = 0.044
    bore_wall_t = 0.005
    bore_h = 0.056
    bore_z = PANEL_BORE_FLOOR_Z_LOCAL_M + 0.5 * bore_h
    bore_walls = (
        ("panel_bore_wall_nx", [bore_cx - (bore_inner + 0.5 * bore_wall_t), bore_cy, bore_z], [0.5 * bore_wall_t, bore_inner + bore_wall_t, 0.5 * bore_h]),
        ("panel_bore_wall_px", [bore_cx + (bore_inner + 0.5 * bore_wall_t), bore_cy, bore_z], [0.5 * bore_wall_t, bore_inner + bore_wall_t, 0.5 * bore_h]),
        ("panel_bore_wall_ny", [bore_cx, bore_cy - (bore_inner + 0.5 * bore_wall_t), bore_z], [bore_inner, 0.5 * bore_wall_t, 0.5 * bore_h]),
        ("panel_bore_wall_py", [bore_cx, bore_cy + (bore_inner + 0.5 * bore_wall_t), bore_z], [bore_inner, 0.5 * bore_wall_t, 0.5 * bore_h]),
    )
    for bname, bpos, bsize in bore_walls:
        bg = panel.add_geom()
        bg.name = bname
        bg.type = mujoco.mjtGeom.mjGEOM_BOX
        bg.pos = bpos
        bg.size = bsize
        bg.mass = 0.040 * m_scale
        bg.condim = 4
        bg.priority = 1
        bg.friction = [0.20, 0.005, 0.001]
        bg.solref = [0.025, 1.8]
        bg.group = 2
        bg.rgba = [0.18, 0.44, 0.58, 1.0]

    # Twin side walls + handle cutouts matching calibration_tote exact bounds:
    # lower sill Z: 0.014..0.118, front/back window posts Y: +-0.058..+-0.168 Z: 0.118..0.154,
    # top handle rim bar Y: +-0.168 Z: 0.154..0.180 (center z = 0.167 m).
    for side_tag, x_sign in (("left", -1.0), ("right", 1.0)):
        hx = x_sign * PANEL_HANDLE_X_M
        sill = panel.add_geom()
        sill.name = f"panel_side_sill_{side_tag}_col"
        sill.type = mujoco.mjtGeom.mjGEOM_BOX
        sill.pos = [hx, 0.0, 0.066]
        sill.size = [0.0065, 0.165, 0.052]
        sill.mass = 0.12 * m_scale
        sill.condim = 4
        sill.friction = [0.80, 0.02, 0.005]
        sill.solref = [0.004, 1.0]
        sill.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        sill.group = 2
        sill.rgba = [0.22, 0.54, 0.70, 1.0]

        for fb_tag, y_sign in (("front", -1.0), ("back", 1.0)):
            post = panel.add_geom()
            post.name = f"panel_handle_{side_tag}_{fb_tag}_post"
            post.type = mujoco.mjtGeom.mjGEOM_BOX
            post.pos = [hx, y_sign * 0.112, 0.136]
            post.size = [0.0065, 0.054, 0.018]
            post.mass = 0.018 * m_scale
            post.condim = 4
            post.friction = [0.80, 0.02, 0.005]
            post.solref = [0.004, 1.0]
            post.group = 2
            post.rgba = [0.22, 0.54, 0.70, 1.0]

        rim = panel.add_geom()
        rim.name = f"panel_handle_{side_tag}_rim_col"
        rim.type = mujoco.mjtGeom.mjGEOM_BOX
        rim.pos = [hx, 0.0, PANEL_HANDLE_Z_M]
        rim.size = [0.0065, 0.165, 0.013]
        rim.mass = 0.044 * m_scale
        rim.condim = 4
        rim.friction = [0.80, 0.02, 0.005]
        rim.solref = [0.004, 1.0]
        rim.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        rim.group = 2
        rim.rgba = [0.90, 0.76, 0.18, 1.0]

        hsite = panel.add_site()
        hsite.name = (
            PANEL_LEFT_HANDLE_SITE if side_tag == "left" else PANEL_RIGHT_HANDLE_SITE
        )
        hsite.pos = [hx, 0.0, PANEL_HANDLE_Z_M]
        hsite.size = [0.007, 0.045, 0.013]
        hsite.rgba = [0.95, 0.25, 0.25, 0.35]

    bsite = panel.add_site()
    bsite.name = PANEL_PIN_BORE_SITE
    bsite.pos = [bore_cx, bore_cy, PANEL_BORE_FLOOR_Z_LOCAL_M + 0.004]
    bsite.size = [0.014, 0.014, 0.014]
    bsite.rgba = [0.95, 0.55, 0.12, 0.85]

    # 4. Printed-metal captive alignment pin staging pad + dynamic pin body.
    pin_pad = spec.worldbody.add_geom()
    pin_pad.name = "metal_pin_stage_pad_visual"
    pin_pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pin_pad.pos = [px, py, wb_z + 0.0015]
    pin_pad.size = [0.036, 0.0015, 0.0]
    pin_pad.contype = 0
    pin_pad.conaffinity = 0
    pin_pad.group = 2
    pin_pad.rgba = [0.68, 0.72, 0.78, 0.90]

    pin = spec.worldbody.add_body()
    pin.name = PIN_BODY_NAME
    pin.pos = [px, py, wb_z]
    pin_fj = pin.add_freejoint()
    pin_fj.name = "metal_alignment_pin_freejoint"

    # Low-CoM captive steel-base + polymer-grip alignment pin (total 0.18 kg, z_com = 0.041 m
    # < 0.056 m bore sleeve height so the seated pin remains upright through lift, carry & nudge).
    p_cyl = pin.add_geom()
    p_cyl.name = "metal_alignment_pin_shaft_col"
    p_cyl.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_cyl.pos = [0.0, 0.0, PIN_HALF_H_M]
    p_cyl.size = [PIN_RADIUS_M, PIN_HALF_H_M, 0.0]
    p_cyl.mass = 0.050
    p_cyl.condim = 6
    p_cyl.friction = [1.05, 0.025, 0.006]
    p_cyl.solref = [0.004, 1.0]
    p_cyl.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    p_cyl.group = 2
    p_cyl.rgba = [0.78, 0.82, 0.88, 1.0]

    p_base = pin.add_geom()
    p_base.name = "metal_alignment_pin_steel_base_col"
    p_base.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_base.pos = [0.0, 0.0, 0.024]
    p_base.size = [PIN_RADIUS_M - 0.001, 0.024, 0.0]
    p_base.mass = 0.130
    p_base.contype = 0
    p_base.conaffinity = 0
    p_base.group = 2
    p_base.rgba = [0.55, 0.60, 0.68, 1.0]

    p_cap = pin.add_geom()
    p_cap.name = "metal_alignment_pin_collar_vis"
    p_cap.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_cap.pos = [0.0, 0.0, 2.0 * PIN_HALF_H_M - 0.008]
    p_cap.size = [PIN_RADIUS_M + 0.004, 0.008, 0.0]
    p_cap.mass = 0.0
    p_cap.contype = 0
    p_cap.conaffinity = 0
    p_cap.group = 2
    p_cap.rgba = [0.92, 0.44, 0.14, 1.0]

    pg_site = pin.add_site()
    pg_site.name = PIN_GRIP_SITE
    pg_site.pos = [0.0, 0.0, 0.072]
    pg_site.size = [0.010, 0.010, 0.010]
    pg_site.rgba = [0.2, 0.9, 0.3, 0.7]

    pt_site = pin.add_site()
    pt_site.name = PIN_TOP_SITE
    pt_site.pos = [0.0, 0.0, 2.0 * PIN_HALF_H_M]
    pt_site.size = [0.010, 0.010, 0.010]
    pt_site.rgba = [0.9, 0.5, 0.1, 0.7]

    # Append dynamic freejoint qpos to stand_neutral keyframe: panel (7) + pin (7) = 14.
    extra_qpos = [sx, sy, wb_z, 1.0, 0.0, 0.0, 0.0, px, py, wb_z, 1.0, 0.0, 0.0, 0.0]
    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = list(key.qpos) + extra_qpos
            break

    meta = {
        **rig_meta,
        "wood_used": WOOD_USED,
        "printable_materials": list(PRINTABLE_MATERIALS),
        "deferred_coverings": dict(DEFERRED_COVERINGS),
        "gravity_g": float(gravity_g),
        "covering": str(covering),
        "panel_mass_kg": round(float(panel_mass_kg), 4),
        "enable_walk_approach": bool(enable_walk_approach),
        "slot_obstructed": bool(slot_obstructed),
        "scene_layout": layout_name,
        "panel_stage_xy_m": [round(sx, 5), round(sy, 5)],
        "jig_slot_xy_m": [round(jx, 5), round(jy, 5)],
        "pin_stage_xy_m": [round(px, 5), round(py, 5)],
    }
    return spec, meta


_UNWELDED_BIMANUAL_BASE: type = (
    umq.UnweldedBimanualToteStepper if umq is not None else object
)


class _UnweldedPanelBimanualStepper(_UNWELDED_BIMANUAL_BASE):
    """2D-carry multi-gravity floating-base bimanual stepper for printable wall panels."""

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        *,
        left_handle_pos: np.ndarray,
        right_handle_pos: np.ndarray,
        shift_xy_m: tuple[float, float],
        lift_height_m: float = 0.145,
        lower_z_offset_m: float = 0.014,
        q_start: np.ndarray | None = None,
        arrival_data: mujoco.MjData | None = None,
        arrival_yaw_rad: float = 0.0,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = (
            compose_anthro_scene.WORKBENCH_SURFACE_Z
            if compose_anthro_scene is not None
            else 0.800
        ),
        com_y_offset_m: float = (
            umq.DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M
            if umq is not None
            else 0.044
        ),
        gravity_scale_gains: bool = True,
        friction_coeff: float | None = None,
        use_pose_servoing: bool = False,
        servo_xy_offset: tuple[float, float] = (-0.046, -0.011),
        servo_dx_bounds: tuple[float, float] = (-0.225, -0.145),
        servo_dy_bounds: tuple[float, float] = (-0.060, 0.060),
        lower_servo_gain: float = 0.55,
        lower_servo_frac: float = 0.60,
        lower_servo_clip: float = 0.032,
        continuous_lift: bool = False,
        lower_freeze_start_frac: float = 0.58,
        arm_gain_scale: float | None = None,
        release_dx_out_m: float = 0.115,
        release_dz_up_m: float = 0.010,
        settle_high_clear: bool = False,
        lower_freeze_load_scale: float = 1.0,
        hand_gain_scale: float = 1.0,
        use_z_lower_servo: bool = False,
        servo_xy_alpha: float = 0.10,
    ) -> None:
        self.shift_x_m = float(shift_xy_m[0])
        self.shift_y_m = float(shift_xy_m[1])
        self.lower_z_offset_m = float(lower_z_offset_m)
        self.use_pose_servoing = bool(use_pose_servoing)
        self._servo_xy_offset = (float(servo_xy_offset[0]), float(servo_xy_offset[1]))
        self._servo_dx_bounds = (float(servo_dx_bounds[0]), float(servo_dx_bounds[1]))
        self._servo_dy_bounds = (float(servo_dy_bounds[0]), float(servo_dy_bounds[1]))
        self._lower_servo_gain = float(lower_servo_gain)
        self._lower_servo_frac = float(lower_servo_frac)
        self._lower_servo_clip = float(lower_servo_clip)
        self._continuous_lift = bool(continuous_lift)
        self._release_dx_out_m = float(release_dx_out_m)
        self._release_dz_up_m = float(release_dz_up_m)
        self._settle_high_clear = bool(settle_high_clear)
        self._use_z_lower_servo = bool(use_z_lower_servo)
        self._servo_xy_alpha = float(servo_xy_alpha)
        self._panel_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PANEL_BODY_NAME))
        self._slot_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, JIG_SLOT_SITE))
        self._servo_xy = np.zeros(2, dtype=np.float64)
        self._servo_z: float = 0.0
        self._panel_hold_xy: np.ndarray | None = None
        self._shift_resolved: bool = False
        self._tabletop_z = tabletop_z
        self._fixed_com_y_m: float | None = None
        q_init = (
            arrival_data.qpos[: wqp.ANTHRO_NQ].copy()
            if (arrival_data is not None and q_start is None)
            else q_start
        )
        super().__init__(
            model,
            topology,
            left_handle_pos=left_handle_pos,
            right_handle_pos=right_handle_pos,
            q_start=q_init,
            lift_height_m=lift_height_m,
            lateral_shift_m=self.shift_x_m,
            phase_steps=phase_steps,
            tabletop_z=tabletop_z,
            com_y_offset_m=com_y_offset_m,
        )

        # Re-create stand_balance with explicit gravity_scale_gains and covering friction.
        d_init = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, d_init, 0)
        mujoco.mj_forward(model, d_init)
        grav_g = float(abs(model.opt.gravity[2])) / 9.81
        use_g = bool(gravity_scale_gains and abs(grav_g - 1.0) > 1e-3)
        self.stand_balance = sbq.UnweldedStandBalanceController(
            model,
            topology,
            data_ref=d_init,
            gravity_scale_gains=use_g,
            friction_coeff=friction_coeff,
        )
        self.stand_balance.COM_Y_OFFSET_M = float(umq.UNWELDED_BIMANUAL_COM_Y_RAMP_START_M)

        # Gravity-scale upper-body trunk & arm QP stiffness on Mars (0.378 g) / Moon (0.165 g)
        # so arm/trunk reaction torques never overpower reduced gravitational restoring moments.
        if use_g:
            g_arm = max(0.35, math.sqrt(min(1.0, grav_g)))
            self.controller.kp[:] *= g_arm
            self.controller.kd[:] *= math.sqrt(g_arm)
            self.controller.ki[:] *= g_arm
            if arm_gain_scale is not None:
                a_scale = float(arm_gain_scale)
                arm_ind = [
                    i
                    for i, nm in enumerate(self.topology.ind_names)
                    if nm in wqp.ARM_IND_JOINTS_R or nm in wqp.ARM_IND_JOINTS_L
                ]
                self.controller.kp[arm_ind] *= a_scale / g_arm
                self.controller.kd[arm_ind] *= math.sqrt(a_scale) / math.sqrt(g_arm)
                self.controller.ki[arm_ind] *= a_scale / g_arm
            tr_ind = [
                i for i, nm in enumerate(self.topology.ind_names) if nm in wqp.TRUNK_IND_JOINTS
            ]
            self.controller.kp[tr_ind] = 320.0 * max(0.35, grav_g)
            self.controller.kd[tr_ind] = 75.0 * max(0.50, math.sqrt(grav_g))
            self.controller.ki[tr_ind] = 30.0 * max(0.35, grav_g)
            self.controller.kp[self._leg_ind] = 0.0
            self.controller.kd[self._leg_ind] = 0.0
            self.controller.ki[self._leg_ind] = 0.0

        self._lower_freeze_start_frac = float(lower_freeze_start_frac)
        self._lower_freeze_load_scale = float(lower_freeze_load_scale)
        self._hand_gain_scale = float(hand_gain_scale)
        if arrival_data is not None:
            self.stand_balance.bind_arrival_stance(
                model,
                arrival_data,
                arrival_yaw_rad=(
                    float(arrival_yaw_rad)
                    if abs(float(arrival_yaw_rad)) > 1e-12
                    else None
                ),
            )
            self._q_pel_ref = arrival_data.qpos[:7].copy()
            self._live_pel_qpos = arrival_data.qpos[:7].copy()
            # Re-solve ALL Stage 1 pre-lift waypoints from the arrived pelvis pose!
            q_arr = arrival_data.qpos[: wqp.ANTHRO_NQ].copy()
            q_appr_open, w_appr, ik_appr = bq._solve_symmetric_handle_ik(
                model, topology, self.left_handle_init, self.right_handle_init,
                dx_out_m=0.160, dy_back_m=0.042, dz_up_m=0.022,
                q_init=q_arr, posture="open", tabletop_z=tabletop_z,
            )
            q_pre_open, w_pre, ik_pre = bq._solve_symmetric_handle_ik(
                model, topology, self.left_handle_init, self.right_handle_init,
                dx_out_m=0.085, dy_back_m=0.038, dz_up_m=0.004,
                q_init=q_appr_open, posture="open", tabletop_z=tabletop_z,
            )
            q_grsp, w_grsp, ik_grsp = bq._solve_symmetric_handle_ik(
                model, topology, self.left_handle_init, self.right_handle_init,
                dx_out_m=0.035, dy_back_m=0.037, dz_up_m=0.001,
                q_init=q_pre_open, posture="power_grasp", tabletop_z=tabletop_z,
            )
            self._q_grsp_lift_engage, _, _ = bq._solve_symmetric_handle_ik(
                model, topology, self.left_handle_init, self.right_handle_init,
                dx_out_m=0.035, dy_back_m=0.045, dz_up_m=0.003,
                shift_xyz_m=(0.0, 0.0, 0.092),
                q_init=q_grsp, posture="power_grasp", tabletop_z=tabletop_z,
            )
            q_lift_arr, w_lift_arr, ik_lift_arr = bq._solve_symmetric_handle_ik(
                model, topology, self.left_handle_init, self.right_handle_init,
                dx_out_m=0.035, dy_back_m=0.045, dz_up_m=0.003,
                shift_xyz_m=(0.0, 0.0, float(self.lift_height_m) + 0.006),
                q_init=self._q_grsp_lift_engage, posture="power_grasp", tabletop_z=tabletop_z,
            )
            self.q_approach_via = wqp.build_lifted_transit_waypoint(
                topology, q_arr, q_appr_open
            )
            self.phase_segments["approach"] = (q_arr, q_appr_open, True)
            self.phase_segments["pre_grasp"] = (q_appr_open, q_pre_open, False)
            self.phase_segments["grasp_close"] = (q_pre_open, q_grsp, False)
            self.phase_segments["lift"] = (self._q_grsp_lift_engage, q_lift_arr, False)
            self.phase_segments["hold"] = (q_lift_arr, q_lift_arr, False)
            self.wrist_targets_by_phase["approach"] = w_appr
            self.wrist_targets_by_phase["pre_grasp"] = w_pre
            self.wrist_targets_by_phase["grasp_close"] = w_grsp
            self.wrist_targets_by_phase["lift"] = w_lift_arr
            self.wrist_targets_by_phase["hold"] = w_lift_arr
            self.ik_by_phase["approach"] = ik_appr
            self.ik_by_phase["pre_grasp"] = ik_pre
            self.ik_by_phase["grasp_close"] = ik_grsp
            self.ik_by_phase["lift"] = ik_lift_arr
            self.ik_by_phase["hold"] = ik_lift_arr
        else:
            self.stand_balance.reset(0.05, float(d_init.time))

        # Re-solve post-lift waypoints with full 2D (shift_x_m, shift_y_m) carry & jig base Z.
        target_lift_m = float(self.lift_height_m) + 0.006
        q_lift = self.phase_segments["lift"][1]
        q_shift, w_shift, ik_shift = bq._solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.045,
            dz_up_m=0.003,
            shift_xyz_m=(self.shift_x_m, self.shift_y_m, target_lift_m),
            q_init=q_lift,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_low, w_low, ik_low = bq._solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.045,
            dz_up_m=0.003,
            shift_xyz_m=(self.shift_x_m, self.shift_y_m, self.lower_z_offset_m),
            q_init=q_shift,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_rel, w_rel, ik_rel = bq._solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=self._release_dx_out_m,
            dy_back_m=0.042,
            dz_up_m=self._release_dz_up_m,
            shift_xyz_m=(self.shift_x_m, self.shift_y_m, self.lower_z_offset_m),
            q_init=q_low,
            posture="open",
            tabletop_z=tabletop_z,
        )
        # Retract arms HIGH & BACK in settle (z = 1.10 m -> 160 mm above metal_alignment_pin)
        # so Stage 1's retraction never sweeps through the staged pin while settling pelvis tilt < 6 deg.
        q_base_s = q_init.copy() if q_init is not None else d_init.qpos[: wqp.ANTHRO_NQ].copy()
        pel_xy = q_base_s[:2].copy()
        settle_targets = (
            {
                "capitate_r": np.array(
                    [float(pel_xy[0]) - 0.30, float(pel_xy[1]) - 0.24, 1.15], dtype=np.float64
                ),
                "capitate_l": np.array(
                    [float(pel_xy[0]) + 0.24, float(pel_xy[1]) - 0.24, 1.15], dtype=np.float64
                ),
            }
            if self._settle_high_clear
            else {
                "capitate_r": np.array(
                    [float(pel_xy[0]) - 0.24, float(pel_xy[1]) - 0.24, 1.09], dtype=np.float64
                ),
                "capitate_l": np.array(
                    [float(pel_xy[0]) + 0.21, float(pel_xy[1]) - 0.24, 1.11], dtype=np.float64
                ),
            }
        )
        ik_s = wqp.solve_coupling_aware_ik(
            model,
            topology,
            settle_targets,
            q_init=q_rel,
            active_joint_names=set(wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L),
            tabletop_z=None,
            hand_posture="open",
            max_iters=120,
            damping=0.03,
            posture_weight=0.005,
        )
        q_settle = np.asarray(ik_s["qpos"], dtype=np.float64)[: wqp.ANTHRO_NQ].copy()
        for jn in wqp.TRUNK_IND_JOINTS:
            if jn in topology.name_to_ind:
                qadr = int(topology.ind_qposadr[topology.name_to_ind[jn]])
                q_settle[qadr] = float(q_base_s[qadr])
        q_settle = topology.apply_couplings(q_settle, clamp_limits=True)
        w_settle = w_rel
        ik_settle = ik_rel
        self._q_rel = q_rel
        q_low_open_post = np.asarray(
            reference_gait.apply_hand_posture(
                topology.rig_manifest, q_low.tolist(), "open"
            ),
            dtype=np.float64,
        )
        q_low_open_post = topology.apply_couplings(q_low_open_post, clamp_limits=True)
        q_low_ind = q_low[topology.ind_qposadr].copy()
        q_lo_ind = q_low_open_post[topology.ind_qposadr]
        q_low_ind[self._ind_hand_r] = q_lo_ind[self._ind_hand_r]
        q_low_ind[self._ind_hand_l] = q_lo_ind[self._ind_hand_l]
        self._q_low_open = q_low.copy()
        self._q_low_open[topology.ind_qposadr] = q_low_ind
        self._q_low_open = topology.apply_couplings(self._q_low_open, clamp_limits=True)

        self.phase_segments["shift"] = (q_lift, q_shift, False)
        if self._continuous_lift:
            q_grsp_end = self.phase_segments["grasp_close"][1].copy()
            self.phase_segments["lift"] = (q_grsp_end, q_lift.copy(), False)
        self.phase_segments["lower"] = (q_shift, q_low, False)
        self.phase_segments["release"] = (q_low, q_rel, False)
        self.phase_segments["settle"] = (q_rel, q_settle, False)
        self.wrist_targets_by_phase["shift"] = w_shift
        self.wrist_targets_by_phase["lower"] = w_low
        self.wrist_targets_by_phase["release"] = w_rel
        self.wrist_targets_by_phase["settle"] = w_settle
        self.ik_by_phase["shift"] = ik_shift
        self.ik_by_phase["lower"] = ik_low
        self.ik_by_phase["release"] = ik_rel
        self.ik_by_phase["settle"] = ik_settle

    def _apply_wrist_ik_delta(
        self,
        model: mujoco.MjModel,
        q_base: np.ndarray,
        dwr: np.ndarray,
        dwl: np.ndarray,
    ) -> np.ndarray:
        if self.use_pose_servoing and (
            abs(float(self._servo_xy[0])) > 1e-6
            or abs(float(self._servo_xy[1])) > 1e-6
            or abs(float(self._servo_z)) > 1e-6
        ):
            s_vec = np.array(
                [float(self._servo_xy[0]), float(self._servo_xy[1]), float(self._servo_z)],
                dtype=np.float64,
            )
            return super()._apply_wrist_ik_delta(model, q_base, dwr + s_vec, dwl + s_vec)
        return super()._apply_wrist_ik_delta(model, q_base, dwr, dwl)

    def step_phase(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        step: int,
        n_steps: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if self.use_pose_servoing and self._panel_bid >= 0 and self._slot_sid >= 0:
            if phase_name == "approach" and int(step) == 0:
                self._servo_xy[:] = 0.0
                self._servo_z = 0.0
                self._panel_hold_xy = None
                self._shift_resolved = False
            elif phase_name == "hold":
                self._panel_hold_xy = data.body(self._panel_bid).xpos[:2].copy()
            elif phase_name == "shift":
                slot_xy = data.site_xpos[self._slot_sid][:2]
                p_now = data.body(self._panel_bid).xpos[:2]
                if not self._shift_resolved:
                    # Re-solve exact DLS IK for shift/lower/release once at shift entry using
                    # the actual lifted panel-to-slot delta (obs[1518:1520]), eliminating
                    # lift-slip drift without lag-induced wrist fighting during shift!
                    self._shift_resolved = True
                    self._panel_hold_xy = p_now.copy()
                    # Re-target shift/lower/release around live lifted panel XY while
                    # preserving gravity-calibrated wrist-tracking compensation.
                    req_dx = float(
                        np.clip(
                            float(slot_xy[0] - p_now[0]) + self._servo_xy_offset[0],
                            self._servo_dx_bounds[0],
                            self._servo_dx_bounds[1],
                        )
                    )
                    req_dy = float(
                        np.clip(
                            float(slot_xy[1] - p_now[1]) + self._servo_xy_offset[1],
                            self._servo_dy_bounds[0],
                            self._servo_dy_bounds[1],
                        )
                    )
                    target_lift_m = float(self.lift_height_m) + 0.006
                    q_lift_ref = self.phase_segments["lift"][1]
                    q_sh_new, w_sh_new, ik_sh_new = bq._solve_symmetric_handle_ik(
                        model,
                        self.topology,
                        self.left_handle_init,
                        self.right_handle_init,
                        dx_out_m=0.035,
                        dy_back_m=0.045,
                        dz_up_m=0.003,
                        shift_xyz_m=(req_dx, req_dy, target_lift_m),
                        q_init=q_lift_ref,
                        posture="power_grasp",
                        tabletop_z=self._tabletop_z,
                    )
                    q_lo_new, w_lo_new, ik_lo_new = bq._solve_symmetric_handle_ik(
                        model,
                        self.topology,
                        self.left_handle_init,
                        self.right_handle_init,
                        dx_out_m=0.035,
                        dy_back_m=0.045,
                        dz_up_m=0.003,
                        shift_xyz_m=(req_dx, req_dy, self.lower_z_offset_m),
                        q_init=q_sh_new,
                        posture="power_grasp",
                        tabletop_z=self._tabletop_z,
                    )
                    q_re_new, w_re_new, ik_re_new = bq._solve_symmetric_handle_ik(
                        model,
                        self.topology,
                        self.left_handle_init,
                        self.right_handle_init,
                        dx_out_m=self._release_dx_out_m,
                        dy_back_m=0.042,
                        dz_up_m=self._release_dz_up_m,
                        shift_xyz_m=(req_dx, req_dy, self.lower_z_offset_m),
                        q_init=q_lo_new,
                        posture="open",
                        tabletop_z=self._tabletop_z,
                    )
                    q_lo_op = np.asarray(
                        reference_gait.apply_hand_posture(
                            self.topology.rig_manifest, q_lo_new.tolist(), "open"
                        ),
                        dtype=np.float64,
                    )
                    q_lo_op = self.topology.apply_couplings(q_lo_op, clamp_limits=True)
                    q_lo_ind = q_lo_new[self.topology.ind_qposadr].copy()
                    q_lo_ind[self._ind_hand_r] = q_lo_op[self.topology.ind_qposadr][self._ind_hand_r]
                    q_lo_ind[self._ind_hand_l] = q_lo_op[self.topology.ind_qposadr][self._ind_hand_l]
                    self._q_low_open = q_lo_new.copy()
                    self._q_low_open[self.topology.ind_qposadr] = q_lo_ind
                    self._q_low_open = self.topology.apply_couplings(
                        self._q_low_open, clamp_limits=True
                    )
                    _, q_settle_ref, _ = self.phase_segments["settle"]
                    self.phase_segments["shift"] = (q_lift_ref, q_sh_new, False)
                    self.phase_segments["lower"] = (q_sh_new, q_lo_new, False)
                    self.phase_segments["release"] = (q_lo_new, q_re_new, False)
                    self.phase_segments["settle"] = (q_re_new, q_settle_ref, False)
                    self.wrist_targets_by_phase["shift"] = w_sh_new
                    self.wrist_targets_by_phase["lower"] = w_lo_new
                    self.wrist_targets_by_phase["release"] = w_re_new
                    self.ik_by_phase["shift"] = ik_sh_new
                    self.ik_by_phase["lower"] = ik_lo_new
                    self.ik_by_phase["release"] = ik_re_new
            elif phase_name == "lower" and self._lower_freeze_alpha is None:
                slot_pos = data.site_xpos[self._slot_sid]
                slot_xy = slot_pos[:2]
                p_pos = data.body(self._panel_bid).xpos
                p_now = p_pos[:2]
                if int(step) < int(self._lower_servo_frac * float(n_steps)):
                    err_xy = slot_xy - p_now
                    tgt_servo = np.clip(
                        self._lower_servo_gain * err_xy,
                        -self._lower_servo_clip,
                        self._lower_servo_clip,
                    )
                    sa = self._servo_xy_alpha
                    self._servo_xy[:] = (1.0 - sa) * self._servo_xy + sa * tgt_servo
                    if self._use_z_lower_servo and int(step) >= int(0.45 * float(n_steps)):
                        # Guide lightweight micro-gravity panel cleanly down to elastomer
                        # gasket contact before release so it never drops from midair.
                        err_z = (float(slot_pos[2]) + 0.001) - float(p_pos[2])
                        tgt_z = float(np.clip(0.85 * err_z, -0.070, 0.015))
                        self._servo_z = (1.0 - sa) * self._servo_z + sa * tgt_z
            elif phase_name in ("release", "settle"):
                self._servo_xy *= 0.90
                self._servo_z *= 0.90
        if self._fixed_com_y_m is not None:
            # Low-g (Moon 0.165 g) fixed-COM override: prevents the +0.044 m approach ramp
            # from creating a backward-skating feedback loop under reduced foot normal force.
            self._live_pel_qpos = data.qpos[:7].copy()
            self.stand_balance.COM_Y_OFFSET_M = float(self._fixed_com_y_m)
            u_leg, bal_info = self.stand_balance.compute_ctrl(model, data)
            self.last_balance_info = bal_info
            ctrl, targets = bq.BimanualToteStepper.step_phase(
                self, model, data, phase_name, step, n_steps, dt_ctrl
            )
            out = ctrl.copy()
            out[self._leg_musc] = u_leg[self._leg_musc]
            self.controller._a_prev[self._leg_musc] = out[self._leg_musc]
            return out, targets
        return super().step_phase(model, data, phase_name, step, n_steps, dt_ctrl)


class UnweldedModularAssemblyController:
    """Floating-base 416-muscle modular polymer+elastomer+metal assembly controller.

    Workflow order (zero simulation reset, zero object welding, zero pose oracle):
    - Optional Stage 0 (``enable_walk_approach=True``): 4-step floating-base bipedal
      approach walk -> zero-reset ``bind_arrival_stance``.
    - Optional Stage 1 (``include_pin_stage=True``): Tactile 5-finger pickup of the
      low-CoM steel-base ``metal_alignment_pin`` (0.18 kg) and upright insertion into
      the staged ``polymer_wall_panel`` central floor locking bore.
    - Stage 2 (always): Zero-reset handoff on the shared standing balance controller
      -> bimanual lift, 2D carry, and compliant elastomer-gasket receiver dock seating
      of the assembled polymer+metal wall module (``<= 8.0 mm`` XY tolerance).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        covering: str = "elastomer_rubber",
        gravity_g: float = 1.0,
        include_pin_stage: bool = True,
        enable_walk_approach: bool = False,
        stage1_phase_steps: dict[str, int] | None = None,
        stage2_phase_steps: dict[str, int] | None = None,
        use_initial_pose_feedback: bool = False,
        teacher_profile: str = DEFAULT_MODULAR_TEACHER_PROFILE,
    ) -> None:
        self.model = model
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.covering = str(covering)
        self.gravity_g = float(gravity_g)
        self.include_pin_stage = bool(include_pin_stage)
        self.enable_walk_approach = bool(enable_walk_approach)
        self.use_initial_pose_feedback = bool(use_initial_pose_feedback)
        self.teacher_profile = resolve_modular_teacher_profile(teacher_profile)

        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        cov_mu = float(
            ecs.NON_BIO_COVERING_PROFILES.get(self.covering, {}).get(
                "sole_friction", 0.70
            )
        )
        self._cov_mu: float | None = (
            min(0.70, max(0.35, 0.85 * cov_mu))
            if (cov_mu < 0.70 or self.gravity_g < 0.99)
            else None
        )
        self._use_grav_scale = bool(abs(self.gravity_g - 1.0) > 1e-3)

        # Freeze nominal staging & jig coordinates once at t = 0 (strictly zero perturbation
        # or moving-object pose oracle: robot targets nominal staging cradle, never reads dx/dy).
        dx_app = WALK_APPROACH_DX_M if self.enable_walk_approach else 0.0
        dy_app = WALK_APPROACH_DY_M if self.enable_walk_approach else 0.0
        wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
        cradle_gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "assembly_stage_cradle_visual"
        )
        if cradle_gid >= 0:
            panel_x0 = float(model.geom_pos[cradle_gid, 0])
            panel_y0 = float(model.geom_pos[cradle_gid, 1])
        else:
            panel_x0 = float(PANEL_STAGE_XY[0]) + dx_app
            panel_y0 = float(PANEL_STAGE_XY[1]) + dy_app
        if self.use_initial_pose_feedback:
            p_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PANEL_BODY_NAME)
            if p_bid >= 0:
                panel_x0 = float(d_init.body(p_bid).xpos[0])
                panel_y0 = float(d_init.body(p_bid).xpos[1])
        self._panel_t0 = np.array([panel_x0, panel_y0, wb_z], dtype=np.float64)
        self._lh_t0 = self._panel_t0 + np.array([-PANEL_HANDLE_X_M, 0.0, PANEL_HANDLE_Z_M])
        self._rh_t0 = self._panel_t0 + np.array([+PANEL_HANDLE_X_M, 0.0, PANEL_HANDLE_Z_M])
        self._bore_t0 = self._panel_t0 + np.array([0.0, 0.0, PANEL_BORE_FLOOR_Z_LOCAL_M + 0.004])
        self._slot_t0 = d_init.site(JIG_SLOT_SITE).xpos.copy()
        pin_xy = PIN_STAGE_XY if self.include_pin_stage else PIN_PARK_XY
        self._pin_t0 = np.array(
            [float(pin_xy[0]) + dx_app, float(pin_xy[1]) + dy_app, wb_z],
            dtype=np.float64,
        )
        self._pin_grip_t0 = d_init.site(PIN_GRIP_SITE).xpos.copy()
        self._pin_top_t0 = d_init.site(PIN_TOP_SITE).xpos.copy()

        # Gravity- & workflow-calibrated t=0 frozen carry offset & handle window height
        # (strictly zero perturbation/mass/moving-object oracle).
        if self.enable_walk_approach:
            sh_x_off, sh_y_off = (+0.010, -0.075)
            self._handle_dz_m = 0.0
        elif self.gravity_g < 0.25:
            sh_x_off, sh_y_off = (
                (-0.0875, -0.014)
                if self.teacher_profile == "lunar_v4_pocket"
                else (-0.0525, -0.014)
            )
            self._handle_dz_m = 0.0
        elif self.gravity_g < 0.60:
            sh_x_off, sh_y_off = (-0.080, -0.038)
            self._handle_dz_m = 0.0
        elif self.include_pin_stage:
            sh_x_off, sh_y_off = (-0.058, -0.002)
            self._handle_dz_m = -0.012
        else:
            sh_x_off, sh_y_off = (-0.054, -0.011)
            self._handle_dz_m = -0.012
        self._lh_t0 = self._lh_t0 + np.array([0.0, 0.0, self._handle_dz_m], dtype=np.float64)
        self._rh_t0 = self._rh_t0 + np.array([0.0, 0.0, self._handle_dz_m], dtype=np.float64)
        self._shift_xy = (
            float(self._slot_t0[0] - self._panel_t0[0]) + sh_x_off,
            float(self._slot_t0[1] - self._panel_t0[1]) + sh_y_off,
        )
        cadence_bm = (
            min(1.75, 1.0 / math.sqrt(max(0.25, self.gravity_g)))
            if self._use_grav_scale
            else 1.0
        )
        cadence_pin = 1.35 if self._use_grav_scale else 1.0
        self._pin_phase_steps = {
            k: int(round(v * cadence_pin))
            for k, v in DEFAULT_STAGE2_PIN_PHASE_STEPS.items()
        }
        if self._use_grav_scale:
            self._pin_phase_steps["hold"] = 25
        if stage2_phase_steps:
            self._pin_phase_steps.update({str(k): int(v) for k, v in stage2_phase_steps.items()})

        self._bm_phase_steps = {
            k: int(round(v * cadence_bm))
            for k, v in DEFAULT_STAGE1_PHASE_STEPS.items()
        }
        self._bm_phase_steps["settle"] = max(self._bm_phase_steps.get("settle", 90), 140)
        if (
            self.teacher_profile in ("lunar_v3", "lunar_v4_pocket")
            and not self.include_pin_stage
            and self.gravity_g < 0.25
        ):
            # Reallocate 120 idle settle steps to approach (preserving exact 1843-step
            # Moon horizon) so 0.165 g pelvis recoil damps out before pre_grasp entry.
            self._bm_phase_steps["approach"] += 120
            self._bm_phase_steps["settle"] -= 120
            if self.teacher_profile == "lunar_v4_pocket":
                self._bm_phase_steps["shift"] += 100
                self._bm_phase_steps["lower"] += 60
        if self.include_pin_stage:
            self._bm_phase_steps["approach"] = 170
            self._bm_phase_steps["pre_grasp"] = 95
            self._bm_phase_steps["shift"] = 195
        if stage1_phase_steps:
            self._bm_phase_steps.update({str(k): int(v) for k, v in stage1_phase_steps.items()})

        self.walk_ctrl: bsq.UnweldedBipedalStepController | None = None
        self.walk_steps: int = 0
        if self.enable_walk_approach:
            self.walk_ctrl = bsq.UnweldedBipedalStepController(
                model,
                self.topology,
                data_ref=d_init,
                num_steps=4,
                stride_scale=0.75,
                recover_steps=160,
                heading_frame=True,
                preserve_stance_width=True,
                target_stance_width_m=0.155,
                target_yaw_deg=0.0,
                goal_xy_m=WALK_APPROACH_GOAL_XY,
                gravity_scale_gains=self._use_grav_scale,
                friction_coeff=self._cov_mu,
            )
            self.walk_steps = int(self.walk_ctrl.total_steps)

        self.pin_total_steps = (
            sum(int(self._pin_phase_steps[p]) for p in wqp.PICK_PLACE_PHASE_NAMES)
            if self.include_pin_stage
            else 0
        )
        self.bm_total_steps = sum(
            int(self._bm_phase_steps[p]) for p in bq.BIMANUAL_TOTE_PHASE_NAMES
        )
        self.s1_total_steps = self.pin_total_steps if self.include_pin_stage else self.bm_total_steps
        self.s2_total_steps = self.bm_total_steps if self.include_pin_stage else 0
        self.total_steps = self.walk_steps + self.pin_total_steps + self.bm_total_steps

        self.pin_stage: umq.UnweldedPickPlaceStepper | None = None
        self.bm_stage: _UnweldedPanelBimanualStepper | None = None
        if not self.enable_walk_approach:
            if self.include_pin_stage:
                self.pin_stage = self._create_pin_stage(model, d_init)
            self.bm_stage = self._create_bm_stage(model, d_init, arrival_data=None)
            if self.pin_stage is not None:
                # Share single continuous standing balance controller across Stage 1 -> Stage 2.
                self.bm_stage.stand_balance = self.pin_stage.stand_balance

        # Aliases for RL distiller _sync_teacher_aprev compatibility.
        self.stage1 = self.pin_stage if self.include_pin_stage else self.bm_stage
        self.stage2 = self.bm_stage if self.include_pin_stage else None

        self._step_k: int = 0
        self._bm_entered: bool = (not self.enable_walk_approach) and (not self.include_pin_stage)
        self._arrival_yaw_rad: float = 0.0
        self._bm_init_approach_seg: tuple[np.ndarray, np.ndarray, bool] | None = (
            (
                self.bm_stage.phase_segments["approach"][0].copy(),
                self.bm_stage.phase_segments["approach"][1].copy(),
                bool(self.bm_stage.phase_segments["approach"][2]),
            )
            if self.bm_stage is not None
            else None
        )
        self._bm_init_approach_via: np.ndarray | None = (
            self.bm_stage.q_approach_via.copy()
            if (self.bm_stage is not None and self.bm_stage.q_approach_via is not None)
            else None
        )
        self.last_info: dict[str, Any] = {}

    def _create_pin_stage(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> umq.UnweldedPickPlaceStepper:
        place_pin = np.array(
            [
                float(self._panel_t0[0]) - 0.008,
                float(self._panel_t0[1]) - 0.004,
                float(self._panel_t0[2]) + PANEL_BORE_FLOOR_Z_LOCAL_M + 0.024,
            ],
            dtype=np.float64,
        )
        return umq.UnweldedPickPlaceStepper.for_vial_to_tote(
            model,
            self.topology,
            data,
            initial_vial=self._pin_t0.copy(),
            place_object=place_pin,
            q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
            lift_height_m=wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M,
            phase_steps=self._pin_phase_steps,
            tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
            reactive_grasp=True,
            perturbation_hardened=False,
            com_y_offset_m=0.044,
            gravity_scale_gains=self._use_grav_scale,
            friction_coeff=self._cov_mu,
        )

    def _create_bm_stage(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        arrival_data: mujoco.MjData | None,
        arrival_yaw_rad: float = 0.0,
    ) -> _UnweldedPanelBimanualStepper:
        com_y_s1 = float(umq.DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M)
        servo_off = (-0.046, -0.011)
        servo_dx_bounds = (-0.225, -0.145)
        servo_dy_bounds = (-0.060, 0.060)
        lower_gain = 0.55
        lower_frac = 0.60
        lower_clip = 0.032
        cont_lift = False
        lower_freeze_frac = 0.58
        arm_gain_scale: float | None = None
        rel_dx_out = 0.115
        rel_dz_up = 0.010
        settle_hi_clr = False
        lower_z_off = 0.012
        lower_freeze_load_scale = 1.0
        hand_gain_scale = 1.0
        use_z_lower_servo = False
        servo_xy_alpha = 0.10
        lunar_com_y = 0.0
        if self.teacher_profile == "offworld_v2" and not self.include_pin_stage:
            if 0.25 <= self.gravity_g < 0.60:
                servo_off = (-0.047, -0.012)
                servo_dx_bounds = (-0.235, -0.130)
                servo_dy_bounds = (-0.065, 0.065)
                lower_gain = 0.55
                lower_frac = 0.82
                lower_clip = 0.036
                lower_freeze_frac = 0.82
                arm_gain_scale = 1.0
                rel_dx_out = 0.135
                rel_dz_up = 0.075
                settle_hi_clr = True
            elif self.gravity_g < 0.25:
                cont_lift = True
        elif self.teacher_profile in ("lunar_v3", "lunar_v4_pocket") and not self.include_pin_stage:
            if self.gravity_g < 0.25:
                # Moon 0.165 g precision profile (C3_mars100_z1 / lunar_v4_pocket): calm-pelvis
                # approach+120, gravity-scaled lower_freeze threshold, 3D Z-lower servoing to
                # eliminate mid-air release drops, and high-clear settle.
                is_v4 = self.teacher_profile == "lunar_v4_pocket"
                servo_off = (-0.080, -0.012) if is_v4 else (-0.047, -0.012)
                servo_dx_bounds = (-0.480, 0.040) if is_v4 else (-0.235, 0.040)
                servo_dy_bounds = (-0.075, 0.075) if is_v4 else (-0.035, 0.035)
                lower_gain = 1.15 if is_v4 else 0.90
                lower_frac = 0.92 if is_v4 else 0.88
                lower_clip = 0.080 if is_v4 else 0.060
                lower_freeze_frac = 0.94 if is_v4 else 0.88
                lower_freeze_load_scale = 0.165
                lower_z_off = -0.002 if is_v4 else 0.012
                arm_gain_scale = 1.0
                hand_gain_scale = 0.85
                rel_dx_out = 0.145
                rel_dz_up = 0.000 if is_v4 else 0.085
                settle_hi_clr = True
                use_z_lower_servo = True
                servo_xy_alpha = 0.15
                lunar_com_y = 0.015
        stepper = _UnweldedPanelBimanualStepper(
            model,
            self.topology,
            left_handle_pos=self._lh_t0,
            right_handle_pos=self._rh_t0,
            shift_xy_m=self._shift_xy,
            lift_height_m=0.145,
            lower_z_offset_m=lower_z_off,
            arrival_data=arrival_data,
            arrival_yaw_rad=arrival_yaw_rad,
            phase_steps=self._bm_phase_steps,
            tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
            com_y_offset_m=com_y_s1,
            gravity_scale_gains=True,
            friction_coeff=self._cov_mu,
            use_pose_servoing=self.use_initial_pose_feedback,
            servo_xy_offset=servo_off,
            servo_dx_bounds=servo_dx_bounds,
            servo_dy_bounds=servo_dy_bounds,
            lower_servo_gain=lower_gain,
            lower_servo_frac=lower_frac,
            lower_servo_clip=lower_clip,
            continuous_lift=cont_lift,
            lower_freeze_start_frac=lower_freeze_frac,
            arm_gain_scale=arm_gain_scale,
            release_dx_out_m=rel_dx_out,
            release_dz_up_m=rel_dz_up,
            settle_high_clear=settle_hi_clr,
            lower_freeze_load_scale=lower_freeze_load_scale,
            hand_gain_scale=hand_gain_scale,
            use_z_lower_servo=use_z_lower_servo,
            servo_xy_alpha=servo_xy_alpha,
        )
        if self.gravity_g < 0.25:
            stepper._fixed_com_y_m = lunar_com_y
        return stepper

    def reset(
        self,
        tonic: float = 0.05,
        start_time_s: float = 0.0,
        data: mujoco.MjData | None = None,
    ) -> None:
        if self.walk_ctrl is not None:
            self.walk_ctrl.reset(tonic=tonic, data=data)
            self.pin_stage = None
            self.bm_stage = None
            self.stage1 = None
            self.stage2 = None
            self._bm_entered = False
        else:
            if self.pin_stage is not None:
                self.pin_stage.reset_state(start_time=float(start_time_s))
            if self.bm_stage is not None:
                if self._bm_init_approach_seg is not None:
                    self.bm_stage.phase_segments["approach"] = (
                        self._bm_init_approach_seg[0].copy(),
                        self._bm_init_approach_seg[1].copy(),
                        bool(self._bm_init_approach_seg[2]),
                    )
                if self._bm_init_approach_via is not None:
                    self.bm_stage.q_approach_via = self._bm_init_approach_via.copy()
                if self.pin_stage is None:
                    self.bm_stage.reset_state(start_time=float(start_time_s))
                else:
                    self.bm_stage.controller.reset(float(tonic))
                    self.bm_stage._init_tactile_centering_state()
            self._bm_entered = not self.include_pin_stage
        self._step_k = 0
        self._arrival_yaw_rad = 0.0
        self.last_info = {}

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self.walk_ctrl is not None and self._step_k < self.walk_steps:
            self.walk_ctrl.resync_from_data(model, data)
        if self.pin_stage is not None:
            self.pin_stage.resync_from_data(model, data)
        if self.bm_stage is not None:
            self.bm_stage.resync_from_data(model, data)

    def capture_state(self) -> dict[str, Any]:
        """Snapshot full internal controller state for exact SimHistory scrub/resume parity."""
        st: dict[str, Any] = {
            "step_k": int(self._step_k),
            "bm_entered": bool(self._bm_entered),
            "arrival_yaw_rad": float(self._arrival_yaw_rad),
            "last_info": dict(self.last_info),
        }
        if self.pin_stage is not None:
            p = self.pin_stage
            st["pin"] = {
                "bal_a_prev": p.stand_balance._a_prev.copy(),
                "bal_start": float(p.stand_balance._start_time),
                "bal_com_y": float(p.stand_balance.COM_Y_OFFSET_M),
                "bal_kd": p.stand_balance.kd.copy(),
                "ap": p.ap.copy(),
                "iti": p.iti.copy(),
                "ijnt": p.ijnt.copy(),
                "ipos": p.ipos.copy(),
                "iori": p.iori.copy(),
                "kd_null": p.kd_null.copy(),
                "calm_kp_p": float(p._calm_kp_p),
                "calm_kd_p": float(p._calm_kd_p),
                "pre_keep": (
                    None
                    if p._pre_keep is None
                    else (p._pre_keep[0].copy(), p._pre_keep[1].copy())
                ),
                "w_h_act": None if p._w_h_act is None else p._w_h_act.copy(),
                "q_h_act": None if p._q_h_act is None else p._q_h_act.copy(),
                "q_ti_seated": None if p._q_ti_seated is None else p._q_ti_seated.copy(),
                "seated_gap_m": p._seated_gap_m,
                "ix_contact_steps": int(p._ix_contact_steps),
                "th_ramp_step": int(p._th_ramp_step),
                "epl_boost": float(p._epl_boost),
                "sq_th_boost": float(p._sq_th_boost),
                "sq_ix_boost": float(p._sq_ix_boost),
                "last_balance_info": dict(p.last_balance_info),
                "last_tactile": p.last_tactile_feedback,
                "last_reactive": dict(p.last_reactive_telemetry),
            }
        if self.bm_stage is not None:
            b = self.bm_stage
            appr = b.phase_segments["approach"]
            st["bm"] = {
                "int_err": b.controller._int_err.copy(),
                "a_prev": b.controller._a_prev.copy(),
                "bal_a_prev": b.stand_balance._a_prev.copy(),
                "bal_start": float(b.stand_balance._start_time),
                "bal_com_y": float(b.stand_balance.COM_Y_OFFSET_M),
                "bal_kd": b.stand_balance.kd.copy(),
                "live_pel": b._live_pel_qpos.copy(),
                "appr_seg": (appr[0].copy(), appr[1].copy(), bool(appr[2])),
                "appr_via": None if b.q_approach_via is None else b.q_approach_via.copy(),
                "xc": float(getattr(b, "_xc", 0.0)),
                "yc": float(getattr(b, "_yc", 0.0)),
                "dw_r": float(getattr(b, "_dw_r", 0.0)),
                "dw_l": float(getattr(b, "_dw_l", 0.0)),
                "dz_sag": float(getattr(b, "_dz_sag", 0.0)),
                "dz_diff": float(getattr(b, "_dz_diff", 0.0)),
                "load_filt": float(getattr(b, "_load_filt", 0.0)),
                "peak_load_hold": float(getattr(b, "_peak_load_hold", 0.0)),
                "lower_freeze_alpha": getattr(b, "_lower_freeze_alpha", None),
                "both_seated": bool(getattr(b, "_both_seated", False)),
                "q_rel_start": (
                    None
                    if getattr(b, "_q_rel_start", None) is None
                    else b._q_rel_start.copy()
                ),
                "q_last_cmd": (
                    None
                    if getattr(b, "_q_last_cmd", None) is None
                    else b._q_last_cmd.copy()
                ),
                "nr_f": float(getattr(b, "_nr_f", 0.0)),
                "nl_f": float(getattr(b, "_nl_f", 0.0)),
                "fx_f": float(getattr(b, "_fx_f", 0.0)),
                "fy_f": float(getattr(b, "_fy_f", 0.0)),
                "seated_steps": int(getattr(b, "_seated_steps", 0)),
                "lower_freeze_step": getattr(b, "_lower_freeze_step", None),
                "dz_sag_freeze": getattr(b, "_dz_sag_freeze", None),
                "q_split": (
                    None
                    if getattr(b, "_q_grsp_split_start", None) is None
                    else b._q_grsp_split_start.copy()
                ),
                "last_tactile_centering": dict(getattr(b, "last_tactile_centering", {}) or {}),
                "last_balance_info": dict(b.last_balance_info),
            }
        return st

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore full internal controller state from a ``capture_state()`` snapshot."""
        self._step_k = int(state["step_k"])
        self._bm_entered = bool(state["bm_entered"])
        self._arrival_yaw_rad = float(state["arrival_yaw_rad"])
        self.last_info = dict(state["last_info"])
        if "pin" in state and self.pin_stage is not None:
            p = self.pin_stage
            ps = state["pin"]
            p.stand_balance._a_prev[:] = ps["bal_a_prev"]
            p.stand_balance._start_time = float(ps["bal_start"])
            p.stand_balance.COM_Y_OFFSET_M = float(ps["bal_com_y"])
            p.stand_balance.kd[:] = ps["bal_kd"]
            p.ap[:] = ps["ap"]
            p.iti[:] = ps["iti"]
            p.ijnt[:] = ps["ijnt"]
            p.ipos[:] = ps["ipos"]
            p.iori[:] = ps["iori"]
            p.kd_null[:] = ps["kd_null"]
            p._calm_kp_p = float(ps["calm_kp_p"])
            p._calm_kd_p = float(ps["calm_kd_p"])
            pk = ps["pre_keep"]
            p._pre_keep = None if pk is None else (pk[0].copy(), pk[1].copy())
            p._w_h_act = None if ps["w_h_act"] is None else ps["w_h_act"].copy()
            p._q_h_act = None if ps["q_h_act"] is None else ps["q_h_act"].copy()
            p._q_ti_seated = None if ps["q_ti_seated"] is None else ps["q_ti_seated"].copy()
            p._seated_gap_m = ps["seated_gap_m"]
            p._ix_contact_steps = int(ps["ix_contact_steps"])
            p._th_ramp_step = int(ps["th_ramp_step"])
            p._epl_boost = float(ps["epl_boost"])
            p._sq_th_boost = float(ps["sq_th_boost"])
            p._sq_ix_boost = float(ps["sq_ix_boost"])
            p.last_balance_info = dict(ps["last_balance_info"])
            p.last_tactile_feedback = ps["last_tactile"]
            p.last_reactive_telemetry = dict(ps["last_reactive"])
        if "bm" in state and self.bm_stage is not None:
            b = self.bm_stage
            bs = state["bm"]
            b.controller._int_err[:] = bs["int_err"]
            b.controller._a_prev[:] = bs["a_prev"]
            b.stand_balance._a_prev[:] = bs["bal_a_prev"]
            b.stand_balance._start_time = float(bs["bal_start"])
            b.stand_balance.COM_Y_OFFSET_M = float(bs["bal_com_y"])
            b.stand_balance.kd[:] = bs["bal_kd"]
            b._live_pel_qpos[:] = bs["live_pel"]
            aseg = bs["appr_seg"]
            b.phase_segments["approach"] = (aseg[0].copy(), aseg[1].copy(), bool(aseg[2]))
            b.q_approach_via = None if bs["appr_via"] is None else bs["appr_via"].copy()
            b._xc = float(bs["xc"])
            b._yc = float(bs["yc"])
            b._dw_r = float(bs["dw_r"])
            b._dw_l = float(bs["dw_l"])
            b._dz_sag = float(bs["dz_sag"])
            b._dz_diff = float(bs["dz_diff"])
            b._load_filt = float(bs["load_filt"])
            b._peak_load_hold = float(bs["peak_load_hold"])
            b._lower_freeze_alpha = bs["lower_freeze_alpha"]
            b._both_seated = bool(bs["both_seated"])
            b._q_rel_start = None if bs["q_rel_start"] is None else bs["q_rel_start"].copy()
            b._q_last_cmd = None if bs["q_last_cmd"] is None else bs["q_last_cmd"].copy()
            b._nr_f = float(bs["nr_f"])
            b._nl_f = float(bs["nl_f"])
            b._fx_f = float(bs["fx_f"])
            b._fy_f = float(bs["fy_f"])
            b._seated_steps = int(bs["seated_steps"])
            b._lower_freeze_step = bs["lower_freeze_step"]
            b._dz_sag_freeze = bs["dz_sag_freeze"]
            b._q_grsp_split_start = None if bs["q_split"] is None else bs["q_split"].copy()
            b.last_tactile_centering = dict(bs["last_tactile_centering"])
            b.last_balance_info = dict(bs["last_balance_info"])

    def _pin_phase_at(self, pin_step: int) -> tuple[str, int, int]:
        rem = max(0, int(pin_step))
        for pname in wqp.PICK_PLACE_PHASE_NAMES:
            n_st = int(self._pin_phase_steps[pname])
            if rem < n_st:
                return pname, rem, n_st
            rem -= n_st
        last_p = wqp.PICK_PLACE_PHASE_NAMES[-1]
        n_last = int(self._pin_phase_steps[last_p])
        return last_p, n_last - 1, n_last

    def _bm_phase_at(self, bm_step: int) -> tuple[str, int, int]:
        rem = max(0, int(bm_step))
        for pname in bq.BIMANUAL_TOTE_PHASE_NAMES:
            n_st = int(self._bm_phase_steps[pname])
            if rem < n_st:
                return pname, rem, n_st
            rem -= n_st
        last_p = bq.BIMANUAL_TOTE_PHASE_NAMES[-1]
        n_last = int(self._bm_phase_steps[last_p])
        return last_p, n_last - 1, n_last

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        ctrl_step: int | None = None,
        dt_ctrl: float = 0.01,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        k = self._step_k if ctrl_step is None else int(ctrl_step)
        self._step_k = k + 1

        # Stage 0: optional 4-step floating-base bipedal approach walk.
        if self.walk_ctrl is not None and k < self.walk_steps:
            ctrl, winfo = self.walk_ctrl.step_at(model, data, k, dt_ctrl)
            info = {
                "stage": "approach_walk",
                "phase": f"walk_{winfo.get('step_phase', 'step')}",
                "pelvis_tilt_deg": float(winfo.get("pelvis_tilt_deg", 0.0)),
                "com_z_m": float(winfo.get("com_z_m", 0.0)),
            }
            self.last_info = info
            return ctrl, info

        k_post_walk = k - self.walk_steps

        # Stage 1 (when include_pin_stage=True): tactile metal alignment pin into panel bore.
        if self.include_pin_stage and k_post_walk < self.pin_total_steps:
            assert self.pin_stage is not None
            pname, lstep, nst = self._pin_phase_at(k_post_walk)
            ctrl, _ = self.pin_stage.step_phase(model, data, pname, lstep, nst, dt_ctrl)
            binfo = self.pin_stage.last_balance_info
            info = {
                "stage": "metal_pin_lock",
                "phase": f"pin_{pname}",
                "pelvis_tilt_deg": float(binfo.get("pelvis_tilt_deg", 0.0)),
                "com_z_m": float(binfo.get("com_z_m", 0.0)),
            }
            self.last_info = info
            return ctrl, info

        # Transition into Stage 2 (bimanual panel assembly) with ZERO simulation reset.
        if not self._bm_entered:
            self._bm_entered = True
            if self.enable_walk_approach:
                self._arrival_yaw_rad = float(
                    sbq.compute_pelvis_yaw_rad(
                        data, self.walk_ctrl.pelvis_id, self.walk_ctrl._r_pelvis_init
                    )
                    if self.walk_ctrl is not None
                    else 0.0
                )
                self.bm_stage = self._create_bm_stage(
                    model,
                    data,
                    arrival_data=data,
                    arrival_yaw_rad=self._arrival_yaw_rad,
                )
                self.stage1 = self.bm_stage
                self.bm_stage.stand_balance._a_prev = np.clip(
                    data.ctrl[: wqp.ANTHRO_NU].copy(), 0.0, 1.0
                )
                self.bm_stage.controller._a_prev = np.clip(
                    data.ctrl[: wqp.ANTHRO_NU].copy(), 0.0, 1.0
                )
            elif self.include_pin_stage:
                assert self.bm_stage is not None
                self.bm_stage.controller.reset(0.05)
                self.bm_stage.controller._a_prev[: wqp.ANTHRO_NU] = np.clip(
                    data.act[: wqp.ANTHRO_NU].copy(), 0.0, 1.0
                )
                self.bm_stage._init_tactile_centering_state()
                q_h = self.topology.apply_couplings(
                    data.qpos[: wqp.ANTHRO_NQ].copy(), clamp_limits=True
                )
                _, q_appr_open, _ = self.bm_stage.phase_segments["approach"]
                self.bm_stage.phase_segments["approach"] = (q_h, q_appr_open, True)
                self.bm_stage.q_approach_via = wqp.build_lifted_transit_waypoint(
                    self.topology, q_h, q_appr_open
                )

        assert self.bm_stage is not None
        bm_k = k_post_walk - self.pin_total_steps
        pname, lstep, nst = self._bm_phase_at(bm_k)
        ctrl, _ = self.bm_stage.step_phase(model, data, pname, lstep, nst, dt_ctrl)
        binfo = self.bm_stage.last_balance_info
        info = {
            "stage": "panel_assembly",
            "phase": f"s2_{pname}",
            "pelvis_tilt_deg": float(binfo.get("pelvis_tilt_deg", 0.0)),
            "com_z_m": float(binfo.get("com_z_m", 0.0)),
        }
        self.last_info = info
        return ctrl, info


def run_modular_assembly_trial(
    trial: ModularAssemblyTrialSpec,
    *,
    frame_skip: int = 5,
    capture_frames: list[dict[str, Any]] | None = None,
    capture_times_s: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Run one floating-base Milestone 23 Track A modular plastic assembly trial."""
    spec, scene_meta = build_modular_assembly_scene_spec(
        gravity_g=trial.gravity_g,
        covering=trial.covering,
        panel_mass_kg=trial.panel_mass_kg,
        panel_dx_m=trial.panel_dx_m,
        panel_dy_m=trial.panel_dy_m,
        enable_walk_approach=trial.enable_walk_approach,
        slot_obstructed=trial.slot_obstructed,
        include_pin_stage=trial.include_pin_stage,
        scene_layout=trial.scene_layout,
    )
    model = spec.compile()
    cov_meta = ecs.apply_non_bio_covering_and_gravity(
        model,
        covering=trial.covering,
        gravity_g=trial.gravity_g,
    )

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.36 if trial.enable_walk_approach else 0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering=trial.covering,
        gravity_g=trial.gravity_g,
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.reset()

    topology = wqp.build_coupling_topology()
    ctrl_obj: UnweldedModularAssemblyController | None = None
    if trial.mode in ("qp_assembly", "qp_walk_and_assemble"):
        ctrl_obj = UnweldedModularAssemblyController(
            model,
            topology,
            data_ref=data,
            covering=trial.covering,
            gravity_g=trial.gravity_g,
            include_pin_stage=trial.include_pin_stage,
            enable_walk_approach=trial.enable_walk_approach,
            use_initial_pose_feedback=trial.use_initial_pose_feedback,
            teacher_profile=trial.teacher_profile,
        )
        ctrl_obj.reset(0.05, 0.0, data=data)

    dt_sub = float(model.opt.timestep)
    dt_ctrl = dt_sub * int(frame_skip)
    if trial.duration_s is not None:
        total_ctrl_steps = max(1, int(round(float(trial.duration_s) / dt_ctrl)))
    elif ctrl_obj is not None:
        total_ctrl_steps = int(ctrl_obj.total_steps) + 40
    else:
        total_ctrl_steps = 300

    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    panel_bid = int(model.body(PANEL_BODY_NAME).id)
    pin_bid = int(model.body(PIN_BODY_NAME).id)
    slot_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, JIG_SLOT_SITE))
    bore_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PANEL_PIN_BORE_SITE))

    slot_target_xy = data.site_xpos[slot_sid][:2].copy()
    panel_z0 = float(data.body(panel_bid).xpos[2])
    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z

    push_vec = np.asarray(trial.push_force_n, dtype=np.float64)
    has_push = bool(float(wqp._det_norm(push_vec)) > 1e-6 and float(trial.push_duration_s) > 0.0)
    push_t0 = float(trial.push_start_s)
    push_t1 = push_t0 + float(trial.push_duration_s)

    max_panel_lift_mm = 0.0
    panel_floor_drop = False
    pin_floor_drop = False
    min_pelvis_z = float(data.body(pelvis_id).xpos[2])
    max_pelvis_tilt = 0.0
    nan_free = True
    pending_caps = sorted(float(t) for t in capture_times_s)
    cap_idx = 0

    for k in range(total_ctrl_steps):
        if ctrl_obj is not None:
            u, info = ctrl_obj.compute_ctrl(model, data, ctrl_step=k, dt_ctrl=dt_ctrl)
            phase_label = str(info.get("phase", ""))
        else:
            u = np.full(wqp.ANTHRO_NU, 0.05, dtype=np.float64)
            phase_label = "tonic_limp"

        data.ctrl[: wqp.ANTHRO_NU] = u
        for _ in range(int(frame_skip)):
            t_now = float(data.time)
            if has_push and push_t0 <= t_now < push_t1:
                data.xfrc_applied[torso_id, :3] = push_vec
            else:
                data.xfrc_applied[torso_id, :3] = 0.0
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)

            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                nan_free = False
                break

            pz = float(data.body(pelvis_id).xpos[2])
            if pz < min_pelvis_z:
                min_pelvis_z = pz
            tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
            if tilt > max_pelvis_tilt:
                max_pelvis_tilt = tilt

            p_pos = data.body(panel_bid).xpos
            lift_mm = (float(p_pos[2]) - panel_z0) * 1000.0
            if lift_mm > max_panel_lift_mm:
                max_panel_lift_mm = lift_mm
            if float(p_pos[2]) < wb_z - 0.12:
                panel_floor_drop = True

            pin_pos = data.body(pin_bid).xpos
            if float(pin_pos[2]) < wb_z - 0.12:
                pin_floor_drop = True

        if not nan_free:
            break

        if capture_frames is not None and cap_idx < len(pending_caps):
            if float(data.time) >= pending_caps[cap_idx] - 0.5 * dt_ctrl:
                capture_frames.append(
                    {
                        "time_s": round(float(data.time), 3),
                        "phase": phase_label,
                        "qpos": data.qpos.copy(),
                    }
                )
                cap_idx += 1

    rig_summary = monitor.summary()
    panel_end = data.body(panel_bid).xpos.copy()
    panel_xmat = data.body(panel_bid).xmat.reshape(3, 3)
    panel_upright_cos = float(panel_xmat[2, 2])
    panel_xy_err_mm = (
        math.hypot(
            float(panel_end[0] - slot_target_xy[0]),
            float(panel_end[1] - slot_target_xy[1]),
        )
        * 1000.0
    )
    panel_z_err_mm = abs(float(panel_end[2]) - wb_z) * 1000.0

    bore_end = data.site_xpos[bore_sid].copy()
    pin_end = data.body(pin_bid).xpos.copy()
    pin_xmat = data.body(pin_bid).xmat.reshape(3, 3)
    pin_upright_cos = float(pin_xmat[2, 2])
    pin_bore_xy_err_mm = (
        math.hypot(float(pin_end[0] - bore_end[0]), float(pin_end[1] - bore_end[1])) * 1000.0
    )
    pin_seated_in_bore = bool(
        pin_bore_xy_err_mm <= 18.0
        and abs(float(pin_end[2]) - (float(panel_end[2]) + PANEL_BORE_FLOOR_Z_LOCAL_M)) <= 0.025
        and pin_upright_cos >= 0.94
        and not pin_floor_drop
    )

    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id) if nan_free else 999.0
    peak_tether_n = float(rig_summary["tether_peak_tension_n"])
    non_rubber_contacts = int(rig_summary["non_rubber_floor_contacts"])

    failures: list[str] = []
    if not nan_free:
        failures.append("nonfinite_state")
    if panel_floor_drop:
        failures.append("panel_dropped_to_floor")
    if max_panel_lift_mm < 50.0:
        failures.append("panel_insufficient_lift")
    if panel_xy_err_mm > 8.0:
        failures.append("panel_slot_xy_error_above_8mm")
    if panel_z_err_mm > 15.0:
        failures.append("panel_slot_z_not_seated")
    if panel_upright_cos < 0.97:
        failures.append("panel_not_upright")
    if trial.include_pin_stage and not pin_seated_in_bore:
        failures.append("metal_pin_not_seated_in_bore")
    if min_pelvis_z < 0.78:
        failures.append("robot_pelvis_collapse")
    if end_tilt > 8.5:
        failures.append("robot_end_tilt_above_limit")
    if peak_tether_n > 1.0:
        failures.append("tether_engaged_during_nominal_assembly")
    if trial.covering == "elastomer_rubber" and non_rubber_contacts > 0:
        failures.append("non_rubber_floor_contact")

    passed = bool(not failures)
    tether_arrested = bool(
        rig_summary["tether_arrest_engaged"] and min_pelvis_z >= 0.60
    )
    expectation_met = (
        passed
        if trial.expect_pass
        else (
            not passed
            and (not trial.expect_tether_arrest or tether_arrested)
        )
    )

    return {
        "schema": MODULAR_ASSEMBLY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": WOOD_USED,
        "printable_materials": list(PRINTABLE_MATERIALS),
        "name": trial.name,
        "mode": trial.mode,
        "gravity_g": float(trial.gravity_g),
        "covering": str(trial.covering),
        "panel_mass_kg": round(float(trial.panel_mass_kg), 4),
        "include_pin_stage": bool(trial.include_pin_stage),
        "enable_walk_approach": bool(trial.enable_walk_approach),
        "slot_obstructed": bool(trial.slot_obstructed),
        "expect_pass": bool(trial.expect_pass),
        "passed": passed,
        "expectation_met": bool(expectation_met),
        "failure_reasons": failures,
        "sim_time_s": round(float(data.time), 4),
        "nan_free": nan_free,
        "max_panel_lift_mm": round(max_panel_lift_mm, 3),
        "panel_xy_err_mm": round(panel_xy_err_mm, 3),
        "panel_z_err_mm": round(panel_z_err_mm, 3),
        "panel_upright_cos": round(panel_upright_cos, 5),
        "panel_floor_drop": bool(panel_floor_drop),
        "pin_bore_xy_err_mm": round(pin_bore_xy_err_mm, 3),
        "pin_upright_cos": round(pin_upright_cos, 5),
        "pin_seated_in_bore": bool(pin_seated_in_bore),
        "pin_floor_drop": bool(pin_floor_drop),
        "min_pelvis_z_m": round(min_pelvis_z, 5),
        "max_pelvis_tilt_deg": round(max_pelvis_tilt, 3),
        "end_pelvis_tilt_deg": round(end_tilt, 3),
        "peak_tether_tension_n": round(peak_tether_n, 3),
        "tether_arrested": tether_arrested,
        "non_rubber_floor_contacts": non_rubber_contacts,
        "covering_meta": {
            "sole_friction": cov_meta["sole_friction"],
            "hands_unobscured": cov_meta["hands_unobscured"],
        },
        "scene_meta": scene_meta,
    }


def run_modular_assembly_mjwarp_check(
    *,
    nworld: int = 2,
    steps: int = 20,
    nconmax: int = 256,
    njmax: int = 1200,
    gravity_g: float = 1.0,
) -> dict[str, Any]:
    """Verify multi-material modular assembly compiles and steps cleanly in mujoco_warp 4.1.0."""
    try:
        import mujoco_warp as mjw  # type: ignore[import-not-found]
        import warp as wp  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "available": False,
            "passed": False,
            "reason": f"mujoco_warp unavailable: {exc}",
        }

    spec, _ = build_modular_assembly_scene_spec(
        gravity_g=gravity_g,
        covering="elastomer_rubber",
    )
    mjm = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(mjm, covering="elastomer_rubber", gravity_g=gravity_g)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mjd.ctrl[: wqp.ANTHRO_NU] = 0.05
    mujoco.mj_forward(mjm, mjd)

    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device):
        m_w = mjw.put_model(mjm)
        d_w = mjw.put_data(mjm, mjd, nworld=int(nworld), nconmax=int(nconmax), njmax=int(njmax))
        max_nacon = 0
        max_nefc = 0
        nan_free = True
        for _ in range(int(steps)):
            mjw.step(m_w, d_w)
            nacon = int(np.max(d_w.nacon.numpy()))
            nefc = int(np.max(d_w.nefc.numpy()))
            if nacon > max_nacon:
                max_nacon = nacon
            if nefc > max_nefc:
                max_nefc = nefc
            if not np.all(np.isfinite(d_w.qpos.numpy())):
                nan_free = False
                break
        mjw.subtree_vel(m_w, d_w)
        if not np.all(np.isfinite(d_w.subtree_linvel.numpy())):
            nan_free = False

    overflow_bits = 0
    if max_nacon >= int(nconmax):
        overflow_bits |= 1
    if max_nefc >= int(njmax):
        overflow_bits |= 2

    passed = bool(nan_free and overflow_bits == 0)
    return {
        "available": True,
        "device": device,
        "nworld": int(nworld),
        "steps": int(steps),
        "nconmax": int(nconmax),
        "njmax": int(njmax),
        "max_nacon": int(max_nacon),
        "max_nefc": int(max_nefc),
        "overflow_bits": int(overflow_bits),
        "nan_free": bool(nan_free),
        "passed": passed,
    }


def default_modular_assembly_suite_trials() -> tuple[ModularAssemblyTrialSpec, ...]:
    """Canonical Milestone 23 Track A multi-gravity & printable-assembly suite."""
    return (
        ModularAssemblyTrialSpec(
            name="nominal_earth_panel_and_pin",
            gravity_g=1.0,
            covering="elastomer_rubber",
            panel_mass_kg=1.20,
            include_pin_stage=True,
        ),
        ModularAssemblyTrialSpec(
            name="heavy_polymer_panel_1p8kg",
            gravity_g=1.0,
            covering="elastomer_rubber",
            panel_mass_kg=1.80,
            include_pin_stage=False,
        ),
        ModularAssemblyTrialSpec(
            name="perturbed_xy_and_mid_carry_nudge",
            gravity_g=1.0,
            covering="elastomer_rubber",
            panel_mass_kg=1.20,
            panel_dx_m=0.004,
            panel_dy_m=-0.003,
            include_pin_stage=True,
            push_force_n=(30.0, 0.0, 0.0),
            push_start_s=16.50,
            push_duration_s=0.15,
        ),
        ModularAssemblyTrialSpec(
            name="mars_0p378g_printed_polymer",
            gravity_g=0.378,
            covering="printed_polymer",
            panel_mass_kg=1.20,
            include_pin_stage=False,
        ),
        ModularAssemblyTrialSpec(
            name="moon_0p165g_elastomer_rubber",
            gravity_g=0.165,
            covering="elastomer_rubber",
            panel_mass_kg=1.20,
            include_pin_stage=False,
        ),
        ModularAssemblyTrialSpec(
            name="walk_to_jig_zero_reset_assembly",
            gravity_g=1.0,
            covering="elastomer_rubber",
            panel_mass_kg=1.20,
            include_pin_stage=False,
            enable_walk_approach=True,
            mode="qp_walk_and_assemble",
        ),
        ModularAssemblyTrialSpec(
            name="fail_closed_tonic_limp_collapse",
            gravity_g=1.0,
            covering="elastomer_rubber",
            include_pin_stage=False,
            mode="tonic_limp",
            duration_s=1.80,
            expect_pass=False,
            expect_tether_arrest=True,
        ),
        ModularAssemblyTrialSpec(
            name="fail_closed_obstructed_slot_misaligned",
            gravity_g=1.0,
            covering="elastomer_rubber",
            include_pin_stage=False,
            slot_obstructed=True,
            expect_pass=False,
            expect_tether_arrest=False,
        ),
    )


def run_modular_assembly_suite(
    trials: tuple[ModularAssemblyTrialSpec, ...] | None = None,
    *,
    include_mjwarp_check: bool = True,
) -> dict[str, Any]:
    """Execute the full Milestone 23 Track A printable modular assembly verification suite."""
    trial_list = default_modular_assembly_suite_trials() if trials is None else trials
    results = [run_modular_assembly_trial(t) for t in trial_list]
    mjwarp_res = (
        run_modular_assembly_mjwarp_check()
        if include_mjwarp_check
        else {"available": False, "passed": True, "skipped": True}
    )
    mjwarp_ok = bool(mjwarp_res.get("passed", False)) or (not mjwarp_res.get("available", False))
    passed_count = sum(1 for r in results if r["expectation_met"])
    return {
        "schema": MODULAR_ASSEMBLY_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": WOOD_USED,
        "printable_materials": list(PRINTABLE_MATERIALS),
        "deferred_coverings": dict(DEFERRED_COVERINGS),
        "passed": bool(passed_count == len(results) and mjwarp_ok),
        "passed_trials": int(passed_count),
        "total_trials": int(len(results)),
        "mjwarp_capacity_gate": mjwarp_res,
        "trials": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Milestone 23 Track A printable modular assembly harness/suite."
    )
    parser.add_argument(
        "--mode",
        choices=("nominal", "walk", "suite", "mjwarp"),
        default="suite",
    )
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--covering", type=str, default="elastomer_rubber")
    parser.add_argument("--panel-mass-kg", type=float, default=PANEL_DEFAULT_MASS_KG)
    parser.add_argument("--no-pin", action="store_true")
    parser.add_argument("--skip-mjwarp", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "nominal":
        payload = run_modular_assembly_trial(
            ModularAssemblyTrialSpec(
                name="nominal_cli",
                gravity_g=args.gravity_g,
                covering=args.covering,
                panel_mass_kg=args.panel_mass_kg,
                include_pin_stage=not args.no_pin,
            )
        )
    elif args.mode == "walk":
        payload = run_modular_assembly_trial(
            ModularAssemblyTrialSpec(
                name="walk_to_jig_cli",
                gravity_g=args.gravity_g,
                covering=args.covering,
                panel_mass_kg=args.panel_mass_kg,
                include_pin_stage=False,
                enable_walk_approach=True,
                mode="qp_walk_and_assemble",
            )
        )
    elif args.mode == "mjwarp":
        payload = run_modular_assembly_mjwarp_check(gravity_g=args.gravity_g)
    else:
        payload = run_modular_assembly_suite(include_mjwarp_check=not args.skip_mjwarp)

    print(json.dumps(payload, indent=2))
    return 0 if payload.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
