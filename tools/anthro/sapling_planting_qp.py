#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle non-destructive sapling planting controller & suite (Milestone 23 Track B).

Composes Anthro-01 under ``pelvis_weld_stand=False`` with the shared
``SafetyHarnessRig`` (slack overhead fall-arrest tether + non-marking
``elastomer_rubber`` or selectable non-biological physical coverings), a
calibrated ``z = 0.800 m`` habitat greenhouse nursery bench, a recessed
``soil_planter_box`` lined with compliant damped soil pads, and a dynamic
``0.22 kg`` potted nursery sapling rootball plug (strictly non-destructive
stewardship: ZERO tree cutting, ZERO sawing, ZERO lumber).

Workflow (single unbroken zero-reset dynamic rollout, zero object welding,
zero ``qpos`` rewrites, zero moving-object pose oracle):
1. Stage 1 (Gentle Tactile Rootball Pick & Upright Seating): Zero-oracle
   5-finger tactile pickup of ``potted_sapling`` from the nursery staging pad
   (bounded rootball force so zero rootball crush), clear lift above the
   planter rim, transport over ``soil_planter_box``, upright seating into the
   compliant soil cavity (``cos(stem_tilt) >= 0.96``), and clean release.
2. Stage 2 (Controlled Knee-Flexion Crouch, Bilateral Soil Tamping & Upright
   Recovery): Continuous zero-reset handoff on ``UnweldedStandBalanceController``
   lowering pelvis COM smoothly via knee/ankle flexion, applying gentle
   bilateral soil-collar tamping around the seated rootball (real MuJoCo contact
   force logged on left & right pads and bounded against rootball crush),
   retracting clear, and recovering smoothly to upright bilateral standing with
   ``0.0 N`` tether load.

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
except ImportError:  # pragma: no cover - pure-stdlib import for layout registry
    mujoco = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if mujoco is not None and np is not None:
    from rl import reference_gait  # noqa: E402
    from tools.anthro import (  # noqa: E402
        compose_anthro_scene,
        env_covering_suite as ecs,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        unwelded_manipulation_qp as umq,
        workbench_reach_qp as wqp,
    )
else:  # pragma: no cover - pure-stdlib fallback bindings
    reference_gait = None  # type: ignore[assignment]
    compose_anthro_scene = None  # type: ignore[assignment]
    ecs = None  # type: ignore[assignment]
    shr = None  # type: ignore[assignment]
    sbq = None  # type: ignore[assignment]
    umq = None  # type: ignore[assignment]
    wqp = None  # type: ignore[assignment]

SAPLING_PLANTING_SCHEMA = "humanoid-robotics/unwelded-sapling-planting-trial/1"
SAPLING_PLANTING_SUITE_SCHEMA = "humanoid-robotics/unwelded-sapling-planting-suite/1"

WOOD_CUTTING_USED: bool = False
NON_DESTRUCTIVE_STEWARDSHIP: bool = True
DEFERRED_COVERINGS: dict[str, str] = (
    dict(ecs.DEFERRED_COVERINGS)
    if ecs is not None
    else {"bioprinted_skin": "deferred_pending_bioprinting_workbench"}
)

NURSERY_WORKBENCH_POS: tuple[float, float, float] = (
    compose_anthro_scene.DEFAULT_WORKBENCH_POS
    if compose_anthro_scene is not None
    else (-0.025, -0.52, 0.0)
)
SAPLING_STAGE_XY: tuple[float, float] = (0.175, -0.400)
PLANTER_BOX_XY: tuple[float, float] = (-0.080, -0.425)


@dataclass(frozen=True)
class SaplingSceneLayout:
    """Declared nursery scene layout (pickup tray, printable pot, planter guide)."""

    name: str
    stage_xy: tuple[float, float]
    pot: str
    planter_funnel: bool
    planting_well: bool = False
    neck_radius_m: float | None = None


SAPLING_TRAYS: dict[str, tuple[float, float]] = {
    "t0": (0.175, -0.400),
    "t1": (0.145, -0.400),
    "t2": (0.175, -0.345),
    "t3": (0.130, -0.460),
}
DEFAULT_SAPLING_SCENE_LAYOUT: str = "v1"
DEFAULT_SAPLING_TEACHER_PROFILE: str = "v1"
VALID_SAPLING_TEACHER_PROFILES: tuple[str, ...] = (
    "v1",
    "nursery_v2",
    "nursery_v2_mars",
    "nursery_v3_mars",
    "nursery_v4_mars",
)

PINCH_NECK_BASE_HEIGHT_M: float = 0.082
PINCH_NECK_GEOM_NAME: str = "sapling_pot_neck_col"
PLANTING_WELL_INNER_RADIUS_M: float = 0.0315
PLANTING_WELL_HEIGHT_M: float = 0.058
PLANTING_WELL_TAPER_DEG: float = 4.5
PLANTING_WELL_FLARE_DEG: float = 52.0
PLANTING_WELL_SEG_GEOMS: tuple[str, ...] = tuple(
    f"planter_well_seg_{i}" for i in range(8)
)
PLANTING_WELL_FLARE_GEOMS: tuple[str, ...] = tuple(
    f"planter_well_flare_{i}" for i in range(8)
)
PLANTING_WELL_GEOM_NAMES: tuple[str, ...] = (
    PLANTING_WELL_SEG_GEOMS + PLANTING_WELL_FLARE_GEOMS
)

M35_PINCH_NECK_RADII_MM: tuple[int, ...] = (22, 23, 24)


def _build_sapling_scene_layouts() -> dict[str, SaplingSceneLayout]:
    layouts: dict[str, SaplingSceneLayout] = {
        "v1": SaplingSceneLayout(
            name="v1",
            stage_xy=SAPLING_TRAYS["t0"],
            pot="cylinder",
            planter_funnel=False,
        )
    }
    for tray_key, tray_xy in SAPLING_TRAYS.items():
        for pot_kind in ("cylinder", "flanged"):
            for planter_kind, has_funnel in (("plain", False), ("funnel", True)):
                if tray_key == "t0" and pot_kind == "cylinder" and not has_funnel:
                    continue
                lname = f"ergo_{tray_key}_{pot_kind}_{planter_kind}"
                layouts[lname] = SaplingSceneLayout(
                    name=lname,
                    stage_xy=tray_xy,
                    pot=pot_kind,
                    planter_funnel=has_funnel,
                )
    for neck_mm in M35_PINCH_NECK_RADII_MM:
        r_neck = float(neck_mm) / 1000.0
        for planter_kind, has_well in (("plain", False), ("well", True)):
            lname = f"ergo_t0_pinch{neck_mm}_{planter_kind}"
            layouts[lname] = SaplingSceneLayout(
                name=lname,
                stage_xy=SAPLING_TRAYS["t0"],
                pot="pinch_neck",
                planter_funnel=False,
                planting_well=has_well,
                neck_radius_m=r_neck,
            )
    return layouts


SAPLING_SCENE_LAYOUTS: dict[str, SaplingSceneLayout] = _build_sapling_scene_layouts()
M34_SAPLING_LAYOUTS: tuple[str, ...] = tuple(
    nm for nm, lay in SAPLING_SCENE_LAYOUTS.items() if lay.pot in ("cylinder", "flanged")
)
M35_SAPLING_LAYOUTS: tuple[str, ...] = tuple(
    nm for nm, lay in SAPLING_SCENE_LAYOUTS.items() if lay.pot == "pinch_neck"
)


def resolve_sapling_scene_layout(name: str) -> SaplingSceneLayout:
    """Resolve and validate a declared sapling_planting scene layout name."""
    if not isinstance(name, str) or name not in SAPLING_SCENE_LAYOUTS:
        valid = tuple(SAPLING_SCENE_LAYOUTS.keys())
        raise ValueError(f"Unknown sapling scene_layout {name!r}; expected one of {valid!r}")
    return SAPLING_SCENE_LAYOUTS[name]


def resolve_sapling_teacher_profile(name: str) -> str:
    """Resolve and validate a declared sapling_planting QP teacher profile."""
    if not isinstance(name, str) or name not in VALID_SAPLING_TEACHER_PROFILES:
        raise ValueError(
            f"Unknown sapling teacher_profile {name!r}; "
            f"expected one of {VALID_SAPLING_TEACHER_PROFILES!r}"
        )
    return name


def layout_change_rank(layout: SaplingSceneLayout | str) -> int:
    """Tie-break rank by minimal divergence from v1 (0=v1, 1=tray, 2=pot, 3=planter, 4=combo)."""
    resolved = (
        resolve_sapling_scene_layout(layout) if isinstance(layout, str) else layout
    )
    tray_changed = resolved.stage_xy != SAPLING_TRAYS["t0"]
    pot_changed = resolved.pot != "cylinder"
    planter_changed = bool(resolved.planter_funnel) or bool(resolved.planting_well)
    n_changes = int(tray_changed) + int(pot_changed) + int(planter_changed)
    if n_changes == 0:
        return 0
    if n_changes == 1:
        if tray_changed:
            return 1
        if pot_changed:
            return 2
        return 3
    return 4


def sapling_scene_layout_from_policy(policy: dict[str, Any] | None) -> str:
    """Read and validate training_metadata.sapling_scene_layout (default 'v1')."""
    tm = (policy.get("training_metadata") or {}) if isinstance(policy, dict) else {}
    raw = tm.get("sapling_scene_layout", DEFAULT_SAPLING_SCENE_LAYOUT)
    name = DEFAULT_SAPLING_SCENE_LAYOUT if raw is None else str(raw)
    return resolve_sapling_scene_layout(name).name


def sapling_pot_geom_ids(model: mujoco.MjModel) -> frozenset[int]:
    """Return all collision geom IDs belonging to body potted_sapling."""
    sap_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, SAPLING_BODY_NAME))
    if sap_bid < 0:
        return frozenset()
    return frozenset(
        gid
        for gid in range(int(model.ngeom))
        if int(model.geom_bodyid[gid]) == sap_bid
        and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0)
    )

SAPLING_DEFAULT_MASS_KG: float = 0.18
ROOTBALL_RADIUS_M: float = 0.029
ROOTBALL_HEIGHT_M: float = 0.140

PLANTER_BASE_THICKNESS_M: float = 0.030
PLANTER_WALL_HEIGHT_M: float = 0.036
PLANTER_INNER_HALF_X_M: float = 0.056
PLANTER_INNER_HALF_Y_M: float = 0.056
TAMP_PAD_X_OFF_M: float = 0.138
TAMP_PAD_DY_M: float = 0.055
TAMP_PAD_HEIGHT_M: float = 0.046

SAPLING_BODY_NAME = "potted_sapling"
ROOTBALL_GEOM_NAME = "sapling_rootball_pot_col"
SAPLING_STEM_TOP_SITE = "sapling_stem_top_site"
PLANTER_CAVITY_SITE = "planter_soil_cavity_site"
TAMP_PAD_L_GEOM = "planter_soil_tamp_pad_l"
TAMP_PAD_R_GEOM = "planter_soil_tamp_pad_r"

SAPLING_STAGE1_PHASE_STEPS: dict[str, int] = {
    "hover": 160,
    "pre_grasp": 140,
    "pinch_close": 160,
    "lift": 150,
    "hold": 50,
    "transport": 190,
    "place": 220,
}

SAPLING_STAGE2_PHASES: tuple[tuple[str, float], ...] = (
    ("s2_lift_clear", 0.85),
    ("s2_crouch_approach", 1.05),
    ("s2_gentle_soil_tamp", 1.45),
    ("s2_retract_clear", 0.90),
    ("s2_upright_recover", 1.25),
)


@dataclass(frozen=True)
class SaplingPlantingTrialSpec:
    """Configuration for a single Milestone 23 Track B sapling planting trial."""

    name: str
    gravity_g: float = 1.0
    covering: str = "elastomer_rubber"
    sapling_mass_scale: float = 1.0
    sapling_dx_m: float = 0.0
    sapling_dy_m: float = 0.0
    cavity_blocked: bool = False
    mode: str = "qp_planting"  # "qp_planting", "tonic_limp"
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_start_s: float = 11.40
    push_duration_s: float = 0.15
    duration_s: float | None = None
    expect_pass: bool = True
    expect_tether_arrest: bool = False
    scene_layout: str = DEFAULT_SAPLING_SCENE_LAYOUT
    stage2_high_clearance: bool = False
    teacher_profile: str = DEFAULT_SAPLING_TEACHER_PROFILE


def build_sapling_planting_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    gravity_g: float = 1.0,
    covering: str = "elastomer_rubber",
    sapling_mass_scale: float = 1.0,
    sapling_dx_m: float = 0.0,
    sapling_dy_m: float = 0.0,
    cavity_blocked: bool = False,
    scene_layout: str = DEFAULT_SAPLING_SCENE_LAYOUT,
    lod: str = "lod1",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 non-destructive nursery sapling planting scene."""
    layout = resolve_sapling_scene_layout(scene_layout)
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
    if not math.isfinite(sapling_mass_scale) or float(sapling_mass_scale) <= 0.1:
        raise ValueError("sapling_mass_scale must be > 0.1 and finite")

    cfg = (
        rig_config
        if rig_config is not None
        else shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.30,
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
        workbench_pos=NURSERY_WORKBENCH_POS,
    )
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
    stage_x = float(layout.stage_xy[0])
    stage_y = float(layout.stage_xy[1])
    sx = stage_x + float(sapling_dx_m)
    sy = stage_y + float(sapling_dy_m)
    px, py = (float(PLANTER_BOX_XY[0]), float(PLANTER_BOX_XY[1]))

    # 1. Nursery staging tray visual pad on workbench.
    stage_pad = spec.worldbody.add_geom()
    stage_pad.name = "nursery_stage_pad_visual"
    stage_pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    stage_pad.pos = [stage_x, stage_y, wb_z + 0.0015]
    stage_pad.size = [0.044, 0.0015, 0.0]
    stage_pad.contype = 0
    stage_pad.conaffinity = 0
    stage_pad.group = 2
    stage_pad.rgba = [0.22, 0.50, 0.28, 0.85]

    # 2. Prepared raised soil planter box with compliant damped soil bed & tamping collars.
    soil_bed = spec.worldbody.add_geom()
    soil_bed.name = "planter_soil_bed_floor"
    soil_bed.type = mujoco.mjtGeom.mjGEOM_BOX
    soil_bed.pos = [px, py, wb_z + 0.5 * PLANTER_BASE_THICKNESS_M]
    soil_bed.size = [
        PLANTER_INNER_HALF_X_M + 0.095,
        PLANTER_INNER_HALF_Y_M + 0.024,
        0.5 * PLANTER_BASE_THICKNESS_M,
    ]
    soil_bed.friction = [1.05, 0.03, 0.008]
    soil_bed.solref = [0.035, 1.4]
    soil_bed.solimp = [0.82, 0.94, 0.005, 0.5, 2.0]
    soil_bed.group = 2
    soil_bed.rgba = [0.25, 0.17, 0.11, 1.0]

    cav_site = spec.worldbody.add_site()
    cav_site.name = PLANTER_CAVITY_SITE
    cav_site.pos = [px, py, wb_z + PLANTER_BASE_THICKNESS_M]
    cav_site.size = [0.014, 0.014, 0.014]
    cav_site.rgba = [0.20, 0.85, 0.35, 0.75]

    wall_t = 0.008
    wall_z = wb_z + PLANTER_BASE_THICKNESS_M + 0.5 * PLANTER_WALL_HEIGHT_M
    wall_specs = (
        (
            "planter_wall_nx",
            [px - PLANTER_INNER_HALF_X_M - 0.5 * wall_t, py, wall_z],
            [0.5 * wall_t, PLANTER_INNER_HALF_Y_M + wall_t, 0.5 * PLANTER_WALL_HEIGHT_M],
        ),
        (
            "planter_wall_px",
            [px + PLANTER_INNER_HALF_X_M + 0.5 * wall_t, py, wall_z],
            [0.5 * wall_t, PLANTER_INNER_HALF_Y_M + wall_t, 0.5 * PLANTER_WALL_HEIGHT_M],
        ),
        (
            "planter_wall_ny",
            [px, py - PLANTER_INNER_HALF_Y_M - 0.5 * wall_t, wall_z],
            [PLANTER_INNER_HALF_X_M + wall_t, 0.5 * wall_t, 0.5 * PLANTER_WALL_HEIGHT_M],
        ),
        (
            "planter_wall_py",
            [px, py + PLANTER_INNER_HALF_Y_M + 0.5 * wall_t, wall_z],
            [PLANTER_INNER_HALF_X_M + wall_t, 0.5 * wall_t, 0.5 * PLANTER_WALL_HEIGHT_M],
        ),
    )
    for wname, wpos, wsize in wall_specs:
        wg = spec.worldbody.add_geom()
        wg.name = wname
        wg.type = mujoco.mjtGeom.mjGEOM_BOX
        wg.pos = wpos
        wg.size = wsize
        wg.friction = [0.85, 0.02, 0.005]
        wg.solref = [0.026, 1.3]
        wg.group = 2
        wg.rgba = [0.34, 0.38, 0.42, 1.0]

    # Optional printed-polymer flared funnel guide on top of planter walls (only when enabled).
    if layout.planter_funnel:
        theta = math.radians(35.0)
        sth = math.sin(theta)
        cth = math.cos(theta)
        sh2 = math.sin(0.5 * theta)
        ch2 = math.cos(0.5 * theta)
        fh = 0.012
        ft = 0.003
        z_top = wb_z + PLANTER_BASE_THICKNESS_M + PLANTER_WALL_HEIGHT_M
        funnel_specs = (
            (
                "planter_funnel_nx",
                [px - PLANTER_INNER_HALF_X_M - fh * sth - ft * cth, py, z_top + fh * cth - ft * sth],
                [ft, PLANTER_INNER_HALF_Y_M + 0.008, fh],
                [ch2, 0.0, -sh2, 0.0],
            ),
            (
                "planter_funnel_px",
                [px + PLANTER_INNER_HALF_X_M + fh * sth + ft * cth, py, z_top + fh * cth - ft * sth],
                [ft, PLANTER_INNER_HALF_Y_M + 0.008, fh],
                [ch2, 0.0, sh2, 0.0],
            ),
            (
                "planter_funnel_ny",
                [px, py - PLANTER_INNER_HALF_Y_M - fh * sth - ft * cth, z_top + fh * cth - ft * sth],
                [PLANTER_INNER_HALF_X_M + 0.008, ft, fh],
                [ch2, sh2, 0.0, 0.0],
            ),
            (
                "planter_funnel_py",
                [px, py + PLANTER_INNER_HALF_Y_M + fh * sth + ft * cth, z_top + fh * cth - ft * sth],
                [PLANTER_INNER_HALF_X_M + 0.008, ft, fh],
                [ch2, -sh2, 0.0, 0.0],
            ),
        )
        for fname, fpos, fsize, fquat in funnel_specs:
            fg = spec.worldbody.add_geom()
            fg.name = fname
            fg.type = mujoco.mjtGeom.mjGEOM_BOX
            fg.pos = fpos
            fg.size = fsize
            fg.quat = fquat
            fg.friction = [0.6, 0.01, 0.002]
            fg.solref = [0.026, 1.3]
            fg.group = 2
            fg.rgba = [0.38, 0.44, 0.48, 1.0]

    # Optional printed-PETG tapered octagonal self-righting planting well + flared mouth
    # inside the soil bed (4.5-deg outward taper eliminates peg-in-hole wedging under 0.378 g
    # Mars gravity while guiding the 29 mm pot base into a 31.5 mm bottom socket; all corners
    # strictly < 0.088 m from cavity center, clear of tamp pads, and cleanly obstructed by
    # planter_cavity_blocker when cavity_blocked=True).
    if layout.planting_well:
        bed_z = wb_z + PLANTER_BASE_THICKNESS_M
        r_bot = float(PLANTING_WELL_INNER_RADIUS_M)
        well_h = float(PLANTING_WELL_HEIGHT_M)
        wt = 0.0025
        wtilt = math.radians(PLANTING_WELL_TAPER_DEG)
        r_mid = r_bot + 0.5 * well_h * math.sin(wtilt) + wt * math.cos(wtilt)
        z_mid = bed_z + 0.5 * well_h * math.cos(wtilt) - wt * math.sin(wtilt)
        r_top = r_bot + well_h * math.sin(wtilt)
        z_top = bed_z + well_h * math.cos(wtilt)
        side_half = r_top * math.tan(math.pi / 8.0) + 0.004
        ftilt = math.radians(PLANTING_WELL_FLARE_DEG)
        fh = 0.014
        ft = 0.003
        r_f = r_top + fh * math.sin(ftilt) + ft * math.cos(ftilt)
        z_f = z_top + fh * math.cos(ftilt) - ft * math.sin(ftilt)
        qyw = (math.cos(0.5 * wtilt), 0.0, math.sin(0.5 * wtilt), 0.0)
        qyf = (math.cos(0.5 * ftilt), 0.0, math.sin(0.5 * ftilt), 0.0)

        def _qmul(
            q1: tuple[float, float, float, float],
            q2: tuple[float, float, float, float],
        ) -> list[float]:
            w1, x1, y1, z1 = q1
            w2, x2, y2, z2 = q2
            return [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]

        for i in range(8):
            ang = i * (math.pi / 4.0)
            ca = math.cos(ang)
            sa = math.sin(ang)
            qz = (math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang))
            wg = spec.worldbody.add_geom()
            wg.name = PLANTING_WELL_SEG_GEOMS[i]
            wg.type = mujoco.mjtGeom.mjGEOM_BOX
            wg.pos = [px + r_mid * ca, py + r_mid * sa, z_mid]
            wg.size = [wt, side_half, 0.5 * well_h]
            wg.quat = _qmul(qz, qyw)
            wg.friction = [0.06, 0.005, 0.001]
            wg.solref = [0.024, 1.3]
            wg.group = 2
            wg.rgba = [0.32, 0.44, 0.38, 1.0]

            fg = spec.worldbody.add_geom()
            fg.name = PLANTING_WELL_FLARE_GEOMS[i]
            fg.type = mujoco.mjtGeom.mjGEOM_BOX
            fg.pos = [px + r_f * ca, py + r_f * sa, z_f]
            fg.size = [ft, side_half + 0.012, fh]
            fg.quat = _qmul(qz, qyf)
            fg.friction = [0.06, 0.005, 0.001]
            fg.solref = [0.024, 1.3]
            fg.group = 2
            fg.rgba = [0.38, 0.50, 0.44, 1.0]

    # Compliant bilateral soil-tamping collars flanking the front of the planter
    # cavity (y = py + TAMP_PAD_DY_M, x = px +- 0.115 m, top z = wb_z + 0.076 m).
    # Keeping the pads forward of the rear cavity rim lets Stage 1 seat the sapling
    # cleanly without clipping while Stage 2 tamps both pads symmetrically with zero
    # stem contact and bounded contact force.
    tamp_z = wb_z + PLANTER_BASE_THICKNESS_M + 0.5 * TAMP_PAD_HEIGHT_M
    for gname, x_off in ((TAMP_PAD_R_GEOM, -TAMP_PAD_X_OFF_M), (TAMP_PAD_L_GEOM, +TAMP_PAD_X_OFF_M)):
        tp = spec.worldbody.add_geom()
        tp.name = gname
        tp.type = mujoco.mjtGeom.mjGEOM_BOX
        tp.pos = [px + x_off, py + TAMP_PAD_DY_M, tamp_z]
        tp.size = [0.044, 0.044, 0.5 * TAMP_PAD_HEIGHT_M]
        tp.friction = [0.95, 0.03, 0.008]
        tp.solref = [0.040, 1.4]
        tp.solimp = [0.80, 0.94, 0.006, 0.5, 2.0]
        tp.group = 2
        tp.rgba = [0.30, 0.21, 0.13, 1.0]

    # Optional fail-closed cavity blocker (proves zero silent seating or welding).
    if cavity_blocked:
        blk = spec.worldbody.add_geom()
        blk.name = "planter_cavity_blocker"
        blk.type = mujoco.mjtGeom.mjGEOM_BOX
        blk.pos = [px, py, wb_z + PLANTER_BASE_THICKNESS_M + 0.046]
        blk.size = [PLANTER_INNER_HALF_X_M - 0.003, PLANTER_INNER_HALF_Y_M - 0.003, 0.046]
        blk.friction = [0.75, 0.02, 0.005]
        blk.group = 2
        blk.rgba = [0.82, 0.22, 0.18, 1.0]

    # 3. Dynamic potted nursery sapling rootball plug (matching Anthro-01 tactile grasp envelope).
    ms = float(sapling_mass_scale)
    sap = spec.worldbody.add_body()
    sap.name = SAPLING_BODY_NAME
    sap.pos = [sx, sy, wb_z]
    s_fj = sap.add_freejoint()
    s_fj.name = "potted_sapling_freejoint"

    rootball = sap.add_geom()
    rootball.name = ROOTBALL_GEOM_NAME
    rootball.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    if layout.pot == "pinch_neck":
        # 2-tier printed-PETG pinch-neck nursery pot: full-width r=29 mm base (z=0..82 mm)
        # tapering to an ergonomic upper pinch neck matching Anthro-01's calibrated opposing
        # grasp envelope (identical total pot mass 0.162*ms; BOTH collision geoms belong to
        # potted_sapling and count toward <= 85 N rootball crush force).
        neck_r = float(layout.neck_radius_m if layout.neck_radius_m is not None else 0.024)
        base_h = float(PINCH_NECK_BASE_HEIGHT_M)
        rootball.pos = [0.0, 0.0, 0.5 * base_h]
        rootball.size = [ROOTBALL_RADIUS_M, 0.5 * base_h, 0.0]
        rootball.mass = 0.125 * ms
    else:
        neck_r = ROOTBALL_RADIUS_M
        rootball.pos = [0.0, 0.0, 0.5 * ROOTBALL_HEIGHT_M]
        rootball.size = [ROOTBALL_RADIUS_M, 0.5 * ROOTBALL_HEIGHT_M, 0.0]
        rootball.mass = 0.162 * ms
    rootball.condim = 6
    rootball.friction = [1.05, 0.025, 0.006]
    rootball.solref = [0.004, 1.0]
    rootball.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    rootball.group = 2
    rootball.rgba = [0.64, 0.34, 0.20, 1.0]

    # Optional upper printed-PETG pinch-neck collision geom (counts toward pot crush force).
    if layout.pot == "pinch_neck":
        neck = sap.add_geom()
        neck.name = PINCH_NECK_GEOM_NAME
        neck.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        neck.pos = [0.0, 0.0, PINCH_NECK_BASE_HEIGHT_M + 0.5 * (ROOTBALL_HEIGHT_M - PINCH_NECK_BASE_HEIGHT_M)]
        neck.size = [neck_r, 0.5 * (ROOTBALL_HEIGHT_M - PINCH_NECK_BASE_HEIGHT_M), 0.0]
        neck.mass = 0.037 * ms
        neck.condim = 6
        neck.friction = [1.05, 0.025, 0.006]
        neck.solref = [0.004, 1.0]
        neck.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        neck.group = 2
        neck.rgba = [0.72, 0.42, 0.26, 1.0]

        shoulder = sap.add_geom()
        shoulder.name = "sapling_pot_shoulder_visual"
        shoulder.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        shoulder.pos = [0.0, 0.0, PINCH_NECK_BASE_HEIGHT_M + 0.002]
        shoulder.size = [0.5 * (ROOTBALL_RADIUS_M + neck_r), 0.002, 0.0]
        shoulder.mass = 0.0
        shoulder.contype = 0
        shoulder.conaffinity = 0
        shoulder.group = 2
        shoulder.rgba = [0.76, 0.78, 0.80, 1.0]

    # Optional printed-polymer flanged rim collision geom (counts toward pot crush force).
    if layout.pot == "flanged":
        flange = sap.add_geom()
        flange.name = "sapling_pot_flange_col"
        flange.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        flange.pos = [0.0, 0.0, ROOTBALL_HEIGHT_M - 0.004]
        flange.size = [0.037, 0.004, 0.0]
        flange.mass = 0.006 * ms
        flange.condim = 6
        flange.friction = [1.05, 0.025, 0.006]
        flange.solref = [0.004, 1.0]
        flange.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        flange.group = 2
        flange.rgba = [0.76, 0.78, 0.80, 1.0]

    # Visual soil collar ring at top of rootball pot (non-colliding).
    collar = sap.add_geom()
    collar.name = "sapling_pot_rim_visual"
    collar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    collar.pos = [0.0, 0.0, ROOTBALL_HEIGHT_M - 0.006]
    collar.size = [(neck_r + 0.002) if layout.pot == "pinch_neck" else (ROOTBALL_RADIUS_M + 0.003), 0.006, 0.0]
    collar.mass = 0.0
    collar.contype = 0
    collar.conaffinity = 0
    collar.group = 2
    collar.rgba = [0.28, 0.19, 0.12, 1.0]

    # Upright nursery sapling stem + lightweight non-colliding foliage crown.
    stem = sap.add_geom()
    stem.name = "sapling_stem_visual"
    stem.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    stem.fromto = [0.0, 0.0, ROOTBALL_HEIGHT_M, 0.0, 0.0, ROOTBALL_HEIGHT_M + 0.115]
    stem.size = [0.007, 0.0, 0.0]
    stem.mass = 0.013 * ms
    stem.contype = 0
    stem.conaffinity = 0
    stem.group = 2
    stem.rgba = [0.40, 0.27, 0.15, 1.0]

    for fi, fpos, frad in (
        (0, [0.0, 0.0, ROOTBALL_HEIGHT_M + 0.120], 0.034),
        (1, [-0.022, 0.010, ROOTBALL_HEIGHT_M + 0.098], 0.025),
        (2, [0.022, -0.010, ROOTBALL_HEIGHT_M + 0.102], 0.025),
        (3, [0.0, 0.020, ROOTBALL_HEIGHT_M + 0.095], 0.022),
    ):
        leaf = sap.add_geom()
        leaf.name = f"sapling_foliage_cluster_{fi}"
        leaf.type = mujoco.mjtGeom.mjGEOM_SPHERE
        leaf.pos = fpos
        leaf.size = [frad, 0.0, 0.0]
        leaf.mass = 0.003 * ms
        leaf.contype = 0
        leaf.conaffinity = 0
        leaf.group = 2
        leaf.rgba = [0.18, 0.62, 0.22, 0.96]

    top_site = sap.add_site()
    top_site.name = SAPLING_STEM_TOP_SITE
    top_site.pos = [0.0, 0.0, ROOTBALL_HEIGHT_M + 0.120]
    top_site.size = [0.010, 0.010, 0.010]
    top_site.rgba = [0.22, 0.90, 0.32, 0.80]

    # Append sapling freejoint qpos (7) to stand_neutral keyframe.
    extra_qpos = [sx, sy, wb_z, 1.0, 0.0, 0.0, 0.0]
    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = list(key.qpos) + extra_qpos
            break

    meta = {
        **rig_meta,
        "wood_cutting_used": WOOD_CUTTING_USED,
        "non_destructive_stewardship": NON_DESTRUCTIVE_STEWARDSHIP,
        "deferred_coverings": dict(DEFERRED_COVERINGS),
        "gravity_g": float(gravity_g),
        "covering": str(covering),
        "sapling_mass_kg": round(SAPLING_DEFAULT_MASS_KG * ms, 4),
        "cavity_blocked": bool(cavity_blocked),
        "scene_layout": layout.name,
        "pot": layout.pot,
        "neck_radius_m": layout.neck_radius_m,
        "planting_well": bool(layout.planting_well),
        "sapling_stage_xy_m": [round(sx, 5), round(sy, 5)],
        "planter_box_xy_m": [round(px, 5), round(py, 5)],
    }
    return spec, meta


class UnweldedSaplingPlantingController:
    """Floating-base 416-muscle potted sapling planting, crouch-tamp, and upright recovery."""

    CROUCH_DROP_M: float = 0.0390

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        covering: str = "elastomer_rubber",
        gravity_g: float = 1.0,
        stage1_phase_steps: dict[str, int] | None = None,
        use_initial_pose_feedback: bool = False,
        stage2_high_clearance: bool = False,
        stage1_squeeze_n: float | None = None,
        stage1_lift_height_m: float | None = None,
        stage1_reactive_grasp: bool = True,
        teacher_profile: str = DEFAULT_SAPLING_TEACHER_PROFILE,
    ) -> None:
        self.model = model
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.covering = str(covering)
        self.gravity_g = float(gravity_g)
        self.use_initial_pose_feedback = bool(use_initial_pose_feedback)
        self.stage2_high_clearance = bool(stage2_high_clearance)
        self.teacher_profile = resolve_sapling_teacher_profile(teacher_profile)
        if stage1_squeeze_n is not None and (
            not math.isfinite(float(stage1_squeeze_n)) or float(stage1_squeeze_n) <= 0.0
        ):
            raise ValueError(
                f"stage1_squeeze_n must be finite and > 0.0, got {stage1_squeeze_n!r}"
            )
        self.stage1_squeeze_n = (
            float(stage1_squeeze_n) if stage1_squeeze_n is not None else None
        )
        if stage1_lift_height_m is not None and (
            not math.isfinite(float(stage1_lift_height_m))
            or float(stage1_lift_height_m) <= 0.0
        ):
            raise ValueError(
                f"stage1_lift_height_m must be finite and > 0.0, got {stage1_lift_height_m!r}"
            )
        self.stage1_lift_height_m = (
            float(stage1_lift_height_m) if stage1_lift_height_m is not None else None
        )
        self.stage1_reactive_grasp = bool(stage1_reactive_grasp)

        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        self._q_stand = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        cov_mu = float(
            ecs.NON_BIO_COVERING_PROFILES.get(self.covering, {}).get(
                "sole_friction", 0.70
            )
        )
        self._cov_mu: float | None = (
            min(0.70, max(0.35, 0.85 * cov_mu)) if (cov_mu < 0.70 or self.gravity_g < 0.99) else None
        )
        self._use_grav_scale = bool(abs(self.gravity_g - 1.0) > 1e-3)
        cov_com_y = 0.044
        cadence = 1.60 if self._use_grav_scale else 1.0

        # Freeze t = 0 target sites once (zero moving-object pose oracle).
        pad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "nursery_stage_pad_visual")
        if pad_gid >= 0:
            sap_x0 = float(model.geom_pos[pad_gid, 0])
            sap_y0 = float(model.geom_pos[pad_gid, 1])
        else:
            sap_x0 = float(SAPLING_STAGE_XY[0])
            sap_y0 = float(SAPLING_STAGE_XY[1])
        if self.use_initial_pose_feedback:
            s_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, SAPLING_BODY_NAME)
            if s_bid >= 0:
                sap_x0 = float(d_init.body(s_bid).xpos[0])
                sap_y0 = float(d_init.body(s_bid).xpos[1])
        self._sap_t0 = np.array(
            [sap_x0, sap_y0, compose_anthro_scene.WORKBENCH_SURFACE_Z],
            dtype=np.float64,
        )
        self._cav_t0 = d_init.site(PLANTER_CAVITY_SITE).xpos.copy()

        self._s1_phase_steps = {
            k: int(round(v * cadence)) for k, v in SAPLING_STAGE1_PHASE_STEPS.items()
        }
        if self._use_grav_scale:
            self._s1_phase_steps["hold"] = 20
        if stage1_phase_steps:
            self._s1_phase_steps.update({str(k): int(v) for k, v in stage1_phase_steps.items()})

        # Stage 1: zero-oracle tactile 5-finger pickup & upright seating into soil cavity.
        # Use 0.160 m lift & 1.60x deliberate cadence on Mars (0.378 g) so the light low-g
        # rootball clears the planter rim cleanly with tilt < 2 deg and zero inertia bounce.
        has_planting_well = bool(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PLANTING_WELL_SEG_GEOMS[0]) >= 0
        )
        if self.teacher_profile in (
            "nursery_v2",
            "nursery_v2_mars",
            "nursery_v3_mars",
            "nursery_v4_mars",
        ):
            s1_lift_h = (
                float(self.stage1_lift_height_m)
                if self.stage1_lift_height_m is not None
                else (0.175 if self._use_grav_scale else 0.148)
            )
            mars_well_dz = (
                0.066
                if self.teacher_profile
                in ("nursery_v2_mars", "nursery_v3_mars", "nursery_v4_mars")
                else 0.086
            )
            place_dz = (
                (mars_well_dz if self._use_grav_scale else 0.064)
                if has_planting_well
                else 0.046
            )
            if self._use_grav_scale and self.teacher_profile in (
                "nursery_v3_mars",
                "nursery_v4_mars",
            ):
                place_off = np.array([-0.009, -0.006, 0.0], dtype=np.float64)
            elif self._use_grav_scale:
                place_off = np.array([-0.014, -0.006, 0.0], dtype=np.float64)
            else:
                place_off = np.array([-0.008, -0.006, 0.0], dtype=np.float64)
            trunk_rs = (
                8.0
                if (
                    self._use_grav_scale
                    and self.teacher_profile in ("nursery_v3_mars", "nursery_v4_mars")
                )
                else None
            )
            leg_rs = (
                0.05
                if (self._use_grav_scale and self.teacher_profile == "nursery_v4_mars")
                else None
            )
            self.stage1 = umq.UnweldedPickPlaceStepper(
                model,
                self.topology,
                initial_vial=self._sap_t0.copy(),
                place_object=self._cav_t0.copy() + place_off,
                q_start=self._q_stand,
                lift_height_m=s1_lift_h,
                phase_steps=dict(self._s1_phase_steps),
                tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                place_dz_m=place_dz,
                place_open_dz_m=0.012,
                place_extra_xy=(0.012, 0.008),
                retract_offset_m=(0.025, 0.045, 0.155),
                reactive_grasp=self.stage1_reactive_grasp,
                com_y_offset_m=cov_com_y,
                perturbation_hardened=False,
                gravity_scale_gains=self._use_grav_scale,
                friction_coeff=self._cov_mu,
                trunk_reg_smooth=trunk_rs,
                leg_reg_smooth=leg_rs,
            )
            s1_sq = (
                float(self.stage1_squeeze_n)
                if self.stage1_squeeze_n is not None
                else (18.0 if self._use_grav_scale else 13.5)
            )
            self.stage1.SQUEEZE_N = s1_sq
            self.stage1.SQUEEZE_HOLD_N = s1_sq
        else:
            s1_lift_h = (
                float(self.stage1_lift_height_m)
                if self.stage1_lift_height_m is not None
                else (
                    0.160
                    if self._use_grav_scale
                    else wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M
                )
            )
            self.stage1 = umq.UnweldedPickPlaceStepper.for_vial_to_tote(
                model,
                self.topology,
                d_init,
                initial_vial=self._sap_t0.copy(),
                place_object=self._cav_t0.copy() + np.array([-0.012, -0.010, 0.008], dtype=np.float64),
                q_start=self._q_stand,
                lift_height_m=s1_lift_h,
                phase_steps=self._s1_phase_steps,
                tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                reactive_grasp=self.stage1_reactive_grasp,
                perturbation_hardened=False,
                com_y_offset_m=cov_com_y,
                gravity_scale_gains=self._use_grav_scale,
                friction_coeff=self._cov_mu,
            )
            if self.stage1_squeeze_n is not None:
                self.stage1.SQUEEZE_N = float(self.stage1_squeeze_n)
                self.stage1.SQUEEZE_HOLD_N = float(self.stage1_squeeze_n)
        self.s1_total_steps = sum(
            int(self._s1_phase_steps[p]) for p in wqp.PICK_PLACE_PHASE_NAMES
        )

        # Stage 2: continuous floating-base crouch, gentle bilateral soil tamping & recovery.
        s2_leg_rs = (
            0.05
            if (self._use_grav_scale and self.teacher_profile == "nursery_v4_mars")
            else 5e-3
        )
        self.s2_balance = sbq.UnweldedStandBalanceController(
            model,
            self.topology,
            data_ref=d_init,
            gravity_scale_gains=self._use_grav_scale,
            friction_coeff=self._cov_mu,
            reg_smooth=s2_leg_rs,
        )
        g_arm = (
            max(0.28, 0.65 * float(self.gravity_g))
            if self._use_grav_scale
            else 1.0
        )
        arm_names = wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
        s2_arm_kp = (
            155.0
            if (
                self.teacher_profile
                in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars", "nursery_v4_mars")
                and not self._use_grav_scale
            )
            else 190.0
        )
        s2_arm_kd = (
            30.0
            if (
                self.teacher_profile
                in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars", "nursery_v4_mars")
                and not self._use_grav_scale
            )
            else 28.0
        )
        for idx, jname in enumerate(self.topology.ind_names):
            if jname in arm_names:
                self.s2_balance.kp[idx] = s2_arm_kp * g_arm
                self.s2_balance.kd[idx] = s2_arm_kd * math.sqrt(g_arm)
                self.s2_balance.dof_importance[idx] = 2.0

        self._s2_q = self._build_stage2_keyframes(model)
        self._s2_bounds: list[tuple[str, float, float]] = []
        s2_scale = 1.25 if self._use_grav_scale else 1.0
        t_acc = 0.0
        for pname, dur in SAPLING_STAGE2_PHASES:
            dur_s = float(dur) * s2_scale
            self._s2_bounds.append((pname, t_acc, t_acc + dur_s))
            t_acc += dur_s
        self.s2_duration_s = t_acc
        self.total_steps = self.s1_total_steps + int(round(self.s2_duration_s / 0.01))

        self._step_k: int = 0
        self._s2_entered: bool = False
        self._s2_start_time: float = 0.0
        self._q_s2_entry: np.ndarray = self._q_stand.copy()
        self._q_cmd: np.ndarray = self._q_stand.copy()
        self.last_info: dict[str, Any] = {}

    def _solve_arm_pose(
        self,
        model: mujoco.MjModel,
        targets: dict[str, np.ndarray],
        q_seed: np.ndarray,
        *,
        posture: str = "open",
        crouch_frac: float = 0.0,
    ) -> np.ndarray:
        q_work = q_seed.copy()
        # Preserve canonical balanced standing leg reference (hip=0.02, knee=0.04) and add
        # gentle crouch flexion matching CROUCH_DROP_M = 0.029 m (safely below knee buckle)
        # plus mild forward lumbar flexion keeping COM well inside bilateral support.
        cf = float(np.clip(crouch_frac, 0.0, 1.0))
        leg_scale = (
            (
                1.16
                if self.teacher_profile
                in ("nursery_v2_mars", "nursery_v3_mars", "nursery_v4_mars")
                else 1.12
            )
            if (
                self.teacher_profile
                in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars", "nursery_v4_mars")
                and self._use_grav_scale
            )
            else 1.0
        )
        for side in ("r", "l"):
            for jn, base_v, delta in (
                (f"hip_flexion_{side}", 0.020, 0.14 * cf * leg_scale),
                (f"knee_angle_{side}", 0.040, 0.24 * cf * leg_scale),
                (f"ankle_angle_{side}", 0.000, 0.10 * cf * leg_scale),
            ):
                if jn in self.topology.name_to_ind:
                    qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind[jn]])
                    q_work[qadr] = base_v + delta
        le_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["flex_extension"]])
        fe_max = (
            -0.168
            if self.teacher_profile
            in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars", "nursery_v4_mars")
            else -0.15
        )
        q_work[le_qadr] = fe_max * cf
        q_work = self.topology.apply_couplings(q_work, clamp_limits=True)

        active = set(wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L)
        for side in ("r", "l"):
            sh_i = self.topology.name_to_ind[f"shoulder_elv_{side}"]
            sh_qadr = int(self.topology.ind_qposadr[sh_i])
            if float(q_work[sh_qadr]) < 0.25:
                q_work[int(self.topology.ind_qposadr[self.topology.name_to_ind[f"elv_angle_{side}"]])] = 1.45
                q_work[sh_qadr] = 0.68
                q_work[int(self.topology.ind_qposadr[self.topology.name_to_ind[f"elbow_flexion_{side}"]])] = 0.45
        q_work = self.topology.apply_couplings(q_work, clamp_limits=True)

        ik = wqp.solve_coupling_aware_ik(
            model,
            self.topology,
            targets,
            q_init=q_work,
            active_joint_names=active,
            tabletop_z=None,
            hand_posture=None,
            max_iters=160,
            damping=0.025,
            posture_weight=0.003,
        )
        q = np.asarray(ik["qpos"], dtype=np.float64)[: wqp.ANTHRO_NQ].copy()
        q[le_qadr] = float(np.clip(q[le_qadr], -0.20, 0.05))
        q_post = np.asarray(
            reference_gait.apply_hand_posture(self.topology.rig_manifest, q.tolist(), posture),
            dtype=np.float64,
        )
        prox = wqp.LEG_IND_JOINTS | wqp.TRUNK_IND_JOINTS | wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
        for j_i, jn in enumerate(self.topology.ind_names):
            if jn not in prox:
                qadr = int(self.topology.ind_qposadr[j_i])
                q[qadr] = q_post[qadr]
        for jn, val in (("pro_sup_r", 0.95), ("pro_sup_l", 0.95), ("flexion_r", -0.05), ("flexion_l", -0.05)):
            if jn in self.topology.name_to_ind:
                q[int(self.topology.ind_qposadr[self.topology.name_to_ind[jn]])] = float(val)
        return self.topology.apply_couplings(q, clamp_limits=True)

    def _build_stage2_keyframes(self, model: mujoco.MjModel) -> dict[str, np.ndarray]:
        px, py = float(self._cav_t0[0]), float(self._cav_t0[1])
        wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
        tamp_top_z = wb_z + PLANTER_BASE_THICKNESS_M + TAMP_PAD_HEIGHT_M
        tamp_y = py + TAMP_PAD_DY_M

        r_park = np.array([-0.24, -0.06, 0.96], dtype=np.float64)
        l_park = np.array([0.20, -0.06, 0.96], dtype=np.float64)
        # Keep left hand HIGH & wide left above s1_place's release height (z = 1.185 m)
        # and swing right hand WIDE outside to the right (x = px - 0.195 m) so neither
        # forearm ever clips the seated sapling stem during transition to crouch-tamp.
        # Opt-in stage2_high_clearance raises left-hand extraction (+60 mm Z, +35 mm X, +45 mm Y)
        # so dangling distph4_l clears dead-center seated rootballs cleanly during RL distillation.
        if self.stage2_high_clearance:
            l_clear_up = np.array([px + 0.180, py + 0.115, 1.245], dtype=np.float64)
            r_clear_up = np.array([px - 0.195, py + 0.130, 1.155], dtype=np.float64)
        else:
            l_clear_up = np.array([px + 0.145, py + 0.070, 1.185], dtype=np.float64)
            r_clear_up = np.array([px - 0.195, py + 0.130, 1.135], dtype=np.float64)

        # Target open fingertips/palms gently onto both compliant front soil-collar pads.
        # Under opt-in stage2_high_clearance=True, lower hover_dz (+75 -> +60 mm) and use
        # deeper bilateral tamp targets (-18/-20 mm) so the +60 mm left-hand clearance
        # trajectory achieves symmetric bounded bilateral tamp contact across Earth and
        # Mars trials regardless of use_initial_pose_feedback (default False unchanged).
        hover_dz = 0.060 if self.stage2_high_clearance else 0.075
        r_hover = np.array([px - TAMP_PAD_X_OFF_M, tamp_y + 0.010, tamp_top_z + hover_dz], dtype=np.float64)
        l_hover = np.array([px + TAMP_PAD_X_OFF_M, tamp_y + 0.010, tamp_top_z + hover_dz], dtype=np.float64)
        if self.teacher_profile in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars"):
            z_tamp_r = -0.013
            z_tamp_l = -0.021
            r_tamp = np.array([px - TAMP_PAD_X_OFF_M, tamp_y + 0.005, tamp_top_z + z_tamp_r], dtype=np.float64)
            l_tamp = np.array([px + TAMP_PAD_X_OFF_M + 0.012, tamp_y + 0.005, tamp_top_z + z_tamp_l], dtype=np.float64)
        else:
            if self.stage2_high_clearance:
                z_tamp_r = -0.018
                z_tamp_l = -0.020
            else:
                z_tamp_r = -0.014 if (self._use_grav_scale or self.use_initial_pose_feedback) else -0.010
                z_tamp_l = -0.012 if (self._use_grav_scale or self.use_initial_pose_feedback) else -0.008
            r_tamp = np.array([px - TAMP_PAD_X_OFF_M, tamp_y + 0.005, tamp_top_z + z_tamp_r], dtype=np.float64)
            l_tamp = np.array([px + TAMP_PAD_X_OFF_M, tamp_y + 0.005, tamp_top_z + z_tamp_l], dtype=np.float64)

        q_clear = self._solve_arm_pose(
            model, {"capitate_r": r_clear_up, "capitate_l": l_clear_up}, self._q_stand, posture="open", crouch_frac=0.0
        )
        q_hover = self._solve_arm_pose(
            model, {"distph3_r": r_hover, "distph3_l": l_hover}, q_clear, posture="open", crouch_frac=0.55
        )
        q_tamp = self._solve_arm_pose(
            model, {"distph3_r": r_tamp, "distph3_l": l_tamp}, q_hover, posture="open", crouch_frac=1.0
        )
        q_retract = self._solve_arm_pose(
            model,
            {"distph3_r": r_hover + np.array([-0.03, 0.07, 0.05]), "distph3_l": l_hover + np.array([0.03, 0.07, 0.05])},
            q_tamp,
            posture="open",
            crouch_frac=0.30,
        )
        q_recover = self._solve_arm_pose(
            model, {"capitate_r": r_park, "capitate_l": l_park}, self._q_stand, posture="open", crouch_frac=0.0
        )
        return {
            "s2_lift_clear": q_clear,
            "s2_crouch_approach": q_hover,
            "s2_gentle_soil_tamp": q_tamp,
            "s2_retract_clear": q_retract,
            "s2_upright_recover": q_recover,
        }

    def reset(self, tonic: float = 0.05, start_time_s: float = 0.0) -> None:
        self.stage1.reset_state(start_time=float(start_time_s))
        self.s2_balance.COM_Z_DROP_M = sbq.UnweldedStandBalanceController.COM_Z_DROP_M
        self.s2_balance.reset(tonic, start_time_s)
        self._step_k = 0
        self._s2_entered = False
        self._s2_start_time = float(start_time_s)
        self._q_s2_entry = self._q_stand.copy()
        self.last_info = {}

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if not self._s2_entered:
            self.stage1.resync_from_data(model, data)
        else:
            self.s2_balance.resync_from_data(model, data)

    def capture_state(self) -> dict[str, Any]:
        return {
            "step_k": int(self._step_k),
            "s2_start_time": float(self._s2_start_time),
            "s2_entered": bool(self._s2_entered),
            "q_s2_entry": self._q_s2_entry.copy(),
            "q_cmd": self._q_cmd.copy(),
            "s2_a_prev": self.s2_balance._a_prev.copy(),
            "s2_com_y": float(self.s2_balance.COM_Y_OFFSET_M),
            "s2_com_z_drop": float(self.s2_balance.COM_Z_DROP_M),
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
        self.s2_balance.COM_Z_DROP_M = float(state["s2_com_z_drop"])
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

    def _s1_phase_at(self, step_k: int) -> tuple[str, int, int]:
        rem = max(0, int(step_k))
        for pname in wqp.PICK_PLACE_PHASE_NAMES:
            n_st = int(self._s1_phase_steps[pname])
            if rem < n_st:
                return pname, rem, n_st
            rem -= n_st
        last_p = wqp.PICK_PLACE_PHASE_NAMES[-1]
        n_last = int(self._s1_phase_steps[last_p])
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

        if k < self.s1_total_steps:
            pname, lstep, nst = self._s1_phase_at(k)
            ctrl, _ = self.stage1.step_phase(model, data, pname, lstep, nst, dt_ctrl)
            binfo = self.stage1.last_balance_info
            info = {
                "stage": "sapling_carry_seat",
                "phase": f"s1_{pname}",
                "pelvis_tilt_deg": float(binfo.get("pelvis_tilt_deg", 0.0)),
                "com_z_m": float(binfo.get("com_z_m", 0.0)),
            }
            self.last_info = info
            return ctrl, info

        if not self._s2_entered:
            self._s2_entered = True
            self._s2_start_time = float(data.time)
            self._q_s2_entry = self.topology.apply_couplings(
                data.qpos[: wqp.ANTHRO_NQ].copy(), clamp_limits=True
            )
            self._q_cmd = self._q_s2_entry.copy()
            self.s2_balance.COM_Y_OFFSET_M = float(self.stage1.stand_balance.COM_Y_OFFSET_M)
            self.s2_balance.COM_Z_DROP_M = sbq.UnweldedStandBalanceController.COM_Z_DROP_M
            self.s2_balance._a_prev[:] = np.clip(data.act[: wqp.ANTHRO_NU].copy(), 0.0, 1.0)
            self.s2_balance._start_time = float(data.time) - 1.0

        t_rel = max(0.0, float(data.time) - self._s2_start_time)
        phase_name = SAPLING_STAGE2_PHASES[-1][0]
        frac = 1.0
        for pname, t0, t1 in self._s2_bounds:
            if t_rel < t1:
                phase_name = pname
                frac = float(np.clip((t_rel - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
                break

        eff_frac = (
            min(1.0, frac / 0.68)
            if (
                self.teacher_profile in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars")
                and phase_name == "s2_gentle_soil_tamp"
            )
            else frac
        )
        s = eff_frac * eff_frac * (3.0 - 2.0 * eff_frac)
        base_drop = sbq.UnweldedStandBalanceController.COM_Z_DROP_M
        crouch_max = (
            (0.0445 if self.teacher_profile in ("nursery_v2_mars", "nursery_v3_mars") else 0.0385)
            if self._use_grav_scale
            else (0.0440 if self.stage2_high_clearance else self.CROUCH_DROP_M)
        )
        if phase_name == "s2_lift_clear":
            q_a, q_b = self._q_s2_entry, self._s2_q["s2_lift_clear"]
            crouch_drop = base_drop
        elif phase_name == "s2_crouch_approach":
            q_a, q_b = self._s2_q["s2_lift_clear"], self._s2_q["s2_crouch_approach"]
            crouch_drop = base_drop + crouch_max * s
        elif phase_name == "s2_gentle_soil_tamp":
            q_a, q_b = self._s2_q["s2_crouch_approach"], self._s2_q["s2_gentle_soil_tamp"]
            crouch_drop = base_drop + crouch_max
        elif phase_name == "s2_retract_clear":
            q_a, q_b = self._s2_q["s2_gentle_soil_tamp"], self._s2_q["s2_retract_clear"]
            crouch_drop = base_drop + (1.0 - 0.70 * s) * crouch_max
        else:
            q_a, q_b = self._s2_q["s2_retract_clear"], self._s2_q["s2_upright_recover"]
            crouch_drop = base_drop + 0.30 * (1.0 - s) * crouch_max

        if self.teacher_profile in ("nursery_v2", "nursery_v2_mars", "nursery_v3_mars") and not self._use_grav_scale:
            # Keep Earth Stage-2 COM slightly forward over mid-foot during lift-clear
            # (prevents backward +Y torso-push tip at handoff) and blend back to 0.044
            # during retract/recover so upright end pelvis tilt stays well below 8.5 deg.
            if phase_name == "s2_lift_clear":
                com_y_tgt = 0.028
                self.s2_balance.COM_Y_OFFSET_M = min(
                    float(self.s2_balance.COM_Y_OFFSET_M), 0.028
                )
                com_alpha = 0.06
            elif phase_name in ("s2_crouch_approach", "s2_gentle_soil_tamp"):
                com_y_tgt = 0.018
                com_alpha = 0.06
            else:
                com_y_tgt = 0.044
                com_alpha = 0.10
            self.s2_balance.COM_Y_OFFSET_M = (
                (1.0 - com_alpha) * float(self.s2_balance.COM_Y_OFFSET_M)
                + com_alpha * com_y_tgt
            )
        else:
            com_y_tgt = (
                -0.024
                if self._use_grav_scale
                else (
                    0.018
                    if phase_name in ("s2_crouch_approach", "s2_gentle_soil_tamp")
                    else 0.044
                )
            )
            self.s2_balance.COM_Y_OFFSET_M = (
                float(com_y_tgt)
                if self._use_grav_scale
                else (0.94 * float(self.s2_balance.COM_Y_OFFSET_M) + 0.06 * com_y_tgt)
            )
        q_target = self.topology.apply_couplings((1.0 - s) * q_a + s * q_b, clamp_limits=True)
        self._q_cmd = self.topology.apply_couplings(0.78 * self._q_cmd + 0.22 * q_target, clamp_limits=True)
        self.s2_balance.COM_Z_DROP_M = float(crouch_drop)
        self.s2_balance.q_ref[:] = self._q_cmd
        ctrl, binfo = self.s2_balance.compute_ctrl(model, data)
        info = {
            "stage": "crouch_tamp_recover",
            "phase": phase_name,
            "crouch_drop_mm": round(float(crouch_drop - base_drop) * 1000.0, 2),
            "pelvis_tilt_deg": float(binfo.get("pelvis_tilt_deg", 0.0)),
            "com_z_m": float(binfo.get("com_z_m", 0.0)),
        }
        self.last_info = info
        return ctrl, info


def run_sapling_planting_trial(
    trial: SaplingPlantingTrialSpec,
    *,
    frame_skip: int = 5,
    capture_frames: list[dict[str, Any]] | None = None,
    capture_times_s: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Run one floating-base Milestone 23 Track B sapling planting trial."""
    spec, scene_meta = build_sapling_planting_scene_spec(
        gravity_g=trial.gravity_g,
        covering=trial.covering,
        sapling_mass_scale=trial.sapling_mass_scale,
        sapling_dx_m=trial.sapling_dx_m,
        sapling_dy_m=trial.sapling_dy_m,
        cavity_blocked=trial.cavity_blocked,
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
        tether_slack_m=0.30,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering=trial.covering,
        gravity_g=trial.gravity_g,
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.reset()

    topology = wqp.build_coupling_topology()
    ctrl_obj: UnweldedSaplingPlantingController | None = None
    if trial.mode == "qp_planting":
        ctrl_obj = UnweldedSaplingPlantingController(
            model,
            topology,
            data_ref=data,
            covering=trial.covering,
            gravity_g=trial.gravity_g,
            stage2_high_clearance=trial.stage2_high_clearance,
            teacher_profile=trial.teacher_profile,
        )
        ctrl_obj.reset(0.05, 0.0)

    dt_sub = float(model.opt.timestep)
    dt_ctrl = dt_sub * int(frame_skip)
    if trial.duration_s is not None:
        total_ctrl_steps = max(1, int(round(float(trial.duration_s) / dt_ctrl)))
    elif ctrl_obj is not None:
        total_ctrl_steps = int(ctrl_obj.total_steps) + 30
    else:
        total_ctrl_steps = 220

    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    sap_bid = int(model.body(SAPLING_BODY_NAME).id)
    cav_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PLANTER_CAVITY_SITE))
    pot_gids = sapling_pot_geom_ids(model)
    tamp_l_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TAMP_PAD_L_GEOM))
    tamp_r_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TAMP_PAD_R_GEOM))
    hand_bids = frozenset(
        int(model.body(nm).id)
        for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
    )

    cav_target_xy = data.site_xpos[cav_sid][:2].copy()
    init_pelvis_z = float(data.body(pelvis_id).xpos[2])
    sap_z0 = float(data.body(sap_bid).xpos[2])
    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z

    push_vec = np.asarray(trial.push_force_n, dtype=np.float64)
    has_push = bool(float(wqp._det_norm(push_vec)) > 1e-6 and float(trial.push_duration_s) > 0.0)
    push_t0 = float(trial.push_start_s)
    push_t1 = push_t0 + float(trial.push_duration_s)

    fbuf = np.zeros(6, dtype=np.float64)
    max_sap_lift_mm = 0.0
    sap_floor_drop = False
    peak_rootball_force_n = 0.0
    peak_tamp_force_n = 0.0
    tamp_contact_substeps_l = 0
    tamp_contact_substeps_r = 0
    min_pelvis_z = init_pelvis_z
    min_s2_pelvis_z = init_pelvis_z
    max_pelvis_tilt = 0.0
    nan_free = True
    pending_caps = sorted(float(t) for t in capture_times_s)
    cap_idx = 0

    for k in range(total_ctrl_steps):
        if ctrl_obj is not None:
            u, info = ctrl_obj.compute_ctrl(model, data, ctrl_step=k, dt_ctrl=dt_ctrl)
            phase_label = str(info.get("phase", ""))
            in_stage2 = bool(info.get("stage") == "crouch_tamp_recover")
        else:
            u = np.full(wqp.ANTHRO_NU, 0.05, dtype=np.float64)
            phase_label = "tonic_limp"
            in_stage2 = False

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
            if in_stage2 and pz < min_s2_pelvis_z:
                min_s2_pelvis_z = pz
            tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
            if tilt > max_pelvis_tilt:
                max_pelvis_tilt = tilt

            s_pos = data.body(sap_bid).xpos
            lift_mm = (float(s_pos[2]) - sap_z0) * 1000.0
            if lift_mm > max_sap_lift_mm:
                max_sap_lift_mm = lift_mm
            if float(s_pos[2]) < wb_z - 0.12:
                sap_floor_drop = True

            rb_f = 0.0
            tamp_l_hit = False
            tamp_r_hit = False
            tamp_f = 0.0
            for ci in range(int(data.ncon)):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                if (g1 in pot_gids and b2 in hand_bids) or (g2 in pot_gids and b1 in hand_bids):
                    mujoco.mj_contactForce(model, data, ci, fbuf)
                    rb_f += float(wqp._det_norm(fbuf[:3]))
                if in_stage2 and (
                    (g1 == tamp_l_gid and b2 in hand_bids) or (g2 == tamp_l_gid and b1 in hand_bids)
                ):
                    mujoco.mj_contactForce(model, data, ci, fbuf)
                    fn = float(wqp._det_norm(fbuf[:3]))
                    if fn > 0.5:
                        tamp_l_hit = True
                        tamp_f += fn
                if in_stage2 and (
                    (g1 == tamp_r_gid and b2 in hand_bids) or (g2 == tamp_r_gid and b1 in hand_bids)
                ):
                    mujoco.mj_contactForce(model, data, ci, fbuf)
                    fn = float(wqp._det_norm(fbuf[:3]))
                    if fn > 0.5:
                        tamp_r_hit = True
                        tamp_f += fn
            if rb_f > peak_rootball_force_n:
                peak_rootball_force_n = rb_f
            if tamp_l_hit:
                tamp_contact_substeps_l += 1
            if tamp_r_hit:
                tamp_contact_substeps_r += 1
            if tamp_f > peak_tamp_force_n:
                peak_tamp_force_n = tamp_f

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
    sap_end = data.body(sap_bid).xpos.copy()
    sap_xmat = data.body(sap_bid).xmat.reshape(3, 3)
    stem_upright_cos = float(sap_xmat[2, 2])
    cavity_xy_err_mm = (
        math.hypot(
            float(sap_end[0] - cav_target_xy[0]),
            float(sap_end[1] - cav_target_xy[1]),
        )
        * 1000.0
    )
    cavity_z_err_mm = abs(float(sap_end[2]) - (wb_z + PLANTER_BASE_THICKNESS_M)) * 1000.0
    end_pelvis_z = float(data.body(pelvis_id).xpos[2]) if nan_free else 0.0
    crouch_drop_mm = max(0.0, (init_pelvis_z - min_s2_pelvis_z) * 1000.0)
    upright_recovery_err_mm = abs(end_pelvis_z - init_pelvis_z) * 1000.0
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id) if nan_free else 999.0
    peak_tether_n = float(rig_summary["tether_peak_tension_n"])
    non_rubber_contacts = int(rig_summary["non_rubber_floor_contacts"])

    failures: list[str] = []
    if not nan_free:
        failures.append("nonfinite_state")
    if sap_floor_drop:
        failures.append("sapling_dropped_to_floor")
    if max_sap_lift_mm < 50.0:
        failures.append("sapling_insufficient_lift")
    if cavity_xy_err_mm > 36.0:
        failures.append("sapling_outside_planter_cavity")
    if cavity_z_err_mm > 18.0:
        failures.append("sapling_not_seated_on_soil_bed")
    if stem_upright_cos < 0.96:
        failures.append("sapling_stem_tilt_below_0p96")
    if peak_rootball_force_n > 85.0:
        failures.append("rootball_crush_force_exceeded")
    if tamp_contact_substeps_l == 0 or tamp_contact_substeps_r == 0:
        failures.append("bilateral_soil_tamp_contact_missing")
    if peak_tamp_force_n > 80.0:
        failures.append("soil_tamp_force_excessive")
    if crouch_drop_mm < 12.0:
        failures.append("crouch_lowering_not_observed")
    if upright_recovery_err_mm > 22.0:
        failures.append("upright_recovery_incomplete")
    if min_pelvis_z < 0.78:
        failures.append("robot_pelvis_collapse")
    if end_tilt > 8.5:
        failures.append("robot_end_tilt_above_limit")
    if peak_tether_n > 1.0:
        failures.append("tether_engaged_during_nominal_planting")
    if trial.covering == "elastomer_rubber" and non_rubber_contacts > 0:
        failures.append("non_rubber_floor_contact")

    passed = bool(not failures)
    tether_arrested = bool(
        rig_summary["tether_arrest_engaged"] and min_pelvis_z >= 0.60
    )
    expectation_met = (
        passed
        if trial.expect_pass
        else (not passed and (not trial.expect_tether_arrest or tether_arrested))
    )

    return {
        "schema": SAPLING_PLANTING_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_cutting_used": WOOD_CUTTING_USED,
        "non_destructive_stewardship": NON_DESTRUCTIVE_STEWARDSHIP,
        "name": trial.name,
        "mode": trial.mode,
        "teacher_profile": resolve_sapling_teacher_profile(trial.teacher_profile),
        "gravity_g": float(trial.gravity_g),
        "covering": str(trial.covering),
        "sapling_mass_scale": round(float(trial.sapling_mass_scale), 4),
        "cavity_blocked": bool(trial.cavity_blocked),
        "expect_pass": bool(trial.expect_pass),
        "passed": passed,
        "expectation_met": bool(expectation_met),
        "failure_reasons": failures,
        "sim_time_s": round(float(data.time), 4),
        "nan_free": nan_free,
        "max_sapling_lift_mm": round(max_sap_lift_mm, 3),
        "cavity_xy_err_mm": round(cavity_xy_err_mm, 3),
        "cavity_z_err_mm": round(cavity_z_err_mm, 3),
        "stem_upright_cos": round(stem_upright_cos, 5),
        "sapling_floor_drop": bool(sap_floor_drop),
        "peak_rootball_hand_force_n": round(peak_rootball_force_n, 3),
        "tamp_contact_substeps_l": int(tamp_contact_substeps_l),
        "tamp_contact_substeps_r": int(tamp_contact_substeps_r),
        "peak_tamp_force_n": round(peak_tamp_force_n, 3),
        "crouch_drop_mm": round(crouch_drop_mm, 3),
        "upright_recovery_err_mm": round(upright_recovery_err_mm, 3),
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


def default_sapling_planting_suite_trials(
    *,
    scene_layout: str = DEFAULT_SAPLING_SCENE_LAYOUT,
    teacher_profile: str = DEFAULT_SAPLING_TEACHER_PROFILE,
) -> tuple[SaplingPlantingTrialSpec, ...]:
    """Canonical Milestone 23 Track B non-destructive sapling planting suite."""
    layout_name = resolve_sapling_scene_layout(scene_layout).name
    profile_name = resolve_sapling_teacher_profile(teacher_profile)
    return (
        SaplingPlantingTrialSpec(
            name="nominal_earth_sapling_plant",
            gravity_g=1.0,
            covering="elastomer_rubber",
            scene_layout=layout_name,
            teacher_profile=profile_name,
        ),
        SaplingPlantingTrialSpec(
            name="perturbed_xy_and_wet_rootball",
            gravity_g=1.0,
            covering="elastomer_rubber",
            sapling_mass_scale=1.15,
            sapling_dx_m=0.002,
            sapling_dy_m=-0.002,
            scene_layout=layout_name,
            teacher_profile=profile_name,
        ),
        SaplingPlantingTrialSpec(
            name="mars_greenhouse_0p378g_sapling_plant",
            gravity_g=0.378,
            covering="printed_polymer",
            scene_layout=layout_name,
            teacher_profile=profile_name,
        ),
        SaplingPlantingTrialSpec(
            name="mid_tamp_torso_nudge_recovery",
            gravity_g=1.0,
            covering="elastomer_rubber",
            push_force_n=(30.0, 0.0, 0.0),
            push_start_s=11.40,
            push_duration_s=0.15,
            scene_layout=layout_name,
            teacher_profile=profile_name,
        ),
        SaplingPlantingTrialSpec(
            name="fail_closed_tonic_limp_collapse",
            gravity_g=1.0,
            covering="elastomer_rubber",
            mode="tonic_limp",
            duration_s=1.80,
            expect_pass=False,
            expect_tether_arrest=True,
            scene_layout=layout_name,
            teacher_profile=profile_name,
        ),
        SaplingPlantingTrialSpec(
            name="fail_closed_blocked_cavity_reject",
            gravity_g=1.0,
            covering="elastomer_rubber",
            cavity_blocked=True,
            expect_pass=False,
            expect_tether_arrest=False,
            scene_layout=layout_name,
            teacher_profile=profile_name,
        ),
    )


def run_sapling_planting_suite(
    trials: tuple[SaplingPlantingTrialSpec, ...] | None = None,
    *,
    scene_layout: str = DEFAULT_SAPLING_SCENE_LAYOUT,
    teacher_profile: str = DEFAULT_SAPLING_TEACHER_PROFILE,
) -> dict[str, Any]:
    """Execute the full Milestone 23 Track B non-destructive sapling planting suite."""
    trial_list = (
        default_sapling_planting_suite_trials(
            scene_layout=scene_layout,
            teacher_profile=teacher_profile,
        )
        if trials is None
        else trials
    )
    results = [run_sapling_planting_trial(t) for t in trial_list]
    passed_count = sum(1 for r in results if r["expectation_met"])
    return {
        "schema": SAPLING_PLANTING_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_cutting_used": WOOD_CUTTING_USED,
        "non_destructive_stewardship": NON_DESTRUCTIVE_STEWARDSHIP,
        "deferred_coverings": dict(DEFERRED_COVERINGS),
        "scene_layout": resolve_sapling_scene_layout(scene_layout).name,
        "teacher_profile": resolve_sapling_teacher_profile(teacher_profile),
        "passed": bool(passed_count == len(results)),
        "passed_trials": int(passed_count),
        "total_trials": int(len(results)),
        "trials": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Milestone 23 Track B non-destructive sapling planting harness/suite."
    )
    parser.add_argument("--mode", choices=("nominal", "suite"), default="suite")
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--covering", type=str, default="elastomer_rubber")
    parser.add_argument(
        "--scene-layout",
        choices=tuple(SAPLING_SCENE_LAYOUTS.keys()),
        default=DEFAULT_SAPLING_SCENE_LAYOUT,
    )
    parser.add_argument(
        "--teacher-profile",
        choices=VALID_SAPLING_TEACHER_PROFILES,
        default=DEFAULT_SAPLING_TEACHER_PROFILE,
    )
    args = parser.parse_args(argv)

    if args.mode == "nominal":
        payload = run_sapling_planting_trial(
            SaplingPlantingTrialSpec(
                name="nominal_cli",
                gravity_g=args.gravity_g,
                covering=args.covering,
                scene_layout=args.scene_layout,
                teacher_profile=args.teacher_profile,
            )
        )
    else:
        payload = run_sapling_planting_suite(
            scene_layout=args.scene_layout,
            teacher_profile=args.teacher_profile,
        )

    print(json.dumps(payload, indent=2))
    return 0 if payload.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
