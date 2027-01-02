#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Shared simulation-only SafetyHarnessRig for Milestone 21 sports pilots.

Provides composable, non-mutating MuJoCo ``MjSpec`` attachments and live
telemetry monitors for:

1. Overhead fall-arrest gantry tether (limited damped spatial tendon with a
   calibrated slack deadband so normal upright play sees exact ``0.0 N`` tether
   tension while falls are arrested above ``0.60 m`` pelvis height).
2. Forearm and palm tennis racket anchor (``0.30 kg`` composite racket mounted
   via compliant ``radius_r`` cuff + ``thirdmc_r`` palm welds with live load,
   release, and court-scrape clearance monitoring).
3. Court surface protection (``elastomer_rubber`` non-marking sole physics
   overlay with live tangential court shear and non-rubber floor contact
   auditing).
4. Simulation-only software envelope monitor (joint speed, NaN/Inf, tether
   arrest, racket release, and court-scrape flags).

All artifacts and checks are strictly simulation-only
(``simulation_only: true``, ``physical_operation_authorized: false``,
``manufacturing_release: false``, ``protective_functions_qualified: false``,
``BG-001..015`` UNRESOLVED) and never substitute for hardware safety
qualification.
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

from tools.anthro import (  # noqa: E402
    compose_anthro_scene,
    env_covering_suite as ecs,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)

SAFETY_RIG_SCHEMA = "humanoid-robotics/safety-harness-rig-trial/1"
SAFETY_RIG_SUITE_SCHEMA = "humanoid-robotics/safety-harness-rig-suite/1"

GANTRY_ANCHOR_SITE = "safety_gantry_anchor_site"
DORSAL_HARNESS_SITE = "safety_harness_dorsal_site"
OVERHEAD_TETHER_NAME = "safety_overhead_tether"

RACKET_BODY_NAME = "safety_tennis_racket"
RACKET_STRINGBED_GEOM = "racket_stringbed_coll"
RACKET_FRAME_GEOM = "racket_frame_ring_coll"
RACKET_HANDLE_SITE = "racket_handle_anchor_site"
RACKET_CUFF_SITE = "racket_cuff_anchor_site"
RACKET_HEAD_SITE = "racket_head_center_site"
RACKET_TIP_SITE = "racket_tip_site"
RACKET_PALM_WELD = "racket_palm_weld"
RACKET_CUFF_WELD = "racket_forearm_cuff_weld"

# Canonical standing geometry reference (keyframe 0: pelvis=[-0.025, 0.1, 0.9455],
# torso=[-0.025, 0.204, 1.0567]). Dorsal harness site in torso frame:
# torso local +X = world -Y, local +Y = world +Z, local +Z = world -X.
DORSAL_SITE_LOCAL_POS: tuple[float, float, float] = (-0.075, 0.30, 0.0)
DEFAULT_GANTRY_POS: tuple[float, float, float] = (-0.025, 0.204, 3.60)
DEFAULT_TETHER_SLACK_M: float = 0.24


@dataclass(frozen=True)
class SafetyHarnessConfig:
    """Configuration for the composable simulation-only safety harness rig."""

    enable_tether: bool = True
    gantry_anchor_xyz: tuple[float, float, float] = DEFAULT_GANTRY_POS
    tether_slack_m: float = DEFAULT_TETHER_SLACK_M
    tether_solref: tuple[float, float] = (0.09, 1.2)
    tether_solimp: tuple[float, float, float] = (0.88, 0.95, 0.002)
    enable_racket_anchor: bool = False
    racket_weld_enabled: bool = True
    court_protection: bool = True
    court_covering: str = "elastomer_rubber"
    gravity_g: float = 1.0
    max_joint_vel_rads: float = 28.0
    max_racket_cuff_force_n: float = 450.0
    max_racket_palm_offset_mm: float = 25.0
    min_arrest_pelvis_z_m: float = 0.60


def _compute_canonical_dorsal_world_pos() -> np.ndarray:
    """Return canonical standing world position of the dorsal torso harness site."""
    # torso xpos = [-0.025, 0.204, 1.0567]; local (-0.075, 0.30, 0.0) maps to
    # world (dx=0.0, dy=+0.075, dz=+0.30) -> [-0.025, 0.279, 1.3567].
    return np.array([-0.025, 0.279, 1.3567], dtype=np.float64)


def attach_safety_harness_rig(
    spec: mujoco.MjSpec,
    config: SafetyHarnessConfig | None = None,
) -> dict[str, Any]:
    """Attach overhead fall-arrest tether, optional forearm racket anchor, and court mask.

    Modifies ``spec`` in-memory without touching canonical files under
    ``robots/anthro-01/model/``. Floor ``conaffinity`` is updated to ``7``
    (humanoid=1 | ball=2 | racket=4) so racket-to-floor scrape contacts are
    always physically simulated and never masked.
    """
    cfg = config if config is not None else SafetyHarnessConfig()
    if cfg.court_covering == "bioprinted_skin":
        raise ValueError(
            "bioprinted_skin is deferred pending bioprinting-workbench progress"
        )

    # Ensure floor collides with humanoid (1), balls (2), and racket (4).
    for geom in spec.worldbody.geoms:
        if geom.name == "floor":
            geom.contype = 1
            geom.conaffinity = 7
            break

    meta: dict[str, Any] = {
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "enable_tether": bool(cfg.enable_tether),
        "enable_racket_anchor": bool(cfg.enable_racket_anchor),
        "racket_weld_enabled": bool(cfg.racket_weld_enabled),
        "court_protection": bool(cfg.court_protection),
        "court_covering": str(cfg.court_covering),
        "gravity_g": float(cfg.gravity_g),
    }

    if abs(float(cfg.gravity_g) - 1.0) > 1e-9:
        spec.option.gravity = [0.0, 0.0, -9.81 * float(cfg.gravity_g)]

    torso_body = spec.body("torso")
    if torso_body is None:
        raise RuntimeError("Anthro-01 spec missing 'torso' body")

    # Always add visual harness vest strap & dorsal site on torso when tether enabled.
    gx, gy, gz = (float(v) for v in cfg.gantry_anchor_xyz)
    dorsal_w = _compute_canonical_dorsal_world_pos()
    rest_len = float(
        math.sqrt(
            (gx - dorsal_w[0]) ** 2
            + (gy - dorsal_w[1]) ** 2
            + (gz - dorsal_w[2]) ** 2
        )
    )
    tether_max_len = rest_len + max(0.05, float(cfg.tether_slack_m))
    meta["tether_rest_length_m"] = round(rest_len, 4)
    meta["tether_max_length_m"] = round(tether_max_len, 4)

    if cfg.enable_tether:
        dorsal_site = torso_body.add_site()
        dorsal_site.name = DORSAL_HARNESS_SITE
        dorsal_site.pos = list(DORSAL_SITE_LOCAL_POS)
        dorsal_site.size = [0.022, 0.022, 0.022]
        dorsal_site.rgba = [0.95, 0.65, 0.10, 0.95]

        # Visual overhead gantry rail + anchor point (non-colliding).
        gantry_beam = spec.worldbody.add_geom()
        gantry_beam.name = "safety_gantry_rail_visual"
        gantry_beam.type = mujoco.mjtGeom.mjGEOM_BOX
        gantry_beam.pos = [gx, gy, gz + 0.06]
        gantry_beam.size = [2.6, 0.05, 0.05]
        gantry_beam.contype = 0
        gantry_beam.conaffinity = 0
        gantry_beam.group = 2
        gantry_beam.rgba = [0.22, 0.25, 0.30, 0.85]

        gantry_site = spec.worldbody.add_site()
        gantry_site.name = GANTRY_ANCHOR_SITE
        gantry_site.pos = [gx, gy, gz]
        gantry_site.size = [0.035, 0.035, 0.035]
        gantry_site.rgba = [0.95, 0.65, 0.10, 0.95]

        tether = spec.add_tendon()
        tether.name = OVERHEAD_TETHER_NAME
        tether.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        tether.range = [0.0, tether_max_len]
        tether.solref_limit = [float(cfg.tether_solref[0]), float(cfg.tether_solref[1])]
        tether.solimp_limit = [
            float(cfg.tether_solimp[0]),
            float(cfg.tether_solimp[1]),
            float(cfg.tether_solimp[2]),
            0.5,
            2.0,
        ]
        tether.width = 0.008
        tether.rgba = [0.95, 0.72, 0.15, 0.90]
        tether.wrap_site(GANTRY_ANCHOR_SITE)
        tether.wrap_site(DORSAL_HARNESS_SITE)

    if cfg.enable_racket_anchor:
        thirdmc_r = spec.body("thirdmc_r")
        radius_r = spec.body("radius_r")
        if thirdmc_r is None or radius_r is None:
            raise RuntimeError("Anthro-01 spec missing right hand/forearm bodies")

        # Visual compliant cuff on right forearm (non-colliding).
        cuff_vis = radius_r.add_geom()
        cuff_vis.name = "racket_forearm_cuff_visual"
        cuff_vis.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        cuff_vis.pos = [0.0, -0.17, 0.0]
        cuff_vis.quat = [0.7071068, 0.7071068, 0.0, 0.0]
        cuff_vis.size = [0.038, 0.035, 0.0]
        cuff_vis.contype = 0
        cuff_vis.conaffinity = 0
        cuff_vis.group = 2
        cuff_vis.rgba = [0.12, 0.55, 0.85, 0.92]

        # Reference sites on right hand & forearm for cuff/grip offset readout.
        palm_ref = thirdmc_r.add_site()
        palm_ref.name = "right_palm_racket_ref_site"
        palm_ref.pos = [0.02, -0.02, 0.0]
        palm_ref.size = [0.01, 0.01, 0.01]
        palm_ref.rgba = [0.15, 0.85, 0.35, 0.8]

        # 0.30 kg composite tennis racket freejoint body positioned at right palm
        # in canonical standing pose (thirdmc_r ~ [-0.297, 0.169, 0.830]),
        # extending forward (-Y in world = +X in racket frame so stringbed face
        # normal aligns cleanly with forehand/backhand swing planes).
        racket = spec.worldbody.add_body()
        racket.name = RACKET_BODY_NAME
        racket.pos = [-0.297, 0.149, 0.815]
        # Identity quat at spawn: racket +X = world +X, -Y = forward along shaft!
        # Shaft extends along racket -Y from 0.0 (butt/palm) to -0.68 m (tip).
        # Stringbed face normal along racket +X / -X (lateral swing hits ball along -Y
        # when forearm points sideways/forward during groundstroke!).
        racket.quat = [1.0, 0.0, 0.0, 0.0]
        r_fj = racket.add_freejoint()
        r_fj.name = "racket_freejoint"

        # Handle grip (0.04 kg, non-colliding with humanoid via contype=4, conaffinity=0).
        handle = racket.add_geom()
        handle.name = "racket_handle_geom"
        handle.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        handle.fromto = [0.0, 0.04, 0.0, 0.0, -0.18, 0.0]
        handle.size = [0.016, 0.0, 0.0]
        handle.mass = 0.08
        handle.contype = 4
        handle.conaffinity = 0
        handle.group = 2
        handle.rgba = [0.12, 0.13, 0.15, 1.0]

        # Throat/shaft bridge (0.07 kg).
        throat = racket.add_geom()
        throat.name = "racket_throat_geom"
        throat.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        throat.fromto = [0.0, -0.18, 0.0, 0.0, -0.34, 0.0]
        throat.size = [0.012, 0.0, 0.0]
        throat.mass = 0.07
        throat.contype = 4
        throat.conaffinity = 0
        throat.group = 2
        throat.rgba = [0.18, 0.45, 0.82, 1.0]

        # Stringbed paddle collider (0.15 kg total head + stringbed):
        # 0.28 m long (-0.34..-0.62 m) x 0.24 m tall (Z: +/-0.12 m) x 0.024 m thick
        # (X: +/-0.012 m, generous thickness prevents high-speed tunneling at dt=0.001).
        # Calibrated bouncy contact solref for crisp racket return.
        sbed = racket.add_geom()
        sbed.name = RACKET_STRINGBED_GEOM
        sbed.type = mujoco.mjtGeom.mjGEOM_BOX
        sbed.pos = [0.0, -0.48, 0.0]
        sbed.size = [0.014, 0.145, 0.125]
        sbed.mass = 0.15
        sbed.contype = 4
        sbed.conaffinity = 0
        sbed.priority = 3
        sbed.friction = [0.35, 0.005, 0.0001]
        sbed.solref = [-28000.0, -8.0]
        sbed.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        sbed.group = 2
        sbed.rgba = [0.92, 0.90, 0.25, 0.88]

        # Outer composite rim border (non-colliding visual accent; sbed carries
        # collision with floor & ball so floor-scrape checks stay exact).
        rim_top = racket.add_geom()
        rim_top.name = RACKET_FRAME_GEOM
        rim_top.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        rim_top.fromto = [0.0, -0.34, 0.128, 0.0, -0.62, 0.128]
        rim_top.size = [0.010, 0.0, 0.0]
        rim_top.mass = 0.0
        rim_top.contype = 0
        rim_top.conaffinity = 0
        rim_top.group = 2
        rim_top.rgba = [0.10, 0.12, 0.16, 1.0]

        rim_bot = racket.add_geom()
        rim_bot.name = "racket_frame_bot_vis"
        rim_bot.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        rim_bot.fromto = [0.0, -0.34, -0.128, 0.0, -0.62, -0.128]
        rim_bot.size = [0.010, 0.0, 0.0]
        rim_bot.mass = 0.0
        rim_bot.contype = 0
        rim_bot.conaffinity = 0
        rim_bot.group = 2
        rim_bot.rgba = [0.10, 0.12, 0.16, 1.0]

        h_site = racket.add_site()
        h_site.name = RACKET_HANDLE_SITE
        h_site.pos = [0.0, 0.0, 0.0]
        h_site.size = [0.012, 0.012, 0.012]
        h_site.rgba = [0.15, 0.85, 0.35, 0.85]

        head_site = racket.add_site()
        head_site.name = RACKET_HEAD_SITE
        head_site.pos = [0.0, -0.48, 0.0]
        head_site.size = [0.018, 0.018, 0.018]
        head_site.rgba = [0.95, 0.30, 0.15, 0.85]

        tip_site = racket.add_site()
        tip_site.name = RACKET_TIP_SITE
        tip_site.pos = [0.0, -0.635, 0.0]
        tip_site.size = [0.014, 0.014, 0.014]
        tip_site.rgba = [0.95, 0.80, 0.10, 0.85]

        if cfg.racket_weld_enabled:
            # Weld racket handle to right palm (thirdmc_r) + compliant forearm cuff
            # stabilization on radius_r. Relative pose computed automatically by
            # MuJoCo from initial spawn pose when relpose is left default, OR set
            # explicitly from canonical frame alignment below.
            eq_palm = spec.add_equality()
            eq_palm.name = RACKET_PALM_WELD
            eq_palm.type = mujoco.mjtEq.mjEQ_WELD
            eq_palm.objtype = mujoco.mjtObj.mjOBJ_BODY
            eq_palm.name1 = "thirdmc_r"
            eq_palm.name2 = RACKET_BODY_NAME
            eq_palm.solref = [0.006, 1.0]
            eq_palm.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

            eq_cuff = spec.add_equality()
            eq_cuff.name = RACKET_CUFF_WELD
            eq_cuff.type = mujoco.mjtEq.mjEQ_WELD
            eq_cuff.objtype = mujoco.mjtObj.mjOBJ_BODY
            eq_cuff.name1 = "radius_r"
            eq_cuff.name2 = RACKET_BODY_NAME
            eq_cuff.solref = [0.015, 1.0]
            eq_cuff.solimp = [0.85, 0.95, 0.002, 0.5, 2.0]

        # Extend existing keyframe 0 (stand_neutral) with the 7 racket freejoint coords.
        for key in spec.keys:
            if key.name == "stand_neutral":
                q_ext = list(key.qpos) + [-0.297, 0.149, 0.815, 1.0, 0.0, 0.0, 0.0]
                key.qpos = q_ext
                break

        meta["racket_mass_kg"] = 0.30

    return meta


def apply_safety_rig_runtime(
    model: mujoco.MjModel,
    config: SafetyHarnessConfig | None = None,
) -> dict[str, Any]:
    """Apply compiled-model court protection and weld alignment for the safety rig."""
    cfg = config if config is not None else SafetyHarnessConfig()
    out: dict[str, Any] = {
        "court_protection_applied": False,
        "covering_meta": None,
    }
    if cfg.court_protection:
        cov_meta = ecs.apply_non_bio_covering_and_gravity(
            model,
            covering=cfg.court_covering,
            gravity_g=cfg.gravity_g,
        )
        out["court_protection_applied"] = True
        out["covering_meta"] = cov_meta
    elif abs(float(cfg.gravity_g) - 1.0) > 1e-9:
        model.opt.gravity[2] = -9.81 * float(cfg.gravity_g)

    # Re-align racket weld eq_data relpose to keyframe 0 (stand_neutral) so the
    # racket starts with zero preload relative to thirdmc_r and radius_r.
    if cfg.enable_racket_anchor and cfg.racket_weld_enabled and model.nkey > 0:
        d_kf = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, d_kf, 0)
        mujoco.mj_forward(model, d_kf)
        racket_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, RACKET_BODY_NAME))
        for eq_name, parent_name in (
            (RACKET_PALM_WELD, "thirdmc_r"),
            (RACKET_CUFF_WELD, "radius_r"),
        ):
            eq_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name))
            p_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, parent_name))
            if eq_id >= 0 and p_bid >= 0 and racket_bid >= 0:
                p_pos = d_kf.body(p_bid).xpos.copy()
                p_quat = d_kf.body(p_bid).xquat.copy()
                r_pos = d_kf.body(racket_bid).xpos.copy()
                r_quat = d_kf.body(racket_bid).xquat.copy()
                # relpos in body1 (parent) frame, relquat = conj(q1) * q2
                p_qinv = np.zeros(4, dtype=np.float64)
                mujoco.mju_negQuat(p_qinv, p_quat)
                diff_w = r_pos - p_pos
                rel_pos = np.zeros(3, dtype=np.float64)
                mujoco.mju_rotVecQuat(rel_pos, diff_w, p_qinv)
                rel_quat = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(rel_quat, p_qinv, r_quat)
                # MuJoCo weld eq_data: [anchor1(3), relpos(3), relquat(4), torquescale(1)]
                model.eq_data[eq_id, 0:3] = 0.0
                model.eq_data[eq_id, 3:6] = rel_pos
                model.eq_data[eq_id, 6:10] = rel_quat
                model.eq_data[eq_id, 10] = 1.0

    return out


class SafetyRigMonitor:
    """Real-time physics monitor for overhead tether, court shear, racket cuff, and E-stop."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: SafetyHarnessConfig | None = None,
    ) -> None:
        self.config = config if config is not None else SafetyHarnessConfig()
        self.pelvis_id = int(model.body("pelvis").id)
        self.full_body_id = int(model.body("Full Body").id)
        self.floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        self.tether_tid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, OVERHEAD_TETHER_NAME)
        )
        self.tether_max_len = (
            float(model.tendon_range[self.tether_tid, 1]) if self.tether_tid >= 0 else 0.0
        )
        self.racket_bid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, RACKET_BODY_NAME)
        )
        self.racket_sbed_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_STRINGBED_GEOM)
        )
        self.racket_handle_sid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, RACKET_HANDLE_SITE)
        )
        self.palm_ref_sid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm_racket_ref_site")
        )
        self.racket_tip_sid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, RACKET_TIP_SITE)
        )
        self.racket_head_sid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, RACKET_HEAD_SITE)
        )
        self.palm_eq_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, RACKET_PALM_WELD)
        )
        self.cuff_eq_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, RACKET_CUFF_WELD)
        )

        # Allowed rubber foot-sole bodies for floor contact (non-marking soles).
        self.rubber_foot_bodies: frozenset[int] = frozenset(
            int(model.body(name).id)
            for name in ("calcn_r", "toes_r", "calcn_l", "toes_l")
        )
        self.racket_geom_ids: frozenset[int] = frozenset(
            gid
            for gid in range(int(model.ngeom))
            if self.racket_bid >= 0 and int(model.geom_bodyid[gid]) == self.racket_bid
        )
        self.humanoid_bodies: frozenset[int] = frozenset(range(1, min(104, int(model.nbody))))
        # Major skeletal DOFs (legs, trunk, shoulders, elbows, wrists) exclude
        # low-inertia distal finger phalanges that transiently flick during
        # high-speed ball impacts so E-stop monitors true skeletal runaway.
        self._major_dof_indices: np.ndarray = np.array(
            [
                d
                for d in range(6, min(int(model.nv), wqp.ANTHRO_NV))
                if not any(
                    tok in (mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_JOINT), int(model.dof_jntid[d])) or "")
                    for tok in ("mcp", "pm", "md", "cmc", "mp", "ip")
                )
            ],
            dtype=np.int32,
        )

        self._fbuf = np.zeros(6, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.tether_peak_tension_n: float = 0.0
        self.tether_impulse_ns: float = 0.0
        self.tether_arrest_engaged: bool = False
        self.court_peak_shear_n: float = 0.0
        self.court_shear_impulse_ns: float = 0.0
        self.non_rubber_floor_contacts: int = 0
        self.racket_floor_scrapes: int = 0
        self.racket_min_floor_clearance_mm: float = math.inf
        self.racket_peak_cuff_force_n: float = 0.0
        self.racket_max_palm_offset_mm: float = 0.0
        self.racket_released: bool = False
        self.min_pelvis_z_m: float = math.inf
        self.max_joint_vel_rads: float = 0.0
        self.max_major_joint_vel_rads: float = 0.0
        self.nan_free: bool = True
        self.e_stop_triggered: bool = False
        self.e_stop_reason: str | None = None
        self.last_step: dict[str, Any] = {}

    def sample_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
        """Sample all safety rig sensors on one physics substep."""
        dt = float(model.opt.timestep)
        if not wqp.pick_place_state_is_finite(data):
            self.nan_free = False
            self.e_stop_triggered = True
            self.e_stop_reason = "non_finite_state"
            return {"nan_free": False, "e_stop_triggered": True}

        pel_z = float(data.body(self.pelvis_id).xpos[2])
        self.min_pelvis_z_m = min(self.min_pelvis_z_m, pel_z)

        # Peak internal joint speed (all DOFs reported; major skeletal DOFs drive E-stop).
        nv_end = min(int(model.nv), wqp.ANTHRO_NV)
        if nv_end > 6:
            jvel_max = float(np.max(np.abs(data.qvel[6:nv_end])))
            self.max_joint_vel_rads = max(self.max_joint_vel_rads, jvel_max)
            major_max = (
                float(np.max(np.abs(data.qvel[self._major_dof_indices])))
                if len(self._major_dof_indices) > 0
                else jvel_max
            )
            self.max_major_joint_vel_rads = max(self.max_major_joint_vel_rads, major_max)
            if major_max > self.config.max_joint_vel_rads and not self.e_stop_triggered:
                self.e_stop_triggered = True
                self.e_stop_reason = "joint_velocity_limit_exceeded"

        # 1. Overhead tether length and tension from active tendon limit constraint.
        ten_len = 0.0
        ten_tension = 0.0
        if self.tether_tid >= 0:
            ten_len = float(data.ten_length[self.tether_tid])
            for idx in range(int(data.nefc)):
                if (
                    int(data.efc_type[idx]) == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON)
                    and int(data.efc_id[idx]) == self.tether_tid
                ):
                    ten_tension += abs(float(data.efc_force[idx]))
            if ten_tension > 1.0:
                self.tether_arrest_engaged = True
            self.tether_peak_tension_n = max(self.tether_peak_tension_n, ten_tension)
            self.tether_impulse_ns += ten_tension * dt

        # 2. Court floor contacts: tangential shear on rubber soles + non-rubber scuff audit.
        shear_n = 0.0
        non_rubber_now = 0
        racket_scrape_now = 0
        for cid in range(int(data.ncon)):
            con = data.contact[cid]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 != self.floor_gid and g2 != self.floor_gid:
                continue
            other_g = g2 if g1 == self.floor_gid else g1
            other_b = int(model.geom_bodyid[other_g])
            self._fbuf.fill(0.0)
            mujoco.mj_contactForce(model, data, cid, self._fbuf)
            fn = abs(float(self._fbuf[0]))
            ft = math.sqrt(float(self._fbuf[1]) ** 2 + float(self._fbuf[2]) ** 2)
            if other_b in self.rubber_foot_bodies:
                shear_n += ft
            elif other_g in self.racket_geom_ids:
                if fn > 1e-4:
                    racket_scrape_now += 1
                    non_rubber_now += 1
            elif other_b in self.humanoid_bodies:
                if fn > 1e-4:
                    non_rubber_now += 1
        self.court_peak_shear_n = max(self.court_peak_shear_n, shear_n)
        self.court_shear_impulse_ns += shear_n * dt
        self.non_rubber_floor_contacts += non_rubber_now
        self.racket_floor_scrapes += racket_scrape_now

        # 3. Racket cuff load, palm offset, release check, and floor clearance.
        cuff_force = 0.0
        palm_off_mm = 0.0
        racket_clr_mm = math.inf
        if self.racket_bid >= 0:
            for idx in range(int(data.nefc)):
                if int(data.efc_type[idx]) == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY):
                    eq_i = int(data.efc_id[idx])
                    if eq_i == self.palm_eq_id or eq_i == self.cuff_eq_id:
                        cuff_force += float(data.efc_force[idx]) ** 2
            cuff_force = math.sqrt(cuff_force)
            self.racket_peak_cuff_force_n = max(self.racket_peak_cuff_force_n, cuff_force)
            if self.racket_handle_sid >= 0 and self.palm_ref_sid >= 0:
                dh = data.site(self.racket_handle_sid).xpos - data.site(self.palm_ref_sid).xpos
                palm_off_mm = float(wqp._det_norm(dh)) * 1000.0
                self.racket_max_palm_offset_mm = max(
                    self.racket_max_palm_offset_mm, palm_off_mm
                )
                if palm_off_mm > self.config.max_racket_palm_offset_mm:
                    self.racket_released = True
                    if not self.e_stop_triggered:
                        self.e_stop_triggered = True
                        self.e_stop_reason = "racket_unplanned_release"
            # Approximate lowest point of racket head/tip/handle above court floor z = 0.
            z_pts = [float(data.body(self.racket_bid).xpos[2])]
            if self.racket_tip_sid >= 0:
                z_pts.append(float(data.site(self.racket_tip_sid).xpos[2]) - 0.015)
            if self.racket_head_sid >= 0:
                z_pts.append(float(data.site(self.racket_head_sid).xpos[2]) - 0.125)
            racket_clr_mm = min(z_pts) * 1000.0
            self.racket_min_floor_clearance_mm = min(
                self.racket_min_floor_clearance_mm, racket_clr_mm
            )

        step_snap = {
            "tether_length_m": round(ten_len, 4),
            "tether_slack_margin_m": round(max(0.0, self.tether_max_len - ten_len), 4)
            if self.tether_tid >= 0
            else 0.0,
            "tether_tension_n": round(ten_tension, 3),
            "tether_arrest_engaged": bool(self.tether_arrest_engaged),
            "court_shear_n": round(shear_n, 3),
            "non_rubber_floor_contacts": int(self.non_rubber_floor_contacts),
            "racket_cuff_force_n": round(cuff_force, 3),
            "racket_palm_offset_mm": round(palm_off_mm, 3),
            "racket_released": bool(self.racket_released),
            "racket_floor_clearance_mm": round(racket_clr_mm, 2)
            if math.isfinite(racket_clr_mm)
            else None,
            "racket_floor_scrapes": int(self.racket_floor_scrapes),
            "e_stop_triggered": bool(self.e_stop_triggered),
            "e_stop_reason": self.e_stop_reason,
            "nan_free": bool(self.nan_free),
        }
        self.last_step = step_snap
        return step_snap

    def summary(self) -> dict[str, Any]:
        return {
            "tether_enabled": bool(self.tether_tid >= 0),
            "tether_peak_tension_n": round(float(self.tether_peak_tension_n), 3),
            "tether_impulse_ns": round(float(self.tether_impulse_ns), 4),
            "tether_arrest_engaged": bool(self.tether_arrest_engaged),
            "min_pelvis_z_m": round(float(self.min_pelvis_z_m), 5)
            if math.isfinite(self.min_pelvis_z_m)
            else None,
            "court_peak_shear_n": round(float(self.court_peak_shear_n), 3),
            "court_shear_impulse_ns": round(float(self.court_shear_impulse_ns), 4),
            "non_rubber_floor_contacts": int(self.non_rubber_floor_contacts),
            "racket_anchored": bool(self.racket_bid >= 0),
            "racket_peak_cuff_force_n": round(float(self.racket_peak_cuff_force_n), 3),
            "racket_max_palm_offset_mm": round(float(self.racket_max_palm_offset_mm), 3),
            "racket_released": bool(self.racket_released),
            "racket_min_floor_clearance_mm": round(float(self.racket_min_floor_clearance_mm), 2)
            if math.isfinite(self.racket_min_floor_clearance_mm)
            else None,
            "racket_floor_scrapes": int(self.racket_floor_scrapes),
            "max_joint_vel_rads": round(float(self.max_joint_vel_rads), 3),
            "max_major_joint_vel_rads": round(float(self.max_major_joint_vel_rads), 3),
            "e_stop_triggered": bool(self.e_stop_triggered),
            "e_stop_reason": self.e_stop_reason,
            "nan_free": bool(self.nan_free),
        }


def run_safety_rig_trial(
    *,
    config: SafetyHarnessConfig,
    mode: str = "qp_stand",
    duration_s: float = 3.5,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 1.0,
    push_duration_s: float = 0.0,
    expect_tether_arrest: bool = False,
    expect_zero_tether_load: bool = False,
    expect_racket_released: bool = False,
    frame_skip: int = 5,
    trial_name: str = "safety_rig_trial",
) -> dict[str, Any]:
    """Run one deterministic floating-base trial exercising SafetyHarnessRig."""
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        dynamic_props=False,
        pelvis_weld_stand=False,
    )
    rig_meta = attach_safety_harness_rig(spec, config)
    model = spec.compile()
    runtime_meta = apply_safety_rig_runtime(model, config)

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topology = wqp.build_coupling_topology()
    ctrl_obj = sbq.UnweldedStandBalanceController(
        model,
        topology,
        data_ref=data,
        gravity_scale_gains=abs(float(config.gravity_g) - 1.0) > 1e-6,
        friction_coeff=1.25 if config.court_protection else None,
    )
    ctrl_obj.reset(0.05, float(data.time))
    monitor = SafetyRigMonitor(model, config)

    dt_s = float(model.opt.timestep)
    total_steps = max(1, int(round(float(duration_s) / (dt_s * int(frame_skip)))))
    torso_id = int(model.body("torso").id)
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else 0
    push_end_sub = push_start_sub + (
        max(1, int(round(float(push_duration_s) / dt_s))) if has_push else 0
    )

    sub_idx = 0
    for _ in range(total_steps):
        if mode == "qp_stand":
            u, _ = ctrl_obj.compute_ctrl(model, data)
            data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        else:
            data.ctrl[: wqp.ANTHRO_NU] = 0.05

        aborted = False
        for _ in range(int(frame_skip)):
            data.xfrc_applied[:] = 0.0
            if has_push and push_start_sub <= sub_idx < push_end_sub:
                data.xfrc_applied[torso_id, :3] = push_vec
            mujoco.mj_step(model, data)
            sub_idx += 1
            snap = monitor.sample_substep(model, data)
            if not snap["nan_free"]:
                aborted = True
                break
        data.xfrc_applied[:] = 0.0
        if aborted:
            break

    summary = monitor.summary()
    failures: list[str] = []
    if not summary["nan_free"]:
        failures.append("non_finite_state")
    if expect_zero_tether_load:
        if summary["tether_peak_tension_n"] > 1e-6 or summary["tether_arrest_engaged"]:
            failures.append("tether_engaged_during_normal_play")
        if summary["min_pelvis_z_m"] is None or summary["min_pelvis_z_m"] < 0.85:
            failures.append("pelvis_dropped_during_normal_play")
        if summary["non_rubber_floor_contacts"] != 0:
            failures.append("non_rubber_floor_contact")
    if expect_tether_arrest:
        if not summary["tether_arrest_engaged"]:
            failures.append("tether_did_not_engage")
        if (
            summary["min_pelvis_z_m"] is None
            or summary["min_pelvis_z_m"] < float(config.min_arrest_pelvis_z_m)
        ):
            failures.append("tether_failed_to_arrest_above_0p60m")
        if summary["non_rubber_floor_contacts"] != 0:
            failures.append("non_rubber_floor_contact_during_arrest")
    if config.enable_racket_anchor:
        if expect_racket_released:
            if not summary["racket_released"]:
                failures.append("unanchored_racket_release_not_detected")
        else:
            if summary["racket_released"]:
                failures.append("racket_unplanned_release")
            if summary["racket_floor_scrapes"] != 0:
                failures.append("racket_scraped_court_floor")
            if (
                summary["racket_min_floor_clearance_mm"] is None
                or summary["racket_min_floor_clearance_mm"] < 40.0
            ):
                failures.append("racket_clearance_too_low")

    passed = not failures
    return {
        "schema": SAFETY_RIG_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "trial_name": str(trial_name),
        "passed": passed,
        "failure_reason": failures[0] if failures else None,
        "failure_reasons": failures,
        "rig_meta": rig_meta,
        "runtime_meta": runtime_meta,
        "summary": summary,
    }


def run_safety_harness_suite() -> dict[str, Any]:
    """Run the 6-check Milestone 21 Track A SafetyHarnessRig verification suite."""
    quiet = run_safety_rig_trial(
        config=SafetyHarnessConfig(enable_tether=True, court_protection=True),
        mode="qp_stand",
        duration_s=3.5,
        expect_zero_tether_load=True,
        trial_name="quiet_stand_zero_tether_load",
    )
    push_arrest = run_safety_rig_trial(
        config=SafetyHarnessConfig(enable_tether=True, court_protection=True),
        mode="qp_stand",
        duration_s=3.5,
        push_force_n=(0.0, -340.0, 0.0),
        push_start_s=1.0,
        push_duration_s=0.35,
        expect_tether_arrest=True,
        trial_name="extreme_push_tether_arrest",
    )
    tonic_arrest = run_safety_rig_trial(
        config=SafetyHarnessConfig(enable_tether=True, court_protection=True),
        mode="tonic",
        duration_s=2.5,
        expect_tether_arrest=True,
        trial_name="tonic_collapse_tether_arrest",
    )
    racket_ok = run_safety_rig_trial(
        config=SafetyHarnessConfig(
            enable_tether=True,
            enable_racket_anchor=True,
            racket_weld_enabled=True,
            court_protection=True,
        ),
        mode="qp_stand",
        duration_s=3.0,
        expect_zero_tether_load=True,
        expect_racket_released=False,
        trial_name="racket_anchor_integrity_and_clearance",
    )
    no_tether_collapse = run_safety_rig_trial(
        config=SafetyHarnessConfig(enable_tether=False, court_protection=True),
        mode="qp_stand",
        duration_s=3.0,
        push_force_n=(0.0, -340.0, 0.0),
        push_start_s=1.0,
        push_duration_s=0.35,
        expect_tether_arrest=True,
        trial_name="fail_closed_tether_disabled_collapse",
    )
    unanchored_racket = run_safety_rig_trial(
        config=SafetyHarnessConfig(
            enable_tether=True,
            enable_racket_anchor=True,
            racket_weld_enabled=False,
            court_protection=True,
        ),
        mode="qp_stand",
        duration_s=1.5,
        expect_racket_released=True,
        trial_name="fail_closed_unanchored_racket_release",
    )

    checks = {
        "quiet_stand_zero_tether_load": bool(quiet["passed"]),
        "extreme_push_tether_arrest": bool(push_arrest["passed"]),
        "tonic_collapse_tether_arrest": bool(tonic_arrest["passed"]),
        "racket_anchor_integrity_and_clearance": bool(racket_ok["passed"]),
        "fail_closed_tether_disabled_collapse": bool(
            (not no_tether_collapse["passed"])
            and no_tether_collapse["summary"]["nan_free"]
            and (no_tether_collapse["summary"]["min_pelvis_z_m"] or 1.0) < 0.45
        ),
        "fail_closed_unanchored_racket_release": bool(
            unanchored_racket["passed"]
            and unanchored_racket["summary"]["racket_released"]
        ),
    }
    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    return {
        "schema": SAFETY_RIG_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 Milestone 21 Track A SafetyHarnessRig "
            "verification suite (slack overhead fall-arrest tether, forearm+palm tennis "
            "racket anchor, non-marking elastomer court protection, and fail-closed "
            "ablations). Simulation prototype only; BG-001..015 remain UNRESOLVED."
        ),
        "passed": bool(all(checks.values()) and not failure_reasons),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "trials": {
            "quiet_stand_zero_tether_load": quiet,
            "extreme_push_tether_arrest": push_arrest,
            "tonic_collapse_tether_arrest": tonic_arrest,
            "racket_anchor_integrity_and_clearance": racket_ok,
            "fail_closed_tether_disabled_collapse": no_tether_collapse,
            "fail_closed_unanchored_racket_release": unanchored_racket,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SafetyHarnessRig verification suite.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_safety_harness_suite()
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="ascii")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
