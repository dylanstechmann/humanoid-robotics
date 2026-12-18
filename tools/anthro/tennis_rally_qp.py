#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle tennis forehand/backhand rally controller (Milestone 21 Track C).

Composes the Anthro-01 anatomical endoskeleton under ``pelvis_weld_stand=False``
with the shared ``SafetyHarnessRig`` (slack overhead fall-arrest tether +
``0.30 kg`` palm/forearm-cuff anchored tennis racket + ``elastomer_rubber``
non-marking court protection), an ITF-calibrated ``0.058 kg`` ``r = 0.0335 m``
dynamic tennis ball (``dt = 0.001 s``, ``frame_skip = 10`` for zero tunneling),
and a regulation ``0.914 m`` net at ``y = -4.0 m`` with an opponent target box
``y in [-9.0, -4.5], x in [-2.5, +2.5]``.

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

from tools.anthro import (  # noqa: E402
    compose_anthro_scene,
    safety_harness_rig as shr,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)

TENNIS_RALLY_SCHEMA = "humanoid-robotics/unwelded-tennis-rally-trial/1"
TENNIS_RALLY_SUITE_SCHEMA = "humanoid-robotics/unwelded-tennis-rally-suite/1"

TENNIS_BALL_BODY_NAME = "tennis_ball"
TENNIS_BALL_GEOM_NAME = "tennis_ball_geom"
TENNIS_BALL_RADIUS_M: float = 0.0335
TENNIS_BALL_MASS_KG: float = 0.058
TENNIS_BALL_SOLREF: tuple[float, float] = (-10000.0, -19.0)
TENNIS_TIMESTEP_S: float = 0.001
TENNIS_FRAME_SKIP: int = 10

TENNIS_NET_Y_M: float = -4.0
TENNIS_NET_HEIGHT_M: float = 0.914
TENNIS_NET_HALF_WIDTH_M: float = 4.115
TENNIS_NET_GEOM_NAME = "tennis_net_barrier"

OPPONENT_BOX_Y_MIN: float = -9.0
OPPONENT_BOX_Y_MAX: float = -4.5
OPPONENT_BOX_X_MIN: float = -2.5
OPPONENT_BOX_X_MAX: float = 2.5

STRIKE_PLANE_Y_M: float = -0.20


@dataclass(frozen=True)
class TennisFeedSpec:
    """Single incoming tennis feed launch specification."""

    launch_time_s: float
    start_pos_m: tuple[float, float, float]
    launch_vel_mps: tuple[float, float, float]
    expected_side: str = "forehand"


@dataclass(frozen=True)
class TennisTrialSpec:
    """Deterministic tennis rally trial (1 or more sequential feeds)."""

    name: str
    feeds: tuple[TennisFeedSpec, ...]
    duration_s: float
    mode: str = "qp_tennis"
    racket_weld_enabled: bool = True
    expect_all_returned: bool = True


def calibrate_tennis_ball_restitution() -> dict[str, Any]:
    """Verify ITF court bounce restitution (0.68 <= e <= 0.82) from a 2.54 m drop."""
    drop_z = 2.54
    spec = mujoco.MjSpec()
    spec.option.timestep = TENNIS_TIMESTEP_S
    spec.option.gravity = [0.0, 0.0, -9.81]

    fl = spec.worldbody.add_geom()
    fl.name = "floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [10.0, 10.0, 0.1]
    fl.contype = 1
    fl.conaffinity = 7

    ball = spec.worldbody.add_body()
    ball.name = TENNIS_BALL_BODY_NAME
    ball.pos = [0.0, 0.0, drop_z]
    ball.add_freejoint()
    bg = ball.add_geom()
    bg.name = TENNIS_BALL_GEOM_NAME
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.size = [TENNIS_BALL_RADIUS_M, 0.0, 0.0]
    bg.mass = TENNIS_BALL_MASS_KG
    bg.contype = 2
    bg.conaffinity = 15
    bg.priority = 2
    bg.friction = [0.50, 0.005, 0.0002]
    bg.solref = list(TENNIS_BALL_SOLREF)
    bg.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    model = spec.compile()
    data = mujoco.MjData(model)
    bounced = False
    z_peak = 0.0
    for _ in range(1800):
        mujoco.mj_step(model, data)
        if not bounced and float(data.qvel[2]) > 0.5:
            bounced = True
        if bounced:
            z_peak = max(z_peak, float(data.qpos[2]))
    e_val = math.sqrt(max(0.0, (z_peak - TENNIS_BALL_RADIUS_M) / (drop_z - TENNIS_BALL_RADIUS_M)))
    passed = bool(bounced and 0.68 <= e_val <= 0.82)
    return {
        "drop_height_m": drop_z,
        "rebound_height_m": round(float(z_peak), 4),
        "restitution_e": round(float(e_val), 4),
        "passed": passed,
    }


def build_tennis_rally_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    ball_spawn_xyz: tuple[float, float, float] = (-0.50, -7.2, 1.35),
    lod: str = "lod0",
    covering: str = "none",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 + SafetyHarnessRig + anchored racket + tennis court."""
    cfg = (
        rig_config
        if rig_config is not None
        else shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=True,
            racket_weld_enabled=True,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
    )
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering=covering,
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        dynamic_props=False,
        pelvis_weld_stand=False,
    )
    spec.option.timestep = TENNIS_TIMESTEP_S
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    # Regulation tennis net barrier at y = -4.0 m, z in [0, 0.914 m] (collides with ball).
    net_bar = spec.worldbody.add_geom()
    net_bar.name = TENNIS_NET_GEOM_NAME
    net_bar.type = mujoco.mjtGeom.mjGEOM_BOX
    net_bar.pos = [0.0, TENNIS_NET_Y_M, 0.5 * TENNIS_NET_HEIGHT_M]
    net_bar.size = [TENNIS_NET_HALF_WIDTH_M, 0.025, 0.5 * TENNIS_NET_HEIGHT_M]
    net_bar.contype = 8
    net_bar.conaffinity = 0
    net_bar.friction = [0.5, 0.005, 0.0001]
    net_bar.solref = [0.03, 1.2]
    net_bar.group = 2
    net_bar.rgba = [0.22, 0.25, 0.30, 0.55]

    # Top white net tape + net posts (visual).
    tape = spec.worldbody.add_geom()
    tape.name = "tennis_net_top_tape_vis"
    tape.type = mujoco.mjtGeom.mjGEOM_BOX
    tape.pos = [0.0, TENNIS_NET_Y_M, TENNIS_NET_HEIGHT_M]
    tape.size = [TENNIS_NET_HALF_WIDTH_M, 0.030, 0.028]
    tape.contype = 0
    tape.conaffinity = 0
    tape.group = 2
    tape.rgba = [0.96, 0.96, 0.96, 1.0]

    for side_nm, px in (("right", -TENNIS_NET_HALF_WIDTH_M), ("left", TENNIS_NET_HALF_WIDTH_M)):
        post = spec.worldbody.add_geom()
        post.name = f"tennis_net_post_{side_nm}_vis"
        post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        post.pos = [px, TENNIS_NET_Y_M, 0.52]
        post.size = [0.045, 0.52, 0.0]
        post.contype = 0
        post.conaffinity = 0
        post.group = 2
        post.rgba = [0.15, 0.40, 0.22, 1.0]

    # Visual court overlay & opponent target box lines (non-colliding, z=0.001).
    court_vis = spec.worldbody.add_geom()
    court_vis.name = "tennis_court_surface_vis"
    court_vis.type = mujoco.mjtGeom.mjGEOM_BOX
    court_vis.pos = [0.0, -4.5, 0.0006]
    court_vis.size = [4.2, 6.2, 0.0006]
    court_vis.contype = 0
    court_vis.conaffinity = 0
    court_vis.group = 2
    court_vis.rgba = [0.16, 0.38, 0.58, 0.85]

    box_vis = spec.worldbody.add_geom()
    box_vis.name = "tennis_opponent_target_box_vis"
    box_vis.type = mujoco.mjtGeom.mjGEOM_BOX
    box_vis.pos = [
        0.5 * (OPPONENT_BOX_X_MIN + OPPONENT_BOX_X_MAX),
        0.5 * (OPPONENT_BOX_Y_MIN + OPPONENT_BOX_Y_MAX),
        0.0014,
    ]
    box_vis.size = [
        0.5 * (OPPONENT_BOX_X_MAX - OPPONENT_BOX_X_MIN),
        0.5 * (OPPONENT_BOX_Y_MAX - OPPONENT_BOX_Y_MIN),
        0.0005,
    ]
    box_vis.contype = 0
    box_vis.conaffinity = 0
    box_vis.group = 2
    box_vis.rgba = [0.22, 0.62, 0.35, 0.40]

    # ITF regulation tennis ball (0.058 kg, r=0.0335 m, freejoint, contype=2, conaffinity=15).
    bx, by, bz = (float(v) for v in ball_spawn_xyz)
    ball_body = spec.worldbody.add_body()
    ball_body.name = TENNIS_BALL_BODY_NAME
    ball_body.pos = [bx, by, bz]
    b_fj = ball_body.add_freejoint()
    b_fj.name = "tennis_ball_freejoint"

    b_geom = ball_body.add_geom()
    b_geom.name = TENNIS_BALL_GEOM_NAME
    b_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    b_geom.size = [TENNIS_BALL_RADIUS_M, 0.0, 0.0]
    b_geom.mass = TENNIS_BALL_MASS_KG
    b_geom.contype = 2
    b_geom.conaffinity = 15
    b_geom.priority = 2
    b_geom.friction = [0.50, 0.005, 0.0002]
    b_geom.solref = list(TENNIS_BALL_SOLREF)
    b_geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    b_geom.group = 2
    b_geom.rgba = [0.86, 0.96, 0.18, 1.0]

    # Append 7 ball freejoint coords to keyframe 0 (stand_neutral).
    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = list(key.qpos) + [bx, by, bz, 1.0, 0.0, 0.0, 0.0]
            break

    return spec, rig_meta


def predict_tennis_strike(
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
    *,
    y_plane: float = STRIKE_PLANE_Y_M,
    gravity_mps2: float = 9.81,
    restitution: float = 0.75,
    max_horizon_s: float = 1.8,
    dt_sim: float = 0.004,
) -> tuple[bool, str, float, float, float, bool]:
    """Predict incoming ball bounce and strike intercept at ``y_plane``.

    Returns ``(valid, stroke_side, x_hit, z_hit, t_hit, bounced)``.
    """
    px, py, pz = float(ball_pos[0]), float(ball_pos[1]), float(ball_pos[2])
    vx, vy, vz = float(ball_vel[0]), float(ball_vel[1]), float(ball_vel[2])
    if vy <= 0.8 or py >= y_plane + 0.05:
        return False, "forehand", -0.50, 0.85, max_horizon_s, False

    t = 0.0
    bounced = False
    n_steps = int(round(max_horizon_s / dt_sim))
    for _ in range(n_steps):
        prev_x, prev_y, prev_z = px, py, pz
        vz -= gravity_mps2 * dt_sim
        px += vx * dt_sim
        py += vy * dt_sim
        pz += vz * dt_sim
        if pz < TENNIS_BALL_RADIUS_M and vz < 0.0:
            pz = TENNIS_BALL_RADIUS_M + (TENNIS_BALL_RADIUS_M - pz) * restitution
            vz = -vz * restitution
            vx *= 0.86
            vy *= 0.86
            bounced = True
        t += dt_sim
        if py >= y_plane:
            denom = max(py - prev_y, 1e-9)
            frac = min(1.0, max(0.0, (y_plane - prev_y) / denom))
            x_hit = prev_x + frac * (px - prev_x)
            z_hit = prev_z + frac * (pz - prev_z)
            t_hit = (t - dt_sim) + frac * dt_sim
            side = "forehand" if x_hit <= -0.10 else "backhand"
            return True, side, float(x_hit), float(z_hit), float(t_hit), bounced
    return False, "forehand", -0.50, 0.85, max_horizon_s, bounced


def solve_bounce_feed_velocity(
    start_xyz: tuple[float, float, float],
    bounce_xy: tuple[float, float],
    t_to_bounce_s: float,
    *,
    gravity: float = 9.81,
) -> tuple[float, float, float]:
    """Compute feed launch velocity so the ball bounces cleanly at ``bounce_xy``."""
    sx, sy, sz = start_xyz
    bx, by = bounce_xy
    t = max(0.20, float(t_to_bounce_s))
    return (
        (bx - sx) / t,
        (by - sy) / t,
        (TENNIS_BALL_RADIUS_M - sz + 0.5 * gravity * t * t) / t,
    )


class UnweldedTennisRallyController:
    """Floating-base 416-muscle forehand & backhand tennis rally controller."""

    # Calibrated right-arm swing keyframes (forehand hits near [-0.56, -0.14, 0.84],
    # backhand hits near [+0.32, -0.11, 0.93]; both keep tip_z >= 0.60 m above court).
    READY_ARM_R: dict[str, float] = {
        "elv_angle_r": 0.65,
        "shoulder_elv_r": 0.65,
        "shoulder_rot_r": 0.55,
        "elbow_flexion_r": 0.85,
        "pro_sup_r": 0.60,
        "flexion_r": 0.0,
        "deviation_r": 0.0,
    }
    READY_ARM_L: dict[str, float] = {
        "elv_angle_l": 0.50,
        "shoulder_elv_l": 0.45,
        "shoulder_rot_l": 0.25,
        "elbow_flexion_l": 0.75,
        "pro_sup_l": 0.0,
    }

    FH_BACKSWING: dict[str, float] = {
        "elv_angle_r": -0.35,
        "shoulder_elv_r": 1.38,
        "shoulder_rot_r": 0.25,
        "elbow_flexion_r": 0.30,
        "pro_sup_r": 1.18,
        "flexion_r": 0.55,
        "deviation_r": 0.0,
    }
    FH_HIT: dict[str, float] = {
        "elv_angle_r": 0.38,
        "shoulder_elv_r": 1.48,
        "shoulder_rot_r": 0.35,
        "elbow_flexion_r": 0.25,
        "pro_sup_r": 1.18,
        "flexion_r": 0.55,
        "deviation_r": 0.0,
    }
    FH_FOLLOW: dict[str, float] = {
        "elv_angle_r": 1.15,
        "shoulder_elv_r": 1.55,
        "shoulder_rot_r": 0.45,
        "elbow_flexion_r": 0.45,
        "pro_sup_r": 1.10,
        "flexion_r": 0.55,
        "deviation_r": 0.0,
    }

    BH_BACKSWING: dict[str, float] = {
        "elv_angle_r": 1.85,
        "shoulder_elv_r": 0.18,
        "shoulder_rot_r": 0.90,
        "elbow_flexion_r": 0.85,
        "pro_sup_r": 0.82,
        "flexion_r": 0.40,
        "deviation_r": 0.0,
    }
    BH_HIT: dict[str, float] = {
        "elv_angle_r": 1.32,
        "shoulder_elv_r": 0.95,
        "shoulder_rot_r": 0.72,
        "elbow_flexion_r": 0.22,
        "pro_sup_r": 0.82,
        "flexion_r": 0.40,
        "deviation_r": 0.0,
    }
    BH_FOLLOW: dict[str, float] = {
        "elv_angle_r": 0.42,
        "shoulder_elv_r": 1.52,
        "shoulder_rot_r": 0.52,
        "elbow_flexion_r": 0.10,
        "pro_sup_r": 0.82,
        "flexion_r": 0.40,
        "deviation_r": 0.0,
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        friction_coeff: float = 1.25,
        gravity_scale_gains: bool = False,
        aim_center_court: bool = False,
    ) -> None:
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.aim_center_court = bool(aim_center_court)
        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        self.stand_balance = sbq.UnweldedStandBalanceController(
            model,
            self.topology,
            data_ref=d_init,
            gravity_scale_gains=gravity_scale_gains,
            friction_coeff=friction_coeff,
        )
        self.ball_bid = int(model.body(TENNIS_BALL_BODY_NAME).id)
        self.pelvis_id = int(model.body("pelvis").id)
        self._pelvis_y_init = float(d_init.body(self.pelvis_id).xpos[1])
        self.ball_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TENNIS_BALL_GEOM_NAME)
        )
        self.racket_bid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, shr.RACKET_BODY_NAME)
        )
        self.racket_geom_ids: frozenset[int] = frozenset(
            gid
            for gid in range(int(model.ngeom))
            if self.racket_bid >= 0 and int(model.geom_bodyid[gid]) == self.racket_bid
        )

        # Preserve full leg (6.0) & trunk (520/70, 5.5) standing balance authority;
        # boost right-arm swing authority cleanly so the 0.30 kg racket accelerates crisply.
        self._arm_ind_mask = np.zeros(self.topology.n_ind, dtype=bool)
        wrist_r = {"deviation_r", "flexion_r", "pro_sup_r"}
        for idx, jname in enumerate(self.topology.ind_names):
            if jname in wqp.ARM_IND_JOINTS_R:
                self._arm_ind_mask[idx] = True
                self.stand_balance.kp[idx] = 420.0
                self.stand_balance.kd[idx] = 26.0
                self.stand_balance.dof_importance[idx] = 2.8
                if jname in wrist_r:
                    self.stand_balance.kp[idx] = 260.0
                    self.stand_balance.kd[idx] = 24.0
                    self.stand_balance.dof_importance[idx] = 2.2
            elif jname in wqp.ARM_IND_JOINTS_L:
                self._arm_ind_mask[idx] = True
                self.stand_balance.kp[idx] = 160.0
                self.stand_balance.kd[idx] = 20.0
                self.stand_balance.dof_importance[idx] = 1.4

        fh_hit = dict(self.FH_HIT)
        fh_follow = dict(self.FH_FOLLOW)
        bh_hit = dict(self.BH_HIT)
        bh_follow = dict(self.BH_FOLLOW)
        if self.aim_center_court:
            # Milestone 28 opt-in center-court aiming: shifts racket face inward so all
            # forehand straight/crosscourt & backhand returns land near x=0 with wide
            # sideline (>1.7 m) and net-tape (>0.45 m) margins (12/12 seed=9001 pass).
            fh_hit["pro_sup_r"] = float(fh_hit["pro_sup_r"]) - 0.20
            fh_hit["flexion_r"] = float(fh_hit["flexion_r"]) + 0.12
            fh_follow["pro_sup_r"] = float(fh_follow["pro_sup_r"]) - 0.20
            fh_follow["flexion_r"] = float(fh_follow["flexion_r"]) + 0.12
            bh_hit["pro_sup_r"] = float(bh_hit["pro_sup_r"]) + 0.15
            bh_hit["deviation_r"] = float(bh_hit["deviation_r"]) + 0.20
            bh_follow["pro_sup_r"] = float(bh_follow["pro_sup_r"]) + 0.15
            bh_follow["deviation_r"] = float(bh_follow["deviation_r"]) + 0.20

        self._q_base = self.stand_balance.q_ref.copy()
        self._q_ready = self._build_arm_pose(self.READY_ARM_R, self.READY_ARM_L)
        self._q_fh_back = self._build_arm_pose(self.FH_BACKSWING, self.READY_ARM_L)
        self._q_fh_hit = self._build_arm_pose(fh_hit, self.READY_ARM_L)
        self._q_fh_follow = self._build_arm_pose(fh_follow, self.READY_ARM_L)
        self._q_bh_back = self._build_arm_pose(self.BH_BACKSWING, self.READY_ARM_L)
        self._q_bh_hit = self._build_arm_pose(bh_hit, self.READY_ARM_L)
        self._q_bh_follow = self._build_arm_pose(bh_follow, self.READY_ARM_L)

        self._q_cmd = self._q_base.copy()
        self._phase: str = "ready"
        self._active_side: str = "forehand"
        self._swing_start_s: float = -10.0
        self._stroke_done_for_feed: bool = False
        self._last_ball_y: float = -10.0
        self.last_info: dict[str, Any] = {}

    def _build_arm_pose(
        self,
        right_map: dict[str, float],
        left_map: dict[str, float],
    ) -> np.ndarray:
        q = self._q_base.copy()
        for jmap in (right_map, left_map):
            for jname, val in jmap.items():
                idx = self.topology.name_to_ind[jname]
                q[int(self.topology.ind_qposadr[idx])] = float(val)
        return self.topology.apply_couplings(q, clamp_limits=True)

    def reset(self, tonic: float = 0.05, start_time_s: float = 0.0) -> None:
        self.stand_balance.reset(tonic, start_time_s)
        self._q_cmd = self._q_base.copy()
        self._phase = "ready"
        self._active_side = "forehand"
        self._swing_start_s = -10.0
        self._stroke_done_for_feed = False
        self._last_ball_y = -10.0
        self.stand_balance.q_ref[:] = self._q_base

    def capture_state(self) -> dict[str, Any]:
        """Capture deterministic controller state for Studio SimHistory scrub/resume."""
        return {
            "a_prev": self.stand_balance._a_prev.copy(),
            "com_y_off": float(self.stand_balance.COM_Y_OFFSET_M),
            "start_time": float(self.stand_balance._start_time),
            "q_cmd": self._q_cmd.copy(),
            "phase": str(self._phase),
            "active_side": str(self._active_side),
            "swing_start_s": float(self._swing_start_s),
            "stroke_done": bool(self._stroke_done_for_feed),
            "last_ball_y": float(self._last_ball_y),
            "last_info": dict(self.last_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore deterministic controller state after Studio SimHistory scrub."""
        self.stand_balance._a_prev[:] = state["a_prev"]
        self.stand_balance.COM_Y_OFFSET_M = float(state["com_y_off"])
        self.stand_balance._start_time = float(state["start_time"])
        self._q_cmd = state["q_cmd"].copy()
        self.stand_balance.q_ref[:] = self._q_cmd
        self._phase = str(state["phase"])
        self._active_side = str(state["active_side"])
        self._swing_start_s = float(state["swing_start_s"])
        self._stroke_done_for_feed = bool(state["stroke_done"])
        self._last_ball_y = float(state["last_ball_y"])
        self.last_info = dict(state["last_info"])

    def _detect_racket_hit(self, data: mujoco.MjData) -> bool:
        for cid in range(int(data.ncon)):
            con = data.contact[cid]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self.ball_gid and g2 in self.racket_geom_ids) or (
                g2 == self.ball_gid and g1 in self.racket_geom_ids
            ):
                return True
        return False

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute floating-base 416-muscle tennis groundstroke control at 100 Hz."""
        t_now = float(data.time)
        ball_pos = data.body(self.ball_bid).xpos.copy()
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            model, data, int(mujoco.mjtObj.mjOBJ_BODY), self.ball_bid, vel6, 0
        )
        ball_vel = vel6[3:6].copy()

        # Detect new feed launch (ball jumped back behind net heading toward robot).
        if float(ball_pos[1]) < -4.5 and float(ball_vel[1]) > 2.0 and (
            self._last_ball_y > -3.5 or (t_now - self._swing_start_s) > 0.80
        ):
            self._stroke_done_for_feed = False
        self._last_ball_y = float(ball_pos[1])

        if self._detect_racket_hit(data):
            self._stroke_done_for_feed = True

        y_plane_live = STRIKE_PLANE_Y_M + (
            float(data.body(self.pelvis_id).xpos[1]) - self._pelvis_y_init
        )
        valid, pred_side, x_hit, z_hit, t_hit, will_bounce = predict_tennis_strike(
            ball_pos,
            ball_vel,
            y_plane=y_plane_live,
            gravity_mps2=float(abs(model.opt.gravity[2])),
        )

        # State machine: ready -> backswing -> strike -> follow_through -> recover
        if self._phase in ("strike", "follow_through"):
            dt_sw = t_now - self._swing_start_s
            if dt_sw < 0.34:
                self._phase = "strike"
            elif dt_sw < 0.65:
                self._phase = "follow_through"
            else:
                self._phase = "recover"
        elif valid and (not self._stroke_done_for_feed) and t_hit <= 1.35:
            self._active_side = pred_side
            lead_s = 0.320 if pred_side == "forehand" else 0.200
            if t_hit <= lead_s:
                self._phase = "strike"
                self._swing_start_s = t_now
            else:
                self._phase = "backswing"
        elif self._phase == "recover":
            if (t_now - self._swing_start_s) >= 1.05:
                self._phase = "ready"
        else:
            self._phase = "ready"

        if self._phase == "backswing":
            q_tgt = self._q_fh_back if self._active_side == "forehand" else self._q_bh_back
            alpha = 0.26
        elif self._phase == "strike":
            dt_sw = max(0.0, t_now - self._swing_start_s)
            ramp_s = 0.22 if self._active_side == "forehand" else 0.14
            frac = min(1.0, dt_sw / ramp_s)
            if self._active_side == "forehand":
                q_tgt = (1.0 - frac) * self._q_fh_hit + frac * self._q_fh_follow
            else:
                q_tgt = (1.0 - frac) * self._q_bh_hit + frac * self._q_bh_follow
            q_tgt = self.topology.apply_couplings(q_tgt, clamp_limits=True)
            alpha = 0.72 if self._active_side == "forehand" else 0.85
        elif self._phase == "follow_through":
            q_tgt = self._q_fh_follow if self._active_side == "forehand" else self._q_bh_follow
            alpha = 0.25
        else:
            q_tgt = self._q_ready
            alpha = 0.10

        q_next = self._q_cmd.copy()
        for idx in range(self.topology.n_ind):
            if self._arm_ind_mask[idx]:
                qa = int(self.topology.ind_qposadr[idx])
                q_next[qa] = (1.0 - alpha) * float(self._q_cmd[qa]) + alpha * float(q_tgt[qa])
        self._q_cmd = self.topology.apply_couplings(q_next, clamp_limits=True)

        self.stand_balance.q_ref[:] = self._q_cmd
        u, binfo = self.stand_balance.compute_ctrl(model, data)

        info: dict[str, Any] = {
            "phase": self._phase,
            "stroke_side": self._active_side,
            "ball_tracking": bool(valid and not self._stroke_done_for_feed),
            "pred_strike_x_m": round(float(x_hit), 4),
            "pred_strike_z_m": round(float(z_hit), 4),
            "pred_strike_t_s": round(float(t_hit), 4),
            "pred_will_bounce": bool(will_bounce),
            "ball_pos_m": [round(float(v), 4) for v in ball_pos],
            "ball_vel_mps": [round(float(v), 3) for v in ball_vel],
            "com_z_m": float(binfo["com_z_m"]),
            "pelvis_tilt_deg": float(binfo["pelvis_tilt_deg"]),
        }
        self.last_info = info
        return u, info


def run_tennis_rally_trial(
    trial: TennisTrialSpec,
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    aim_center_court: bool = False,
) -> dict[str, Any]:
    """Run one deterministic floating-base tennis rally trial (1 or more feeds)."""
    cfg = (
        rig_config
        if rig_config is not None
        else shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=True,
            racket_weld_enabled=bool(trial.racket_weld_enabled),
            court_protection=True,
            court_covering="elastomer_rubber",
        )
    )
    first_pos = trial.feeds[0].start_pos_m
    spec, rig_meta = build_tennis_rally_scene_spec(
        rig_config=cfg,
        ball_spawn_xyz=first_pos,
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)

    for i in range(int(model.neq)):
        if (mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or "") == "pelvis_weld_stand":
            raise RuntimeError("pelvis_weld_stand must not exist in tennis_rally")

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topology = wqp.build_coupling_topology()
    ctrl_obj = UnweldedTennisRallyController(
        model, topology, data_ref=data, aim_center_court=aim_center_court
    )
    ctrl_obj.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)

    ball_bid = int(model.body(TENNIS_BALL_BODY_NAME).id)
    ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TENNIS_BALL_GEOM_NAME))
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    net_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TENNIS_NET_GEOM_NAME))
    ball_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint"))
    ball_qadr = int(model.jnt_qposadr[ball_jid])
    ball_vadr = int(model.jnt_dofadr[ball_jid])
    pelvis_id = int(model.body("pelvis").id)
    full_body_id = int(model.body("Full Body").id)
    racket_gids = ctrl_obj.racket_geom_ids

    dt_s = float(model.opt.timestep)
    step_dt = dt_s * TENNIS_FRAME_SKIP
    total_steps = max(1, int(round(float(trial.duration_s) / step_dt)))
    feed_launch_steps = [int(round(float(f.launch_time_s) / step_dt)) for f in trial.feeds]

    feed_stats: list[dict[str, Any]] = [
        {
            "feed_index": idx,
            "expected_side": f.expected_side,
            "launched": False,
            "bounced_before_hit": False,
            "racket_contact": False,
            "racket_contact_peak_n": 0.0,
            "hit_net": False,
            "cleared_net": False,
            "net_crossing_z_m": None,
            "landed_in_bounds": False,
            "landing_xy_m": None,
        }
        for idx, f in enumerate(trial.feeds)
    ]

    active_feed = -1
    max_pelvis_tilt = 0.0
    end_tilt = 0.0
    end_com_speed = 0.0
    fbuf = np.zeros(6, dtype=np.float64)

    for step_k in range(total_steps):
        # Launch scheduled feed (resetting ONLY the ball freejoint; robot never resets).
        for idx, lstep in enumerate(feed_launch_steps):
            if step_k == lstep:
                fspec = trial.feeds[idx]
                data.qpos[ball_qadr : ball_qadr + 3] = fspec.start_pos_m
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 3] = fspec.launch_vel_mps
                data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                mujoco.mj_forward(model, data)
                active_feed = idx
                feed_stats[idx]["launched"] = True
                break

        if active_feed < 0:
            data.qpos[ball_qadr : ball_qadr + 3] = first_pos
            data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[ball_vadr : ball_vadr + 6] = 0.0

        if trial.mode == "qp_tennis":
            u, _ = ctrl_obj.compute_ctrl(model, data)
            data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        else:
            data.ctrl[: wqp.ANTHRO_NU] = 0.05

        aborted = False
        for _ in range(TENNIS_FRAME_SKIP):
            prev_by = float(data.body(ball_bid).xpos[1])
            prev_bz = float(data.body(ball_bid).xpos[2])
            mujoco.mj_step(model, data)
            snap = monitor.sample_substep(model, data)
            if not snap["nan_free"]:
                aborted = True
                break
            if active_feed >= 0:
                fs = feed_stats[active_feed]
                bp = data.body(ball_bid).xpos
                bx, by, bz = float(bp[0]), float(bp[1]), float(bp[2])
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != ball_gid and g2 != ball_gid:
                        continue
                    other_g = g2 if g1 == ball_gid else g1
                    fbuf.fill(0.0)
                    mujoco.mj_contactForce(model, data, cid, fbuf)
                    fn = abs(float(fbuf[0]))
                    if fn <= 1e-4:
                        continue
                    if other_g in racket_gids:
                        fs["racket_contact"] = True
                        fs["racket_contact_peak_n"] = max(
                            float(fs["racket_contact_peak_n"]), fn
                        )
                    elif other_g == net_gid and fs["racket_contact"]:
                        fs["hit_net"] = True
                    elif other_g == floor_gid:
                        if not fs["racket_contact"] and by > TENNIS_NET_Y_M:
                            fs["bounced_before_hit"] = True
                        elif fs["racket_contact"] and fs["landing_xy_m"] is None and by < TENNIS_NET_Y_M:
                            fs["landing_xy_m"] = [round(bx, 4), round(by, 4)]
                            in_box = bool(
                                OPPONENT_BOX_X_MIN <= bx <= OPPONENT_BOX_X_MAX
                                and OPPONENT_BOX_Y_MIN <= by <= OPPONENT_BOX_Y_MAX
                            )
                            fs["landed_in_bounds"] = in_box

                # Net crossing check after racket contact (heading -Y across y = -4.0).
                if fs["racket_contact"] and (not fs["cleared_net"]) and prev_by > TENNIS_NET_Y_M >= by:
                    denom = max(prev_by - by, 1e-9)
                    frac = min(1.0, max(0.0, (prev_by - TENNIS_NET_Y_M) / denom))
                    z_cross = prev_bz + frac * (bz - prev_bz)
                    fs["net_crossing_z_m"] = round(float(z_cross), 4)
                    if z_cross >= TENNIS_NET_HEIGHT_M and not fs["hit_net"]:
                        fs["cleared_net"] = True

        if aborted:
            break

        mujoco.mj_subtreeVel(model, data)
        tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        max_pelvis_tilt = max(max_pelvis_tilt, tilt)
        end_tilt = tilt
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))

    for fs in feed_stats:
        fs["racket_contact_peak_n"] = round(float(fs["racket_contact_peak_n"]), 2)
        fs["returned_cleanly"] = bool(
            fs["racket_contact"] and fs["cleared_net"] and fs["landed_in_bounds"]
        )

    rig_sum = monitor.summary()
    returns_ok = sum(1 for fs in feed_stats if fs["returned_cleanly"])
    all_returned = bool(returns_ok == len(feed_stats))

    failures: list[str] = []
    if not rig_sum["nan_free"]:
        failures.append("non_finite_state")
    if rig_sum["racket_released"]:
        failures.append("racket_unplanned_release")
    if rig_sum["racket_floor_scrapes"] > 0:
        failures.append("racket_court_scrape")
    if rig_sum["non_rubber_floor_contacts"] != 0:
        failures.append("non_rubber_court_contact")
    if trial.expect_all_returned:
        if not all_returned:
            failures.append(f"incomplete_returns:{returns_ok}/{len(feed_stats)}")
        if rig_sum["tether_peak_tension_n"] > 1e-6:
            failures.append("tether_engaged_during_normal_rally")
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.80:
            failures.append("robot_collapsed_during_rally")
        if (rig_sum["racket_min_floor_clearance_mm"] or 0.0) < 40.0:
            failures.append("racket_clearance_below_40mm")
        if end_tilt > 16.0:
            failures.append("post_rally_tilt_too_high")

    passed = not failures
    return {
        "schema": TENNIS_RALLY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "trial_name": trial.name,
        "passed": passed,
        "failure_reason": failures[0] if failures else None,
        "failure_reasons": failures,
        "rig_meta": rig_meta,
        "summary": {
            "feeds_total": len(feed_stats),
            "feeds_returned": returns_ok,
            "all_returned": all_returned,
            "max_pelvis_tilt_deg": round(float(max_pelvis_tilt), 3),
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "end_com_speed_mps": round(float(end_com_speed), 4),
            **rig_sum,
        },
        "feeds": feed_stats,
    }


def build_default_tennis_trials() -> tuple[TennisTrialSpec, ...]:
    """Return the 6 dynamic tennis rally trials (paired with restitution calibration = 7 checks)."""
    # Novice/intermediate bounce feeds that clear the 0.914 m net cleanly (~1.22 m at y=-4.0),
    # bounce once on the robot's court (y ~ -2.35..-2.45 m), and rise into the waist/chest
    # strike zone (z ~ 0.85..1.08 m) at y = -0.20 m.
    fh_straight = TennisFeedSpec(
        launch_time_s=0.80,
        start_pos_m=(-0.52, -7.20, 1.72),
        launch_vel_mps=solve_bounce_feed_velocity((-0.52, -7.20, 1.72), (-0.52, -2.15), 0.70),
        expected_side="forehand",
    )
    fh_crosscourt = TennisFeedSpec(
        launch_time_s=0.80,
        start_pos_m=(0.15, -7.40, 1.74),
        launch_vel_mps=solve_bounce_feed_velocity((0.15, -7.40, 1.74), (-0.36, -2.15), 0.71),
        expected_side="forehand",
    )
    bh_straight = TennisFeedSpec(
        launch_time_s=0.80,
        start_pos_m=(-0.30, -7.20, 1.90),
        launch_vel_mps=solve_bounce_feed_velocity((-0.30, -7.20, 1.90), (0.20, -2.30), 0.70),
        expected_side="backhand",
    )
    rally_feeds = (
        bh_straight,
        TennisFeedSpec(
            launch_time_s=4.40,
            start_pos_m=fh_straight.start_pos_m,
            launch_vel_mps=fh_straight.launch_vel_mps,
            expected_side="forehand",
        ),
        TennisFeedSpec(
            launch_time_s=8.00,
            start_pos_m=fh_crosscourt.start_pos_m,
            launch_vel_mps=fh_crosscourt.launch_vel_mps,
            expected_side="forehand",
        ),
    )
    return (
        TennisTrialSpec(
            name="forehand_straight_return",
            feeds=(fh_straight,),
            duration_s=4.0,
        ),
        TennisTrialSpec(
            name="forehand_crosscourt_return",
            feeds=(fh_crosscourt,),
            duration_s=4.0,
        ),
        TennisTrialSpec(
            name="backhand_return",
            feeds=(bh_straight,),
            duration_s=4.5,
        ),
        TennisTrialSpec(
            name="three_ball_consecutive_rally",
            feeds=rally_feeds,
            duration_s=11.6,
        ),
        TennisTrialSpec(
            name="fail_closed_tonic_misses_and_arrests",
            feeds=(fh_straight,),
            duration_s=3.4,
            mode="tonic",
        ),
        TennisTrialSpec(
            name="fail_closed_unanchored_racket",
            feeds=(fh_straight,),
            duration_s=2.6,
            racket_weld_enabled=False,
        ),
    )


def run_tennis_rally_suite() -> dict[str, Any]:
    """Run the 7-check Milestone 21 Track C tennis rally verification suite."""
    bounce_cal = calibrate_tennis_ball_restitution()
    trials: dict[str, dict[str, Any]] = {}
    for tspec in build_default_tennis_trials():
        trials[tspec.name] = run_tennis_rally_trial(tspec)

    checks = {
        "ball_bounce_restitution_calibrated": bool(bounce_cal["passed"]),
        "forehand_straight_return": bool(trials["forehand_straight_return"]["passed"]),
        "forehand_crosscourt_return": bool(trials["forehand_crosscourt_return"]["passed"]),
        "backhand_return": bool(trials["backhand_return"]["passed"]),
        "three_ball_consecutive_rally": bool(trials["three_ball_consecutive_rally"]["passed"]),
        "fail_closed_tonic_misses_and_arrests": bool(
            (not trials["fail_closed_tonic_misses_and_arrests"]["passed"])
            and trials["fail_closed_tonic_misses_and_arrests"]["summary"]["nan_free"]
            and trials["fail_closed_tonic_misses_and_arrests"]["summary"]["tether_arrest_engaged"]
            and (trials["fail_closed_tonic_misses_and_arrests"]["summary"]["min_pelvis_z_m"] or 0.0) >= 0.60
        ),
        "fail_closed_unanchored_racket": bool(
            (not trials["fail_closed_unanchored_racket"]["passed"])
            and trials["fail_closed_unanchored_racket"]["summary"]["nan_free"]
            and trials["fail_closed_unanchored_racket"]["summary"]["racket_released"]
        ),
    }
    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    return {
        "schema": TENNIS_RALLY_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 Milestone 21 Track C floating-base "
            "416-muscle tennis rally verification suite (dt=0.001 s anti-tunneling, "
            "ITF restitution calibration, forehand/backhand returns + 3-ball continuous "
            "rally over 0.914 m net into opponent court box with zero tether load and "
            "zero court scrape, plus 2 fail-closed safety checks)."
        ),
        "passed": bool(all(checks.values()) and not failure_reasons),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "bounce_calibration": bounce_cal,
        "trials": trials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unwelded 416-muscle tennis rally suite.")
    parser.add_argument("--mode", choices=("nominal", "suite"), default="suite")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.mode == "nominal":
        report = run_tennis_rally_trial(build_default_tennis_trials()[0])
    else:
        report = run_tennis_rally_suite()
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="ascii")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
