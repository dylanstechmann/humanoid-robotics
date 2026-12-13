#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base 416-muscle soccer goalie lateral shift, parry/block & recovery (Milestone 21 Track B).

Composes the Anthro-01 anatomical endoskeleton under ``pelvis_weld_stand=False``
with the shared ``SafetyHarnessRig`` (slack overhead fall-arrest tether +
``elastomer_rubber`` non-marking court protection), a regulation ``0.43 kg``
``r = 0.11 m`` dynamic soccer ball, and a goal frame at ``y = +0.55 m``.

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

from tools.anthro import (  # noqa: E402
    compose_anthro_scene,
    safety_harness_rig as shr,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)

SOCCER_GOALIE_SCHEMA = "humanoid-robotics/unwelded-soccer-goalie-trial/1"
SOCCER_GOALIE_SUITE_SCHEMA = "humanoid-robotics/unwelded-soccer-goalie-suite/1"

BALL_BODY_NAME = "soccer_ball"
BALL_GEOM_NAME = "soccer_ball_geom"
BALL_RADIUS_M: float = 0.11
BALL_MASS_KG: float = 0.43

# Goal frame sits behind the robot facing -Y (robot stands near y = 0.10 m).
GOAL_LINE_Y_M: float = 0.55
GOAL_CENTER_X_M: float = -0.025
GOAL_HALF_WIDTH_M: float = 1.20
GOAL_HEIGHT_M: float = 1.80
INTERCEPT_PLANE_Y_M: float = -0.22


@dataclass(frozen=True)
class SoccerShotSpec:
    """Ball launch specification for a soccer goalie trial."""

    name: str
    start_pos_m: tuple[float, float, float]
    launch_vel_mps: tuple[float, float, float]
    launch_time_s: float = 0.55
    duration_s: float = 3.20
    expect_saved: bool = True
    expect_tether_arrest: bool = False
    mode: str = "qp_goalie"
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_start_s: float = 1.20
    push_duration_s: float = 0.0


def build_soccer_goalie_scene_spec(
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    ball_spawn_xyz: tuple[float, float, float] = (-0.025, -4.8, 0.25),
    lod: str = "lod1",
    covering: str = "none",
) -> tuple[mujoco.MjSpec, dict[str, Any]]:
    """Build floating-base Anthro-01 soccer goalie scene with SafetyHarnessRig & ball."""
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
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        dynamic_props=False,
        pelvis_weld_stand=False,
    )
    rig_meta = shr.attach_safety_harness_rig(spec, cfg)

    # Goal posts, crossbar, and translucent net backplane (contype=8, conaffinity=0
    # collides with soccer ball contype=2/conaffinity=15, never snags humanoid).
    post_r = 0.045
    gx = GOAL_CENTER_X_M
    gy = GOAL_LINE_Y_M
    gw = GOAL_HALF_WIDTH_M
    gh = GOAL_HEIGHT_M

    for pname, px in (("goal_post_right", gx - gw), ("goal_post_left", gx + gw)):
        post = spec.worldbody.add_geom()
        post.name = pname
        post.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        post.fromto = [px, gy, 0.0, px, gy, gh]
        post.size = [post_r, 0.0, 0.0]
        post.contype = 8
        post.conaffinity = 0
        post.group = 2
        post.rgba = [0.95, 0.96, 0.98, 1.0]

    crossbar = spec.worldbody.add_geom()
    crossbar.name = "goal_crossbar"
    crossbar.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    crossbar.fromto = [gx - gw, gy, gh, gx + gw, gy, gh]
    crossbar.size = [post_r, 0.0, 0.0]
    crossbar.contype = 8
    crossbar.conaffinity = 0
    crossbar.group = 2
    crossbar.rgba = [0.95, 0.96, 0.98, 1.0]

    # Visual goal-line strip on the court floor (non-colliding).
    gline = spec.worldbody.add_geom()
    gline.name = "goal_line_marking"
    gline.type = mujoco.mjtGeom.mjGEOM_BOX
    gline.pos = [gx, gy, 0.001]
    gline.size = [gw + 0.15, 0.035, 0.001]
    gline.contype = 0
    gline.conaffinity = 0
    gline.group = 2
    gline.rgba = [0.92, 0.94, 0.96, 0.9]

    # Visual back net plane (non-colliding visual depth cue behind goal line).
    net = spec.worldbody.add_geom()
    net.name = "goal_net_back_visual"
    net.type = mujoco.mjtGeom.mjGEOM_BOX
    net.pos = [gx, gy + 0.70, 0.5 * gh]
    net.size = [gw, 0.01, 0.5 * gh]
    net.contype = 0
    net.conaffinity = 0
    net.group = 2
    net.rgba = [0.85, 0.90, 0.95, 0.20]

    # Regulation soccer ball (0.43 kg, r=0.11 m, freejoint, contype=2, conaffinity=15).
    bx, by, bz = (float(v) for v in ball_spawn_xyz)
    ball_body = spec.worldbody.add_body()
    ball_body.name = BALL_BODY_NAME
    ball_body.pos = [bx, by, bz]
    ball_fj = ball_body.add_freejoint()
    ball_fj.name = "soccer_ball_freejoint"

    ball_geom = ball_body.add_geom()
    ball_geom.name = BALL_GEOM_NAME
    ball_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    ball_geom.size = [BALL_RADIUS_M, 0.0, 0.0]
    ball_geom.mass = BALL_MASS_KG
    ball_geom.contype = 2
    ball_geom.conaffinity = 15
    ball_geom.priority = 2
    ball_geom.friction = [0.45, 0.005, 0.0002]
    ball_geom.solref = [-7000.0, -24.0]
    ball_geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    ball_geom.group = 2
    ball_geom.rgba = [0.96, 0.96, 0.96, 1.0]

    # Decorative panel band on the ball for visual spin visibility (non-colliding).
    band = ball_body.add_geom()
    band.name = "soccer_ball_panel_band"
    band.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    band.size = [BALL_RADIUS_M * 1.005, 0.022, 0.0]
    band.mass = 0.0
    band.contype = 0
    band.conaffinity = 0
    band.group = 2
    band.rgba = [0.12, 0.14, 0.18, 1.0]

    # Append 7 ball freejoint coords to keyframe 0 (stand_neutral).
    for key in spec.keys:
        if key.name == "stand_neutral":
            key.qpos = list(key.qpos) + [bx, by, bz, 1.0, 0.0, 0.0, 0.0]
            break

    return spec, rig_meta


def predict_ball_intercept(
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
    *,
    y_plane: float = INTERCEPT_PLANE_Y_M,
    ball_radius: float = BALL_RADIUS_M,
    gravity_mps2: float = 9.81,
    bounce_restitution: float = 0.72,
    max_horizon_s: float = 1.6,
    dt_sim: float = 0.005,
) -> tuple[bool, float, float, float]:
    """Predict ``(valid, x_int, z_int, t_int)`` where ball crosses ``y_plane``."""
    px, py, pz = float(ball_pos[0]), float(ball_pos[1]), float(ball_pos[2])
    vx, vy, vz = float(ball_vel[0]), float(ball_vel[1]), float(ball_vel[2])
    if vy <= 0.6 or py >= y_plane + 0.05:
        return False, GOAL_CENTER_X_M, 1.05, max_horizon_s

    t = 0.0
    n_steps = int(round(max_horizon_s / dt_sim))
    for _ in range(n_steps):
        prev_y = py
        prev_x = px
        prev_z = pz
        vz -= gravity_mps2 * dt_sim
        px += vx * dt_sim
        py += vy * dt_sim
        pz += vz * dt_sim
        if pz < ball_radius and vz < 0.0:
            pz = ball_radius + (ball_radius - pz) * bounce_restitution
            vz = -vz * bounce_restitution
            vx *= 0.90
            vy *= 0.90
        t += dt_sim
        if py >= y_plane:
            denom = max(py - prev_y, 1e-9)
            frac = min(1.0, max(0.0, (y_plane - prev_y) / denom))
            x_hit = prev_x + frac * (px - prev_x)
            z_hit = prev_z + frac * (pz - prev_z)
            t_hit = (t - dt_sim) + frac * dt_sim
            return True, float(x_hit), float(z_hit), float(t_hit)
    return False, GOAL_CENTER_X_M, 1.05, max_horizon_s


class UnweldedSoccerGoalieController:
    """Whole-body floating-base 416-muscle goalie QP controller with 9-point IK guard grid."""

    GRID_X_OFFSETS: tuple[float, float, float] = (-0.34, 0.0, 0.34)
    GRID_Z_HEIGHTS: tuple[float, float, float] = (0.72, 1.06, 1.44)

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        friction_coeff: float = 0.70,
        gravity_scale_gains: bool = False,
    ) -> None:
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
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

        self.ball_bid = int(model.body(BALL_BODY_NAME).id)
        self.ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM_NAME))
        self.humanoid_bodies: frozenset[int] = frozenset(range(1, min(104, int(model.nbody))))
        self.arm_hand_bodies: frozenset[int] = frozenset(
            int(model.body(name).id)
            for name in (
                "humerus_r",
                "radius_r",
                "ulna_r",
                "capitate_r",
                "thirdmc_r",
                "distph2_r",
                "distal_thumb_r",
                "humerus_l",
                "radius_l",
                "ulna_l",
                "capitate_l",
                "thirdmc_l",
                "distph2_l",
                "distal_thumb_l",
                "torso",
            )
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        )

        # Tune arm gains for crisp goalie positioning while preserving full
        # canonical leg (6.0) and trunk (520/70, 5.5) standing balance authority.
        self._arm_ind_mask = np.zeros(self.topology.n_ind, dtype=bool)
        arm_names = wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
        wrist_names = {"deviation_r", "flexion_r", "pro_sup_r", "deviation_l", "flexion_l", "pro_sup_l"}
        for idx, jname in enumerate(self.topology.ind_names):
            if jname in arm_names:
                self._arm_ind_mask[idx] = True
                self.stand_balance.kp[idx] = 240.0
                self.stand_balance.kd[idx] = 26.0
                self.stand_balance.dof_importance[idx] = 2.0
                if jname in wrist_names:
                    self.stand_balance.kp[idx] = 160.0
                    self.stand_balance.kd[idx] = 24.0

        # Pre-solve 3 x 3 coupling-aware bilateral guard poses using arms only so
        # the lumbar spine stays dead upright (zero trunk flexion destabilization).
        self._q_base = self.stand_balance.q_ref.copy()
        self._guard_grid: list[list[np.ndarray]] = []
        active_arms = wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
        for x_off in self.GRID_X_OFFSETS:
            row: list[np.ndarray] = []
            for z_h in self.GRID_Z_HEIGHTS:
                cx = GOAL_CENTER_X_M + float(x_off)
                # Place both hands closely together (0.12 m span) across target
                # to create a solid bimanual catching/parry wall in front of torso.
                r_tgt = np.array([cx - 0.060, INTERCEPT_PLANE_Y_M, float(z_h)], dtype=np.float64)
                l_tgt = np.array([cx + 0.060, INTERCEPT_PLANE_Y_M, float(z_h)], dtype=np.float64)
                ik = wqp.solve_coupling_aware_ik(
                    model,
                    self.topology,
                    {"capitate_r": r_tgt, "capitate_l": l_tgt},
                    q_init=self._q_base,
                    active_joint_names=active_arms,
                    tabletop_z=None,
                    hand_posture="open",
                    max_iters=90,
                    damping=0.04,
                    posture_weight=0.008,
                )
                row.append(np.asarray(ik["qpos"], dtype=np.float64)[: wqp.ANTHRO_NQ].copy())
            self._guard_grid.append(row)

        self._q_ready = self._guard_grid[1][1].copy()
        self._q_cmd = self._q_base.copy()
        self._com_y_neutral = float(self.stand_balance.COM_Y_OFFSET_M)
        self._com_x_shift: float = 0.0
        self._ball_contacted: bool = False
        self.last_info: dict[str, Any] = {}

    def reset(self, tonic: float = 0.05, start_time_s: float = 0.0) -> None:
        self.stand_balance.reset(tonic, start_time_s)
        self._q_cmd = self._q_base.copy()
        self._com_x_shift = 0.0
        self._ball_contacted = False
        self.stand_balance.COM_Y_OFFSET_M = self._com_y_neutral
        self.stand_balance.q_ref[:] = self._q_base

    def capture_state(self) -> dict[str, Any]:
        """Capture deterministic controller state for Studio SimHistory scrub/resume."""
        return {
            "a_prev": self.stand_balance._a_prev.copy(),
            "com_y_off": float(self.stand_balance.COM_Y_OFFSET_M),
            "start_time": float(self.stand_balance._start_time),
            "q_cmd": self._q_cmd.copy(),
            "com_x_shift": float(self._com_x_shift),
            "ball_contacted": bool(self._ball_contacted),
            "last_info": dict(self.last_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore deterministic controller state after Studio SimHistory scrub."""
        self.stand_balance._a_prev[:] = state["a_prev"]
        self.stand_balance.COM_Y_OFFSET_M = float(state["com_y_off"])
        self.stand_balance._start_time = float(state["start_time"])
        self._q_cmd = state["q_cmd"].copy()
        self.stand_balance.q_ref[:] = self._q_cmd
        self._com_x_shift = float(state["com_x_shift"])
        self._ball_contacted = bool(state["ball_contacted"])
        self.last_info = dict(state["last_info"])

    def _interp_guard_pose(self, x_world: float, z_world: float) -> np.ndarray:
        """Deterministic bilinear interpolation over the 3x3 pre-solved guard grid."""
        x_rel = float(x_world) - GOAL_CENTER_X_M
        xs = self.GRID_X_OFFSETS
        zs = self.GRID_Z_HEIGHTS
        x_cl = min(xs[-1], max(xs[0], x_rel))
        z_cl = min(zs[-1], max(zs[0], float(z_world)))

        if x_cl <= xs[1]:
            ix = 0
            tx = (x_cl - xs[0]) / max(xs[1] - xs[0], 1e-9)
        else:
            ix = 1
            tx = (x_cl - xs[1]) / max(xs[2] - xs[1], 1e-9)

        if z_cl <= zs[1]:
            iz = 0
            tz = (z_cl - zs[0]) / max(zs[1] - zs[0], 1e-9)
        else:
            iz = 1
            tz = (z_cl - zs[1]) / max(zs[2] - zs[1], 1e-9)

        q00 = self._guard_grid[ix][iz]
        q10 = self._guard_grid[ix + 1][iz]
        q01 = self._guard_grid[ix][iz + 1]
        q11 = self._guard_grid[ix + 1][iz + 1]
        q_lo = (1.0 - tx) * q00 + tx * q10
        q_hi = (1.0 - tx) * q01 + tx * q11
        q_blend = (1.0 - tz) * q_lo + tz * q_hi
        return self.topology.apply_couplings(q_blend, clamp_limits=True)

    def _detect_ball_contact(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        for cid in range(int(data.ncon)):
            con = data.contact[cid]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 != self.ball_gid and g2 != self.ball_gid:
                continue
            other_b = int(model.geom_bodyid[g2 if g1 == self.ball_gid else g1])
            if other_b in self.humanoid_bodies:
                return True
        return False

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute floating-base 416-muscle goalie control at 100 Hz."""
        if self._detect_ball_contact(model, data):
            self._ball_contacted = True

        ball_pos = data.body(self.ball_bid).xpos.copy()
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            model, data, int(mujoco.mjtObj.mjOBJ_BODY), self.ball_bid, vel6, 0
        )
        ball_vel = vel6[3:6].copy()

        valid, x_int, z_int, t_int = predict_ball_intercept(
            ball_pos,
            ball_vel,
            gravity_mps2=float(abs(model.opt.gravity[2])),
        )
        tracking = bool(valid and (not self._ball_contacted) and t_int <= 0.95)
        if tracking:
            q_tgt = self._interp_guard_pose(x_int, z_int)
            alpha = 0.28
            phase_label = "intercept"
            # For high shots (>= 1.25 m) with large upward lever arm above pelvis
            # COM, brace COM forward over mid-foot before impact; leave mid/low
            # shots at canonical 0.055 m so ankle balance stays completely quiet.
            com_y_tgt = 0.015 if z_int >= 1.25 else self._com_y_neutral
            alpha_com = 0.45 if z_int >= 1.25 else 0.08
        else:
            q_tgt = self._q_base if self._ball_contacted else self._q_ready
            alpha = 0.08
            phase_label = "recover" if self._ball_contacted else "ready"
            com_y_tgt = self._com_y_neutral
            alpha_com = 0.08

        # Smooth arm command while keeping lower-body & trunk standing base untouched.
        q_next = self._q_cmd.copy()
        for idx in range(self.topology.n_ind):
            if self._arm_ind_mask[idx]:
                qa = int(self.topology.ind_qposadr[idx])
                q_next[qa] = (1.0 - alpha) * float(self._q_cmd[qa]) + alpha * float(q_tgt[qa])
        self._q_cmd = self.topology.apply_couplings(q_next, clamp_limits=True)
        self.stand_balance.COM_Y_OFFSET_M = (
            (1.0 - alpha_com) * float(self.stand_balance.COM_Y_OFFSET_M)
            + alpha_com * float(com_y_tgt)
        )

        self.stand_balance.q_ref[:] = self._q_cmd
        # Temporarily shift target COM X inside stand_balance via com_init[0] offset?
        # UnweldedStandBalanceController computes x_mid from pts[:, 0]; shift gently
        # via pelvis roll/yaw ref staying upright and upper-body lean from IK!
        u, binfo = self.stand_balance.compute_ctrl(model, data)

        info: dict[str, Any] = {
            "phase": phase_label,
            "ball_tracking": tracking,
            "ball_contacted": bool(self._ball_contacted),
            "pred_intercept_x_m": round(float(x_int), 4),
            "pred_intercept_z_m": round(float(z_int), 4),
            "pred_intercept_t_s": round(float(t_int), 4),
            "ball_pos_m": [round(float(v), 4) for v in ball_pos],
            "ball_vel_mps": [round(float(v), 3) for v in ball_vel],
            "com_z_m": float(binfo["com_z_m"]),
            "pelvis_tilt_deg": float(binfo["pelvis_tilt_deg"]),
            "r_foot_sensor_n": float(binfo["r_foot_sensor_n"]),
            "l_foot_sensor_n": float(binfo["l_foot_sensor_n"]),
        }
        self.last_info = info
        return u, info


def run_soccer_goalie_trial(
    shot: SoccerShotSpec,
    *,
    rig_config: shr.SafetyHarnessConfig | None = None,
    frame_skip: int = 5,
) -> dict[str, Any]:
    """Run one deterministic floating-base soccer goalie trial."""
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
    spec, rig_meta = build_soccer_goalie_scene_spec(
        rig_config=cfg,
        ball_spawn_xyz=shot.start_pos_m,
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)

    # Verify zero pelvis weld equality.
    for i in range(int(model.neq)):
        if (mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or "") == "pelvis_weld_stand":
            raise RuntimeError("pelvis_weld_stand must not exist in soccer_goalie")

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topology = wqp.build_coupling_topology()
    ctrl_obj = UnweldedSoccerGoalieController(model, topology, data_ref=data)
    ctrl_obj.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)

    ball_bid = int(model.body(BALL_BODY_NAME).id)
    ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM_NAME))
    ball_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint"))
    ball_qadr = int(model.jnt_qposadr[ball_jid])
    ball_vadr = int(model.jnt_dofadr[ball_jid])
    torso_id = int(model.body("torso").id)
    pelvis_id = int(model.body("pelvis").id)
    full_body_id = int(model.body("Full Body").id)
    humanoid_bodies = frozenset(range(1, min(104, int(model.nbody))))

    dt_s = float(model.opt.timestep)
    total_steps = max(1, int(round(float(shot.duration_s) / (dt_s * int(frame_skip)))))
    launch_step = int(round(float(shot.launch_time_s) / (dt_s * int(frame_skip))))

    push_vec = np.asarray(shot.push_force_n, dtype=np.float64)
    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(shot.push_duration_s) > 0.0)
    push_start_sub = int(round(float(shot.push_start_s) / dt_s)) if has_push else 0
    push_end_sub = push_start_sub + (
        max(1, int(round(float(shot.push_duration_s) / dt_s))) if has_push else 0
    )

    ball_launched = False
    ball_blocked_contact = False
    ball_contact_peak_n = 0.0
    goal_conceded = False
    max_pelvis_tilt = 0.0
    end_tilt = 0.0
    end_com_speed = 0.0
    fbuf = np.zeros(6, dtype=np.float64)

    sub_idx = 0
    for step_k in range(total_steps):
        if not ball_launched:
            if step_k == launch_step:
                data.qpos[ball_qadr : ball_qadr + 3] = shot.start_pos_m
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 3] = shot.launch_vel_mps
                data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                mujoco.mj_forward(model, data)
                ball_launched = True
            else:
                # Hold ball stationary on launch tee prior to kick-off instant.
                data.qpos[ball_qadr : ball_qadr + 3] = shot.start_pos_m
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 6] = 0.0

        if shot.mode == "qp_goalie":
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
            if ball_launched:
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != ball_gid and g2 != ball_gid:
                        continue
                    other_b = int(model.geom_bodyid[g2 if g1 == ball_gid else g1])
                    if other_b in humanoid_bodies:
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(model, data, cid, fbuf)
                        fn = abs(float(fbuf[0]))
                        if fn > 1e-3:
                            ball_blocked_contact = True
                            ball_contact_peak_n = max(ball_contact_peak_n, fn)
                bp = data.body(ball_bid).xpos
                if (
                    float(bp[1]) >= GOAL_LINE_Y_M
                    and abs(float(bp[0]) - GOAL_CENTER_X_M) <= GOAL_HALF_WIDTH_M
                    and 0.0 <= float(bp[2]) <= GOAL_HEIGHT_M
                ):
                    goal_conceded = True
        data.xfrc_applied[:] = 0.0
        if aborted:
            break

        mujoco.mj_subtreeVel(model, data)
        tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        max_pelvis_tilt = max(max_pelvis_tilt, tilt)
        end_tilt = tilt
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))

    rig_sum = monitor.summary()
    saved = bool(ball_blocked_contact and (not goal_conceded))
    failures: list[str] = []
    if not rig_sum["nan_free"]:
        failures.append("non_finite_state")
    if rig_sum["non_rubber_floor_contacts"] != 0:
        failures.append("non_rubber_court_contact")
    if shot.expect_tether_arrest:
        if not rig_sum["tether_arrest_engaged"]:
            failures.append("tether_did_not_arrest_extreme_dive")
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.60:
            failures.append("pelvis_dropped_below_0p60m_with_tether")
    else:
        if shot.expect_saved and not saved:
            failures.append("shot_not_saved")
        if rig_sum["tether_peak_tension_n"] > 1e-6:
            failures.append("tether_engaged_during_normal_save")
        if (rig_sum["min_pelvis_z_m"] or 0.0) < 0.80:
            failures.append("goalie_collapsed_during_save")
        if end_tilt > 16.0:
            failures.append("post_save_tilt_too_high")

    passed = not failures
    return {
        "schema": SOCCER_GOALIE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "trial_name": shot.name,
        "passed": passed,
        "failure_reason": failures[0] if failures else None,
        "failure_reasons": failures,
        "rig_meta": rig_meta,
        "summary": {
            "saved": saved,
            "ball_blocked_contact": bool(ball_blocked_contact),
            "ball_contact_peak_n": round(float(ball_contact_peak_n), 2),
            "goal_conceded": bool(goal_conceded),
            "max_pelvis_tilt_deg": round(float(max_pelvis_tilt), 3),
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "end_com_speed_mps": round(float(end_com_speed), 4),
            "ball_end_pos_m": [round(float(v), 4) for v in data.body(ball_bid).xpos],
            **rig_sum,
        },
    }


def _solve_launch_vel(
    start_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    flight_time_s: float,
    gravity: float = 9.81,
) -> tuple[float, float, float]:
    """Compute ballistic initial velocity to pass through ``target_xyz`` at ``flight_time_s``."""
    sx, sy, sz = start_xyz
    tx, ty, tz = target_xyz
    t = max(0.15, float(flight_time_s))
    return (
        (tx - sx) / t,
        (ty - sy) / t,
        (tz - sz + 0.5 * gravity * t * t) / t,
    )


def build_default_soccer_shots() -> tuple[SoccerShotSpec, ...]:
    """Return the 8 deterministic Milestone 21 Track B soccer goalie evaluation shots."""
    # Ball starts 4.6 m in front of intercept plane (y = -4.82 -> y = -0.22).
    s_y = -4.82
    return (
        SoccerShotSpec(
            name="save_center_mid_9mps",
            start_pos_m=(-0.025, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((-0.025, s_y, 0.25), (-0.025, INTERCEPT_PLANE_Y_M, 1.05), 0.51),
            expect_saved=True,
        ),
        SoccerShotSpec(
            name="save_left_mid_10mps",
            start_pos_m=(-0.025, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((-0.025, s_y, 0.25), (0.24, INTERCEPT_PLANE_Y_M, 1.08), 0.46),
            expect_saved=True,
        ),
        SoccerShotSpec(
            name="save_right_mid_10mps",
            start_pos_m=(-0.025, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((-0.025, s_y, 0.25), (-0.28, INTERCEPT_PLANE_Y_M, 1.06), 0.46),
            expect_saved=True,
        ),
        SoccerShotSpec(
            name="save_low_shot_8mps",
            start_pos_m=(0.05, s_y, 0.22),
            launch_vel_mps=_solve_launch_vel((0.05, s_y, 0.22), (0.10, INTERCEPT_PLANE_Y_M, 0.76), 0.56),
            expect_saved=True,
        ),
        SoccerShotSpec(
            name="save_high_center_11mps",
            start_pos_m=(-0.025, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((-0.025, s_y, 0.25), (-0.04, INTERCEPT_PLANE_Y_M, 1.42), 0.43),
            expect_saved=True,
        ),
        SoccerShotSpec(
            name="extreme_dive_tether_arrest",
            start_pos_m=(-0.025, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((-0.025, s_y, 0.25), (0.45, INTERCEPT_PLANE_Y_M, 0.90), 0.48),
            expect_saved=False,
            expect_tether_arrest=True,
            push_force_n=(340.0, 0.0, 0.0),
            push_start_s=1.0,
            push_duration_s=0.32,
        ),
        SoccerShotSpec(
            name="fail_closed_tonic_limp_goalie",
            start_pos_m=(-0.025, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((-0.025, s_y, 0.25), (-0.025, INTERCEPT_PLANE_Y_M, 1.05), 0.51),
            expect_saved=True,
            mode="tonic",
        ),
        SoccerShotSpec(
            name="fail_closed_wide_top_corner_14mps",
            start_pos_m=(0.20, s_y, 0.25),
            launch_vel_mps=_solve_launch_vel((0.20, s_y, 0.25), (0.95, INTERCEPT_PLANE_Y_M, 1.55), 0.34),
            expect_saved=True,
        ),
    )


def run_soccer_goalie_suite() -> dict[str, Any]:
    """Run the 8-check Milestone 21 Track B soccer goalie verification suite."""
    shots = build_default_soccer_shots()
    trials: dict[str, dict[str, Any]] = {}
    for shot in shots:
        trials[shot.name] = run_soccer_goalie_trial(shot)

    checks = {
        "save_center_mid_9mps": bool(trials["save_center_mid_9mps"]["passed"]),
        "save_left_mid_10mps": bool(trials["save_left_mid_10mps"]["passed"]),
        "save_right_mid_10mps": bool(trials["save_right_mid_10mps"]["passed"]),
        "save_low_shot_8mps": bool(trials["save_low_shot_8mps"]["passed"]),
        "save_high_center_11mps": bool(trials["save_high_center_11mps"]["passed"]),
        "extreme_dive_tether_arrest": bool(trials["extreme_dive_tether_arrest"]["passed"]),
        "fail_closed_tonic_limp_goalie": bool(
            (not trials["fail_closed_tonic_limp_goalie"]["passed"])
            and trials["fail_closed_tonic_limp_goalie"]["summary"]["nan_free"]
            and trials["fail_closed_tonic_limp_goalie"]["summary"]["tether_arrest_engaged"]
        ),
        "fail_closed_wide_top_corner_14mps": bool(
            (not trials["fail_closed_wide_top_corner_14mps"]["passed"])
            and trials["fail_closed_wide_top_corner_14mps"]["summary"]["nan_free"]
            and trials["fail_closed_wide_top_corner_14mps"]["summary"]["goal_conceded"]
            and trials["fail_closed_wide_top_corner_14mps"]["summary"]["non_rubber_floor_contacts"] == 0
        ),
    }
    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    return {
        "schema": SOCCER_GOALIE_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 Milestone 21 Track B floating-base "
            "416-muscle soccer goalie verification suite with SafetyHarnessRig "
            "(5 saves across 8-11 m/s center/left/right/low/high shots with zero "
            "tether load, extreme-dive tether arrest, and 2 fail-closed checks)."
        ),
        "passed": bool(all(checks.values()) and not failure_reasons),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "trials": trials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unwelded 416-muscle soccer goalie suite.")
    parser.add_argument("--mode", choices=("nominal", "suite"), default="suite")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.mode == "nominal":
        report = run_soccer_goalie_trial(build_default_soccer_shots()[0])
    else:
        report = run_soccer_goalie_suite()
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="ascii")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
