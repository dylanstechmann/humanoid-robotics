#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base unwelded 416-muscle dynamic standing balance and push recovery.

Pure ``mujoco==4.1.0`` + ``numpy`` module driving the floating-base
(``pelvis_weld_stand=False``) 84.265 kg Anthro-01 humanoid exclusively through
its 416 Hill-type musculotendon actuators under full gravity (``-9.81 m/s^2``):

1. **Centroidal Momentum + Bilateral Foot GRF FISTA QP:** Computes desired COM
   and pelvis-orientation restoring wrenches from live COM state, pelvis frame,
   and bilateral foot touch sensors (``r_foot``, ``r_toes``, ``l_foot``,
   ``l_toes``), allocating friction-cone-bounded ground reaction forces across
   bilateral heel and toe support points using CPU-deterministic MuJoCo C-BLAS
   operations (``_det_*``).
2. **71-DOF Linearized Hill-Muscle FISTA Box QP:** Projects inverse-dynamics
   gravity/bias compensation minus desired foot GRF generalized forces plus
   postural PD across the 14 independent bilateral leg DOFs, 3 trunk DOFs, and
   upper body onto all 416 Hill muscles.
3. **Strict Physical Integrity:** Zero pelvis weld, zero external root-body
   stabilizing wrenches or springs, zero gravity scaling. External impulse is
   applied ONLY as the destabilizing horizontal torso push during explicit
   push-recovery tests.
"""

from __future__ import annotations

import argparse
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

from tools.anthro import compose_anthro_scene  # noqa: E402
from tools.anthro import workbench_reach_qp as wqp  # noqa: E402

STAND_BALANCE_SCHEMA = "humanoid-robotics/unwelded-stand-balance/1"
STAND_BALANCE_SUITE_SCHEMA = "humanoid-robotics/unwelded-stand-balance-suite/1"

DEFAULT_STAND_BALANCE_THRESHOLDS: dict[str, float | int] = {
    "min_duration_s": 5.0,
    "min_com_z_m": 0.78,
    "max_pelvis_tilt_deg": 15.0,
    "max_end_pelvis_tilt_deg": 12.0,
    "min_bilateral_support_ratio": 0.85,
    "min_end_foot_contact_n": 20.0,
    "min_end_total_foot_sensor_n": 50.0,
    "max_end_com_speed_mps": 0.25,
}


def compute_pelvis_tilt_deg(data: mujoco.MjData, pelvis_body_id: int | None = None) -> float:
    """Compute pelvis tilt angle in degrees from world vertical (+Z).

    In Anthro-01's canonical pelvis frame, local ``+Y`` (column 1 of ``xmat``)
    aligns with world ``+Z`` in ``stand_neutral``.
    """
    bid = (
        int(data.body("pelvis").id)
        if pelvis_body_id is None
        else int(pelvis_body_id)
    )
    up_cos = float(data.body(bid).xmat.reshape(3, 3)[2, 1])
    if not math.isfinite(up_cos):
        return float("nan")
    return math.degrees(math.acos(min(1.0, max(-1.0, up_cos))))


def compute_foot_floor_contact_forces(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    right_foot_bodies: set[int] | None = None,
    left_foot_bodies: set[int] | None = None,
    force_buf: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Sum real MuJoCo floor normal contact forces on right and left feet."""
    r_ids = (
        {int(model.body("calcn_r").id), int(model.body("toes_r").id)}
        if right_foot_bodies is None
        else right_foot_bodies
    )
    l_ids = (
        {int(model.body("calcn_l").id), int(model.body("toes_l").id)}
        if left_foot_bodies is None
        else left_foot_bodies
    )
    buf = np.zeros(6, dtype=np.float64) if force_buf is None else force_buf
    r_n = 0.0
    l_n = 0.0
    finite = True
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        is_r = (b1 == 0 and b2 in r_ids) or (b2 == 0 and b1 in r_ids)
        is_l = (b1 == 0 and b2 in l_ids) or (b2 == 0 and b1 in l_ids)
        if not (is_r or is_l):
            continue
        buf.fill(0.0)
        mujoco.mj_contactForce(model, data, idx, buf)
        fn = float(buf[0])
        if not math.isfinite(fn):
            finite = False
            continue
        if is_r:
            r_n += max(0.0, fn)
        elif is_l:
            l_n += max(0.0, fn)
    return r_n, l_n, finite


def rot_z(yaw_rad: float) -> np.ndarray:
    """Return a 3x3 world-Z horizontal rotation matrix (CCW left turn positive)."""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def compute_pelvis_yaw_rad(
    data: mujoco.MjData,
    pelvis_id: int,
    r_pelvis_init: np.ndarray,
) -> float:
    """Return horizontal pelvis yaw (rad) relative to ``stand_neutral`` (-Y forward, +CCW)."""
    r_pelvis = data.body(pelvis_id).xmat.reshape(3, 3)
    r_rel = wqp._det_matmat(r_pelvis, np.ascontiguousarray(r_pelvis_init.T))
    fwd_xy = wqp._det_matvec(r_rel, np.array([0.0, -1.0, 0.0], dtype=np.float64))
    return float(math.atan2(float(fwd_xy[0]), float(-fwd_xy[1])))


def solve_grf_fista(
    contact_points: np.ndarray,
    com_pos: np.ndarray,
    desired_force: np.ndarray,
    desired_torque: np.ndarray,
    *,
    w_vec: tuple[float, float, float, float, float, float] = (
        2.5,
        2.5,
        2.5,
        4.0,
        4.0,
        1.5,
    ),
    friction_coeff: float = 0.70,
    max_iters: int = 80,
    point_reg_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Solve friction-cone-bounded multi-point foot GRF QP using deterministic C-BLAS."""
    pts = np.ascontiguousarray(contact_points, dtype=np.float64)
    k_count = int(pts.shape[0])
    grasp = np.zeros((6, 3 * k_count), dtype=np.float64)
    for k in range(k_count):
        grasp[0:3, 3 * k : 3 * k + 3] = np.eye(3, dtype=np.float64)
        rx = float(pts[k, 0] - com_pos[0])
        ry = float(pts[k, 1] - com_pos[1])
        rz = float(pts[k, 2] - com_pos[2])
        grasp[3, 3 * k + 1] = -rz
        grasp[3, 3 * k + 2] = ry
        grasp[4, 3 * k + 0] = rz
        grasp[4, 3 * k + 2] = -rx
        grasp[5, 3 * k + 0] = -ry
        grasp[5, 3 * k + 1] = rx

    weights = np.asarray(w_vec, dtype=np.float64).reshape(6)
    gw = grasp * weights[:, None]
    rhs = np.concatenate((desired_force, desired_torque)) * weights

    reg_diag = np.zeros(3 * k_count, dtype=np.float64)
    for k in range(k_count):
        scale_k = 1.0 if point_reg_weights is None else float(point_reg_weights[k])
        reg_diag[3 * k + 0] = 1e-4 * scale_k
        reg_diag[3 * k + 1] = 1e-4 * scale_k
        reg_diag[3 * k + 2] = 1e-5 * scale_k

    hess = wqp._det_mattmat(gw, gw) + np.diag(reg_diag)
    g_rhs = wqp._det_mattvec(gw, rhs)

    # Deterministic spectral-norm bound via power iteration with MuJoCo C-BLAS.
    vec = np.ones(3 * k_count, dtype=np.float64) / math.sqrt(float(3 * k_count))
    eig_max = 1.0
    for _ in range(30):
        hv = wqp._det_matvec(hess, vec)
        nrm = wqp._det_norm(hv)
        if nrm <= 1e-18:
            eig_max = 1.0
            break
        vec = hv / nrm
        eig_max = wqp._det_dot(vec, wqp._det_matvec(hess, vec))
    inv_l = 1.0 / max(eig_max * 1.02, 1e-6)

    f = np.zeros(3 * k_count, dtype=np.float64)
    f[2::3] = max(float(desired_force[2]), 0.0) / float(k_count)
    y = f.copy()
    t = 1.0
    mu = float(friction_coeff)

    for _ in range(int(max_iters)):
        grad = wqp._det_matvec(hess, y) - g_rhs
        fn = y - inv_l * grad
        for k in range(k_count):
            fz = max(0.0, float(fn[3 * k + 2]))
            lim = mu * fz
            fn[3 * k + 0] = min(lim, max(-lim, float(fn[3 * k + 0])))
            fn[3 * k + 1] = min(lim, max(-lim, float(fn[3 * k + 1])))
            fn[3 * k + 2] = fz
        diff = fn - f
        if float(np.max(np.abs(diff))) < 1e-5:
            f = fn
            break
        if wqp._det_dot(y - fn, diff) > 0.0:
            t = 1.0
            y = fn.copy()
        else:
            tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = fn + ((t - 1.0) / tn) * diff
            t = tn
        f = fn
    return f.reshape(k_count, 3)


def solve_bilateral_grf_fista(
    contact_points: np.ndarray,
    com_pos: np.ndarray,
    desired_force: np.ndarray,
    desired_torque: np.ndarray,
    *,
    friction_coeff: float = 0.70,
    max_iters: int = 80,
    point_reg_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Solve friction-cone-bounded multi-point foot GRF QP using deterministic C-BLAS."""
    return solve_grf_fista(
        contact_points,
        com_pos,
        desired_force,
        desired_torque,
        w_vec=(2.5, 2.5, 2.5, 4.0, 4.0, 1.5),
        friction_coeff=friction_coeff,
        max_iters=max_iters,
        point_reg_weights=point_reg_weights,
    )


class UnweldedStandBalanceController:
    """Whole-body floating-base GRF + 71-DOF Hill-muscle FISTA QP balance controller."""

    COM_Y_OFFSET_M: float = 0.055
    COM_Z_DROP_M: float = 0.005
    COM_RAMP_S: float = 1.2
    FRICTION_COEFF: float = 0.70

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        markovian_mode: bool = False,
        gravity_scale_gains: bool = False,
        friction_coeff: float | None = None,
        reg_smooth: float = 5e-3,
    ) -> None:
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.markovian_mode = bool(markovian_mode)
        self.gravity_scale_gains = bool(gravity_scale_gains)
        if not math.isfinite(float(reg_smooth)) or float(reg_smooth) < 0.0:
            raise ValueError(f"reg_smooth must be finite and >= 0.0, got {reg_smooth!r}")
        self.reg_smooth = float(reg_smooth)
        self._friction_coeff = (
            float(self.FRICTION_COEFF)
            if friction_coeff is None
            else float(friction_coeff)
        )
        d_init = mujoco.MjData(model) if data_ref is None else data_ref
        if data_ref is None:
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_init, 0)
            mujoco.mj_forward(model, d_init)

        self.total_mass_kg = float(np.sum(model.body_mass[:104]))
        if self.total_mass_kg <= 1.0:
            self.total_mass_kg = float(np.sum(model.body_mass))
        self.gravity_mps2 = float(abs(model.opt.gravity[2]))
        self.full_body_id = int(model.body("Full Body").id)
        self.pelvis_id = int(model.body("pelvis").id)
        self.calcn_r_id = int(model.body("calcn_r").id)
        self.calcn_l_id = int(model.body("calcn_l").id)
        self.toes_r_id = int(model.body("toes_r").id)
        self.toes_l_id = int(model.body("toes_l").id)

        self.r_pelvis_ref = d_init.body(self.pelvis_id).xmat.reshape(3, 3).copy()
        self._r_pelvis_init = self.r_pelvis_ref.copy()
        self._arrival_yaw_rad: float = 0.0
        self._arrival_bound: bool = False
        self.com_init = d_init.body(self.full_body_id).subtree_com.copy()

        # 8 symmetric bilateral foot support points (2 heel + 2 toe per foot) stored
        # in each foot body's local frame so they follow exact foot kinematics.
        contact_specs: list[tuple[int, str, np.ndarray]] = []
        raw_points: tuple[tuple[int, str, tuple[tuple[float, float, float], ...]], ...] = (
            (self.calcn_r_id, "r", ((-0.095, 0.204, 0.0), (-0.125, 0.204, 0.0))),
            (self.toes_r_id, "r", ((-0.080, 0.015, 0.0), (-0.140, 0.045, 0.0))),
            (self.calcn_l_id, "l", ((0.045, 0.204, 0.0), (0.075, 0.204, 0.0))),
            (self.toes_l_id, "l", ((0.030, 0.015, 0.0), (0.090, 0.045, 0.0))),
        )
        for bid, side, world_pts in raw_points:
            rmat = d_init.body(bid).xmat.reshape(3, 3)
            bpos = d_init.body(bid).xpos
            for wp in world_pts:
                loc = wqp._det_mattvec(rmat, np.asarray(wp, dtype=np.float64) - bpos)
                contact_specs.append((bid, side, loc))
        self.contact_specs = tuple(contact_specs)

        # Slightly unlocked knee/ankle reference posture keeping pelvis upright.
        q_ref = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        for jname, val in (
            ("ankle_angle_r", 0.025),
            ("ankle_angle_l", 0.025),
            ("knee_angle_r", 0.040),
            ("knee_angle_l", 0.040),
            ("hip_flexion_r", 0.020),
            ("hip_flexion_l", 0.020),
        ):
            idx = self.topology.name_to_ind[jname]
            q_ref[int(self.topology.ind_qposadr[idx])] = float(val)
        self.q_ref = self.topology.apply_couplings(q_ref, clamp_limits=True)

        n_ind = self.topology.n_ind
        self.kp = np.zeros(n_ind, dtype=np.float64)
        self.kd = np.zeros(n_ind, dtype=np.float64)
        self.dof_importance = np.zeros(n_ind, dtype=np.float64)
        for idx, jname in enumerate(self.topology.ind_names):
            if jname in wqp.LEG_IND_JOINTS:
                if "mtp" in jname:
                    self.kp[idx] = 15.0
                    self.kd[idx] = 2.0
                    self.dof_importance[idx] = 1.5
                elif "subtalar" in jname:
                    self.kp[idx] = 35.0
                    self.kd[idx] = 8.0
                    self.dof_importance[idx] = 4.5
                elif "ankle" in jname:
                    self.kp[idx] = 35.0
                    self.kd[idx] = 10.0
                    self.dof_importance[idx] = 6.5
                elif "knee" in jname:
                    self.kp[idx] = 140.0
                    self.kd[idx] = 22.0
                    self.dof_importance[idx] = 6.0
                else:
                    self.kp[idx] = 110.0
                    self.kd[idx] = 20.0
                    self.dof_importance[idx] = 6.0
            elif jname in wqp.TRUNK_IND_JOINTS:
                self.kp[idx] = 520.0
                self.kd[idx] = 70.0
                self.dof_importance[idx] = 5.5
            elif jname in wqp.ARM_IND_JOINTS_L or jname in wqp.ARM_IND_JOINTS_R:
                self.kp[idx] = 120.0
                self.kd[idx] = 18.0
                self.dof_importance[idx] = 1.5
            else:
                self.kp[idx] = 10.0
                self.kd[idx] = 1.2
                self.dof_importance[idx] = 0.3

        self._a_prev = np.full(wqp.ANTHRO_NU, 0.05, dtype=np.float64)
        self._dense_moment: np.ndarray | None = None
        self._jacp: np.ndarray | None = None
        self._vel6 = np.zeros(6, dtype=np.float64)
        self._start_time: float = 0.0

    def reset(self, tonic: float = 0.05, start_time: float = 0.0) -> None:
        self._a_prev.fill(float(tonic))
        self._start_time = float(start_time)

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        nu = min(int(model.nu), wqp.ANTHRO_NU)
        self._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)

    def bind_arrival_stance(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        arrival_yaw_rad: float | None = None,
    ) -> dict[str, Any]:
        """Rebind standing references to an arrived post-walk stance without resetting sim.

        Preserves keyframe-0 local ``contact_specs`` on each foot body (which follow exact
        foot kinematics anywhere in world XY/yaw) while updating ``com_init``, yaw-aligned
        upright ``r_pelvis_ref``, arrived leg posture in ``q_ref``, ``_a_prev``, and
        ``_start_time``.
        """
        mujoco.mj_subtreeVel(model, data)
        yaw = (
            compute_pelvis_yaw_rad(data, self.pelvis_id, self._r_pelvis_init)
            if arrival_yaw_rad is None
            else float(arrival_yaw_rad)
        )
        self._arrival_yaw_rad = float(yaw)
        self._arrival_bound = True
        self.r_pelvis_ref = wqp._det_matmat(rot_z(yaw), self._r_pelvis_init)
        com_now = data.body(self.full_body_id).subtree_com.copy()
        self.com_init = np.array(
            [float(com_now[0]), float(com_now[1]), max(float(com_now[2]), float(self.com_init[2]))],
            dtype=np.float64,
        )

        # Preserve arrived stance width, foot yaw, and differential sagittal foot
        # stagger while centering common-mode hip flexion upright so post-walk
        # manipulation does not inherit residual forward pelvis pitch.
        q_arr = data.qpos[: wqp.ANTHRO_NQ].copy()
        q_ref = self.q_ref.copy()
        q_ref[:7] = q_arr[:7]
        hf_r_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["hip_flexion_r"]])
        hf_l_qadr = int(self.topology.ind_qposadr[self.topology.name_to_ind["hip_flexion_l"]])
        hf_diff = 0.5 * (float(q_arr[hf_r_qadr]) - float(q_arr[hf_l_qadr]))
        q_ref[hf_r_qadr] = float(np.clip(0.020 + hf_diff, -0.18, 0.22))
        q_ref[hf_l_qadr] = float(np.clip(0.020 - hf_diff, -0.18, 0.22))
        for jname in (
            "hip_adduction_r",
            "hip_adduction_l",
            "hip_rotation_r",
            "hip_rotation_l",
            "subtalar_angle_r",
            "subtalar_angle_l",
        ):
            idx = self.topology.name_to_ind[jname]
            qadr = int(self.topology.ind_qposadr[idx])
            q_ref[qadr] = float(q_arr[qadr])
        for jname in ("knee_angle_r", "knee_angle_l"):
            idx = self.topology.name_to_ind[jname]
            qadr = int(self.topology.ind_qposadr[idx])
            q_ref[qadr] = float(np.clip(float(q_arr[qadr]), 0.03, 0.09))
        for jname in ("ankle_angle_r", "ankle_angle_l"):
            idx = self.topology.name_to_ind[jname]
            qadr = int(self.topology.ind_qposadr[idx])
            q_ref[qadr] = 0.025
        self.q_ref = self.topology.apply_couplings(q_ref, clamp_limits=True)

        nu = min(int(model.nu), wqp.ANTHRO_NU)
        self._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
        self._start_time = float(data.time)
        return {
            "arrival_yaw_rad": float(yaw),
            "arrival_yaw_deg": float(math.degrees(yaw)),
            "com_init_m": [float(v) for v in self.com_init],
            "start_time_s": float(self._start_time),
        }

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Compute 416 Hill-muscle controls for floating-base bipedal standing balance."""
        mujoco.mj_subtreeVel(model, data)
        com = data.body(self.full_body_id).subtree_com.copy()
        com_vel = data.subtree_linvel[self.full_body_id].copy()

        if self.markovian_mode:
            nu = min(int(model.nu), wqp.ANTHRO_NU)
            self._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)

        # Read bilateral foot touch sensors to modulate contact regularization when
        # one foot partially unloads during strong lateral pushes.
        r_sens = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_sens = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
        total_sens = r_sens + l_sens
        g_ratio = (
            min(1.5, max(0.12, self.gravity_mps2 / 9.81))
            if self.gravity_scale_gains
            else 1.0
        )
        sens_total_min = 20.0 * g_ratio if self.gravity_scale_gains else 20.0
        sens_unload_max = 5.0 * g_ratio if self.gravity_scale_gains else 5.0

        pts = np.empty((len(self.contact_specs), 3), dtype=np.float64)
        reg_w = np.ones(len(self.contact_specs), dtype=np.float64)
        for k, (bid, side, loc) in enumerate(self.contact_specs):
            wp = data.body(bid).xpos + wqp._det_matvec(
                data.body(bid).xmat.reshape(3, 3), loc
            )
            pts[k, 0] = float(wp[0])
            pts[k, 1] = float(wp[1])
            pts[k, 2] = 0.0
            if total_sens > sens_total_min:
                foot_load = r_sens if side == "r" else l_sens
                if foot_load < sens_unload_max:
                    reg_w[k] = 3.0

        elapsed = max(0.0, float(data.time) - self._start_time)
        s_ramp = 1.0 if self.markovian_mode else min(1.0, elapsed / self.COM_RAMP_S)
        if self._arrival_bound and abs(self._arrival_yaw_rad) > 1e-9:
            mid_xy = np.mean(pts[:, :2], axis=0)
            c_y = math.cos(self._arrival_yaw_rad)
            s_y = math.sin(self._arrival_yaw_rad)
            # Heading back vector e_back(yaw) = [-sin(yaw), cos(yaw)]
            tgt_xy = mid_xy + self.COM_Y_OFFSET_M * np.array(
                [-s_y, c_y], dtype=np.float64
            )
            com_tgt = np.array(
                [
                    (1.0 - s_ramp) * float(self.com_init[0]) + s_ramp * float(tgt_xy[0]),
                    (1.0 - s_ramp) * float(self.com_init[1]) + s_ramp * float(tgt_xy[1]),
                    float(self.com_init[2]) - self.COM_Z_DROP_M,
                ],
                dtype=np.float64,
            )
        else:
            x_mid = 0.5 * (float(np.min(pts[:, 0])) + float(np.max(pts[:, 0])))
            y_mid = 0.5 * (float(np.min(pts[:, 1])) + float(np.max(pts[:, 1])))
            com_tgt = np.array(
                [
                    x_mid,
                    (1.0 - s_ramp) * float(self.com_init[1])
                    + s_ramp * (y_mid + self.COM_Y_OFFSET_M),
                    float(self.com_init[2]) - self.COM_Z_DROP_M,
                ],
                dtype=np.float64,
            )

        r_pelvis = data.body(self.pelvis_id).xmat.reshape(3, 3)
        ori_err = 0.5 * (
            np.cross(r_pelvis[:, 0], self.r_pelvis_ref[:, 0])
            + np.cross(r_pelvis[:, 1], self.r_pelvis_ref[:, 1])
            + np.cross(r_pelvis[:, 2], self.r_pelvis_ref[:, 2])
        )
        self._vel6.fill(0.0)
        mujoco.mj_objectVelocity(
            model, data, int(mujoco.mjtObj.mjOBJ_BODY), self.pelvis_id, self._vel6, 0
        )
        pelvis_omega = self._vel6[0:3].copy()

        if self.gravity_scale_gains:
            g_sqrt = math.sqrt(g_ratio)
            kp_xy = 45.0 * g_ratio
            kd_xy = 15.0 * g_sqrt
            lim_xy = 2.8 * g_ratio
            kp_z = 95.0 * g_ratio
            kd_z = 22.0 * g_sqrt
            lim_z = min(5.0 * g_ratio, 0.75 * self.gravity_mps2)
            ax = float(np.clip(kp_xy * (com_tgt[0] - com[0]) - kd_xy * com_vel[0], -lim_xy, lim_xy))
            ay = float(np.clip(kp_xy * (com_tgt[1] - com[1]) - kd_xy * com_vel[1], -lim_xy, lim_xy))
            az = float(np.clip(kp_z * (com_tgt[2] - com[2]) - kd_z * com_vel[2], -lim_z, lim_z))
            ori_kp = 900.0 * max(0.35, g_ratio)
            ori_kd = 140.0 * max(0.45, g_sqrt)
            tau_des = ori_kp * ori_err - ori_kd * pelvis_omega
        else:
            ax = float(np.clip(45.0 * (com_tgt[0] - com[0]) - 15.0 * com_vel[0], -2.8, 2.8))
            ay = float(np.clip(45.0 * (com_tgt[1] - com[1]) - 15.0 * com_vel[1], -2.8, 2.8))
            az = float(np.clip(95.0 * (com_tgt[2] - com[2]) - 22.0 * com_vel[2], -5.0, 5.0))
            tau_des = 900.0 * ori_err - 140.0 * pelvis_omega

        f_des = np.array(
            [
                self.total_mass_kg * ax,
                self.total_mass_kg * ay,
                self.total_mass_kg * (self.gravity_mps2 + az),
            ],
            dtype=np.float64,
        )

        f_pts = solve_bilateral_grf_fista(
            pts,
            com,
            f_des,
            tau_des,
            friction_coeff=self._friction_coeff,
            max_iters=80,
            point_reg_weights=reg_w,
        )

        if self._dense_moment is None or self._dense_moment.shape != (
            model.nu,
            model.nv,
        ):
            self._dense_moment = np.zeros((model.nu, model.nv), dtype=np.float64)
        else:
            self._dense_moment.fill(0.0)
        mujoco.mju_sparse2dense(
            self._dense_moment,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        m_anthro = self._dense_moment[: wqp.ANTHRO_NU, : wqp.ANTHRO_NV]
        f0, slope = wqp.linearize_hill_muscles(model, data)

        q_cur = data.qpos[: wqp.ANTHRO_NQ]
        qd_cur = data.qvel[: wqp.ANTHRO_NV]
        c_mat = self.topology.coupling_jacobian(q_cur)
        m_red = wqp._det_matmat(m_anthro, c_mat)
        tau0 = wqp._det_mattvec(m_red, f0)
        a_raw = m_red.T * slope[None, :]

        if self._jacp is None or self._jacp.shape != (3, model.nv):
            self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        qfrc_ext = np.zeros(wqp.ANTHRO_NV, dtype=np.float64)
        for k, (bid, _side, _loc) in enumerate(self.contact_specs):
            self._jacp.fill(0.0)
            mujoco.mj_jac(model, data, self._jacp, None, pts[k], bid)
            qfrc_ext += wqp._det_mattvec(self._jacp[:, : wqp.ANTHRO_NV], f_pts[k])

        tau_id = wqp._det_mattvec(
            c_mat,
            data.qfrc_bias[: wqp.ANTHRO_NV]
            - data.qfrc_passive[: wqp.ANTHRO_NV]
            - qfrc_ext,
        )
        q_err = np.clip(
            self.q_ref[self.topology.ind_qposadr] - q_cur[self.topology.ind_qposadr],
            -0.40,
            0.40,
        )
        qd_ind = qd_cur[self.topology.ind_dofadr]
        tau_des_ind = tau_id + self.kp * q_err - self.kd * qd_ind

        row_norms = np.maximum(wqp._det_row_norms(a_raw), 0.50)
        scale = self.dof_importance / row_norms
        a_opt, _ = wqp.solve_fista_box_qp(
            a_raw * scale[:, None],
            (tau_des_ind - tau0) * scale,
            a_prev=self._a_prev,
            reg_act=2e-4,
            reg_smooth=self.reg_smooth,
            max_iters=50,
        )
        self._a_prev[:] = a_opt
        tilt_deg = compute_pelvis_tilt_deg(data, self.pelvis_id)
        return a_opt.copy(), {
            "com_z_m": float(com[2]),
            "pelvis_tilt_deg": float(tilt_deg),
            "r_foot_sensor_n": float(r_sens),
            "l_foot_sensor_n": float(l_sens),
            "planned_grf_z_n": float(np.sum(f_pts[:, 2])),
        }


def run_stand_balance_harness(
    *,
    duration_s: float = 6.0,
    frame_skip: int = 5,
    mode: str = "qp_balance",
    tonic_level: float = 0.05,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 2.0,
    push_duration_s: float = 0.15,
    trial_name: str = "quiet_stand",
    min_duration_s: float | None = None,
) -> dict[str, Any]:
    """Run unwelded floating-base dynamic standing or push-recovery verification."""
    if mode not in ("qp_balance", "tonic_baseline"):
        raise ValueError("mode must be 'qp_balance' or 'tonic_baseline'")
    if not math.isfinite(duration_s) or float(duration_s) <= 0.0:
        raise ValueError("duration_s must be positive and finite")
    if int(frame_skip) < 1:
        raise ValueError("frame_skip must be >= 1")
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    if push_vec.shape != (3,) or not np.all(np.isfinite(push_vec)):
        raise ValueError("push_force_n must be a finite three-vector")
    if not math.isfinite(push_start_s) or float(push_start_s) < 0.0:
        raise ValueError("push_start_s must be non-negative and finite")
    if not math.isfinite(push_duration_s) or float(push_duration_s) < 0.0:
        raise ValueError("push_duration_s must be non-negative and finite")

    thresholds = dict(DEFAULT_STAND_BALANCE_THRESHOLDS)
    if min_duration_s is not None:
        if not math.isfinite(min_duration_s) or float(min_duration_s) <= 0.0:
            raise ValueError("min_duration_s must be positive and finite")
        thresholds["min_duration_s"] = float(min_duration_s)
    topology = wqp.build_coupling_topology()
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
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

    # Verify explicitly that zero pelvis weld equality exists in this unwelded scene.
    pelvis_weld_present = any(
        (
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or ""
        )
        == "pelvis_weld_stand"
        for i in range(int(model.neq))
    )
    if pelvis_weld_present:
        raise RuntimeError("pelvis_weld_stand equality must not be present in unwelded harness")

    controller = (
        UnweldedStandBalanceController(model, topology, data_ref=data)
        if mode == "qp_balance"
        else None
    )
    if controller is not None:
        controller.reset(tonic=tonic_level, start_time=0.0)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    n_steps = max(1, int(round(float(duration_s) / dt_ctrl)))
    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    r_foot_bodies = {int(model.body("calcn_r").id), int(model.body("toes_r").id)}
    l_foot_bodies = {int(model.body("calcn_l").id), int(model.body("toes_l").id)}
    fbuf = np.zeros(6, dtype=np.float64)

    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_substep = int(round(float(push_start_s) / dt_s)) if has_push else 0
    push_duration_substeps = (
        max(1, int(round(float(push_duration_s) / dt_s))) if has_push else 0
    )
    push_end_substep = push_start_substep + push_duration_substeps

    nan_free = True
    actual_steps = 0
    actual_substeps = 0
    min_com_z = math.inf
    max_pelvis_tilt = 0.0
    bilateral_support_steps = 0
    post_settle_steps = 0
    push_applied_substeps = 0
    peak_muscle_act = 0.0
    min_r_contact_n = math.inf
    min_l_contact_n = math.inf

    for step in range(n_steps):
        actual_steps = step + 1
        if controller is not None:
            ctrl, _ = controller.compute_ctrl(model, data)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
        else:
            data.ctrl[: wqp.ANTHRO_NU] = float(tonic_level)

        aborted = False
        for _ in range(int(frame_skip)):
            data.xfrc_applied[:] = 0.0
            if has_push and push_start_substep <= actual_substeps < push_end_substep:
                data.xfrc_applied[torso_id, :3] = push_vec
                push_applied_substeps += 1
            mujoco.mj_step(model, data)
            actual_substeps += 1
            if not wqp.pick_place_state_is_finite(data):
                nan_free = False
                aborted = True
                break
        data.xfrc_applied[:] = 0.0
        if aborted:
            break

        mujoco.mj_subtreeVel(model, data)
        com_z = float(data.body(full_body_id).subtree_com[2])
        tilt_deg = compute_pelvis_tilt_deg(data, pelvis_id)
        r_con, l_con, con_fin = compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=r_foot_bodies,
            left_foot_bodies=l_foot_bodies,
            force_buf=fbuf,
        )
        if not (math.isfinite(com_z) and math.isfinite(tilt_deg) and con_fin):
            nan_free = False
            break
        min_com_z = min(min_com_z, com_z)
        max_pelvis_tilt = max(max_pelvis_tilt, tilt_deg)
        peak_muscle_act = max(peak_muscle_act, float(np.max(np.abs(data.act))))
        if step >= 10:
            post_settle_steps += 1
            min_r_contact_n = min(min_r_contact_n, r_con)
            min_l_contact_n = min(min_l_contact_n, l_con)
            if r_con >= 20.0 and l_con >= 20.0:
                bilateral_support_steps += 1

    sim_time_s = float(actual_substeps) * dt_s
    bilateral_ratio = (
        float(bilateral_support_steps) / float(post_settle_steps)
        if post_settle_steps > 0
        else 0.0
    )

    if nan_free:
        mujoco.mj_subtreeVel(model, data)
        end_com = data.body(full_body_id).subtree_com.copy()
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))
        end_tilt = compute_pelvis_tilt_deg(data, pelvis_id)
        end_r_con, end_l_con, _ = compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=r_foot_bodies,
            left_foot_bodies=l_foot_bodies,
            force_buf=fbuf,
        )
        end_r_sens = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        end_l_sens = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
    else:
        end_com = None
        end_com_speed = None
        end_tilt = None
        end_r_con = None
        end_l_con = None
        end_r_sens = None
        end_l_sens = None

    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if sim_time_s + 1e-6 < float(thresholds["min_duration_s"]):
        failure_reasons.append("duration_below_threshold")
    if not math.isfinite(min_com_z) or min_com_z < float(thresholds["min_com_z_m"]):
        failure_reasons.append("com_z_below_collapse_threshold")
    if not math.isfinite(max_pelvis_tilt) or max_pelvis_tilt > float(
        thresholds["max_pelvis_tilt_deg"]
    ):
        failure_reasons.append("pelvis_tilt_above_threshold")
    if end_tilt is None or end_tilt > float(thresholds["max_end_pelvis_tilt_deg"]):
        failure_reasons.append("end_pelvis_tilt_above_threshold")
    if bilateral_ratio < float(thresholds["min_bilateral_support_ratio"]):
        failure_reasons.append("bilateral_foot_support_below_threshold")
    if (
        end_r_con is None
        or end_l_con is None
        or end_r_con < float(thresholds["min_end_foot_contact_n"])
        or end_l_con < float(thresholds["min_end_foot_contact_n"])
    ):
        failure_reasons.append("end_bilateral_foot_contact_missing")
    if (
        end_r_sens is None
        or end_l_sens is None
        or (end_r_sens + end_l_sens) < float(thresholds["min_end_total_foot_sensor_n"])
    ):
        failure_reasons.append("end_foot_touch_sensor_below_threshold")
    if end_com_speed is None or end_com_speed > float(
        thresholds["max_end_com_speed_mps"]
    ):
        failure_reasons.append("end_com_speed_above_threshold")

    passed = bool(nan_free and not failure_reasons)
    push_impulse_ns = (
        float(wqp._det_norm(push_vec)) * float(push_applied_substeps) * dt_s
        if has_push
        else 0.0
    )

    return {
        "schema": STAND_BALANCE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 floating-base unwelded 416-muscle "
            "standing balance test under pelvis_weld_stand=False. Not physical "
            "qualification, operational authorization, or manufacturing release."
        ),
        "trial_name": str(trial_name),
        "mode": str(mode),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "sim_time_s": wqp._nullable_float(sim_time_s, 6),
        "actual_steps": int(actual_steps),
        "actual_substeps": int(actual_substeps),
        "frame_skip": int(frame_skip),
        "physics_timestep_s": wqp._nullable_float(dt_s, 9),
        "thresholds": thresholds,
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "total_mass_kg": wqp._nullable_float(float(np.sum(model.body_mass)), 4),
            "gravity_mps2": wqp._nullable_float(float(abs(model.opt.gravity[2])), 4),
            "actuator_count": int(model.nu),
        },
        "perturbation": {
            "destabilizing_push_applied": has_push,
            "push_body": "torso" if has_push else None,
            "push_force_n": [round(float(x), 4) for x in push_vec],
            "push_start_s": round(float(push_start_s), 4) if has_push else None,
            "push_duration_s": round(float(push_duration_s), 4) if has_push else None,
            "push_impulse_ns": round(float(push_impulse_ns), 4),
            "push_applied_substeps": int(push_applied_substeps),
        },
        "metrics": {
            "min_com_z_m": wqp._nullable_float(min_com_z, 5)
            if math.isfinite(min_com_z)
            else None,
            "end_com_m": wqp._nullable_vector(end_com) if end_com is not None else None,
            "end_com_speed_mps": wqp._nullable_float(end_com_speed, 5)
            if end_com_speed is not None
            else None,
            "max_pelvis_tilt_deg": wqp._nullable_float(max_pelvis_tilt, 4),
            "end_pelvis_tilt_deg": wqp._nullable_float(end_tilt, 4)
            if end_tilt is not None
            else None,
            "bilateral_support_ratio": round(bilateral_ratio, 6),
            "min_r_foot_contact_n": wqp._nullable_float(min_r_contact_n, 3)
            if math.isfinite(min_r_contact_n)
            else None,
            "min_l_foot_contact_n": wqp._nullable_float(min_l_contact_n, 3)
            if math.isfinite(min_l_contact_n)
            else None,
            "end_r_foot_contact_n": wqp._nullable_float(end_r_con, 3)
            if end_r_con is not None
            else None,
            "end_l_foot_contact_n": wqp._nullable_float(end_l_con, 3)
            if end_l_con is not None
            else None,
            "end_r_foot_sensor_n": wqp._nullable_float(end_r_sens, 3)
            if end_r_sens is not None
            else None,
            "end_l_foot_sensor_n": wqp._nullable_float(end_l_sens, 3)
            if end_l_sens is not None
            else None,
            "peak_muscle_act": wqp._nullable_float(peak_muscle_act, 4),
        },
    }


DEFAULT_STAND_BALANCE_SUITE_TRIALS: tuple[dict[str, Any], ...] = (
    {
        "trial_name": "quiet_stand_6s",
        "mode": "qp_balance",
        "duration_s": 6.0,
        "push_force_n": (0.0, 0.0, 0.0),
        "expected_pass": True,
    },
    {
        "trial_name": "push_forward_12ns",
        "mode": "qp_balance",
        "duration_s": 5.5,
        "push_force_n": (0.0, -80.0, 0.0),
        "push_start_s": 2.0,
        "push_duration_s": 0.15,
        "expected_pass": True,
    },
    {
        "trial_name": "push_backward_12ns",
        "mode": "qp_balance",
        "duration_s": 5.5,
        "push_force_n": (0.0, 80.0, 0.0),
        "push_start_s": 2.0,
        "push_duration_s": 0.15,
        "expected_pass": True,
    },
    {
        "trial_name": "push_lateral_pos_x_12ns",
        "mode": "qp_balance",
        "duration_s": 5.5,
        "push_force_n": (80.0, 0.0, 0.0),
        "push_start_s": 2.0,
        "push_duration_s": 0.15,
        "expected_pass": True,
    },
    {
        "trial_name": "push_lateral_neg_x_12ns",
        "mode": "qp_balance",
        "duration_s": 5.5,
        "push_force_n": (-80.0, 0.0, 0.0),
        "push_start_s": 2.0,
        "push_duration_s": 0.15,
        "expected_pass": True,
    },
    {
        "trial_name": "tonic_baseline_collapse",
        "mode": "tonic_baseline",
        "duration_s": 5.0,
        "push_force_n": (0.0, 0.0, 0.0),
        "expected_pass": False,
    },
    {
        "trial_name": "extreme_push_fail_closed_87p5ns",
        "mode": "qp_balance",
        "duration_s": 5.0,
        "push_force_n": (0.0, 350.0, 0.0),
        "push_start_s": 2.0,
        "push_duration_s": 0.25,
        "expected_pass": False,
    },
)


def run_stand_balance_suite(
    trials: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run quiet standing, push-recovery, and fail-closed baseline verification suite."""
    specs = (
        list(DEFAULT_STAND_BALANCE_SUITE_TRIALS) if trials is None else list(trials)
    )
    if not specs:
        raise ValueError("trials must contain at least one balance trial")

    results: list[dict[str, Any]] = []
    failure_reasons: list[str] = []
    all_nan_free = True
    matched_expected = 0

    for idx, item in enumerate(specs):
        if not isinstance(item, dict):
            raise ValueError(f"trial {idx} must be a dict")
        expected_pass = bool(item.get("expected_pass", True))
        kwargs = {k: v for k, v in item.items() if k != "expected_pass"}
        rep = run_stand_balance_harness(**kwargs)
        all_nan_free = all_nan_free and bool(rep["nan_free"])
        matches = bool(rep["passed"]) == expected_pass
        if matches:
            matched_expected += 1
        else:
            tname = str(rep["trial_name"])
            if expected_pass:
                failure_reasons.append(
                    f"{tname}:expected_pass_got_fail:{rep['failure_reason']}"
                )
            else:
                failure_reasons.append(f"{tname}:expected_fail_closed_got_pass")
        results.append(
            {
                "trial_name": rep["trial_name"],
                "mode": rep["mode"],
                "expected_pass": expected_pass,
                "passed": rep["passed"],
                "matched_expectation": matches,
                "nan_free": rep["nan_free"],
                "sim_time_s": rep["sim_time_s"],
                "failure_reason": rep["failure_reason"],
                "failure_reasons": rep["failure_reasons"],
                "perturbation": rep["perturbation"],
                "metrics": rep["metrics"],
            }
        )

    total = len(results)
    suite_passed = bool(total > 0 and matched_expected == total and all_nan_free)
    return {
        "schema": STAND_BALANCE_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 unwelded 416-muscle standing balance, "
            "push-recovery, and fail-closed verification suite under pelvis_weld_stand=False."
        ),
        "passed": suite_passed,
        "nan_free": bool(all_nan_free),
        "total_trials": int(total),
        "matched_trials": int(matched_expected),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "trials": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("quiet", "suite"),
        default="suite",
    )
    parser.add_argument("--duration-s", type=float, default=6.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "quiet":
        payload: dict[str, Any] = run_stand_balance_harness(duration_s=args.duration_s)
    else:
        payload = run_stand_balance_suite()

    text = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="ascii")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
