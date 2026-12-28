#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Floating-base unwelded 416-muscle dynamic bipedal stepping and short walk (Milestone 19).

Pure ``mujoco==4.1.0`` + ``numpy`` module driving the floating-base
(``pelvis_weld_stand=False``) 84.265 kg Anthro-01 humanoid exclusively through
its 416 Hill-type musculotendon actuators under full gravity (``-9.81 m/s^2``):

1. **Multi-Phase Centroidal & Single/Double-Support GRF FISTA QP:** Transfers
   whole-body COM laterally over the stance foot within a medial sway envelope,
   unloads the swing foot cleanly to zero ground reaction force, tracks a
   joint-space swing leg trajectory with outward hip abduction to preserve
   stance width, and re-stabilizes into bilateral quiet standing after 2--4
   alternating forward steps along ``-Y``.
2. **CPU-Deterministic 71-DOF Hill-Muscle FISTA Box QP:** All dense linear
   algebra inside the control loop routes through MuJoCo C-BLAS helpers
   (``_det_*``) for bit-for-bit cross-CPU reproducibility across OpenBLAS
   architectures.
3. **Strict Physical Integrity:** Zero pelvis weld, zero external stabilizing
   root-body wrenches or springs, zero ``qpos`` rewrites, zero gravity scaling.
   External ``xfrc_applied`` is used ONLY as a calibrated destabilizing torso
   nudge during explicit disturbance and fail-closed trials.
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

from tools.anthro import compose_anthro_scene  # noqa: E402
from tools.anthro import stand_balance_qp as sbq  # noqa: E402
from tools.anthro import workbench_reach_qp as wqp  # noqa: E402

BIPEDAL_STEP_SCHEMA = "humanoid-robotics/unwelded-bipedal-step/1"
BIPEDAL_STEP_SUITE_SCHEMA = "humanoid-robotics/unwelded-bipedal-step-suite/1"
LOCOMOTION_V2_SCHEMA = "humanoid-robotics/unwelded-locomotion-v2/1"
LOCOMOTION_V2_SUITE_SCHEMA = "humanoid-robotics/unwelded-locomotion-v2-suite/1"

DEFAULT_BIPEDAL_STEP_THRESHOLDS: dict[str, float | int] = {
    "max_swing_unload_contact_n": 5.0,
    "min_single_support_stance_contact_n": 20.0,
    "min_swing_stance_support_ratio": 0.90,
    "min_unloaded_ctrl_steps": 10,
    "min_swing_clearance_mm": 5.0,
    "min_pelvis_forward_progress_m": 0.25,
    "min_com_forward_progress_m": 0.25,
    "min_com_z_m": 0.78,
    "max_pelvis_tilt_deg": 15.0,
    "max_end_pelvis_tilt_deg": 12.0,
    "min_end_foot_contact_n": 20.0,
    "min_end_total_foot_sensor_n": 50.0,
    "max_end_com_speed_mps": 0.25,
}

DEFAULT_LOCOMOTION_V2_THRESHOLDS: dict[str, float | int] = {
    **DEFAULT_BIPEDAL_STEP_THRESHOLDS,
    "min_end_stance_width_mm": 120.0,
    "min_recover_stance_width_mm": 115.0,
    "max_yaw_error_deg": 4.0,
    "max_goal_xy_error_mm": 25.0,
}


@dataclass(frozen=True)
class StepPhaseSpec:
    """Immutable schedule segment for the bipedal stepping state machine."""

    name: str
    kind: str  # "init" | "shift" | "swing" | "recover"
    support_leg: str  # "both" | "left" | "right"
    swing_leg: str  # "none" | "right" | "left"
    step_index: int  # 0 for init/recover, 1..num_steps during shift/swing
    start_step: int
    n_steps: int


def collect_foot_collision_geoms(
    model: mujoco.MjModel,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return collision geom IDs on the right and left feet (calcn + toes)."""
    r_bids = {int(model.body("calcn_r").id), int(model.body("toes_r").id)}
    l_bids = {int(model.body("calcn_l").id), int(model.body("toes_l").id)}
    r_geoms: list[int] = []
    l_geoms: list[int] = []
    for gid in range(int(model.ngeom)):
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        bid = int(model.geom_bodyid[gid])
        if bid in r_bids:
            r_geoms.append(gid)
        elif bid in l_bids:
            l_geoms.append(gid)
    return tuple(r_geoms), tuple(l_geoms)


def compute_foot_ground_clearance_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    right_foot_geoms: tuple[int, ...] | None = None,
    left_foot_geoms: tuple[int, ...] | None = None,
    floor_z_m: float = 0.0,
) -> tuple[float, float]:
    """Compute exact minimum world-Z clearance (mm) of right and left foot geoms."""
    if right_foot_geoms is None or left_foot_geoms is None:
        r_geoms, l_geoms = collect_foot_collision_geoms(model)
    else:
        r_geoms, l_geoms = right_foot_geoms, left_foot_geoms

    def _min_z(gids: tuple[int, ...]) -> float:
        best = math.inf
        for gid in gids:
            _, _, hz = wqp._geom_world_half_extents(model, data, gid)
            zmin = float(data.geom_xpos[gid][2]) - float(hz)
            if math.isfinite(zmin) and zmin < best:
                best = zmin
        return (best - float(floor_z_m)) * 1000.0 if math.isfinite(best) else float("nan")

    return _min_z(r_geoms), _min_z(l_geoms)


def solve_step_grf_fista(
    contact_points: np.ndarray,
    com_pos: np.ndarray,
    desired_force: np.ndarray,
    desired_torque: np.ndarray,
    *,
    w_vec: tuple[float, float, float, float, float, float] = (
        2.8,
        3.2,
        2.6,
        3.6,
        3.8,
        1.5,
    ),
    friction_coeff: float = 0.70,
    max_iters: int = 80,
    point_reg_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Solve friction-cone-bounded multi-point foot GRF QP using deterministic C-BLAS."""
    return sbq.solve_grf_fista(
        contact_points,
        com_pos,
        desired_force,
        desired_torque,
        w_vec=w_vec,
        friction_coeff=friction_coeff,
        max_iters=max_iters,
        point_reg_weights=point_reg_weights,
    )


def build_stepping_schedule(
    *,
    num_steps: int = 4,
    init_steps: int = 70,
    first_shift_steps: int = 100,
    transfer_shift_steps: int = 120,
    swing_steps: int = 50,
    recover_steps: int = 200,
) -> tuple[StepPhaseSpec, ...]:
    """Construct alternating left/right dynamic stepping phase schedule."""
    n_st = int(num_steps)
    if n_st < 1 or n_st > 8:
        raise ValueError("num_steps must be between 1 and 8")
    specs: list[StepPhaseSpec] = []
    cursor = 0
    specs.append(
        StepPhaseSpec(
            name="init",
            kind="init",
            support_leg="both",
            swing_leg="none",
            step_index=0,
            start_step=cursor,
            n_steps=int(init_steps),
        )
    )
    cursor += int(init_steps)

    for k in range(1, n_st + 1):
        is_right_swing = (k % 2) == 1
        sup = "left" if is_right_swing else "right"
        sw = "right" if is_right_swing else "left"
        sup_tag = "l" if is_right_swing else "r"
        sw_tag = "r" if is_right_swing else "l"
        cycle_idx = (k + 1) // 2
        sh_n = int(first_shift_steps) if k == 1 else int(transfer_shift_steps)
        specs.append(
            StepPhaseSpec(
                name=f"shift_{sup_tag}{cycle_idx}",
                kind="shift",
                support_leg=sup,
                swing_leg="none",
                step_index=k,
                start_step=cursor,
                n_steps=sh_n,
            )
        )
        cursor += sh_n
        specs.append(
            StepPhaseSpec(
                name=f"swing_{sw_tag}{cycle_idx}",
                kind="swing",
                support_leg=sup,
                swing_leg=sw,
                step_index=k,
                start_step=cursor,
                n_steps=int(swing_steps),
            )
        )
        cursor += int(swing_steps)

    specs.append(
        StepPhaseSpec(
            name="recover",
            kind="recover",
            support_leg="both",
            swing_leg="none",
            step_index=0,
            start_step=cursor,
            n_steps=int(recover_steps),
        )
    )
    return tuple(specs)


class UnweldedBipedalStepController:
    """Floating-base 416-muscle dynamic bipedal stepping & approach-walk controller."""

    FRICTION_COEFF: float = 0.70
    GRF_WEIGHTS: tuple[float, float, float, float, float, float] = (
        2.8,
        3.2,
        2.6,
        3.6,
        3.8,
        1.5,
    )
    KP_ORI: float = 850.0
    KD_ORI: float = 140.0
    MEDIAL_SWAY_OFFSET_M: float = 0.025
    MIDFOOT_COM_Y_OFFSET_M: float = 0.005
    RECOVER_COM_Y_OFFSET_M: float = 0.035
    COM_Z_DROP_M: float = 0.010

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology | None = None,
        *,
        data_ref: mujoco.MjData | None = None,
        num_steps: int = 4,
        stride_scale: float = 0.75,
        recover_steps: int = 200,
        heading_frame: bool = False,
        preserve_stance_width: bool = False,
        target_stance_width_m: float = 0.155,
        target_yaw_deg: float = 0.0,
        goal_xy_m: tuple[float, float] | None = None,
        gravity_scale_gains: bool = False,
        friction_coeff: float | None = None,
        init_steps: int = 70,
        first_shift_steps: int = 100,
        transfer_shift_steps: int = 120,
        swing_steps: int = 50,
    ) -> None:
        if not math.isfinite(stride_scale) or float(stride_scale) <= 0.0:
            raise ValueError("stride_scale must be positive and finite")
        if not math.isfinite(target_stance_width_m) or float(target_stance_width_m) <= 0.05:
            raise ValueError("target_stance_width_m must be > 0.05 and finite")
        if not math.isfinite(target_yaw_deg) or abs(float(target_yaw_deg)) > 90.0:
            raise ValueError("target_yaw_deg must be finite and within [-90, 90]")
        self.topology = topology if topology is not None else wqp.build_coupling_topology()
        self.num_steps = int(num_steps)
        self.stride_scale = float(stride_scale)
        self.heading_frame = bool(heading_frame)
        self.preserve_stance_width = bool(preserve_stance_width)
        self.target_stance_width_m = float(target_stance_width_m)
        self.target_yaw_deg = float(target_yaw_deg)
        self.target_yaw_rad = float(math.radians(self.target_yaw_deg))
        self.goal_xy_m = (
            None
            if goal_xy_m is None
            else (float(goal_xy_m[0]), float(goal_xy_m[1]))
        )
        self.gravity_scale_gains = bool(gravity_scale_gains)
        self._friction_coeff = (
            float(self.FRICTION_COEFF)
            if friction_coeff is None
            else float(friction_coeff)
        )
        self._m20_active = bool(
            self.heading_frame
            or self.preserve_stance_width
            or abs(self.target_yaw_deg) > 1e-12
            or self.goal_xy_m is not None
            or self.gravity_scale_gains
            or friction_coeff is not None
        )
        self.schedule = build_stepping_schedule(
            num_steps=self.num_steps,
            init_steps=int(init_steps),
            first_shift_steps=int(first_shift_steps),
            transfer_shift_steps=int(transfer_shift_steps),
            swing_steps=int(swing_steps),
            recover_steps=int(recover_steps),
        )
        self.total_steps = sum(p.n_steps for p in self.schedule)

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
        self.r_foot_geoms, self.l_foot_geoms = collect_foot_collision_geoms(model)

        self.r_pelvis_ref = d_init.body(self.pelvis_id).xmat.reshape(3, 3).copy()
        self._r_pelvis_init = self.r_pelvis_ref.copy()
        self.com_init = d_init.body(self.full_body_id).subtree_com.copy()
        self.pelvis_init = d_init.body(self.pelvis_id).xpos.copy()

        # 8 bilateral foot support points positioned along actual foot collision patch.
        contact_specs: list[tuple[int, str, np.ndarray]] = []
        raw_points: tuple[tuple[int, str, tuple[tuple[float, float, float], ...]], ...] = (
            (self.calcn_r_id, "r", ((-0.082, 0.204, 0.0), (-0.138, 0.204, 0.0))),
            (self.toes_r_id, "r", ((-0.082, 0.010, 0.0), (-0.138, 0.035, 0.0))),
            (self.calcn_l_id, "l", ((0.032, 0.204, 0.0), (0.088, 0.204, 0.0))),
            (self.toes_l_id, "l", ((0.032, 0.010, 0.0), (0.088, 0.035, 0.0))),
        )
        for bid, side, world_pts in raw_points:
            rmat = d_init.body(bid).xmat.reshape(3, 3)
            bpos = d_init.body(bid).xpos
            for wp in world_pts:
                loc = wqp._det_mattvec(rmat, np.asarray(wp, dtype=np.float64) - bpos)
                contact_specs.append((bid, side, loc))
        self.contact_specs = tuple(contact_specs)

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
        self.q_ref_base = self.topology.apply_couplings(q_ref, clamp_limits=True)

        n_ind = self.topology.n_ind
        self.kp_base = np.zeros(n_ind, dtype=np.float64)
        self.kd_base = np.zeros(n_ind, dtype=np.float64)
        self.imp_base = np.zeros(n_ind, dtype=np.float64)
        for idx, jname in enumerate(self.topology.ind_names):
            if jname in wqp.LEG_IND_JOINTS:
                if "mtp" in jname:
                    self.kp_base[idx] = 15.0
                    self.kd_base[idx] = 2.0
                    self.imp_base[idx] = 1.5
                elif "subtalar" in jname:
                    self.kp_base[idx] = 35.0
                    self.kd_base[idx] = 8.0
                    self.imp_base[idx] = 4.5
                elif "ankle" in jname:
                    self.kp_base[idx] = 35.0
                    self.kd_base[idx] = 10.0
                    self.imp_base[idx] = 6.5
                elif "knee" in jname:
                    self.kp_base[idx] = 140.0
                    self.kd_base[idx] = 22.0
                    self.imp_base[idx] = 6.0
                else:
                    self.kp_base[idx] = 110.0
                    self.kd_base[idx] = 20.0
                    self.imp_base[idx] = 6.0
            elif jname in wqp.TRUNK_IND_JOINTS:
                self.kp_base[idx] = 520.0
                self.kd_base[idx] = 70.0
                self.imp_base[idx] = 5.5
            elif jname in wqp.ARM_IND_JOINTS_L or jname in wqp.ARM_IND_JOINTS_R:
                self.kp_base[idx] = 120.0
                self.kd_base[idx] = 18.0
                self.imp_base[idx] = 1.5
            else:
                self.kp_base[idx] = 10.0
                self.kd_base[idx] = 1.2
                self.imp_base[idx] = 0.3

        self._leg_jids: dict[str, dict[str, int]] = {}
        for side in ("r", "l"):
            self._leg_jids[side] = {
                "hip_flex": int(self.topology.name_to_ind[f"hip_flexion_{side}"]),
                "hip_add": int(self.topology.name_to_ind[f"hip_adduction_{side}"]),
                "hip_rot": int(self.topology.name_to_ind[f"hip_rotation_{side}"]),
                "knee": int(self.topology.name_to_ind[f"knee_angle_{side}"]),
                "ankle": int(self.topology.name_to_ind[f"ankle_angle_{side}"]),
                "subtalar": int(self.topology.name_to_ind[f"subtalar_angle_{side}"]),
            }

        self._a_prev = np.full(wqp.ANTHRO_NU, 0.05, dtype=np.float64)
        self._dense_moment: np.ndarray | None = None
        self._jacp: np.ndarray | None = None
        self._vel6 = np.zeros(6, dtype=np.float64)
        self._fbuf = np.zeros(6, dtype=np.float64)
        self._r_foot_bodies = {self.calcn_r_id, self.toes_r_id}
        self._l_foot_bodies = {self.calcn_l_id, self.toes_l_id}
        self._active_phase_idx: int = -1
        self._phase_start_com = self.com_init.copy()
        self._phase_start_qpos = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        self._completed_steps: int = 0
        self._phase_stride_hip: float = 0.08
        self._phase_yaw_steer_rad: float = 0.0
        self._phase_lat_bias_rad: float = 0.0
        self._foot_yaw_anchor: dict[str, float] = {"r": 0.0, "l": 0.0}
        self.last_step_info: dict[str, Any] = self._build_initial_info(d_init)

    def _build_initial_info(self, data: mujoco.MjData) -> dict[str, Any]:
        return {
            "step_phase": "init",
            "step_kind": "init",
            "step_index": 0,
            "completed_steps": 0,
            "support_leg": "both",
            "swing_leg": "none",
            "r_foot_clearance_mm": 0.1,
            "l_foot_clearance_mm": 0.1,
            "swing_foot_clearance_mm": 0.0,
            "forward_progress_m": 0.0,
            "com_forward_progress_m": 0.0,
            "com_z_m": float(data.body(self.full_body_id).subtree_com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(data, self.pelvis_id),
            "r_foot_contact_n": 0.0,
            "l_foot_contact_n": 0.0,
            "r_foot_sensor_n": 0.0,
            "l_foot_sensor_n": 0.0,
            "planned_grf_z_n": 0.0,
        }

    def reset(
        self,
        tonic: float = 0.05,
        data: mujoco.MjData | None = None,
    ) -> None:
        self._a_prev.fill(float(tonic))
        self._active_phase_idx = -1
        self._phase_start_com = (
            self.com_init.copy()
            if data is None
            else data.body(self.full_body_id).subtree_com.copy()
        )
        self._phase_start_qpos = (
            self.q_ref_base.copy()
            if data is None
            else data.qpos[: wqp.ANTHRO_NQ].copy()
        )
        self._completed_steps = 0
        self._foot_yaw_anchor = {"r": 0.0, "l": 0.0}
        if data is not None:
            self.last_step_info = self._build_initial_info(data)

    def capture_state(self) -> dict[str, Any]:
        """Return a deep snapshot of mutable controller state for SimHistory parity."""
        return {
            "a_prev": self._a_prev.copy(),
            "active_phase_idx": int(self._active_phase_idx),
            "phase_start_com": self._phase_start_com.copy(),
            "phase_start_qpos": self._phase_start_qpos.copy(),
            "completed_steps": int(self._completed_steps),
            "phase_stride_hip": float(self._phase_stride_hip),
            "phase_yaw_steer_rad": float(self._phase_yaw_steer_rad),
            "phase_lat_bias_rad": float(self._phase_lat_bias_rad),
            "foot_yaw_anchor": dict(self._foot_yaw_anchor),
            "last_step_info": dict(self.last_step_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore exact mutable controller state from a previous capture_state()."""
        self._a_prev[:] = np.asarray(state["a_prev"], dtype=np.float64)
        self._active_phase_idx = int(state["active_phase_idx"])
        self._phase_start_com[:] = np.asarray(state["phase_start_com"], dtype=np.float64)
        self._phase_start_qpos[:] = np.asarray(state["phase_start_qpos"], dtype=np.float64)
        self._completed_steps = int(state["completed_steps"])
        self._phase_stride_hip = float(state.get("phase_stride_hip", 0.08))
        self._phase_yaw_steer_rad = float(state.get("phase_yaw_steer_rad", 0.0))
        self._phase_lat_bias_rad = float(state.get("phase_lat_bias_rad", 0.0))
        self._foot_yaw_anchor = dict(
            state.get("foot_yaw_anchor", {"r": 0.0, "l": 0.0})
        )
        self.last_step_info = dict(state["last_step_info"])

    def resync_from_data(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        global_ctrl_step: int = 0,
    ) -> None:
        """Fallback resync from live MjData when history checkpoint is unavailable."""
        nu = min(int(model.nu), wqp.ANTHRO_NU)
        self._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
        p_idx, spec, _ = self.phase_info_at(global_ctrl_step)
        self._active_phase_idx = int(p_idx)
        mujoco.mj_subtreeVel(model, data)
        self._phase_start_com = data.body(self.full_body_id).subtree_com.copy()
        self._phase_start_qpos = data.qpos[: wqp.ANTHRO_NQ].copy()
        if spec.kind == "recover":
            self._completed_steps = self.num_steps
        elif spec.step_index > 0:
            self._completed_steps = max(0, spec.step_index - 1)
        else:
            self._completed_steps = 0
        r_clr, l_clr = compute_foot_ground_clearance_mm(
            model,
            data,
            right_foot_geoms=self.r_foot_geoms,
            left_foot_geoms=self.l_foot_geoms,
        )
        r_con, l_con, _ = sbq.compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=self._r_foot_bodies,
            left_foot_bodies=self._l_foot_bodies,
            force_buf=self._fbuf,
        )
        r_sens = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_sens = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
        sw_clr = (
            r_clr
            if spec.swing_leg == "right"
            else (l_clr if spec.swing_leg == "left" else 0.0)
        )
        pel_pos = data.body(self.pelvis_id).xpos
        com = data.body(self.full_body_id).subtree_com
        self.last_step_info = {
            "step_phase": spec.name,
            "step_kind": spec.kind,
            "step_index": int(spec.step_index),
            "completed_steps": int(self._completed_steps),
            "support_leg": spec.support_leg,
            "swing_leg": spec.swing_leg,
            "r_foot_clearance_mm": round(float(r_clr), 3),
            "l_foot_clearance_mm": round(float(l_clr), 3),
            "swing_foot_clearance_mm": round(float(sw_clr), 3),
            "forward_progress_m": round(
                float(self.pelvis_init[1] - pel_pos[1]), 5
            ),
            "com_forward_progress_m": round(
                float(self.com_init[1] - com[1]), 5
            ),
            "com_z_m": float(com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(data, self.pelvis_id),
            "r_foot_contact_n": float(r_con),
            "l_foot_contact_n": float(l_con),
            "r_foot_sensor_n": float(r_sens),
            "l_foot_sensor_n": float(l_sens),
            "planned_grf_z_n": float(self.last_step_info.get("planned_grf_z_n", 0.0)),
        }

    def phase_info_at(self, global_ctrl_step: int) -> tuple[int, StepPhaseSpec, int]:
        """Return ``(phase_idx, StepPhaseSpec, local_step)`` without side effects."""
        gstep = max(0, int(global_ctrl_step))
        for idx, spec in enumerate(self.schedule):
            if gstep < spec.start_step + spec.n_steps:
                return idx, spec, gstep - spec.start_step
        last_idx = len(self.schedule) - 1
        last = self.schedule[last_idx]
        return last_idx, last, max(0, last.n_steps - 1)

    def _smooth_step(self, frac: float) -> float:
        x = min(1.0, max(0.0, float(frac)))
        return x * x * (3.0 - 2.0 * x)

    def step_at(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        global_ctrl_step: int,
        dt_ctrl: float = 0.01,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute one deterministic 416-muscle dynamic bipedal stepping control step."""
        _ = dt_ctrl
        if self._m20_active:
            return self._step_at_m20(model, data, global_ctrl_step, dt_ctrl)

        p_idx, spec, local_step = self.phase_info_at(global_ctrl_step)
        mujoco.mj_subtreeVel(model, data)
        com = data.body(self.full_body_id).subtree_com.copy()
        com_vel = data.subtree_linvel[self.full_body_id].copy()

        if p_idx != self._active_phase_idx:
            self._active_phase_idx = int(p_idx)
            self._phase_start_com = com.copy()
            self._phase_start_qpos = data.qpos[: wqp.ANTHRO_NQ].copy()
            if spec.kind == "recover":
                self._completed_steps = self.num_steps
            elif spec.kind == "shift" and spec.step_index > 1:
                self._completed_steps = max(self._completed_steps, spec.step_index - 1)

        r_sens = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_sens = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )

        # Evaluate all 8 world foot contact points and live right/left foot centers.
        pts_all = np.empty((len(self.contact_specs), 3), dtype=np.float64)
        for k, (bid, _side, loc) in enumerate(self.contact_specs):
            wp = data.body(bid).xpos + wqp._det_matvec(
                data.body(bid).xmat.reshape(3, 3), loc
            )
            pts_all[k, 0] = float(wp[0])
            pts_all[k, 1] = float(wp[1])
            pts_all[k, 2] = 0.0

        r_pts = pts_all[0:4]
        l_pts = pts_all[4:8]
        rx_now = 0.5 * (float(np.min(r_pts[:, 0])) + float(np.max(r_pts[:, 0])))
        ry_now = 0.5 * (float(np.min(r_pts[:, 1])) + float(np.max(r_pts[:, 1])))
        lx_now = 0.5 * (float(np.min(l_pts[:, 0])) + float(np.max(l_pts[:, 0])))
        ly_now = 0.5 * (float(np.min(l_pts[:, 1])) + float(np.max(l_pts[:, 1])))
        x_mid = 0.5 * (rx_now + lx_now)
        y_mid = 0.5 * (ry_now + ly_now)

        frac = float(local_step + 1) / float(max(1, spec.n_steps))
        r_frac = (
            min(1.0, frac / 0.72) if spec.kind in ("shift", "recover") else frac
        )
        s_ramp = self._smooth_step(r_frac)

        q_cur = data.qpos[: wqp.ANTHRO_NQ]
        qd_cur = data.qvel[: wqp.ANTHRO_NV]
        q_ind_cur = q_cur[self.topology.ind_qposadr]
        q_ref = self.q_ref_base.copy()
        kp = self.kp_base.copy()
        kd = self.kd_base.copy()
        imp = self.imp_base.copy()

        # Select active support contact points, COM target, and joint-space targets.
        if spec.kind == "init":
            active_idx = tuple(range(8))
            reg_w = np.ones(8, dtype=np.float64)
            tx = x_mid
            ty = (1.0 - s_ramp) * float(self.com_init[1]) + s_ramp * (
                y_mid + self.MIDFOOT_COM_Y_OFFSET_M
            )
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M
        elif spec.kind == "shift":
            active_idx = tuple(range(8))
            reg_w = np.ones(8, dtype=np.float64)
            if spec.support_leg == "left":
                tgt_x = lx_now - self.MEDIAL_SWAY_OFFSET_M
                tgt_y = ly_now + self.MIDFOOT_COM_Y_OFFSET_M
            else:
                tgt_x = rx_now + self.MEDIAL_SWAY_OFFSET_M
                tgt_y = ry_now + self.MIDFOOT_COM_Y_OFFSET_M
            tx = (1.0 - s_ramp) * float(self._phase_start_com[0]) + s_ramp * tgt_x
            ty = (1.0 - s_ramp) * float(self._phase_start_com[1]) + s_ramp * tgt_y
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M

            # Compliant bilateral leg joint PD during staggered double-support transfer.
            for side in ("r", "l"):
                jmap = self._leg_jids[side]
                for key in ("hip_flex", "hip_add", "ankle", "subtalar"):
                    ji = jmap[key]
                    q_ref[int(self.topology.ind_qposadr[ji])] = float(q_ind_cur[ji])
                    kp[ji] = 8.0
                    kd[ji] = 14.0
                kji = jmap["knee"]
                q_ref[int(self.topology.ind_qposadr[kji])] = float(
                    np.clip(q_ind_cur[kji], 0.04, 0.24)
                )
                kp[kji] = 90.0
                kd[kji] = 20.0
        elif spec.kind == "swing":
            if spec.support_leg == "left":
                active_idx = (4, 5, 6, 7)
                st_side, sw_side = "l", "r"
                tx = lx_now - self.MEDIAL_SWAY_OFFSET_M
                ty = ly_now + self.MIDFOOT_COM_Y_OFFSET_M - 0.010 * s_ramp
            else:
                active_idx = (0, 1, 2, 3)
                st_side, sw_side = "r", "l"
                tx = rx_now + self.MEDIAL_SWAY_OFFSET_M
                ty = ry_now + self.MIDFOOT_COM_Y_OFFSET_M - 0.010 * s_ramp
            reg_w = np.ones(4, dtype=np.float64)
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M

            # Stance leg remains compliant to GRF inverse dynamics.
            st_map = self._leg_jids[st_side]
            for key in ("hip_flex", "hip_add", "ankle", "subtalar"):
                ji = st_map[key]
                q_ref[int(self.topology.ind_qposadr[ji])] = float(q_ind_cur[ji])
                kp[ji] = 10.0
                kd[ji] = 14.0

            # Swing leg trajectory: lift knee cleanly over first 80% of swing, advance hip
            # forward (-Y), abduct outward to preserve bilateral stance width, and touch down
            # smoothly over the final 20% of swing.
            lift_bump = (
                math.sin(math.pi * min(1.0, frac / 0.80)) if frac < 0.80 else 0.0
            )
            reach = min(1.0, frac / 0.78)
            reach_s = reach * reach * (3.0 - 2.0 * reach)
            is_first_step = spec.step_index == 1
            is_last_step = spec.step_index == self.num_steps
            stride_hip = (
                0.11 if is_first_step else (0.05 if is_last_step else 0.12)
            ) * self.stride_scale
            sw_map = self._leg_jids[sw_side]
            q_hf0 = float(
                self._phase_start_qpos[
                    int(self.topology.ind_qposadr[sw_map["hip_flex"]])
                ]
            )
            hf_cmd = (1.0 - reach_s) * q_hf0 + reach_s * stride_hip + 0.40 * lift_bump
            kn_cmd = 0.04 + 0.84 * lift_bump
            an_cmd = 0.02 + 0.30 * lift_bump
            ha_cmd = -0.085 - 0.030 * lift_bump

            for key, val, kp_v, kd_v, imp_v in (
                ("hip_flex", hf_cmd, 360.0, 28.0, 8.0),
                ("hip_add", ha_cmd, 220.0, 22.0, 7.5),
                ("hip_rot", 0.0, 140.0, 18.0, 6.0),
                ("knee", kn_cmd, 360.0, 28.0, 8.0),
                ("ankle", an_cmd, 130.0, 12.0, 7.0),
            ):
                ji = sw_map[key]
                q_ref[int(self.topology.ind_qposadr[ji])] = float(val)
                kp[ji] = kp_v
                kd[ji] = kd_v
                imp[ji] = imp_v
        else:
            # Double-support quiet-standing recovery after stepping completes.
            active_idx = tuple(range(8))
            reg_w = np.ones(8, dtype=np.float64)
            tx = (1.0 - s_ramp) * float(self._phase_start_com[0]) + s_ramp * x_mid
            ty = (1.0 - s_ramp) * float(self._phase_start_com[1]) + s_ramp * (
                y_mid + self.RECOVER_COM_Y_OFFSET_M
            )
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M
            for side in ("r", "l"):
                jmap = self._leg_jids[side]
                for key in ("hip_flex", "hip_add", "ankle"):
                    ji = jmap[key]
                    kp[ji] = 18.0
                    kd[ji] = 14.0

        pts = pts_all[list(active_idx)]
        com_tgt = np.array([tx, ty, tz], dtype=np.float64)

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

        ax = float(np.clip(62.0 * (com_tgt[0] - com[0]) - 22.0 * com_vel[0], -2.4, 2.4))
        ay = float(np.clip(55.0 * (com_tgt[1] - com[1]) - 18.0 * com_vel[1], -2.2, 2.2))
        az = float(np.clip(95.0 * (com_tgt[2] - com[2]) - 22.0 * com_vel[2], -5.0, 5.0))
        f_des = np.array(
            [
                self.total_mass_kg * ax,
                self.total_mass_kg * ay,
                self.total_mass_kg * (self.gravity_mps2 + az),
            ],
            dtype=np.float64,
        )
        tau_des = self.KP_ORI * ori_err - self.KD_ORI * pelvis_omega

        f_pts = solve_step_grf_fista(
            pts,
            com,
            f_des,
            tau_des,
            w_vec=self.GRF_WEIGHTS,
            friction_coeff=self.FRICTION_COEFF,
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

        c_mat = self.topology.coupling_jacobian(q_cur)
        m_red = wqp._det_matmat(m_anthro, c_mat)
        tau0 = wqp._det_mattvec(m_red, f0)
        a_raw = m_red.T * slope[None, :]

        if self._jacp is None or self._jacp.shape != (3, model.nv):
            self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        qfrc_ext = np.zeros(wqp.ANTHRO_NV, dtype=np.float64)
        for local_k, full_k in enumerate(active_idx):
            bid = self.contact_specs[full_k][0]
            self._jacp.fill(0.0)
            mujoco.mj_jac(model, data, self._jacp, None, pts[local_k], bid)
            qfrc_ext += wqp._det_mattvec(self._jacp[:, : wqp.ANTHRO_NV], f_pts[local_k])

        tau_id = wqp._det_mattvec(
            c_mat,
            data.qfrc_bias[: wqp.ANTHRO_NV]
            - data.qfrc_passive[: wqp.ANTHRO_NV]
            - qfrc_ext,
        )
        q_ref = self.topology.apply_couplings(q_ref, clamp_limits=True)
        q_err = np.clip(
            q_ref[self.topology.ind_qposadr] - q_ind_cur,
            -0.60,
            0.60,
        )
        qd_ind = qd_cur[self.topology.ind_dofadr]
        tau_des_ind = tau_id + kp * q_err - kd * qd_ind

        row_norms = np.maximum(wqp._det_row_norms(a_raw), 0.50)
        scale = imp / row_norms
        a_opt, _ = wqp.solve_fista_box_qp(
            a_raw * scale[:, None],
            (tau_des_ind - tau0) * scale,
            a_prev=self._a_prev,
            reg_act=2e-4,
            reg_smooth=5e-3,
            max_iters=50,
        )
        self._a_prev[:] = a_opt

        r_clr, l_clr = compute_foot_ground_clearance_mm(
            model,
            data,
            right_foot_geoms=self.r_foot_geoms,
            left_foot_geoms=self.l_foot_geoms,
        )
        r_con, l_con, _ = sbq.compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=self._r_foot_bodies,
            left_foot_bodies=self._l_foot_bodies,
            force_buf=self._fbuf,
        )
        sw_clr = (
            r_clr
            if spec.swing_leg == "right"
            else (l_clr if spec.swing_leg == "left" else 0.0)
        )
        pel_pos = data.body(self.pelvis_id).xpos
        info: dict[str, Any] = {
            "step_phase": spec.name,
            "step_kind": spec.kind,
            "step_index": int(spec.step_index),
            "completed_steps": int(self._completed_steps),
            "support_leg": spec.support_leg,
            "swing_leg": spec.swing_leg,
            "r_foot_clearance_mm": round(float(r_clr), 3),
            "l_foot_clearance_mm": round(float(l_clr), 3),
            "swing_foot_clearance_mm": round(float(sw_clr), 3),
            "forward_progress_m": round(float(self.pelvis_init[1] - pel_pos[1]), 5),
            "com_forward_progress_m": round(float(self.com_init[1] - com[1]), 5),
            "com_z_m": float(com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(data, self.pelvis_id),
            "r_foot_contact_n": float(r_con),
            "l_foot_contact_n": float(l_con),
            "r_foot_sensor_n": float(r_sens),
            "l_foot_sensor_n": float(l_sens),
            "planned_grf_z_n": float(np.sum(f_pts[:, 2])),
        }
        self.last_step_info = info
        return a_opt.copy(), info

    def _compute_heading_vectors(
        self, yaw_rad: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c_y = math.cos(float(yaw_rad))
        s_y = math.sin(float(yaw_rad))
        e_left = np.array([c_y, s_y], dtype=np.float64)
        e_right = -e_left
        e_fwd = np.array([s_y, -c_y], dtype=np.float64)
        e_back = -e_fwd
        return e_left, e_right, e_fwd, e_back

    def compute_foot_centroids_and_width(
        self, data: mujoco.MjData, yaw_rad: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Return ``(pts_all, r_xy, l_xy, stance_width_m, foot_stagger_m)``."""
        pts_all = np.empty((len(self.contact_specs), 3), dtype=np.float64)
        for k, (bid, _side, loc) in enumerate(self.contact_specs):
            wp = data.body(bid).xpos + wqp._det_matvec(
                data.body(bid).xmat.reshape(3, 3), loc
            )
            pts_all[k, 0] = float(wp[0])
            pts_all[k, 1] = float(wp[1])
            pts_all[k, 2] = 0.0
        r_xy = np.mean(pts_all[0:4, :2], axis=0)
        l_xy = np.mean(pts_all[4:8, :2], axis=0)
        e_left, _e_right, e_fwd, _e_back = self._compute_heading_vectors(yaw_rad)
        diff_xy = l_xy - r_xy
        stance_width_m = float(wqp._det_dot(diff_xy, e_left))
        foot_stagger_m = float(abs(wqp._det_dot(diff_xy, e_fwd)))
        return pts_all, r_xy, l_xy, stance_width_m, foot_stagger_m

    def _step_at_m20(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        global_ctrl_step: int,
        dt_ctrl: float = 0.01,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Heading-frame, anti-slip stance-width-preserving, yaw/goal-capable stepping."""
        _ = dt_ctrl
        p_idx, spec, local_step = self.phase_info_at(global_ctrl_step)
        mujoco.mj_subtreeVel(model, data)
        com = data.body(self.full_body_id).subtree_com.copy()
        com_vel = data.subtree_linvel[self.full_body_id].copy()
        pel_pos = data.body(self.pelvis_id).xpos.copy()
        yaw_now = sbq.compute_pelvis_yaw_rad(data, self.pelvis_id, self._r_pelvis_init)

        g_ratio = (
            min(1.5, max(0.12, self.gravity_mps2 / 9.81))
            if self.gravity_scale_gains
            else 1.0
        )
        g_sqrt = math.sqrt(g_ratio)

        frac = float(local_step + 1) / float(max(1, spec.n_steps))
        r_frac = (
            min(1.0, frac / 0.72) if spec.kind in ("shift", "recover") else frac
        )
        s_ramp = self._smooth_step(r_frac)
        reach = min(1.0, frac / 0.78)
        reach_s = reach * reach * (3.0 - 2.0 * reach)

        yaw_total = self.target_yaw_rad
        if spec.kind == "init":
            yaw_prev = 0.0
            yaw_next = 0.0
            yaw_cmd = 0.0
        elif spec.kind == "shift":
            yaw_prev = yaw_total * float(spec.step_index - 1) / float(self.num_steps)
            yaw_next = yaw_total * float(spec.step_index) / float(self.num_steps)
            # Keep heading steady during lateral weight shift for crisp single-support entry.
            yaw_cmd = yaw_prev
        elif spec.kind == "swing":
            yaw_prev = yaw_total * float(spec.step_index - 1) / float(self.num_steps)
            yaw_next = yaw_total * float(spec.step_index) / float(self.num_steps)
            yaw_cmd = yaw_prev + reach_s * (yaw_next - yaw_prev)
        else:
            yaw_prev = yaw_total
            yaw_next = yaw_total
            yaw_cmd = yaw_total

        pts_all, r_xy, l_xy, stance_width_m, foot_stagger_m = (
            self.compute_foot_centroids_and_width(data, yaw_cmd)
        )
        mid_xy = 0.5 * (r_xy + l_xy)

        if p_idx != self._active_phase_idx:
            prev_idx = self._active_phase_idx
            self._active_phase_idx = int(p_idx)
            self._phase_start_com = com.copy()
            self._phase_start_qpos = data.qpos[: wqp.ANTHRO_NQ].copy()
            if prev_idx >= 0 and prev_idx < len(self.schedule):
                prev_spec = self.schedule[prev_idx]
                if prev_spec.kind == "swing":
                    landed_side = "r" if prev_spec.swing_leg == "right" else "l"
                    landed_yaw = (
                        yaw_total * float(prev_spec.step_index) / float(self.num_steps)
                    )
                    self._foot_yaw_anchor[landed_side] = float(landed_yaw)
            if spec.kind == "recover":
                self._completed_steps = self.num_steps
                self._phase_yaw_steer_rad = 0.0
                self._phase_lat_bias_rad = 0.0
            elif spec.kind == "shift" and spec.step_index > 1:
                self._completed_steps = max(self._completed_steps, spec.step_index - 1)

            if spec.kind == "swing":
                is_first = spec.step_index == 1
                is_last = spec.step_index == self.num_steps
                base_stride = (
                    0.11 if is_first else (0.05 if is_last else 0.12)
                ) * self.stride_scale
                if self.goal_xy_m is not None:
                    g_left, _g_right, g_fwd, _g_back = self._compute_heading_vectors(
                        yaw_total
                    )
                    # Measure forward distance from pelvis and lateral error from
                    # non-swaying bilateral foot midpoint.
                    err_pel = np.asarray(self.goal_xy_m, dtype=np.float64) - pel_pos[:2]
                    err_mid = np.asarray(self.goal_xy_m, dtype=np.float64) - mid_xy
                    rem_fwd = float(wqp._det_dot(err_pel, g_fwd))
                    rem_lat = float(wqp._det_dot(err_mid, g_left))
                    rem_steps = max(1, self.num_steps - spec.step_index + 1)
                    desired_step_fwd = rem_fwd / float(rem_steps)
                    if is_last:
                        stride_cmd = float(
                            np.clip(desired_step_fwd / 0.80, 0.015, 0.14)
                        )
                    else:
                        stride_cmd = float(
                            np.clip(desired_step_fwd / 0.88, 0.025, 0.14)
                        )
                    self._phase_stride_hip = stride_cmd
                    self._phase_yaw_steer_rad = float(
                        np.clip(math.atan2(rem_lat, max(0.35, rem_fwd)), -0.05, 0.05)
                    )
                    sw_sign = -1.0 if spec.swing_leg == "left" else 1.0
                    self._phase_lat_bias_rad = float(
                        np.clip(sw_sign * 0.25 * rem_lat, -0.020, 0.020)
                    )
                else:
                    self._phase_stride_hip = float(base_stride)
                    self._phase_yaw_steer_rad = 0.0
                    self._phase_lat_bias_rad = 0.0

        if self.goal_xy_m is not None and abs(yaw_total) < 1e-9 and spec.kind in ("shift", "swing"):
            yaw_cmd = yaw_cmd + 0.5 * self._phase_yaw_steer_rad
            yaw_next = yaw_next + 0.5 * self._phase_yaw_steer_rad

        e_left, e_right, e_fwd, e_back = self._compute_heading_vectors(yaw_cmd)
        if self.goal_xy_m is not None and abs(yaw_total) < 1e-9 and spec.kind in ("shift", "swing"):
            pts_all, r_xy, l_xy, stance_width_m, foot_stagger_m = (
                self.compute_foot_centroids_and_width(data, yaw_cmd)
            )
            mid_xy = 0.5 * (r_xy + l_xy)

        r_sens = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_sens = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )

        q_cur = data.qpos[: wqp.ANTHRO_NQ]
        qd_cur = data.qvel[: wqp.ANTHRO_NV]
        q_ind_cur = q_cur[self.topology.ind_qposadr]
        q_ref = self.q_ref_base.copy()
        kp = self.kp_base.copy()
        kd = self.kd_base.copy()
        imp = self.imp_base.copy()

        low_load_thresh = 45.0 * g_ratio
        if spec.kind == "init":
            active_idx = tuple(range(8))
            reg_w = np.ones(8, dtype=np.float64)
            tgt_xy = (1.0 - s_ramp) * self.com_init[:2] + s_ramp * (
                mid_xy + self.MIDFOOT_COM_Y_OFFSET_M * e_back
            )
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M
        elif spec.kind == "shift":
            active_idx = tuple(range(8))
            reg_w = np.ones(8, dtype=np.float64)
            if spec.support_leg == "left":
                st_side, ul_side = "l", "r"
                tgt_xy_end = (
                    l_xy
                    + self.MEDIAL_SWAY_OFFSET_M * e_right
                    + self.MIDFOOT_COM_Y_OFFSET_M * e_back
                )
                ul_slice = slice(0, 4)
            else:
                st_side, ul_side = "r", "l"
                tgt_xy_end = (
                    r_xy
                    + self.MEDIAL_SWAY_OFFSET_M * e_left
                    + self.MIDFOOT_COM_Y_OFFSET_M * e_back
                )
                ul_slice = slice(4, 8)
            tgt_xy = (1.0 - s_ramp) * self._phase_start_com[:2] + s_ramp * tgt_xy_end
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M

            if self.preserve_stance_width:
                # Progressively shift GRF off ONLY the unloading foot (never the
                # newly landed stance foot being loaded).
                reg_w[ul_slice] = 1.0 + 11.0 * s_ramp
                ul_sens = r_sens if ul_side == "r" else l_sens
                st_sens = l_sens if ul_side == "r" else r_sens
                if ul_sens < low_load_thresh and st_sens > low_load_thresh:
                    reg_w[ul_slice] = np.maximum(reg_w[ul_slice], 14.0)

            for side in ("r", "l"):
                jmap = self._leg_jids[side]
                for key in ("hip_flex", "ankle", "subtalar"):
                    ji = jmap[key]
                    q_ref[int(self.topology.ind_qposadr[ji])] = float(q_ind_cur[ji])
                    kp[ji] = 8.0
                    kd[ji] = 14.0
                ha_ji = jmap["hip_add"]
                ha_qadr = int(self.topology.ind_qposadr[ha_ji])
                if self.preserve_stance_width and side == ul_side:
                    ha_start = float(self._phase_start_qpos[ha_qadr])
                    w_err = max(0.0, self.target_stance_width_m - stance_width_m)
                    ha_hold = float(
                        np.clip(min(ha_start, -0.055) - 0.35 * w_err, -0.18, -0.04)
                    )
                    q_ref[ha_qadr] = ha_hold
                    kp[ha_ji] = 150.0
                    kd[ha_ji] = 22.0
                    imp[ha_ji] = 7.5
                elif self.preserve_stance_width and side == st_side:
                    q_ref[ha_qadr] = float(q_ind_cur[ha_ji])
                    kp[ha_ji] = 22.0
                    kd[ha_ji] = 16.0
                else:
                    q_ref[ha_qadr] = float(q_ind_cur[ha_ji])
                    kp[ha_ji] = 8.0
                    kd[ha_ji] = 14.0

                if abs(yaw_total) > 1e-6:
                    hr_ji = jmap["hip_rot"]
                    s_rot_s = 1.0 if side == "r" else -1.0
                    f_yaw = float(self._foot_yaw_anchor[side])
                    hr_ref_s = float(np.clip(s_rot_s * (f_yaw - yaw_cmd), -0.30, 0.30))
                    q_ref[int(self.topology.ind_qposadr[hr_ji])] = hr_ref_s
                    kp[hr_ji] = 120.0
                    kd[hr_ji] = 20.0
                    imp[hr_ji] = 6.5

                kji = jmap["knee"]
                q_ref[int(self.topology.ind_qposadr[kji])] = float(
                    np.clip(q_ind_cur[kji], 0.04, 0.24)
                )
                kp[kji] = 90.0
                kd[kji] = 20.0
        elif spec.kind == "swing":
            if spec.support_leg == "left":
                active_idx = (4, 5, 6, 7)
                st_side, sw_side = "l", "r"
                tgt_xy = (
                    l_xy
                    + self.MEDIAL_SWAY_OFFSET_M * e_right
                    + self.MIDFOOT_COM_Y_OFFSET_M * e_back
                    + (0.010 * s_ramp) * e_fwd
                )
            else:
                active_idx = (0, 1, 2, 3)
                st_side, sw_side = "r", "l"
                tgt_xy = (
                    r_xy
                    + self.MEDIAL_SWAY_OFFSET_M * e_left
                    + self.MIDFOOT_COM_Y_OFFSET_M * e_back
                    + (0.010 * s_ramp) * e_fwd
                )
            reg_w = np.ones(4, dtype=np.float64)
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M

            st_map = self._leg_jids[st_side]
            for key in ("hip_flex", "hip_add", "ankle", "subtalar"):
                ji = st_map[key]
                q_ref[int(self.topology.ind_qposadr[ji])] = float(q_ind_cur[ji])
                kp[ji] = 10.0
                kd[ji] = 14.0
            if abs(yaw_total) > 1e-6:
                st_hr_ji = st_map["hip_rot"]
                s_rot_st = 1.0 if st_side == "r" else -1.0
                st_foot_yaw = float(self._foot_yaw_anchor[st_side])
                st_hr_ref = float(
                    np.clip(s_rot_st * (st_foot_yaw - yaw_cmd), -0.30, 0.30)
                )
                q_ref[int(self.topology.ind_qposadr[st_hr_ji])] = st_hr_ref
                kp[st_hr_ji] = 130.0
                kd[st_hr_ji] = 20.0
                imp[st_hr_ji] = 6.5

            lift_bump = (
                math.sin(math.pi * min(1.0, frac / 0.80)) if frac < 0.80 else 0.0
            )
            lift_scale = (
                0.76
                if (self.gravity_scale_gains and g_ratio < 0.25)
                else (0.98 if (self.gravity_scale_gains and g_ratio < 0.50) else 1.0)
            )
            sw_map = self._leg_jids[sw_side]
            q_hf0 = float(
                self._phase_start_qpos[
                    int(self.topology.ind_qposadr[sw_map["hip_flex"]])
                ]
            )
            hf_cmd = (
                (1.0 - reach_s) * q_hf0
                + reach_s * float(self._phase_stride_hip)
                + (0.40 * lift_scale) * lift_bump
            )
            kn_cmd = 0.04 + (0.84 * lift_scale) * lift_bump
            an_cmd = 0.02 + (0.30 * lift_scale) * lift_bump
            if self.preserve_stance_width:
                w_err = self.target_stance_width_m - stance_width_m
                ha_base = float(
                    np.clip(
                        -0.085 - 0.65 * w_err + self._phase_lat_bias_rad,
                        -0.22,
                        -0.03,
                    )
                )
            else:
                ha_base = -0.085
            ha_cmd = ha_base - 0.030 * lift_bump

            # Verified sign: yaw_foot = yaw_pelvis + s_rot * hip_rot (+1 right, -1 left).
            s_rot = 1.0 if sw_side == "r" else -1.0
            q_hr0 = float(
                self._phase_start_qpos[
                    int(self.topology.ind_qposadr[sw_map["hip_rot"]])
                ]
            )
            hr_tgt = float(np.clip(s_rot * (yaw_next - yaw_now), -0.52, 0.52))
            hr_cmd = (1.0 - reach_s) * q_hr0 + reach_s * hr_tgt

            sw_gain_scale = (
                max(0.38, g_ratio**0.55)
                if (self.gravity_scale_gains and g_ratio < 0.99)
                else 1.0
            )
            for key, val, kp_v, kd_v, imp_v in (
                ("hip_flex", hf_cmd, 360.0 * sw_gain_scale, 28.0 * sw_gain_scale, 8.0),
                ("hip_add", ha_cmd, 220.0 * sw_gain_scale, 22.0 * sw_gain_scale, 7.5),
                ("hip_rot", hr_cmd, 150.0 * sw_gain_scale, 18.0 * sw_gain_scale, 6.5),
                ("knee", kn_cmd, 360.0 * sw_gain_scale, 28.0 * sw_gain_scale, 8.0),
                ("ankle", an_cmd, 130.0 * sw_gain_scale, 12.0 * sw_gain_scale, 7.0),
            ):
                ji = sw_map[key]
                q_ref[int(self.topology.ind_qposadr[ji])] = float(val)
                kp[ji] = kp_v
                kd[ji] = kd_v
                imp[ji] = imp_v
        else:
            # Double-support quiet-standing recovery after stepping completes.
            active_idx = tuple(range(8))
            reg_w = np.ones(8, dtype=np.float64)
            recover_y_off = (
                -0.015
                if (self.gravity_scale_gains and g_ratio < 0.25)
                else (
                    self.RECOVER_COM_Y_OFFSET_M * max(0.15, g_ratio)
                    if (self.gravity_scale_gains and g_ratio < 0.99)
                    else self.RECOVER_COM_Y_OFFSET_M
                )
            )
            tgt_xy = (1.0 - s_ramp) * self._phase_start_com[:2] + s_ramp * (
                mid_xy + recover_y_off * e_back
            )
            tz = float(self.com_init[2]) - self.COM_Z_DROP_M

            if self.preserve_stance_width:
                if r_sens < low_load_thresh and l_sens > low_load_thresh:
                    reg_w[0:4] = 10.0
                elif l_sens < low_load_thresh and r_sens > low_load_thresh:
                    reg_w[4:8] = 10.0

            w_err = max(0.0, self.target_stance_width_m - stance_width_m)
            for side in ("r", "l"):
                jmap = self._leg_jids[side]
                for key in ("hip_flex", "ankle"):
                    ji = jmap[key]
                    kp[ji] = 18.0
                    kd[ji] = 14.0
                ha_ji = jmap["hip_add"]
                ha_qadr = int(self.topology.ind_qposadr[ha_ji])
                if self.preserve_stance_width:
                    ha_start = float(self._phase_start_qpos[ha_qadr])
                    ha_tgt = float(
                        np.clip(min(ha_start, -0.055) - 0.45 * w_err, -0.16, -0.035)
                    )
                    q_ref[ha_qadr] = ha_tgt
                    kp[ha_ji] = 135.0
                    kd[ha_ji] = 22.0
                    imp[ha_ji] = 7.5
                else:
                    kp[ha_ji] = 18.0
                    kd[ha_ji] = 14.0
                if abs(yaw_total) > 1e-6:
                    hr_ji = jmap["hip_rot"]
                    s_rot_s = 1.0 if side == "r" else -1.0
                    f_yaw = float(self._foot_yaw_anchor[side])
                    hr_ref_s = float(np.clip(s_rot_s * (f_yaw - yaw_cmd), -0.30, 0.30))
                    q_ref[int(self.topology.ind_qposadr[hr_ji])] = hr_ref_s
                    kp[hr_ji] = 110.0
                    kd[hr_ji] = 20.0

        pts = pts_all[list(active_idx)]
        com_tgt = np.array([float(tgt_xy[0]), float(tgt_xy[1]), tz], dtype=np.float64)

        r_pelvis_ref_cmd = wqp._det_matmat(sbq.rot_z(yaw_cmd), self._r_pelvis_init)
        r_pelvis = data.body(self.pelvis_id).xmat.reshape(3, 3)
        ori_err = 0.5 * (
            np.cross(r_pelvis[:, 0], r_pelvis_ref_cmd[:, 0])
            + np.cross(r_pelvis[:, 1], r_pelvis_ref_cmd[:, 1])
            + np.cross(r_pelvis[:, 2], r_pelvis_ref_cmd[:, 2])
        )
        self._vel6.fill(0.0)
        mujoco.mj_objectVelocity(
            model, data, int(mujoco.mjtObj.mjOBJ_BODY), self.pelvis_id, self._vel6, 0
        )
        pelvis_omega = self._vel6[0:3].copy()

        # Heading-frame COM PD gains & gravity-scaled clips.
        err_xy = com_tgt[:2] - com[:2]
        e_lat = float(wqp._det_dot(err_xy, e_left))
        v_lat = float(wqp._det_dot(com_vel[:2], e_left))
        e_sag = float(wqp._det_dot(err_xy, e_fwd))
        v_sag = float(wqp._det_dot(com_vel[:2], e_fwd))

        kp_lat = 62.0 * g_ratio
        kd_lat = 22.0 * g_sqrt
        lim_lat = 2.4 * g_ratio
        kp_sag = 55.0 * g_ratio
        kd_sag = 18.0 * g_sqrt
        lim_sag = 2.2 * g_ratio
        kp_z = 95.0 * g_ratio
        kd_z = 22.0 * g_sqrt
        lim_z = (
            min(5.0 * g_ratio, 0.65 * self.gravity_mps2)
            if self.gravity_scale_gains
            else 5.0
        )

        a_lat = float(np.clip(kp_lat * e_lat - kd_lat * v_lat, -lim_lat, lim_lat))
        a_sag = float(np.clip(kp_sag * e_sag - kd_sag * v_sag, -lim_sag, lim_sag))
        a_xy = a_lat * e_left + a_sag * e_fwd
        az = float(np.clip(kp_z * (com_tgt[2] - com[2]) - kd_z * com_vel[2], -lim_z, lim_z))

        f_des = np.array(
            [
                self.total_mass_kg * float(a_xy[0]),
                self.total_mass_kg * float(a_xy[1]),
                self.total_mass_kg * (self.gravity_mps2 + az),
            ],
            dtype=np.float64,
        )
        ori_kp = self.KP_ORI * (
            max(0.20, g_ratio) if (self.gravity_scale_gains and g_ratio < 0.99) else 1.0
        )
        ori_kd = self.KD_ORI * (
            max(0.35, g_sqrt) if (self.gravity_scale_gains and g_ratio < 0.99) else 1.0
        )
        tau_des = ori_kp * ori_err - ori_kd * pelvis_omega

        f_pts = solve_step_grf_fista(
            pts,
            com,
            f_des,
            tau_des,
            w_vec=self.GRF_WEIGHTS,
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

        c_mat = self.topology.coupling_jacobian(q_cur)
        m_red = wqp._det_matmat(m_anthro, c_mat)
        tau0 = wqp._det_mattvec(m_red, f0)
        a_raw = m_red.T * slope[None, :]

        if self._jacp is None or self._jacp.shape != (3, model.nv):
            self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        qfrc_ext = np.zeros(wqp.ANTHRO_NV, dtype=np.float64)
        for local_k, full_k in enumerate(active_idx):
            bid = self.contact_specs[full_k][0]
            self._jacp.fill(0.0)
            mujoco.mj_jac(model, data, self._jacp, None, pts[local_k], bid)
            qfrc_ext += wqp._det_mattvec(self._jacp[:, : wqp.ANTHRO_NV], f_pts[local_k])

        tau_id = wqp._det_mattvec(
            c_mat,
            data.qfrc_bias[: wqp.ANTHRO_NV]
            - data.qfrc_passive[: wqp.ANTHRO_NV]
            - qfrc_ext,
        )
        q_ref = self.topology.apply_couplings(q_ref, clamp_limits=True)
        q_err = np.clip(
            q_ref[self.topology.ind_qposadr] - q_ind_cur,
            -0.60,
            0.60,
        )
        qd_ind = qd_cur[self.topology.ind_dofadr]
        tau_des_ind = tau_id + kp * q_err - kd * qd_ind

        row_norms = np.maximum(wqp._det_row_norms(a_raw), 0.50)
        scale = imp / row_norms
        a_opt, _ = wqp.solve_fista_box_qp(
            a_raw * scale[:, None],
            (tau_des_ind - tau0) * scale,
            a_prev=self._a_prev,
            reg_act=2e-4,
            reg_smooth=5e-3,
            max_iters=50,
        )
        self._a_prev[:] = a_opt

        r_clr, l_clr = compute_foot_ground_clearance_mm(
            model,
            data,
            right_foot_geoms=self.r_foot_geoms,
            left_foot_geoms=self.l_foot_geoms,
        )
        r_con, l_con, _ = sbq.compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=self._r_foot_bodies,
            left_foot_bodies=self._l_foot_bodies,
            force_buf=self._fbuf,
        )
        sw_clr = (
            r_clr
            if spec.swing_leg == "right"
            else (l_clr if spec.swing_leg == "left" else 0.0)
        )
        pel_disp_m = float(wqp._det_norm(pel_pos[:2] - self.pelvis_init[:2]))
        com_disp_m = float(wqp._det_norm(com[:2] - self.com_init[:2]))
        info: dict[str, Any] = {
            "step_phase": spec.name,
            "step_kind": spec.kind,
            "step_index": int(spec.step_index),
            "completed_steps": int(self._completed_steps),
            "support_leg": spec.support_leg,
            "swing_leg": spec.swing_leg,
            "r_foot_clearance_mm": round(float(r_clr), 3),
            "l_foot_clearance_mm": round(float(l_clr), 3),
            "swing_foot_clearance_mm": round(float(sw_clr), 3),
            "forward_progress_m": round(pel_disp_m, 5),
            "com_forward_progress_m": round(com_disp_m, 5),
            "pelvis_yaw_deg": round(float(math.degrees(yaw_now)), 3),
            "target_yaw_deg": round(float(math.degrees(yaw_cmd)), 3),
            "stance_width_mm": round(float(stance_width_m * 1000.0), 3),
            "foot_stagger_mm": round(float(foot_stagger_m * 1000.0), 3),
            "com_z_m": float(com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(data, self.pelvis_id),
            "r_foot_contact_n": float(r_con),
            "l_foot_contact_n": float(l_con),
            "r_foot_sensor_n": float(r_sens),
            "l_foot_sensor_n": float(l_sens),
            "planned_grf_z_n": float(np.sum(f_pts[:, 2])),
        }
        self.last_step_info = info
        return a_opt.copy(), info


def run_bipedal_step_harness(
    *,
    num_steps: int = 4,
    stride_scale: float = 0.75,
    recover_steps: int = 200,
    frame_skip: int = 5,
    mode: str = "qp_step",
    tonic_level: float = 0.05,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 5.4,
    push_duration_s: float = 0.0,
    trial_name: str = "nominal_4step_walk",
) -> dict[str, Any]:
    """Run floating-base unwelded 416-muscle dynamic bipedal stepping verification."""
    if mode not in ("qp_step", "tonic_baseline"):
        raise ValueError("mode must be 'qp_step' or 'tonic_baseline'")
    if int(num_steps) < 1 or int(num_steps) > 8:
        raise ValueError("num_steps must be between 1 and 8")
    if not math.isfinite(stride_scale) or float(stride_scale) <= 0.0:
        raise ValueError("stride_scale must be positive and finite")
    if int(recover_steps) < 10 or int(frame_skip) < 1:
        raise ValueError("recover_steps must be >= 10 and frame_skip >= 1")
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    if push_vec.shape != (3,) or not np.all(np.isfinite(push_vec)):
        raise ValueError("push_force_n must be a finite three-vector")
    if not math.isfinite(push_start_s) or float(push_start_s) < 0.0:
        raise ValueError("push_start_s must be non-negative and finite")
    if not math.isfinite(push_duration_s) or float(push_duration_s) < 0.0:
        raise ValueError("push_duration_s must be non-negative and finite")

    thresholds = dict(DEFAULT_BIPEDAL_STEP_THRESHOLDS)
    if int(num_steps) < 4:
        scale_prog = float(num_steps) / 4.0
        thresholds["min_pelvis_forward_progress_m"] = round(0.25 * scale_prog, 4)
        thresholds["min_com_forward_progress_m"] = round(0.25 * scale_prog, 4)
    thresholds["required_steps"] = int(num_steps)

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

    pelvis_weld_present = any(
        (
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or ""
        )
        == "pelvis_weld_stand"
        for i in range(int(model.neq))
    )
    if pelvis_weld_present:
        raise RuntimeError(
            "pelvis_weld_stand equality must not exist in unwelded bipedal step harness"
        )

    controller = UnweldedBipedalStepController(
        model,
        topology,
        data_ref=data,
        num_steps=int(num_steps),
        stride_scale=float(stride_scale),
        recover_steps=int(recover_steps),
    )
    controller.reset(tonic=tonic_level, data=data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    total_steps = int(controller.total_steps)
    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    calcn_r_id = int(model.body("calcn_r").id)
    calcn_l_id = int(model.body("calcn_l").id)
    r_foot_bodies = {calcn_r_id, int(model.body("toes_r").id)}
    l_foot_bodies = {calcn_l_id, int(model.body("toes_l").id)}
    r_geoms, l_geoms = controller.r_foot_geoms, controller.l_foot_geoms
    fbuf = np.zeros(6, dtype=np.float64)

    pelvis_y0 = float(data.body(pelvis_id).xpos[1])
    com_y0 = float(data.body(full_body_id).subtree_com[1])

    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else 0
    push_dur_sub = (
        max(1, int(round(float(push_duration_s) / dt_s))) if has_push else 0
    )
    push_end_sub = push_start_sub + push_dur_sub
    push_applied_substeps = 0

    swing_trackers: dict[int, dict[str, Any]] = {}
    for ps in controller.schedule:
        if ps.kind == "swing":
            swing_trackers[ps.step_index] = {
                "step_index": int(ps.step_index),
                "phase": ps.name,
                "swing_leg": ps.swing_leg,
                "support_leg": ps.support_leg,
                "start_foot_y_m": None,
                "end_foot_y_m": None,
                "min_swing_contact_n": math.inf,
                "unloaded_ctrl_steps": 0,
                "stance_supported_ctrl_steps": 0,
                "total_ctrl_steps": 0,
                "peak_swing_clearance_mm": -math.inf,
                "min_stance_contact_n": math.inf,
            }

    nan_free = True
    actual_steps = 0
    actual_substeps = 0
    min_com_z = math.inf
    max_pelvis_tilt = 0.0
    peak_muscle_act = 0.0

    for gstep in range(total_steps):
        actual_steps = gstep + 1
        _, ps, local_step = controller.phase_info_at(gstep)
        if ps.kind == "swing" and local_step == 0:
            bid = calcn_r_id if ps.swing_leg == "right" else calcn_l_id
            swing_trackers[ps.step_index]["start_foot_y_m"] = float(
                data.body(bid).xpos[1]
            )

        if mode == "qp_step":
            ctrl, _ = controller.step_at(model, data, gstep, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
        else:
            data.ctrl[: wqp.ANTHRO_NU] = float(tonic_level)

        aborted = False
        for _ in range(int(frame_skip)):
            data.xfrc_applied[:] = 0.0
            if has_push and push_start_sub <= actual_substeps < push_end_sub:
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
        tilt_deg = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        r_con, l_con, con_fin = sbq.compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=r_foot_bodies,
            left_foot_bodies=l_foot_bodies,
            force_buf=fbuf,
        )
        r_clr, l_clr = compute_foot_ground_clearance_mm(
            model, data, right_foot_geoms=r_geoms, left_foot_geoms=l_geoms
        )
        if not (
            math.isfinite(com_z)
            and math.isfinite(tilt_deg)
            and con_fin
            and math.isfinite(r_clr)
            and math.isfinite(l_clr)
        ):
            nan_free = False
            break
        min_com_z = min(min_com_z, com_z)
        max_pelvis_tilt = max(max_pelvis_tilt, tilt_deg)
        peak_muscle_act = max(peak_muscle_act, float(np.max(np.abs(data.act))))

        if ps.kind == "swing":
            tr = swing_trackers[ps.step_index]
            sw_con = r_con if ps.swing_leg == "right" else l_con
            st_con = l_con if ps.swing_leg == "right" else r_con
            sw_clr = r_clr if ps.swing_leg == "right" else l_clr
            tr["min_swing_contact_n"] = min(float(tr["min_swing_contact_n"]), float(sw_con))
            tr["min_stance_contact_n"] = min(
                float(tr["min_stance_contact_n"]), float(st_con)
            )
            tr["peak_swing_clearance_mm"] = max(
                float(tr["peak_swing_clearance_mm"]), float(sw_clr)
            )
            tr["total_ctrl_steps"] += 1
            stance_ok = st_con >= float(
                thresholds["min_single_support_stance_contact_n"]
            )
            if stance_ok:
                tr["stance_supported_ctrl_steps"] += 1
            if sw_con < float(thresholds["max_swing_unload_contact_n"]) and stance_ok:
                tr["unloaded_ctrl_steps"] += 1
            if local_step == ps.n_steps - 1:
                bid = calcn_r_id if ps.swing_leg == "right" else calcn_l_id
                tr["end_foot_y_m"] = float(data.body(bid).xpos[1])

    sim_time_s = float(actual_substeps) * dt_s
    step_reports: list[dict[str, Any]] = []
    passed_steps = 0
    prev_sw_leg: str | None = None
    alternating_ok = True
    for s_idx in sorted(swing_trackers.keys()):
        tr = swing_trackers[s_idx]
        min_sw_n = (
            float(tr["min_swing_contact_n"])
            if math.isfinite(float(tr["min_swing_contact_n"]))
            else None
        )
        peak_clr = (
            float(tr["peak_swing_clearance_mm"])
            if math.isfinite(float(tr["peak_swing_clearance_mm"]))
            else None
        )
        unloaded_n = int(tr["unloaded_ctrl_steps"])
        tot_n = int(tr["total_ctrl_steps"])
        st_sup_ratio = (
            float(tr["stance_supported_ctrl_steps"]) / float(tot_n)
            if tot_n > 0
            else 0.0
        )
        sy = tr["start_foot_y_m"]
        ey = tr["end_foot_y_m"]
        foot_adv = (
            float(sy - ey) if (sy is not None and ey is not None) else None
        )
        s_ok = bool(
            min_sw_n is not None
            and min_sw_n < float(thresholds["max_swing_unload_contact_n"])
            and unloaded_n >= int(thresholds["min_unloaded_ctrl_steps"])
            and st_sup_ratio >= float(thresholds["min_swing_stance_support_ratio"])
            and peak_clr is not None
            and peak_clr >= float(thresholds["min_swing_clearance_mm"])
            and foot_adv is not None
            and foot_adv > 0.04
        )
        if s_ok:
            passed_steps += 1
            if prev_sw_leg is not None and tr["swing_leg"] == prev_sw_leg:
                alternating_ok = False
            prev_sw_leg = str(tr["swing_leg"])
        step_reports.append(
            {
                "step_index": int(s_idx),
                "phase": tr["phase"],
                "swing_leg": tr["swing_leg"],
                "support_leg": tr["support_leg"],
                "min_swing_contact_n": (
                    wqp._nullable_float(min_sw_n, 4) if min_sw_n is not None else None
                ),
                "min_stance_contact_n": (
                    wqp._nullable_float(float(tr["min_stance_contact_n"]), 3)
                    if math.isfinite(float(tr["min_stance_contact_n"]))
                    else None
                ),
                "stance_support_ratio": round(st_sup_ratio, 4),
                "unloaded_ctrl_steps": unloaded_n,
                "unloaded_duration_s": round(float(unloaded_n) * dt_ctrl, 4),
                "peak_swing_clearance_mm": (
                    wqp._nullable_float(peak_clr, 3) if peak_clr is not None else None
                ),
                "foot_forward_advance_m": (
                    wqp._nullable_float(foot_adv, 5) if foot_adv is not None else None
                ),
                "step_passed": s_ok,
            }
        )

    if nan_free:
        mujoco.mj_subtreeVel(model, data)
        end_com = data.body(full_body_id).subtree_com.copy()
        end_pel = data.body(pelvis_id).xpos.copy()
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        end_r_con, end_l_con, _ = sbq.compute_foot_floor_contact_forces(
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
        pel_prog_m = float(pelvis_y0 - end_pel[1])
        com_prog_m = float(com_y0 - end_com[1])
    else:
        end_com = None
        end_pel = None
        end_com_speed = None
        end_tilt = None
        end_r_con = None
        end_l_con = None
        end_r_sens = None
        end_l_sens = None
        pel_prog_m = None
        com_prog_m = None

    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if passed_steps < int(thresholds["required_steps"]):
        failure_reasons.append("completed_steps_below_threshold")
    if int(num_steps) >= 2 and not alternating_ok:
        failure_reasons.append("alternating_steps_not_verified")
    if pel_prog_m is None or pel_prog_m < float(
        thresholds["min_pelvis_forward_progress_m"]
    ):
        failure_reasons.append("pelvis_forward_progress_below_threshold")
    if com_prog_m is None or com_prog_m < float(
        thresholds["min_com_forward_progress_m"]
    ):
        failure_reasons.append("com_forward_progress_below_threshold")
    if not math.isfinite(min_com_z) or min_com_z < float(thresholds["min_com_z_m"]):
        failure_reasons.append("com_z_below_collapse_threshold")
    if not math.isfinite(max_pelvis_tilt) or max_pelvis_tilt > float(
        thresholds["max_pelvis_tilt_deg"]
    ):
        failure_reasons.append("pelvis_tilt_above_threshold")
    if end_tilt is None or end_tilt > float(thresholds["max_end_pelvis_tilt_deg"]):
        failure_reasons.append("end_pelvis_tilt_above_threshold")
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
        or (end_r_sens + end_l_sens)
        < float(thresholds["min_end_total_foot_sensor_n"])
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
        "schema": BIPEDAL_STEP_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 floating-base unwelded 416-muscle "
            "dynamic bipedal stepping and short approach walk under pelvis_weld_stand=False. "
            "Not physical qualification, operational authorization, or manufacturing release."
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
            "qpos_rewrite_used": False,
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
        "summary": {
            "requested_steps": int(num_steps),
            "completed_steps": int(passed_steps),
            "alternating_steps_verified": bool(
                alternating_ok and passed_steps >= min(2, int(num_steps))
            ),
            "pelvis_forward_progress_m": (
                wqp._nullable_float(pel_prog_m, 5) if pel_prog_m is not None else None
            ),
            "com_forward_progress_m": (
                wqp._nullable_float(com_prog_m, 5) if com_prog_m is not None else None
            ),
            "min_step_swing_clearance_mm": (
                wqp._nullable_float(
                    min(
                        float(s["peak_swing_clearance_mm"])
                        for s in step_reports
                        if s["peak_swing_clearance_mm"] is not None
                    ),
                    3,
                )
                if any(s["peak_swing_clearance_mm"] is not None for s in step_reports)
                else None
            ),
            "min_com_z_m": (
                wqp._nullable_float(min_com_z, 5) if math.isfinite(min_com_z) else None
            ),
            "max_pelvis_tilt_deg": wqp._nullable_float(max_pelvis_tilt, 4),
            "end_pelvis_tilt_deg": (
                wqp._nullable_float(end_tilt, 4) if end_tilt is not None else None
            ),
            "end_com_speed_mps": (
                wqp._nullable_float(end_com_speed, 5)
                if end_com_speed is not None
                else None
            ),
            "end_r_foot_contact_n": (
                wqp._nullable_float(end_r_con, 3) if end_r_con is not None else None
            ),
            "end_l_foot_contact_n": (
                wqp._nullable_float(end_l_con, 3) if end_l_con is not None else None
            ),
            "end_total_foot_sensor_n": (
                wqp._nullable_float(end_r_sens + end_l_sens, 3)
                if (end_r_sens is not None and end_l_sens is not None)
                else None
            ),
            "peak_muscle_act": wqp._nullable_float(peak_muscle_act, 4),
        },
        "steps": step_reports,
    }


def run_bipedal_step_suite() -> dict[str, Any]:
    """Run nominal 4-step walk, mid-swing & stance disturbance recovery, and fail-closed trials."""
    nominal = run_bipedal_step_harness(
        num_steps=4,
        stride_scale=0.75,
        recover_steps=200,
        trial_name="nominal_4step_walk",
    )
    mid_swing_disturbed = run_bipedal_step_harness(
        num_steps=4,
        stride_scale=0.75,
        recover_steps=200,
        push_force_n=(40.0, 0.0, 0.0),
        push_start_s=1.85,
        push_duration_s=0.15,
        trial_name="disturbed_4step_mid_swing_r1_6ns",
    )
    disturbed = run_bipedal_step_harness(
        num_steps=4,
        stride_scale=0.75,
        recover_steps=260,
        push_force_n=(50.0, 0.0, 0.0),
        push_start_s=7.8,
        push_duration_s=0.15,
        trial_name="disturbed_4step_lateral_nudge_7p5ns",
    )
    tonic_fail = run_bipedal_step_harness(
        num_steps=2,
        stride_scale=0.75,
        recover_steps=80,
        mode="tonic_baseline",
        tonic_level=0.05,
        trial_name="fail_closed_tonic_baseline",
    )
    extreme_push_fail = run_bipedal_step_harness(
        num_steps=2,
        stride_scale=0.75,
        recover_steps=120,
        push_force_n=(0.0, -340.0, 0.0),
        push_start_s=1.5,
        push_duration_s=0.35,
        trial_name="fail_closed_extreme_push",
    )

    checks = {
        "nominal_4step_walk": bool(nominal["passed"]),
        "disturbed_4step_mid_swing_r1_6ns": bool(mid_swing_disturbed["passed"]),
        "disturbed_4step_lateral_nudge_7p5ns": bool(disturbed["passed"]),
        "fail_closed_tonic_baseline": bool(
            (not tonic_fail["passed"])
            and tonic_fail["failure_reason"] is not None
            and tonic_fail["nan_free"]
        ),
        "fail_closed_extreme_push": bool(
            (not extreme_push_fail["passed"])
            and extreme_push_fail["failure_reason"] is not None
            and extreme_push_fail["nan_free"]
        ),
    }
    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    passed = bool(all(checks.values()) and not failure_reasons)
    return {
        "schema": BIPEDAL_STEP_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 floating-base unwelded 416-muscle "
            "dynamic bipedal stepping verification suite (nominal 4-step forward walk, "
            "calibrated mid-swing single-support and post-walk stance lateral torso-nudge "
            "recovery, and explicit fail-closed collapse checks)."
        ),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "trials": {
            "nominal_4step_walk": nominal,
            "disturbed_4step_mid_swing_r1_6ns": mid_swing_disturbed,
            "disturbed_4step_lateral_nudge_7p5ns": disturbed,
            "fail_closed_tonic_baseline": tonic_fail,
            "fail_closed_extreme_push": extreme_push_fail,
        },
    }


def run_locomotion_v2_harness(
    *,
    num_steps: int = 6,
    stride_scale: float = 0.75,
    recover_steps: int = 220,
    frame_skip: int = 5,
    mode: str = "qp_step",
    tonic_level: float = 0.05,
    target_stance_width_m: float = 0.155,
    target_yaw_deg: float = 0.0,
    goal_xy_m: tuple[float, float] | None = None,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 5.25,
    push_duration_s: float = 0.0,
    gravity_g: float = 1.0,
    gravity_scale_gains: bool = False,
    friction_coeff: float | None = None,
    trial_name: str = "straight_6step_stance_preserved",
    model_override: mujoco.MjModel | None = None,
    scene_covering: str = "none",
    min_end_stance_width_mm: float | None = None,
    min_recover_stance_width_mm: float | None = None,
    max_yaw_error_deg: float | None = None,
    max_goal_xy_error_mm: float | None = None,
    init_steps: int = 70,
    first_shift_steps: int = 100,
    transfer_shift_steps: int = 120,
    swing_steps: int = 50,
) -> dict[str, Any]:
    """Run M20 heading-frame, anti-slip stance-width, yaw-turn, or goal-arrival harness."""
    if mode not in ("qp_step", "tonic_baseline"):
        raise ValueError("mode must be 'qp_step' or 'tonic_baseline'")
    if int(num_steps) < 1 or int(num_steps) > 8:
        raise ValueError("num_steps must be between 1 and 8")
    if not math.isfinite(stride_scale) or float(stride_scale) <= 0.0:
        raise ValueError("stride_scale must be positive and finite")
    if not math.isfinite(gravity_g) or float(gravity_g) <= 0.0:
        raise ValueError("gravity_g must be positive and finite")
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    if push_vec.shape != (3,) or not np.all(np.isfinite(push_vec)):
        raise ValueError("push_force_n must be a finite three-vector")

    g_ratio = min(1.5, max(0.12, float(gravity_g)))
    thresholds = dict(DEFAULT_LOCOMOTION_V2_THRESHOLDS)
    scale_prog = float(num_steps) / 4.0
    thresholds["min_pelvis_forward_progress_m"] = round(0.25 * scale_prog, 4)
    thresholds["min_com_forward_progress_m"] = round(0.25 * scale_prog, 4)
    thresholds["required_steps"] = int(num_steps)
    if min_end_stance_width_mm is not None:
        thresholds["min_end_stance_width_mm"] = float(min_end_stance_width_mm)
    if min_recover_stance_width_mm is not None:
        thresholds["min_recover_stance_width_mm"] = float(min_recover_stance_width_mm)
    if max_yaw_error_deg is not None:
        thresholds["max_yaw_error_deg"] = float(max_yaw_error_deg)
    if max_goal_xy_error_mm is not None:
        thresholds["max_goal_xy_error_mm"] = float(max_goal_xy_error_mm)
    if gravity_scale_gains and g_ratio < 0.99:
        thresholds["max_swing_unload_contact_n"] = round(
            max(1.5, 5.0 * g_ratio), 3
        )
        thresholds["min_single_support_stance_contact_n"] = round(
            max(5.0, 20.0 * g_ratio), 3
        )
        thresholds["min_end_foot_contact_n"] = round(max(5.0, 20.0 * g_ratio), 3)
        thresholds["min_end_total_foot_sensor_n"] = round(
            max(10.0, 50.0 * g_ratio), 3
        )

    topology = wqp.build_coupling_topology()
    if model_override is not None:
        model = model_override
    else:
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
        if abs(float(gravity_g) - 1.0) > 1e-9:
            model.opt.gravity[2] = -9.81 * float(gravity_g)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    pelvis_weld_present = any(
        (
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), i) or ""
        )
        == "pelvis_weld_stand"
        for i in range(int(model.neq))
    )
    if pelvis_weld_present:
        raise RuntimeError(
            "pelvis_weld_stand equality must not exist in unwelded locomotion v2 harness"
        )

    controller = UnweldedBipedalStepController(
        model,
        topology,
        data_ref=data,
        num_steps=int(num_steps),
        stride_scale=float(stride_scale),
        recover_steps=int(recover_steps),
        heading_frame=True,
        preserve_stance_width=True,
        target_stance_width_m=float(target_stance_width_m),
        target_yaw_deg=float(target_yaw_deg),
        goal_xy_m=goal_xy_m,
        gravity_scale_gains=bool(gravity_scale_gains),
        friction_coeff=friction_coeff,
        init_steps=int(init_steps),
        first_shift_steps=int(first_shift_steps),
        transfer_shift_steps=int(transfer_shift_steps),
        swing_steps=int(swing_steps),
    )
    controller.reset(tonic=tonic_level, data=data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    total_steps = int(controller.total_steps)
    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    calcn_r_id = int(model.body("calcn_r").id)
    calcn_l_id = int(model.body("calcn_l").id)
    r_foot_bodies = {calcn_r_id, int(model.body("toes_r").id)}
    l_foot_bodies = {calcn_l_id, int(model.body("toes_l").id)}
    r_geoms, l_geoms = controller.r_foot_geoms, controller.l_foot_geoms
    fbuf = np.zeros(6, dtype=np.float64)

    pelvis_xy0 = data.body(pelvis_id).xpos[:2].copy()
    com_xy0 = data.body(full_body_id).subtree_com[:2].copy()

    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else 0
    push_dur_sub = (
        max(1, int(round(float(push_duration_s) / dt_s))) if has_push else 0
    )
    push_end_sub = push_start_sub + push_dur_sub
    push_applied_substeps = 0

    swing_trackers: dict[int, dict[str, Any]] = {}
    for ps in controller.schedule:
        if ps.kind == "swing":
            swing_trackers[ps.step_index] = {
                "step_index": int(ps.step_index),
                "phase": ps.name,
                "swing_leg": ps.swing_leg,
                "support_leg": ps.support_leg,
                "start_foot_xy_m": None,
                "end_foot_xy_m": None,
                "step_yaw_rad": controller.target_yaw_rad
                * float(ps.step_index)
                / float(controller.num_steps),
                "min_swing_contact_n": math.inf,
                "unloaded_ctrl_steps": 0,
                "stance_supported_ctrl_steps": 0,
                "total_ctrl_steps": 0,
                "peak_swing_clearance_mm": -math.inf,
                "min_stance_contact_n": math.inf,
            }

    nan_free = True
    actual_steps = 0
    actual_substeps = 0
    min_com_z = math.inf
    max_pelvis_tilt = 0.0
    min_recover_width_mm = math.inf
    peak_muscle_act = 0.0

    for gstep in range(total_steps):
        actual_steps = gstep + 1
        _, ps, local_step = controller.phase_info_at(gstep)
        if ps.kind == "swing" and local_step == 0:
            bid = calcn_r_id if ps.swing_leg == "right" else calcn_l_id
            swing_trackers[ps.step_index]["start_foot_xy_m"] = (
                data.body(bid).xpos[:2].copy()
            )

        if mode == "qp_step":
            ctrl, step_info = controller.step_at(model, data, gstep, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
        else:
            data.ctrl[: wqp.ANTHRO_NU] = float(tonic_level)
            step_info = None

        aborted = False
        for _ in range(int(frame_skip)):
            data.xfrc_applied[:] = 0.0
            if has_push and push_start_sub <= actual_substeps < push_end_sub:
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
        tilt_deg = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        r_con, l_con, con_fin = sbq.compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=r_foot_bodies,
            left_foot_bodies=l_foot_bodies,
            force_buf=fbuf,
        )
        r_clr, l_clr = compute_foot_ground_clearance_mm(
            model, data, right_foot_geoms=r_geoms, left_foot_geoms=l_geoms
        )
        if not (
            math.isfinite(com_z)
            and math.isfinite(tilt_deg)
            and con_fin
            and math.isfinite(r_clr)
            and math.isfinite(l_clr)
        ):
            nan_free = False
            break
        min_com_z = min(min_com_z, com_z)
        max_pelvis_tilt = max(max_pelvis_tilt, tilt_deg)
        peak_muscle_act = max(peak_muscle_act, float(np.max(np.abs(data.act))))

        if ps.kind == "recover":
            w_now_mm = (
                float(step_info["stance_width_mm"])
                if step_info is not None
                else float(
                    controller.compute_foot_centroids_and_width(
                        data, controller.target_yaw_rad
                    )[3]
                    * 1000.0
                )
            )
            min_recover_width_mm = min(min_recover_width_mm, w_now_mm)

        if ps.kind == "swing":
            tr = swing_trackers[ps.step_index]
            sw_con = r_con if ps.swing_leg == "right" else l_con
            st_con = l_con if ps.swing_leg == "right" else r_con
            sw_clr = r_clr if ps.swing_leg == "right" else l_clr
            tr["min_swing_contact_n"] = min(float(tr["min_swing_contact_n"]), float(sw_con))
            tr["min_stance_contact_n"] = min(
                float(tr["min_stance_contact_n"]), float(st_con)
            )
            tr["peak_swing_clearance_mm"] = max(
                float(tr["peak_swing_clearance_mm"]), float(sw_clr)
            )
            tr["total_ctrl_steps"] += 1
            stance_ok = st_con >= float(
                thresholds["min_single_support_stance_contact_n"]
            )
            if stance_ok:
                tr["stance_supported_ctrl_steps"] += 1
            if sw_con < float(thresholds["max_swing_unload_contact_n"]) and stance_ok:
                tr["unloaded_ctrl_steps"] += 1
            if local_step == ps.n_steps - 1:
                bid = calcn_r_id if ps.swing_leg == "right" else calcn_l_id
                tr["end_foot_xy_m"] = data.body(bid).xpos[:2].copy()

    sim_time_s = float(actual_substeps) * dt_s
    step_reports: list[dict[str, Any]] = []
    passed_steps = 0
    prev_sw_leg: str | None = None
    alternating_ok = True
    for s_idx in sorted(swing_trackers.keys()):
        tr = swing_trackers[s_idx]
        min_sw_n = (
            float(tr["min_swing_contact_n"])
            if math.isfinite(float(tr["min_swing_contact_n"]))
            else None
        )
        peak_clr = (
            float(tr["peak_swing_clearance_mm"])
            if math.isfinite(float(tr["peak_swing_clearance_mm"]))
            else None
        )
        unloaded_n = int(tr["unloaded_ctrl_steps"])
        tot_n = int(tr["total_ctrl_steps"])
        st_sup_ratio = (
            float(tr["stance_supported_ctrl_steps"]) / float(tot_n)
            if tot_n > 0
            else 0.0
        )
        sxy = tr["start_foot_xy_m"]
        exy = tr["end_foot_xy_m"]
        if sxy is not None and exy is not None:
            _el, _er, efwd, _eb = controller._compute_heading_vectors(
                float(tr["step_yaw_rad"])
            )
            foot_adv = float(wqp._det_dot(exy - sxy, efwd))
        else:
            foot_adv = None
        s_ok = bool(
            min_sw_n is not None
            and min_sw_n < float(thresholds["max_swing_unload_contact_n"])
            and unloaded_n >= int(thresholds["min_unloaded_ctrl_steps"])
            and st_sup_ratio >= float(thresholds["min_swing_stance_support_ratio"])
            and peak_clr is not None
            and peak_clr >= float(thresholds["min_swing_clearance_mm"])
            and foot_adv is not None
            and foot_adv > 0.04
        )
        if s_ok:
            passed_steps += 1
            if prev_sw_leg is not None and tr["swing_leg"] == prev_sw_leg:
                alternating_ok = False
            prev_sw_leg = str(tr["swing_leg"])
        step_reports.append(
            {
                "step_index": int(s_idx),
                "phase": tr["phase"],
                "swing_leg": tr["swing_leg"],
                "support_leg": tr["support_leg"],
                "min_swing_contact_n": (
                    wqp._nullable_float(min_sw_n, 4) if min_sw_n is not None else None
                ),
                "min_stance_contact_n": (
                    wqp._nullable_float(float(tr["min_stance_contact_n"]), 3)
                    if math.isfinite(float(tr["min_stance_contact_n"]))
                    else None
                ),
                "stance_support_ratio": round(st_sup_ratio, 4),
                "unloaded_ctrl_steps": unloaded_n,
                "unloaded_duration_s": round(float(unloaded_n) * dt_ctrl, 4),
                "peak_swing_clearance_mm": (
                    wqp._nullable_float(peak_clr, 3) if peak_clr is not None else None
                ),
                "foot_forward_advance_m": (
                    wqp._nullable_float(foot_adv, 5) if foot_adv is not None else None
                ),
                "step_passed": s_ok,
            }
        )

    if nan_free:
        mujoco.mj_subtreeVel(model, data)
        end_com = data.body(full_body_id).subtree_com.copy()
        end_pel = data.body(pelvis_id).xpos.copy()
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        end_yaw_deg = float(
            math.degrees(
                sbq.compute_pelvis_yaw_rad(data, pelvis_id, controller._r_pelvis_init)
            )
        )
        yaw_err_deg = abs(end_yaw_deg - float(target_yaw_deg))
        _, _r_end, _l_end, end_w_m, end_stagger_m = (
            controller.compute_foot_centroids_and_width(data, controller.target_yaw_rad)
        )
        end_stance_width_mm = float(end_w_m * 1000.0)
        end_foot_stagger_mm = float(end_stagger_m * 1000.0)
        end_r_con, end_l_con, _ = sbq.compute_foot_floor_contact_forces(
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
        pel_prog_m = float(wqp._det_norm(end_pel[:2] - pelvis_xy0))
        com_prog_m = float(wqp._det_norm(end_com[:2] - com_xy0))
        goal_xy_error_mm = (
            float(
                wqp._det_norm(end_pel[:2] - np.asarray(goal_xy_m, dtype=np.float64))
                * 1000.0
            )
            if goal_xy_m is not None
            else None
        )
    else:
        end_pel = None
        end_com_speed = None
        end_tilt = None
        end_yaw_deg = None
        yaw_err_deg = None
        end_stance_width_mm = None
        end_foot_stagger_mm = None
        end_r_con = None
        end_l_con = None
        end_r_sens = None
        end_l_sens = None
        pel_prog_m = None
        com_prog_m = None
        goal_xy_error_mm = None

    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if passed_steps < int(thresholds["required_steps"]):
        failure_reasons.append("completed_steps_below_threshold")
    if int(num_steps) >= 2 and not alternating_ok:
        failure_reasons.append("alternating_steps_not_verified")
    if pel_prog_m is None or pel_prog_m < float(
        thresholds["min_pelvis_forward_progress_m"]
    ):
        failure_reasons.append("pelvis_forward_progress_below_threshold")
    if com_prog_m is None or com_prog_m < float(
        thresholds["min_com_forward_progress_m"]
    ):
        failure_reasons.append("com_forward_progress_below_threshold")
    if not math.isfinite(min_com_z) or min_com_z < float(thresholds["min_com_z_m"]):
        failure_reasons.append("com_z_below_collapse_threshold")
    if not math.isfinite(max_pelvis_tilt) or max_pelvis_tilt > float(
        thresholds["max_pelvis_tilt_deg"]
    ):
        failure_reasons.append("pelvis_tilt_above_threshold")
    if end_tilt is None or end_tilt > float(thresholds["max_end_pelvis_tilt_deg"]):
        failure_reasons.append("end_pelvis_tilt_above_threshold")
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
        or (end_r_sens + end_l_sens)
        < float(thresholds["min_end_total_foot_sensor_n"])
    ):
        failure_reasons.append("end_foot_touch_sensor_below_threshold")
    if end_com_speed is None or end_com_speed > float(
        thresholds["max_end_com_speed_mps"]
    ):
        failure_reasons.append("end_com_speed_above_threshold")
    if end_stance_width_mm is None or end_stance_width_mm < float(
        thresholds["min_end_stance_width_mm"]
    ):
        failure_reasons.append("end_stance_width_below_threshold")
    if not math.isfinite(min_recover_width_mm) or min_recover_width_mm < float(
        thresholds["min_recover_stance_width_mm"]
    ):
        failure_reasons.append("min_recover_stance_width_below_threshold")
    if yaw_err_deg is None or yaw_err_deg > float(thresholds["max_yaw_error_deg"]):
        failure_reasons.append("yaw_error_above_threshold")
    if goal_xy_m is not None and (
        goal_xy_error_mm is None
        or goal_xy_error_mm > float(thresholds["max_goal_xy_error_mm"])
    ):
        failure_reasons.append("goal_xy_error_above_threshold")

    passed = bool(nan_free and not failure_reasons)
    push_impulse_ns = (
        float(wqp._det_norm(push_vec)) * float(push_applied_substeps) * dt_s
        if has_push
        else 0.0
    )

    return {
        "schema": LOCOMOTION_V2_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 floating-base unwelded 416-muscle "
            "heading-frame bipedal locomotion v2 harness (anti-slip stance-width "
            "preservation, progressive yaw turning, and closed-loop goal arrival). "
            "Not physical qualification, operational authorization, or manufacturing release."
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
            "covering": str(scene_covering),
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "qpos_rewrite_used": False,
            "zero_moving_object_oracle": True,
            "total_mass_kg": wqp._nullable_float(float(np.sum(model.body_mass[:104])), 4),
            "gravity_mps2": wqp._nullable_float(float(abs(model.opt.gravity[2])), 4),
            "actuator_count": int(model.nu),
        },
        "command": {
            "num_steps": int(num_steps),
            "stride_scale": round(float(stride_scale), 4),
            "target_stance_width_mm": round(float(target_stance_width_m * 1000.0), 2),
            "target_yaw_deg": round(float(target_yaw_deg), 3),
            "goal_xy_m": [round(float(x), 4) for x in goal_xy_m] if goal_xy_m else None,
            "gravity_scale_gains": bool(gravity_scale_gains),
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
        "summary": {
            "requested_steps": int(num_steps),
            "completed_steps": int(passed_steps),
            "alternating_steps_verified": bool(
                alternating_ok and passed_steps >= min(2, int(num_steps))
            ),
            "pelvis_forward_progress_m": (
                wqp._nullable_float(pel_prog_m, 5) if pel_prog_m is not None else None
            ),
            "com_forward_progress_m": (
                wqp._nullable_float(com_prog_m, 5) if com_prog_m is not None else None
            ),
            "end_pelvis_xy_m": (
                [round(float(end_pel[0]), 5), round(float(end_pel[1]), 5)]
                if end_pel is not None
                else None
            ),
            "end_pelvis_yaw_deg": (
                wqp._nullable_float(end_yaw_deg, 3) if end_yaw_deg is not None else None
            ),
            "yaw_error_deg": (
                wqp._nullable_float(yaw_err_deg, 3) if yaw_err_deg is not None else None
            ),
            "goal_xy_error_mm": (
                wqp._nullable_float(goal_xy_error_mm, 3)
                if goal_xy_error_mm is not None
                else None
            ),
            "end_stance_width_mm": (
                wqp._nullable_float(end_stance_width_mm, 3)
                if end_stance_width_mm is not None
                else None
            ),
            "min_recover_stance_width_mm": (
                wqp._nullable_float(min_recover_width_mm, 3)
                if math.isfinite(min_recover_width_mm)
                else None
            ),
            "end_foot_stagger_mm": (
                wqp._nullable_float(end_foot_stagger_mm, 3)
                if end_foot_stagger_mm is not None
                else None
            ),
            "min_step_swing_clearance_mm": (
                wqp._nullable_float(
                    min(
                        float(s["peak_swing_clearance_mm"])
                        for s in step_reports
                        if s["peak_swing_clearance_mm"] is not None
                    ),
                    3,
                )
                if any(s["peak_swing_clearance_mm"] is not None for s in step_reports)
                else None
            ),
            "min_com_z_m": (
                wqp._nullable_float(min_com_z, 5) if math.isfinite(min_com_z) else None
            ),
            "max_pelvis_tilt_deg": wqp._nullable_float(max_pelvis_tilt, 4),
            "end_pelvis_tilt_deg": (
                wqp._nullable_float(end_tilt, 4) if end_tilt is not None else None
            ),
            "end_com_speed_mps": (
                wqp._nullable_float(end_com_speed, 5)
                if end_com_speed is not None
                else None
            ),
            "end_r_foot_contact_n": (
                wqp._nullable_float(end_r_con, 3) if end_r_con is not None else None
            ),
            "end_l_foot_contact_n": (
                wqp._nullable_float(end_l_con, 3) if end_l_con is not None else None
            ),
            "end_total_foot_sensor_n": (
                wqp._nullable_float(end_r_sens + end_l_sens, 3)
                if (end_r_sens is not None and end_l_sens is not None)
                else None
            ),
            "peak_muscle_act": wqp._nullable_float(peak_muscle_act, 4),
        },
        "steps": step_reports,
    }


def run_locomotion_v2_suite() -> dict[str, Any]:
    """Run M20 Track A verification suite: 6-step walk, +/-25 deg turns, disturbed turn, goal arrival, fail-closed."""
    straight_6 = run_locomotion_v2_harness(
        num_steps=6,
        stride_scale=0.75,
        recover_steps=200,
        target_yaw_deg=0.0,
        trial_name="straight_6step_stance_preserved",
    )
    turn_left_25 = run_locomotion_v2_harness(
        num_steps=6,
        stride_scale=0.75,
        recover_steps=220,
        target_yaw_deg=25.0,
        target_stance_width_m=0.162,
        trial_name="turn_left_25deg_6step",
    )
    turn_right_25 = run_locomotion_v2_harness(
        num_steps=6,
        stride_scale=0.75,
        recover_steps=220,
        target_yaw_deg=-25.0,
        target_stance_width_m=0.162,
        trial_name="turn_right_25deg_6step",
    )
    turn_right_30 = run_locomotion_v2_harness(
        num_steps=6,
        stride_scale=0.75,
        recover_steps=220,
        target_yaw_deg=-30.0,
        target_stance_width_m=0.162,
        trial_name="turn_right_30deg_6step",
    )
    disturbed_turn = run_locomotion_v2_harness(
        num_steps=6,
        stride_scale=0.75,
        recover_steps=220,
        target_yaw_deg=-25.0,
        target_stance_width_m=0.162,
        push_force_n=(40.0, 0.0, 0.0),
        push_start_s=5.25,
        push_duration_s=0.15,
        trial_name="disturbed_turn_right_25deg_mid_swing_6ns",
    )
    goal_arrival = run_locomotion_v2_harness(
        num_steps=4,
        stride_scale=0.75,
        recover_steps=200,
        target_yaw_deg=0.0,
        goal_xy_m=(0.0, -0.325),
        trial_name="goal_directed_arrival_4step",
    )
    tonic_fail = run_locomotion_v2_harness(
        num_steps=2,
        stride_scale=0.75,
        recover_steps=80,
        mode="tonic_baseline",
        tonic_level=0.05,
        trial_name="fail_closed_tonic_baseline",
    )
    extreme_push_fail = run_locomotion_v2_harness(
        num_steps=2,
        stride_scale=0.75,
        recover_steps=120,
        target_yaw_deg=15.0,
        push_force_n=(0.0, -340.0, 0.0),
        push_start_s=1.5,
        push_duration_s=0.35,
        trial_name="fail_closed_extreme_push_turn",
    )

    checks = {
        "straight_6step_stance_preserved": bool(straight_6["passed"]),
        "turn_left_25deg_6step": bool(turn_left_25["passed"]),
        "turn_right_25deg_6step": bool(turn_right_25["passed"]),
        "turn_right_30deg_6step": bool(turn_right_30["passed"]),
        "disturbed_turn_right_25deg_mid_swing_6ns": bool(disturbed_turn["passed"]),
        "goal_directed_arrival_4step": bool(goal_arrival["passed"]),
        "fail_closed_tonic_baseline": bool(
            (not tonic_fail["passed"])
            and tonic_fail["failure_reason"] is not None
            and tonic_fail["nan_free"]
        ),
        "fail_closed_extreme_push_turn": bool(
            (not extreme_push_fail["passed"])
            and extreme_push_fail["failure_reason"] is not None
            and extreme_push_fail["nan_free"]
        ),
    }
    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    passed = bool(all(checks.values()) and not failure_reasons)
    return {
        "schema": LOCOMOTION_V2_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 floating-base unwelded 416-muscle "
            "Milestone 20 Track A locomotion v2 suite (6-step anti-slip stance-width "
            "preservation, +/-25 deg and -30 deg yaw turns, mid-swing disturbed turn, "
            "closed-loop goal-directed arrival, and fail-closed collapse checks)."
        ),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "trials": {
            "straight_6step_stance_preserved": straight_6,
            "turn_left_25deg_6step": turn_left_25,
            "turn_right_25deg_6step": turn_right_25,
            "turn_right_30deg_6step": turn_right_30,
            "disturbed_turn_right_25deg_mid_swing_6ns": disturbed_turn,
            "goal_directed_arrival_4step": goal_arrival,
            "fail_closed_tonic_baseline": tonic_fail,
            "fail_closed_extreme_push_turn": extreme_push_fail,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unwelded floating-base 416-muscle dynamic bipedal stepping harness."
    )
    parser.add_argument(
        "--mode",
        choices=("nominal", "suite", "locomotion_v2", "locomotion_v2_suite"),
        default="nominal",
        help="Run M19 stepping harness/suite or M20 heading-frame locomotion v2 harness/suite.",
    )
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--stride-scale", type=float, default=0.75)
    parser.add_argument("--recover-steps", type=int, default=200)
    parser.add_argument("--target-yaw-deg", type=float, default=0.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "suite":
        report = run_bipedal_step_suite()
    elif args.mode == "locomotion_v2_suite":
        report = run_locomotion_v2_suite()
    elif args.mode == "locomotion_v2":
        report = run_locomotion_v2_harness(
            num_steps=args.num_steps,
            stride_scale=args.stride_scale,
            recover_steps=args.recover_steps,
            target_yaw_deg=args.target_yaw_deg,
        )
    else:
        report = run_bipedal_step_harness(
            num_steps=args.num_steps,
            stride_scale=args.stride_scale,
            recover_steps=args.recover_steps,
        )

    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
