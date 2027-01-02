"""Unwelded whole-body manipulation controllers and verification harnesses (Milestone 18).

Combines floating-base 416-muscle standing balance (bilateral foot GRF FISTA QP
without pelvis weld or external stabilizing wrenches) with upper-body pick-and-place
(tabletop vial transfer, vial-into-tote insertion) and bimanual tote manipulation
under ``pelvis_weld_stand=False`` and ``dynamic_props=True``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tools.anthro import (
    bimanual_tote_qp as bq,
    compose_anthro_scene,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)

UNWELDED_PICK_PLACE_SCHEMA = "anthro_unwelded_pick_place_v1"
UNWELDED_VIAL_TO_TOTE_SCHEMA = "anthro_unwelded_vial_to_tote_v1"
UNWELDED_BIMANUAL_TOTE_SCHEMA = "anthro_unwelded_bimanual_tote_v1"
UNWELDED_MANIPULATION_SUITE_SCHEMA = "anthro_unwelded_manipulation_suite_v1"
UNWELDED_PERTURBATION_GAUNTLET_SCHEMA = "humanoid-robotics/unwelded-manipulation-gauntlet/1"
UNWELDED_CHAINED_WORKFLOW_SCHEMA = "humanoid-robotics/unwelded-chained-workflow/1"
UNWELDED_CHAINED_WORKFLOW_SUITE_SCHEMA = "humanoid-robotics/unwelded-chained-workflow-suite/1"

CHAINED_TOTE_POS: tuple[float, float, float] = (
    -0.025,
    -0.480,
    compose_anthro_scene.WORKBENCH_SURFACE_Z,
)

DEFAULT_UNWELDED_COM_Y_OFFSET_M: float = 0.032
DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M: float = 0.033
UNWELDED_COM_Y_RAMP_START_M: float = 0.015
UNWELDED_BIMANUAL_COM_Y_RAMP_START_M: float = 0.024


def _extract_leg_partition(
    model: mujoco.MjModel,
    topology: wqp.CouplingTopology,
    data: mujoco.MjData,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Return disjoint leg independent joint indices and leg muscle actuator IDs."""
    leg_names = set(wqp.LEG_IND_JOINTS)
    leg_ind = np.array(
        [i for i, name in enumerate(topology.ind_names) if name in leg_names],
        dtype=np.int32,
    )
    dense_moment = np.zeros((int(model.nu), int(model.nv)), dtype=np.float64)
    mujoco.mju_sparse2dense(
        dense_moment,
        data.actuator_moment,
        data.moment_rownnz,
        data.moment_rowadr,
        data.moment_colind,
    )
    jac_c = topology.coupling_jacobian(data.qpos[: wqp.ANTHRO_NQ])
    mrt = wqp._det_matmat(dense_moment[: wqp.ANTHRO_NU, : wqp.ANTHRO_NV], jac_c).T
    leg_musc = np.where(np.max(np.abs(mrt[leg_ind, :]), axis=0) > 1e-8)[0].astype(
        np.int32
    )
    return leg_ind, leg_musc, {int(idx) for idx in leg_musc}


class UnweldedPickPlaceStepper(wqp.WorkbenchPickPlaceStepper):
    """Floating-base unwelded 416-muscle pick-and-place stepper."""

    CALM_KP_P: float = 2400.0
    HOLD_CALM_KP_P: float = 1350.0
    HOLD_CALM_KD_P: float = 95.0
    HOLD_KD_NULL_SCALE: float = 1.40
    HOLD_LEG_KD_SCALE: float = 1.08
    LIFT_CALM_RAMP_START: float = 0.65
    UNWELDED_IPOS_CLAMP_M: float = 0.045
    UNWELDED_TRUNK_KP_NULL_SCALE: float = 0.20
    UNWELDED_ARM_L_KP_NULL_SCALE: float = 0.20
    PERTURB_PRE_GRASP_DZ_M: float = 0.022
    PERTURB_THUMB_SQUEEZE_MULT: float = 1.15
    PERTURB_LIFT_THUMB_SQUEEZE_MULT: float = 1.45
    PERTURB_LIFT_INDEX_SQUEEZE_MULT: float = 0.75
    PERTURB_TRANSPORT_THUMB_SQUEEZE_MULT: float = 1.15
    PERTURB_TRANSPORT_INDEX_SQUEEZE_MULT: float = 1.00
    PERTURB_TALL_LIFT_WD_RAMP_STEPS: int = 12
    PERTURB_TALL_LIFT_THUMB_SQUEEZE_MULT: float = 1.15
    PERTURB_TALL_LIFT_INDEX_SQUEEZE_MULT: float = 1.00
    PERTURB_KP_P: float = 3400.0
    PERTURB_KI_P: float = 1850.0
    PERTURB_KP_R: float = 145.0
    PERTURB_KI_R: float = 75.0
    PERTURB_KP_WN: float = 12.0
    PERTURB_HOLD_CALM_KP_P: float = 1080.0
    PERTURB_HOLD_CALM_KD_P: float = 45.0
    PERTURB_HOLD_LEG_KD_SCALE: float = 1.08

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        *,
        com_y_offset_m: float = DEFAULT_UNWELDED_COM_Y_OFFSET_M,
        perturbation_hardened: bool = False,
        arrival_data: mujoco.MjData | None = None,
        arrival_yaw_rad: float = 0.0,
        gravity_scale_gains: bool = False,
        friction_coeff: float | None = None,
        trunk_reg_smooth: float | None = None,
        leg_reg_smooth: float | None = None,
        **kwargs: Any,
    ) -> None:
        if arrival_data is not None and "q_stance_base" not in kwargs:
            kwargs["q_stance_base"] = arrival_data.qpos[: wqp.ANTHRO_NQ].copy()
        if arrival_data is not None and "q_start" not in kwargs:
            kwargs["q_start"] = arrival_data.qpos[: wqp.ANTHRO_NQ].copy()
        if abs(float(arrival_yaw_rad)) > 1e-12 and "arrival_yaw_rad" not in kwargs:
            kwargs["arrival_yaw_rad"] = float(arrival_yaw_rad)
        super().__init__(model, topology, **kwargs)
        self.perturbation_hardened = bool(perturbation_hardened)
        d_init = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, d_init, 0)
        mujoco.mj_forward(model, d_init)

        # Keep contact_specs anchored to keyframe-0 local foot frames; rebind arrived
        # post-walk stance via bind_arrival_stance() when arrival_data is supplied.
        self.stand_balance = sbq.UnweldedStandBalanceController(
            model,
            topology,
            data_ref=d_init,
            gravity_scale_gains=bool(gravity_scale_gains),
            friction_coeff=friction_coeff,
            reg_smooth=(5e-3 if leg_reg_smooth is None else float(leg_reg_smooth)),
        )
        self._target_com_y_offset_m = float(com_y_offset_m)
        self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_COM_Y_RAMP_START_M)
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
            d_ref_part = arrival_data
        else:
            self.stand_balance.reset(0.05, float(d_init.time))
            d_ref_part = d_init

        leg_ind, leg_musc, leg_musc_set = _extract_leg_partition(
            model, topology, d_ref_part
        )
        self._leg_ind = leg_ind
        self._leg_musc = leg_musc
        self._base_leg_kd = self.stand_balance.kd.copy()
        leg_set = set(wqp.LEG_IND_JOINTS)
        trunk_set = set(wqp.TRUNK_IND_JOINTS)
        arm_l_set = set(wqp.ARM_IND_JOINTS_L)
        up_mask = np.array(
            [topology.ind_names[int(idx)] not in leg_set for idx in self.prox_idx],
            dtype=bool,
        )
        self.prox_idx = self.prox_idx[up_mask]
        self.kp_jnt = self.kp_jnt[up_mask]
        self.ki_jnt = self.ki_jnt[up_mask]
        self.kd_jnt = self.kd_jnt[up_mask]
        self.kp_null = self.kp_null[up_mask]
        for i, ind_idx in enumerate(self.prox_idx):
            nm = topology.ind_names[int(ind_idx)]
            if nm in trunk_set:
                self.kp_null[i] *= self.UNWELDED_TRUNK_KP_NULL_SCALE
            elif nm in arm_l_set:
                self.kp_null[i] *= self.UNWELDED_ARM_L_KP_NULL_SCALE
        self.kd_null = self.kd_null[up_mask]
        self._base_kd_null = self.kd_null.copy()
        self.imp_p = self.imp_p[up_mask]
        self.wrist_mask_prox = self.wrist_mask_prox[up_mask]
        if self.perturbation_hardened:
            self.kp_null[self.wrist_mask_prox] = float(self.PERTURB_KP_WN)
            self.w_pr = self.w_pr + np.array(
                [0.0, 0.0, self.PERTURB_PRE_GRASP_DZ_M], dtype=np.float64
            )
            self.wrist_target_by_phase["pre_grasp"] = self.w_pr
        self.ijnt = self.ijnt[up_mask]
        self.prox_musc = np.array(
            [int(i) for i in self.prox_musc if int(i) not in leg_musc_set],
            dtype=np.int32,
        )
        if trunk_reg_smooth is not None and (
            not math.isfinite(float(trunk_reg_smooth))
            or float(trunk_reg_smooth) < 0.0
        ):
            raise ValueError(
                f"trunk_reg_smooth must be finite and >= 0.0, got {trunk_reg_smooth!r}"
            )
        self.trunk_reg_smooth: float | None = (
            float(trunk_reg_smooth) if trunk_reg_smooth is not None else None
        )
        self._prox_trunk_mask: np.ndarray | None = None
        if self.trunk_reg_smooth is not None:
            dm_tr = np.zeros((int(model.nu), int(model.nv)), dtype=np.float64)
            mujoco.mju_sparse2dense(
                dm_tr,
                d_ref_part.actuator_moment,
                d_ref_part.moment_rownnz,
                d_ref_part.moment_rowadr,
                d_ref_part.moment_colind,
            )
            jc_tr = topology.coupling_jacobian(d_ref_part.qpos[: wqp.ANTHRO_NQ])
            mrt_tr = wqp._det_matmat(dm_tr[: wqp.ANTHRO_NU, : wqp.ANTHRO_NV], jc_tr).T
            tr_ind = [
                i for i, nm in enumerate(topology.ind_names) if nm in trunk_set
            ]
            tr_musc_set = {
                int(i)
                for i in np.where(np.max(np.abs(mrt_tr[tr_ind, :]), axis=0) > 1e-8)[0]
                if int(i) not in leg_musc_set
            }
            self._prox_trunk_mask = np.array(
                [int(i) in tr_musc_set for i in self.prox_musc], dtype=bool
            )
        self._calm_kp_p = float(self.CALM_KP_P)
        self._calm_kd_p = float(self.CALM_KD_P)
        self._active_phase_name: str = "hover"
        self._active_step: int = 0
        self.last_balance_info: dict[str, float] = {
            "com_z_m": float(d_init.body(self.stand_balance.full_body_id).subtree_com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(
                d_init, self.stand_balance.pelvis_id
            ),
            "r_foot_sensor_n": 0.0,
            "l_foot_sensor_n": 0.0,
            "planned_grf_z_n": 0.0,
        }
        self._pre_keep: tuple[np.ndarray, np.ndarray] | None = None

    @classmethod
    def for_vial_to_tote(
        cls,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        data: mujoco.MjData,
        *,
        initial_vial: np.ndarray | None = None,
        place_object: np.ndarray | None = None,
        q_start: np.ndarray | None = None,
        lift_height_m: float = wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp: bool = True,
        com_y_offset_m: float = DEFAULT_UNWELDED_COM_Y_OFFSET_M,
        perturbation_hardened: bool = False,
        arrival_data: mujoco.MjData | None = None,
        arrival_yaw_rad: float = 0.0,
        gravity_scale_gains: bool = False,
        friction_coeff: float | None = None,
        trunk_reg_smooth: float | None = None,
        leg_reg_smooth: float | None = None,
    ) -> UnweldedPickPlaceStepper:
        inst = super().for_vial_to_tote(
            model,
            topology,
            data,
            initial_vial=initial_vial,
            place_object=place_object,
            q_start=(
                arrival_data.qpos[: wqp.ANTHRO_NQ].copy()
                if (q_start is None and arrival_data is not None)
                else q_start
            ),
            lift_height_m=lift_height_m,
            phase_steps=phase_steps,
            tabletop_z=tabletop_z,
            reactive_grasp=reactive_grasp,
            q_stance_base=(
                arrival_data.qpos[: wqp.ANTHRO_NQ].copy()
                if arrival_data is not None
                else None
            ),
            arrival_yaw_rad=arrival_yaw_rad,
        )
        if not isinstance(inst, UnweldedPickPlaceStepper):
            raise TypeError(f"Expected UnweldedPickPlaceStepper, got {type(inst).__name__}")
        inst._target_com_y_offset_m = float(com_y_offset_m)
        inst.stand_balance.gravity_scale_gains = bool(gravity_scale_gains)
        if friction_coeff is not None:
            inst.stand_balance._friction_coeff = float(friction_coeff)
        if leg_reg_smooth is not None:
            if not math.isfinite(float(leg_reg_smooth)) or float(leg_reg_smooth) < 0.0:
                raise ValueError(
                    f"leg_reg_smooth must be finite and >= 0.0, got {leg_reg_smooth!r}"
                )
            inst.stand_balance.reg_smooth = float(leg_reg_smooth)
        if trunk_reg_smooth is not None:
            if not math.isfinite(float(trunk_reg_smooth)) or float(trunk_reg_smooth) < 0.0:
                raise ValueError(
                    f"trunk_reg_smooth must be finite and >= 0.0, got {trunk_reg_smooth!r}"
                )
            inst.trunk_reg_smooth = float(trunk_reg_smooth)
            d_tr = arrival_data if arrival_data is not None else data
            dm_tr = np.zeros((int(model.nu), int(model.nv)), dtype=np.float64)
            mujoco.mju_sparse2dense(
                dm_tr,
                d_tr.actuator_moment,
                d_tr.moment_rownnz,
                d_tr.moment_rowadr,
                d_tr.moment_colind,
            )
            jc_tr = topology.coupling_jacobian(d_tr.qpos[: wqp.ANTHRO_NQ])
            mrt_tr = wqp._det_matmat(dm_tr[: wqp.ANTHRO_NU, : wqp.ANTHRO_NV], jc_tr).T
            tr_set = set(wqp.TRUNK_IND_JOINTS)
            tr_ind = [i for i, nm in enumerate(topology.ind_names) if nm in tr_set]
            leg_m_set = {int(i) for i in inst._leg_musc}
            tr_m_set = {
                int(i)
                for i in np.where(np.max(np.abs(mrt_tr[tr_ind, :]), axis=0) > 1e-8)[0]
                if int(i) not in leg_m_set
            }
            inst._prox_trunk_mask = np.array(
                [int(i) in tr_m_set for i in inst.prox_musc], dtype=bool
            )
        if arrival_data is not None:
            inst.stand_balance.bind_arrival_stance(
                model,
                arrival_data,
                arrival_yaw_rad=(
                    float(arrival_yaw_rad)
                    if abs(float(arrival_yaw_rad)) > 1e-12
                    else None
                ),
            )
            inst.last_balance_info["com_z_m"] = float(
                arrival_data.body(inst.stand_balance.full_body_id).subtree_com[2]
            )
            inst.last_balance_info["pelvis_tilt_deg"] = sbq.compute_pelvis_tilt_deg(
                arrival_data, inst.stand_balance.pelvis_id
            )
        if perturbation_hardened:
            inst.perturbation_hardened = True
            inst.kp_null[inst.wrist_mask_prox] = float(inst.PERTURB_KP_WN)
            inst.w_pr = inst.w_pr + np.array(
                [0.0, 0.0, inst.PERTURB_PRE_GRASP_DZ_M], dtype=np.float64
            )
            inst.wrist_target_by_phase["pre_grasp"] = inst.w_pr
        return inst

    def reset_state(self, start_time: float = 0.0) -> None:
        self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_COM_Y_RAMP_START_M)
        self.stand_balance.kd[:] = self._base_leg_kd
        self.kd_null[:] = self._base_kd_null
        self._calm_kp_p = float(self.CALM_KP_P)
        self._calm_kd_p = float(self.CALM_KD_P)
        self._active_phase_name = "hover"
        self._active_step = 0
        self.stand_balance.reset(0.05, start_time=float(start_time))
        self.ap[:] = self.a_f_bg
        self.iti.fill(0.0)
        self.ijnt.fill(0.0)
        self.ipos.fill(0.0)
        self.iori.fill(0.0)
        self._pre_keep = None
        self._w_h_act = None
        self._q_h_act = None
        self._q_ti_seated = None
        self._clear_reactive_state()
        self.last_tactile_feedback = wqp.HandTactileFeedback()
        self.last_reactive_telemetry = self._build_reactive_telemetry(
            self.last_tactile_feedback
        )

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.stand_balance.resync_from_data(model, data)
        nu = min(int(model.nu), wqp.ANTHRO_NU)
        self.ap[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
        self._pre_keep = None
        self.last_tactile_feedback = self.read_tactile_feedback(model, data)
        self.last_reactive_telemetry = self._build_reactive_telemetry(
            self.last_tactile_feedback
        )
        self.last_balance_info = {
            "com_z_m": float(data.body(self.stand_balance.full_body_id).subtree_com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(
                data, self.stand_balance.pelvis_id
            ),
            "r_foot_sensor_n": float(data.sensor("r_foot").data[0])
            + float(data.sensor("r_toes").data[0]),
            "l_foot_sensor_n": float(data.sensor("l_foot").data[0])
            + float(data.sensor("l_toes").data[0]),
            "planned_grf_z_n": float(self.last_balance_info.get("planned_grf_z_n", 0.0)),
        }

    def step_phase(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        step: int,
        n_steps: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if phase_name == "hover":
            frac = min(1.0, float(step + 1) / float(max(1, int(n_steps))))
            self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_COM_Y_RAMP_START_M) + (
                self._target_com_y_offset_m - float(UNWELDED_COM_Y_RAMP_START_M)
            ) * frac
        else:
            self.stand_balance.COM_Y_OFFSET_M = self._target_com_y_offset_m

        hold_kp_p = (
            float(self.PERTURB_HOLD_CALM_KP_P)
            if self.perturbation_hardened
            else float(self.HOLD_CALM_KP_P)
        )
        hold_kd_p = (
            float(self.PERTURB_HOLD_CALM_KD_P)
            if self.perturbation_hardened
            else float(self.HOLD_CALM_KD_P)
        )
        hold_leg_kd = (
            float(self.PERTURB_HOLD_LEG_KD_SCALE)
            if self.perturbation_hardened
            else float(self.HOLD_LEG_KD_SCALE)
        )
        if phase_name == "lift":
            if self.perturbation_hardened and int(step) == 0:
                self.ipos[:] = np.clip(
                    self.ipos * (float(self.PERTURB_KI_P) / 950.0),
                    -self.UNWELDED_IPOS_CLAMP_M,
                    self.UNWELDED_IPOS_CLAMP_M,
                )
            a_kd = min(1.0, float(step + 1) / 30.0)
            self.stand_balance.kd[:] = self._base_leg_kd * (
                (1.0 - a_kd) + a_kd * hold_leg_kd
            )
            frac = float(step + 1) / float(max(1, int(n_steps)))
            b = max(
                0.0,
                min(
                    1.0,
                    (frac - self.LIFT_CALM_RAMP_START)
                    / max(1e-6, 1.0 - self.LIFT_CALM_RAMP_START),
                ),
            )
            self._calm_kp_p = (1.0 - b) * float(self.CALM_KP_P) + b * hold_kp_p
            self._calm_kd_p = (1.0 - b) * float(self.CALM_KD_P) + b * hold_kd_p
        elif phase_name == "hold":
            self.stand_balance.kd[:] = self._base_leg_kd * hold_leg_kd
            self._calm_kp_p = hold_kp_p
            self._calm_kd_p = hold_kd_p
        elif phase_name == "transport":
            a_kd = min(1.0, float(step + 1) / 30.0)
            self.stand_balance.kd[:] = self._base_leg_kd * (
                (1.0 - a_kd) * hold_leg_kd + a_kd
            )
            b = min(1.0, float(step + 1) / 25.0)
            self._calm_kp_p = (1.0 - b) * hold_kp_p + b * float(self.CALM_KP_P)
            self._calm_kd_p = (1.0 - b) * hold_kd_p + b * float(self.CALM_KD_P)
        else:
            self.stand_balance.kd[:] = self._base_leg_kd
            self._calm_kp_p = float(self.CALM_KP_P)
            self._calm_kd_p = float(self.CALM_KD_P)

        self.kd_null[:] = self._base_kd_null * (
            self.HOLD_KD_NULL_SCALE if phase_name == "hold" else 1.0
        )

        u_leg, bal_info = self.stand_balance.compute_ctrl(model, data)
        self.last_balance_info = bal_info
        self._active_phase_name = str(phase_name)
        self._active_step = int(step)
        if phase_name == "pre_grasp" and int(n_steps) > 15 and int(step) == int(n_steps) - 15:
            self._pre_keep = (self.ipos.copy(), self.iori.copy())
        else:
            self._pre_keep = None
        ctrl, target = super().step_phase(model, data, phase_name, step, n_steps, dt_ctrl)
        out = ctrl.copy()
        out[self._leg_musc] = u_leg[self._leg_musc]
        self.ap[self._leg_musc] = out[self._leg_musc]
        return out, target

    def _compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        w_des: np.ndarray,
        v_des: np.ndarray,
        q_p: np.ndarray,
        q_ti_des: np.ndarray,
        squeeze_gain_n: float,
        dt_ctrl: float,
        *,
        squeeze_index_gain_n: float | None = None,
        open_stiff_blend: float = 0.0,
        th_blend: float = 0.0,
        th_target: np.ndarray | None = None,
        use_joint_pid: bool = False,
        qd_p_ref: np.ndarray | None = None,
        calm_blend: float = 0.0,
        wrist_damp_blend: float = 0.0,
    ) -> np.ndarray:
        if self._pre_keep is not None:
            self.ipos[:], self.iori[:] = self._pre_keep
            self._pre_keep = None
        ph_now = self._active_phase_name
        use_sharp = bool(
            self.perturbation_hardened and ph_now in ("pre_grasp", "pinch_close")
        )
        tall_blend = float(
            np.clip((float(self.w_li[2] - self.w_pi[2]) - 0.10) / 0.10, 0.0, 1.0)
        )
        if self.perturbation_hardened and ph_now == "lift":
            tall_wd = max(
                0.0,
                1.0
                - float(self._active_step) / float(max(1, self.PERTURB_TALL_LIFT_WD_RAMP_STEPS)),
            )
            wrist_damp_blend = max(
                float(wrist_damp_blend),
                (1.0 - tall_blend) * 1.0 + tall_blend * tall_wd,
            )
        sq_ix_base = (
            float(squeeze_gain_n)
            if squeeze_index_gain_n is None
            else float(squeeze_index_gain_n)
        )
        if use_sharp:
            sq_th_n = float(squeeze_gain_n) * float(self.PERTURB_THUMB_SQUEEZE_MULT)
            sq_ix_n = sq_ix_base
        elif self.perturbation_hardened and ph_now == "lift":
            th_m = (
                (1.0 - tall_blend) * float(self.PERTURB_LIFT_THUMB_SQUEEZE_MULT)
                + tall_blend * float(self.PERTURB_TALL_LIFT_THUMB_SQUEEZE_MULT)
            )
            ix_m = (
                (1.0 - tall_blend) * float(self.PERTURB_LIFT_INDEX_SQUEEZE_MULT)
                + tall_blend * float(self.PERTURB_TALL_LIFT_INDEX_SQUEEZE_MULT)
            )
            sq_th_n = float(squeeze_gain_n) * th_m
            sq_ix_n = sq_ix_base * ix_m
        elif self.perturbation_hardened and ph_now in ("hold", "transport"):
            th_m = (
                (1.0 - tall_blend) * float(self.PERTURB_TRANSPORT_THUMB_SQUEEZE_MULT)
                + tall_blend * 1.0
            )
            ix_m = (
                (1.0 - tall_blend) * float(self.PERTURB_TRANSPORT_INDEX_SQUEEZE_MULT)
                + tall_blend * 1.0
            )
            sq_th_n = float(squeeze_gain_n) * th_m
            sq_ix_n = sq_ix_base * ix_m
        else:
            sq_th_n = float(squeeze_gain_n)
            sq_ix_n = sq_ix_base
        self._dense_moment.fill(0.0)
        mujoco.mju_sparse2dense(
            self._dense_moment,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        m_a = self._dense_moment[: wqp.ANTHRO_NU, : wqp.ANTHRO_NV]
        f0, slope = wqp.linearize_hill_muscles(model, data)
        qc = data.qpos[: wqp.ANTHRO_NQ]
        qdc = data.qvel[: wqp.ANTHRO_NV]
        jc = self.topology.coupling_jacobian(qc)
        mr_t = wqp._det_matmat(m_a, jc).T
        tau0 = wqp._det_matvec(mr_t, f0)
        ar = mr_t * slope[None, :]
        tb = wqp._det_mattvec(
            jc, data.qfrc_bias[: wqp.ANTHRO_NV] - data.qfrc_passive[: wqp.ANTHRO_NV]
        )

        q_ti_cur = qc[self.ti_qadr]
        qd_ti_cur = qdc[self.topology.ind_dofadr[self.ti_ind_idx]]
        ti_err = np.clip(q_ti_des - q_ti_cur, -0.8, 0.8)
        kp_eff = (1.0 - calm_blend) * 6.5 + calm_blend * self.CALM_KP_TI + 22.0 * open_stiff_blend
        if open_stiff_blend > 0.0:
            if open_stiff_blend >= 0.99:
                self.iti[:] = np.clip(0.995 * self.iti + ti_err * dt_ctrl, -0.45, 0.45)
            tau_i: Any = (18.0 * open_stiff_blend) * self.iti
        else:
            tau_i = 0.0
        kd_ti_eff = (1.0 - calm_blend) * 0.16 + calm_blend * self.CALM_KD_TI
        tau_des_ti = tb[self.ti_ind_idx] + kp_eff * ti_err + tau_i - kd_ti_eff * qd_ti_cur

        if sq_th_n > 0.0 or sq_ix_n > 0.0:
            self._jac_th.fill(0.0)
            self._jac_ix.fill(0.0)
            mujoco.mj_jacGeom(model, data, self._jac_th, None, self.th_gid)
            mujoco.mj_jacGeom(model, data, self._jac_ix, None, self.ix_gid)
            jc_ti = jc[:, self.ti_ind_idx]
            d_vec = data.geom_xpos[self.ix_gid] - data.geom_xpos[self.th_gid]
            u = d_vec.copy()
            u[2] = 0.0
            f_th_world = u / max(wqp._det_norm(u), 1e-6)
            j_th_ti = wqp._det_matmat(self._jac_th[:, : wqp.ANTHRO_NV], jc_ti)
            j_ix_ti = wqp._det_matmat(self._jac_ix[:, : wqp.ANTHRO_NV], jc_ti)
            tau_des_ti = (
                tau_des_ti
                + wqp._det_mattvec(j_th_ti, sq_th_n * f_th_world)
                + wqp._det_mattvec(j_ix_ti, -sq_ix_n * f_th_world)
            )

        reg_sm_eff = (1.0 - calm_blend) * 1e-3 + calm_blend * 0.18
        a_ti_mat = ar[np.ix_(self.ti_ind_idx, self.ti_musc)]
        b_ti = tau_des_ti - tau0[self.ti_ind_idx]
        sc_ti = 1.0 / np.maximum(wqp._det_row_norms(a_ti_mat), 0.025)
        a_ti, _ = wqp.solve_fista_box_qp(
            a_ti_mat * sc_ti[:, None],
            b_ti * sc_ti,
            a_prev=self.ap[self.ti_musc],
            reg_act=2e-4,
            reg_smooth=reg_sm_eff,
            max_iters=50,
        )
        a_full = self.a_f_bg.copy()
        a_full[self.ti_musc] = a_ti
        if th_blend > 0.0:
            target_vec = self.TH_TARGET if th_target is None else th_target
            a_full[self.th_musc_ids] = (
                (1.0 - th_blend) * a_full[self.th_musc_ids] + th_blend * target_vec
            )
        af = a_full[self.fing_musc]

        wd = max(float(calm_blend), float(wrist_damp_blend))
        qdp = qdc[self.topology.ind_dofadr[self.prox_idx]]
        qerr_p = (
            q_p[self.topology.ind_qposadr[self.prox_idx]]
            - qc[self.topology.ind_qposadr[self.prox_idx]]
        )
        if use_joint_pid:
            qerr_c = np.clip(qerr_p, -0.80, 0.80)
            self.ijnt[:] = np.clip(0.995 * self.ijnt + qerr_c * dt_ctrl, -0.80, 0.80)
            qdr = (
                np.zeros_like(qdp)
                if qd_p_ref is None
                else qd_p_ref[self.topology.ind_dofadr[self.prox_idx]]
            )
            td = (
                tb[self.prox_idx]
                + self.kp_jnt * qerr_c
                + self.ki_jnt * self.ijnt
                + self.kd_jnt * (qdr - qdp)
            )
            imp_eff = self.imp_p
            reg_sm_prox = reg_sm_eff
        else:
            self._jacp.fill(0.0)
            self._jacr.fill(0.0)
            mujoco.mj_jacBody(model, data, self._jacp, self._jacr, self.wrist_id)
            jcp = jc[:, self.prox_idx]
            jp = wqp._det_matmat(self._jacp[:, : wqp.ANTHRO_NV], jcp)
            jr = wqp._det_matmat(self._jacr[:, : wqp.ANTHRO_NV], jcp)
            wc = data.body(self.wrist_body).xpos
            rc = data.body(self.wrist_body).xmat.reshape(3, 3)
            pe = w_des - wc
            oe = 0.5 * (
                np.cross(rc[:, 0], self.R_T[:, 0])
                + np.cross(rc[:, 1], self.R_T[:, 1])
                + np.cross(rc[:, 2], self.R_T[:, 2])
            )
            self.ipos[:] = np.clip(
                0.995 * self.ipos + (1.0 - 0.5 * calm_blend) * pe * dt_ctrl,
                -self.UNWELDED_IPOS_CLAMP_M,
                self.UNWELDED_IPOS_CLAMP_M,
            )
            iori_decay = (1.0 - wd) * 0.995 + wd * 0.96
            self.iori[:] = np.clip(
                iori_decay * self.iori + (1.0 - 0.7 * wd) * oe * dt_ctrl,
                -0.18,
                0.18,
            )
            base_kp_p = float(self.PERTURB_KP_P) if use_sharp else 2600.0
            base_ki_p = float(self.PERTURB_KI_P) if use_sharp else 950.0
            base_kp_r = float(self.PERTURB_KP_R) if use_sharp else 85.0
            base_ki_r = float(self.PERTURB_KI_R) if use_sharp else 35.0
            base_kp_wn = float(self.PERTURB_KP_WN) if use_sharp else 40.0
            kp_p = (1.0 - calm_blend) * base_kp_p + calm_blend * self._calm_kp_p
            kd_p = (1.0 - calm_blend) * 230.0 + calm_blend * self._calm_kd_p
            ki_p = (1.0 - calm_blend) * base_ki_p + calm_blend * self.CALM_KI_P
            kp_r = (1.0 - wd) * base_kp_r + wd * 20.0
            ki_r = (1.0 - wd) * base_ki_r + wd * 8.0
            kd_r = (1.0 - wd) * 8.5 + wd * 2.2
            ft = (
                kp_p * np.clip(pe, -0.08, 0.08)
                + ki_p * self.ipos
                + kd_p * (v_des - wqp._det_matvec(jp, qdp))
            )
            mt = (
                kp_r * np.clip(oe, -0.5, 0.5)
                + ki_r * self.iori
                - kd_r * wqp._det_matvec(jr, qdp)
            )
            kp_n = self.kp_null.copy()
            kd_n = ((1.0 - calm_blend) + calm_blend * 0.55) * self.kd_null.copy()
            imp_eff = self.imp_p.copy()
            if wd > 0.0:
                kp_n[self.wrist_mask_prox] = (1.0 - wd) * base_kp_wn + wd * 18.0
                kd_n[self.wrist_mask_prox] = (1.0 - wd) * 8.0 + wd * 2.5
                imp_eff[self.wrist_mask_prox] = (1.0 - wd) * 9.0 + wd * 2.5
            td = (
                tb[self.prox_idx]
                + wqp._det_mattvec(jp, ft)
                + wqp._det_mattvec(jr, mt)
                + kp_n * np.clip(qerr_p, -0.35, 0.35)
                - kd_n * qdp
            )
            reg_sm_prox = max(
                reg_sm_eff,
                (1.0 - float(wrist_damp_blend)) * 1e-3
                + float(wrist_damp_blend) * self.WRIST_DAMP_REG_SMOOTH,
            )

        bp = td - tau0[self.prox_idx] - wqp._det_matvec(
            ar[np.ix_(self.prox_idx, self.fing_musc)], af
        )
        app = ar[np.ix_(self.prox_idx, self.prox_musc)]
        sc = imp_eff / np.maximum(wqp._det_row_norms(app), 0.50)
        reg_sm_arg: float | np.ndarray = reg_sm_prox
        if self.trunk_reg_smooth is not None and self._prox_trunk_mask is not None:
            reg_sm_vec = np.full(len(self.prox_musc), float(reg_sm_prox), dtype=np.float64)
            reg_sm_vec[self._prox_trunk_mask] = np.maximum(
                reg_sm_vec[self._prox_trunk_mask], self.trunk_reg_smooth
            )
            reg_sm_arg = reg_sm_vec
        ap_prox, _ = wqp.solve_fista_box_qp(
            app * sc[:, None],
            bp * sc,
            a_prev=self.ap[self.prox_musc],
            reg_act=1e-4,
            reg_smooth=reg_sm_arg,
            max_iters=50 if use_joint_pid else 40,
        )
        a_full[self.prox_musc] = ap_prox
        if calm_blend > 0.0:
            ae = (1.0 - calm_blend) * 1.0 + calm_blend * 0.35
            a_full = (1.0 - ae) * self.ap + ae * a_full
        elif wrist_damp_blend > 0.0:
            aep = (
                (1.0 - float(wrist_damp_blend)) * 1.0
                + float(wrist_damp_blend) * self.WRIST_DAMP_PROX_EMA
            )
            a_full[self.prox_musc] = (
                (1.0 - aep) * self.ap[self.prox_musc]
                + aep * a_full[self.prox_musc]
            )
        self.ap[:] = a_full
        return a_full


class UnweldedBimanualToteStepper(bq.BimanualToteStepper):
    """Floating-base unwelded 416-muscle bimanual tote stepper (zero tote oracle)."""

    DEFAULT_UNWELDED_LIFT_HEIGHT_M: float = 0.145

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        *,
        left_handle_pos: np.ndarray,
        right_handle_pos: np.ndarray,
        q_start: np.ndarray | None = None,
        lift_height_m: float = DEFAULT_UNWELDED_LIFT_HEIGHT_M,
        lateral_shift_m: float = 0.0,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
        com_y_offset_m: float = DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M,
    ) -> None:
        super().__init__(
            model,
            topology,
            left_handle_pos=left_handle_pos,
            right_handle_pos=right_handle_pos,
            q_start=q_start,
            lift_height_m=lift_height_m,
            lateral_shift_m=lateral_shift_m,
            phase_steps=phase_steps,
            tabletop_z=tabletop_z,
        )
        d_init = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, d_init, 0)
        mujoco.mj_forward(model, d_init)
        self.stand_balance = sbq.UnweldedStandBalanceController(
            model, topology, data_ref=d_init
        )
        self._target_com_y_offset_m = float(com_y_offset_m)
        self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_BIMANUAL_COM_Y_RAMP_START_M)
        self.stand_balance.reset(0.05, float(d_init.time))

        leg_ind, leg_musc, _ = _extract_leg_partition(model, topology, d_init)
        self._leg_ind = leg_ind
        self._leg_musc = leg_musc
        self.controller.dof_importance[leg_ind] = 0.0
        self.controller.kp[leg_ind] = 0.0
        self.controller.kd[leg_ind] = 0.0
        self.controller.ki[leg_ind] = 0.0
        tr_ind = [
            i for i, name in enumerate(topology.ind_names) if name in wqp.TRUNK_IND_JOINTS
        ]
        self.controller.kp[tr_ind] = 600.0
        self.controller.kd[tr_ind] = 100.0
        self.controller.dof_importance[tr_ind] = 4.0

        self._q_pel_ref = d_init.qpos[:7].copy()
        self._live_pel_qpos = d_init.qpos[:7].copy()
        self._d_fk_ref = mujoco.MjData(model)
        self._d_fk_cur = mujoco.MjData(model)
        self.last_balance_info: dict[str, float] = {
            "com_z_m": float(d_init.body(self.stand_balance.full_body_id).subtree_com[2]),
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(
                d_init, self.stand_balance.pelvis_id
            ),
            "r_foot_sensor_n": 0.0,
            "l_foot_sensor_n": 0.0,
            "planned_grf_z_n": 0.0,
        }

    @classmethod
    def from_scene_data(
        cls,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        data: mujoco.MjData,
        *,
        q_start: np.ndarray | None = None,
        lift_height_m: float = DEFAULT_UNWELDED_LIFT_HEIGHT_M,
        lateral_shift_m: float = 0.0,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
        com_y_offset_m: float = DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M,
    ) -> UnweldedBimanualToteStepper:
        try:
            left_h = data.site("tote_left_handle_site").xpos.copy()
            right_h = data.site("tote_right_handle_site").xpos.copy()
        except KeyError:
            left_h = np.array([-0.149, -0.480, 0.967], dtype=np.float64)
            right_h = np.array([0.099, -0.480, 0.967], dtype=np.float64)
        return cls(
            model,
            topology,
            left_handle_pos=left_h,
            right_handle_pos=right_h,
            q_start=data.qpos[: wqp.ANTHRO_NQ].copy() if q_start is None else q_start,
            lift_height_m=lift_height_m,
            lateral_shift_m=lateral_shift_m,
            phase_steps=phase_steps,
            tabletop_z=tabletop_z,
            com_y_offset_m=com_y_offset_m,
        )

    def reset_state(
        self, q_start: np.ndarray | None = None, start_time: float = 0.0
    ) -> None:
        super().reset_state(q_start=q_start)
        self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_BIMANUAL_COM_Y_RAMP_START_M)
        self.stand_balance.reset(0.05, start_time=float(start_time))

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        super().resync_from_data(model, data)
        self.stand_balance.resync_from_data(model, data)
        self._live_pel_qpos = data.qpos[:7].copy()

    def _apply_wrist_ik_delta(
        self,
        model: mujoco.MjModel,
        q_base: np.ndarray,
        dwr: np.ndarray,
        dwl: np.ndarray,
    ) -> np.ndarray:
        """Compensate robot-own pelvis displacement via forward kinematics (zero tote oracle)."""
        self._d_fk_ref.qpos[: wqp.ANTHRO_NQ] = q_base[: wqp.ANTHRO_NQ]
        self._d_fk_ref.qpos[:7] = self._q_pel_ref
        mujoco.mj_kinematics(model, self._d_fk_ref)

        self._d_fk_cur.qpos[: wqp.ANTHRO_NQ] = q_base[: wqp.ANTHRO_NQ]
        self._d_fk_cur.qpos[:7] = self._live_pel_qpos
        mujoco.mj_kinematics(model, self._d_fk_cur)

        comp_r = np.clip(
            self._d_fk_ref.body(self._lunate_r_id).xpos
            - self._d_fk_cur.body(self._lunate_r_id).xpos,
            -0.09,
            0.09,
        )
        comp_l = np.clip(
            self._d_fk_ref.body(self._lunate_l_id).xpos
            - self._d_fk_cur.body(self._lunate_l_id).xpos,
            -0.09,
            0.09,
        )
        return super()._apply_wrist_ik_delta(model, q_base, dwr + comp_r, dwl + comp_l)

    def step_phase(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        step: int,
        n_steps: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        self._live_pel_qpos = data.qpos[:7].copy()
        if phase_name == "approach":
            frac = min(1.0, float(step + 1) / float(max(1, int(n_steps))))
            self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_BIMANUAL_COM_Y_RAMP_START_M) + (
                self._target_com_y_offset_m - float(UNWELDED_BIMANUAL_COM_Y_RAMP_START_M)
            ) * frac
        else:
            self.stand_balance.COM_Y_OFFSET_M = self._target_com_y_offset_m
        u_leg, bal_info = self.stand_balance.compute_ctrl(model, data)
        self.last_balance_info = bal_info
        ctrl, targets = super().step_phase(model, data, phase_name, step, n_steps, dt_ctrl)
        out = ctrl.copy()
        out[self._leg_musc] = u_leg[self._leg_musc]
        self.controller._a_prev[self._leg_musc] = out[self._leg_musc]
        return out, targets


def _verify_unwelded_scene(model: mujoco.MjModel) -> None:
    """Confirm zero pelvis_weld_stand equality constraint is compiled into model."""
    for idx in range(int(model.neq)):
        name = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), idx) or ""
        if name == "pelvis_weld_stand":
            raise RuntimeError("pelvis_weld_stand equality must not exist in unwelded mode")


def _build_unwelded_perturbed_pick_place_scene(
    *,
    vial_xy_offset_m: tuple[float, float] = (0.0, 0.0),
    vial_mass_scale: float = 1.0,
    vial_friction_scale: float = 1.0,
    tote_pos: tuple[float, float, float] | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build unwelded floating-base workbench scene with validated object perturbations."""
    xy = np.asarray(vial_xy_offset_m, dtype=np.float64)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("vial_xy_offset_m must be a finite two-vector")
    if abs(float(xy[0])) > 0.10 or abs(float(xy[1])) > 0.10:
        raise ValueError("vial_xy_offset_m components must lie within [-0.10, 0.10] m")
    if not math.isfinite(vial_mass_scale) or float(vial_mass_scale) <= 0.0:
        raise ValueError("vial_mass_scale must be positive and finite")
    if not math.isfinite(vial_friction_scale) or float(vial_friction_scale) <= 0.0:
        raise ValueError("vial_friction_scale must be positive and finite")

    prop_pos: tuple[float, float, float] | None = None
    if float(xy[0]) != 0.0 or float(xy[1]) != 0.0:
        _, default_prop = compose_anthro_scene.resolve_default_prop_positions(
            include_workbench=True,
            include_tote=True,
            include_prop=True,
        )
        prop_pos = (
            float(default_prop[0]) + float(xy[0]),
            float(default_prop[1]) + float(xy[1]),
            float(default_prop[2]),
        )

    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        tote_pos=tote_pos,
        prop_pos=prop_pos,
        dynamic_props=True,
        pelvis_weld_stand=False,
    )
    if float(vial_mass_scale) != 1.0:
        vial_spec_body = spec.body("prop_calibration_vial")
        if vial_spec_body is None:
            raise KeyError("prop_calibration_vial body missing from composed spec")
        for geom in vial_spec_body.geoms:
            if float(geom.mass) > 0.0:
                geom.mass = float(geom.mass) * float(vial_mass_scale)

    model = spec.compile()
    _verify_unwelded_scene(model)
    vial_bid = int(model.body("prop_calibration_vial").id)
    vial_slide_frictions: list[float] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != vial_bid:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        if float(vial_friction_scale) != 1.0:
            model.geom_friction[gid, :] *= float(vial_friction_scale)
        vial_slide_frictions.append(float(model.geom_friction[gid, 0]))

    if float(vial_friction_scale) < 1.0:
        hand_l_bids = {int(model.body(bname).id) for bname in wqp.HAND_COLLISION_BODIES_L}
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) not in hand_l_bids:
                continue
            if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
                continue
            model.geom_friction[gid, :] *= float(vial_friction_scale)

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    perturbations_info = {
        "vial_xy_offset_m": [round(float(xy[0]), 6), round(float(xy[1]), 6)],
        "vial_mass_scale": round(float(vial_mass_scale), 6),
        "vial_friction_scale": round(float(vial_friction_scale), 6),
        "vial_mass_kg": round(float(model.body_mass[vial_bid]), 6),
        "vial_slide_friction": (
            round(float(vial_slide_frictions[0]), 6) if vial_slide_frictions else None
        ),
    }
    return model, data, perturbations_info


def _evaluate_balance_trace(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stand_balance: sbq.UnweldedStandBalanceController,
    min_com_z_m: float,
    max_pelvis_tilt_deg: float,
    post_settle_steps: int,
    bilateral_support_steps: int,
    actual_substeps: int,
    push_applied_substeps: int,
    push_vec: np.ndarray,
    push_start_s: float,
    push_duration_s: float,
    nan_free: bool,
    thresholds: dict[str, float | int],
) -> tuple[dict[str, Any], list[str]]:
    dt_s = float(model.opt.timestep)
    sim_time_s = float(actual_substeps) * dt_s
    bilateral_ratio = (
        float(bilateral_support_steps) / float(post_settle_steps)
        if post_settle_steps > 0
        else 0.0
    )
    fbuf = np.zeros(6, dtype=np.float64)
    if nan_free:
        mujoco.mj_subtreeVel(model, data)
        end_com_speed = float(
            wqp._det_norm(data.subtree_linvel[stand_balance.full_body_id])
        )
        end_tilt = sbq.compute_pelvis_tilt_deg(data, stand_balance.pelvis_id)
        end_r_con, end_l_con, _ = sbq.compute_foot_floor_contact_forces(
            model, data, force_buf=fbuf
        )
        end_r_sens = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        end_l_sens = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
    else:
        end_com_speed = None
        end_tilt = None
        end_r_con = None
        end_l_con = None
        end_r_sens = None
        end_l_sens = None

    failures: list[str] = []
    if not nan_free:
        failures.append("balance_nonfinite_state")
    if sim_time_s + 1e-6 < float(thresholds["min_duration_s"]):
        failures.append("balance_duration_below_threshold")
    if not math.isfinite(min_com_z_m) or min_com_z_m < float(thresholds["min_com_z_m"]):
        failures.append("balance_com_z_below_collapse_threshold")
    if not math.isfinite(max_pelvis_tilt_deg) or max_pelvis_tilt_deg > float(
        thresholds["max_pelvis_tilt_deg"]
    ):
        failures.append("balance_pelvis_tilt_above_threshold")
    if end_tilt is None or end_tilt > float(thresholds["max_end_pelvis_tilt_deg"]):
        failures.append("balance_end_pelvis_tilt_above_threshold")
    if bilateral_ratio < float(thresholds["min_bilateral_support_ratio"]):
        failures.append("balance_bilateral_foot_support_below_threshold")
    if (
        end_r_con is None
        or end_l_con is None
        or end_r_con < float(thresholds["min_end_foot_contact_n"])
        or end_l_con < float(thresholds["min_end_foot_contact_n"])
    ):
        failures.append("balance_end_bilateral_foot_contact_missing")
    if (
        end_r_sens is None
        or end_l_sens is None
        or (end_r_sens + end_l_sens) < float(thresholds["min_end_total_foot_sensor_n"])
    ):
        failures.append("balance_end_foot_touch_sensor_below_threshold")
    if end_com_speed is None or end_com_speed > float(
        thresholds["max_end_com_speed_mps"]
    ):
        failures.append("balance_end_com_speed_above_threshold")

    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_impulse_ns = (
        float(wqp._det_norm(push_vec)) * float(push_applied_substeps) * dt_s
        if has_push
        else 0.0
    )
    report = {
        "passed": bool(nan_free and not failures),
        "failure_reasons": failures,
        "sim_time_s": wqp._nullable_float(sim_time_s, 6),
        "min_com_z_m": wqp._nullable_float(min_com_z_m, 5)
        if math.isfinite(min_com_z_m)
        else None,
        "end_com_speed_mps": wqp._nullable_float(end_com_speed, 5),
        "max_pelvis_tilt_deg": wqp._nullable_float(max_pelvis_tilt_deg, 4)
        if math.isfinite(max_pelvis_tilt_deg)
        else None,
        "end_pelvis_tilt_deg": wqp._nullable_float(end_tilt, 4),
        "bilateral_support_ratio": round(bilateral_ratio, 6),
        "end_right_foot_contact_n": wqp._nullable_float(end_r_con, 4),
        "end_left_foot_contact_n": wqp._nullable_float(end_l_con, 4),
        "end_right_foot_sensor_n": wqp._nullable_float(end_r_sens, 4),
        "end_left_foot_sensor_n": wqp._nullable_float(end_l_sens, 4),
        "end_total_foot_sensor_n": (
            wqp._nullable_float(end_r_sens + end_l_sens, 4)
            if (end_r_sens is not None and end_l_sens is not None)
            else None
        ),
        "perturbation": {
            "destabilizing_push_applied": has_push,
            "push_body": "torso" if has_push else None,
            "push_force_n": [round(float(x), 4) for x in push_vec],
            "push_start_s": round(float(push_start_s), 4) if has_push else None,
            "push_duration_s": round(float(push_duration_s), 4) if has_push else None,
            "push_impulse_ns": round(float(push_impulse_ns), 4),
            "push_applied_substeps": int(push_applied_substeps),
        },
        "thresholds": thresholds,
    }
    return report, failures


def run_unwelded_pick_place_harness(
    *,
    hover_steps: int = 160,
    pre_grasp_steps: int = 140,
    pinch_close_steps: int = 160,
    lift_steps: int = 100,
    hold_steps: int = 60,
    transport_steps: int = 120,
    place_steps: int = 160,
    frame_skip: int = 5,
    grasp_dwell_substeps: int = 5,
    lift_height_m: float = 0.08,
    min_normal_force_n: float = 1e-5,
    reactive_grasp: bool = True,
    com_y_offset_m: float = DEFAULT_UNWELDED_COM_Y_OFFSET_M,
    vial_xy_offset_m: tuple[float, float] = (0.0, 0.0),
    vial_mass_scale: float = 1.0,
    vial_friction_scale: float = 1.0,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 1.8,
    push_duration_s: float = 0.0,
    perturbation_hardened: bool = False,
) -> dict[str, Any]:
    """Run unwelded dynamic tabletop vial pick-and-place under M15 + M17 balance gates."""
    requested = {
        "hover": int(hover_steps),
        "pre_grasp": int(pre_grasp_steps),
        "pinch_close": int(pinch_close_steps),
        "lift": int(lift_steps),
        "hold": int(hold_steps),
        "transport": int(transport_steps),
        "place": int(place_steps),
    }
    if any(v < 1 for v in requested.values()) or int(frame_skip) < 1:
        raise ValueError("all phase steps and frame_skip must be >= 1")
    if int(place_steps) < 4:
        raise ValueError("place_steps must be >= 4")
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    if push_vec.shape != (3,) or not np.all(np.isfinite(push_vec)):
        raise ValueError("push_force_n must be a finite 3-vector")
    if not math.isfinite(float(push_start_s)) or float(push_start_s) < 0.0:
        raise ValueError("push_start_s must be finite and >= 0")
    if not math.isfinite(float(push_duration_s)) or float(push_duration_s) < 0.0:
        raise ValueError("push_duration_s must be finite and >= 0")

    thresholds: dict[str, float | int] = {
        "grasp_dwell_substeps": int(grasp_dwell_substeps),
        "min_normal_force_n": float(min_normal_force_n),
        "min_lift_height_gain_m": float(lift_height_m) * 0.60,
        "lift_clear_height_m": float(lift_height_m) * 0.50,
        "min_grasp_retention_ratio": 0.70,
        "max_wrist_relative_slip_m": 0.035,
        "max_hold_drift_m": 0.020,
        "max_hold_speed_mps": 0.15,
        "max_hold_end_speed_mps": 0.05,
        "max_transport_end_target_error_m": 0.045,
        "max_tote_displacement_m": 0.010,
        "max_place_horizontal_error_m": 0.030,
        "max_place_base_height_error_m": 0.010,
        "min_upright_cosine": 0.95,
        "max_settling_speed_mps": 0.025,
        "settle_dwell_substeps": 10,
    }
    bal_thresholds = dict(sbq.DEFAULT_STAND_BALANCE_THRESHOLDS)

    model, data, perturbations_info = _build_unwelded_perturbed_pick_place_scene(
        vial_xy_offset_m=vial_xy_offset_m,
        vial_mass_scale=vial_mass_scale,
        vial_friction_scale=vial_friction_scale,
    )

    topology = wqp.build_coupling_topology()
    vial_body = "prop_calibration_vial"
    tote_body = "tote_calibration_tote"
    wrist_body = "lunate_l"
    initial_vial = data.body(vial_body).xpos.copy()
    initial_tote = data.body(tote_body).xpos.copy()
    targets = wqp.build_pick_place_targets(
        initial_vial,
        data.site("prop_cap_top_site").xpos,
        data.site("prop_grasp_grip_site").xpos,
        data.site("workbench_prop_zone_site").xpos,
        lift_height_m=lift_height_m,
    )

    stepper = UnweldedPickPlaceStepper(
        model,
        topology,
        initial_vial=initial_vial,
        place_object=targets["place_object"],
        q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
        lift_height_m=lift_height_m,
        phase_steps=requested,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp=reactive_grasp,
        com_y_offset_m=com_y_offset_m,
        perturbation_hardened=perturbation_hardened,
    )
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    hand_geoms = wqp.collect_hand_collision_geoms(model)
    torso_id = int(model.body("torso").id)
    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else -1
    push_end_sub = (
        push_start_sub + max(1, int(round(float(push_duration_s) / dt_s)))
        if has_push
        else -1
    )
    push_applied_substeps = 0

    phase_reports: list[dict[str, Any]] = []
    nan_free = True
    grasp_acquired = False
    skip_reason: str | None = None
    slip_reference: np.ndarray | None = None
    lift_initial_base_z_m: float | None = None
    min_com_z_m = math.inf
    max_pelvis_tilt_deg = -math.inf
    post_settle_steps = 0
    bilateral_support_steps = 0
    global_ctrl_step = 0
    actual_substeps = 0
    fbuf = np.zeros(6, dtype=np.float64)

    for phase_name in wqp.PICK_PLACE_PHASE_NAMES:
        n_steps = int(requested[phase_name])
        phase_target = {
            "hover": stepper.w_ho_ref,
            "pre_grasp": stepper.w_pr,
            "pinch_close": stepper.w_pi,
            "lift": stepper.w_li,
            "hold": stepper.w_li,
            "transport": stepper.w_tr,
            "place": stepper.w_pl,
        }[phase_name]
        spec_meta = {
            "name": phase_name,
            "steps": n_steps,
            "frame_skip": int(frame_skip),
            "target": phase_target,
            "ik": stepper.ik_by_name[phase_name],
            "q_to": stepper.q_by_phase[phase_name],
        }
        if skip_reason is not None:
            phase_reports.append(
                wqp._skipped_pick_place_phase(
                    spec_meta,
                    reason=skip_reason,
                    grasp_dwell_substeps=grasp_dwell_substeps,
                    min_normal_force_n=min_normal_force_n,
                    targets=targets,
                    initial_tote_position=initial_tote,
                    dt_s=dt_s,
                    thresholds=thresholds,
                )
            )
            continue

        trace = wqp._new_pick_place_trace()
        if phase_name == "lift":
            lift_initial_base_z_m = float(data.body(vial_body).xpos[2])
        if phase_name in ("hold", "transport", "place") and slip_reference is None:
            slip_reference = wqp.compute_wrist_local_offset(
                data.body(vial_body).xpos,
                data.body(wrist_body).xpos,
                data.body(wrist_body).xmat,
            )

        aborted = False
        actual_steps = 0
        physics_substeps = 0
        for step in range(n_steps):
            actual_steps = step + 1
            ctrl, _ = stepper.step_phase(model, data, phase_name, step, n_steps, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
            for _ in range(int(frame_skip)):
                data.xfrc_applied[:] = 0.0
                if has_push and push_start_sub <= actual_substeps < push_end_sub:
                    data.xfrc_applied[torso_id, :3] = push_vec
                    push_applied_substeps += 1
                mujoco.mj_step(model, data)
                actual_substeps += 1
                physics_substeps += 1
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                snap = wqp.collect_pick_place_contacts(model, data)
                if not snap.finite:
                    nan_free = False
                    aborted = True
                    break
                clr = wqp.compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                if clr["min_clearance_mm"] is not None:
                    trace["min_hand_clearance_mm"] = min(
                        float(trace["min_hand_clearance_mm"]),
                        float(clr["min_clearance_mm"]),
                    )
                pen_count = int(clr["penetration_count"])
                if pen_count:
                    trace["hand_penetration_substeps"] += 1
                    trace["max_hand_penetration_count"] = max(
                        int(trace["max_hand_penetration_count"]), pen_count
                    )
                trace["contacts"].append(snap)
                trace["grasp"].append(snap.pinch_sample())
                obj_pos = data.body(vial_body).xpos.copy()
                wrist_pos = data.body(wrist_body).xpos.copy()
                trace["object"].append(obj_pos)
                trace["wrist"].append(wrist_pos)
                trace["wrist_local_object"].append(
                    wqp.compute_wrist_local_offset(
                        obj_pos, wrist_pos, data.body(wrist_body).xmat
                    )
                )
                trace["upright"].append(float(data.body(vial_body).xmat[8]))
                trace["tote"].append(data.body(tote_body).xpos.copy())
            data.xfrc_applied[:] = 0.0
            if aborted:
                break

            bi = stepper.last_balance_info
            min_com_z_m = min(min_com_z_m, float(bi["com_z_m"]))
            max_pelvis_tilt_deg = max(
                max_pelvis_tilt_deg, float(bi["pelvis_tilt_deg"])
            )
            rc, lc, con_fin = sbq.compute_foot_floor_contact_forces(
                model, data, force_buf=fbuf
            )
            if not con_fin:
                nan_free = False
                aborted = True
                break
            if global_ctrl_step >= 10:
                post_settle_steps += 1
                if rc >= 20.0 and lc >= 20.0:
                    bilateral_support_steps += 1
            global_ctrl_step += 1

        metrics = wqp._build_pick_place_phase_metrics(
            phase_name,
            trace,
            grasp_dwell_substeps=grasp_dwell_substeps,
            min_normal_force_n=min_normal_force_n,
            slip_reference=slip_reference,
            lift_initial_base_z_m=lift_initial_base_z_m,
            targets=targets,
            initial_tote_position=initial_tote,
            dt_s=dt_s,
            thresholds=thresholds,
        )
        phase_reports.append(
            {
                "phase": phase_name,
                "status": "failed_nonfinite" if aborted else "completed",
                "skip_reason": None,
                "requested_steps": n_steps,
                "requested_substeps": n_steps * int(frame_skip),
                "actual_steps": int(actual_steps),
                "actual_substeps": int(physics_substeps),
                "wrist_target_m": wqp._nullable_vector(phase_target),
                "ik": wqp._pick_place_ik_report(spec_meta["ik"]),
                "contact_evidence": wqp._phase_contact_evidence(trace["contacts"]),
                "hand_table": wqp._phase_hand_table_metrics(trace),
                "metrics": metrics,
            }
        )
        if aborted:
            skip_reason = "nonfinite_state"
            continue
        if phase_name == "pinch_close":
            grasp_acquired = bool(metrics["grasp"]["acquired"])
            if grasp_acquired:
                slip_reference = wqp.compute_wrist_local_offset(
                    data.body(vial_body).xpos,
                    data.body(wrist_body).xpos,
                    data.body(wrist_body).xmat,
                )
            else:
                skip_reason = "grasp_not_acquired"

    bal_report, bal_failures = _evaluate_balance_trace(
        model=model,
        data=data,
        stand_balance=stepper.stand_balance,
        min_com_z_m=min_com_z_m,
        max_pelvis_tilt_deg=max_pelvis_tilt_deg,
        post_settle_steps=post_settle_steps,
        bilateral_support_steps=bilateral_support_steps,
        actual_substeps=actual_substeps,
        push_applied_substeps=push_applied_substeps,
        push_vec=push_vec,
        push_start_s=push_start_s,
        push_duration_s=push_duration_s,
        nan_free=nan_free,
        thresholds=bal_thresholds,
    )

    completed = bool(
        nan_free
        and skip_reason is None
        and grasp_acquired
        and len(phase_reports) == len(wqp.PICK_PLACE_PHASE_NAMES)
    )
    by_phase = {rep["phase"]: rep for rep in phase_reports}
    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not grasp_acquired:
        failure_reasons.append("grasp_not_acquired")
    if completed:
        lift_metrics = by_phase["lift"]["metrics"]
        lift_gain = lift_metrics.get("end_height_gain_mm")
        if (
            lift_gain is None
            or float(lift_gain) < float(thresholds["min_lift_height_gain_m"]) * 1000.0
        ):
            failure_reasons.append("lift_height_gain_below_threshold")
        if lift_metrics.get("end_clear_of_table") is not True:
            failure_reasons.append("lift_clear_of_table_not_achieved")
        lift_contacts = by_phase["lift"]["contact_evidence"]
        if (
            lift_contacts["vial_table_contact_substeps"]
            >= int(lift_contacts["actual_substeps"])
            and int(lift_contacts["actual_substeps"]) > 0
        ):
            failure_reasons.append("lift_table_contact_persisted")

        for pname in ("lift", "hold", "transport"):
            failure_reasons.extend(
                wqp.grasp_phase_failure_reasons(
                    pname, by_phase[pname]["metrics"], thresholds
                )
            )
        for rep in phase_reports:
            if int(rep["hand_table"]["penetration_substeps"]) > 0:
                failure_reasons.append(f"{rep['phase']}_hand_table_penetration")

        hold_metrics = by_phase["hold"]["metrics"]
        hold_drift = hold_metrics.get("max_hold_drift_mm")
        if (
            hold_drift is None
            or float(hold_drift) > float(thresholds["max_hold_drift_m"]) * 1000.0
        ):
            failure_reasons.append("hold_drift_above_threshold")
        for metric_name, threshold_name, reason in (
            ("max_object_speed_mps", "max_hold_speed_mps", "hold_speed_above_threshold"),
            ("end_object_speed_mps", "max_hold_end_speed_mps", "hold_end_speed_above_threshold"),
        ):
            val = hold_metrics.get(metric_name)
            if val is None or float(val) > float(thresholds[threshold_name]):
                failure_reasons.append(reason)

        tr_metrics = by_phase["transport"]["metrics"]
        tr_err = tr_metrics.get("end_target_error_mm")
        if (
            tr_err is None
            or float(tr_err)
            > float(thresholds["max_transport_end_target_error_m"]) * 1000.0
        ):
            failure_reasons.append("transport_end_target_error_above_threshold")
        tote_disp = tr_metrics.get("max_tote_displacement_mm")
        if (
            tote_disp is None
            or float(tote_disp) > float(thresholds["max_tote_displacement_m"]) * 1000.0
        ):
            failure_reasons.append("transport_tote_displacement_above_threshold")
        failure_reasons.extend(
            wqp.placement_failure_reasons(by_phase["place"]["metrics"], thresholds)
        )

    for bf in bal_failures:
        if bf not in failure_reasons:
            failure_reasons.append(bf)
    if not completed and not failure_reasons:
        failure_reasons.append("sequence_incomplete")

    passed = bool(
        completed and nan_free and grasp_acquired and bal_report["passed"] and not failure_reasons
    )
    place_m = by_phase["place"]["metrics"]
    lift_m = by_phase["lift"]["metrics"]
    return {
        "schema": UNWELDED_PICK_PLACE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 unwelded floating-base 416-muscle "
            "tabletop vial pick-and-place under pelvis_weld_stand=False and dynamic_props=True. "
            "Not physical qualification, operational authorization, or manufacturing release."
        ),
        "completed": bool(completed),
        "passed": bool(passed),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "actual_substeps": int(actual_substeps),
        "physics_timestep_s": wqp._nullable_float(dt_s, 9),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "dynamic_props": True,
            "attachment_or_object_qpos_rewrite_used": False,
            "total_mass_kg": wqp._nullable_float(float(np.sum(model.body_mass)), 4),
            "actuator_count": int(model.nu),
        },
        "controller": {
            "type": "UnweldedPickPlaceStepper",
            "com_y_offset_m": float(com_y_offset_m),
            "perturbation_hardened": bool(perturbation_hardened),
            "leg_muscle_count": int(len(stepper._leg_musc)),
            "upper_proximal_muscle_count": int(len(stepper.prox_musc)),
            "zero_moving_object_oracle": True,
        },
        "perturbation_config": perturbations_info,
        "manipulation_thresholds": thresholds,
        "summary": {
            "grasp_acquired": bool(grasp_acquired),
            "lift_end_height_gain_mm": lift_m.get("end_height_gain_mm"),
            "place_horizontal_error_mm": place_m.get("final_horizontal_error_mm"),
            "place_base_height_error_mm": place_m.get("final_base_height_error_mm"),
            "place_upright_cosine": place_m.get("upright_cosine"),
            "place_table_supported": place_m.get("table_supported"),
            "place_hand_released": place_m.get("hand_released"),
            "place_settled_dwell_substeps": place_m.get("settled_dwell_substeps"),
            "total_hand_table_penetration_substeps": sum(
                int(rep["hand_table"]["penetration_substeps"]) for rep in phase_reports
            ),
        },
        "balance": bal_report,
        "phases": phase_reports,
    }


def run_unwelded_vial_to_tote_harness(
    *,
    hover_steps: int = 160,
    pre_grasp_steps: int = 140,
    pinch_close_steps: int = 160,
    lift_steps: int = 160,
    hold_steps: int = 60,
    transport_steps: int = 220,
    place_steps: int = 220,
    frame_skip: int = 5,
    grasp_dwell_substeps: int = 5,
    lift_height_m: float = wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M,
    min_normal_force_n: float = 1e-5,
    reactive_grasp: bool = True,
    com_y_offset_m: float = DEFAULT_UNWELDED_COM_Y_OFFSET_M,
    vial_xy_offset_m: tuple[float, float] = (0.0, 0.0),
    vial_mass_scale: float = 1.0,
    vial_friction_scale: float = 1.0,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 1.8,
    push_duration_s: float = 0.0,
    perturbation_hardened: bool = False,
) -> dict[str, Any]:
    """Run unwelded dynamic vial-into-tote insertion under M16 cavity + M17 balance gates."""
    requested = {
        "hover": int(hover_steps),
        "pre_grasp": int(pre_grasp_steps),
        "pinch_close": int(pinch_close_steps),
        "lift": int(lift_steps),
        "hold": int(hold_steps),
        "transport": int(transport_steps),
        "place": int(place_steps),
    }
    if any(v < 1 for v in requested.values()) or int(frame_skip) < 1:
        raise ValueError("all phase steps and frame_skip must be >= 1")
    if int(place_steps) < 4:
        raise ValueError("place_steps must be >= 4")
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    if push_vec.shape != (3,) or not np.all(np.isfinite(push_vec)):
        raise ValueError("push_force_n must be a finite 3-vector")
    if not math.isfinite(float(push_start_s)) or float(push_start_s) < 0.0:
        raise ValueError("push_start_s must be finite and >= 0")
    if not math.isfinite(float(push_duration_s)) or float(push_duration_s) < 0.0:
        raise ValueError("push_duration_s must be finite and >= 0")

    model, data, perturbations_info = _build_unwelded_perturbed_pick_place_scene(
        vial_xy_offset_m=vial_xy_offset_m,
        vial_mass_scale=vial_mass_scale,
        vial_friction_scale=vial_friction_scale,
    )

    topology = wqp.build_coupling_topology()
    tote_geometry = wqp.inspect_tote_cavity_geometry(model, data)
    rim_top_z_m = float(tote_geometry["rim_top_z_m"])
    tote_floor_z_m = float(tote_geometry["interior_floor_z_m"])

    thresholds: dict[str, float | int] = {
        "grasp_dwell_substeps": int(grasp_dwell_substeps),
        "min_normal_force_n": float(min_normal_force_n),
        "tote_rim_top_z_m": rim_top_z_m,
        "tote_interior_floor_z_m": tote_floor_z_m,
        "min_lift_rim_clearance_m": 0.015,
        "min_transport_rim_clearance_m": 0.005,
        "min_grasp_retention_ratio": 0.70,
        "max_wrist_relative_slip_m": 0.035,
        "max_hold_drift_m": 0.020,
        "max_hold_speed_mps": 0.15,
        "max_hold_end_speed_mps": 0.05,
        "max_transport_end_xy_error_m": 0.050,
        "max_tote_displacement_m": 0.010,
        "min_tote_upright_cosine": 0.98,
        "max_place_base_height_error_m": 0.010,
        "min_upright_cosine": 0.95,
        "max_settling_speed_mps": 0.025,
        "settle_dwell_substeps": 10,
        "cavity_wall_margin_m": 0.025,
    }
    bal_thresholds = dict(sbq.DEFAULT_STAND_BALANCE_THRESHOLDS)

    vial_body = "prop_calibration_vial"
    tote_body = "tote_calibration_tote"
    wrist_body = "lunate_l"
    tote_id = int(model.body(tote_body).id)
    initial_vial = data.body(vial_body).xpos.copy()
    initial_tote = data.body(tote_body).xpos.copy()
    tote_center = np.asarray(tote_geometry["interior_center_world_m"], dtype=np.float64)
    place_object = np.array(
        [tote_center[0], tote_center[1], tote_floor_z_m], dtype=np.float64
    )
    transport_object = np.array(
        [tote_center[0], tote_center[1], initial_vial[2] + float(lift_height_m)],
        dtype=np.float64,
    )

    stepper = UnweldedPickPlaceStepper.for_vial_to_tote(
        model,
        topology,
        data,
        initial_vial=initial_vial,
        place_object=place_object,
        q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
        lift_height_m=lift_height_m,
        phase_steps=requested,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp=reactive_grasp,
        com_y_offset_m=com_y_offset_m,
        perturbation_hardened=perturbation_hardened,
    )
    targets: dict[str, np.ndarray] = {
        "hover_wrist": stepper.w_ho_ref.copy(),
        "pre_grasp_wrist": stepper.w_pr.copy(),
        "pinch_wrist": stepper.w_pi.copy(),
        "pinch_thumb": stepper.pinch_thumb_target.copy(),
        "pinch_index": stepper.pinch_index_target.copy(),
        "lift_wrist": stepper.w_li.copy(),
        "hold_wrist": stepper.w_li.copy(),
        "transport_wrist": stepper.w_tr.copy(),
        "place_wrist": stepper.w_pl.copy(),
        "lift_object": initial_vial + np.array([0.0, 0.0, float(lift_height_m)]),
        "transport_object": transport_object,
        "place_object": place_object,
    }
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    hand_geoms = wqp.collect_hand_collision_geoms(model)
    torso_id = int(model.body("torso").id)
    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else -1
    push_end_sub = (
        push_start_sub + max(1, int(round(float(push_duration_s) / dt_s)))
        if has_push
        else -1
    )
    push_applied_substeps = 0
    arm_hand_ids = {
        int(model.body(bname).id)
        for bname in (
            wqp.HAND_COLLISION_BODIES_L
            + wqp.HAND_COLLISION_BODIES_R
            + ("ulna_l", "radius_l", "ulna_r", "radius_r")
        )
    }

    phase_reports: list[dict[str, Any]] = []
    nan_free = True
    grasp_acquired = False
    skip_reason: str | None = None
    slip_reference: np.ndarray | None = None
    lift_initial_base_z_m: float | None = None
    min_com_z_m = math.inf
    max_pelvis_tilt_deg = -math.inf
    post_settle_steps = 0
    bilateral_support_steps = 0
    global_ctrl_step = 0
    actual_substeps = 0
    hand_tote_pen_substeps = 0
    min_hand_tote_pen_clearance_m = math.inf
    max_tote_disp_all_mm = 0.0
    min_tote_upright_all = 1.0
    fbuf = np.zeros(6, dtype=np.float64)

    for phase_name in wqp.PICK_PLACE_PHASE_NAMES:
        n_steps = int(requested[phase_name])
        phase_target = stepper.wrist_target_by_phase[phase_name]
        spec_meta = {
            "name": phase_name,
            "steps": n_steps,
            "frame_skip": int(frame_skip),
            "target": phase_target,
            "ik": stepper.ik_by_name[phase_name],
            "q_to": stepper.q_by_phase[phase_name],
        }
        if skip_reason is not None:
            skipped = wqp._skipped_pick_place_phase(
                spec_meta,
                reason=skip_reason,
                grasp_dwell_substeps=grasp_dwell_substeps,
                min_normal_force_n=min_normal_force_n,
                targets=targets,
                initial_tote_position=initial_tote,
                dt_s=dt_s,
                thresholds={
                    **thresholds,
                    "lift_clear_height_m": rim_top_z_m - compose_anthro_scene.WORKBENCH_SURFACE_Z,
                },
            )
            skipped["hand_tote"] = {
                "penetration_substeps": 0,
                "max_penetration_count": 0,
            }
            phase_reports.append(skipped)
            continue

        trace = wqp._new_pick_place_trace()
        if phase_name == "lift":
            lift_initial_base_z_m = float(data.body(vial_body).xpos[2])
        if phase_name in ("hold", "transport", "place") and slip_reference is None:
            slip_reference = wqp.compute_wrist_local_offset(
                data.body(vial_body).xpos,
                data.body(wrist_body).xpos,
                data.body(wrist_body).xmat,
            )

        aborted = False
        actual_steps = 0
        physics_substeps = 0
        p_hand_tote_pens = 0
        p_hand_tote_max_pen = 0
        for step in range(n_steps):
            actual_steps = step + 1
            ctrl, _ = stepper.step_phase(model, data, phase_name, step, n_steps, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
            for _ in range(int(frame_skip)):
                data.xfrc_applied[:] = 0.0
                if has_push and push_start_sub <= actual_substeps < push_end_sub:
                    data.xfrc_applied[torso_id, :3] = push_vec
                    push_applied_substeps += 1
                mujoco.mj_step(model, data)
                actual_substeps += 1
                physics_substeps += 1
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                snap = wqp.collect_pick_place_contacts(model, data)
                if not snap.finite:
                    nan_free = False
                    aborted = True
                    break
                clr = wqp.compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                if clr["min_clearance_mm"] is not None:
                    trace["min_hand_clearance_mm"] = min(
                        float(trace["min_hand_clearance_mm"]),
                        float(clr["min_clearance_mm"]),
                    )
                pen_count = int(clr["penetration_count"])
                if pen_count:
                    trace["hand_penetration_substeps"] += 1
                    trace["max_hand_penetration_count"] = max(
                        int(trace["max_hand_penetration_count"]), pen_count
                    )
                tpen = wqp.compute_hand_tote_penetrations(
                    model, data, body_ids=arm_hand_ids, tote_body_id=tote_id
                )
                if tpen["min_dist_mm"] is not None:
                    min_hand_tote_pen_clearance_m = min(
                        min_hand_tote_pen_clearance_m, float(tpen["min_dist_mm"]) / 1000.0
                    )
                tpen_cnt = int(tpen["penetration_count"])
                if tpen_cnt > 0:
                    p_hand_tote_pens += 1
                    p_hand_tote_max_pen = max(p_hand_tote_max_pen, tpen_cnt)
                    hand_tote_pen_substeps += 1

                trace["contacts"].append(snap)
                trace["grasp"].append(snap.pinch_sample())
                obj_pos = data.body(vial_body).xpos.copy()
                wrist_pos = data.body(wrist_body).xpos.copy()
                tote_pos = data.body(tote_body).xpos.copy()
                trace["object"].append(obj_pos)
                trace["wrist"].append(wrist_pos)
                trace["wrist_local_object"].append(
                    wqp.compute_wrist_local_offset(
                        obj_pos, wrist_pos, data.body(wrist_body).xmat
                    )
                )
                trace["upright"].append(float(data.body(vial_body).xmat[8]))
                trace["tote"].append(tote_pos)
                max_tote_disp_all_mm = max(
                    max_tote_disp_all_mm,
                    float(wqp._det_norm(tote_pos - initial_tote)) * 1000.0,
                )
                min_tote_upright_all = min(
                    min_tote_upright_all, float(data.body(tote_body).xmat[8])
                )
            data.xfrc_applied[:] = 0.0
            if aborted:
                break

            bi = stepper.last_balance_info
            min_com_z_m = min(min_com_z_m, float(bi["com_z_m"]))
            max_pelvis_tilt_deg = max(
                max_pelvis_tilt_deg, float(bi["pelvis_tilt_deg"])
            )
            rc, lc, con_fin = sbq.compute_foot_floor_contact_forces(
                model, data, force_buf=fbuf
            )
            if not con_fin:
                nan_free = False
                aborted = True
                break
            if global_ctrl_step >= 10:
                post_settle_steps += 1
                if rc >= 20.0 and lc >= 20.0:
                    bilateral_support_steps += 1
            global_ctrl_step += 1

        metrics = wqp._build_pick_place_phase_metrics(
            phase_name,
            trace,
            grasp_dwell_substeps=grasp_dwell_substeps,
            min_normal_force_n=min_normal_force_n,
            slip_reference=slip_reference,
            lift_initial_base_z_m=lift_initial_base_z_m,
            targets=targets,
            initial_tote_position=initial_tote,
            dt_s=dt_s,
            thresholds={
                **thresholds,
                "lift_clear_height_m": rim_top_z_m - compose_anthro_scene.WORKBENCH_SURFACE_Z,
            },
        )
        if trace["object"]:
            obj_arr = np.asarray(trace["object"], dtype=np.float64)
            metrics["min_rim_clearance_mm"] = wqp._nullable_float(
                (float(np.min(obj_arr[:, 2])) - rim_top_z_m) * 1000.0, 4
            )
            metrics["end_rim_clearance_mm"] = wqp._nullable_float(
                (float(obj_arr[-1, 2]) - rim_top_z_m) * 1000.0, 4
            )
        else:
            metrics["min_rim_clearance_mm"] = None
            metrics["end_rim_clearance_mm"] = None

        if phase_name == "transport" and trace["object"]:
            metrics["end_cavity"] = wqp.evaluate_vial_in_tote_cavity(
                data.body(vial_body).xpos,
                data.body(tote_body).xpos,
                data.body(tote_body).xmat,
                tote_geometry,
                wall_margin_m=float(thresholds["cavity_wall_margin_m"]),
            )
        elif phase_name == "place" and trace["object"]:
            tote_support: list[bool] = []
            released: list[bool] = []
            for snapshot in trace["contacts"]:
                s_force, s_fin = wqp._positive_normal_force(snapshot.vial_tote)
                tote_support.append(bool(s_fin and s_force >= min_normal_force_n))
                released.append(
                    not (
                        snapshot.thumb
                        or snapshot.index
                        or snapshot.other_left_hand
                        or snapshot.right_hand
                    )
                )
            tote_place = wqp.compute_placement_metrics(
                trace["object"],
                trace["upright"],
                tote_support,
                released,
                place_target=place_object,
                dt_s=dt_s,
                max_settling_speed_mps=float(thresholds["max_settling_speed_mps"]),
                required_settle_dwell_substeps=int(thresholds["settle_dwell_substeps"]),
            )
            cavity_eval = wqp.evaluate_vial_in_tote_cavity(
                data.body(vial_body).xpos,
                data.body(tote_body).xpos,
                data.body(tote_body).xmat,
                tote_geometry,
                wall_margin_m=float(thresholds["cavity_wall_margin_m"]),
            )
            orig_table_supported = bool(metrics.get("table_supported", False))
            metrics.update(tote_place)
            metrics["tote_supported"] = tote_place["table_supported"]
            metrics["table_supported"] = orig_table_supported
            metrics["cavity"] = cavity_eval
            metrics["inside_tote_cavity"] = bool(cavity_eval["inside_cavity"])

        phase_reports.append(
            {
                "phase": phase_name,
                "status": "failed_nonfinite" if aborted else "completed",
                "skip_reason": None,
                "requested_steps": n_steps,
                "requested_substeps": n_steps * int(frame_skip),
                "actual_steps": int(actual_steps),
                "actual_substeps": int(physics_substeps),
                "wrist_target_m": wqp._nullable_vector(phase_target),
                "ik": wqp._pick_place_ik_report(spec_meta["ik"]),
                "contact_evidence": wqp._phase_contact_evidence(trace["contacts"]),
                "hand_table": wqp._phase_hand_table_metrics(trace),
                "hand_tote": {
                    "penetration_substeps": int(p_hand_tote_pens),
                    "max_penetration_count": int(p_hand_tote_max_pen),
                },
                "metrics": metrics,
            }
        )
        if aborted:
            skip_reason = "nonfinite_state"
            continue
        if phase_name == "pinch_close":
            grasp_acquired = bool(metrics["grasp"]["acquired"])
            if grasp_acquired:
                slip_reference = wqp.compute_wrist_local_offset(
                    data.body(vial_body).xpos,
                    data.body(wrist_body).xpos,
                    data.body(wrist_body).xmat,
                )
            else:
                skip_reason = "grasp_not_acquired"

    bal_report, bal_failures = _evaluate_balance_trace(
        model=model,
        data=data,
        stand_balance=stepper.stand_balance,
        min_com_z_m=min_com_z_m,
        max_pelvis_tilt_deg=max_pelvis_tilt_deg,
        post_settle_steps=post_settle_steps,
        bilateral_support_steps=bilateral_support_steps,
        actual_substeps=actual_substeps,
        push_applied_substeps=push_applied_substeps,
        push_vec=push_vec,
        push_start_s=push_start_s,
        push_duration_s=push_duration_s,
        nan_free=nan_free,
        thresholds=bal_thresholds,
    )

    completed = bool(
        nan_free
        and skip_reason is None
        and grasp_acquired
        and len(phase_reports) == len(wqp.PICK_PLACE_PHASE_NAMES)
    )
    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not grasp_acquired:
        failure_reasons.append("grasp_not_acquired")

    by_phase = {rep["phase"]: rep for rep in phase_reports}
    if completed:
        lift_metrics = by_phase["lift"]["metrics"]
        lift_rim_clr = lift_metrics.get("end_rim_clearance_mm")
        if (
            lift_rim_clr is None
            or float(lift_rim_clr)
            < float(thresholds["min_lift_rim_clearance_m"]) * 1000.0
        ):
            failure_reasons.append("lift_rim_clearance_below_threshold")
        lift_contacts = by_phase["lift"]["contact_evidence"]
        if (
            lift_contacts["vial_table_contact_substeps"]
            >= int(lift_contacts["actual_substeps"])
            and int(lift_contacts["actual_substeps"]) > 0
        ):
            failure_reasons.append("lift_table_contact_persisted")

        for pname in ("lift", "hold", "transport"):
            failure_reasons.extend(
                wqp.grasp_phase_failure_reasons(
                    pname, by_phase[pname]["metrics"], thresholds
                )
            )
        for rep in phase_reports:
            if int(rep["hand_table"]["penetration_substeps"]) > 0:
                failure_reasons.append(f"{rep['phase']}_hand_table_penetration")
            if int(rep["hand_tote"]["penetration_substeps"]) > 0:
                failure_reasons.append(f"{rep['phase']}_hand_tote_penetration")

        hold_m = by_phase["hold"]["metrics"]
        hold_drift = hold_m.get("max_hold_drift_mm")
        if (
            hold_drift is None
            or float(hold_drift) > float(thresholds["max_hold_drift_m"]) * 1000.0
        ):
            failure_reasons.append("hold_drift_above_threshold")
        for mname, tname, reason in (
            ("max_object_speed_mps", "max_hold_speed_mps", "hold_speed_above_threshold"),
            ("end_object_speed_mps", "max_hold_end_speed_mps", "hold_end_speed_above_threshold"),
        ):
            val = hold_m.get(mname)
            if val is None or float(val) > float(thresholds[tname]):
                failure_reasons.append(reason)

        tr_m = by_phase["transport"]["metrics"]
        tr_rim_clr = tr_m.get("min_rim_clearance_mm")
        if (
            tr_rim_clr is None
            or float(tr_rim_clr)
            < float(thresholds["min_transport_rim_clearance_m"]) * 1000.0
        ):
            failure_reasons.append("transport_rim_clearance_below_threshold")
        tr_xy_err = tr_m.get("end_xy_target_error_mm")
        if (
            tr_xy_err is None
            or float(tr_xy_err)
            > float(thresholds["max_transport_end_xy_error_m"]) * 1000.0
        ):
            failure_reasons.append("transport_end_xy_error_above_threshold")
        tr_cav = tr_m.get("end_cavity") or {}
        if tr_cav.get("inside_xy") is not True:
            failure_reasons.append("transport_end_outside_tote_cavity_xy")

        if max_tote_disp_all_mm > float(thresholds["max_tote_displacement_m"]) * 1000.0:
            failure_reasons.append("tote_displacement_above_threshold")
        if min_tote_upright_all < float(thresholds["min_tote_upright_cosine"]):
            failure_reasons.append("tote_upright_cosine_below_threshold")

        pl_m = by_phase["place"]["metrics"]
        if pl_m.get("inside_tote_cavity") is not True:
            failure_reasons.append("place_outside_tote_cavity")
        pl_z_err = pl_m.get("final_base_height_error_mm")
        if (
            pl_z_err is None
            or float(pl_z_err)
            > float(thresholds["max_place_base_height_error_m"]) * 1000.0
        ):
            failure_reasons.append("place_base_height_error_above_threshold")
        pl_up = pl_m.get("upright_cosine")
        if pl_up is None or float(pl_up) < float(thresholds["min_upright_cosine"]):
            failure_reasons.append("place_upright_cosine_below_threshold")
        if pl_m.get("tote_supported") is not True:
            failure_reasons.append("place_tote_support_not_confirmed")
        if pl_m.get("hand_released") is not True:
            failure_reasons.append("place_hand_release_not_confirmed")
        pl_spd = pl_m.get("end_settling_speed_mps")
        if pl_spd is None or float(pl_spd) > float(thresholds["max_settling_speed_mps"]):
            failure_reasons.append("place_settling_speed_above_threshold")
        if int(pl_m.get("settled_dwell_substeps") or 0) < int(
            thresholds["settle_dwell_substeps"]
        ):
            failure_reasons.append("place_settle_dwell_below_threshold")

    for bf in bal_failures:
        if bf not in failure_reasons:
            failure_reasons.append(bf)
    if not completed and not failure_reasons:
        failure_reasons.append("sequence_incomplete")

    passed = bool(
        completed and nan_free and grasp_acquired and bal_report["passed"] and not failure_reasons
    )
    pl_m = by_phase["place"]["metrics"]
    return {
        "schema": UNWELDED_VIAL_TO_TOTE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 unwelded floating-base 416-muscle "
            "vial-into-tote insertion under pelvis_weld_stand=False and dynamic_props=True. "
            "Not physical qualification, operational authorization, or manufacturing release."
        ),
        "completed": bool(completed),
        "passed": bool(passed),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "actual_substeps": int(actual_substeps),
        "physics_timestep_s": wqp._nullable_float(dt_s, 9),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "dynamic_props": True,
            "attachment_or_object_qpos_rewrite_used": False,
            "total_mass_kg": wqp._nullable_float(float(np.sum(model.body_mass)), 4),
            "actuator_count": int(model.nu),
        },
        "controller": {
            "type": "UnweldedPickPlaceStepper.for_vial_to_tote",
            "com_y_offset_m": float(com_y_offset_m),
            "perturbation_hardened": bool(perturbation_hardened),
            "leg_muscle_count": int(len(stepper._leg_musc)),
            "upper_proximal_muscle_count": int(len(stepper.prox_musc)),
            "zero_moving_object_oracle": True,
        },
        "perturbation_config": perturbations_info,
        "tote_cavity": tote_geometry,
        "manipulation_thresholds": thresholds,
        "summary": {
            "grasp_acquired": bool(grasp_acquired),
            "lift_end_rim_clearance_mm": by_phase["lift"]["metrics"].get("end_rim_clearance_mm"),
            "transport_min_rim_clearance_mm": by_phase["transport"]["metrics"].get("min_rim_clearance_mm"),
            "place_cavity": pl_m.get("cavity"),
            "place_base_height_error_mm": pl_m.get("final_base_height_error_mm"),
            "place_upright_cosine": pl_m.get("upright_cosine"),
            "place_tote_supported": pl_m.get("tote_supported"),
            "place_hand_released": pl_m.get("hand_released"),
            "place_settled_dwell_substeps": pl_m.get("settled_dwell_substeps"),
            "total_hand_table_penetration_substeps": sum(
                int(rep["hand_table"]["penetration_substeps"]) for rep in phase_reports
            ),
            "total_hand_tote_penetration_substeps": int(hand_tote_pen_substeps),
            "min_hand_tote_clearance_m": (
                wqp._nullable_float(min_hand_tote_pen_clearance_m, 6)
                if math.isfinite(min_hand_tote_pen_clearance_m)
                else None
            ),
        },
        "balance": bal_report,
        "phases": phase_reports,
    }


def run_unwelded_bimanual_tote_harness(
    *,
    phase_steps: dict[str, int] | None = None,
    frame_skip: int = 5,
    lift_height_m: float = UnweldedBimanualToteStepper.DEFAULT_UNWELDED_LIFT_HEIGHT_M,
    lateral_shift_m: float = 0.0,
    grasp_dwell_substeps: int = 5,
    min_normal_force_n: float = 0.5,
    com_y_offset_m: float = DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M,
) -> dict[str, Any]:
    """Run stretch-goal unwelded bimanual calibration_tote lift under full M17 + balance gates."""
    requested = dict(bq.DEFAULT_BIMANUAL_PHASE_STEPS)
    if phase_steps is not None:
        for k, v in phase_steps.items():
            if k not in requested:
                raise ValueError(f"Unknown bimanual phase {k!r}")
            requested[k] = int(v)
    if any(v < 1 for v in requested.values()) or int(frame_skip) < 1:
        raise ValueError("all phase steps and frame_skip must be >= 1")

    shift_requested_mm = abs(float(lateral_shift_m)) * 1000.0
    thresholds: dict[str, float | int] = {
        "grasp_dwell_substeps": int(grasp_dwell_substeps),
        "min_normal_force_n": float(min_normal_force_n),
        "min_lift_end_clearance_mm": 15.0,
        "min_lift_peak_clearance_mm": 20.0,
        "min_hold_clearance_mm": 10.0,
        "min_base_corner_clearance_mm": 1.0,
        "min_bilateral_retention_ratio": 0.85,
        "min_airborne_ratio": 0.95,
        "min_transport_upright_cosine": 0.94,
        "min_lateral_shift_mm": (
            max(15.0, shift_requested_mm * 0.65) if shift_requested_mm >= 0.1 else 0.0
        ),
        "max_settle_base_height_error_mm": 5.0,
        "min_settle_upright_cosine": 0.98,
        "max_settling_speed_mps": 0.025,
        "settle_dwell_substeps": 10,
    }
    bal_thresholds = dict(sbq.DEFAULT_STAND_BALANCE_THRESHOLDS)

    spec = bq.build_perturbed_tote_spec(
        dx_m=0.0, dy_m=0.0, tote_mass_scale=1.0, lod="lod1", covering="none", pelvis_weld_stand=False
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    _verify_unwelded_scene(model)

    topology = wqp.build_coupling_topology()
    tote_body = "tote_calibration_tote"
    tote_id = int(model.body(tote_body).id)
    tote_base_gid = int(
        mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "tote_tote_base_col")
    )
    table_id = int(model.body("workbench_workbench_table").id)
    tote_init_pos = data.body(tote_id).xpos.copy()
    left_handle_init = data.site("tote_left_handle_site").xpos.copy()
    right_handle_init = data.site("tote_right_handle_site").xpos.copy()

    stepper = UnweldedBimanualToteStepper(
        model,
        topology,
        left_handle_pos=left_handle_init,
        right_handle_pos=right_handle_init,
        q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
        lift_height_m=lift_height_m,
        lateral_shift_m=lateral_shift_m,
        phase_steps=requested,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        com_y_offset_m=com_y_offset_m,
    )
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    hand_geoms = wqp.collect_hand_collision_geoms(model)
    r_hand_ids = {int(model.body(b).id) for b in wqp.HAND_COLLISION_BODIES_R}
    l_hand_ids = {int(model.body(b).id) for b in wqp.HAND_COLLISION_BODIES_L}
    fbuf = np.zeros(6, dtype=np.float64)

    phase_reports: list[dict[str, Any]] = []
    nan_free = True
    grasp_acquired = False
    skip_reason: str | None = None
    peak_right_hand_tote_n = 0.0
    peak_left_hand_tote_n = 0.0
    min_com_z_m = math.inf
    max_pelvis_tilt_deg = -math.inf
    post_settle_steps = 0
    bilateral_support_steps = 0
    global_ctrl_step = 0
    actual_substeps = 0

    for phase_name in bq.BIMANUAL_TOTE_PHASE_NAMES:
        n_steps = int(requested[phase_name])
        if skip_reason is not None:
            phase_reports.append(
                {
                    "phase": phase_name,
                    "status": "skipped",
                    "skip_reason": skip_reason,
                    "requested_steps": n_steps,
                    "requested_substeps": n_steps * int(frame_skip),
                    "actual_steps": 0,
                    "actual_substeps": 0,
                    "hand_table_penetration_substeps": 0,
                    "metrics": {},
                }
            )
            continue

        contacts_trace: list[bq.BimanualToteContactSnapshot] = []
        tote_positions: list[np.ndarray] = []
        base_corner_clearances_mm: list[float] = []
        uprights: list[float] = []
        hand_table_pens = 0
        actual_steps = 0
        aborted = False

        for step in range(n_steps):
            actual_steps = step + 1
            ctrl, _ = stepper.step_phase(model, data, phase_name, step, n_steps, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
            for _ in range(int(frame_skip)):
                mujoco.mj_step(model, data)
                actual_substeps += 1
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                snap = bq.collect_bimanual_tote_contacts(
                    model,
                    data,
                    right_hand_ids=r_hand_ids,
                    left_hand_ids=l_hand_ids,
                    tote_body_id=tote_id,
                    table_body_id=table_id,
                    force_buf=fbuf,
                )
                if not snap.finite:
                    nan_free = False
                    aborted = True
                    break
                peak_right_hand_tote_n = max(
                    peak_right_hand_tote_n, float(snap.right_hand_tote_force_n)
                )
                peak_left_hand_tote_n = max(
                    peak_left_hand_tote_n, float(snap.left_hand_tote_force_n)
                )
                clr = wqp.compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                if int(clr["penetration_count"]) > 0:
                    hand_table_pens += 1
                contacts_trace.append(snap)
                tote_positions.append(data.body(tote_id).xpos.copy())
                c_clr = bq.compute_tote_base_corner_clearance_mm(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    base_geom_id=tote_base_gid,
                )
                if c_clr is not None:
                    base_corner_clearances_mm.append(float(c_clr))
                uprights.append(float(data.body(tote_id).xmat[8]))
            if aborted:
                break

            bi = stepper.last_balance_info
            min_com_z_m = min(min_com_z_m, float(bi["com_z_m"]))
            max_pelvis_tilt_deg = max(
                max_pelvis_tilt_deg, float(bi["pelvis_tilt_deg"])
            )
            rc, lc, con_fin = sbq.compute_foot_floor_contact_forces(
                model, data, force_buf=fbuf
            )
            if not con_fin:
                nan_free = False
                aborted = True
                break
            if global_ctrl_step >= 10:
                post_settle_steps += 1
                if rc >= 20.0 and lc >= 20.0:
                    bilateral_support_steps += 1
            global_ctrl_step += 1

        dwell_info = bq.evaluate_bilateral_grasp_dwell(
            contacts_trace,
            required_dwell_substeps=grasp_dwell_substeps,
            min_normal_force_n=min_normal_force_n,
        )
        n_sub = len(contacts_trace)
        retention_ratio = (
            round(float(dwell_info["qualified_substeps"]) / float(n_sub), 6)
            if n_sub
            else None
        )
        airborne_substeps = sum(
            1 for s in contacts_trace if float(s.tote_table_force_n) < 1e-4
        )
        airborne_ratio = (
            round(float(airborne_substeps) / float(n_sub), 6) if n_sub else None
        )
        end_snap = contacts_trace[-1] if contacts_trace else None
        end_bilateral_retained = (
            bool(
                end_snap.finite
                and float(end_snap.right_hand_tote_force_n) >= min_normal_force_n
                and float(end_snap.left_hand_tote_force_n) >= min_normal_force_n
            )
            if end_snap is not None
            else False
        )
        end_table_supported = (
            bool(end_snap.finite and float(end_snap.tote_table_force_n) >= 1.0)
            if end_snap is not None
            else False
        )
        end_both_released = (
            bool(
                end_snap.finite
                and float(end_snap.right_hand_tote_force_n) < 1e-4
                and float(end_snap.left_hand_tote_force_n) < 1e-4
            )
            if end_snap is not None
            else False
        )
        pos_arr = (
            np.asarray(tote_positions, dtype=np.float64) if tote_positions else None
        )
        dz_mm = (
            (pos_arr[:, 2] - float(tote_init_pos[2])) * 1000.0
            if pos_arr is not None
            else None
        )
        end_shift_x_mm = (
            float(pos_arr[-1, 0] - tote_init_pos[0]) * 1000.0
            if pos_arr is not None
            else None
        )
        end_z_err_mm = (
            abs(float(pos_arr[-1, 2] - tote_init_pos[2])) * 1000.0
            if pos_arr is not None
            else None
        )
        metrics: dict[str, Any] = {
            "bilateral_grasp": dwell_info,
            "bilateral_retention_ratio": retention_ratio,
            "end_bilateral_retained": end_bilateral_retained,
            "airborne_ratio": airborne_ratio,
            "end_tote_table_supported": end_table_supported,
            "end_both_hands_released": end_both_released,
            "min_lift_clearance_mm": (
                wqp._nullable_float(float(np.min(dz_mm)), 4) if dz_mm is not None else None
            ),
            "max_lift_clearance_mm": (
                wqp._nullable_float(float(np.max(dz_mm)), 4) if dz_mm is not None else None
            ),
            "end_lift_clearance_mm": (
                wqp._nullable_float(float(dz_mm[-1]), 4) if dz_mm is not None else None
            ),
            "min_base_corner_clearance_mm": (
                wqp._nullable_float(min(base_corner_clearances_mm), 4)
                if base_corner_clearances_mm
                else None
            ),
            "end_lateral_shift_x_mm": (
                wqp._nullable_float(end_shift_x_mm, 4)
                if end_shift_x_mm is not None
                else None
            ),
            "end_base_height_error_mm": (
                wqp._nullable_float(end_z_err_mm, 4) if end_z_err_mm is not None else None
            ),
            "min_upright_cosine": (
                wqp._nullable_float(min(uprights), 6) if uprights else None
            ),
            "end_upright_cosine": (
                wqp._nullable_float(uprights[-1], 6) if uprights else None
            ),
        }
        if phase_name == "settle" and pos_arr is not None:
            speeds = wqp._speed_rows(pos_arr, dt_s)
            assert speeds is not None
            settle_dwell = 0
            for idx in range(n_sub - 1, -1, -1):
                s_i = contacts_trace[idx]
                if not (
                    s_i.finite
                    and float(s_i.tote_table_force_n) >= 1.0
                    and float(s_i.right_hand_tote_force_n) < 1e-4
                    and float(s_i.left_hand_tote_force_n) < 1e-4
                    and math.isfinite(float(speeds[idx]))
                    and float(speeds[idx]) <= float(thresholds["max_settling_speed_mps"])
                ):
                    break
                settle_dwell += 1
            metrics["end_settling_speed_mps"] = wqp._nullable_float(float(speeds[-1]), 6)
            metrics["settled_dwell_substeps"] = int(settle_dwell)

        phase_reports.append(
            {
                "phase": phase_name,
                "status": "failed_nonfinite" if aborted else "completed",
                "skip_reason": None,
                "requested_steps": n_steps,
                "requested_substeps": n_steps * int(frame_skip),
                "actual_steps": int(actual_steps),
                "actual_substeps": int(len(contacts_trace)),
                "hand_table_penetration_substeps": int(hand_table_pens),
                "metrics": metrics,
            }
        )
        if aborted:
            skip_reason = "nonfinite_state"
            continue
        if phase_name == "grasp_close":
            grasp_acquired = bool(dwell_info["acquired"])
            if not grasp_acquired:
                skip_reason = "bilateral_grasp_not_acquired"

    bal_report, bal_failures = _evaluate_balance_trace(
        model=model,
        data=data,
        stand_balance=stepper.stand_balance,
        min_com_z_m=min_com_z_m,
        max_pelvis_tilt_deg=max_pelvis_tilt_deg,
        post_settle_steps=post_settle_steps,
        bilateral_support_steps=bilateral_support_steps,
        actual_substeps=actual_substeps,
        push_applied_substeps=0,
        push_vec=np.zeros(3, dtype=np.float64),
        push_start_s=0.0,
        push_duration_s=0.0,
        nan_free=nan_free,
        thresholds=bal_thresholds,
    )

    completed = bool(
        nan_free
        and skip_reason is None
        and grasp_acquired
        and len(phase_reports) == len(bq.BIMANUAL_TOTE_PHASE_NAMES)
    )
    by_phase = {rep["phase"]: rep for rep in phase_reports}
    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not grasp_acquired:
        failure_reasons.append("bilateral_grasp_not_acquired")

    if completed:
        for rep in phase_reports:
            if int(rep["hand_table_penetration_substeps"]) > 0:
                failure_reasons.append(f"{rep['phase']}_hand_table_penetration")
        lift_m = by_phase["lift"]["metrics"]
        if (
            lift_m.get("end_lift_clearance_mm") is None
            or float(lift_m["end_lift_clearance_mm"])
            < float(thresholds["min_lift_end_clearance_mm"])
        ):
            failure_reasons.append("lift_end_clearance_below_threshold")
        if (
            lift_m.get("max_lift_clearance_mm") is None
            or float(lift_m["max_lift_clearance_mm"])
            < float(thresholds["min_lift_peak_clearance_mm"])
        ):
            failure_reasons.append("lift_peak_clearance_below_threshold")
        if lift_m.get("end_tote_table_supported") is not False:
            failure_reasons.append("lift_tote_still_table_supported")

        hold_m = by_phase["hold"]["metrics"]
        if (
            hold_m.get("min_lift_clearance_mm") is None
            or float(hold_m["min_lift_clearance_mm"])
            < float(thresholds["min_hold_clearance_mm"])
        ):
            failure_reasons.append("hold_clearance_below_threshold")
        if (
            hold_m.get("airborne_ratio") is None
            or float(hold_m["airborne_ratio"]) < float(thresholds["min_airborne_ratio"])
        ):
            failure_reasons.append("hold_airborne_ratio_below_threshold")
        if (
            hold_m.get("min_base_corner_clearance_mm") is None
            or float(hold_m["min_base_corner_clearance_mm"])
            < float(thresholds["min_base_corner_clearance_mm"])
        ):
            failure_reasons.append("hold_base_corner_clearance_below_threshold")

        shift_m = by_phase["shift"]["metrics"]
        if (
            shift_m.get("airborne_ratio") is None
            or float(shift_m["airborne_ratio"]) < float(thresholds["min_airborne_ratio"])
        ):
            failure_reasons.append("shift_airborne_ratio_below_threshold")
        if (
            shift_m.get("min_base_corner_clearance_mm") is None
            or float(shift_m["min_base_corner_clearance_mm"])
            < float(thresholds["min_base_corner_clearance_mm"])
        ):
            failure_reasons.append("shift_base_corner_clearance_below_threshold")
        shift_sign = 1.0 if float(lateral_shift_m) >= 0.0 else -1.0
        if float(thresholds["min_lateral_shift_mm"]) > 0.0 and (
            shift_m.get("end_lateral_shift_x_mm") is None
            or float(shift_m["end_lateral_shift_x_mm"]) * shift_sign
            < float(thresholds["min_lateral_shift_mm"])
        ):
            failure_reasons.append("shift_lateral_displacement_below_threshold")

        for pname in ("lift", "hold", "shift"):
            pm = by_phase[pname]["metrics"]
            if (
                pm.get("bilateral_retention_ratio") is None
                or float(pm["bilateral_retention_ratio"])
                < float(thresholds["min_bilateral_retention_ratio"])
            ):
                failure_reasons.append(f"{pname}_bilateral_retention_below_threshold")
            if pm.get("end_bilateral_retained") is not True:
                failure_reasons.append(f"{pname}_bilateral_grasp_not_retained_at_end")
            if (
                pm.get("min_upright_cosine") is None
                or float(pm["min_upright_cosine"])
                < float(thresholds["min_transport_upright_cosine"])
            ):
                failure_reasons.append(f"{pname}_tote_upright_below_threshold")

        settle_m = by_phase["settle"]["metrics"]
        if settle_m.get("end_tote_table_supported") is not True:
            failure_reasons.append("settle_tote_table_support_not_confirmed")
        if settle_m.get("end_both_hands_released") is not True:
            failure_reasons.append("settle_hands_release_not_confirmed")
        if (
            settle_m.get("end_upright_cosine") is None
            or float(settle_m["end_upright_cosine"])
            < float(thresholds["min_settle_upright_cosine"])
        ):
            failure_reasons.append("settle_upright_cosine_below_threshold")
        if (
            settle_m.get("end_base_height_error_mm") is None
            or float(settle_m["end_base_height_error_mm"])
            > float(thresholds["max_settle_base_height_error_mm"])
        ):
            failure_reasons.append("settle_base_height_error_above_threshold")
        if float(thresholds["min_lateral_shift_mm"]) > 0.0 and (
            settle_m.get("end_lateral_shift_x_mm") is None
            or float(settle_m["end_lateral_shift_x_mm"]) * shift_sign
            < float(thresholds["min_lateral_shift_mm"])
        ):
            failure_reasons.append("settle_lateral_shift_below_threshold")
        if (
            settle_m.get("end_settling_speed_mps") is None
            or float(settle_m["end_settling_speed_mps"])
            > float(thresholds["max_settling_speed_mps"])
        ):
            failure_reasons.append("settle_speed_above_threshold")
        if int(settle_m.get("settled_dwell_substeps") or 0) < int(
            thresholds["settle_dwell_substeps"]
        ):
            failure_reasons.append("settle_dwell_below_threshold")

    for bf in bal_failures:
        if bf not in failure_reasons:
            failure_reasons.append(bf)
    if not completed and not failure_reasons:
        failure_reasons.append("sequence_incomplete")

    passed = bool(
        completed and nan_free and grasp_acquired and bal_report["passed"] and not failure_reasons
    )
    lift_m = by_phase["lift"]["metrics"]
    hold_m = by_phase["hold"]["metrics"]
    shift_m = by_phase["shift"]["metrics"]
    settle_m = by_phase["settle"]["metrics"]
    return {
        "schema": UNWELDED_BIMANUAL_TOTE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 stretch-goal unwelded bimanual "
            "calibration_tote test under pelvis_weld_stand=False and dynamic_props=True. "
            "Reports exact unrelaxed M17 + balance gate outcome with zero shortcuts."
        ),
        "completed": bool(completed),
        "passed": bool(passed),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "actual_substeps": int(actual_substeps),
        "physics_timestep_s": wqp._nullable_float(dt_s, 9),
        "lateral_shift_m": float(lateral_shift_m),
        "lift_height_m": float(lift_height_m),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "dynamic_props": True,
            "attachment_or_object_qpos_rewrite_used": False,
            "total_mass_kg": wqp._nullable_float(float(np.sum(model.body_mass)), 4),
            "actuator_count": int(model.nu),
        },
        "controller": {
            "type": "UnweldedBimanualToteStepper",
            "com_y_offset_m": float(com_y_offset_m),
            "proprioceptive_pelvis_fk_comp": True,
            "zero_moving_object_oracle": True,
        },
        "manipulation_thresholds": thresholds,
        "summary": {
            "bilateral_grasp_acquired": bool(grasp_acquired),
            "lift_end_clearance_mm": lift_m.get("end_lift_clearance_mm"),
            "lift_peak_clearance_mm": lift_m.get("max_lift_clearance_mm"),
            "hold_min_clearance_mm": hold_m.get("min_lift_clearance_mm"),
            "hold_airborne_ratio": hold_m.get("airborne_ratio"),
            "shift_airborne_ratio": shift_m.get("airborne_ratio"),
            "shift_end_lateral_x_mm": shift_m.get("end_lateral_shift_x_mm"),
            "shift_min_upright_cosine": shift_m.get("min_upright_cosine"),
            "settle_upright_cosine": settle_m.get("end_upright_cosine"),
            "settle_both_hands_released": settle_m.get("end_both_hands_released"),
            "settle_dwell_substeps": settle_m.get("settled_dwell_substeps"),
            "peak_hand_tote_force_n": wqp._nullable_float(
                max(peak_right_hand_tote_n, peak_left_hand_tote_n), 4
            ),
            "total_hand_table_penetration_substeps": sum(
                int(rep["hand_table_penetration_substeps"]) for rep in phase_reports
            ),
        },
        "balance": bal_report,
        "phases": phase_reports,
    }


def run_unwelded_manipulation_suite() -> dict[str, Any]:
    """Run all unwelded manipulation cases including fail-closed checks and stretch goal."""
    pp_nom = run_unwelded_pick_place_harness()
    v2t_nom = run_unwelded_vial_to_tote_harness()
    fail_cut_grasp = run_unwelded_pick_place_harness(pinch_close_steps=10)
    fail_unrec_push = run_unwelded_pick_place_harness(
        push_force_n=(0.0, -320.0, 0.0), push_start_s=2.0, push_duration_s=0.35
    )
    bm_vert = run_unwelded_bimanual_tote_harness(lateral_shift_m=0.0)
    bm_shift = run_unwelded_bimanual_tote_harness(lateral_shift_m=0.055)

    required_checks = {
        "unwelded_pick_place": bool(pp_nom["passed"]),
        "unwelded_vial_to_tote": bool(v2t_nom["passed"]),
        "fail_closed_truncated_grasp": bool(
            (not fail_cut_grasp["passed"])
            and fail_cut_grasp["failure_reason"] is not None
            and fail_cut_grasp["nan_free"]
        ),
        "fail_closed_unrecoverable_push": bool(
            (not fail_unrec_push["passed"])
            and fail_unrec_push["failure_reason"] is not None
            and fail_unrec_push["nan_free"]
        ),
    }
    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in required_checks.items() if not ok
    ]
    passed = bool(all(required_checks.values()) and not failure_reasons)
    return {
        "schema": UNWELDED_MANIPULATION_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 unwelded floating-base manipulation suite "
            "(tabletop pick-place, vial-into-tote, fail-closed truncated grasp & push, and "
            "stretch-goal unwelded bimanual tote measurement) under pelvis_weld_stand=False."
        ),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "required_checks": required_checks,
        "cases": {
            "unwelded_pick_place": pp_nom,
            "unwelded_vial_to_tote": v2t_nom,
            "fail_closed_truncated_grasp": fail_cut_grasp,
            "fail_closed_unrecoverable_push": fail_unrec_push,
            "stretch_unwelded_bimanual_tote_vertical": bm_vert,
            "stretch_unwelded_bimanual_tote_shift": bm_shift,
        },
    }


DEFAULT_UNWELDED_GAUNTLET_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "pp_nominal",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_xy_pos8_0mm",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_xy_offset_m": (0.008, 0.0),
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_xy_neg5_neg4mm",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_xy_offset_m": (-0.005, -0.004),
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_mass_0p95x",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_mass_scale": 0.95,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_mass_1p15x",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_mass_scale": 1.15,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_friction_0p90x",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_friction_scale": 0.90,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_friction_1p05x",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_friction_scale": 1.05,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_nudge_mid_lift_pos_x_40n",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "push_force_n": (40.0, 0.0, 0.0),
            "push_start_s": 5.1,
            "push_duration_s": 0.15,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_nudge_mid_transport_neg_x_40n",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "push_force_n": (-40.0, 0.0, 0.0),
            "push_start_s": 7.1,
            "push_duration_s": 0.15,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_nudge_mid_transport_neg_y_60n",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "push_force_n": (0.0, -60.0, 0.0),
            "push_start_s": 7.1,
            "push_duration_s": 0.15,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "pp_combined_mass1p15_nudge_transport_pos_x_40n",
        "task": "pick_place",
        "expected_pass": True,
        "kwargs": {
            "vial_mass_scale": 1.15,
            "push_force_n": (40.0, 0.0, 0.0),
            "push_start_s": 7.0,
            "push_duration_s": 0.15,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "v2t_nominal",
        "task": "vial_to_tote",
        "expected_pass": True,
        "kwargs": {"hold_steps": 81, "perturbation_hardened": True},
    },
    {
        "name": "v2t_combined_mass1p15_nudge_transport_pos_x_40n",
        "task": "vial_to_tote",
        "expected_pass": True,
        "kwargs": {
            "vial_mass_scale": 1.15,
            "push_force_n": (40.0, 0.0, 0.0),
            "push_start_s": 7.8,
            "push_duration_s": 0.15,
            "hold_steps": 81,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "fail_closed_extreme_push_112ns",
        "task": "pick_place",
        "expected_pass": False,
        "kwargs": {
            "push_force_n": (0.0, -320.0, 0.0),
            "push_start_s": 2.0,
            "push_duration_s": 0.35,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "fail_closed_ice_friction_0p08x",
        "task": "pick_place",
        "expected_pass": False,
        "kwargs": {
            "vial_friction_scale": 0.08,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
    {
        "name": "fail_closed_truncated_grasp",
        "task": "pick_place",
        "expected_pass": False,
        "kwargs": {
            "pinch_close_steps": 10,
            "lift_steps": 130,
            "hold_steps": 90,
            "place_steps": 200,
            "perturbation_hardened": True,
        },
    },
)


def run_unwelded_perturbation_gauntlet(
    trial_specs: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run opt-in unwelded manipulation object-perturbation & torso-nudge gauntlet."""
    specs = DEFAULT_UNWELDED_GAUNTLET_SPECS if trial_specs is None else tuple(trial_specs)
    trials: list[dict[str, Any]] = []
    checks: dict[str, bool] = {}
    in_env_total = 0
    in_env_passed = 0
    out_env_total = 0
    out_env_failed_closed = 0

    for item in specs:
        name = str(item["name"])
        task = str(item["task"])
        expected_pass = bool(item["expected_pass"])
        kwargs = dict(item.get("kwargs", {}))
        if task == "pick_place":
            rep = run_unwelded_pick_place_harness(**kwargs)
        elif task == "vial_to_tote":
            rep = run_unwelded_vial_to_tote_harness(**kwargs)
        else:
            raise ValueError(f"Unknown gauntlet task {task!r}")

        if expected_pass:
            in_env_total += 1
            ok = bool(rep["passed"] and rep["nan_free"])
            if ok:
                in_env_passed += 1
        else:
            out_env_total += 1
            ok = bool(
                (not rep["passed"])
                and rep["nan_free"]
                and rep["failure_reason"] is not None
            )
            if ok:
                out_env_failed_closed += 1
        checks[name] = ok
        trials.append(
            {
                "name": name,
                "task": task,
                "expected_pass": expected_pass,
                "check_passed": ok,
                "report": rep,
            }
        )

    failure_reasons = [
        f"gauntlet_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    passed = bool(all(checks.values()) and not failure_reasons)
    return {
        "schema": UNWELDED_PERTURBATION_GAUNTLET_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 unwelded floating-base 416-muscle "
            "manipulation perturbation and mid-task horizontal torso-nudge gauntlet "
            "under pelvis_weld_stand=False and dynamic_props=True. Zero moving-object "
            "oracle, zero pelvis weld, zero external stabilizing wrenches."
        ),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "scene_invariants": {
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "zero_moving_object_oracle": True,
            "dynamic_props": True,
            "actuator_count": wqp.ANTHRO_NU,
        },
        "counts": {
            "total_trials": len(trials),
            "in_envelope_total": in_env_total,
            "in_envelope_passed": in_env_passed,
            "out_of_envelope_total": out_env_total,
            "out_of_envelope_failed_closed": out_env_failed_closed,
        },
        "checks": checks,
        "trials": trials,
    }


DEFAULT_CHAINED_S1_PHASE_STEPS: dict[str, int] = {
    "hover": 160,
    "pre_grasp": 140,
    "pinch_close": 160,
    "lift": 160,
    "hold": 60,
    "transport": 220,
    "place": 220,
}

DEFAULT_CHAINED_S2_PHASE_STEPS: dict[str, int] = {
    "approach": 170,
    "pre_grasp": 90,
    "grasp_close": 116,
    "lift": 180,
    "hold": 65,
    "shift": 220,
    "lower": 260,
    "release": 110,
    "settle": 180,
}


class UnweldedLoadedToteStepper(UnweldedBimanualToteStepper):
    """Exact trunk+arm pelvis-FK compensated bimanual stepper for the 1.42 kg loaded tote."""

    DEFAULT_LOADED_LIFT_HEIGHT_M: float = 0.185
    DEFAULT_LOADED_LATERAL_SHIFT_M: float = 0.045
    DEFAULT_FK_Z_BIAS_M: float = 0.016
    DEFAULT_FK_Y_BIAS_M: float = 0.015

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        *,
        left_handle_pos: np.ndarray,
        right_handle_pos: np.ndarray,
        q_start: np.ndarray | None = None,
        lift_height_m: float = DEFAULT_LOADED_LIFT_HEIGHT_M,
        lateral_shift_m: float = DEFAULT_LOADED_LATERAL_SHIFT_M,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
        com_y_offset_m: float = DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M,
        fk_z_bias_m: float = DEFAULT_FK_Z_BIAS_M,
        fk_y_bias_m: float = DEFAULT_FK_Y_BIAS_M,
    ) -> None:
        super().__init__(
            model,
            topology,
            left_handle_pos=left_handle_pos,
            right_handle_pos=right_handle_pos,
            q_start=q_start,
            lift_height_m=lift_height_m,
            lateral_shift_m=lateral_shift_m,
            phase_steps=phase_steps,
            tabletop_z=tabletop_z,
            com_y_offset_m=com_y_offset_m,
        )
        self._fk_z_bias_m = float(fk_z_bias_m)
        self._fk_y_bias_m = float(fk_y_bias_m)
        self._ind_tr = [
            i for i, name in enumerate(self.topology.ind_names) if name in wqp.TRUNK_IND_JOINTS
        ]
        self._ind_fk = self._ind_tr + list(self._ind_arm_r) + list(self._ind_arm_l)
        self.controller.kp[self._ind_arm_r] = 780.0
        self.controller.kp[self._ind_arm_l] = 780.0
        self.controller.ki[self._ind_arm_r] = 145.0
        self.controller.ki[self._ind_arm_l] = 145.0
        self.controller.kp[self._ind_tr] = 720.0
        self.controller.ki[self._ind_tr] = 160.0
        _, q_appr_base, _ = self.phase_segments["approach"]
        self._q_appr_base = q_appr_base.copy()
        self._q_appr_start = self.q_start.copy()

    def bind_handoff_start(self, q_start: np.ndarray, act: np.ndarray) -> None:
        """Bind Stage 2 approach seamlessly to Stage 1's live ending joint state (zero reset)."""
        q_clean = self.topology.apply_couplings(
            np.asarray(q_start, dtype=np.float64)[: wqp.ANTHRO_NQ].copy(),
            clamp_limits=True,
        )
        self.q_start = q_clean.copy()
        self._q_appr_start = q_clean.copy()
        self.q_approach_via = wqp.build_lifted_transit_waypoint(
            self.topology, q_clean, self._q_appr_base
        )
        self.phase_segments["approach"] = (q_clean, self._q_appr_base, True)
        self.controller.reset(0.05)
        nu = min(int(act.shape[0]), wqp.ANTHRO_NU)
        self.controller._a_prev[:nu] = np.clip(act[:nu], 0.0, 1.0)
        self._init_tactile_centering_state()

    def _apply_wrist_ik_delta(
        self,
        model: mujoco.MjModel,
        q_base: np.ndarray,
        dwr: np.ndarray,
        dwl: np.ndarray,
    ) -> np.ndarray:
        """Compensate live floating pelvis pose via 5-iter DLS trunk+arm FK (zero tote oracle)."""
        self._d_fk_ref.qpos[: wqp.ANTHRO_NQ] = q_base[: wqp.ANTHRO_NQ]
        self._d_fk_ref.qpos[:7] = self._q_pel_ref
        mujoco.mj_kinematics(model, self._d_fk_ref)
        off = np.array([0.0, self._fk_y_bias_m, self._fk_z_bias_m], dtype=np.float64)
        w_tgt_r = self._d_fk_ref.body(self._lunate_r_id).xpos.copy() + dwr + off
        w_tgt_l = self._d_fk_ref.body(self._lunate_l_id).xpos.copy() + dwl + off

        q_work = q_base[: wqp.ANTHRO_NQ].copy()
        if self._d_tmp_nv != int(model.nv):
            self._d_tmp = mujoco.MjData(model)
            self._d_tmp_nv = int(model.nv)
        jr = np.zeros((3, int(model.nv)), dtype=np.float64)
        jl = np.zeros((3, int(model.nv)), dtype=np.float64)
        n_fk = len(self._ind_fk)
        damp = np.full(n_fk, 2e-3, dtype=np.float64)
        damp[: len(self._ind_tr)] = 8e-3
        reg = np.diag(damp)

        for _ in range(5):
            self._d_tmp.qpos[: wqp.ANTHRO_NQ] = q_work
            self._d_tmp.qpos[:7] = self._live_pel_qpos
            mujoco.mj_kinematics(model, self._d_tmp)
            mujoco.mj_comPos(model, self._d_tmp)
            err_r = np.clip(
                w_tgt_r - self._d_tmp.body(self._lunate_r_id).xpos, -0.045, 0.045
            )
            err_l = np.clip(
                w_tgt_l - self._d_tmp.body(self._lunate_l_id).xpos, -0.045, 0.045
            )
            if float(np.max(np.abs(err_r))) < 3e-4 and float(np.max(np.abs(err_l))) < 3e-4:
                break
            jac_c = self.topology.coupling_jacobian(q_work)
            nv_a = jac_c.shape[0]
            jr.fill(0.0)
            jl.fill(0.0)
            mujoco.mj_jacBody(model, self._d_tmp, jr, None, self._lunate_r_id)
            mujoco.mj_jacBody(model, self._d_tmp, jl, None, self._lunate_l_id)
            j_top = wqp._det_matmat(jr[:, :nv_a], jac_c[:, self._ind_fk])
            j_bot = wqp._det_matmat(jl[:, :nv_a], jac_c[:, self._ind_fk])
            j_all = np.vstack((j_top, j_bot))
            err_all = np.concatenate((err_r, err_l))
            h_mat = wqp._det_mattmat(j_all, j_all) + reg
            dq = wqp._det_chol_solve(h_mat, wqp._det_mattvec(j_all, err_all))
            q_ind = q_work[self.topology.ind_qposadr].copy()
            q_ind[self._ind_fk] += np.clip(dq, -0.15, 0.15)
            q_work[self.topology.ind_qposadr] = q_ind
            q_work = self.topology.apply_couplings(q_work, clamp_limits=True)
        return q_work

    def step_phase(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        step: int,
        n_steps: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        self._live_pel_qpos = data.qpos[:7].copy()
        self.stand_balance.COM_Y_OFFSET_M = self._target_com_y_offset_m
        u_leg, bal_info = self.stand_balance.compute_ctrl(model, data)
        self.last_balance_info = bal_info

        if phase_name == "approach":
            frac_fk = min(1.0, float(step + 1) / float(max(1, int(n_steps)) * 0.70))
            q_ac = self._apply_wrist_ik_delta(
                model, self._q_appr_base, np.zeros(3), np.zeros(3)
            )
            q_ab, _ = wqp.interpolate_coupled_pose_and_vel(
                self.topology, self._q_appr_base, q_ac, frac_fk, 0.0
            )
            self.phase_segments["approach"] = (self._q_appr_start, q_ab, True)

        prev_sag = float(self._dz_sag)
        ctrl, targets = bq.BimanualToteStepper.step_phase(
            self, model, data, phase_name, step, n_steps, dt_ctrl
        )
        # Keep sag compensation decaying gently during loaded-tote lowering until touchdown.
        if phase_name == "lower" and self._lower_freeze_alpha is None:
            self._dz_sag = prev_sag * 0.992

        out = ctrl.copy()
        out[self._leg_musc] = u_leg[self._leg_musc]
        self.controller._a_prev[self._leg_musc] = out[self._leg_musc]
        return out, targets


class UnweldedChainedWorkflowStepper:
    """Continuous 2-stage unwelded workflow controller (vial-into-tote -> loaded 1.42 kg tote)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        data: mujoco.MjData,
        *,
        s1_phase_steps: dict[str, int] | None = None,
        s2_phase_steps: dict[str, int] | None = None,
        tote_lift_height_m: float = UnweldedLoadedToteStepper.DEFAULT_LOADED_LIFT_HEIGHT_M,
        tote_lateral_shift_m: float = UnweldedLoadedToteStepper.DEFAULT_LOADED_LATERAL_SHIFT_M,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
    ) -> None:
        self.topology = topology
        self.tabletop_z = (
            compose_anthro_scene.WORKBENCH_SURFACE_Z
            if tabletop_z is None
            else float(tabletop_z)
        )
        self.s1_phase_steps = dict(DEFAULT_CHAINED_S1_PHASE_STEPS)
        if s1_phase_steps is not None:
            for k, v in s1_phase_steps.items():
                if k not in self.s1_phase_steps:
                    raise ValueError(f"Unknown Stage 1 phase {k!r}")
                if int(v) < 1:
                    raise ValueError("all Stage 1 phase steps must be >= 1")
                self.s1_phase_steps[k] = int(v)
        if int(self.s1_phase_steps["place"]) < 4:
            raise ValueError("Stage 1 place phase steps must be >= 4")
        self.s2_phase_steps = dict(DEFAULT_CHAINED_S2_PHASE_STEPS)
        if s2_phase_steps is not None:
            for k, v in s2_phase_steps.items():
                if k not in self.s2_phase_steps:
                    raise ValueError(f"Unknown Stage 2 phase {k!r}")
                if int(v) < 1:
                    raise ValueError("all Stage 2 phase steps must be >= 1")
                self.s2_phase_steps[k] = int(v)

        try:
            self.tote_geometry: dict[str, Any] | None = wqp.inspect_tote_cavity_geometry(
                model, data
            )
            tote_center = np.asarray(
                self.tote_geometry["interior_center_world_m"], dtype=np.float64
            )
            tote_floor_z = float(self.tote_geometry["interior_floor_z_m"])
            self.tote_body_id = int(model.body("tote_calibration_tote").id)
            self.initial_tote = data.body(self.tote_body_id).xpos.copy()
            self.left_handle_init = data.site("tote_left_handle_site").xpos.copy()
            self.right_handle_init = data.site("tote_right_handle_site").xpos.copy()
        except KeyError:
            self.tote_geometry = None
            tote_center = np.asarray(CHAINED_TOTE_POS, dtype=np.float64)
            tote_floor_z = float(self.tabletop_z) + 0.013
            self.tote_body_id = -1
            self.initial_tote = np.asarray(CHAINED_TOTE_POS, dtype=np.float64)
            self.left_handle_init = self.initial_tote + np.array(
                [0.140, 0.0, 0.145], dtype=np.float64
            )
            self.right_handle_init = self.initial_tote + np.array(
                [-0.140, 0.0, 0.145], dtype=np.float64
            )

        try:
            self.vial_body_id = int(model.body("prop_calibration_vial").id)
            self.initial_vial = data.body(self.vial_body_id).xpos.copy()
        except KeyError:
            self.vial_body_id = -1
            self.initial_vial = np.array(
                [0.200, -0.415, self.tabletop_z], dtype=np.float64
            )

        self.place_object = np.array(
            [tote_center[0], tote_center[1], tote_floor_z], dtype=np.float64
        )
        q_stand = data.qpos[: wqp.ANTHRO_NQ].copy()

        self.stage1 = UnweldedPickPlaceStepper.for_vial_to_tote(
            model,
            topology,
            data,
            initial_vial=self.initial_vial,
            place_object=self.place_object,
            q_start=q_stand,
            lift_height_m=wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M,
            phase_steps=self.s1_phase_steps,
            tabletop_z=self.tabletop_z,
            reactive_grasp=True,
            com_y_offset_m=DEFAULT_UNWELDED_COM_Y_OFFSET_M,
        )
        self.stage2 = UnweldedLoadedToteStepper(
            model,
            topology,
            left_handle_pos=self.left_handle_init,
            right_handle_pos=self.right_handle_init,
            q_start=q_stand,
            lift_height_m=float(tote_lift_height_m),
            lateral_shift_m=float(tote_lateral_shift_m),
            phase_steps=self.s2_phase_steps,
            tabletop_z=self.tabletop_z,
            com_y_offset_m=DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M,
        )
        # Share the single continuous standing-balance controller with zero reset between stages.
        self.stage2.stand_balance = self.stage1.stand_balance

        self.s1_total_steps = sum(
            int(self.s1_phase_steps[p]) for p in wqp.PICK_PLACE_PHASE_NAMES
        )
        self.s2_total_steps = sum(
            int(self.s2_phase_steps[p]) for p in bq.BIMANUAL_TOTE_PHASE_NAMES
        )
        self.total_steps = self.s1_total_steps + self.s2_total_steps
        self._s2_handoff_bound = False
        try:
            self._table_body_id = int(model.body("workbench_workbench_table").id)
        except KeyError:
            self._table_body_id = -1
        self._fbuf = np.zeros(6, dtype=np.float64)
        self.last_balance_info: dict[str, float] = dict(self.stage1.last_balance_info)
        self.last_workflow_info: dict[str, Any] = self._sample_workflow_info(
            model, data, 1, "hover"
        )

    def reset_state(self, start_time: float = 0.0) -> None:
        self.stage1.reset_state(start_time=float(start_time))
        self.stage2.controller.reset(0.05)
        self.stage2._init_tactile_centering_state()
        self._s2_handoff_bound = False
        self.last_balance_info = dict(self.stage1.last_balance_info)

    def capture_state(self) -> dict[str, Any]:
        """Capture full mutable Stage 1 + Stage 2 + balance state for exact SimHistory scrub."""
        return {
            "s2_handoff_bound": bool(self._s2_handoff_bound),
            "bal_a_prev": self.stage1.stand_balance._a_prev.copy(),
            "bal_start_time": float(self.stage1.stand_balance._start_time),
            "bal_com_y_off": float(self.stage1.stand_balance.COM_Y_OFFSET_M),
            "bal_kd": self.stage1.stand_balance.kd.copy(),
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
            "s1_w_h_act": (
                None if self.stage1._w_h_act is None else self.stage1._w_h_act.copy()
            ),
            "s1_q_h_act": (
                None if self.stage1._q_h_act is None else self.stage1._q_h_act.copy()
            ),
            "s1_q_ti_seated": (
                None
                if self.stage1._q_ti_seated is None
                else self.stage1._q_ti_seated.copy()
            ),
            "s1_seated_gap_m": self.stage1._seated_gap_m,
            "s1_ix_contact_steps": int(self.stage1._ix_contact_steps),
            "s1_th_ramp_step": int(self.stage1._th_ramp_step),
            "s1_epl_boost": float(self.stage1._epl_boost),
            "s1_sq_th_boost": float(self.stage1._sq_th_boost),
            "s1_sq_ix_boost": float(self.stage1._sq_ix_boost),
            "s1_last_balance_info": dict(self.stage1.last_balance_info),
            "s1_last_tactile_feedback": self.stage1.last_tactile_feedback,
            "s1_last_reactive_telemetry": dict(self.stage1.last_reactive_telemetry),
            "s2_ctrl_a_prev": self.stage2.controller._a_prev.copy(),
            "s2_ctrl_int_err": self.stage2.controller._int_err.copy(),
            "s2_q_start": self.stage2.q_start.copy(),
            "s2_q_appr_start": self.stage2._q_appr_start.copy(),
            "s2_q_appr_via": self.stage2.q_approach_via.copy(),
            "s2_appr_seg_b": self.stage2.phase_segments["approach"][1].copy(),
            "s2_xc": float(self.stage2._xc),
            "s2_yc": float(self.stage2._yc),
            "s2_dw_r": float(self.stage2._dw_r),
            "s2_dw_l": float(self.stage2._dw_l),
            "s2_dz_sag": float(self.stage2._dz_sag),
            "s2_dz_diff": float(self.stage2._dz_diff),
            "s2_nr_f": float(self.stage2._nr_f),
            "s2_nl_f": float(self.stage2._nl_f),
            "s2_fx_f": float(self.stage2._fx_f),
            "s2_fy_f": float(self.stage2._fy_f),
            "s2_seated_steps": int(self.stage2._seated_steps),
            "s2_load_filt": float(self.stage2._load_filt),
            "s2_peak_load_hold": float(self.stage2._peak_load_hold),
            "s2_lower_freeze_alpha": self.stage2._lower_freeze_alpha,
            "s2_lower_freeze_step": self.stage2._lower_freeze_step,
            "s2_dz_sag_freeze": self.stage2._dz_sag_freeze,
            "s2_q_grsp_split_start": (
                None
                if self.stage2._q_grsp_split_start is None
                else self.stage2._q_grsp_split_start.copy()
            ),
            "s2_both_seated": bool(self.stage2._both_seated),
            "s2_q_rel_start": (
                None
                if self.stage2._q_rel_start is None
                else self.stage2._q_rel_start.copy()
            ),
            "s2_q_last_cmd": (
                None
                if self.stage2._q_last_cmd is None
                else self.stage2._q_last_cmd.copy()
            ),
            "s2_live_pel_qpos": self.stage2._live_pel_qpos.copy(),
            "s2_last_tactile_centering": dict(self.stage2.last_tactile_centering),
            "s2_last_bilateral_tactile": (
                dict(self.stage2.last_bilateral_tactile)
                if isinstance(self.stage2.last_bilateral_tactile, dict)
                else self.stage2.last_bilateral_tactile
            ),
            "s2_last_balance_info": dict(self.stage2.last_balance_info),
            "last_balance_info": dict(self.last_balance_info),
            "last_workflow_info": dict(self.last_workflow_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore exact mutable Stage 1 + Stage 2 + balance state."""
        self._s2_handoff_bound = bool(state["s2_handoff_bound"])
        self.stage1.stand_balance._a_prev[:] = state["bal_a_prev"]
        self.stage1.stand_balance._start_time = float(state["bal_start_time"])
        self.stage1.stand_balance.COM_Y_OFFSET_M = float(state["bal_com_y_off"])
        self.stage1.stand_balance.kd[:] = state["bal_kd"]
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
        self.stage1._w_h_act = (
            None if state["s1_w_h_act"] is None else state["s1_w_h_act"].copy()
        )
        self.stage1._q_h_act = (
            None if state["s1_q_h_act"] is None else state["s1_q_h_act"].copy()
        )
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
        self.stage1.last_tactile_feedback = state["s1_last_tactile_feedback"]
        self.stage1.last_reactive_telemetry = dict(state["s1_last_reactive_telemetry"])

        self.stage2.controller._a_prev[:] = state["s2_ctrl_a_prev"]
        self.stage2.controller._int_err[:] = state["s2_ctrl_int_err"]
        self.stage2.q_start = state["s2_q_start"].copy()
        self.stage2._q_appr_start = state["s2_q_appr_start"].copy()
        self.stage2.q_approach_via = state["s2_q_appr_via"].copy()
        self.stage2.phase_segments["approach"] = (
            self.stage2._q_appr_start,
            state["s2_appr_seg_b"].copy(),
            True,
        )
        self.stage2._xc = float(state["s2_xc"])
        self.stage2._yc = float(state["s2_yc"])
        self.stage2._dw_r = float(state["s2_dw_r"])
        self.stage2._dw_l = float(state["s2_dw_l"])
        self.stage2._dz_sag = float(state["s2_dz_sag"])
        self.stage2._dz_diff = float(state["s2_dz_diff"])
        self.stage2._nr_f = float(state["s2_nr_f"])
        self.stage2._nl_f = float(state["s2_nl_f"])
        self.stage2._fx_f = float(state["s2_fx_f"])
        self.stage2._fy_f = float(state["s2_fy_f"])
        self.stage2._seated_steps = int(state["s2_seated_steps"])
        self.stage2._load_filt = float(state["s2_load_filt"])
        self.stage2._peak_load_hold = float(state["s2_peak_load_hold"])
        self.stage2._lower_freeze_alpha = state["s2_lower_freeze_alpha"]
        self.stage2._lower_freeze_step = state["s2_lower_freeze_step"]
        self.stage2._dz_sag_freeze = state["s2_dz_sag_freeze"]
        self.stage2._q_grsp_split_start = (
            None
            if state["s2_q_grsp_split_start"] is None
            else state["s2_q_grsp_split_start"].copy()
        )
        self.stage2._both_seated = bool(state["s2_both_seated"])
        self.stage2._q_rel_start = (
            None
            if state["s2_q_rel_start"] is None
            else state["s2_q_rel_start"].copy()
        )
        self.stage2._q_last_cmd = (
            None
            if state["s2_q_last_cmd"] is None
            else state["s2_q_last_cmd"].copy()
        )
        self.stage2._live_pel_qpos = state["s2_live_pel_qpos"].copy()
        self.stage2.last_tactile_centering = dict(state["s2_last_tactile_centering"])
        lbt = state["s2_last_bilateral_tactile"]
        self.stage2.last_bilateral_tactile = (
            dict(lbt) if isinstance(lbt, dict) else lbt
        )
        self.stage2.last_balance_info = dict(state["s2_last_balance_info"])
        self.last_balance_info = dict(state["last_balance_info"])
        self.last_workflow_info = dict(state["last_workflow_info"])

    def resync_from_data(
        self, model: mujoco.MjModel, data: mujoco.MjData, global_ctrl_step: int = 0
    ) -> None:
        self.stage1.resync_from_data(model, data)
        self.stage2.resync_from_data(model, data)
        stage_num, pname, _, _ = self.phase_info_at(global_ctrl_step)
        self._s2_handoff_bound = bool(stage_num >= 2)
        self.last_balance_info = dict(self.stage1.last_balance_info)
        self.last_workflow_info = self._sample_workflow_info(
            model, data, stage_num, pname
        )

    def phase_info_at(self, global_ctrl_step: int) -> tuple[int, str, int, int]:
        """Return ``(stage_num, phase_name, local_step, phase_n_steps)``."""
        rem = max(0, int(global_ctrl_step))
        if rem < self.s1_total_steps:
            for pname in wqp.PICK_PLACE_PHASE_NAMES:
                n_st = int(self.s1_phase_steps[pname])
                if rem < n_st:
                    return 1, pname, rem, n_st
                rem -= n_st
        rem2 = rem - self.s1_total_steps
        for pname in bq.BIMANUAL_TOTE_PHASE_NAMES:
            n_st = int(self.s2_phase_steps[pname])
            if rem2 < n_st:
                return 2, pname, rem2, n_st
            rem2 -= n_st
        last_p = bq.BIMANUAL_TOTE_PHASE_NAMES[-1]
        last_n = int(self.s2_phase_steps[last_p])
        return 2, last_p, max(0, last_n - 1), last_n

    def _sample_workflow_info(
        self, model: mujoco.MjModel, data: mujoco.MjData, stage_num: int, phase_name: str
    ) -> dict[str, Any]:
        if (
            self.tote_geometry is not None
            and self.vial_body_id >= 0
            and self.tote_body_id >= 0
        ):
            cav = wqp.evaluate_vial_in_tote_cavity(
                data.body(self.vial_body_id).xpos,
                data.body(self.tote_body_id).xpos,
                data.body(self.tote_body_id).xmat,
                self.tote_geometry,
                wall_margin_m=0.025,
            )
            vial_inside = bool(cav["inside_cavity"])
        else:
            vial_inside = False
        if self.tote_body_id >= 0 and self._table_body_id >= 0:
            snap = bq.collect_bimanual_tote_contacts(
                model,
                data,
                right_hand_ids=self.stage2.right_hand_ids,
                left_hand_ids=self.stage2.left_hand_ids,
                tote_body_id=self.tote_body_id,
                table_body_id=self._table_body_id,
                force_buf=self._fbuf,
            )
            tote_airborne = bool(float(snap.tote_table_force_n) < 1e-4)
            bm_r_n: float | None = float(snap.right_hand_tote_force_n)
            bm_l_n: float | None = float(snap.left_hand_tote_force_n)
            bm_ret = bool(
                snap.finite
                and float(snap.right_hand_tote_force_n) >= 0.5
                and float(snap.left_hand_tote_force_n) >= 0.5
            )
        else:
            tote_airborne = False
            bm_r_n = None
            bm_l_n = None
            bm_ret = False
        if self.tote_body_id >= 0:
            tpos = data.body(self.tote_body_id).xpos
            tote_up: float | None = round(
                float(data.body(self.tote_body_id).xmat[8]), 5
            )
            tote_lift_mm: float | None = round(
                float(tpos[2] - self.initial_tote[2]) * 1000.0, 3
            )
            tote_shift_mm: float | None = round(
                float(tpos[0] - self.initial_tote[0]) * 1000.0, 3
            )
        else:
            tote_up = None
            tote_lift_mm = None
            tote_shift_mm = None
        vial_up: float | None = (
            round(float(data.body(self.vial_body_id).xmat[8]), 5)
            if self.vial_body_id >= 0
            else None
        )
        s1_grasp_ret = False
        th_force_n: float | None = None
        ix_force_n: float | None = None
        if self.vial_body_id >= 0:
            try:
                p_samp = wqp.collect_pick_place_contacts(model, data).pinch_sample()
                s1_grasp_ret = bool(
                    p_samp.finite
                    and float(p_samp.thumb_normal_force_n) >= 1e-5
                    and float(p_samp.index_normal_force_n) >= 1e-5
                )
            except KeyError:
                s1_grasp_ret = False
            try:
                t_fb = self.stage1.read_tactile_feedback(model, data)
                if t_fb.finite:
                    th_force_n = float(t_fb.thumb_normal_force_n)
                    ix_force_n = float(t_fb.index_normal_force_n)
            except KeyError:
                th_force_n = None
                ix_force_n = None
        active_grasp_ret = s1_grasp_ret if int(stage_num) == 1 else bm_ret
        bi = self.last_balance_info
        return {
            "stage": int(stage_num),
            "stage_name": (
                "stage1_vial_to_tote" if stage_num == 1 else "stage2_loaded_tote_shift"
            ),
            "phase_name": str(phase_name),
            "full_phase_name": f"s{int(stage_num)}_{phase_name}",
            "com_z_m": float(bi.get("com_z_m", 0.0)),
            "pelvis_tilt_deg": float(bi.get("pelvis_tilt_deg", 0.0)),
            "r_foot_sensor_n": float(bi.get("r_foot_sensor_n", 0.0)),
            "l_foot_sensor_n": float(bi.get("l_foot_sensor_n", 0.0)),
            "vial_upright_cos": vial_up,
            "vial_inside_cavity": vial_inside,
            "tote_upright_cos": tote_up,
            "tote_lift_mm": tote_lift_mm,
            "tote_shift_x_mm": tote_shift_mm,
            "tote_airborne": tote_airborne,
            "active_grasp_retained": bool(active_grasp_ret),
            "stage1_grasp_retained": bool(s1_grasp_ret),
            "thumb_force_n": th_force_n,
            "index_force_n": ix_force_n,
            "right_hand_tote_force_n": bm_r_n,
            "left_hand_tote_force_n": bm_l_n,
            "bilateral_grasp_retained": bm_ret,
            "right_tip_load_n": float(
                self.stage2.last_tactile_centering.get("right_tip_load_n", 0.0)
            ),
            "left_tip_load_n": float(
                self.stage2.last_tactile_centering.get("left_tip_load_n", 0.0)
            ),
        }

    def step_at(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        global_ctrl_step: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute one continuous control step across the 16-phase chained workflow."""
        stage_num, phase_name, local_step, n_steps = self.phase_info_at(global_ctrl_step)
        if stage_num == 1:
            ctrl, _ = self.stage1.step_phase(
                model, data, phase_name, local_step, n_steps, dt_ctrl
            )
            self.last_balance_info = dict(self.stage1.last_balance_info)
        else:
            if not self._s2_handoff_bound:
                self.stage2.bind_handoff_start(
                    data.qpos[: wqp.ANTHRO_NQ], data.act[: wqp.ANTHRO_NU]
                )
                self._s2_handoff_bound = True
            ctrl, _ = self.stage2.step_phase(
                model, data, phase_name, local_step, n_steps, dt_ctrl
            )
            self.last_balance_info = dict(self.stage2.last_balance_info)

        info = self._sample_workflow_info(model, data, stage_num, phase_name)
        self.last_workflow_info = info
        return ctrl, info


def run_unwelded_chained_workflow_harness(
    *,
    s1_phase_steps: dict[str, int] | None = None,
    s2_phase_steps: dict[str, int] | None = None,
    tote_lift_height_m: float = UnweldedLoadedToteStepper.DEFAULT_LOADED_LIFT_HEIGHT_M,
    tote_lateral_shift_m: float = UnweldedLoadedToteStepper.DEFAULT_LOADED_LATERAL_SHIFT_M,
    frame_skip: int = 5,
    grasp_dwell_substeps: int = 5,
    trial_name: str = "nominal_chained_loaded_tote_shift",
) -> dict[str, Any]:
    """Run unbroken unwelded 2-stage workflow: vial-into-tote -> loaded 1.42 kg tote shift."""
    if int(frame_skip) < 1 or int(grasp_dwell_substeps) < 1:
        raise ValueError("frame_skip and grasp_dwell_substeps must be >= 1")
    if not math.isfinite(tote_lift_height_m) or float(tote_lift_height_m) <= 0.0:
        raise ValueError("tote_lift_height_m must be positive and finite")
    if not math.isfinite(tote_lateral_shift_m):
        raise ValueError("tote_lateral_shift_m must be finite")

    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        tote_pos=CHAINED_TOTE_POS,
        dynamic_props=True,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    _verify_unwelded_scene(model)

    topology = wqp.build_coupling_topology()
    workflow = UnweldedChainedWorkflowStepper(
        model,
        topology,
        data,
        s1_phase_steps=s1_phase_steps,
        s2_phase_steps=s2_phase_steps,
        tote_lift_height_m=float(tote_lift_height_m),
        tote_lateral_shift_m=float(tote_lateral_shift_m),
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
    )
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    workflow.reset_state(start_time=0.0)

    vial_bid = workflow.vial_body_id
    tote_bid = workflow.tote_body_id
    tote_base_gid = int(
        mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "tote_tote_base_col")
    )
    table_bid = int(model.body("workbench_workbench_table").id)
    tote_geom = workflow.tote_geometry
    rim_top_z_m = float(tote_geom["rim_top_z_m"])
    tote_floor_z_m = float(tote_geom["interior_floor_z_m"])
    initial_tote = workflow.initial_tote.copy()
    vial_mass_kg = float(model.body_mass[vial_bid])
    tote_mass_kg = float(model.body_mass[tote_bid])
    loaded_mass_kg = vial_mass_kg + tote_mass_kg

    shift_req_mm = abs(float(tote_lateral_shift_m)) * 1000.0
    thresholds: dict[str, float | int] = {
        "grasp_dwell_substeps": int(grasp_dwell_substeps),
        "s1_min_normal_force_n": 1e-5,
        "s1_min_lift_rim_clearance_m": 0.015,
        "s1_min_transport_rim_clearance_m": 0.005,
        "s1_min_upright_cosine": 0.95,
        "s1_max_base_height_error_m": 0.010,
        "s1_max_tote_displacement_m": 0.010,
        "s1_cavity_wall_margin_m": 0.025,
        "s2_min_normal_force_n": 0.5,
        "s2_min_lift_end_clearance_mm": 15.0,
        "s2_min_lift_peak_clearance_mm": 20.0,
        "s2_min_hold_clearance_mm": 10.0,
        "s2_min_base_corner_clearance_mm": 1.0,
        "s2_min_bilateral_retention_ratio": 0.85,
        "s2_min_airborne_ratio": 0.95,
        "s2_min_transport_upright_cosine": 0.94,
        "s2_min_lateral_shift_mm": (
            max(15.0, shift_req_mm * 0.65) if shift_req_mm >= 0.1 else 0.0
        ),
        "s2_max_settle_base_height_error_mm": 5.0,
        "s2_min_settle_upright_cosine": 0.98,
        "s2_max_settling_speed_mps": 0.025,
        "s2_settle_dwell_substeps": 10,
        "final_vial_min_upright_cosine": 0.95,
        "final_vial_max_settling_speed_mps": 0.025,
        "final_vial_cavity_wall_margin_m": 0.025,
    }
    bal_thresholds = dict(sbq.DEFAULT_STAND_BALANCE_THRESHOLDS)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    hand_geoms = wqp.collect_hand_collision_geoms(model)
    r_hand_ids = {int(model.body(b).id) for b in wqp.HAND_COLLISION_BODIES_R}
    l_hand_ids = {int(model.body(b).id) for b in wqp.HAND_COLLISION_BODIES_L}
    arm_hand_ids = {
        int(model.body(bname).id)
        for bname in (
            wqp.HAND_COLLISION_BODIES_L
            + wqp.HAND_COLLISION_BODIES_R
            + ("ulna_l", "radius_l", "ulna_r", "radius_r")
        )
    }
    fbuf = np.zeros(6, dtype=np.float64)

    nan_free = True
    actual_substeps = 0
    global_ctrl_step = 0
    min_com_z_m = math.inf
    max_pelvis_tilt_deg = -math.inf
    post_settle_steps = 0
    bilateral_support_steps = 0
    total_hand_table_pens = 0
    s1_hand_tote_pens = 0

    # --- Stage 1 execution (vial-into-tote, unwelded) ---
    s1_grasp_acquired = False
    s1_skip_reason: str | None = None
    s1_phase_metrics: dict[str, dict[str, Any]] = {}
    s1_max_tote_disp_mm = 0.0

    for pname in wqp.PICK_PLACE_PHASE_NAMES:
        n_steps = int(workflow.s1_phase_steps[pname])
        if s1_skip_reason is not None:
            s1_phase_metrics[pname] = {"status": "skipped", "skip_reason": s1_skip_reason}
            continue
        pinch_samples: list[wqp.PinchContactSample] = []
        vial_positions: list[np.ndarray] = []
        vial_uprights: list[float] = []
        vial_tote_support: list[bool] = []
        vial_released: list[bool] = []
        ph_pens = 0
        ph_tote_pens = 0
        aborted = False

        for _ in range(n_steps):
            ctrl, _ = workflow.step_at(model, data, global_ctrl_step, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
            for _ in range(int(frame_skip)):
                mujoco.mj_step(model, data)
                actual_substeps += 1
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                snap = wqp.collect_pick_place_contacts(model, data)
                if not snap.finite:
                    nan_free = False
                    aborted = True
                    break
                clr = wqp.compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                if int(clr["penetration_count"]) > 0:
                    ph_pens += 1
                    total_hand_table_pens += 1
                tpen = wqp.compute_hand_tote_penetrations(
                    model, data, body_ids=arm_hand_ids, tote_body_id=tote_bid
                )
                if int(tpen["penetration_count"]) > 0:
                    ph_tote_pens += 1
                    s1_hand_tote_pens += 1
                pinch_samples.append(snap.pinch_sample())
                vial_positions.append(data.body(vial_bid).xpos.copy())
                vial_uprights.append(float(data.body(vial_bid).xmat[8]))
                vt_f, vt_fin = wqp._positive_normal_force(snap.vial_tote)
                vial_tote_support.append(
                    bool(vt_fin and vt_f >= float(thresholds["s1_min_normal_force_n"]))
                )
                vial_released.append(
                    not (
                        snap.thumb
                        or snap.index
                        or snap.other_left_hand
                        or snap.right_hand
                    )
                )
                s1_max_tote_disp_mm = max(
                    s1_max_tote_disp_mm,
                    float(wqp._det_norm(data.body(tote_bid).xpos - initial_tote)) * 1000.0,
                )
            if aborted:
                break

            bi = workflow.last_balance_info
            min_com_z_m = min(min_com_z_m, float(bi["com_z_m"]))
            max_pelvis_tilt_deg = max(max_pelvis_tilt_deg, float(bi["pelvis_tilt_deg"]))
            rc, lc, con_fin = sbq.compute_foot_floor_contact_forces(
                model, data, force_buf=fbuf
            )
            if not con_fin:
                nan_free = False
                aborted = True
                break
            if global_ctrl_step >= 10:
                post_settle_steps += 1
                if rc >= 20.0 and lc >= 20.0:
                    bilateral_support_steps += 1
            global_ctrl_step += 1

        obj_arr = (
            np.asarray(vial_positions, dtype=np.float64) if vial_positions else None
        )
        pm: dict[str, Any] = {
            "status": "failed_nonfinite" if aborted else "completed",
            "hand_table_penetration_substeps": int(ph_pens),
            "hand_tote_penetration_substeps": int(ph_tote_pens),
            "min_rim_clearance_mm": (
                wqp._nullable_float(
                    (float(np.min(obj_arr[:, 2])) - rim_top_z_m) * 1000.0, 4
                )
                if obj_arr is not None
                else None
            ),
            "end_rim_clearance_mm": (
                wqp._nullable_float(
                    (float(obj_arr[-1, 2]) - rim_top_z_m) * 1000.0, 4
                )
                if obj_arr is not None
                else None
            ),
            "end_vial_upright_cosine": (
                wqp._nullable_float(vial_uprights[-1], 6) if vial_uprights else None
            ),
        }
        if pname == "pinch_close":
            ginfo = wqp.evaluate_grasp_dwell(
                pinch_samples,
                required_dwell_substeps=int(grasp_dwell_substeps),
                min_normal_force_n=float(thresholds["s1_min_normal_force_n"]),
            )
            pm["grasp"] = ginfo
            s1_grasp_acquired = bool(ginfo["acquired"])
            if not s1_grasp_acquired:
                s1_skip_reason = "stage1_grasp_not_acquired"
        elif pname == "place" and obj_arr is not None:
            cav1 = wqp.evaluate_vial_in_tote_cavity(
                data.body(vial_bid).xpos,
                data.body(tote_bid).xpos,
                data.body(tote_bid).xmat,
                tote_geom,
                wall_margin_m=float(thresholds["s1_cavity_wall_margin_m"]),
            )
            pm["cavity"] = cav1
            pm["inside_tote_cavity"] = bool(cav1["inside_cavity"])
            pm["tote_supported"] = bool(vial_tote_support[-1]) if vial_tote_support else False
            pm["hand_released"] = bool(vial_released[-1]) if vial_released else False
            pm["base_height_error_mm"] = wqp._nullable_float(
                abs(float(obj_arr[-1, 2]) - tote_floor_z_m) * 1000.0, 4
            )
        s1_phase_metrics[pname] = pm
        if aborted:
            s1_skip_reason = "nonfinite_state"

    s1_completed = bool(nan_free and s1_skip_reason is None and s1_grasp_acquired)

    # --- Stage 2 execution (continuous zero-reset loaded 1.42 kg tote lift & shift) ---
    s2_grasp_acquired = False
    s2_skip_reason: str | None = None if s1_completed else (s1_skip_reason or "stage1_failed")
    s2_phase_metrics: dict[str, dict[str, Any]] = {}
    peak_hand_tote_n = 0.0
    final_vial_positions_settle: list[np.ndarray] = []
    final_vial_tote_support: list[bool] = []

    for pname in bq.BIMANUAL_TOTE_PHASE_NAMES:
        n_steps = int(workflow.s2_phase_steps[pname])
        if s2_skip_reason is not None:
            s2_phase_metrics[pname] = {"status": "skipped", "skip_reason": s2_skip_reason}
            continue
        contacts_trace: list[bq.BimanualToteContactSnapshot] = []
        tote_positions: list[np.ndarray] = []
        base_corner_clrs: list[float] = []
        tote_uprights: list[float] = []
        vial_uprights_s2: list[float] = []
        ph_pens = 0
        aborted = False

        for _ in range(n_steps):
            ctrl, _ = workflow.step_at(model, data, global_ctrl_step, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
            for _ in range(int(frame_skip)):
                mujoco.mj_step(model, data)
                actual_substeps += 1
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                snap = bq.collect_bimanual_tote_contacts(
                    model,
                    data,
                    right_hand_ids=r_hand_ids,
                    left_hand_ids=l_hand_ids,
                    tote_body_id=tote_bid,
                    table_body_id=table_bid,
                    force_buf=fbuf,
                )
                if not snap.finite:
                    nan_free = False
                    aborted = True
                    break
                peak_hand_tote_n = max(
                    peak_hand_tote_n,
                    float(snap.right_hand_tote_force_n),
                    float(snap.left_hand_tote_force_n),
                )
                clr = wqp.compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                if int(clr["penetration_count"]) > 0:
                    ph_pens += 1
                    total_hand_table_pens += 1
                contacts_trace.append(snap)
                tote_positions.append(data.body(tote_bid).xpos.copy())
                c_clr = bq.compute_tote_base_corner_clearance_mm(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    base_geom_id=tote_base_gid,
                )
                if c_clr is not None:
                    base_corner_clrs.append(float(c_clr))
                tote_uprights.append(float(data.body(tote_bid).xmat[8]))
                vial_uprights_s2.append(float(data.body(vial_bid).xmat[8]))
                if pname == "settle":
                    final_vial_positions_settle.append(data.body(vial_bid).xpos.copy())
                    vsnap = wqp.collect_pick_place_contacts(model, data)
                    vtf, vtfin = wqp._positive_normal_force(vsnap.vial_tote)
                    final_vial_tote_support.append(bool(vtfin and vtf >= 1e-5))
            if aborted:
                break

            bi = workflow.last_balance_info
            min_com_z_m = min(min_com_z_m, float(bi["com_z_m"]))
            max_pelvis_tilt_deg = max(max_pelvis_tilt_deg, float(bi["pelvis_tilt_deg"]))
            rc, lc, con_fin = sbq.compute_foot_floor_contact_forces(
                model, data, force_buf=fbuf
            )
            if not con_fin:
                nan_free = False
                aborted = True
                break
            if global_ctrl_step >= 10:
                post_settle_steps += 1
                if rc >= 20.0 and lc >= 20.0:
                    bilateral_support_steps += 1
            global_ctrl_step += 1

        dwell_info = bq.evaluate_bilateral_grasp_dwell(
            contacts_trace,
            required_dwell_substeps=int(grasp_dwell_substeps),
            min_normal_force_n=float(thresholds["s2_min_normal_force_n"]),
        )
        n_sub = len(contacts_trace)
        ret_ratio = (
            round(float(dwell_info["qualified_substeps"]) / float(n_sub), 6)
            if n_sub
            else None
        )
        air_sub = sum(1 for s in contacts_trace if float(s.tote_table_force_n) < 1e-4)
        air_ratio = round(float(air_sub) / float(n_sub), 6) if n_sub else None
        end_snap = contacts_trace[-1] if contacts_trace else None
        end_bilat = bool(
            end_snap is not None
            and end_snap.finite
            and float(end_snap.right_hand_tote_force_n)
            >= float(thresholds["s2_min_normal_force_n"])
            and float(end_snap.left_hand_tote_force_n)
            >= float(thresholds["s2_min_normal_force_n"])
        )
        end_tbl_sup = bool(
            end_snap is not None
            and end_snap.finite
            and float(end_snap.tote_table_force_n) >= 1.0
        )
        end_rel = bool(
            end_snap is not None
            and end_snap.finite
            and float(end_snap.right_hand_tote_force_n) < 1e-4
            and float(end_snap.left_hand_tote_force_n) < 1e-4
        )
        pos_arr = np.asarray(tote_positions, dtype=np.float64) if tote_positions else None
        dz_mm = (
            (pos_arr[:, 2] - float(initial_tote[2])) * 1000.0
            if pos_arr is not None
            else None
        )
        pm2: dict[str, Any] = {
            "status": "failed_nonfinite" if aborted else "completed",
            "hand_table_penetration_substeps": int(ph_pens),
            "bilateral_grasp": dwell_info,
            "bilateral_retention_ratio": ret_ratio,
            "end_bilateral_retained": end_bilat,
            "airborne_ratio": air_ratio,
            "end_tote_table_supported": end_tbl_sup,
            "end_both_hands_released": end_rel,
            "min_lift_clearance_mm": (
                wqp._nullable_float(float(np.min(dz_mm)), 4) if dz_mm is not None else None
            ),
            "max_lift_clearance_mm": (
                wqp._nullable_float(float(np.max(dz_mm)), 4) if dz_mm is not None else None
            ),
            "end_lift_clearance_mm": (
                wqp._nullable_float(float(dz_mm[-1]), 4) if dz_mm is not None else None
            ),
            "min_base_corner_clearance_mm": (
                wqp._nullable_float(min(base_corner_clrs), 4) if base_corner_clrs else None
            ),
            "end_lateral_shift_x_mm": (
                wqp._nullable_float(
                    float(pos_arr[-1, 0] - initial_tote[0]) * 1000.0, 4
                )
                if pos_arr is not None
                else None
            ),
            "end_base_height_error_mm": (
                wqp._nullable_float(
                    abs(float(pos_arr[-1, 2] - initial_tote[2])) * 1000.0, 4
                )
                if pos_arr is not None
                else None
            ),
            "min_tote_upright_cosine": (
                wqp._nullable_float(min(tote_uprights), 6) if tote_uprights else None
            ),
            "end_tote_upright_cosine": (
                wqp._nullable_float(tote_uprights[-1], 6) if tote_uprights else None
            ),
            "min_vial_upright_cosine": (
                wqp._nullable_float(min(vial_uprights_s2), 6) if vial_uprights_s2 else None
            ),
            "end_vial_upright_cosine": (
                wqp._nullable_float(vial_uprights_s2[-1], 6) if vial_uprights_s2 else None
            ),
        }
        if pname == "settle" and pos_arr is not None:
            speeds = wqp._speed_rows(pos_arr, dt_s)
            assert speeds is not None
            settle_dwell = 0
            for idx in range(n_sub - 1, -1, -1):
                s_i = contacts_trace[idx]
                if not (
                    s_i.finite
                    and float(s_i.tote_table_force_n) >= 1.0
                    and float(s_i.right_hand_tote_force_n) < 1e-4
                    and float(s_i.left_hand_tote_force_n) < 1e-4
                    and math.isfinite(float(speeds[idx]))
                    and float(speeds[idx])
                    <= float(thresholds["s2_max_settling_speed_mps"])
                ):
                    break
                settle_dwell += 1
            pm2["end_settling_speed_mps"] = wqp._nullable_float(float(speeds[-1]), 6)
            pm2["settled_dwell_substeps"] = int(settle_dwell)
        s2_phase_metrics[pname] = pm2
        if aborted:
            s2_skip_reason = "nonfinite_state"
            continue
        if pname == "grasp_close":
            s2_grasp_acquired = bool(dwell_info["acquired"])
            if not s2_grasp_acquired:
                s2_skip_reason = "stage2_bilateral_grasp_not_acquired"

    bal_report, bal_failures = _evaluate_balance_trace(
        model=model,
        data=data,
        stand_balance=workflow.stage1.stand_balance,
        min_com_z_m=min_com_z_m,
        max_pelvis_tilt_deg=max_pelvis_tilt_deg,
        post_settle_steps=post_settle_steps,
        bilateral_support_steps=bilateral_support_steps,
        actual_substeps=actual_substeps,
        push_applied_substeps=0,
        push_vec=np.zeros(3, dtype=np.float64),
        push_start_s=0.0,
        push_duration_s=0.0,
        nan_free=nan_free,
        thresholds=bal_thresholds,
    )

    final_vial_cavity = (
        wqp.evaluate_vial_in_tote_cavity(
            data.body(vial_bid).xpos,
            data.body(tote_bid).xpos,
            data.body(tote_bid).xmat,
            tote_geom,
            wall_margin_m=float(thresholds["final_vial_cavity_wall_margin_m"]),
        )
        if nan_free
        else None
    )
    final_vial_upright = float(data.body(vial_bid).xmat[8]) if nan_free else None
    final_tote_upright = float(data.body(tote_bid).xmat[8]) if nan_free else None
    final_vial_speed: float | None = None
    if final_vial_positions_settle:
        v_arr = np.asarray(final_vial_positions_settle, dtype=np.float64)
        v_spds = wqp._speed_rows(v_arr, dt_s)
        if v_spds is not None and len(v_spds) > 0:
            final_vial_speed = float(v_spds[-1])
    final_vial_supported = (
        bool(final_vial_tote_support[-1]) if final_vial_tote_support else False
    )

    completed = bool(
        nan_free
        and s1_completed
        and s2_skip_reason is None
        and s2_grasp_acquired
    )
    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not s1_grasp_acquired:
        failure_reasons.append("stage1_grasp_not_acquired")
    if s1_completed:
        s1_li = s1_phase_metrics["lift"]
        if (
            s1_li.get("end_rim_clearance_mm") is None
            or float(s1_li["end_rim_clearance_mm"])
            < float(thresholds["s1_min_lift_rim_clearance_m"]) * 1000.0
        ):
            failure_reasons.append("stage1_lift_rim_clearance_below_threshold")
        s1_tr = s1_phase_metrics["transport"]
        if (
            s1_tr.get("min_rim_clearance_mm") is None
            or float(s1_tr["min_rim_clearance_mm"])
            < float(thresholds["s1_min_transport_rim_clearance_m"]) * 1000.0
        ):
            failure_reasons.append("stage1_transport_rim_clearance_below_threshold")
        s1_pl = s1_phase_metrics["place"]
        if s1_pl.get("inside_tote_cavity") is not True:
            failure_reasons.append("stage1_place_outside_tote_cavity")
        if (
            s1_pl.get("end_vial_upright_cosine") is None
            or float(s1_pl["end_vial_upright_cosine"])
            < float(thresholds["s1_min_upright_cosine"])
        ):
            failure_reasons.append("stage1_place_vial_upright_below_threshold")
        s1_z_err = s1_pl.get("base_height_error_mm")
        if (
            s1_z_err is None
            or float(s1_z_err) > float(thresholds["s1_max_base_height_error_m"]) * 1000.0
        ):
            failure_reasons.append("stage1_place_base_height_error_above_threshold")
        if s1_pl.get("tote_supported") is not True:
            failure_reasons.append("stage1_place_tote_support_missing")
        if s1_pl.get("hand_released") is not True:
            failure_reasons.append("stage1_place_hand_not_released")
        if s1_max_tote_disp_mm > float(thresholds["s1_max_tote_displacement_m"]) * 1000.0:
            failure_reasons.append("stage1_tote_displacement_above_threshold")
        if s1_hand_tote_pens > 0:
            failure_reasons.append("stage1_hand_tote_penetration")
    if not s2_grasp_acquired:
        failure_reasons.append("stage2_bilateral_grasp_not_acquired")
    if total_hand_table_pens > 0:
        failure_reasons.append("hand_table_penetration")

    if completed:
        s2_li = s2_phase_metrics["lift"]
        if (
            s2_li.get("end_lift_clearance_mm") is None
            or float(s2_li["end_lift_clearance_mm"])
            < float(thresholds["s2_min_lift_end_clearance_mm"])
        ):
            failure_reasons.append("stage2_lift_end_clearance_below_threshold")
        if (
            s2_li.get("max_lift_clearance_mm") is None
            or float(s2_li["max_lift_clearance_mm"])
            < float(thresholds["s2_min_lift_peak_clearance_mm"])
        ):
            failure_reasons.append("stage2_lift_peak_clearance_below_threshold")
        if s2_li.get("end_tote_table_supported") is not False:
            failure_reasons.append("stage2_lift_tote_still_table_supported")

        s2_hd = s2_phase_metrics["hold"]
        if (
            s2_hd.get("min_lift_clearance_mm") is None
            or float(s2_hd["min_lift_clearance_mm"])
            < float(thresholds["s2_min_hold_clearance_mm"])
        ):
            failure_reasons.append("stage2_hold_clearance_below_threshold")
        if (
            s2_hd.get("airborne_ratio") is None
            or float(s2_hd["airborne_ratio"])
            < float(thresholds["s2_min_airborne_ratio"])
        ):
            failure_reasons.append("stage2_hold_airborne_ratio_below_threshold")
        if (
            s2_hd.get("min_base_corner_clearance_mm") is None
            or float(s2_hd["min_base_corner_clearance_mm"])
            < float(thresholds["s2_min_base_corner_clearance_mm"])
        ):
            failure_reasons.append("stage2_hold_base_corner_clearance_below_threshold")

        s2_sh = s2_phase_metrics["shift"]
        if (
            s2_sh.get("airborne_ratio") is None
            or float(s2_sh["airborne_ratio"])
            < float(thresholds["s2_min_airborne_ratio"])
        ):
            failure_reasons.append("stage2_shift_airborne_ratio_below_threshold")
        if (
            s2_sh.get("min_base_corner_clearance_mm") is None
            or float(s2_sh["min_base_corner_clearance_mm"])
            < float(thresholds["s2_min_base_corner_clearance_mm"])
        ):
            failure_reasons.append("stage2_shift_base_corner_clearance_below_threshold")
        shift_sign = 1.0 if float(tote_lateral_shift_m) >= 0.0 else -1.0
        if float(thresholds["s2_min_lateral_shift_mm"]) > 0.0 and (
            s2_sh.get("end_lateral_shift_x_mm") is None
            or float(s2_sh["end_lateral_shift_x_mm"]) * shift_sign
            < float(thresholds["s2_min_lateral_shift_mm"])
        ):
            failure_reasons.append("stage2_shift_lateral_displacement_below_threshold")

        for pname in ("lift", "hold", "shift"):
            pm2 = s2_phase_metrics[pname]
            if (
                pm2.get("bilateral_retention_ratio") is None
                or float(pm2["bilateral_retention_ratio"])
                < float(thresholds["s2_min_bilateral_retention_ratio"])
            ):
                failure_reasons.append(
                    f"stage2_{pname}_bilateral_retention_below_threshold"
                )
            if pm2.get("end_bilateral_retained") is not True:
                failure_reasons.append(
                    f"stage2_{pname}_bilateral_grasp_not_retained_at_end"
                )
            if (
                pm2.get("min_tote_upright_cosine") is None
                or float(pm2["min_tote_upright_cosine"])
                < float(thresholds["s2_min_transport_upright_cosine"])
            ):
                failure_reasons.append(f"stage2_{pname}_tote_upright_below_threshold")

        s2_se = s2_phase_metrics["settle"]
        if s2_se.get("end_tote_table_supported") is not True:
            failure_reasons.append("stage2_settle_tote_table_support_not_confirmed")
        if s2_se.get("end_both_hands_released") is not True:
            failure_reasons.append("stage2_settle_hands_release_not_confirmed")
        if (
            s2_se.get("end_tote_upright_cosine") is None
            or float(s2_se["end_tote_upright_cosine"])
            < float(thresholds["s2_min_settle_upright_cosine"])
        ):
            failure_reasons.append("stage2_settle_tote_upright_below_threshold")
        if (
            s2_se.get("end_base_height_error_mm") is None
            or float(s2_se["end_base_height_error_mm"])
            > float(thresholds["s2_max_settle_base_height_error_mm"])
        ):
            failure_reasons.append("stage2_settle_base_height_error_above_threshold")
        if float(thresholds["s2_min_lateral_shift_mm"]) > 0.0 and (
            s2_se.get("end_lateral_shift_x_mm") is None
            or float(s2_se["end_lateral_shift_x_mm"]) * shift_sign
            < float(thresholds["s2_min_lateral_shift_mm"])
        ):
            failure_reasons.append("stage2_settle_lateral_shift_below_threshold")
        if (
            s2_se.get("end_settling_speed_mps") is None
            or float(s2_se["end_settling_speed_mps"])
            > float(thresholds["s2_max_settling_speed_mps"])
        ):
            failure_reasons.append("stage2_settle_speed_above_threshold")
        if int(s2_se.get("settled_dwell_substeps") or 0) < int(
            thresholds["s2_settle_dwell_substeps"]
        ):
            failure_reasons.append("stage2_settle_dwell_below_threshold")

        # Final post-placement interior vial gates (free dynamic 0.22 kg vial riding inside!).
        if final_vial_cavity is None or final_vial_cavity.get("inside_cavity") is not True:
            failure_reasons.append("final_vial_outside_tote_cavity")
        if (
            final_vial_upright is None
            or final_vial_upright < float(thresholds["final_vial_min_upright_cosine"])
        ):
            failure_reasons.append("final_vial_upright_below_threshold")
        if not final_vial_supported:
            failure_reasons.append("final_vial_tote_support_missing")
        if (
            final_vial_speed is None
            or final_vial_speed > float(thresholds["final_vial_max_settling_speed_mps"])
        ):
            failure_reasons.append("final_vial_settling_speed_above_threshold")

    for bf in bal_failures:
        if bf not in failure_reasons:
            failure_reasons.append(bf)
    if not completed and not failure_reasons:
        failure_reasons.append("chained_workflow_incomplete")

    passed = bool(completed and nan_free and bal_report["passed"] and not failure_reasons)
    s2_li = s2_phase_metrics.get("lift", {})
    s2_hd = s2_phase_metrics.get("hold", {})
    s2_sh = s2_phase_metrics.get("shift", {})
    s2_se = s2_phase_metrics.get("settle", {})
    return {
        "schema": UNWELDED_CHAINED_WORKFLOW_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 continuous unbroken 2-stage unwelded "
            "manipulation workflow (0.22 kg dynamic vial-into-tote insertion -> smooth "
            "zero-reset transition into bilateral 1.42 kg loaded tote lift, shift, lower, "
            "and settle under pelvis_weld_stand=False and dynamic_props=True)."
        ),
        "trial_name": str(trial_name),
        "completed": bool(completed),
        "passed": bool(passed),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "actual_substeps": int(actual_substeps),
        "sim_time_s": wqp._nullable_float(float(actual_substeps) * dt_s, 6),
        "physics_timestep_s": wqp._nullable_float(dt_s, 9),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "dynamic_props": True,
            "attachment_or_object_qpos_rewrite_used": False,
            "zero_simulation_reset_between_stages": True,
            "zero_moving_object_oracle": True,
            "tote_pos_m": [round(float(x), 4) for x in CHAINED_TOTE_POS],
            "vial_mass_kg": round(vial_mass_kg, 4),
            "tote_mass_kg": round(tote_mass_kg, 4),
            "loaded_tote_total_mass_kg": round(loaded_mass_kg, 4),
            "actuator_count": int(model.nu),
        },
        "thresholds": thresholds,
        "summary": {
            "stage1_grasp_acquired": bool(s1_grasp_acquired),
            "stage1_place_inside_cavity": bool(
                s1_phase_metrics.get("place", {}).get("inside_tote_cavity", False)
            ),
            "stage1_place_vial_upright_cosine": s1_phase_metrics.get("place", {}).get(
                "end_vial_upright_cosine"
            ),
            "stage1_max_tote_displacement_mm": round(s1_max_tote_disp_mm, 4),
            "stage1_hand_tote_penetration_substeps": int(s1_hand_tote_pens),
            "stage2_bilateral_grasp_acquired": bool(s2_grasp_acquired),
            "stage2_lift_end_clearance_mm": s2_li.get("end_lift_clearance_mm"),
            "stage2_lift_peak_clearance_mm": s2_li.get("max_lift_clearance_mm"),
            "stage2_hold_airborne_ratio": s2_hd.get("airborne_ratio"),
            "stage2_hold_min_base_corner_clearance_mm": s2_hd.get(
                "min_base_corner_clearance_mm"
            ),
            "stage2_shift_airborne_ratio": s2_sh.get("airborne_ratio"),
            "stage2_shift_min_base_corner_clearance_mm": s2_sh.get(
                "min_base_corner_clearance_mm"
            ),
            "stage2_shift_end_lateral_x_mm": s2_sh.get("end_lateral_shift_x_mm"),
            "stage2_settle_end_lateral_x_mm": s2_se.get("end_lateral_shift_x_mm"),
            "stage2_settle_tote_upright_cosine": s2_se.get("end_tote_upright_cosine"),
            "stage2_settle_both_hands_released": s2_se.get("end_both_hands_released"),
            "stage2_settle_dwell_substeps": s2_se.get("settled_dwell_substeps"),
            "final_tote_upright_cosine": (
                wqp._nullable_float(final_tote_upright, 6)
                if final_tote_upright is not None
                else None
            ),
            "final_vial_upright_cosine": (
                wqp._nullable_float(final_vial_upright, 6)
                if final_vial_upright is not None
                else None
            ),
            "final_vial_inside_cavity": (
                bool(final_vial_cavity["inside_cavity"])
                if final_vial_cavity is not None
                else False
            ),
            "final_vial_tote_supported": bool(final_vial_supported),
            "final_vial_settling_speed_mps": (
                wqp._nullable_float(final_vial_speed, 6)
                if final_vial_speed is not None
                else None
            ),
            "peak_stage2_hand_tote_force_n": round(peak_hand_tote_n, 4),
            "total_hand_table_penetration_substeps": int(total_hand_table_pens),
        },
        "final_vial_cavity": final_vial_cavity,
        "balance": bal_report,
        "stage1_phases": s1_phase_metrics,
        "stage2_phases": s2_phase_metrics,
    }


def run_unwelded_chained_workflow_suite() -> dict[str, Any]:
    """Run nominal continuous chained loaded-tote workflow plus truncated-stage fail-closed checks."""
    nominal = run_unwelded_chained_workflow_harness(
        trial_name="nominal_chained_loaded_tote_shift"
    )
    fail_s1 = run_unwelded_chained_workflow_harness(
        s1_phase_steps={"pinch_close": 10},
        trial_name="fail_closed_truncated_stage1_grasp",
    )
    fail_s2 = run_unwelded_chained_workflow_harness(
        s2_phase_steps={"grasp_close": 10},
        trial_name="fail_closed_truncated_stage2_grasp",
    )
    checks = {
        "nominal_chained_loaded_tote_shift": bool(nominal["passed"]),
        "fail_closed_truncated_stage1_grasp": bool(
            (not fail_s1["passed"])
            and fail_s1["nan_free"]
            and fail_s1["failure_reason"] is not None
        ),
        "fail_closed_truncated_stage2_grasp": bool(
            (not fail_s2["passed"])
            and fail_s2["nan_free"]
            and fail_s2["failure_reason"] is not None
        ),
    }
    failure_reasons = [
        f"chained_suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    passed = bool(all(checks.values()) and not failure_reasons)
    return {
        "schema": UNWELDED_CHAINED_WORKFLOW_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 continuous unwelded multi-object chained "
            "workflow suite (nominal 0.22 kg vial-to-tote -> 1.42 kg loaded tote shift "
            "plus truncated Stage 1 and Stage 2 fail-closed checks)."
        ),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "trials": {
            "nominal_chained_loaded_tote_shift": nominal,
            "fail_closed_truncated_stage1_grasp": fail_s1,
            "fail_closed_truncated_stage2_grasp": fail_s2,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "pick_place",
            "vial_to_tote",
            "bimanual_tote",
            "suite",
            "gauntlet",
            "chained",
            "chained_suite",
        ),
        default="suite",
    )
    parser.add_argument("--lateral-shift-m", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "pick_place":
        payload = run_unwelded_pick_place_harness()
    elif args.mode == "vial_to_tote":
        payload = run_unwelded_vial_to_tote_harness()
    elif args.mode == "bimanual_tote":
        payload = run_unwelded_bimanual_tote_harness(
            lateral_shift_m=float(args.lateral_shift_m)
        )
    elif args.mode == "gauntlet":
        payload = run_unwelded_perturbation_gauntlet()
    elif args.mode == "chained":
        payload = run_unwelded_chained_workflow_harness()
    elif args.mode == "chained_suite":
        payload = run_unwelded_chained_workflow_suite()
    else:
        payload = run_unwelded_manipulation_suite()

    text = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="ascii")
    print(text, end="")
    return 0 if payload.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
