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

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        *,
        com_y_offset_m: float = DEFAULT_UNWELDED_BIMANUAL_COM_Y_OFFSET_M,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, topology, **kwargs)
        d_init = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, d_init, 0)
        mujoco.mj_forward(model, d_init)

        self.stand_balance = sbq.UnweldedStandBalanceController(
            model, topology, data_ref=d_init
        )
        self._target_com_y_offset_m = float(com_y_offset_m)
        self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_COM_Y_RAMP_START_M)
        self.stand_balance.reset(0.05, float(d_init.time))

        leg_ind, leg_musc, leg_musc_set = _extract_leg_partition(
            model, topology, d_init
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
        self.ijnt = self.ijnt[up_mask]
        self.prox_musc = np.array(
            [int(i) for i in self.prox_musc if int(i) not in leg_musc_set],
            dtype=np.int32,
        )
        self._calm_kp_p = float(self.CALM_KP_P)
        self._calm_kd_p = float(self.CALM_KD_P)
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
    ) -> UnweldedPickPlaceStepper:
        inst = super().for_vial_to_tote(
            model,
            topology,
            data,
            initial_vial=initial_vial,
            place_object=place_object,
            q_start=q_start,
            lift_height_m=lift_height_m,
            phase_steps=phase_steps,
            tabletop_z=tabletop_z,
            reactive_grasp=reactive_grasp,
        )
        if not isinstance(inst, UnweldedPickPlaceStepper):
            raise TypeError(f"Expected UnweldedPickPlaceStepper, got {type(inst).__name__}")
        inst._target_com_y_offset_m = float(com_y_offset_m)
        return inst

    def reset_state(self, start_time: float = 0.0) -> None:
        self.stand_balance.COM_Y_OFFSET_M = float(UNWELDED_COM_Y_RAMP_START_M)
        self.stand_balance.kd[:] = self._base_leg_kd
        self.kd_null[:] = self._base_kd_null
        self._calm_kp_p = float(self.CALM_KP_P)
        self._calm_kd_p = float(self.CALM_KD_P)
        self.stand_balance.reset(0.05, start_time=float(start_time))
        self.ap.fill(0.05)
        self.iti.fill(0.0)
        self.ijnt.fill(0.0)
        self.ipos.fill(0.0)
        self.iori.fill(0.0)
        self._pre_keep = None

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

        if phase_name == "lift":
            a_kd = min(1.0, float(step + 1) / 30.0)
            self.stand_balance.kd[:] = self._base_leg_kd * (
                (1.0 - a_kd) + a_kd * self.HOLD_LEG_KD_SCALE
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
            self._calm_kp_p = (1.0 - b) * float(self.CALM_KP_P) + b * float(self.HOLD_CALM_KP_P)
            self._calm_kd_p = (1.0 - b) * float(self.CALM_KD_P) + b * float(self.HOLD_CALM_KD_P)
        elif phase_name == "hold":
            self.stand_balance.kd[:] = self._base_leg_kd * self.HOLD_LEG_KD_SCALE
            self._calm_kp_p = float(self.HOLD_CALM_KP_P)
            self._calm_kd_p = float(self.HOLD_CALM_KD_P)
        elif phase_name == "transport":
            a_kd = min(1.0, float(step + 1) / 30.0)
            self.stand_balance.kd[:] = self._base_leg_kd * (
                (1.0 - a_kd) * self.HOLD_LEG_KD_SCALE + a_kd
            )
            b = min(1.0, float(step + 1) / 25.0)
            self._calm_kp_p = (1.0 - b) * float(self.HOLD_CALM_KP_P) + b * float(self.CALM_KP_P)
            self._calm_kd_p = (1.0 - b) * float(self.HOLD_CALM_KD_P) + b * float(self.CALM_KD_P)
        else:
            self.stand_balance.kd[:] = self._base_leg_kd
            self._calm_kp_p = float(self.CALM_KP_P)
            self._calm_kd_p = float(self.CALM_KD_P)

        self.kd_null[:] = self._base_kd_null * (
            self.HOLD_KD_NULL_SCALE if phase_name == "hold" else 1.0
        )

        u_leg, bal_info = self.stand_balance.compute_ctrl(model, data)
        self.last_balance_info = bal_info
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
        sq_th_n = float(squeeze_gain_n)
        sq_ix_n = sq_th_n if squeeze_index_gain_n is None else float(squeeze_index_gain_n)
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
            kp_p = (1.0 - calm_blend) * 2600.0 + calm_blend * self._calm_kp_p
            kd_p = (1.0 - calm_blend) * 230.0 + calm_blend * self._calm_kd_p
            ki_p = (1.0 - calm_blend) * 950.0 + calm_blend * self.CALM_KI_P
            kp_r = (1.0 - wd) * 85.0 + wd * 20.0
            ki_r = (1.0 - wd) * 35.0 + wd * 8.0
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
                kp_n[self.wrist_mask_prox] = (1.0 - wd) * 40.0 + wd * 18.0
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
        ap_prox, _ = wqp.solve_fista_box_qp(
            app * sc[:, None],
            bp * sc,
            a_prev=self.ap[self.prox_musc],
            reg_act=1e-4,
            reg_smooth=reg_sm_prox,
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
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 1.8,
    push_duration_s: float = 0.0,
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

    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        dynamic_props=True,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    _verify_unwelded_scene(model)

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
            "leg_muscle_count": int(len(stepper._leg_musc)),
            "upper_proximal_muscle_count": int(len(stepper.prox_musc)),
            "zero_moving_object_oracle": True,
        },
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

    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        dynamic_props=True,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    _verify_unwelded_scene(model)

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
            "leg_muscle_count": int(len(stepper._leg_musc)),
            "upper_proximal_muscle_count": int(len(stepper.prox_musc)),
            "zero_moving_object_oracle": True,
        },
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("pick_place", "vial_to_tote", "bimanual_tote", "suite"),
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
