#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Continuous zero-reset unwelded walk-to-workbench loco-manipulation (Milestone 20 Track B).

Combines Milestone 20 Track A floating-base 416-muscle dynamic bipedal approach walking
with zero-reset stance handoff (``bind_arrival_stance``) and post-walk unwelded
manipulation (tabletop vial pick-and-place and vial-into-tote cavity insertion) under
``pelvis_weld_stand=False``, ``dynamic_props=True``, zero simulation reset between
stages, zero object welding or ``qpos`` rewrites, zero external stabilizing wrenches,
and fixed ``t = 0`` object targets (zero moving-object pose oracle).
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

from tools.anthro import (  # noqa: E402
    bipedal_step_qp as bsq,
    compose_anthro_scene,
    stand_balance_qp as sbq,
    unwelded_manipulation_qp as umq,
    workbench_reach_qp as wqp,
)

LOCO_MANIP_SCHEMA = "humanoid-robotics/unwelded-loco-manip/1"
LOCO_MANIP_SUITE_SCHEMA = "humanoid-robotics/unwelded-loco-manip-suite/1"

# Workbench placed so a 4-step forward walk (~0.42 m along -Y) arrives cleanly at
# canonical manipulation distance with > 285 mm hand clearance during approach.
LOCO_MANIP_WORKBENCH_POS: tuple[float, float, float] = (-0.025, -0.925, 0.0)
LOCO_MANIP_APPROACH_GOAL_XY: tuple[float, float] = (0.0, -0.345)

STAGE2_PHASE_ORDER: tuple[str, ...] = (
    "hover",
    "pre_grasp",
    "pinch_close",
    "lift",
    "hold",
    "transport",
    "place",
)


def _count_robot_body_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_body_ids: frozenset[int],
    target_body_id: int,
) -> tuple[int, int]:
    """Return ``(contact_count, penetration_count)`` between robot and ``target_body_id``."""
    if target_body_id < 0:
        return 0, 0
    contacts = 0
    penetrations = 0
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        hit = (b1 in robot_body_ids and b2 == target_body_id) or (
            b2 in robot_body_ids and b1 == target_body_id
        )
        if not hit:
            continue
        contacts += 1
        if float(con.dist) < -0.002:
            penetrations += 1
    return contacts, penetrations


def _vial_upright_cosine(data: mujoco.MjData, vial_id: int) -> float:
    xmat = data.body(vial_id).xmat.reshape(3, 3)
    return float(xmat[2, 2])


class UnweldedLocoManipStepper:
    """Single-rollout zero-reset walk-to-workbench + unwelded manipulation controller."""

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        data_t0: mujoco.MjData,
        *,
        task: str = "tabletop",
        num_walk_steps: int = 4,
        walk_stride_scale: float = 0.75,
        walk_recover_steps: int = 160,
        walk_goal_xy_m: tuple[float, float] | None = LOCO_MANIP_APPROACH_GOAL_XY,
        walk_target_yaw_deg: float = 0.0,
        stage2_phase_steps: dict[str, int] | None = None,
        reactive_grasp: bool = True,
        perturbation_hardened: bool = False,
        gravity_scale_gains: bool = False,
        friction_coeff: float | None = None,
    ) -> None:
        if task not in ("tabletop", "vial_to_tote"):
            raise ValueError("task must be 'tabletop' or 'vial_to_tote'")
        self.model = model
        self.topology = topology
        self.task = str(task)
        self.reactive_grasp = bool(reactive_grasp)
        self.perturbation_hardened = bool(perturbation_hardened)
        self.gravity_scale_gains = bool(gravity_scale_gains)
        self.friction_coeff = friction_coeff

        # Capture fixed t = 0 object/workbench targets once (zero moving-object oracle).
        self.initial_vial = data_t0.body("prop_calibration_vial").xpos.copy()
        self.initial_tote = data_t0.body("tote_calibration_tote").xpos.copy()
        self.tote_geometry = wqp.inspect_tote_cavity_geometry(model, data_t0)
        if self.task == "tabletop":
            self.lift_height_m = 0.08
            targets = wqp.build_pick_place_targets(
                self.initial_vial,
                data_t0.site("prop_cap_top_site").xpos,
                data_t0.site("prop_grasp_grip_site").xpos,
                data_t0.site("workbench_prop_zone_site").xpos,
                lift_height_m=self.lift_height_m,
            )
            self.place_object = targets["place_object"].copy()
            self.transport_object = targets["transport_object"].copy()
            default_steps = dict(wqp.WorkbenchPickPlaceStepper.DEFAULT_PHASE_STEPS)
        else:
            self.lift_height_m = float(
                wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M
            )
            tote_center = np.asarray(
                self.tote_geometry["interior_center_world_m"], dtype=np.float64
            )
            tote_floor_z = float(self.tote_geometry["interior_floor_z_m"])
            self.place_object = np.array(
                [tote_center[0], tote_center[1], tote_floor_z], dtype=np.float64
            )
            self.transport_object = np.array(
                [
                    tote_center[0],
                    tote_center[1],
                    float(self.initial_vial[2]) + self.lift_height_m,
                ],
                dtype=np.float64,
            )
            default_steps = dict(wqp.WorkbenchPickPlaceStepper.VIAL_TO_TOTE_PHASE_STEPS)

        self.stage2_phase_steps = dict(default_steps)
        if stage2_phase_steps is not None:
            self.stage2_phase_steps.update(
                {str(k): int(v) for k, v in stage2_phase_steps.items()}
            )

        self.walk_ctrl = bsq.UnweldedBipedalStepController(
            model,
            topology,
            data_ref=data_t0,
            num_steps=int(num_walk_steps),
            stride_scale=float(walk_stride_scale),
            recover_steps=int(walk_recover_steps),
            heading_frame=True,
            preserve_stance_width=True,
            target_stance_width_m=0.155,
            target_yaw_deg=float(walk_target_yaw_deg),
            goal_xy_m=walk_goal_xy_m,
            gravity_scale_gains=bool(gravity_scale_gains),
            friction_coeff=friction_coeff,
        )
        self.walk_steps = int(self.walk_ctrl.total_steps)
        self.stage2_steps = sum(
            int(self.stage2_phase_steps[p]) for p in STAGE2_PHASE_ORDER
        )
        self.total_steps = self.walk_steps + self.stage2_steps

        self.stage2: umq.UnweldedPickPlaceStepper | None = None
        self.handoff_info: dict[str, Any] | None = None
        # Closed-loop neutral-thumb PD hold during the 8.9 s approach walk keeps
        # the passive left thumb saddle/MP joints (cmc_flexion_l, cmc_abduction_l,
        # mp_flexion_l) near canonical 0.0 rad instead of drifting into backward
        # hyper-extension before Stage 2 opposition begins.
        self._thumb_hold_jnts: dict[str, tuple[int, int]] = {}
        for jn in ("cmc_flexion_l", "cmc_abduction_l", "mp_flexion_l"):
            if jn in topology.name_to_ind:
                idx = topology.name_to_ind[jn]
                self._thumb_hold_jnts[jn] = (
                    int(topology.ind_qposadr[idx]),
                    int(topology.ind_dofadr[idx]),
                )
        self._thumb_hold_acts: dict[str, int] = {}
        for mname in ("OP_l", "EPB_l", "EPL_l", "APL_l", "FPL_l"):
            aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, mname))
            if 0 <= aid < wqp.ANTHRO_NU:
                self._thumb_hold_acts[mname] = aid
        self.last_info: dict[str, Any] = self._build_initial_info(data_t0)

    def _build_initial_info(self, data: mujoco.MjData) -> dict[str, Any]:
        return {
            "stage": "approach_walk",
            "phase": "init",
            "step_index": 0,
            "completed_walk_steps": 0,
            "stance_width_mm": 170.0,
            "pelvis_yaw_deg": 0.0,
            "pelvis_tilt_deg": sbq.compute_pelvis_tilt_deg(
                data, self.walk_ctrl.pelvis_id
            ),
            "com_z_m": float(data.body(self.walk_ctrl.full_body_id).subtree_com[2]),
            "forward_progress_m": 0.0,
            "handoff_complete": False,
            "grasp_retained": False,
            "thumb_force_n": 0.0,
            "index_force_n": 0.0,
            "r_foot_sensor_n": 0.0,
            "l_foot_sensor_n": 0.0,
        }

    def reset(self, tonic: float = 0.05, data: mujoco.MjData | None = None) -> None:
        self.walk_ctrl.reset(tonic=tonic, data=data)
        self.stage2 = None
        self.handoff_info = None
        if data is not None:
            self.last_info = self._build_initial_info(data)

    def stage_and_phase_at(self, global_ctrl_step: int) -> tuple[str, str, int, int]:
        """Return ``(stage_name, phase_name, local_step, phase_n_steps)``."""
        g = max(0, int(global_ctrl_step))
        if g < self.walk_steps:
            _, ps, loc = self.walk_ctrl.phase_info_at(g)
            return "approach_walk", ps.name, int(loc), int(ps.n_steps)
        s2_step = g - self.walk_steps
        cursor = 0
        for pname in STAGE2_PHASE_ORDER:
            n_st = int(self.stage2_phase_steps[pname])
            if s2_step < cursor + n_st:
                return "post_walk_manip", pname, int(s2_step - cursor), n_st
            cursor += n_st
        last_p = STAGE2_PHASE_ORDER[-1]
        last_n = int(self.stage2_phase_steps[last_p])
        return "post_walk_manip", last_p, max(0, last_n - 1), last_n

    def _perform_handoff(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        mujoco.mj_subtreeVel(model, data)
        pel_pos = data.body(self.walk_ctrl.pelvis_id).xpos.copy()
        yaw_rad = sbq.compute_pelvis_yaw_rad(
            data, self.walk_ctrl.pelvis_id, self.walk_ctrl._r_pelvis_init
        )
        _, _r_xy, _l_xy, width_m, stagger_m = (
            self.walk_ctrl.compute_foot_centroids_and_width(data, yaw_rad)
        )
        com_speed = float(wqp._det_norm(data.subtree_linvel[self.walk_ctrl.full_body_id]))
        tilt_deg = sbq.compute_pelvis_tilt_deg(data, self.walk_ctrl.pelvis_id)

        # Keep yaw_rad adjustment for genuine turns (> 2 deg); straight approaches
        # preserve canonical tabletop orientation framing.
        eff_yaw = float(yaw_rad) if abs(math.degrees(yaw_rad)) > 2.0 else 0.0
        if self.task == "tabletop":
            self.stage2 = umq.UnweldedPickPlaceStepper(
                model,
                self.topology,
                initial_vial=self.initial_vial,
                place_object=self.place_object,
                q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
                lift_height_m=self.lift_height_m,
                phase_steps=self.stage2_phase_steps,
                tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                reactive_grasp=self.reactive_grasp,
                perturbation_hardened=self.perturbation_hardened,
                arrival_data=data,
                arrival_yaw_rad=eff_yaw,
                gravity_scale_gains=self.gravity_scale_gains,
                friction_coeff=self.friction_coeff,
            )
        else:
            self.stage2 = umq.UnweldedPickPlaceStepper.for_vial_to_tote(
                model,
                self.topology,
                data,
                initial_vial=self.initial_vial,
                place_object=self.place_object,
                q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
                lift_height_m=self.lift_height_m,
                phase_steps=self.stage2_phase_steps,
                tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                reactive_grasp=self.reactive_grasp,
                perturbation_hardened=self.perturbation_hardened,
                arrival_data=data,
                arrival_yaw_rad=eff_yaw,
                gravity_scale_gains=self.gravity_scale_gains,
                friction_coeff=self.friction_coeff,
            )
        self.stage2.ap[: wqp.ANTHRO_NU] = np.clip(data.act[: wqp.ANTHRO_NU], 0.0, 1.0)
        self.handoff_info = {
            "handoff_ctrl_step": int(self.walk_steps),
            "handoff_sim_time_s": round(float(data.time), 5),
            "arrived_pelvis_xy_m": [round(float(pel_pos[0]), 5), round(float(pel_pos[1]), 5)],
            "arrived_yaw_deg": round(float(math.degrees(yaw_rad)), 3),
            "applied_yaw_rotation_deg": round(float(math.degrees(eff_yaw)), 3),
            "arrived_stance_width_mm": round(float(width_m * 1000.0), 3),
            "arrived_foot_stagger_mm": round(float(stagger_m * 1000.0), 3),
            "arrived_com_speed_mps": round(float(com_speed), 5),
            "arrived_pelvis_tilt_deg": round(float(tilt_deg), 4),
            "ik_hover_err_mm": round(
                float(self.stage2.ik_by_name["hover"]["max_target_error_mm"]), 3
            ),
            "ik_pinch_err_mm": round(
                float(self.stage2.ik_by_name["pinch_close"]["max_target_error_mm"]), 3
            ),
            "ik_place_err_mm": round(
                float(self.stage2.ik_by_name["place"]["max_target_error_mm"]), 3
            ),
        }

    def capture_state(self) -> dict[str, Any]:
        """Snapshot full mutable state across Stage 1 and Stage 2 for SimHistory parity."""
        s2_state = None
        if self.stage2 is not None:
            s2_state = {
                "stage2_ref": self.stage2,
                "ap": self.stage2.ap.copy(),
                "ipos": self.stage2.ipos.copy(),
                "iori": self.stage2.iori.copy(),
                "ijnt": self.stage2.ijnt.copy(),
                "iti": self.stage2.iti.copy(),
                "w_h_act": None if self.stage2._w_h_act is None else self.stage2._w_h_act.copy(),
                "q_h_act": None if self.stage2._q_h_act is None else self.stage2._q_h_act.copy(),
                "q_ti_seated": (
                    None
                    if self.stage2._q_ti_seated is None
                    else self.stage2._q_ti_seated.copy()
                ),
                "seated_gap_m": self.stage2._seated_gap_m,
                "ix_contact_steps": int(self.stage2._ix_contact_steps),
                "th_ramp_step": int(self.stage2._th_ramp_step),
                "epl_boost": float(self.stage2._epl_boost),
                "sq_th_boost": float(self.stage2._sq_th_boost),
                "sq_ix_boost": float(getattr(self.stage2, "_sq_ix_boost", 0.0)),
                "bal_a_prev": self.stage2.stand_balance._a_prev.copy(),
                "bal_com_y": float(self.stage2.stand_balance.COM_Y_OFFSET_M),
                "bal_kd": self.stage2.stand_balance.kd.copy(),
                "kd_null": self.stage2.kd_null.copy(),
                "calm_kp_p": float(self.stage2._calm_kp_p),
                "calm_kd_p": float(self.stage2._calm_kd_p),
                "active_phase_name": str(self.stage2._active_phase_name),
                "active_step": int(self.stage2._active_step),
                "last_balance_info": dict(self.stage2.last_balance_info),
            }
        return {
            "walk_state": self.walk_ctrl.capture_state(),
            "handoff_info": None if self.handoff_info is None else dict(self.handoff_info),
            "stage2_state": s2_state,
            "last_info": dict(self.last_info),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore exact mutable state captured by ``capture_state()``."""
        self.walk_ctrl.restore_state(state["walk_state"])
        self.handoff_info = (
            None if state["handoff_info"] is None else dict(state["handoff_info"])
        )
        s2 = state["stage2_state"]
        if s2 is None:
            self.stage2 = None
        else:
            st = s2["stage2_ref"]
            st.ap[:] = s2["ap"]
            st.ipos[:] = s2["ipos"]
            st.iori[:] = s2["iori"]
            st.ijnt[:] = s2["ijnt"]
            st.iti[:] = s2["iti"]
            st._w_h_act = None if s2["w_h_act"] is None else s2["w_h_act"].copy()
            st._q_h_act = None if s2["q_h_act"] is None else s2["q_h_act"].copy()
            st._q_ti_seated = (
                None if s2["q_ti_seated"] is None else s2["q_ti_seated"].copy()
            )
            st._seated_gap_m = s2["seated_gap_m"]
            st._ix_contact_steps = int(s2["ix_contact_steps"])
            st._th_ramp_step = int(s2["th_ramp_step"])
            st._epl_boost = float(s2["epl_boost"])
            st._sq_th_boost = float(s2["sq_th_boost"])
            if hasattr(st, "_sq_ix_boost"):
                st._sq_ix_boost = float(s2["sq_ix_boost"])
            st.stand_balance._a_prev[:] = s2["bal_a_prev"]
            st.stand_balance.COM_Y_OFFSET_M = float(s2["bal_com_y"])
            st.stand_balance.kd[:] = s2["bal_kd"]
            st.kd_null[:] = s2["kd_null"]
            st._calm_kp_p = float(s2["calm_kp_p"])
            st._calm_kd_p = float(s2["calm_kd_p"])
            st._active_phase_name = str(s2["active_phase_name"])
            st._active_step = int(s2["active_step"])
            st.last_balance_info = dict(s2["last_balance_info"])
            self.stage2 = st
        self.last_info = dict(state["last_info"])

    def step_at(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        global_ctrl_step: int,
        dt_ctrl: float = 0.01,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute one continuous control step across approach walk -> zero-reset handoff -> manipulation."""
        stage, pname, local_step, n_steps = self.stage_and_phase_at(global_ctrl_step)
        if stage == "approach_walk":
            u, winfo = self.walk_ctrl.step_at(model, data, global_ctrl_step, dt_ctrl)
            if len(self._thumb_hold_jnts) == 3 and self._thumb_hold_acts:
                u = u.copy()
                qadr_f, vadr_f = self._thumb_hold_jnts["cmc_flexion_l"]
                qadr_a, vadr_a = self._thumb_hold_jnts["cmc_abduction_l"]
                qadr_m, vadr_m = self._thumb_hold_jnts["mp_flexion_l"]
                tf = -1.2 * float(data.qpos[qadr_f]) - 0.15 * float(data.qvel[vadr_f])
                ta = -1.2 * float(data.qpos[qadr_a]) - 0.15 * float(data.qvel[vadr_a])
                tm = -1.2 * float(data.qpos[qadr_m]) - 0.15 * float(data.qvel[vadr_m])
                m_cmd = {
                    "OP_l": 0.05 + max(0.0, tf),
                    "EPB_l": 0.05 + max(0.0, -tf) * 0.7 + max(0.0, -tm) * 0.3,
                    "EPL_l": 0.05 + max(0.0, ta) * 0.8 + max(0.0, -tf) * 0.2,
                    "APL_l": 0.05 + max(0.0, -ta),
                    "FPL_l": 0.05 + max(0.0, tm),
                }
                for mname, val in m_cmd.items():
                    aid = self._thumb_hold_acts.get(mname)
                    if aid is not None:
                        u[aid] = float(np.clip(val, 0.01, 0.35))
            info: dict[str, Any] = {
                "stage": "approach_walk",
                "phase": winfo["step_phase"],
                "step_index": int(winfo["step_index"]),
                "completed_walk_steps": int(winfo["completed_steps"]),
                "stance_width_mm": float(winfo["stance_width_mm"]),
                "pelvis_yaw_deg": float(winfo["pelvis_yaw_deg"]),
                "pelvis_tilt_deg": float(winfo["pelvis_tilt_deg"]),
                "com_z_m": float(winfo["com_z_m"]),
                "forward_progress_m": float(winfo["forward_progress_m"]),
                "handoff_complete": False,
                "grasp_retained": False,
                "thumb_force_n": 0.0,
                "index_force_n": 0.0,
                "r_foot_sensor_n": float(winfo["r_foot_sensor_n"]),
                "l_foot_sensor_n": float(winfo["l_foot_sensor_n"]),
            }
            self.last_info = info
            return u, info

        if self.stage2 is None:
            self._perform_handoff(model, data)
        assert self.stage2 is not None
        u, _ = self.stage2.step_phase(model, data, pname, local_step, n_steps, dt_ctrl)
        binfo = self.stage2.last_balance_info
        yaw_rad = sbq.compute_pelvis_yaw_rad(
            data, self.walk_ctrl.pelvis_id, self.walk_ctrl._r_pelvis_init
        )
        _, _r_xy, _l_xy, width_m, _stagger_m = (
            self.walk_ctrl.compute_foot_centroids_and_width(data, yaw_rad)
        )
        tact = wqp.read_hand_tactile_feedback(
            model,
            data,
            robot_body_ids=self.stage2.robot_body_ids,
            table_body_id=self.stage2.table_body_id,
            thumb_body_id=self.stage2.thumb_body_id,
            index_body_id=self.stage2.index_body_id,
            force_buf=self.stage2._tactile_force_buf,
        )
        pel_pos = data.body(self.walk_ctrl.pelvis_id).xpos
        info = {
            "stage": "post_walk_manip",
            "phase": pname,
            "step_index": int(self.walk_ctrl.num_steps),
            "completed_walk_steps": int(self.walk_ctrl.num_steps),
            "stance_width_mm": round(float(width_m * 1000.0), 3),
            "pelvis_yaw_deg": round(float(math.degrees(yaw_rad)), 3),
            "pelvis_tilt_deg": float(binfo["pelvis_tilt_deg"]),
            "com_z_m": float(binfo["com_z_m"]),
            "forward_progress_m": round(
                float(wqp._det_norm(pel_pos[:2] - self.walk_ctrl.pelvis_init[:2])), 5
            ),
            "handoff_complete": True,
            "grasp_retained": bool(
                tact.thumb_normal_force_n > 1e-5 or tact.index_normal_force_n > 1e-5
            ),
            "thumb_force_n": round(float(tact.thumb_normal_force_n), 3),
            "index_force_n": round(float(tact.index_normal_force_n), 3),
            "r_foot_sensor_n": float(binfo["r_foot_sensor_n"]),
            "l_foot_sensor_n": float(binfo["l_foot_sensor_n"]),
        }
        self.last_info = info
        return u, info


def run_unwelded_loco_manip_harness(
    *,
    task: str = "tabletop",
    num_walk_steps: int = 4,
    walk_stride_scale: float = 0.75,
    walk_recover_steps: int = 160,
    walk_goal_xy_m: tuple[float, float] | None = LOCO_MANIP_APPROACH_GOAL_XY,
    workbench_pos: tuple[float, float, float] = LOCO_MANIP_WORKBENCH_POS,
    stage2_phase_steps: dict[str, int] | None = None,
    reactive_grasp: bool = True,
    perturbation_hardened: bool = False,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 1.85,
    push_duration_s: float = 0.0,
    frame_skip: int = 5,
    trial_name: str = "walk_to_workbench_tabletop_pick_place",
) -> dict[str, Any]:
    """Run unbroken zero-reset walk-to-workbench -> unwelded manipulation verification."""
    if task not in ("tabletop", "vial_to_tote"):
        raise ValueError("task must be 'tabletop' or 'vial_to_tote'")
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    if push_vec.shape != (3,) or not np.all(np.isfinite(push_vec)):
        raise ValueError("push_force_n must be a finite three-vector")

    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        workbench_pos=workbench_pos,
        include_tote=True,
        include_prop=True,
        dynamic_props=True,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    umq._verify_unwelded_scene(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topology = wqp.build_coupling_topology()
    stepper = UnweldedLocoManipStepper(
        model,
        topology,
        data,
        task=task,
        num_walk_steps=num_walk_steps,
        walk_stride_scale=walk_stride_scale,
        walk_recover_steps=walk_recover_steps,
        walk_goal_xy_m=walk_goal_xy_m,
        stage2_phase_steps=stage2_phase_steps,
        reactive_grasp=reactive_grasp,
        perturbation_hardened=perturbation_hardened,
    )
    stepper.reset(tonic=0.05, data=data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    vial_id = int(model.body("prop_calibration_vial").id)
    tote_id = int(model.body("tote_calibration_tote").id)
    table_id = int(model.body("workbench_workbench_table").id)
    wrist_id = int(model.body("lunate_l").id)
    calcn_r_id = int(model.body("calcn_r").id)
    calcn_l_id = int(model.body("calcn_l").id)
    r_foot_bodies = {calcn_r_id, int(model.body("toes_r").id)}
    l_foot_bodies = {calcn_l_id, int(model.body("toes_l").id)}
    robot_bodies = wqp._robot_body_ids(model)
    hand_bodies = frozenset(
        bid
        for bid in robot_bodies
        if any(
            tok in (mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid) or "")
            for tok in ("thumb", "proxph", "midph", "distph", "mc_", "lunate", "capitate")
        )
    )
    fbuf = np.zeros(6, dtype=np.float64)

    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else 0
    push_dur_sub = max(1, int(round(float(push_duration_s) / dt_s))) if has_push else 0
    push_end_sub = push_start_sub + push_dur_sub
    push_applied_substeps = 0

    nan_free = True
    actual_steps = 0
    actual_substeps = 0
    approach_wb_contacts = 0
    stage2_hand_table_penetrations = 0
    stage2_hand_tote_penetrations = 0
    min_com_z = math.inf
    max_pelvis_tilt = 0.0
    stage2_bilat_steps = 0
    stage2_total_steps = 0

    # Stage 2 manipulation metrics
    lift_peak_z = -math.inf
    lift_ret_steps = 0
    lift_tot_steps = 0
    tr_ret_steps = 0
    tr_tot_steps = 0
    peak_slip_mm = 0.0
    lift_ref_local: np.ndarray | None = None
    settle_dwell_substeps = 0
    max_tote_disp_m = 0.0

    for gstep in range(stepper.total_steps):
        actual_steps = gstep + 1
        stage, pname, local_step, n_steps = stepper.stage_and_phase_at(gstep)
        ctrl, _ = stepper.step_at(model, data, gstep, dt_ctrl)
        data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]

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
            if stage == "approach_walk":
                wb_c, _ = _count_robot_body_contacts(model, data, robot_bodies, table_id)
                approach_wb_contacts += wb_c
            else:
                _, ht_pen = _count_robot_body_contacts(model, data, hand_bodies, table_id)
                stage2_hand_table_penetrations += ht_pen
                if task == "vial_to_tote":
                    _, hto_pen = _count_robot_body_contacts(
                        model, data, hand_bodies, tote_id
                    )
                    stage2_hand_tote_penetrations += hto_pen
                if pname == "place" and local_step >= (n_steps - 28):
                    vvel = float(
                        wqp._det_norm(
                            data.qvel[
                                int(
                                    model.jnt_dofadr[
                                        int(model.body_jntadr[vial_id])
                                    ]
                                ) : int(
                                    model.jnt_dofadr[
                                        int(model.body_jntadr[vial_id])
                                    ]
                                )
                                + 3
                            ]
                        )
                    )
                    if vvel <= 0.025:
                        settle_dwell_substeps += 1
        data.xfrc_applied[:] = 0.0
        if aborted:
            break

        mujoco.mj_subtreeVel(model, data)
        com_z = float(data.body(full_body_id).subtree_com[2])
        tilt_deg = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        min_com_z = min(min_com_z, com_z)
        max_pelvis_tilt = max(max_pelvis_tilt, tilt_deg)

        if stage == "post_walk_manip":
            stage2_total_steps += 1
            r_con, l_con, _ = sbq.compute_foot_floor_contact_forces(
                model,
                data,
                right_foot_bodies=r_foot_bodies,
                left_foot_bodies=l_foot_bodies,
                force_buf=fbuf,
            )
            if r_con >= 20.0 and l_con >= 20.0:
                stage2_bilat_steps += 1
            vpos = data.body(vial_id).xpos
            tdisp = float(wqp._det_norm(data.body(tote_id).xpos - stepper.initial_tote))
            max_tote_disp_m = max(max_tote_disp_m, tdisp)
            assert stepper.stage2 is not None
            tact = wqp.read_hand_tactile_feedback(
                model,
                data,
                robot_body_ids=stepper.stage2.robot_body_ids,
                table_body_id=stepper.stage2.table_body_id,
                thumb_body_id=stepper.stage2.thumb_body_id,
                index_body_id=stepper.stage2.index_body_id,
                force_buf=stepper.stage2._tactile_force_buf,
            )
            in_grasp = bool(
                tact.thumb_normal_force_n > 1e-5 or tact.index_normal_force_n > 1e-5
            )
            if pname in ("lift", "hold", "transport"):
                wpos = data.body(wrist_id).xpos
                wmat = data.body(wrist_id).xmat.reshape(3, 3)
                loc_v = wqp._det_mattvec(wmat, vpos - wpos)
                if lift_ref_local is None and pname == "lift" and local_step == 0:
                    lift_ref_local = loc_v.copy()
                elif lift_ref_local is not None:
                    slip_mm = float(wqp._det_norm(loc_v - lift_ref_local)) * 1000.0
                    peak_slip_mm = max(peak_slip_mm, slip_mm)
            if pname == "lift":
                lift_tot_steps += 1
                if in_grasp:
                    lift_ret_steps += 1
                lift_peak_z = max(lift_peak_z, float(vpos[2]))
            elif pname == "transport":
                tr_tot_steps += 1
                if in_grasp:
                    tr_ret_steps += 1

    sim_time_s = float(actual_substeps) * dt_s
    lift_retention = float(lift_ret_steps) / float(max(1, lift_tot_steps))
    transport_retention = float(tr_ret_steps) / float(max(1, tr_tot_steps))
    stage2_bilat_ratio = float(stage2_bilat_steps) / float(max(1, stage2_total_steps))

    if nan_free:
        mujoco.mj_subtreeVel(model, data)
        end_vial = data.body(vial_id).xpos.copy()
        end_vial_upright = _vial_upright_cosine(data, vial_id)
        end_tote_upright = _vial_upright_cosine(data, tote_id)
        place_xy_err_m = float(
            wqp._det_norm(end_vial[:2] - stepper.place_object[:2])
        )
        place_z_err_m = abs(float(end_vial[2]) - float(stepper.place_object[2]))
        vial_dof = int(model.jnt_dofadr[int(model.body_jntadr[vial_id])])
        end_vial_speed = float(wqp._det_norm(data.qvel[vial_dof : vial_dof + 3]))
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))
        lift_gain_m = (
            float(lift_peak_z - float(stepper.initial_vial[2]))
            if math.isfinite(lift_peak_z)
            else 0.0
        )
        inside_cavity = False
        cavity_margin_m = None
        if task == "vial_to_tote":
            tg_now = wqp.inspect_tote_cavity_geometry(model, data)
            cav = wqp.evaluate_vial_in_tote_cavity(
                end_vial,
                data.body(tote_id).xpos,
                data.body(tote_id).xmat,
                tg_now,
                wall_margin_m=0.025,
            )
            inside_cavity = bool(cav["inside_cavity"])
            cavity_margin_m = (
                float(cav["min_wall_margin_mm"]) / 1000.0
                if cav["min_wall_margin_mm"] is not None
                else None
            )
    else:
        end_vial_upright = None
        end_tote_upright = None
        place_xy_err_m = None
        place_z_err_m = None
        end_vial_speed = None
        end_tilt = None
        end_com_speed = None
        lift_gain_m = 0.0
        inside_cavity = False
        cavity_margin_m = None

    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if approach_wb_contacts > 0:
        failure_reasons.append("approach_workbench_contact")
    if stepper.handoff_info is None:
        failure_reasons.append("handoff_not_reached")
    else:
        if float(stepper.handoff_info["arrived_stance_width_mm"]) < 120.0:
            failure_reasons.append("handoff_stance_width_below_threshold")
        if float(stepper.handoff_info["arrived_com_speed_mps"]) > 0.10:
            failure_reasons.append("handoff_com_speed_above_threshold")
    if lift_gain_m < 0.035:
        failure_reasons.append("lift_height_below_threshold")
    if lift_retention < 0.50:
        failure_reasons.append("lift_grasp_retention_below_threshold")
    if transport_retention < 0.50:
        failure_reasons.append("transport_grasp_retention_below_threshold")
    if stage2_hand_table_penetrations > 0:
        failure_reasons.append("hand_table_penetration")
    if task == "vial_to_tote" and stage2_hand_tote_penetrations > 0:
        failure_reasons.append("hand_tote_penetration")
    if task == "tabletop":
        if place_xy_err_m is None or place_xy_err_m > 0.030:
            failure_reasons.append("place_horizontal_error_above_threshold")
        if place_z_err_m is None or place_z_err_m > 0.010:
            failure_reasons.append("place_base_height_error_above_threshold")
    else:
        if not inside_cavity:
            failure_reasons.append("vial_not_inside_tote_cavity")
        if place_z_err_m is None or place_z_err_m > 0.010:
            failure_reasons.append("place_base_height_error_above_threshold")
        if end_tote_upright is None or end_tote_upright < 0.98:
            failure_reasons.append("tote_upright_below_threshold")
    if end_vial_upright is None or end_vial_upright < 0.95:
        failure_reasons.append("vial_upright_below_threshold")
    if end_vial_speed is None or end_vial_speed > 0.025:
        failure_reasons.append("vial_settling_speed_above_threshold")
    if settle_dwell_substeps < 10:
        failure_reasons.append("settle_dwell_below_threshold")
    if max_tote_disp_m > 0.010:
        failure_reasons.append("tote_displacement_above_threshold")
    if not math.isfinite(min_com_z) or min_com_z < 0.78:
        failure_reasons.append("com_z_below_collapse_threshold")
    if not math.isfinite(max_pelvis_tilt) or max_pelvis_tilt > 15.0:
        failure_reasons.append("pelvis_tilt_above_threshold")
    if end_tilt is None or end_tilt > 12.0:
        failure_reasons.append("end_pelvis_tilt_above_threshold")
    if stage2_bilat_ratio < 0.90:
        failure_reasons.append("stage2_bilateral_support_below_threshold")

    passed = bool(nan_free and not failure_reasons)
    push_impulse_ns = (
        float(wqp._det_norm(push_vec)) * float(push_applied_substeps) * dt_s
        if has_push
        else 0.0
    )

    return {
        "schema": LOCO_MANIP_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 unbroken zero-reset walk-to-workbench "
            "unwelded 416-muscle loco-manipulation harness (pelvis_weld_stand=False, "
            "dynamic_props=True, zero sim reset, zero moving-object oracle). "
            "Not physical qualification or operational authorization."
        ),
        "trial_name": str(trial_name),
        "task": str(task),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "sim_time_s": wqp._nullable_float(sim_time_s, 6),
        "actual_steps": int(actual_steps),
        "actual_substeps": int(actual_substeps),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "workbench_pos_m": [round(float(v), 4) for v in workbench_pos],
            "pelvis_weld_stand": False,
            "pelvis_weld_equality_present": False,
            "external_stabilizing_wrench_used": False,
            "zero_simulation_reset_between_stages": True,
            "zero_moving_object_oracle": True,
            "qpos_rewrite_used": False,
        },
        "perturbation": {
            "destabilizing_push_applied": has_push,
            "push_body": "torso" if has_push else None,
            "push_force_n": [round(float(x), 4) for x in push_vec],
            "push_start_s": round(float(push_start_s), 4) if has_push else None,
            "push_duration_s": round(float(push_duration_s), 4) if has_push else None,
            "push_impulse_ns": round(float(push_impulse_ns), 4),
        },
        "handoff": stepper.handoff_info,
        "summary": {
            "approach_workbench_contacts": int(approach_wb_contacts),
            "stage2_hand_table_penetrations": int(stage2_hand_table_penetrations),
            "stage2_hand_tote_penetrations": int(stage2_hand_tote_penetrations),
            "lift_gain_mm": round(float(lift_gain_m * 1000.0), 3),
            "lift_grasp_retention": round(float(lift_retention), 4),
            "transport_grasp_retention": round(float(transport_retention), 4),
            "peak_wrist_local_slip_mm": round(float(peak_slip_mm), 3),
            "place_horizontal_error_mm": (
                round(float(place_xy_err_m * 1000.0), 3)
                if place_xy_err_m is not None
                else None
            ),
            "place_base_height_error_mm": (
                round(float(place_z_err_m * 1000.0), 3)
                if place_z_err_m is not None
                else None
            ),
            "inside_cavity": bool(inside_cavity) if task == "vial_to_tote" else None,
            "min_cavity_wall_margin_mm": (
                round(float(cavity_margin_m * 1000.0), 3)
                if cavity_margin_m is not None
                else None
            ),
            "end_vial_upright_cosine": (
                wqp._nullable_float(end_vial_upright, 5)
                if end_vial_upright is not None
                else None
            ),
            "end_tote_upright_cosine": (
                wqp._nullable_float(end_tote_upright, 5)
                if end_tote_upright is not None
                else None
            ),
            "max_tote_displacement_mm": round(float(max_tote_disp_m * 1000.0), 3),
            "end_vial_speed_mps": (
                wqp._nullable_float(end_vial_speed, 5)
                if end_vial_speed is not None
                else None
            ),
            "settle_dwell_substeps": int(settle_dwell_substeps),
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
            "stage2_bilateral_support_ratio": round(float(stage2_bilat_ratio), 4),
        },
    }


def run_unwelded_loco_manip_suite() -> dict[str, Any]:
    """Run M20 Track B suite: walk+tabletop, walk+vial_to_tote, post-walk nudges, & fail-closed."""
    tabletop = run_unwelded_loco_manip_harness(
        task="tabletop",
        perturbation_hardened=False,
        trial_name="walk_to_workbench_tabletop_pick_place",
    )
    vial_to_tote = run_unwelded_loco_manip_harness(
        task="vial_to_tote",
        perturbation_hardened=False,
        trial_name="walk_to_workbench_vial_to_tote",
    )
    disturbed_lift = run_unwelded_loco_manip_harness(
        task="tabletop",
        push_force_n=(40.0, 0.0, 0.0),
        push_start_s=14.0,
        push_duration_s=0.15,
        perturbation_hardened=False,
        trial_name="walk_to_workbench_mid_lift_nudge_6ns",
    )
    disturbed_v2t = run_unwelded_loco_manip_harness(
        task="vial_to_tote",
        push_force_n=(40.0, 0.0, 0.0),
        push_start_s=16.5,
        push_duration_s=0.15,
        perturbation_hardened=False,
        trial_name="walk_to_workbench_v2t_mid_transport_nudge_6ns",
    )
    short_walk_fail = run_unwelded_loco_manip_harness(
        task="tabletop",
        num_walk_steps=2,
        walk_goal_xy_m=None,
        trial_name="fail_closed_truncated_walk_short",
    )
    trunc_grasp_fail = run_unwelded_loco_manip_harness(
        task="tabletop",
        stage2_phase_steps={"pinch_close": 10},
        trial_name="fail_closed_truncated_grasp",
    )
    extreme_push_fail = run_unwelded_loco_manip_harness(
        task="tabletop",
        push_force_n=(0.0, -320.0, 0.0),
        push_start_s=1.5,
        push_duration_s=0.35,
        trial_name="fail_closed_extreme_push",
    )

    checks = {
        "walk_to_workbench_tabletop_pick_place": bool(tabletop["passed"]),
        "walk_to_workbench_vial_to_tote": bool(vial_to_tote["passed"]),
        "walk_to_workbench_mid_lift_nudge_6ns": bool(disturbed_lift["passed"]),
        "walk_to_workbench_v2t_mid_transport_nudge_6ns": bool(disturbed_v2t["passed"]),
        "fail_closed_truncated_walk_short": bool(
            (not short_walk_fail["passed"])
            and short_walk_fail["failure_reason"] is not None
            and short_walk_fail["nan_free"]
        ),
        "fail_closed_truncated_grasp": bool(
            (not trunc_grasp_fail["passed"])
            and trunc_grasp_fail["failure_reason"] is not None
            and trunc_grasp_fail["nan_free"]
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
        "schema": LOCO_MANIP_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 Milestone 20 Track B continuous zero-reset "
            "walk-to-workbench unwelded manipulation suite (tabletop pick-and-place, "
            "vial-into-tote insertion, post-walk mid-lift and mid-transport 6.0 N*s "
            "torso-nudge recovery, and fail-closed checks)."
        ),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "trials": {
            "walk_to_workbench_tabletop_pick_place": tabletop,
            "walk_to_workbench_vial_to_tote": vial_to_tote,
            "walk_to_workbench_mid_lift_nudge_6ns": disturbed_lift,
            "walk_to_workbench_v2t_mid_transport_nudge_6ns": disturbed_v2t,
            "fail_closed_truncated_walk_short": short_walk_fail,
            "fail_closed_truncated_grasp": trunc_grasp_fail,
            "fail_closed_extreme_push": extreme_push_fail,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unwelded zero-reset walk-to-workbench loco-manipulation harness."
    )
    parser.add_argument(
        "--mode",
        choices=("tabletop", "vial_to_tote", "suite"),
        default="tabletop",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "suite":
        report = run_unwelded_loco_manip_suite()
    else:
        report = run_unwelded_loco_manip_harness(task=args.mode)

    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="ascii")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
