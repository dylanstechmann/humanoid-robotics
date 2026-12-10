#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Bimanual 416-muscle dynamic calibration_tote handle grasp, lift, shift, and settle.

Pure ``mujoco==4.1.0`` + ``numpy`` module implementing symmetric bilateral
arm/hand coupling-aware IK, 71-DOF linearized Hill-muscle FISTA QP control,
and zero-oracle bilateral fingertip tactile sensing under
``pelvis_weld_stand=True`` and ``dynamic_props=True`` on the 1.2 kg dynamic
``calibration_tote``:

- Right hand (``lunate_r`` / ``distal_thumb_r`` / ``distph2_r..distph5_r``)
  engages ``tote_left_handle_site`` on ``-X``.
- Left hand (``lunate_l`` / ``distal_thumb_l`` / ``distph2_l..distph5_l``)
  engages ``tote_right_handle_site`` on ``+X`` (0.248 m handle span at
  ``z = 0.967`` m with uncrossed arms).
- Strictly genuine dynamic physics: zero tote welding/attachment, zero object
  ``qpos`` rewrites, zero moving-object pose oracle chasing (handle targets
  are frozen once at ``t = 0``), and honest fail-closed gating.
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

from rl import reference_gait  # noqa: E402
from tools.anthro import compose_anthro_scene  # noqa: E402
from tools.anthro import workbench_reach_qp as wqp  # noqa: E402

BIMANUAL_TOTE_SCHEMA = "humanoid-robotics/bimanual-tote-harness/1"
BIMANUAL_TOTE_PHASE_NAMES: tuple[str, ...] = (
    "approach",
    "pre_grasp",
    "grasp_close",
    "lift",
    "hold",
    "shift",
    "lower",
    "release",
    "settle",
)

DEFAULT_BIMANUAL_PHASE_STEPS: dict[str, int] = {
    "approach": 140,
    "pre_grasp": 80,
    "grasp_close": 110,
    "lift": 140,
    "hold": 60,
    "shift": 140,
    "lower": 120,
    "release": 90,
    "settle": 110,
}


@dataclass(frozen=True)
class BimanualToteContactSnapshot:
    """Real MuJoCo bilateral hand/tote/workbench contact forces from one substep."""

    right_hand_tote_force_n: float = 0.0
    left_hand_tote_force_n: float = 0.0
    right_handle_rim_contacts: int = 0
    left_handle_rim_contacts: int = 0
    tote_table_force_n: float = 0.0
    right_hand_table_contacts: int = 0
    left_hand_table_contacts: int = 0
    finite: bool = True


def collect_bimanual_tote_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    right_hand_ids: set[int] | None = None,
    left_hand_ids: set[int] | None = None,
    tote_body_id: int | None = None,
    table_body_id: int | None = None,
    force_buf: np.ndarray | None = None,
) -> BimanualToteContactSnapshot:
    """Sample real MuJoCo bilateral contact forces between both hands, tote, and table."""
    r_ids = (
        {int(model.body(name).id) for name in wqp.HAND_COLLISION_BODIES_R}
        if right_hand_ids is None
        else right_hand_ids
    )
    l_ids = (
        {int(model.body(name).id) for name in wqp.HAND_COLLISION_BODIES_L}
        if left_hand_ids is None
        else left_hand_ids
    )
    if tote_body_id is None:
        try:
            t_bid = int(model.body("tote_calibration_tote").id)
        except KeyError:
            t_bid = -1
    else:
        t_bid = int(tote_body_id)
    if table_body_id is None:
        try:
            wb_bid = int(model.body("workbench_workbench_table").id)
        except KeyError:
            wb_bid = -1
    else:
        wb_bid = int(table_body_id)

    buf = np.zeros(6, dtype=np.float64) if force_buf is None else force_buf
    fr = 0.0
    fl = 0.0
    ftbl = 0.0
    rim_r = 0
    rim_l = 0
    r_tbl = 0
    l_tbl = 0
    finite = True

    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        g1 = int(con.geom1)
        g2 = int(con.geom2)
        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])

        is_r_tote = t_bid >= 0 and (
            (b1 == t_bid and b2 in r_ids) or (b2 == t_bid and b1 in r_ids)
        )
        is_l_tote = t_bid >= 0 and (
            (b1 == t_bid and b2 in l_ids) or (b2 == t_bid and b1 in l_ids)
        )
        is_tote_tbl = t_bid >= 0 and wb_bid >= 0 and (
            (b1 == t_bid and b2 == wb_bid) or (b2 == t_bid and b1 == wb_bid)
        )
        is_r_tbl = wb_bid >= 0 and (
            (b1 == wb_bid and b2 in r_ids) or (b2 == wb_bid and b1 in r_ids)
        )
        is_l_tbl = wb_bid >= 0 and (
            (b1 == wb_bid and b2 in l_ids) or (b2 == wb_bid and b1 in l_ids)
        )

        if is_r_tbl:
            r_tbl += 1
        if is_l_tbl:
            l_tbl += 1

        if not (is_r_tote or is_l_tote or is_tote_tbl):
            continue

        buf.fill(0.0)
        mujoco.mj_contactForce(model, data, idx, buf)
        fn = float(buf[0])
        if not math.isfinite(fn):
            finite = False
            continue
        fn_pos = max(0.0, fn)

        if is_r_tote:
            fr += fn_pos
            g1_name = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), g1) or "")
            g2_name = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), g2) or "")
            if "handle_left_rim" in g1_name or "handle_left_rim" in g2_name:
                rim_r += 1
        elif is_l_tote:
            fl += fn_pos
            g1_name = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), g1) or "")
            g2_name = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), g2) or "")
            if "handle_right_rim" in g1_name or "handle_right_rim" in g2_name:
                rim_l += 1
        elif is_tote_tbl:
            ftbl += fn_pos

    return BimanualToteContactSnapshot(
        right_hand_tote_force_n=fr,
        left_hand_tote_force_n=fl,
        right_handle_rim_contacts=rim_r,
        left_handle_rim_contacts=rim_l,
        tote_table_force_n=ftbl,
        right_hand_table_contacts=r_tbl,
        left_hand_table_contacts=l_tbl,
        finite=finite,
    )


def compute_tote_base_corner_clearance_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    tabletop_z: float = compose_anthro_scene.WORKBENCH_SURFACE_Z,
    base_geom_id: int | None = None,
) -> float | None:
    """Compute exact minimum world-Z clearance (mm) across all 8 tote-base corners."""
    gid = (
        int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "tote_tote_base_col"))
        if base_geom_id is None
        else int(base_geom_id)
    )
    if gid < 0 or gid >= int(model.ngeom):
        return None
    gpos = data.geom_xpos[gid]
    gmat = data.geom_xmat[gid].reshape(3, 3)
    sx, sy, sz = (
        float(model.geom_size[gid, 0]),
        float(model.geom_size[gid, 1]),
        float(model.geom_size[gid, 2]),
    )
    min_corner_z = float(gpos[2]) - (
        abs(float(gmat[2, 0])) * sx
        + abs(float(gmat[2, 1])) * sy
        + abs(float(gmat[2, 2])) * sz
    )
    if not math.isfinite(min_corner_z):
        return None
    return (min_corner_z - float(tabletop_z)) * 1000.0


def evaluate_bilateral_grasp_dwell(
    snapshots: list[BimanualToteContactSnapshot] | tuple[BimanualToteContactSnapshot, ...],
    *,
    required_dwell_substeps: int = 5,
    min_normal_force_n: float = 0.5,
) -> dict[str, Any]:
    """Require simultaneous bilateral handle-rim contact for consecutive ending substeps."""
    if required_dwell_substeps < 1:
        raise ValueError("required_dwell_substeps must be >= 1")
    if not math.isfinite(min_normal_force_n) or min_normal_force_n <= 0.0:
        raise ValueError("min_normal_force_n must be positive and finite")

    qualified = 0
    rim_qualified = 0
    current_dwell = 0
    max_dwell = 0
    current_rim_dwell = 0
    max_rim_dwell = 0
    for snap in snapshots:
        fr = float(snap.right_hand_tote_force_n)
        fl = float(snap.left_hand_tote_force_n)
        ok = bool(
            snap.finite
            and math.isfinite(fr)
            and math.isfinite(fl)
            and fr >= min_normal_force_n
            and fl >= min_normal_force_n
        )
        rim_ok = bool(
            ok
            and int(snap.right_handle_rim_contacts) > 0
            and int(snap.left_handle_rim_contacts) > 0
        )
        if ok:
            qualified += 1
            current_dwell += 1
            max_dwell = max(max_dwell, current_dwell)
        else:
            current_dwell = 0
        if rim_ok:
            rim_qualified += 1
            current_rim_dwell += 1
            max_rim_dwell = max(max_rim_dwell, current_rim_dwell)
        else:
            current_rim_dwell = 0

    return {
        "actual_substeps": int(len(snapshots)),
        "required_dwell_substeps": int(required_dwell_substeps),
        "qualified_substeps": int(qualified),
        "rim_qualified_substeps": int(rim_qualified),
        "max_consecutive_qualified_substeps": int(max_dwell),
        "end_consecutive_qualified_substeps": int(current_dwell),
        "max_consecutive_rim_qualified_substeps": int(max_rim_dwell),
        "end_consecutive_rim_qualified_substeps": int(current_rim_dwell),
        "acquired": bool(
            current_dwell >= required_dwell_substeps
            and current_rim_dwell >= required_dwell_substeps
        ),
    }


def _solve_symmetric_handle_ik(
    model: mujoco.MjModel,
    topology: wqp.CouplingTopology,
    left_handle_pos: np.ndarray,
    right_handle_pos: np.ndarray,
    *,
    dx_out_m: float,
    dy_back_m: float,
    dz_up_m: float,
    shift_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    q_init: np.ndarray,
    posture: str = "open",
    tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Solve symmetric dual-arm coupling-aware IK around the two tote handle sites."""
    shift = np.asarray(shift_xyz_m, dtype=np.float64).reshape(3)
    # Right hand engages tote_left_handle_site (-X); left hand engages tote_right_handle_site (+X).
    wr = left_handle_pos + shift + np.array([-float(dx_out_m), float(dy_back_m), float(dz_up_m)])
    wl = right_handle_pos + shift + np.array([+float(dx_out_m), float(dy_back_m), float(dz_up_m)])
    f3_r = wr + np.array([0.008, -0.125, -0.050], dtype=np.float64)
    f3_l = wl + np.array([-0.008, -0.125, -0.050], dtype=np.float64)
    active_both = wqp.TRUNK_IND_JOINTS | wqp.ARM_IND_JOINTS_R | wqp.ARM_IND_JOINTS_L
    ik_res = wqp.solve_coupling_aware_ik(
        model,
        topology,
        {
            "lunate_r": wr,
            "distph3_r": f3_r,
            "lunate_l": wl,
            "distph3_l": f3_l,
        },
        target_weights={
            "lunate_r": 1.5,
            "lunate_l": 1.5,
            "distph3_r": 0.8,
            "distph3_l": 0.8,
        },
        q_init=q_init,
        active_joint_names=active_both,
        hand_posture="open",
        tabletop_z=tabletop_z,
        clearance_margin_m=0.025,
        max_iters=160,
    )
    q = ik_res["qpos"].copy()
    if posture != "open":
        q = np.asarray(
            reference_gait.apply_hand_posture(topology.rig_manifest, q.tolist(), posture),
            dtype=np.float64,
        )
        q = topology.apply_couplings(q, clamp_limits=True)
    return q, {"lunate_r": wr, "lunate_l": wl}, ik_res


class BimanualToteStepper:
    """Symmetric 71-DOF Hill-muscle FISTA QP controller for bimanual tote manipulation."""

    DEFAULT_LIFT_HEIGHT_M: float = 0.126
    DEFAULT_LATERAL_SHIFT_M: float = 0.055

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        *,
        left_handle_pos: np.ndarray,
        right_handle_pos: np.ndarray,
        q_start: np.ndarray | None = None,
        lift_height_m: float = DEFAULT_LIFT_HEIGHT_M,
        lateral_shift_m: float = DEFAULT_LATERAL_SHIFT_M,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
    ) -> None:
        if not math.isfinite(lift_height_m) or float(lift_height_m) <= 0.0:
            raise ValueError("lift_height_m must be positive and finite")
        if not math.isfinite(lateral_shift_m):
            raise ValueError("lateral_shift_m must be finite")

        self.topology = topology
        self.left_handle_init = wqp._required_vector3(left_handle_pos, "left_handle_pos")
        self.right_handle_init = wqp._required_vector3(right_handle_pos, "right_handle_pos")
        self.lift_height_m = float(lift_height_m)
        self.lateral_shift_m = float(lateral_shift_m)
        merged_steps = dict(DEFAULT_BIMANUAL_PHASE_STEPS)
        if phase_steps is not None:
            for pname, count in phase_steps.items():
                if pname not in merged_steps:
                    raise ValueError(f"Unknown bimanual phase {pname!r}")
                if int(count) < 1:
                    raise ValueError("all phase steps must be >= 1")
                merged_steps[pname] = int(count)
        self.phase_steps = merged_steps
        self.robot_body_ids = wqp._robot_body_ids(model)
        try:
            self.table_body_id = int(model.body("workbench_workbench_table").id)
        except KeyError:
            self.table_body_id = -1
        try:
            self.tote_body_id = int(model.body("tote_calibration_tote").id)
        except KeyError:
            self.tote_body_id = -1
        self.right_hand_ids = {
            int(model.body(name).id) for name in wqp.HAND_COLLISION_BODIES_R
        }
        self.left_hand_ids = {
            int(model.body(name).id) for name in wqp.HAND_COLLISION_BODIES_L
        }
        self._force_buf = np.zeros(6, dtype=np.float64)

        d_init = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, d_init, 0)
        else:
            d_init.qpos[: wqp.ANTHRO_NQ] = np.asarray(
                reference_gait.build_standing_qpos(topology.rig_manifest),
                dtype=np.float64,
            )
        mujoco.mj_forward(model, d_init)
        q_stand = d_init.qpos[: wqp.ANTHRO_NQ].copy()
        self.q_start = (
            q_stand.copy()
            if q_start is None
            else np.asarray(q_start, dtype=np.float64)[: wqp.ANTHRO_NQ].copy()
        )

        # Solve all fixed t = 0 symmetric bilateral waypoints (zero moving-object oracle).
        q_appr, w_appr, ik_appr = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.115,
            dy_back_m=0.065,
            dz_up_m=0.055,
            q_init=q_stand,
            posture="open",
            tabletop_z=tabletop_z,
        )
        q_pre, w_pre, ik_pre = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.075,
            dy_back_m=0.055,
            dz_up_m=0.018,
            q_init=q_appr,
            posture="open",
            tabletop_z=tabletop_z,
        )
        q_grsp, w_grsp, ik_grsp = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.032,
            dy_back_m=0.050,
            dz_up_m=0.012,
            q_init=q_pre,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_lift, w_lift, ik_lift = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.032,
            dy_back_m=0.050,
            dz_up_m=0.012,
            shift_xyz_m=(0.0, 0.0, self.lift_height_m),
            q_init=q_grsp,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_shift, w_shift, ik_shift = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.032,
            dy_back_m=0.050,
            dz_up_m=0.012,
            shift_xyz_m=(self.lateral_shift_m, 0.0, self.lift_height_m),
            q_init=q_lift,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_low, w_low, ik_low = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.032,
            dy_back_m=0.050,
            dz_up_m=0.012,
            shift_xyz_m=(self.lateral_shift_m, 0.0, 0.0),
            q_init=q_shift,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_rel, w_rel, ik_rel = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.090,
            dy_back_m=0.055,
            dz_up_m=0.022,
            shift_xyz_m=(self.lateral_shift_m, 0.0, 0.0),
            q_init=q_low,
            posture="open",
            tabletop_z=tabletop_z,
        )
        q_settle, w_settle, ik_settle = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.120,
            dy_back_m=0.070,
            dz_up_m=0.088,
            shift_xyz_m=(self.lateral_shift_m, 0.0, 0.0),
            q_init=q_rel,
            posture="open",
            tabletop_z=tabletop_z,
        )

        self.q_approach_via = wqp.build_lifted_transit_waypoint(
            topology, self.q_start, q_appr
        )
        self.phase_segments: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {
            "approach": (self.q_start, q_appr, True),
            "pre_grasp": (q_appr, q_pre, False),
            "grasp_close": (q_pre, q_grsp, False),
            "lift": (q_grsp, q_lift, False),
            "hold": (q_lift, q_lift, False),
            "shift": (q_lift, q_shift, False),
            "lower": (q_shift, q_low, False),
            "release": (q_low, q_rel, False),
            "settle": (q_rel, q_settle, False),
        }
        self.wrist_targets_by_phase: dict[str, dict[str, np.ndarray]] = {
            "approach": w_appr,
            "pre_grasp": w_pre,
            "grasp_close": w_grsp,
            "lift": w_lift,
            "hold": w_lift,
            "shift": w_shift,
            "lower": w_low,
            "release": w_rel,
            "settle": w_settle,
        }
        self.ik_by_phase: dict[str, dict[str, Any]] = {
            "approach": ik_appr,
            "pre_grasp": ik_pre,
            "grasp_close": ik_grsp,
            "lift": ik_lift,
            "hold": ik_lift,
            "shift": ik_shift,
            "lower": ik_low,
            "release": ik_rel,
            "settle": ik_settle,
        }

        self.controller = wqp.HillMuscleQPController(
            topology,
            kp_trunk=950.0,
            kd_trunk=125.0,
            ki_trunk=140.0,
            kp_arm=540.0,
            kd_arm=62.0,
            ki_arm=100.0,
            kp_hand=55.0,
            kd_hand=4.5,
            ki_hand=15.0,
            weight_trunk=4.0,
            weight_arm=5.0,
            weight_hand=3.0,
            weight_leg=1.0,
            reg_act=2e-4,
            reg_smooth=1e-2,
            fista_iters=50,
            q_err_clip=0.50,
        )
        self.controller.reset(0.05)
        self.last_bilateral_tactile: dict[str, wqp.HandTactileFeedback] = {
            "r": wqp.HandTactileFeedback(),
            "l": wqp.HandTactileFeedback(),
        }

    @classmethod
    def from_scene_data(
        cls,
        model: mujoco.MjModel,
        topology: wqp.CouplingTopology,
        data: mujoco.MjData,
        *,
        q_start: np.ndarray | None = None,
        lift_height_m: float = DEFAULT_LIFT_HEIGHT_M,
        lateral_shift_m: float = DEFAULT_LATERAL_SHIFT_M,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
    ) -> BimanualToteStepper:
        """Construct a stepper from initial scene handle sites (or calibrated fallback)."""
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
        )

    def read_bilateral_tactile(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> dict[str, wqp.HandTactileFeedback]:
        """Sample symmetric zero-oracle fingertip tactile feedback on both hands."""
        return wqp.read_bilateral_hand_tactile_feedback(
            model,
            data,
            robot_body_ids=self.robot_body_ids,
            table_body_id=self.table_body_id,
        )

    def reset_state(self, q_start: np.ndarray | None = None) -> None:
        if q_start is not None:
            self.q_start = np.asarray(q_start, dtype=np.float64)[: wqp.ANTHRO_NQ].copy()
            _, q_appr, _ = self.phase_segments["approach"]
            self.q_approach_via = wqp.build_lifted_transit_waypoint(
                self.topology, self.q_start, q_appr
            )
            self.phase_segments["approach"] = (self.q_start, q_appr, True)
        self.controller.reset(0.05)
        self.last_bilateral_tactile = {
            "r": wqp.HandTactileFeedback(),
            "l": wqp.HandTactileFeedback(),
        }

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.controller.reset(0.05)
        nu = min(int(model.nu), wqp.ANTHRO_NU)
        self.controller._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
        self.last_bilateral_tactile = self.read_bilateral_tactile(model, data)

    def phase_info_at(
        self, global_ctrl_step: int
    ) -> tuple[str, int, int, dict[str, np.ndarray]]:
        """Return ``(phase_name, phase_step, phase_n_steps, wrist_targets)`` without side effects."""
        remaining = max(0, int(global_ctrl_step))
        chosen_phase = BIMANUAL_TOTE_PHASE_NAMES[-1]
        chosen_step = max(0, int(self.phase_steps[chosen_phase]) - 1)
        chosen_n = int(self.phase_steps[chosen_phase])
        for pname in BIMANUAL_TOTE_PHASE_NAMES:
            n_steps = int(self.phase_steps[pname])
            if remaining < n_steps:
                chosen_phase = pname
                chosen_step = remaining
                chosen_n = n_steps
                break
            remaining -= n_steps
        return (
            chosen_phase,
            chosen_step,
            chosen_n,
            self.wrist_targets_by_phase[chosen_phase],
        )

    def step_phase(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        step: int,
        n_steps: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute one symmetric 416-muscle control step for the named bimanual phase."""
        self.last_bilateral_tactile = self.read_bilateral_tactile(model, data)
        qa, qb, use_lifted = self.phase_segments[phase_name]
        ramp_steps = max(1.0, float(n_steps) * 0.82)
        alpha = min(1.0, float(step + 1) / ramp_steps)
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        ds_dt = (
            6.0 * alpha * (1.0 - alpha) / (ramp_steps * float(dt_ctrl))
            if alpha < 1.0 and dt_ctrl > 0.0
            else 0.0
        )
        if use_lifted:
            q_ref, qd_ref = wqp.interpolate_coupled_transit_pose_and_vel(
                self.topology, qa, self.q_approach_via, qb, s, ds_dt
            )
        else:
            q_ref, qd_ref = wqp.interpolate_coupled_pose_and_vel(
                self.topology, qa, qb, s, ds_dt
            )
        ctrl, _ = self.controller.compute_ctrl(
            model, data, q_ref, qd_ref_anthro=qd_ref, dt_ctrl=dt_ctrl
        )
        return ctrl, self.wrist_targets_by_phase[phase_name]

    def step_at(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        global_ctrl_step: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, str, dict[str, np.ndarray]]:
        """Map a monotonically increasing control step into the 9-phase bimanual sequence."""
        chosen_phase, chosen_step, chosen_n, _ = self.phase_info_at(global_ctrl_step)
        ctrl, targets = self.step_phase(
            model, data, chosen_phase, chosen_step, chosen_n, dt_ctrl
        )
        return ctrl, chosen_phase, targets


def run_bimanual_tote_harness(
    *,
    phase_steps: dict[str, int] | None = None,
    frame_skip: int = 5,
    lift_height_m: float = BimanualToteStepper.DEFAULT_LIFT_HEIGHT_M,
    lateral_shift_m: float = BimanualToteStepper.DEFAULT_LATERAL_SHIFT_M,
    grasp_dwell_substeps: int = 5,
    min_normal_force_n: float = 0.5,
) -> dict[str, Any]:
    """Run opt-in dynamic bimanual calibration_tote grasp/lift/shift/settle harness."""
    requested = dict(DEFAULT_BIMANUAL_PHASE_STEPS)
    if phase_steps is not None:
        for k, v in phase_steps.items():
            if k not in requested:
                raise ValueError(f"Unknown bimanual phase {k!r}")
            requested[k] = int(v)
    if any(int(v) < 1 for v in requested.values()) or int(frame_skip) < 1:
        raise ValueError("all phase steps and frame_skip must be >= 1")
    if int(grasp_dwell_substeps) < 1:
        raise ValueError("grasp_dwell_substeps must be >= 1")
    if not math.isfinite(lift_height_m) or float(lift_height_m) <= 0.0:
        raise ValueError("lift_height_m must be positive and finite")
    if not math.isfinite(lateral_shift_m):
        raise ValueError("lateral_shift_m must be finite")
    if not math.isfinite(min_normal_force_n) or float(min_normal_force_n) <= 0.0:
        raise ValueError("min_normal_force_n must be positive and finite")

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

    topology = wqp.build_coupling_topology()
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=False,
        dynamic_props=True,
        pelvis_weld_stand=True,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    tote_body = "tote_calibration_tote"
    tote_id = int(model.body(tote_body).id)
    tote_base_gid = int(
        mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "tote_tote_base_col")
    )
    table_id = int(model.body("workbench_workbench_table").id)
    tote_mass_kg = float(model.body_mass[tote_id])
    tote_init_pos = data.body(tote_id).xpos.copy()
    left_handle_init = data.site("tote_left_handle_site").xpos.copy()
    right_handle_init = data.site("tote_right_handle_site").xpos.copy()
    handle_span_m = float(np.linalg.norm(right_handle_init - left_handle_init))

    stepper = BimanualToteStepper(
        model,
        topology,
        left_handle_pos=left_handle_init,
        right_handle_pos=right_handle_init,
        q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
        lift_height_m=lift_height_m,
        lateral_shift_m=lateral_shift_m,
        phase_steps=requested,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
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
    peak_right_tactile_n = 0.0
    peak_left_tactile_n = 0.0
    peak_right_hand_tote_n = 0.0
    peak_left_hand_tote_n = 0.0

    for phase_name in BIMANUAL_TOTE_PHASE_NAMES:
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

        contacts_trace: list[BimanualToteContactSnapshot] = []
        tote_positions: list[np.ndarray] = []
        base_corner_clearances_mm: list[float] = []
        uprights: list[float] = []
        hand_table_pens = 0
        min_hand_clr_mm = math.inf
        actual_steps = 0
        actual_substeps = 0
        aborted = False

        for step in range(n_steps):
            actual_steps = step + 1
            ctrl, _targets = stepper.step_phase(
                model, data, phase_name, step, n_steps, dt_ctrl
            )
            bt = stepper.last_bilateral_tactile
            peak_right_tactile_n = max(
                peak_right_tactile_n,
                float(bt["r"].thumb_normal_force_n + bt["r"].index_normal_force_n),
            )
            peak_left_tactile_n = max(
                peak_left_tactile_n,
                float(bt["l"].thumb_normal_force_n + bt["l"].index_normal_force_n),
            )
            data.ctrl[: wqp.ANTHRO_NU] = ctrl[: wqp.ANTHRO_NU]
            for _ in range(int(frame_skip)):
                mujoco.mj_step(model, data)
                actual_substeps += 1
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                snap = collect_bimanual_tote_contacts(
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
                if clr["min_clearance_mm"] is not None:
                    min_hand_clr_mm = min(min_hand_clr_mm, float(clr["min_clearance_mm"]))
                if int(clr["penetration_count"]) > 0:
                    hand_table_pens += 1
                contacts_trace.append(snap)
                tote_positions.append(data.body(tote_id).xpos.copy())
                corner_clr = compute_tote_base_corner_clearance_mm(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    base_geom_id=tote_base_gid,
                )
                if corner_clr is not None:
                    base_corner_clearances_mm.append(float(corner_clr))
                uprights.append(float(data.body(tote_id).xmat[8]))
            if aborted:
                break

        dwell_info = evaluate_bilateral_grasp_dwell(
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
        end_shift_y_mm = (
            float(pos_arr[-1, 1] - tote_init_pos[1]) * 1000.0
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
            "airborne_substeps": int(airborne_substeps),
            "airborne_ratio": airborne_ratio,
            "end_tote_table_supported": end_table_supported,
            "end_both_hands_released": end_both_released,
            "min_lift_clearance_mm": (
                wqp._nullable_float(float(np.min(dz_mm)), 4)
                if dz_mm is not None
                else None
            ),
            "max_lift_clearance_mm": (
                wqp._nullable_float(float(np.max(dz_mm)), 4)
                if dz_mm is not None
                else None
            ),
            "end_lift_clearance_mm": (
                wqp._nullable_float(float(dz_mm[-1]), 4) if dz_mm is not None else None
            ),
            "min_base_corner_clearance_mm": (
                wqp._nullable_float(min(base_corner_clearances_mm), 4)
                if base_corner_clearances_mm
                else None
            ),
            "end_base_corner_clearance_mm": (
                wqp._nullable_float(base_corner_clearances_mm[-1], 4)
                if base_corner_clearances_mm
                else None
            ),
            "end_lateral_shift_x_mm": (
                wqp._nullable_float(end_shift_x_mm, 4)
                if end_shift_x_mm is not None
                else None
            ),
            "end_lateral_shift_y_mm": (
                wqp._nullable_float(end_shift_y_mm, 4)
                if end_shift_y_mm is not None
                else None
            ),
            "end_base_height_error_mm": (
                wqp._nullable_float(end_z_err_mm, 4)
                if end_z_err_mm is not None
                else None
            ),
            "min_upright_cosine": (
                wqp._nullable_float(min(uprights), 6) if uprights else None
            ),
            "end_upright_cosine": (
                wqp._nullable_float(uprights[-1], 6) if uprights else None
            ),
            "end_right_hand_tote_force_n": (
                wqp._nullable_float(end_snap.right_hand_tote_force_n, 4)
                if end_snap is not None
                else None
            ),
            "end_left_hand_tote_force_n": (
                wqp._nullable_float(end_snap.left_hand_tote_force_n, 4)
                if end_snap is not None
                else None
            ),
            "end_tote_table_force_n": (
                wqp._nullable_float(end_snap.tote_table_force_n, 4)
                if end_snap is not None
                else None
            ),
            "min_hand_table_clearance_mm": (
                wqp._nullable_float(min_hand_clr_mm, 4)
                if math.isfinite(min_hand_clr_mm)
                else None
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
            metrics["settled"] = bool(
                settle_dwell >= int(thresholds["settle_dwell_substeps"])
            )

        phase_reports.append(
            {
                "phase": phase_name,
                "status": "failed_nonfinite" if aborted else "completed",
                "skip_reason": None,
                "requested_steps": n_steps,
                "requested_substeps": n_steps * int(frame_skip),
                "actual_steps": int(actual_steps),
                "actual_substeps": int(actual_substeps),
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

    completed = bool(
        nan_free
        and skip_reason is None
        and grasp_acquired
        and len(phase_reports) == len(BIMANUAL_TOTE_PHASE_NAMES)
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

    if not completed and not failure_reasons:
        failure_reasons.append("sequence_incomplete")
    passed = bool(completed and nan_free and grasp_acquired and not failure_reasons)

    total_steps = sum(int(rep["actual_steps"]) for rep in phase_reports)
    total_substeps = sum(int(rep["actual_substeps"]) for rep in phase_reports)
    total_pens = sum(
        int(rep["hand_table_penetration_substeps"]) for rep in phase_reports
    )
    lift_m = by_phase["lift"]["metrics"]
    hold_m = by_phase["hold"]["metrics"]
    shift_m = by_phase["shift"]["metrics"]
    settle_m = by_phase["settle"]["metrics"]

    return {
        "schema": BIMANUAL_TOTE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 dynamic bimanual calibration_tote "
            "manipulation under pelvis_weld_stand=True and dynamic_props=True. "
            "Not physical qualification, operational authorization, or manufacturing release."
        ),
        "completed": bool(completed),
        "passed": bool(passed),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "phase_order": list(BIMANUAL_TOTE_PHASE_NAMES),
        "thresholds": thresholds,
        "requested_steps": requested,
        "frame_skip": int(frame_skip),
        "physics_timestep_s": wqp._nullable_float(dt_s, 9),
        "actual_steps": int(total_steps),
        "actual_substeps": int(total_substeps),
        "sim_time_s": wqp._nullable_float(total_substeps * dt_s, 6),
        "nan_free": bool(nan_free),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "dynamic_props": True,
            "pelvis_weld_stand": True,
            "tote_dynamic_under_gravity": True,
            "tote_mass_kg": wqp._nullable_float(tote_mass_kg, 4),
            "handle_span_m": wqp._nullable_float(handle_span_m, 4),
            "left_handle_init_m": wqp._nullable_vector(left_handle_init),
            "right_handle_init_m": wqp._nullable_vector(right_handle_init),
            "tote_init_pos_m": wqp._nullable_vector(tote_init_pos),
            "attachment_or_object_qpos_rewrite_used": False,
        },
        "controller": {
            "type": "BimanualToteStepper",
            "independent_dof_count": int(topology.n_ind),
            "right_hand_target_site": "tote_left_handle_site",
            "left_hand_target_site": "tote_right_handle_site",
            "tactile_feedback_mode": "bilateral_fingertip_contact_zero_oracle",
        },
        "summary": {
            "bilateral_grasp_acquired": bool(grasp_acquired),
            "lift_end_clearance_mm": lift_m.get("end_lift_clearance_mm"),
            "lift_peak_clearance_mm": lift_m.get("max_lift_clearance_mm"),
            "hold_min_clearance_mm": hold_m.get("min_lift_clearance_mm"),
            "hold_min_base_corner_clearance_mm": hold_m.get("min_base_corner_clearance_mm"),
            "hold_airborne_ratio": hold_m.get("airborne_ratio"),
            "shift_end_lateral_x_mm": shift_m.get("end_lateral_shift_x_mm"),
            "shift_min_base_corner_clearance_mm": shift_m.get("min_base_corner_clearance_mm"),
            "shift_airborne_ratio": shift_m.get("airborne_ratio"),
            "settle_lateral_x_mm": settle_m.get("end_lateral_shift_x_mm"),
            "settle_lateral_y_mm": settle_m.get("end_lateral_shift_y_mm"),
            "settle_base_height_error_mm": settle_m.get("end_base_height_error_mm"),
            "settle_upright_cosine": settle_m.get("end_upright_cosine"),
            "settle_table_supported": settle_m.get("end_tote_table_supported"),
            "settle_both_hands_released": settle_m.get("end_both_hands_released"),
            "settle_dwell_substeps": settle_m.get("settled_dwell_substeps"),
            "peak_right_hand_tote_force_n": wqp._nullable_float(peak_right_hand_tote_n, 4),
            "peak_left_hand_tote_force_n": wqp._nullable_float(peak_left_hand_tote_n, 4),
            "peak_right_tactile_force_n": wqp._nullable_float(peak_right_tactile_n, 4),
            "peak_left_tactile_force_n": wqp._nullable_float(peak_left_tactile_n, 4),
            "total_hand_table_penetration_substeps": int(total_pens),
        },
        "phases": phase_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lift-height-m", type=float, default=BimanualToteStepper.DEFAULT_LIFT_HEIGHT_M)
    parser.add_argument("--lateral-shift-m", type=float, default=BimanualToteStepper.DEFAULT_LATERAL_SHIFT_M)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = run_bimanual_tote_harness(
        lift_height_m=args.lift_height_m,
        lateral_shift_m=args.lateral_shift_m,
    )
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
