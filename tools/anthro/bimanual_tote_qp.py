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
BIMANUAL_TOTE_GAUNTLET_SCHEMA = "humanoid-robotics/bimanual-tote-gauntlet/1"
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

FIVE_FINGERTIP_BODIES_R: tuple[str, ...] = (
    "distal_thumb_r",
    "distph2_r",
    "distph3_r",
    "distph4_r",
    "distph5_r",
)
FIVE_FINGERTIP_BODIES_L: tuple[str, ...] = (
    "distal_thumb_l",
    "distph2_l",
    "distph3_l",
    "distph4_l",
    "distph5_l",
)

DEFAULT_BIMANUAL_PHASE_STEPS: dict[str, int] = {
    "approach": 140,
    "pre_grasp": 80,
    "grasp_close": 118,
    "lift": 140,
    "hold": 60,
    "shift": 140,
    "lower": 130,
    "release": 85,
    "settle": 160,
}


def build_perturbed_tote_spec(
    *,
    dx_m: float = 0.0,
    dy_m: float = 0.0,
    tote_mass_scale: float = 1.0,
    lod: str = "lod1",
    covering: str = "none",
    pelvis_weld_stand: bool = True,
) -> mujoco.MjSpec:
    """Build a dynamic calibration_tote scene with optional XY perturbation and mass scaling."""
    if not (math.isfinite(dx_m) and math.isfinite(dy_m)):
        raise ValueError("dx_m and dy_m must be finite")
    if not math.isfinite(tote_mass_scale) or float(tote_mass_scale) <= 0.0:
        raise ValueError("tote_mass_scale must be positive and finite")
    tote_pos = (
        None
        if (float(dx_m) == 0.0 and float(dy_m) == 0.0)
        else (-0.025 + float(dx_m), -0.48 + float(dy_m), compose_anthro_scene.WORKBENCH_SURFACE_Z)
    )
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod=lod,
        covering=covering,
        include_workbench=True,
        include_tote=True,
        include_prop=False,
        dynamic_props=True,
        pelvis_weld_stand=pelvis_weld_stand,
        tote_pos=tote_pos,
    )
    scale = float(tote_mass_scale)
    if scale != 1.0:
        for body in spec.bodies:
            if "tote" in body.name:
                for geom in body.geoms:
                    if getattr(geom, "mass", 0.0) > 0.0:
                        geom.mass *= scale
                if getattr(body, "mass", 0.0) > 0.0:
                    body.mass *= scale
    return spec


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
        self._tip_r_ids = {int(model.body(name).id) for name in FIVE_FINGERTIP_BODIES_R}
        self._tip_l_ids = {int(model.body(name).id) for name in FIVE_FINGERTIP_BODIES_L}
        self._tac_r_ids = self._tip_r_ids | {
            int(model.body(f"midph{idx}_r").id) for idx in range(2, 6)
        }
        self._tac_l_ids = self._tip_l_ids | {
            int(model.body(f"midph{idx}_l").id) for idx in range(2, 6)
        }
        self._lunate_r_id = int(model.body("lunate_r").id)
        self._lunate_l_id = int(model.body("lunate_l").id)
        self._force_buf = np.zeros(6, dtype=np.float64)
        self._d_tmp = mujoco.MjData(model)
        self._d_tmp_nv = int(model.nv)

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

        # Identify right/left hand independent joints and full hand controller mask.
        q_pwr = np.asarray(
            reference_gait.apply_hand_posture(
                topology.rig_manifest, q_stand.tolist(), "power_grasp"
            ),
            dtype=np.float64,
        )
        q_pwr = topology.apply_couplings(q_pwr, clamp_limits=True)
        changed = np.where(
            np.abs(q_pwr[topology.ind_qposadr] - q_stand[topology.ind_qposadr]) > 1e-4
        )[0]
        self._ind_hand_r = [
            int(i)
            for i in changed
            if topology.ind_names[i].endswith("_r")
            or topology.ind_names[i]
            in {"cmc_flexion", "cmc_abduction", "md3_flexion", "pm4_flexion"}
        ]
        self._ind_hand_l = [int(i) for i in changed if topology.ind_names[i].endswith("_l")]
        self._ind_hand_cqp = [
            i
            for i, name in enumerate(topology.ind_names)
            if name not in wqp.TRUNK_IND_JOINTS
            and name not in wqp.ARM_IND_JOINTS_R
            and name not in wqp.ARM_IND_JOINTS_L
            and name not in wqp.LEG_IND_JOINTS
        ]
        self._ind_arm_r = [
            i for i, name in enumerate(topology.ind_names) if name in wqp.ARM_IND_JOINTS_R
        ]
        self._ind_arm_l = [
            i for i, name in enumerate(topology.ind_names) if name in wqp.ARM_IND_JOINTS_L
        ]

        # Solve all fixed t = 0 symmetric bilateral waypoints (zero moving-object oracle).
        def _blend_hand_only(q_open: np.ndarray, frac: float) -> np.ndarray:
            if frac <= 0.0:
                return q_open
            q_post = np.asarray(
                reference_gait.apply_hand_posture(
                    topology.rig_manifest, q_open.tolist(), "power_grasp"
                ),
                dtype=np.float64,
            )
            q_post = topology.apply_couplings(q_post, clamp_limits=True)
            q_interp, _ = wqp.interpolate_coupled_pose_and_vel(
                topology, q_open, q_post, frac, 0.0
            )
            q_ind = q_open[topology.ind_qposadr].copy()
            q_interp_ind = q_interp[topology.ind_qposadr]
            q_ind[self._ind_hand_r] = q_interp_ind[self._ind_hand_r]
            q_ind[self._ind_hand_l] = q_interp_ind[self._ind_hand_l]
            out = q_open.copy()
            out[topology.ind_qposadr] = q_ind
            return topology.apply_couplings(out, clamp_limits=True)

        target_lift_m = float(self.lift_height_m) + 0.006
        q_appr_open, w_appr, ik_appr = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.160,
            dy_back_m=0.042,
            dz_up_m=0.022,
            q_init=q_stand,
            posture="open",
            tabletop_z=tabletop_z,
        )
        q_appr = _blend_hand_only(q_appr_open, 0.28)
        q_pre_open, w_pre, ik_pre = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.085,
            dy_back_m=0.038,
            dz_up_m=0.004,
            q_init=q_appr_open,
            posture="open",
            tabletop_z=tabletop_z,
        )
        q_pre = _blend_hand_only(q_pre_open, 0.04)
        q_grsp, w_grsp, ik_grsp = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.037,
            dz_up_m=0.001,
            q_init=q_pre_open,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        self._q_grsp_lift_engage, _, _ = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.045,
            dz_up_m=0.003,
            shift_xyz_m=(0.0, 0.0, 0.092),
            q_init=q_grsp,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_lift, w_lift, ik_lift = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.045,
            dz_up_m=0.003,
            shift_xyz_m=(0.0, 0.0, target_lift_m),
            q_init=self._q_grsp_lift_engage,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_shift, w_shift, ik_shift = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.045,
            dz_up_m=0.003,
            shift_xyz_m=(self.lateral_shift_m, 0.0, target_lift_m),
            q_init=q_lift,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_low, w_low, ik_low = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.035,
            dy_back_m=0.045,
            dz_up_m=0.003,
            shift_xyz_m=(self.lateral_shift_m, 0.0, 0.020),
            q_init=q_shift,
            posture="power_grasp",
            tabletop_z=tabletop_z,
        )
        q_rel, w_rel, ik_rel = _solve_symmetric_handle_ik(
            model,
            topology,
            self.left_handle_init,
            self.right_handle_init,
            dx_out_m=0.110,
            dy_back_m=0.038,
            dz_up_m=0.004,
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
            dx_out_m=0.150,
            dy_back_m=0.060,
            dz_up_m=0.065,
            shift_xyz_m=(self.lateral_shift_m, 0.0, 0.0),
            q_init=q_rel,
            posture="open",
            tabletop_z=tabletop_z,
        )
        self._q_rel = q_rel
        q_low_open_post = np.asarray(
            reference_gait.apply_hand_posture(
                topology.rig_manifest, q_low.tolist(), "open"
            ),
            dtype=np.float64,
        )
        q_low_open_post = topology.apply_couplings(q_low_open_post, clamp_limits=True)
        q_low_ind = q_low[topology.ind_qposadr].copy()
        q_lo_ind = q_low_open_post[topology.ind_qposadr]
        q_low_ind[self._ind_hand_r] = q_lo_ind[self._ind_hand_r]
        q_low_ind[self._ind_hand_l] = q_lo_ind[self._ind_hand_l]
        self._q_low_open = q_low.copy()
        self._q_low_open[topology.ind_qposadr] = q_low_ind
        self._q_low_open = topology.apply_couplings(self._q_low_open, clamp_limits=True)

        self.q_approach_via = wqp.build_lifted_transit_waypoint(
            topology, self.q_start, q_appr
        )
        self.phase_segments: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {
            "approach": (self.q_start, q_appr, True),
            "pre_grasp": (q_appr, q_pre, False),
            "grasp_close": (q_pre, q_grsp, False),
            "lift": (self._q_grsp_lift_engage, q_lift, False),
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
            kp_trunk=1200.0,
            kd_trunk=190.0,
            ki_trunk=140.0,
            kp_arm=620.0,
            kd_arm=72.0,
            ki_arm=100.0,
            kp_hand=42.0,
            kd_hand=4.5,
            ki_hand=6.0,
            weight_trunk=6.0,
            weight_arm=5.5,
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
        self._lower_freeze_start_frac: float = 0.58
        self._lower_freeze_load_scale: float = 1.0
        self._hand_gain_scale: float = 1.0
        self._init_tactile_centering_state()

    def _init_tactile_centering_state(self) -> None:
        self._xc = 0.0
        self._yc = 0.0
        self._dw_r = 0.0
        self._dw_l = 0.0
        self._dz_sag = 0.0
        self._dz_diff = 0.0
        self._nr_f = 0.0
        self._nl_f = 0.0
        self._fx_f = 0.0
        self._fy_f = 0.0
        self._seated_steps = 0
        self._load_filt = 0.0
        self._peak_load_hold = 0.0
        self._lower_freeze_alpha: float | None = None
        self._lower_freeze_step: int | None = None
        self._dz_sag_freeze: float | None = None
        self._q_grsp_split_start: np.ndarray | None = None
        self._both_seated = False
        self._q_rel_start: np.ndarray | None = None
        self._q_last_cmd: np.ndarray | None = None
        self.last_tactile_centering: dict[str, Any] = {
            "phase": "approach",
            "step": 0,
            "xc_mm": 0.0,
            "yc_mm": 0.0,
            "dw_r_mm": 0.0,
            "dw_l_mm": 0.0,
            "dz_sag_mm": 0.0,
            "dz_diff_mm": 0.0,
            "right_tip_load_n": 0.0,
            "left_tip_load_n": 0.0,
            "right_force_world_n": [0.0, 0.0, 0.0],
            "left_force_world_n": [0.0, 0.0, 0.0],
            "active_tip_contacts_r": 0,
            "active_tip_contacts_l": 0,
            "both_seated": False,
            "lower_freeze_alpha": None,
            "hand_kp": 42.0,
        }

    def _read_five_tip_tactile(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[np.ndarray, np.ndarray, float, float, int, int, float, float]:
        """Read zero-oracle fingertip + middle-phalanx tactile forces excluding self/world/table."""
        fr = np.zeros(3, dtype=np.float64)
        fl = np.zeros(3, dtype=np.float64)
        nr = 0.0
        nl = 0.0
        cr = 0
        cl = 0
        tnr = 0.0
        tnl = 0.0
        fbuf = self._force_buf
        for ci in range(int(data.ncon)):
            contact = data.contact[ci]
            b1 = int(model.geom_bodyid[contact.geom1])
            b2 = int(model.geom_bodyid[contact.geom2])
            if b1 in self.robot_body_ids and b2 in self.robot_body_ids:
                continue
            if (
                b1 == 0
                or b2 == 0
                or b1 == self.table_body_id
                or b2 == self.table_body_id
            ):
                continue
            is_tip_r = b1 in self._tip_r_ids or b2 in self._tip_r_ids
            is_tip_l = b1 in self._tip_l_ids or b2 in self._tip_l_ids
            is_tac_r = b1 in self._tac_r_ids or b2 in self._tac_r_ids
            is_tac_l = b1 in self._tac_l_ids or b2 in self._tac_l_ids
            if not (is_tip_r or is_tip_l or is_tac_r or is_tac_l):
                continue
            mujoco.mj_contactForce(model, data, ci, fbuf)
            fnorm = float(wqp._det_norm(fbuf[:3]))
            if is_tac_r:
                tnr += fnorm
            if is_tac_l:
                tnl += fnorm
            if not is_tip_r and not is_tip_l:
                continue
            fw = wqp._det_mattvec(
                np.asarray(contact.frame, dtype=np.float64).reshape(3, 3),
                fbuf[:3],
            )
            if is_tip_r:
                fr += (1.0 if b2 in self._tip_r_ids else -1.0) * fw
                nr += fnorm
                cr += 1
            if is_tip_l:
                fl += (1.0 if b2 in self._tip_l_ids else -1.0) * fw
                nl += fnorm
                cl += 1
        return fr, fl, nr, nl, cr, cl, tnr, tnl

    def _apply_wrist_ik_delta(
        self,
        model: mujoco.MjModel,
        q_base: np.ndarray,
        dwr: np.ndarray,
        dwl: np.ndarray,
    ) -> np.ndarray:
        """Apply bounded deterministic Cartesian wrist compliance offsets."""
        if (
            max(abs(float(dwr[0])), abs(float(dwr[1])), abs(float(dwr[2]))) < 1e-6
            and max(abs(float(dwl[0])), abs(float(dwl[1])), abs(float(dwl[2]))) < 1e-6
        ):
            return q_base
        if self._d_tmp_nv != int(model.nv):
            self._d_tmp = mujoco.MjData(model)
            self._d_tmp_nv = int(model.nv)
        self._d_tmp.qpos[: wqp.ANTHRO_NQ] = q_base[: wqp.ANTHRO_NQ]
        mujoco.mj_kinematics(model, self._d_tmp)
        mujoco.mj_comPos(model, self._d_tmp)
        jac_c = self.topology.coupling_jacobian(q_base)
        jr = np.zeros((3, int(model.nv)), dtype=np.float64)
        jl = np.zeros((3, int(model.nv)), dtype=np.float64)
        mujoco.mj_jacBody(model, self._d_tmp, jr, None, self._lunate_r_id)
        mujoco.mj_jacBody(model, self._d_tmp, jl, None, self._lunate_l_id)
        nv_a = jac_c.shape[0]
        jr_ind = wqp._det_matmat(jr[:, :nv_a], jac_c[:, self._ind_arm_r])
        jl_ind = wqp._det_matmat(jl[:, :nv_a], jac_c[:, self._ind_arm_l])
        hr = wqp._det_mattmat(jr_ind, jr_ind) + 1e-3 * np.eye(
            len(self._ind_arm_r), dtype=np.float64
        )
        hl = wqp._det_mattmat(jl_ind, jl_ind) + 1e-3 * np.eye(
            len(self._ind_arm_l), dtype=np.float64
        )
        dq_r = wqp._det_chol_solve(hr, wqp._det_mattvec(jr_ind, dwr))
        dq_l = wqp._det_chol_solve(hl, wqp._det_mattvec(jl_ind, dwl))
        q_ind = q_base[self.topology.ind_qposadr].copy()
        q_ind[self._ind_arm_r] += np.clip(dq_r, -0.15, 0.15)
        q_ind[self._ind_arm_l] += np.clip(dq_l, -0.15, 0.15)
        q_out = q_base.copy()
        q_out[self.topology.ind_qposadr] = q_ind
        return self.topology.apply_couplings(q_out, clamp_limits=True)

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
        self._init_tactile_centering_state()

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.controller.reset(0.05)
        nu = min(int(model.nu), wqp.ANTHRO_NU)
        self.controller._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
        self.last_bilateral_tactile = self.read_bilateral_tactile(model, data)
        self._init_tactile_centering_state()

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
        """Compute one symmetric 416-muscle tactile-compliant control step."""
        self.last_bilateral_tactile = self.read_bilateral_tactile(model, data)
        fr, fl, nr, nl, cr, cl, tnr, tnl = self._read_five_tip_tactile(model, data)

        if phase_name == "approach" and int(step) == 0:
            self._init_tactile_centering_state()
        elif phase_name == "lower" and int(step) == 0:
            self._lower_freeze_alpha = None
            self._lower_freeze_step = None
            self._dz_sag_freeze = None
        elif phase_name == "grasp_close" and int(step) == 0:
            self._both_seated = False
            self._seated_steps = 0
            self._nr_f = 0.0
            self._nl_f = 0.0
            self._fx_f = 0.0
            self._fy_f = 0.0
            self._q_grsp_split_start = None

        self._nr_f = 0.70 * self._nr_f + 0.30 * float(nr)
        self._nl_f = 0.70 * self._nl_f + 0.30 * float(nl)
        self._fx_f = 0.65 * self._fx_f + 0.35 * float(fr[0] + fl[0])
        self._fy_f = 0.65 * self._fy_f + 0.35 * float(fr[1] + fl[1])

        grs_split = 58
        if phase_name == "approach":
            hand_kp, hand_kd, hand_ki = 65.0, 6.0, 10.0
        elif phase_name == "pre_grasp":
            hand_kp, hand_kd, hand_ki = 35.0, 4.5, 6.0
        elif phase_name == "grasp_close":
            if int(step) < grs_split:
                hand_kp, hand_kd, hand_ki = 38.0, 5.5, 7.0
            else:
                hand_kp, hand_kd, hand_ki = 59.0, 5.5, 14.0
        elif phase_name in ("lift", "hold", "shift"):
            hand_kp, hand_kd, hand_ki = 59.0, 5.5, 14.0
        elif phase_name == "lower":
            if self._lower_freeze_alpha is not None:
                hand_kp, hand_kd, hand_ki = 18.0, 4.5, 1.5
            else:
                hand_kp, hand_kd, hand_ki = (
                    (42.0, 5.5, 9.0)
                    if int(step) < int(0.55 * float(n_steps))
                    else (24.0, 4.5, 3.0)
                )
        elif phase_name == "release":
            rw = min(1.0, float(step) / 25.0)
            hand_kp = 18.0 + 14.0 * rw
            hand_kd = 4.5 + 0.5 * rw
            hand_ki = 1.5 + 4.5 * rw
        else:
            hand_kp, hand_kd, hand_ki = 32.0, 5.0, 6.0
        if self._hand_gain_scale != 1.0:
            self.controller.kp[self._ind_hand_cqp] = hand_kp * self._hand_gain_scale
            self.controller.kd[self._ind_hand_cqp] = hand_kd * math.sqrt(
                self._hand_gain_scale
            )
            self.controller.ki[self._ind_hand_cqp] = hand_ki * self._hand_gain_scale
        else:
            self.controller.kp[self._ind_hand_cqp] = hand_kp
            self.controller.kd[self._ind_hand_cqp] = hand_kd
            self.controller.ki[self._ind_hand_cqp] = hand_ki

        qa, qb, use_lifted = self.phase_segments[phase_name]
        if phase_name == "release" and self._q_rel_start is not None:
            qa = self._q_rel_start

        ramp_steps = max(1.0, float(n_steps) * 0.82)
        alpha = min(1.0, float(step + 1) / ramp_steps)
        df_t = float(tnl - tnr)
        df_dead = (df_t - 8.0) if df_t > 8.0 else ((df_t + 8.0) if df_t < -8.0 else 0.0)

        if phase_name == "pre_grasp":
            self._dw_r = 0.75 * self._dw_r + 0.25 * float(
                np.clip((nr - 20.0) * 0.00028, 0.0, 0.0034)
            )
            self._dw_l = 0.75 * self._dw_l + 0.25 * float(
                np.clip((nl - 20.0) * 0.00028, 0.0, 0.0034)
            )
        elif phase_name == "grasp_close":
            if int(step) < grs_split:
                if (
                    int(step) >= 32
                    and self._nr_f > 26.0
                    and self._nl_f > 26.0
                    and abs(self._nl_f - self._nr_f) < 10.0
                ):
                    self._seated_steps += 1
                else:
                    self._seated_steps = 0
                if self._seated_steps >= 5:
                    self._both_seated = True
                n_diff = self._nl_f - self._nr_f
                if (not self._both_seated) and int(step) < 46:
                    unilat = min(self._nr_f, self._nl_f) < 8.0 and int(step) < 20
                    if (
                        abs(n_diff) > 5.0
                        and (self._fx_f * n_diff > 0.0)
                        and (abs(self._fx_f) > 5.0 or unilat)
                    ):
                        drive_x = (
                            (0.75 * self._fx_f + 0.25 * n_diff)
                            if unilat
                            else self._fx_f
                        )
                        step_x = float(np.clip(drive_x * 0.000018, -0.00022, 0.00022))
                        self._xc = float(np.clip(self._xc + step_x, -0.0021, 0.0021))
                    if (
                        int(step) < 26
                        and abs(self._fy_f) > 9.5
                        and min(self._nr_f, self._nl_f) > 6.0
                    ):
                        step_y = float(np.clip(self._fy_f * 0.000008, -0.00008, 0.00008))
                        self._yc = float(np.clip(self._yc + step_y, -0.0030, 0.0030))
                self._dw_r = 0.85 * self._dw_r + 0.15 * float(
                    np.clip((nr - 38.0) * 0.00012, 0.0, 0.0040)
                )
                self._dw_l = 0.85 * self._dw_l + 0.15 * float(
                    np.clip((nl - 38.0) * 0.00012, 0.0, 0.0040)
                )
            else:
                self._dw_r *= 0.80
                self._dw_l *= 0.80
                self._dz_diff = 0.97 * self._dz_diff + 0.03 * float(
                    np.clip(df_dead * 0.00008, -0.0035, 0.0035)
                )
        elif phase_name in ("lift", "hold", "shift"):
            self._dw_r *= 0.85
            self._dw_l *= 0.85
            self._load_filt = 0.85 * self._load_filt + 0.15 * (tnr + tnl)
            self._peak_load_hold = max(self._peak_load_hold, self._load_filt)
            self._dz_sag = 0.90 * self._dz_sag + 0.10 * float(
                np.clip((nr + nl - 26.0) * 0.00024, 0.0, 0.020)
            )
            self._dz_diff = 0.97 * self._dz_diff + 0.03 * float(
                np.clip(df_dead * 0.00008, -0.004, 0.004)
            )
        elif phase_name == "lower":
            self._dw_r *= 0.80
            self._dw_l *= 0.80
            load_thresh = max(12.0, 0.62 * max(self._peak_load_hold, 30.0))
            if self._lower_freeze_load_scale != 1.0:
                load_thresh = max(
                    12.0 * self._lower_freeze_load_scale,
                    0.62
                    * max(
                        self._peak_load_hold,
                        30.0 * self._lower_freeze_load_scale,
                    ),
                )
            if (
                self._lower_freeze_alpha is None
                and int(step) > int(self._lower_freeze_start_frac * float(n_steps))
                and (tnr + tnl) < load_thresh
            ):
                self._lower_freeze_alpha = alpha
                self._lower_freeze_step = int(step)
                self._dz_sag_freeze = self._dz_sag
            if self._lower_freeze_alpha is not None:
                alpha = self._lower_freeze_alpha
                if self._dz_sag_freeze is not None:
                    self._dz_sag = self._dz_sag_freeze
            else:
                self._dz_sag *= 0.955
            self._dz_diff *= 0.90
        else:
            self._xc *= 0.85
            self._yc *= 0.85
            self._dw_r *= 0.85
            self._dw_l *= 0.85
            self._dz_sag *= 0.85
            self._dz_diff *= 0.85

        if phase_name == "grasp_close" and int(step) >= grs_split:
            u_end = min(int(n_steps) - 1, 117)
            denom = max(1.0, float(u_end - (grs_split - 1)))
            au = min(1.0, float(step - (grs_split - 1)) / denom)
            su = au * au * (1.5 - 0.5 * au)
            dsu_dt = (
                3.0 * au * (1.0 - 0.5 * au) / (denom * float(dt_ctrl))
                if au < 1.0 and dt_ctrl > 0.0
                else 0.0
            )
            q_start_seg = (
                qb if self._q_grsp_split_start is None else self._q_grsp_split_start
            )
            q_ref, qd_ref = wqp.interpolate_coupled_pose_and_vel(
                self.topology, q_start_seg, self._q_grsp_lift_engage, su, dsu_dt
            )
        else:
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            ds_dt = (
                6.0 * alpha * (1.0 - alpha) / (ramp_steps * float(dt_ctrl))
                if alpha < 1.0 and dt_ctrl > 0.0 and self._lower_freeze_alpha is None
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
            if phase_name == "grasp_close" and int(step) == grs_split - 1:
                self._q_grsp_split_start = q_ref.copy()

        if phase_name in (
            "pre_grasp",
            "grasp_close",
            "lift",
            "hold",
            "shift",
            "lower",
        ):
            dwr = np.array(
                [
                    self._xc - self._dw_r,
                    self._yc,
                    self._dz_sag + self._dz_diff,
                ],
                dtype=np.float64,
            )
            dwl = np.array(
                [
                    self._xc + self._dw_l,
                    self._yc,
                    self._dz_sag - self._dz_diff,
                ],
                dtype=np.float64,
            )
            q_ref = self._apply_wrist_ik_delta(model, q_ref, dwr, dwl)

        if phase_name == "lower" and self._lower_freeze_alpha is not None:
            freeze_step = (
                int(step)
                if self._lower_freeze_step is None
                else int(self._lower_freeze_step)
            )
            open_frac = min(0.58, float(int(step) - freeze_step + 1) / 26.0)
            q_rel_i, _ = wqp.interpolate_coupled_pose_and_vel(
                self.topology, q_ref, self._q_low_open, open_frac, 0.0
            )
            q_ind = q_ref[self.topology.ind_qposadr].copy()
            q_rel_ind = q_rel_i[self.topology.ind_qposadr]
            q_ind[self._ind_hand_r] = q_rel_ind[self._ind_hand_r]
            q_ind[self._ind_hand_l] = q_rel_ind[self._ind_hand_l]
            q_ref[self.topology.ind_qposadr] = q_ind
            q_ref = self.topology.apply_couplings(q_ref, clamp_limits=True)

        self._q_last_cmd = q_ref.copy()
        if phase_name == "lower" and int(step) == int(n_steps) - 1:
            self._q_rel_start = q_ref.copy()

        self.last_tactile_centering = {
            "phase": str(phase_name),
            "step": int(step),
            "xc_mm": round(self._xc * 1000.0, 4),
            "yc_mm": round(self._yc * 1000.0, 4),
            "dw_r_mm": round(self._dw_r * 1000.0, 4),
            "dw_l_mm": round(self._dw_l * 1000.0, 4),
            "dz_sag_mm": round(self._dz_sag * 1000.0, 4),
            "dz_diff_mm": round(self._dz_diff * 1000.0, 4),
            "right_tip_load_n": round(float(nr), 4),
            "left_tip_load_n": round(float(nl), 4),
            "right_force_world_n": [round(float(v), 4) for v in fr],
            "left_force_world_n": [round(float(v), 4) for v in fl],
            "active_tip_contacts_r": int(cr),
            "active_tip_contacts_l": int(cl),
            "both_seated": bool(self._both_seated),
            "lower_freeze_alpha": (
                None
                if self._lower_freeze_alpha is None
                else round(float(self._lower_freeze_alpha), 6)
            ),
            "hand_kp": float(hand_kp),
        }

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
    tote_offset_xy_m: tuple[float, float] = (0.0, 0.0),
    tote_mass_scale: float = 1.0,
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
    if len(tote_offset_xy_m) != 2 or not (
        math.isfinite(float(tote_offset_xy_m[0]))
        and math.isfinite(float(tote_offset_xy_m[1]))
    ):
        raise ValueError("tote_offset_xy_m must contain two finite floats")
    if not math.isfinite(tote_mass_scale) or float(tote_mass_scale) <= 0.0:
        raise ValueError("tote_mass_scale must be positive and finite")

    dx_m = float(tote_offset_xy_m[0])
    dy_m = float(tote_offset_xy_m[1])
    mass_scale = float(tote_mass_scale)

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
    # Nominal handle targets are resolved independently of scene perturbations (zero oracle).
    nominal_spec = build_perturbed_tote_spec(
        dx_m=0.0, dy_m=0.0, tote_mass_scale=1.0, lod="lod1", covering="none", pelvis_weld_stand=True
    )
    nominal_model = nominal_spec.compile()
    nominal_data = mujoco.MjData(nominal_model)
    mujoco.mj_resetDataKeyframe(nominal_model, nominal_data, 0)
    mujoco.mj_forward(nominal_model, nominal_data)
    nominal_left_handle = nominal_data.site("tote_left_handle_site").xpos.copy()
    nominal_right_handle = nominal_data.site("tote_right_handle_site").xpos.copy()

    spec = build_perturbed_tote_spec(
        dx_m=dx_m,
        dy_m=dy_m,
        tote_mass_scale=mass_scale,
        lod="lod1",
        covering="none",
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
        left_handle_pos=nominal_left_handle,
        right_handle_pos=nominal_right_handle,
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
    max_abs_xc_mm = 0.0
    max_abs_yc_mm = 0.0
    peak_dw_r_mm = 0.0
    peak_dw_l_mm = 0.0
    peak_dz_sag_mm = 0.0
    max_abs_dz_diff_mm = 0.0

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
            tc = stepper.last_tactile_centering
            peak_right_tactile_n = max(
                peak_right_tactile_n,
                float(bt["r"].thumb_normal_force_n + bt["r"].index_normal_force_n),
                float(tc.get("right_tip_load_n", 0.0)),
            )
            peak_left_tactile_n = max(
                peak_left_tactile_n,
                float(bt["l"].thumb_normal_force_n + bt["l"].index_normal_force_n),
                float(tc.get("left_tip_load_n", 0.0)),
            )
            max_abs_xc_mm = max(max_abs_xc_mm, abs(float(tc.get("xc_mm", 0.0))))
            max_abs_yc_mm = max(max_abs_yc_mm, abs(float(tc.get("yc_mm", 0.0))))
            peak_dw_r_mm = max(peak_dw_r_mm, float(tc.get("dw_r_mm", 0.0)))
            peak_dw_l_mm = max(peak_dw_l_mm, float(tc.get("dw_l_mm", 0.0)))
            peak_dz_sag_mm = max(peak_dz_sag_mm, float(tc.get("dz_sag_mm", 0.0)))
            max_abs_dz_diff_mm = max(max_abs_dz_diff_mm, abs(float(tc.get("dz_diff_mm", 0.0))))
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
    peak_hand_tote_force_n = max(peak_right_hand_tote_n, peak_left_hand_tote_n)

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
            "tote_mass_scale": wqp._nullable_float(mass_scale, 4),
            "tote_offset_xy_mm": [round(dx_m * 1000.0, 4), round(dy_m * 1000.0, 4)],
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
            "handle_targets_blind_to_perturbation": True,
            "nominal_left_handle_target_m": wqp._nullable_vector(nominal_left_handle),
            "nominal_right_handle_target_m": wqp._nullable_vector(nominal_right_handle),
            "tactile_feedback_mode": "bilateral_fingertip_contact_zero_oracle",
            "tactile_centering_mode": "bilateral_five_fingertip_centering_zero_oracle",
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
            "peak_hand_tote_force_n": wqp._nullable_float(peak_hand_tote_force_n, 4),
            "peak_right_tactile_force_n": wqp._nullable_float(peak_right_tactile_n, 4),
            "peak_left_tactile_force_n": wqp._nullable_float(peak_left_tactile_n, 4),
            "total_hand_table_penetration_substeps": int(total_pens),
            "tactile_centering": {
                "max_abs_xc_mm": round(max_abs_xc_mm, 4),
                "max_abs_yc_mm": round(max_abs_yc_mm, 4),
                "peak_dw_r_mm": round(peak_dw_r_mm, 4),
                "peak_dw_l_mm": round(peak_dw_l_mm, 4),
                "peak_dz_sag_mm": round(peak_dz_sag_mm, 4),
                "max_abs_dz_diff_mm": round(max_abs_dz_diff_mm, 4),
            },
        },
        "phases": phase_reports,
    }


DEFAULT_BIMANUAL_GAUNTLET_TRIALS: tuple[dict[str, Any], ...] = (
    {"name": "nominal", "category": "in_envelope", "dx_m": 0.0, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_x_+1mm", "category": "in_envelope", "dx_m": 0.001, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_x_-1mm", "category": "in_envelope", "dx_m": -0.001, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_x_+2mm", "category": "in_envelope", "dx_m": 0.002, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_x_-1.5mm", "category": "in_envelope", "dx_m": -0.0015, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_x_-2mm", "category": "in_envelope", "dx_m": -0.002, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_y_+2mm", "category": "in_envelope", "dx_m": 0.0, "dy_m": 0.002, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "offset_y_-2mm", "category": "in_envelope", "dx_m": 0.0, "dy_m": -0.002, "tote_mass_scale": 1.0, "expected_pass": True},
    {"name": "mass_0.90x", "category": "in_envelope", "dx_m": 0.0, "dy_m": 0.0, "tote_mass_scale": 0.90, "expected_pass": True},
    {"name": "mass_1.10x", "category": "in_envelope", "dx_m": 0.0, "dy_m": 0.0, "tote_mass_scale": 1.10, "expected_pass": True},
    {"name": "mass_1.20x", "category": "in_envelope", "dx_m": 0.0, "dy_m": 0.0, "tote_mass_scale": 1.20, "expected_pass": True},
    {"name": "offset_x_+1mm_mass_1.10x", "category": "in_envelope", "dx_m": 0.001, "dy_m": 0.0, "tote_mass_scale": 1.10, "expected_pass": True},
    {"name": "oob_offset_x_+35mm", "category": "out_of_envelope", "dx_m": 0.035, "dy_m": 0.0, "tote_mass_scale": 1.0, "expected_pass": False},
    {"name": "oob_offset_y_+18mm", "category": "out_of_envelope", "dx_m": 0.0, "dy_m": 0.018, "tote_mass_scale": 1.0, "expected_pass": False},
    {"name": "oob_mass_4.50x", "category": "out_of_envelope", "dx_m": 0.0, "dy_m": 0.0, "tote_mass_scale": 4.50, "expected_pass": False},
    {
        "name": "oob_truncated_grasp_close",
        "category": "out_of_envelope",
        "dx_m": 0.0,
        "dy_m": 0.0,
        "tote_mass_scale": 1.0,
        "phase_steps": {"grasp_close": 2},
        "expected_pass": False,
    },
)


def run_bimanual_tote_gauntlet(
    *,
    trials: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    frame_skip: int = 5,
    lift_height_m: float = BimanualToteStepper.DEFAULT_LIFT_HEIGHT_M,
    lateral_shift_m: float = BimanualToteStepper.DEFAULT_LATERAL_SHIFT_M,
) -> dict[str, Any]:
    """Run repeatable blind-offset and tote-mass perturbation gauntlet."""
    trial_specs = (
        list(DEFAULT_BIMANUAL_GAUNTLET_TRIALS) if trials is None else [dict(t) for t in trials]
    )
    if not trial_specs:
        raise ValueError("trials must be non-empty")

    results: list[dict[str, Any]] = []
    failure_reasons: list[str] = []
    nan_free = True
    in_env_pass = 0
    in_env_total = 0
    oob_fail_closed = 0
    oob_total = 0
    in_env_forces: list[float] = []

    for spec in trial_specs:
        name = str(spec["name"])
        category = str(spec.get("category", "in_envelope"))
        dx_m = float(spec.get("dx_m", 0.0))
        dy_m = float(spec.get("dy_m", 0.0))
        scale = float(spec.get("tote_mass_scale", 1.0))
        expected_pass = bool(spec.get("expected_pass", category == "in_envelope"))
        psteps = spec.get("phase_steps")

        rep = run_bimanual_tote_harness(
            phase_steps=psteps,
            frame_skip=frame_skip,
            lift_height_m=lift_height_m,
            lateral_shift_m=lateral_shift_m,
            tote_offset_xy_m=(dx_m, dy_m),
            tote_mass_scale=scale,
        )
        t_nan_free = bool(rep["nan_free"])
        if not t_nan_free:
            nan_free = False
        t_passed = bool(rep["passed"])
        expectation_met = bool(t_nan_free and (t_passed == expected_pass))

        summ = rep["summary"]
        pk_force = summ.get("peak_hand_tote_force_n")
        if expected_pass:
            in_env_total += 1
            if t_passed:
                in_env_pass += 1
            if pk_force is not None:
                in_env_forces.append(float(pk_force))
            if not expectation_met:
                failure_reasons.append(f"in_envelope_failed:{name}:{rep.get('failure_reason')}")
        else:
            oob_total += 1
            if (not t_passed) and (rep.get("failure_reason") is not None) and t_nan_free:
                oob_fail_closed += 1
            if not expectation_met:
                failure_reasons.append(f"out_of_envelope_unexpected_pass:{name}")

        results.append(
            {
                "name": name,
                "category": category,
                "dx_mm": round(dx_m * 1000.0, 4),
                "dy_mm": round(dy_m * 1000.0, 4),
                "tote_mass_scale": round(scale, 4),
                "tote_mass_kg": rep["scene"]["tote_mass_kg"],
                "expected_pass": expected_pass,
                "passed": t_passed,
                "expectation_met": expectation_met,
                "nan_free": t_nan_free,
                "completed": bool(rep["completed"]),
                "failure_reason": rep.get("failure_reason"),
                "failure_reasons": list(rep.get("failure_reasons", [])),
                "bilateral_grasp_acquired": summ.get("bilateral_grasp_acquired"),
                "lift_peak_clearance_mm": summ.get("lift_peak_clearance_mm"),
                "hold_min_clearance_mm": summ.get("hold_min_clearance_mm"),
                "shift_end_lateral_x_mm": summ.get("shift_end_lateral_x_mm"),
                "settle_lateral_x_mm": summ.get("settle_lateral_x_mm"),
                "settle_upright_cosine": summ.get("settle_upright_cosine"),
                "settle_both_hands_released": summ.get("settle_both_hands_released"),
                "peak_right_hand_tote_force_n": summ.get("peak_right_hand_tote_force_n"),
                "peak_left_hand_tote_force_n": summ.get("peak_left_hand_tote_force_n"),
                "peak_hand_tote_force_n": pk_force,
                "total_hand_table_penetration_substeps": summ.get(
                    "total_hand_table_penetration_substeps"
                ),
                "tactile_centering": summ.get("tactile_centering"),
            }
        )

    passed = bool(
        nan_free
        and in_env_pass == in_env_total
        and oob_fail_closed == oob_total
        and not failure_reasons
    )
    max_in_env_force = max(in_env_forces) if in_env_forces else None
    mean_in_env_force = (
        sum(in_env_forces) / float(len(in_env_forces)) if in_env_forces else None
    )

    return {
        "schema": BIMANUAL_TOTE_GAUNTLET_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 bimanual calibration_tote tactile "
            "perturbation gauntlet under pelvis_weld_stand=True and dynamic_props=True. "
            "Not physical qualification, operational authorization, or manufacturing release."
        ),
        "passed": bool(passed),
        "nan_free": bool(nan_free),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "in_envelope_passed_count": int(in_env_pass),
        "in_envelope_total": int(in_env_total),
        "out_of_envelope_failed_closed_count": int(oob_fail_closed),
        "out_of_envelope_total": int(oob_total),
        "m17_baseline_peak_force_band_n": [159.0, 180.0],
        "max_in_envelope_hand_tote_force_n": wqp._nullable_float(max_in_env_force, 4),
        "mean_in_envelope_hand_tote_force_n": wqp._nullable_float(mean_in_env_force, 4),
        "controller": {
            "type": "BimanualToteStepper",
            "tactile_feedback_mode": "bilateral_five_fingertip_centering_zero_oracle",
            "handle_targets_blind_to_perturbation": True,
        },
        "trials": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("harness", "gauntlet"), default="harness")
    parser.add_argument("--lift-height-m", type=float, default=BimanualToteStepper.DEFAULT_LIFT_HEIGHT_M)
    parser.add_argument("--lateral-shift-m", type=float, default=BimanualToteStepper.DEFAULT_LATERAL_SHIFT_M)
    parser.add_argument("--dx-mm", type=float, default=0.0)
    parser.add_argument("--dy-mm", type=float, default=0.0)
    parser.add_argument("--tote-mass-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "gauntlet":
        payload = run_bimanual_tote_gauntlet(
            lift_height_m=args.lift_height_m,
            lateral_shift_m=args.lateral_shift_m,
        )
    else:
        payload = run_bimanual_tote_harness(
            lift_height_m=args.lift_height_m,
            lateral_shift_m=args.lateral_shift_m,
            tote_offset_xy_m=(float(args.dx_mm) / 1000.0, float(args.dy_mm) / 1000.0),
            tote_mass_scale=float(args.tote_mass_scale),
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
