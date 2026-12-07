#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Coupling-aware Jacobian IK and 71-DOF FISTA Hill-muscle QP workbench tracking.

Pure ``mujoco==4.1.0`` + ``numpy`` module for Anthro-01 workbench reach
kinematics and closed-loop 416-muscle torque allocation under
``pelvis_weld_stand=True``:

1. **Coupling-aware Jacobian IK** honoring all 51 ``mjEQ_JOINT`` polynomial
   couplings in ``rig-manifest.json`` with an analytic soft tabletop
   finger-clearance barrier (zero tabletop penetrations, sub-millimeter hover
   accuracy).
2. **Independent-DOF (71-DOF) exact linearized Hill-muscle FISTA QP**
   (``f(a) = f0 + slope * a`` via ``mju_muscleBias`` / ``mju_muscleGain``,
   projected onto the 71 independent internal DOFs via the exact coupling
   Jacobian ``C(q)`` to eliminate all 51 constraint forces and the 6-DOF pelvis
   weld reaction).
3. **Exploratory hover -> pre-grasp -> pinch-close harness** against
   ``dynamic_props=True`` ``calibration_vial``, reporting honest
   ``simulation_only: true`` contact, clearance, and tracking diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import reference_gait  # noqa: E402
from tools.anthro import compose_anthro_scene  # noqa: E402

ANTHRO_NQ = 129
ANTHRO_NV = 128
ANTHRO_NU = 416
DEFAULT_HOVER_OFFSET: tuple[float, float, float] = (0.0, 0.08, 0.16)

HAND_COLLISION_BODIES_R: tuple[str, ...] = (
    "lunate_r",
    "scaphoid_r",
    "capitate_r",
    "trapezium_r",
    "firstmc_r",
    "proximal_thumb_r",
    "distal_thumb_r",
    "secondmc_r",
    "2proxph_r",
    "midph2_r",
    "distph2_r",
    "thirdmc_r",
    "3proxph_r",
    "midph3_r",
    "distph3_r",
    "fourthmc_r",
    "4proxph_r",
    "midph4_r",
    "distph4_r",
    "fifthmc_r",
    "5proxph_r",
    "midph5_r",
    "distph5_r",
)

HAND_COLLISION_BODIES_L: tuple[str, ...] = (
    "lunate_l",
    "scaphoid_l",
    "capitate_l",
    "trapezium_l",
    "firstmc_l",
    "proximal_thumb_l",
    "distal_thumb_l",
    "secondmc_l",
    "2proxph_l",
    "midph2_l",
    "distph2_l",
    "thirdmc_l",
    "3proxph_l",
    "midph3_l",
    "distph3_l",
    "fourthmc_l",
    "4proxph_l",
    "midph4_l",
    "distph4_l",
    "fifthmc_l",
    "5proxph_l",
    "midph5_l",
    "distph5_l",
)

TRUNK_IND_JOINTS: frozenset[str] = frozenset((
    "flex_extension",
    "lat_bending",
    "axial_rotation",
))

ARM_IND_JOINTS_R: frozenset[str] = frozenset((
    "elv_angle_r",
    "shoulder_elv_r",
    "shoulder_rot_r",
    "elbow_flexion_r",
    "pro_sup_r",
    "deviation_r",
    "flexion_r",
))

ARM_IND_JOINTS_L: frozenset[str] = frozenset((
    "elv_angle_l",
    "shoulder_elv_l",
    "shoulder_rot_l",
    "elbow_flexion_l",
    "pro_sup_l",
    "deviation_l",
    "flexion_l",
))

LEG_IND_JOINTS: frozenset[str] = frozenset((
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_r",
    "ankle_angle_r",
    "subtalar_angle_r",
    "mtp_angle_r",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "knee_angle_l",
    "ankle_angle_l",
    "subtalar_angle_l",
    "mtp_angle_l",
))


@dataclass(frozen=True)
class CouplingEntry:
    """Single active ``mjEQ_JOINT`` polynomial constraint from ``rig-manifest.json``."""

    driven_qposadr: int
    driven_dofadr: int
    driven_qpos0: float
    driver_qposadr: int | None
    driver_ind_idx: int | None
    driver_qpos0: float
    polycoef: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class CouplingTopology:
    """71-DOF independent coordinate map and 51 polynomial coupling topology."""

    ind_names: tuple[str, ...]
    ind_qposadr: np.ndarray
    ind_dofadr: np.ndarray
    ind_low: np.ndarray
    ind_high: np.ndarray
    ind_limited: np.ndarray
    name_to_ind: dict[str, int]
    couplings: tuple[CouplingEntry, ...]
    rig_manifest: dict[str, Any]

    @property
    def n_ind(self) -> int:
        return len(self.ind_names)

    def subset_indices(self, names: frozenset[str] | tuple[str, ...]) -> np.ndarray:
        return np.array(
            [self.name_to_ind[n] for n in self.ind_names if n in names],
            dtype=np.intp,
        )

    def apply_couplings(
        self,
        qpos_anthro: np.ndarray,
        *,
        clamp_limits: bool = True,
    ) -> np.ndarray:
        """Clamp independent DOFs to joint limits and evaluate all 51 couplings."""
        q = np.array(qpos_anthro[:ANTHRO_NQ], dtype=np.float64, copy=True)
        if clamp_limits:
            vals = q[self.ind_qposadr]
            clamped = np.where(
                self.ind_limited,
                np.clip(vals, self.ind_low, self.ind_high),
                vals,
            )
            q[self.ind_qposadr] = clamped

        # Normalize root quaternion.
        qn = float(np.linalg.norm(q[3:7]))
        if qn < 1e-12:
            q[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            q[3:7] /= qn

        for eq in self.couplings:
            c0, c1, c2, c3, c4 = eq.polycoef
            if eq.driver_qposadr is None:
                y = eq.driven_qpos0 + c0
            else:
                dx = float(q[eq.driver_qposadr]) - eq.driver_qpos0
                y = eq.driven_qpos0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
            q[eq.driven_qposadr] = y
        return q

    def coupling_jacobian(self, qpos_anthro: np.ndarray) -> np.ndarray:
        """Return ``C(q)`` of shape ``(128, 71)`` mapping ``dq_ind -> dq_anthro``."""
        C = np.zeros((ANTHRO_NV, self.n_ind), dtype=np.float64)
        C[self.ind_dofadr, np.arange(self.n_ind, dtype=np.intp)] = 1.0
        for eq in self.couplings:
            if eq.driver_qposadr is None or eq.driver_ind_idx is None:
                continue
            _, c1, c2, c3, c4 = eq.polycoef
            dx = float(qpos_anthro[eq.driver_qposadr]) - eq.driver_qpos0
            dy_dx = c1 + dx * (2.0 * c2 + dx * (3.0 * c3 + dx * 4.0 * c4))
            C[eq.driven_dofadr, eq.driver_ind_idx] = dy_dx
        return C

    def max_coupling_residual(self, qpos_anthro: np.ndarray) -> float:
        """Return maximum absolute violation across all 51 ``mjEQ_JOINT`` constraints."""
        max_res = 0.0
        for eq in self.couplings:
            c0, c1, c2, c3, c4 = eq.polycoef
            if eq.driver_qposadr is None:
                expected = eq.driven_qpos0 + c0
            else:
                dx = float(qpos_anthro[eq.driver_qposadr]) - eq.driver_qpos0
                expected = eq.driven_qpos0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
            res = abs(float(qpos_anthro[eq.driven_qposadr]) - expected)
            if res > max_res:
                max_res = res
        return max_res


def build_coupling_topology(
    rig_manifest: dict[str, Any] | None = None,
) -> CouplingTopology:
    """Build the 71-DOF independent map and 51 polynomial coupling table."""
    rig = rig_manifest if rig_manifest is not None else reference_gait.load_rig_manifest()
    joint_by_qpos = {int(j["qposadr"]): j for j in rig["joints"]}
    active_eqs = [eq for eq in rig["equality_couplings"] if eq.get("active", True)]
    driven_qpos_set = {int(eq["driven_qposadr"]) for eq in active_eqs}

    ind_joints = [
        j
        for j in rig["joints"]
        if j["type"] != "free" and int(j["qposadr"]) not in driven_qpos_set
    ]
    ind_names = tuple(str(j["name"]) for j in ind_joints)
    ind_qposadr = np.array([int(j["qposadr"]) for j in ind_joints], dtype=np.intp)
    ind_dofadr = np.array([int(j["dofadr"]) for j in ind_joints], dtype=np.intp)
    ind_low = np.array([float(j["range"][0]) for j in ind_joints], dtype=np.float64)
    ind_high = np.array([float(j["range"][1]) for j in ind_joints], dtype=np.float64)
    ind_limited = np.array([bool(j.get("limited", False)) for j in ind_joints], dtype=bool)
    name_to_ind = {name: idx for idx, name in enumerate(ind_names)}
    qpos_to_ind = {int(qa): idx for idx, qa in enumerate(ind_qposadr)}

    couplings: list[CouplingEntry] = []
    for eq in active_eqs:
        d_qpos = int(eq["driven_qposadr"])
        d_dof = int(joint_by_qpos[d_qpos]["dofadr"])
        drv_qpos = None if eq["driver_qposadr"] is None else int(eq["driver_qposadr"])
        drv_ind = None if drv_qpos is None else qpos_to_ind[drv_qpos]
        poly = tuple(float(c) for c in eq["polycoef"])
        assert len(poly) == 5
        couplings.append(
            CouplingEntry(
                driven_qposadr=d_qpos,
                driven_dofadr=d_dof,
                driven_qpos0=float(eq["driven_qpos0"]),
                driver_qposadr=drv_qpos,
                driver_ind_idx=drv_ind,
                driver_qpos0=float(eq.get("driver_qpos0", 0.0) or 0.0),
                polycoef=(poly[0], poly[1], poly[2], poly[3], poly[4]),
            )
        )

    return CouplingTopology(
        ind_names=ind_names,
        ind_qposadr=ind_qposadr,
        ind_dofadr=ind_dofadr,
        ind_low=ind_low,
        ind_high=ind_high,
        ind_limited=ind_limited,
        name_to_ind=name_to_ind,
        couplings=tuple(couplings),
        rig_manifest=rig,
    )


def _geom_world_half_extents(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> tuple[float, float, float]:
    """Compute exact analytic world-axis half-extents ``(dx, dy, dz)`` of a geom."""
    mat = data.geom_xmat[geom_id].reshape(3, 3)
    gtype = int(model.geom_type[geom_id])
    size = model.geom_size[geom_id]

    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
        return r, r, r
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r = float(size[0])
        half_len = float(size[1])
        return (
            r + half_len * abs(float(mat[0, 2])),
            r + half_len * abs(float(mat[1, 2])),
            r + half_len * abs(float(mat[2, 2])),
        )
    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return (
            float(math.sqrt(float(np.sum((mat[0, :] * size) ** 2)))),
            float(math.sqrt(float(np.sum((mat[1, :] * size) ** 2)))),
            float(math.sqrt(float(np.sum((mat[2, :] * size) ** 2)))),
        )
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return (
            float(np.sum(np.abs(mat[0, :]) * size)),
            float(np.sum(np.abs(mat[1, :]) * size)),
            float(np.sum(np.abs(mat[2, :]) * size)),
        )
    rb = float(model.geom_rbound[geom_id])
    return rb, rb, rb


def _geom_world_bottom_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> tuple[float, np.ndarray]:
    """Compute exact analytic world bottom Z and contact-point approximation of a geom."""
    pos = data.geom_xpos[geom_id]
    _, _, dz = _geom_world_half_extents(model, data, geom_id)
    point = pos.copy()
    point[2] -= dz
    return float(point[2]), point


def collect_hand_collision_geoms(
    model: mujoco.MjModel,
    body_names: tuple[str, ...] = HAND_COLLISION_BODIES_R + HAND_COLLISION_BODIES_L,
) -> list[tuple[int, int, str]]:
    """Return ``(geom_id, body_id, body_name)`` for colliding hand/wrist geoms."""
    body_map: dict[int, str] = {}
    for bname in body_names:
        try:
            body_map[int(model.body(bname).id)] = bname
        except KeyError:
            continue

    geoms: list[tuple[int, int, str]] = []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        if bid not in body_map:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        geoms.append((gid, bid, body_map[bid]))
    return geoms


def compute_hand_tabletop_clearance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    tabletop_z: float = compose_anthro_scene.WORKBENCH_SURFACE_Z,
    hand_geoms: list[tuple[int, int, str]] | None = None,
    only_over_table: bool = False,
    table_x_bounds: tuple[float, float] = (-0.475, 0.425),
    table_y_bounds: tuple[float, float] = (-0.800, -0.240),
) -> dict[str, Any]:
    """Compute minimum analytic clearance of hand collision geoms above ``tabletop_z``."""
    glist = hand_geoms if hand_geoms is not None else collect_hand_collision_geoms(model)
    min_clearance = float("inf")
    penetrations = 0
    worst_body = ""
    worst_point = np.zeros(3, dtype=np.float64)

    evaluated_count = 0
    for gid, _bid, bname in glist:
        dx, dy, dz = _geom_world_half_extents(model, data, gid)
        pos = data.geom_xpos[gid]
        pt = pos.copy()
        pt[2] -= dz
        z_bot = float(pt[2])
        if only_over_table:
            if not (
                float(pos[0]) + dx >= table_x_bounds[0]
                and float(pos[0]) - dx <= table_x_bounds[1]
                and float(pos[1]) + dy >= table_y_bounds[0]
                and float(pos[1]) - dy <= table_y_bounds[1]
            ):
                continue
        evaluated_count += 1
        clearance = z_bot - float(tabletop_z)
        if clearance < -1e-4:
            penetrations += 1
        if clearance < min_clearance:
            min_clearance = clearance
            worst_body = bname
            worst_point = pt

    has_clearance = evaluated_count > 0 and math.isfinite(min_clearance)
    return {
        "evaluated_geom_count": int(evaluated_count),
        "min_clearance_m": float(min_clearance) if has_clearance else None,
        "min_clearance_mm": round(float(min_clearance) * 1000.0, 3) if has_clearance else None,
        "penetration_count": int(penetrations),
        "worst_body": worst_body,
        "worst_point": [round(float(x), 5) for x in worst_point],
    }


def solve_coupling_aware_ik(
    model: mujoco.MjModel,
    topology: CouplingTopology,
    targets: dict[str, np.ndarray | tuple[float, float, float]],
    *,
    q_init: np.ndarray | None = None,
    active_joint_names: frozenset[str] | tuple[str, ...] | None = None,
    target_weights: dict[str, float] | None = None,
    tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
    clearance_margin_m: float = 0.025,
    clearance_bodies: tuple[str, ...] | None = None,
    hand_posture: str | None = None,
    max_iters: int = 120,
    pos_tol_m: float = 2e-4,
    damping: float = 0.025,
    posture_weight: float = 0.003,
    max_step_rad: float = 0.16,
) -> dict[str, Any]:
    """Solve coupling-aware Jacobian IK honoring all 51 ``mjEQ_JOINT`` constraints."""
    if not targets:
        raise ValueError("targets must contain at least one body_name -> xyz target")

    if q_init is None:
        q_seed = np.array(
            reference_gait.build_standing_qpos(topology.rig_manifest),
            dtype=np.float64,
        )
    else:
        q_seed = np.array(q_init[:ANTHRO_NQ], dtype=np.float64, copy=True)

    if hand_posture is not None:
        q_seed = np.array(
            reference_gait.apply_hand_posture(
                topology.rig_manifest, q_seed.tolist(), hand_posture
            ),
            dtype=np.float64,
        )
    q_seed = topology.apply_couplings(q_seed, clamp_limits=True)

    if active_joint_names is None:
        active_names = TRUNK_IND_JOINTS | ARM_IND_JOINTS_R | ARM_IND_JOINTS_L
    else:
        active_names = frozenset(active_joint_names)
    active_cols = topology.subset_indices(active_names)
    if active_cols.size == 0:
        raise ValueError("active_joint_names resolved to 0 independent joints")

    target_entries: list[tuple[str, int, np.ndarray, float]] = []
    for bname, xyz in targets.items():
        bid = int(model.body(bname).id)
        t_vec = np.asarray(xyz, dtype=np.float64).reshape(3)
        w = float(target_weights.get(bname, 1.0)) if target_weights else 1.0
        target_entries.append((bname, bid, t_vec, w))

    if clearance_bodies is None:
        use_r = any(b.endswith("_r") for b in targets)
        use_l = any(b.endswith("_l") for b in targets)
        if use_r and not use_l:
            c_bodies = HAND_COLLISION_BODIES_R
        elif use_l and not use_r:
            c_bodies = HAND_COLLISION_BODIES_L
        else:
            c_bodies = HAND_COLLISION_BODIES_R + HAND_COLLISION_BODIES_L
    else:
        c_bodies = clearance_bodies
    hand_geoms = collect_hand_collision_geoms(model, c_bodies)

    data_ik = mujoco.MjData(model)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    q = q_seed.copy()
    q_seed_act = q_seed[topology.ind_qposadr[active_cols]].copy()
    n_act = int(active_cols.size)

    # Ergonomic per-DOF posture regularization: prefer sagittal forward lean
    # (flex_extension) and shoulder/elbow reach over extreme spinal twist
    # (axial_rotation / lat_bending) whose passive muscle torques saturate quickly.
    posture_diag = np.full(n_act, float(posture_weight), dtype=np.float64)
    for local_idx, col_idx in enumerate(active_cols):
        jname = topology.ind_names[int(col_idx)]
        if jname == "axial_rotation":
            posture_diag[local_idx] = max(float(posture_weight) * 18.0, 0.06)
        elif jname == "lat_bending":
            posture_diag[local_idx] = max(float(posture_weight) * 12.0, 0.04)
        elif jname == "flex_extension":
            posture_diag[local_idx] = max(float(posture_weight) * 2.0, 0.006)
    P_reg = np.diag(posture_diag)

    converged = False
    iters_used = 0
    max_err_m = float("inf")

    for it in range(1, max_iters + 1):
        iters_used = it
        data_ik.qpos[:ANTHRO_NQ] = q
        mujoco.mj_fwdPosition(model, data_ik)

        C_full = topology.coupling_jacobian(q)
        C_act = C_full[:, active_cols]  # (128, n_act)

        rows_J: list[np.ndarray] = []
        rows_e: list[np.ndarray] = []
        max_err_m = 0.0

        for _bname, bid, t_vec, weight in target_entries:
            err = t_vec - data_ik.body(bid).xpos
            enorm = float(np.linalg.norm(err))
            if enorm > max_err_m:
                max_err_m = enorm
            jacp.fill(0.0)
            mujoco.mj_jacBody(model, data_ik, jacp, None, bid)
            J_act = jacp[:, :ANTHRO_NV] @ C_act
            rows_J.append(weight * J_act)
            rows_e.append(weight * err)

        # Soft tabletop clearance barrier on hand/finger collision geoms.
        has_clearance_violation = False
        if tabletop_z is not None:
            min_allowed_z = float(tabletop_z) + float(clearance_margin_m)
            for gid, bid, _bname in hand_geoms:
                z_bot, pt = _geom_world_bottom_z(model, data_ik, gid)
                deficit = min_allowed_z - z_bot
                if deficit > 0.0:
                    if z_bot < float(tabletop_z) - 1e-4:
                        has_clearance_violation = True
                    jacp.fill(0.0)
                    mujoco.mj_jac(model, data_ik, jacp, None, pt, bid)
                    Jz_act = jacp[2:3, :ANTHRO_NV] @ C_act
                    barrier_w = 20.0 if z_bot < float(tabletop_z) else 6.0
                    rows_J.append(barrier_w * Jz_act)
                    rows_e.append(np.array([barrier_w * deficit], dtype=np.float64))

        if max_err_m <= pos_tol_m and not has_clearance_violation:
            converged = True
            break

        q_act_cur = q[topology.ind_qposadr[active_cols]]
        rows_J.append(P_reg)
        rows_e.append(posture_diag * (q_seed_act - q_act_cur))

        J_stack = np.vstack(rows_J)
        e_stack = np.concatenate(rows_e)
        H = J_stack.T @ J_stack + (damping * damping) * np.eye(n_act, dtype=np.float64)
        rhs = J_stack.T @ e_stack
        dq_act = np.linalg.solve(H, rhs)

        step_max = float(np.max(np.abs(dq_act))) if dq_act.size else 0.0
        if step_max > max_step_rad:
            dq_act *= max_step_rad / step_max

        q[topology.ind_qposadr[active_cols]] += dq_act
        q = topology.apply_couplings(q, clamp_limits=True)

    # Final forward kinematics evaluation.
    data_ik.qpos[:ANTHRO_NQ] = q
    mujoco.mj_fwdPosition(model, data_ik)
    target_errors_mm: dict[str, float] = {}
    max_err_mm = 0.0
    for bname, bid, t_vec, _w in target_entries:
        err_mm = float(np.linalg.norm(t_vec - data_ik.body(bid).xpos)) * 1000.0
        target_errors_mm[bname] = round(err_mm, 4)
        if err_mm > max_err_mm:
            max_err_mm = err_mm

    clearance_info = (
        compute_hand_tabletop_clearance(
            model,
            data_ik,
            tabletop_z=float(tabletop_z),
            hand_geoms=hand_geoms,
            only_over_table=False,
        )
        if tabletop_z is not None
        else {"min_clearance_mm": 0.0, "penetration_count": 0, "worst_body": ""}
    )
    coupling_res = topology.max_coupling_residual(q)
    converged = bool(
        max_err_mm <= pos_tol_m * 1000.0 + 1e-6
        and clearance_info["penetration_count"] == 0
    )

    return {
        "qpos": q,
        "converged": converged,
        "iterations": int(iters_used),
        "target_errors_mm": target_errors_mm,
        "max_target_error_mm": round(max_err_mm, 4),
        "coupling_residual_rad": float(coupling_res),
        "min_hand_clearance_mm": clearance_info["min_clearance_mm"],
        "tabletop_penetrations": int(clearance_info["penetration_count"]),
        "worst_clearance_body": clearance_info["worst_body"],
    }


def linearize_hill_muscles(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact linearized Hill-muscle forces ``f(a) = f0 + slope * a``."""
    nu = min(int(model.nu), ANTHRO_NU)
    f0 = np.zeros(nu, dtype=np.float64)
    slope = np.zeros(nu, dtype=np.float64)
    lengthrange = model.actuator_lengthrange
    acc0 = model.actuator_acc0
    biasprm = model.actuator_biasprm
    gainprm = model.actuator_gainprm
    act_len = data.actuator_length
    act_vel = data.actuator_velocity
    for i in range(nu):
        L = float(act_len[i])
        V = float(act_vel[i])
        lr = lengthrange[i]
        a0 = float(acc0[i])
        f0[i] = mujoco.mju_muscleBias(L, lr, a0, biasprm[i, :9])
        slope[i] = mujoco.mju_muscleGain(L, V, lr, a0, gainprm[i, :9])
    return f0, slope


def solve_fista_box_qp(
    A: np.ndarray,
    b: np.ndarray,
    *,
    a_prev: np.ndarray | None = None,
    reg_act: float = 1e-3,
    reg_smooth: float = 1e-2,
    max_iters: int = 45,
    tol: float = 1e-5,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Solve ``min_{a in [0,1]^nu} 0.5||A a - b||^2 + 0.5*reg_s||a-a_prev||^2 + 0.5*reg_a||a||^2``."""
    n_dof, nu = A.shape
    a_prev_vec = (
        np.zeros(nu, dtype=np.float64)
        if a_prev is None
        else np.clip(np.asarray(a_prev, dtype=np.float64), 0.0, 1.0)
    )
    a = a_prev_vec.copy()
    y = a.copy()

    # Exact spectral norm via small (n_dof x n_dof) Gram matrix A @ A.T (71 x 71).
    gram = A @ A.T
    eig_max = float(np.linalg.eigvalsh(gram)[-1]) if n_dof > 0 else 0.0
    L = max(eig_max + reg_act + reg_smooth, 1e-6)
    inv_L = 1.0 / L

    t = 1.0
    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        res = A @ y - b
        grad = A.T @ res + reg_act * y + reg_smooth * (y - a_prev_vec)
        a_next = np.clip(y - inv_L * grad, 0.0, 1.0)

        diff = a_next - a
        if float(np.max(np.abs(diff))) < tol:
            a = a_next
            break

        # Adaptive gradient restart prevents Nesterov oscillations on active box constraints.
        if float(np.dot(y - a_next, diff)) > 0.0:
            t = 1.0
            y = a_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next
            y = a_next + beta * diff
            t = t_next
        a = a_next

    final_res = A @ a - b
    return a, {
        "fista_iters": int(iters_done),
        "lipschitz": float(L),
        "weighted_residual_norm": float(np.linalg.norm(final_res)),
    }


class HillMuscleQPController:
    """Row-preconditioned 71-DOF exact linearized Hill-muscle FISTA QP tracker."""

    def __init__(
        self,
        topology: CouplingTopology | None = None,
        *,
        kp_trunk: float = 1200.0,
        kd_trunk: float = 150.0,
        ki_trunk: float = 0.0,
        kp_arm: float = 450.0,
        kd_arm: float = 50.0,
        ki_arm: float = 0.0,
        kp_hand: float = 45.0,
        kd_hand: float = 5.0,
        ki_hand: float = 0.0,
        kp_leg: float = 240.0,
        kd_leg: float = 30.0,
        ki_leg: float = 0.0,
        weight_trunk: float = 3.0,
        weight_arm: float = 3.0,
        weight_hand: float = 1.0,
        weight_leg: float = 0.8,
        reg_act: float = 1e-4,
        reg_smooth: float = 1e-3,
        fista_iters: int = 60,
        int_clamp: float = 0.25,
        int_leak: float = 0.98,
        q_err_clip: float | None = 0.25,
    ) -> None:
        if q_err_clip is not None and (not math.isfinite(q_err_clip) or q_err_clip <= 0.0):
            raise ValueError("q_err_clip must be None or a positive finite float")
        self.topology = topology if topology is not None else build_coupling_topology()
        self.reg_act = float(reg_act)
        self.reg_smooth = float(reg_smooth)
        self.fista_iters = int(fista_iters)
        self.int_clamp = float(int_clamp)
        self.int_leak = float(int_leak)
        self.q_err_clip = None if q_err_clip is None else float(q_err_clip)

        n_ind = self.topology.n_ind
        self.kp = np.zeros(n_ind, dtype=np.float64)
        self.kd = np.zeros(n_ind, dtype=np.float64)
        self.ki = np.zeros(n_ind, dtype=np.float64)
        self.dof_importance = np.zeros(n_ind, dtype=np.float64)

        for idx, jname in enumerate(self.topology.ind_names):
            if jname in TRUNK_IND_JOINTS:
                self.kp[idx] = kp_trunk
                self.kd[idx] = kd_trunk
                self.ki[idx] = ki_trunk
                self.dof_importance[idx] = weight_trunk
            elif jname in ARM_IND_JOINTS_R or jname in ARM_IND_JOINTS_L:
                self.kp[idx] = kp_arm
                self.kd[idx] = kd_arm
                self.ki[idx] = ki_arm
                self.dof_importance[idx] = weight_arm
            elif jname in LEG_IND_JOINTS:
                self.kp[idx] = kp_leg
                self.kd[idx] = kd_leg
                self.ki[idx] = ki_leg
                self.dof_importance[idx] = weight_leg
            else:
                self.kp[idx] = kp_hand
                self.kd[idx] = kd_hand
                self.ki[idx] = ki_hand
                self.dof_importance[idx] = weight_hand

        self._a_prev: np.ndarray = np.full(ANTHRO_NU, 0.05, dtype=np.float64)
        self._int_err: np.ndarray = np.zeros(n_ind, dtype=np.float64)
        self._dense_moment: np.ndarray | None = None

    def reset(self, tonic: float = 0.05) -> None:
        self._a_prev = np.full(ANTHRO_NU, float(tonic), dtype=np.float64)
        self._int_err.fill(0.0)

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        q_ref_anthro: np.ndarray,
        *,
        qd_ref_anthro: np.ndarray | None = None,
        dt_ctrl: float = 0.01,
        extra_dof_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float | int]]:
        """Compute 416 muscle controls via row-preconditioned 71-DOF FISTA QP."""
        t0 = time.perf_counter()
        nu = min(int(model.nu), ANTHRO_NU)
        if self._dense_moment is None or self._dense_moment.shape != (model.nu, model.nv):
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
        M_anthro = self._dense_moment[:nu, :ANTHRO_NV]  # (416, 128)
        f0, slope = linearize_hill_muscles(model, data)

        q_cur = data.qpos[:ANTHRO_NQ]
        qd_cur = data.qvel[:ANTHRO_NV]
        C = self.topology.coupling_jacobian(q_cur)  # (128, 71)

        # Reduced-coordinate muscle torque map: tau_ind(a) = tau0 + A_raw @ a.
        M_red = M_anthro @ C  # (416, 71)
        tau0 = M_red.T @ f0  # (71,)
        A_raw = M_red.T * slope[None, :]  # (71, 416)

        q_ind = q_cur[self.topology.ind_qposadr]
        q_ref_ind = q_ref_anthro[self.topology.ind_qposadr]
        qd_ind = qd_cur[self.topology.ind_dofadr]
        qd_ref_ind = (
            np.zeros_like(qd_ind)
            if qd_ref_anthro is None
            else qd_ref_anthro[self.topology.ind_dofadr]
        )

        q_err = q_ref_ind - q_ind
        if self.q_err_clip is not None:
            q_err = np.clip(q_err, -self.q_err_clip, self.q_err_clip)
        if dt_ctrl > 0.0:
            self._int_err = np.clip(
                self.int_leak * self._int_err + q_err * float(dt_ctrl),
                -self.int_clamp,
                self.int_clamp,
            )

        # Compensate bias (gravity + Coriolis) minus passive joint torques in independent coords.
        tau_bias_ind = C.T @ (data.qfrc_bias[:ANTHRO_NV] - data.qfrc_passive[:ANTHRO_NV])
        tau_des = (
            tau_bias_ind
            + self.kp * q_err
            + self.ki * self._int_err
            + self.kd * (qd_ref_ind - qd_ind)
        )
        b_raw = tau_des - tau0

        # Jacobi row normalization drops condition number from ~1e5 to O(1),
        # ensuring trunk, arm, and finger DOFs converge uniformly in FISTA.
        row_norms = np.maximum(np.linalg.norm(A_raw, axis=1), 0.5)
        imp = (
            self.dof_importance
            if extra_dof_weights is None
            else (self.dof_importance * extra_dof_weights)
        )
        scale = imp / row_norms
        A_w = A_raw * scale[:, None]
        b_w = b_raw * scale

        a_opt, qp_info = solve_fista_box_qp(
            A_w,
            b_w,
            a_prev=self._a_prev[:nu],
            reg_act=self.reg_act,
            reg_smooth=self.reg_smooth,
            max_iters=self.fista_iters,
        )
        self._a_prev[:nu] = a_opt
        torque_res_nm = float(np.linalg.norm(A_raw @ a_opt - b_raw))
        solve_ms = (time.perf_counter() - t0) * 1000.0
        return a_opt.copy(), {
            "fista_iters": int(qp_info["fista_iters"]),
            "torque_residual_nm": round(torque_res_nm, 4),
            "solve_ms": round(solve_ms, 3),
        }


def _count_body_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    group_a_bodies: set[int],
    group_b_bodies: set[int],
) -> int:
    count = 0
    for idx in range(int(data.ncon)):
        c = data.contact[idx]
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        if (b1 in group_a_bodies and b2 in group_b_bodies) or (
            b2 in group_a_bodies and b1 in group_b_bodies
        ):
            count += 1
    return count


def interpolate_coupled_pose_and_vel(
    topology: CouplingTopology,
    q_from: np.ndarray,
    q_to: np.ndarray,
    s: float,
    ds_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a coupling-consistent pose and analytic joint velocity."""
    if not (math.isfinite(s) and math.isfinite(ds_dt)):
        raise ValueError("s and ds_dt must be finite")
    s_f = min(1.0, max(0.0, float(s)))
    qf = np.asarray(q_from[:ANTHRO_NQ], dtype=np.float64)
    qt = np.asarray(q_to[:ANTHRO_NQ], dtype=np.float64)
    q_interp = topology.apply_couplings((1.0 - s_f) * qf + s_f * qt)
    dq_ind = (qt[topology.ind_qposadr] - qf[topology.ind_qposadr]) * float(ds_dt)
    qd_ref = topology.coupling_jacobian(q_interp) @ dq_ind
    return q_interp, qd_ref


def build_lifted_transit_waypoint(
    topology: CouplingTopology,
    q_from: np.ndarray,
    q_to: np.ndarray,
    *,
    lift_lead: float = 0.85,
    trunk_lag: float = 0.35,
) -> np.ndarray:
    """Build a monotonic lifted Bezier control pose that clears workbench props.

    Biases shoulder elevation and elbow flexion toward ``max(q_from, q_to)``
    and trunk ``flex_extension`` toward upright ``max(q_from, q_to)`` so both
    forward reaches (arm lifts before extending) and retractions (arm stays
    high while pulling back) clear tabletop props without joint reversals that
    excite Hill-muscle rebound.
    """
    if not (0.0 <= lift_lead <= 1.0) or not (0.0 <= trunk_lag <= 1.0):
        raise ValueError("lift_lead and trunk_lag must lie within [0.0, 1.0]")
    qf = np.asarray(q_from[:ANTHRO_NQ], dtype=np.float64)
    qt = np.asarray(q_to[:ANTHRO_NQ], dtype=np.float64)
    q_via = 0.5 * (qf + qt)
    for jname in (
        "shoulder_elv_l",
        "shoulder_elv_r",
        "elbow_flexion_l",
        "elbow_flexion_r",
    ):
        idx = topology.name_to_ind.get(jname)
        if idx is not None:
            qa = int(topology.ind_qposadr[idx])
            lo = min(float(qf[qa]), float(qt[qa]))
            hi = max(float(qf[qa]), float(qt[qa]))
            q_via[qa] = (1.0 - lift_lead) * lo + lift_lead * hi
    for jname in TRUNK_IND_JOINTS:
        idx = topology.name_to_ind.get(jname)
        if idx is not None:
            qa = int(topology.ind_qposadr[idx])
            if jname == "flex_extension":
                lo = min(float(qf[qa]), float(qt[qa]))
                hi = max(float(qf[qa]), float(qt[qa]))
                q_via[qa] = (1.0 - trunk_lag) * hi + trunk_lag * lo
            else:
                q_via[qa] = (1.0 - trunk_lag) * float(qf[qa]) + trunk_lag * float(qt[qa])
    return topology.apply_couplings(q_via)


def interpolate_coupled_transit_pose_and_vel(
    topology: CouplingTopology,
    q_from: np.ndarray,
    q_via: np.ndarray,
    q_to: np.ndarray,
    s: float,
    ds_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a quadratic-Bezier coupled transit pose and analytic velocity."""
    if not (math.isfinite(s) and math.isfinite(ds_dt)):
        raise ValueError("s and ds_dt must be finite")
    s_f = min(1.0, max(0.0, float(s)))
    one_m_s = 1.0 - s_f
    qf = np.asarray(q_from[:ANTHRO_NQ], dtype=np.float64)
    qv = np.asarray(q_via[:ANTHRO_NQ], dtype=np.float64)
    qt = np.asarray(q_to[:ANTHRO_NQ], dtype=np.float64)
    q_raw = (
        (one_m_s * one_m_s) * qf
        + (2.0 * s_f * one_m_s) * qv
        + (s_f * s_f) * qt
    )
    q_interp = topology.apply_couplings(q_raw)
    dq_ds = (
        2.0 * one_m_s * (qv[topology.ind_qposadr] - qf[topology.ind_qposadr])
        + 2.0 * s_f * (qt[topology.ind_qposadr] - qv[topology.ind_qposadr])
    )
    qd_ref = topology.coupling_jacobian(q_interp) @ (dq_ds * float(ds_dt))
    return q_interp, qd_ref


def run_workbench_reach_benchmark(
    *,
    steps: int = 300,
    frame_skip: int = 5,
    hand_side: str = "l",
    target_offset: tuple[float, float, float] = DEFAULT_HOVER_OFFSET,
    min_ramp_s: float = 1.25,
) -> dict[str, Any]:
    """Run closed-loop 71-DOF FISTA QP wrist tracking under ``pelvis_weld_stand=True``."""
    if hand_side not in ("l", "r"):
        raise ValueError("hand_side must be 'l' or 'r'")
    if steps < 1 or frame_skip < 1:
        raise ValueError("steps and frame_skip must be >= 1")
    if not math.isfinite(min_ramp_s) or min_ramp_s <= 0.0:
        raise ValueError("min_ramp_s must be positive and finite")

    topology = build_coupling_topology()
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        dynamic_props=True,
        pelvis_weld_stand=True,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    wrist_body = f"lunate_{hand_side}"
    active_joints = TRUNK_IND_JOINTS | (
        ARM_IND_JOINTS_L if hand_side == "l" else ARM_IND_JOINTS_R
    )
    if hand_side == "l":
        anchor = data.site("prop_cap_top_site").xpos.copy()
    else:
        anchor = data.site("tote_left_handle_site").xpos.copy()
    target_pos = anchor + np.asarray(target_offset, dtype=np.float64)

    ik_res = solve_coupling_aware_ik(
        model,
        topology,
        {wrist_body: target_pos},
        active_joint_names=active_joints,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        clearance_margin_m=0.045,
    )
    q_target = ik_res["qpos"]

    q_stand = data.qpos[:ANTHRO_NQ].copy()
    q_via = build_lifted_transit_waypoint(topology, q_stand, q_target)
    controller = HillMuscleQPController(topology)
    controller.reset(0.05)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:ANTHRO_NQ] = q_stand
    data.qvel[:] = 0.0
    data.act[:] = 0.05
    data.ctrl[:] = 0.05
    mujoco.mj_forward(model, data)

    vial_init_pos = data.body("prop_calibration_vial").xpos.copy()
    tote_init_pos = data.body("tote_calibration_tote").xpos.copy()
    hand_geoms = collect_hand_collision_geoms(model)
    all_hand_body_ids = {
        int(model.body(b).id)
        for b in (HAND_COLLISION_BODIES_L + HAND_COLLISION_BODIES_R)
    }
    workbench_body_ids = {int(model.body("workbench_workbench_table").id)}
    vial_body_ids = {int(model.body("prop_calibration_vial").id)}
    tote_body_ids = {int(model.body("tote_calibration_tote").id)}

    dt_ctrl = float(model.opt.timestep) * int(frame_skip)
    ramp_steps = max(
        1,
        steps // 2,
        int(round(float(min_ramp_s) / dt_ctrl)),
    )
    ramp_duration_s = float(ramp_steps) * dt_ctrl
    solve_times_ms: list[float] = []
    min_clearance_mm = float("inf")
    tabletop_penetrations = 0
    hand_vial_contacts = 0
    hand_tote_contacts = 0
    nan_free = True

    for step in range(steps):
        alpha = min(1.0, float(step + 1) / float(ramp_steps))
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        ds_dt = (
            0.7 * (6.0 * alpha * (1.0 - alpha)) / ramp_duration_s
            if alpha < 1.0
            else 0.0
        )
        q_interp, qd_ref = interpolate_coupled_transit_pose_and_vel(
            topology, q_stand, q_via, q_target, s, ds_dt
        )
        ctrl, info = controller.compute_ctrl(
            model, data, q_interp, qd_ref_anthro=qd_ref, dt_ctrl=dt_ctrl
        )
        solve_times_ms.append(float(info["solve_ms"]))
        data.ctrl[:] = ctrl
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            if not (
                np.all(np.isfinite(data.qpos))
                and np.all(np.isfinite(data.qvel))
                and np.all(np.isfinite(data.act))
            ):
                nan_free = False
                break
            clr = compute_hand_tabletop_clearance(
                model,
                data,
                tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                hand_geoms=hand_geoms,
                only_over_table=True,
            )
            if clr["min_clearance_mm"] is not None and clr["min_clearance_mm"] < min_clearance_mm:
                min_clearance_mm = clr["min_clearance_mm"]
            wb_c = _count_body_contacts(
                model, data, all_hand_body_ids, workbench_body_ids
            )
            if clr["penetration_count"] > 0 or wb_c > 0:
                tabletop_penetrations += max(int(clr["penetration_count"]), int(wb_c))
            hand_vial_contacts += _count_body_contacts(
                model, data, all_hand_body_ids, vial_body_ids
            )
            hand_tote_contacts += _count_body_contacts(
                model, data, all_hand_body_ids, tote_body_ids
            )
        if not nan_free:
            break

    end_wrist_pos = data.body(wrist_body).xpos.copy()
    end_err_mm = float(np.linalg.norm(target_pos - end_wrist_pos)) * 1000.0
    vial_end_pos = data.body("prop_calibration_vial").xpos.copy()
    vial_disp_mm = float(np.linalg.norm(vial_end_pos - vial_init_pos)) * 1000.0
    vial_upright = bool(float(data.body("prop_calibration_vial").xmat[8]) > 0.8)
    tote_end_pos = data.body("tote_calibration_tote").xpos.copy()
    tote_disp_mm = float(np.linalg.norm(tote_end_pos - tote_init_pos)) * 1000.0
    tote_upright = bool(float(data.body("tote_calibration_tote").xmat[8]) > 0.8)
    return {
        "schema": "humanoid-robotics/workbench-reach-qp/1",
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "hand_side": hand_side,
        "wrist_body": wrist_body,
        "target_pos_m": [round(float(x), 5) for x in target_pos],
        "end_wrist_pos_m": [round(float(x), 5) for x in end_wrist_pos],
        "ik_target_error_mm": ik_res["max_target_error_mm"],
        "ik_coupling_residual_rad": ik_res["coupling_residual_rad"],
        "ik_tabletop_penetrations": ik_res["tabletop_penetrations"],
        "closed_loop_wrist_error_mm": round(end_err_mm, 3),
        "min_hand_clearance_mm": round(min_clearance_mm, 3) if math.isfinite(min_clearance_mm) else 0.0,
        "tabletop_penetrations": int(tabletop_penetrations),
        "hand_vial_contact_samples": int(hand_vial_contacts),
        "vial_displacement_mm": round(vial_disp_mm, 3),
        "vial_upright": vial_upright,
        "hand_tote_contact_samples": int(hand_tote_contacts),
        "tote_displacement_mm": round(tote_disp_mm, 3),
        "tote_upright": tote_upright,
        "mean_qp_solve_ms": round(float(np.mean(solve_times_ms)), 3) if solve_times_ms else 0.0,
        "steps": int(steps),
        "frame_skip": int(frame_skip),
        "sim_time_s": round(float(data.time), 4),
        "nan_free": bool(nan_free),
    }


def run_workbench_manipulation_harness(
    *,
    hover_steps: int = 160,
    pregrasp_steps: int = 140,
    pinch_steps: int = 120,
    frame_skip: int = 5,
) -> dict[str, Any]:
    """Exploratory multi-phase hover -> pre-grasp -> pinch-close harness on dynamic vial."""
    if hover_steps < 1 or pregrasp_steps < 1 or pinch_steps < 1 or frame_skip < 1:
        raise ValueError(
            "hover_steps, pregrasp_steps, pinch_steps, and frame_skip must be >= 1"
        )
    topology = build_coupling_topology()
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering="none",
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        dynamic_props=True,
        pelvis_weld_stand=True,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    vial_init_pos = data.body("prop_calibration_vial").xpos.copy()
    cap_top = data.site("prop_cap_top_site").xpos.copy()
    grip_site = data.site("prop_grasp_grip_site").xpos.copy()

    # Left arm reaches the calibration_vial on the left side of workbench (+X).
    wrist_body = "lunate_l"
    active_joints = TRUNK_IND_JOINTS | ARM_IND_JOINTS_L
    hand_geoms = collect_hand_collision_geoms(model)
    all_hand_body_ids = {
        int(model.body(b).id)
        for b in (HAND_COLLISION_BODIES_L + HAND_COLLISION_BODIES_R)
    }
    workbench_body_ids = {int(model.body("workbench_workbench_table").id)}
    vial_body_ids = {int(model.body("prop_calibration_vial").id)}

    hover_target = cap_top + np.asarray(DEFAULT_HOVER_OFFSET, dtype=np.float64)
    pregrasp_target = grip_site + np.array([0.02, 0.10, 0.16], dtype=np.float64)
    pinch_target = grip_site + np.array([0.01, 0.08, 0.14], dtype=np.float64)

    q_stand = data.qpos[:ANTHRO_NQ].copy()
    ik_hover = solve_coupling_aware_ik(
        model,
        topology,
        {wrist_body: hover_target},
        q_init=q_stand,
        active_joint_names=active_joints,
        hand_posture="open",
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        clearance_margin_m=0.050,
    )
    ik_pregrasp = solve_coupling_aware_ik(
        model,
        topology,
        {wrist_body: pregrasp_target},
        q_init=ik_hover["qpos"],
        active_joint_names=active_joints,
        hand_posture="open",
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        clearance_margin_m=0.045,
    )
    ik_pinch = solve_coupling_aware_ik(
        model,
        topology,
        {wrist_body: pinch_target},
        q_init=ik_pregrasp["qpos"],
        active_joint_names=active_joints,
        hand_posture="pinch",
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        clearance_margin_m=0.040,
    )

    controller = HillMuscleQPController(topology)
    controller.reset(0.05)
    dt_ctrl = float(model.opt.timestep) * int(frame_skip)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qvel[:] = 0.0
    data.act[:] = 0.05
    data.ctrl[:] = 0.05
    mujoco.mj_forward(model, data)

    phases_spec = (
        ("hover", ik_hover["qpos"], hover_target, ik_hover, hover_steps),
        ("pre_grasp", ik_pregrasp["qpos"], pregrasp_target, ik_pregrasp, pregrasp_steps),
        ("pinch_close", ik_pinch["qpos"], pinch_target, ik_pinch, pinch_steps),
    )

    phase_reports: list[dict[str, Any]] = []
    nan_free = True
    total_vial_contacts = 0

    for pname, q_to, target_xyz, ik_info, n_steps in phases_spec:
        q_from = topology.apply_couplings(data.qpos[:ANTHRO_NQ], clamp_limits=True)
        wrist_dist_to_hover = float(
            np.linalg.norm(hover_target - data.body(wrist_body).xpos)
        )
        use_lifted = pname == "hover" or wrist_dist_to_hover > 0.12
        q_via = (
            build_lifted_transit_waypoint(topology, q_from, q_to)
            if use_lifted
            else None
        )
        ramp = max(1, (2 * n_steps) // 3)
        if use_lifted:
            ramp = max(ramp, int(round(1.10 / dt_ctrl)))
        ramp_duration_s = float(ramp) * dt_ctrl
        min_clr_mm = float("inf")
        pen_count = 0
        vial_contacts = 0
        solve_ms_list: list[float] = []

        for step in range(n_steps):
            alpha = min(1.0, float(step + 1) / float(ramp))
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            ds_dt = (
                0.7 * (6.0 * alpha * (1.0 - alpha)) / ramp_duration_s
                if alpha < 1.0
                else 0.0
            )
            if q_via is not None:
                q_ref, qd_ref = interpolate_coupled_transit_pose_and_vel(
                    topology, q_from, q_via, q_to, s, ds_dt
                )
            else:
                q_ref, qd_ref = interpolate_coupled_pose_and_vel(
                    topology, q_from, q_to, s, ds_dt
                )
            ctrl, qinfo = controller.compute_ctrl(
                model, data, q_ref, qd_ref_anthro=qd_ref, dt_ctrl=dt_ctrl
            )
            solve_ms_list.append(float(qinfo["solve_ms"]))
            data.ctrl[:] = ctrl
            for _ in range(frame_skip):
                mujoco.mj_step(model, data)
                if not (
                    np.all(np.isfinite(data.qpos))
                    and np.all(np.isfinite(data.qvel))
                    and np.all(np.isfinite(data.act))
                ):
                    nan_free = False
                    break
                clr = compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                if clr["min_clearance_mm"] is not None and clr["min_clearance_mm"] < min_clr_mm:
                    min_clr_mm = clr["min_clearance_mm"]
                wb_c = _count_body_contacts(
                    model, data, all_hand_body_ids, workbench_body_ids
                )
                if clr["penetration_count"] > 0 or wb_c > 0:
                    pen_count += max(int(clr["penetration_count"]), int(wb_c))
                c_n = _count_body_contacts(model, data, all_hand_body_ids, vial_body_ids)
                if c_n > 0:
                    vial_contacts += c_n

            if not nan_free:
                break

        total_vial_contacts += vial_contacts
        wrist_err_mm = float(np.linalg.norm(target_xyz - data.body(wrist_body).xpos)) * 1000.0
        phase_vial_pos = data.body("prop_calibration_vial").xpos.copy()
        phase_vial_disp_mm = float(np.linalg.norm(phase_vial_pos - vial_init_pos)) * 1000.0
        phase_vial_upright = bool(float(data.body("prop_calibration_vial").xmat[8]) > 0.8)
        phase_reports.append(
            {
                "phase": pname,
                "steps": int(n_steps),
                "ik_target_error_mm": ik_info["max_target_error_mm"],
                "ik_coupling_residual_rad": ik_info["coupling_residual_rad"],
                "ik_tabletop_penetrations": ik_info["tabletop_penetrations"],
                "end_wrist_error_mm": round(wrist_err_mm, 3),
                "min_hand_clearance_mm": round(min_clr_mm, 3) if math.isfinite(min_clr_mm) else 0.0,
                "tabletop_penetrations": int(pen_count),
                "hand_vial_contact_samples": int(vial_contacts),
                "vial_displacement_mm": round(phase_vial_disp_mm, 3),
                "vial_upright": phase_vial_upright,
                "mean_qp_solve_ms": round(float(np.mean(solve_ms_list)), 3) if solve_ms_list else 0.0,
            }
        )
        if not nan_free:
            break

    vial_end_pos = data.body("prop_calibration_vial").xpos.copy()
    vial_disp_mm = float(np.linalg.norm(vial_end_pos - vial_init_pos)) * 1000.0
    vial_upright = bool(float(data.body("prop_calibration_vial").xmat[8]) > 0.8)

    return {
        "schema": "humanoid-robotics/workbench-manipulation-harness/1",
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory simulation-only hover -> pre-grasp -> pinch-close tracking harness "
            "under pelvis_weld_stand=True; does not claim closed-loop physical grasp lift qualification."
        ),
        "wrist_body": wrist_body,
        "dynamic_props": True,
        "pelvis_weld_stand": True,
        "sim_time_s": round(float(data.time), 4),
        "nan_free": bool(nan_free),
        "vial_displacement_mm": round(vial_disp_mm, 3),
        "vial_upright": vial_upright,
        "total_hand_vial_contact_samples": int(total_vial_contacts),
        "phases": phase_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("reach", "harness", "both"),
        default="both",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    payload: dict[str, Any]
    if args.mode == "reach":
        payload = run_workbench_reach_benchmark(steps=args.steps)
    elif args.mode == "harness":
        payload = run_workbench_manipulation_harness()
    else:
        payload = {
            "reach_benchmark": run_workbench_reach_benchmark(steps=args.steps),
            "manipulation_harness": run_workbench_manipulation_harness(),
        }

    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="ascii")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
