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
4. **Opt-in seven-phase pick/place harness** with typed opposing-finger
   contact dwell, dynamic-object retention, placement, and strict finite
   metrics. This remains an exploratory simulation-only workbench core.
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
        qn = _det_norm(q[3:7])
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


def _det_matmat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """CPU-deterministic matrix product via MuJoCo C loops (independent of OpenBLAS SIMD)."""
    a = np.ascontiguousarray(A, dtype=np.float64)
    b = np.ascontiguousarray(B, dtype=np.float64)
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.float64)
    mujoco.mju_mulMatMat(out, a, b)
    return out


def _det_matmatt(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """CPU-deterministic ``A @ B.T`` via MuJoCo C loops."""
    a = np.ascontiguousarray(A, dtype=np.float64)
    b = np.ascontiguousarray(B, dtype=np.float64)
    out = np.empty((a.shape[0], b.shape[0]), dtype=np.float64)
    mujoco.mju_mulMatMatT(out, a, b)
    return out


def _det_mattmat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """CPU-deterministic ``A.T @ B`` via MuJoCo C loops."""
    a = np.ascontiguousarray(A, dtype=np.float64)
    b = np.ascontiguousarray(B, dtype=np.float64)
    out = np.empty((a.shape[1], b.shape[1]), dtype=np.float64)
    mujoco.mju_mulMatTMat(out, a, b)
    return out


def _det_matvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """CPU-deterministic ``A @ x`` via MuJoCo C loops."""
    a = np.ascontiguousarray(A, dtype=np.float64)
    xv = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty(a.shape[0], dtype=np.float64)
    mujoco.mju_mulMatVec(out, a, xv)
    return out


def _det_mattvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """CPU-deterministic ``A.T @ x`` via MuJoCo C loops."""
    a = np.ascontiguousarray(A, dtype=np.float64)
    xv = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty(a.shape[1], dtype=np.float64)
    mujoco.mju_mulMatTVec(out, a, xv)
    return out


def _det_dot(u: np.ndarray, v: np.ndarray) -> float:
    """CPU-deterministic dot product via MuJoCo C loops."""
    return float(
        mujoco.mju_dot(
            np.ascontiguousarray(u, dtype=np.float64),
            np.ascontiguousarray(v, dtype=np.float64),
        )
    )


def _det_norm(u: np.ndarray) -> float:
    """CPU-deterministic Euclidean norm via MuJoCo C loops."""
    uv = np.ascontiguousarray(u, dtype=np.float64)
    return math.sqrt(max(float(mujoco.mju_dot(uv, uv)), 0.0))


def _det_row_norms(A: np.ndarray) -> np.ndarray:
    """CPU-deterministic row-wise Euclidean norms via MuJoCo C loops."""
    a = np.ascontiguousarray(A, dtype=np.float64)
    out = np.empty(a.shape[0], dtype=np.float64)
    for i in range(a.shape[0]):
        out[i] = math.sqrt(max(float(mujoco.mju_dot(a[i], a[i])), 0.0))
    return out


def _det_chol_solve(H: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """CPU-deterministic SPD linear solve via MuJoCo C Cholesky factorization."""
    n = int(H.shape[0])
    chol = np.ascontiguousarray(H, dtype=np.float64).copy()
    rank = int(mujoco.mju_cholFactor(chol, 0.0))
    if rank != n:
        return np.linalg.solve(H, rhs)
    x = np.empty(n, dtype=np.float64)
    mujoco.mju_cholSolve(x, chol, np.ascontiguousarray(rhs, dtype=np.float64))
    return x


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
            enorm = _det_norm(err)
            if enorm > max_err_m:
                max_err_m = enorm
            jacp.fill(0.0)
            mujoco.mj_jacBody(model, data_ik, jacp, None, bid)
            J_act = _det_matmat(jacp[:, :ANTHRO_NV], C_act)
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
                    Jz_act = _det_matmat(jacp[2:3, :ANTHRO_NV], C_act)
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
        H = _det_mattmat(J_stack, J_stack) + (damping * damping) * np.eye(
            n_act, dtype=np.float64
        )
        rhs = _det_mattvec(J_stack, e_stack)
        dq_act = _det_chol_solve(H, rhs)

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
    reg_smooth: float | np.ndarray = 1e-2,
    max_iters: int = 45,
    tol: float = 1e-5,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Solve ``min_{a in [0,1]^nu} 0.5||A a - b||^2 + 0.5*reg_s||a-a_prev||^2 + 0.5*reg_a||a||^2``."""
    A_c = np.ascontiguousarray(A, dtype=np.float64)
    b_c = np.ascontiguousarray(b, dtype=np.float64)
    n_dof, nu = A_c.shape
    a_prev_vec = (
        np.zeros(nu, dtype=np.float64)
        if a_prev is None
        else np.clip(np.ascontiguousarray(a_prev, dtype=np.float64), 0.0, 1.0)
    )
    a = a_prev_vec.copy()
    y = a.copy()

    # Deterministic spectral-norm upper bound via small (n_dof x n_dof) Gram matrix
    # using MuJoCo C matrix ops (immune to OpenBLAS SIMD differences across CPUs).
    if n_dof > 0:
        gram = _det_matmatt(A_c, A_c)
        v = np.ones(n_dof, dtype=np.float64) / math.sqrt(float(n_dof))
        eig_max = 0.0
        for _ in range(30):
            gv = _det_matvec(gram, v)
            nrm = _det_norm(gv)
            if nrm <= 1e-18:
                eig_max = 0.0
                break
            v = gv / nrm
            eig_max = _det_dot(v, _det_matvec(gram, v))
        eig_max *= 1.01
    else:
        eig_max = 0.0
    reg_s_max = (
        float(np.max(reg_smooth))
        if isinstance(reg_smooth, np.ndarray)
        else float(reg_smooth)
    )
    L = max(eig_max + reg_act + reg_s_max, 1e-6)
    inv_L = 1.0 / L

    t = 1.0
    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        res = _det_matvec(A_c, y) - b_c
        grad = _det_mattvec(A_c, res) + reg_act * y + reg_smooth * (y - a_prev_vec)
        a_next = np.clip(y - inv_L * grad, 0.0, 1.0)

        diff = a_next - a
        if float(np.max(np.abs(diff))) < tol:
            a = a_next
            break

        # Adaptive gradient restart prevents Nesterov oscillations on active box constraints.
        if _det_dot(y - a_next, diff) > 0.0:
            t = 1.0
            y = a_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next
            y = a_next + beta * diff
            t = t_next
        a = a_next

    final_res = _det_matvec(A_c, a) - b_c
    return a, {
        "fista_iters": int(iters_done),
        "lipschitz": float(L),
        "weighted_residual_norm": _det_norm(final_res),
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
        M_red = _det_matmat(M_anthro, C)  # (416, 71)
        tau0 = _det_mattvec(M_red, f0)  # (71,)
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
        tau_bias_ind = _det_mattvec(C, data.qfrc_bias[:ANTHRO_NV] - data.qfrc_passive[:ANTHRO_NV])
        tau_des = (
            tau_bias_ind
            + self.kp * q_err
            + self.ki * self._int_err
            + self.kd * (qd_ref_ind - qd_ind)
        )
        b_raw = tau_des - tau0

        # Jacobi row normalization drops condition number from ~1e5 to O(1),
        # ensuring trunk, arm, and finger DOFs converge uniformly in FISTA.
        row_norms = np.maximum(_det_row_norms(A_raw), 0.5)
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
        torque_res_nm = _det_norm(_det_matvec(A_raw, a_opt) - b_raw)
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
    qd_ref = _det_matvec(topology.coupling_jacobian(q_interp), dq_ind)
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
    qd_ref = _det_matvec(topology.coupling_jacobian(q_interp), dq_ds * float(ds_dt))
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


PICK_PLACE_SCHEMA = "humanoid-robotics/workbench-pick-place-harness/1"
PICK_PLACE_GAUNTLET_SCHEMA = "humanoid-robotics/workbench-pick-place-gauntlet/1"
MULTI_AXIS_GAUNTLET_SCHEMA = "humanoid-robotics/workbench-multi-axis-gauntlet/1"
VIAL_TO_TOTE_SCHEMA = "humanoid-robotics/workbench-vial-to-tote-harness/1"
VIAL_TO_TOTE_GAUNTLET_SCHEMA = "humanoid-robotics/workbench-vial-to-tote-gauntlet/1"
WRIST_VELOCITY_JOINTS_L: tuple[str, ...] = ("pro_sup_l", "deviation_l", "flexion_l")
PICK_PLACE_PHASE_NAMES: tuple[str, ...] = (
    "hover",
    "pre_grasp",
    "pinch_close",
    "lift",
    "hold",
    "transport",
    "place",
)
_PICK_PLACE_CONTACT_GROUPS: tuple[str, ...] = (
    "thumb",
    "index",
    "other_left_hand",
    "right_hand",
    "left_hand_table",
    "right_hand_table",
    "vial_table",
    "vial_tote",
)


@dataclass(frozen=True)
class TypedBodyContact:
    """One actual MuJoCo body-pair contact and its contact-frame normal force."""

    body_name: str
    other_body_name: str
    geom_name: str
    other_geom_name: str
    normal_force_n: float


@dataclass(frozen=True)
class PinchContactSample:
    """Typed per-substep evidence for the two required opposing fingertips."""

    thumb_normal_force_n: float = 0.0
    index_normal_force_n: float = 0.0
    other_left_hand_contacts: int = 0
    right_hand_contacts: int = 0
    finite: bool = True


@dataclass(frozen=True)
class HandTactileFeedback:
    """Robot-internal fingertip tactile forces and proprioceptive grip cues.

    Reads only real MuJoCo contact forces on ``distal_thumb_<side>`` and
    ``distph2_<side>`` against non-robot, non-table, non-world contacts plus
    robot-internal fingertip separation. Never reads external object pose,
    mass, or friction parameters.
    """

    thumb_normal_force_n: float = 0.0
    thumb_shear_force_n: float = 0.0
    index_normal_force_n: float = 0.0
    index_shear_force_n: float = 0.0
    max_shear_ratio: float = 0.0
    fingertip_gap_m: float = 0.0
    finite: bool = True


def _robot_body_ids(model: mujoco.MjModel) -> frozenset[int]:
    """Return body IDs belonging to the Anthro-01 kinematic tree."""
    root_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Full Body"))
    if root_body >= 1:
        root_id = int(model.body_rootid[root_body])
        return frozenset(
            bid for bid in range(1, int(model.nbody)) if int(model.body_rootid[bid]) == root_id
        )
    return frozenset(range(1, min(int(model.nbody), 104)))


def read_hand_tactile_feedback(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    hand_side: str = "l",
    robot_body_ids: frozenset[int] | set[int] | None = None,
    table_body_id: int | None = None,
    thumb_body_id: int | None = None,
    index_body_id: int | None = None,
    thumb_geom_id: int | None = None,
    index_geom_id: int | None = None,
    force_buf: np.ndarray | None = None,
) -> HandTactileFeedback:
    """Sample fingertip normal/shear tactile forces and proprioceptive gap."""
    if hand_side not in ("l", "r"):
        raise ValueError("hand_side must be 'l' or 'r'")
    robot_ids: frozenset[int] | set[int] = (
        _robot_body_ids(model) if robot_body_ids is None else robot_body_ids
    )
    if table_body_id is None:
        try:
            tbl_id = int(model.body("workbench_workbench_table").id)
        except KeyError:
            tbl_id = -1
    else:
        tbl_id = int(table_body_id)
    if thumb_body_id is None:
        try:
            th_bid = int(model.body(f"distal_thumb_{hand_side}").id)
        except KeyError:
            th_bid = -1
    else:
        th_bid = int(thumb_body_id)
    if index_body_id is None:
        try:
            ix_bid = int(model.body(f"distph2_{hand_side}").id)
        except KeyError:
            ix_bid = -1
    else:
        ix_bid = int(index_body_id)
    if thumb_geom_id is None:
        th_gid = int(
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, f"distal_thumb_coll_{hand_side}"
            )
        )
    else:
        th_gid = int(thumb_geom_id)
    if index_geom_id is None:
        ix_gid = int(
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, f"distph2_coll_{hand_side}"
            )
        )
    else:
        ix_gid = int(index_geom_id)

    buf = np.zeros(6, dtype=np.float64) if force_buf is None else force_buf
    th_n = 0.0
    th_t = 0.0
    ix_n = 0.0
    ix_t = 0.0
    finite = True

    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        b1 = int(model.geom_bodyid[int(contact.geom1)])
        b2 = int(model.geom_bodyid[int(contact.geom2)])
        if b1 in robot_ids and b2 in robot_ids:
            continue
        if b1 == 0 or b2 == 0:
            continue
        if tbl_id >= 0 and (b1 == tbl_id or b2 == tbl_id):
            continue
        is_thumb = th_bid >= 0 and (b1 == th_bid or b2 == th_bid)
        is_index = ix_bid >= 0 and (b1 == ix_bid or b2 == ix_bid)
        if not is_thumb and not is_index:
            continue
        buf.fill(0.0)
        mujoco.mj_contactForce(model, data, contact_index, buf)
        f0 = float(buf[0])
        f1 = float(buf[1])
        f2 = float(buf[2])
        if not (math.isfinite(f0) and math.isfinite(f1) and math.isfinite(f2)):
            finite = False
            continue
        fn = max(0.0, f0)
        ft = math.hypot(f1, f2)
        if is_thumb:
            th_n += fn
            th_t += ft
        if is_index:
            ix_n += fn
            ix_t += ft

    th_ratio = th_t / max(th_n, 0.5) if th_n > 1e-4 else 0.0
    ix_ratio = ix_t / max(ix_n, 0.5) if ix_n > 1e-4 else 0.0
    max_shear_ratio = max(th_ratio, ix_ratio)

    gap_m = 0.0
    if th_gid >= 0 and ix_gid >= 0:
        diff = data.geom_xpos[ix_gid] - data.geom_xpos[th_gid]
        if np.all(np.isfinite(diff)):
            gap_m = _det_norm(diff)
        else:
            finite = False

    return HandTactileFeedback(
        thumb_normal_force_n=th_n,
        thumb_shear_force_n=th_t,
        index_normal_force_n=ix_n,
        index_shear_force_n=ix_t,
        max_shear_ratio=max_shear_ratio,
        fingertip_gap_m=gap_m,
        finite=finite,
    )


def read_bilateral_hand_tactile_feedback(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    robot_body_ids: frozenset[int] | set[int] | None = None,
    table_body_id: int | None = None,
) -> dict[str, HandTactileFeedback]:
    """Sample symmetric zero-oracle fingertip tactile feedback on both hands."""
    robot_ids: frozenset[int] | set[int] = (
        _robot_body_ids(model) if robot_body_ids is None else robot_body_ids
    )
    buf = np.zeros(6, dtype=np.float64)
    return {
        "r": read_hand_tactile_feedback(
            model,
            data,
            hand_side="r",
            robot_body_ids=robot_ids,
            table_body_id=table_body_id,
            force_buf=buf,
        ),
        "l": read_hand_tactile_feedback(
            model,
            data,
            hand_side="l",
            robot_body_ids=robot_ids,
            table_body_id=table_body_id,
            force_buf=buf,
        ),
    }


@dataclass(frozen=True)
class PickPlaceContactSnapshot:
    """Separated vial/hand/table contact evidence from one physics substep."""

    thumb: tuple[TypedBodyContact, ...] = ()
    index: tuple[TypedBodyContact, ...] = ()
    other_left_hand: tuple[TypedBodyContact, ...] = ()
    right_hand: tuple[TypedBodyContact, ...] = ()
    left_hand_table: tuple[TypedBodyContact, ...] = ()
    right_hand_table: tuple[TypedBodyContact, ...] = ()
    vial_table: tuple[TypedBodyContact, ...] = ()
    vial_tote: tuple[TypedBodyContact, ...] = ()
    finite: bool = True

    def pinch_sample(self) -> PinchContactSample:
        thumb_force, thumb_finite = _positive_normal_force(self.thumb)
        index_force, index_finite = _positive_normal_force(self.index)
        return PinchContactSample(
            thumb_normal_force_n=thumb_force,
            index_normal_force_n=index_force,
            other_left_hand_contacts=len(self.other_left_hand),
            right_hand_contacts=len(self.right_hand),
            finite=self.finite and thumb_finite and index_finite,
        )


def _positive_normal_force(records: tuple[TypedBodyContact, ...]) -> tuple[float, bool]:
    total = 0.0
    finite = True
    for record in records:
        force = float(record.normal_force_n)
        if not math.isfinite(force):
            finite = False
            continue
        total += max(0.0, force)
    return total, finite


def _nullable_float(value: float, digits: int = 6) -> float | None:
    value_f = float(value)
    return round(value_f, digits) if math.isfinite(value_f) else None


def _nullable_vector(value: np.ndarray | tuple[float, float, float]) -> list[float] | None:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        return None
    return [round(float(x), 6) for x in array]


def _required_vector3(value: np.ndarray | tuple[float, float, float], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite three-vector")
    return array.copy()


def build_pick_place_targets(
    vial_base_pos: np.ndarray | tuple[float, float, float],
    cap_top_pos: np.ndarray | tuple[float, float, float],
    grip_pos: np.ndarray | tuple[float, float, float],
    prop_zone_pos: np.ndarray | tuple[float, float, float],
    *,
    lift_height_m: float = 0.08,
) -> dict[str, np.ndarray]:
    """Freeze all object and wrist targets from the initial calibrated scene."""
    if not math.isfinite(lift_height_m) or lift_height_m <= 0.0:
        raise ValueError("lift_height_m must be positive and finite")
    vial = _required_vector3(vial_base_pos, "vial_base_pos")
    cap = _required_vector3(cap_top_pos, "cap_top_pos")
    grip = _required_vector3(grip_pos, "grip_pos")
    zone = _required_vector3(prop_zone_pos, "prop_zone_pos")
    lift = np.array([0.0, 0.0, float(lift_height_m)], dtype=np.float64)
    place = np.array([zone[0], zone[1], vial[2]], dtype=np.float64)
    xy_transport = np.array([place[0] - vial[0], place[1] - vial[1], 0.0])
    pinch_wrist = grip + np.array([0.02, 0.10, 0.11], dtype=np.float64)
    return {
        "hover_wrist": cap + np.asarray(DEFAULT_HOVER_OFFSET, dtype=np.float64),
        "pre_grasp_wrist": grip + np.array([0.02, 0.10, 0.16], dtype=np.float64),
        "pinch_wrist": pinch_wrist,
        "pinch_thumb": grip + np.array([0.03, 0.0, 0.064], dtype=np.float64),
        "pinch_index": grip + np.array([-0.03, 0.0, 0.064], dtype=np.float64),
        "lift_wrist": pinch_wrist + lift,
        "hold_wrist": pinch_wrist + lift,
        "transport_wrist": pinch_wrist + xy_transport + lift,
        "place_wrist": pinch_wrist + xy_transport,
        "lift_object": vial + lift,
        "transport_object": place + lift,
        "place_object": place,
    }


def collect_pick_place_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> PickPlaceContactSnapshot:
    """Collect typed real contacts and normal forces without inferring attachment."""
    left_ids = {int(model.body(name).id) for name in HAND_COLLISION_BODIES_L}
    right_ids = {int(model.body(name).id) for name in HAND_COLLISION_BODIES_R}
    thumb_id = int(model.body("distal_thumb_l").id)
    index_id = int(model.body("distph2_l").id)
    vial_id = int(model.body("prop_calibration_vial").id)
    table_id = int(model.body("workbench_workbench_table").id)
    tote_id = int(model.body("tote_calibration_tote").id)
    grouped: dict[str, list[TypedBodyContact]] = {
        name: [] for name in _PICK_PLACE_CONTACT_GROUPS
    }
    finite = True
    force = np.zeros(6, dtype=np.float64)

    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        force.fill(0.0)
        mujoco.mj_contactForce(model, data, contact_index, force)
        normal_force = float(force[0])
        if not math.isfinite(normal_force):
            finite = False

        oriented = (
            (body1, body2, geom1, geom2),
            (body2, body1, geom2, geom1),
        )
        for body_id, other_id, geom_id, other_geom_id in oriented:
            group = None
            record_body = body_id
            if body_id == thumb_id and other_id == vial_id:
                group = "thumb"
            elif body_id == index_id and other_id == vial_id:
                group = "index"
            elif body_id in left_ids and other_id == vial_id:
                group = "other_left_hand"
            elif body_id in right_ids and other_id == vial_id:
                group = "right_hand"
            elif body_id in left_ids and other_id == table_id:
                group = "left_hand_table"
            elif body_id in right_ids and other_id == table_id:
                group = "right_hand_table"
            elif body_id == vial_id and other_id == table_id:
                group = "vial_table"
                record_body = vial_id
            elif body_id == vial_id and other_id == tote_id:
                group = "vial_tote"
                record_body = vial_id
            if group is None:
                continue
            grouped[group].append(
                TypedBodyContact(
                    body_name=str(model.body(record_body).name),
                    other_body_name=str(model.body(other_id).name),
                    geom_name=str(model.geom(geom_id).name),
                    other_geom_name=str(model.geom(other_geom_id).name),
                    normal_force_n=normal_force,
                )
            )
            break

    return PickPlaceContactSnapshot(
        thumb=tuple(grouped["thumb"]),
        index=tuple(grouped["index"]),
        other_left_hand=tuple(grouped["other_left_hand"]),
        right_hand=tuple(grouped["right_hand"]),
        left_hand_table=tuple(grouped["left_hand_table"]),
        right_hand_table=tuple(grouped["right_hand_table"]),
        vial_table=tuple(grouped["vial_table"]),
        vial_tote=tuple(grouped["vial_tote"]),
        finite=finite,
    )


def evaluate_grasp_dwell(
    samples: list[PinchContactSample] | tuple[PinchContactSample, ...],
    *,
    required_dwell_substeps: int = 5,
    min_normal_force_n: float = 1e-5,
) -> dict[str, Any]:
    """Require simultaneous positive thumb/index force for consecutive substeps."""
    if required_dwell_substeps < 1:
        raise ValueError("required_dwell_substeps must be >= 1")
    if not math.isfinite(min_normal_force_n) or min_normal_force_n <= 0.0:
        raise ValueError("min_normal_force_n must be positive and finite")
    qualified = 0
    current_dwell = 0
    max_dwell = 0
    for sample in samples:
        thumb = float(sample.thumb_normal_force_n)
        index = float(sample.index_normal_force_n)
        is_qualified = bool(
            sample.finite
            and math.isfinite(thumb)
            and math.isfinite(index)
            and thumb >= min_normal_force_n
            and index >= min_normal_force_n
        )
        if is_qualified:
            qualified += 1
            current_dwell += 1
            max_dwell = max(max_dwell, current_dwell)
        else:
            current_dwell = 0
    return {
        "actual_substeps": int(len(samples)),
        "required_dwell_substeps": int(required_dwell_substeps),
        "qualified_substeps": int(qualified),
        "max_consecutive_qualified_substeps": int(max_dwell),
        "end_consecutive_qualified_substeps": int(current_dwell),
        "acquired": bool(current_dwell >= required_dwell_substeps),
    }


def pick_place_state_is_finite(data: mujoco.MjData) -> bool:
    """Check dynamic state and computed actuator/constraint-adjacent arrays."""
    return bool(
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
        and np.all(np.isfinite(data.act))
        and np.all(np.isfinite(data.qacc))
        and np.all(np.isfinite(data.actuator_force))
        and np.all(np.isfinite(data.ctrl))
    )



def _finite_position_rows(values: Any) -> np.ndarray | None:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 1:
        return None
    return array if np.all(np.isfinite(array)) else None


def _speed_rows(positions: np.ndarray, dt_s: float) -> np.ndarray | None:
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        return None
    speeds = np.full(positions.shape[0], np.nan, dtype=np.float64)
    if positions.shape[0] > 1:
        speeds[1:] = np.linalg.norm(np.diff(positions, axis=0), axis=1) / float(dt_s)
    return speeds


def compute_wrist_local_offset(
    object_pos: np.ndarray | tuple[float, float, float],
    wrist_pos: np.ndarray | tuple[float, float, float],
    wrist_xmat: np.ndarray | tuple[float, ...],
) -> np.ndarray:
    """Express ``object_pos - wrist_pos`` in the wrist body's local frame."""
    obj = _required_vector3(object_pos, "object_pos")
    wrist = _required_vector3(wrist_pos, "wrist_pos")
    mat = np.asarray(wrist_xmat, dtype=np.float64)
    if mat.shape == (9,):
        mat = mat.reshape(3, 3)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        raise ValueError("wrist_xmat must be a finite 3x3 rotation matrix")
    return mat.T @ (obj - wrist)


def compute_wrist_relative_slip_metrics(
    relative_positions: Any,
    reference_relative_position: np.ndarray | tuple[float, float, float],
) -> dict[str, Any]:
    """Measure object/wrist relative-position change against a frozen grasp anchor."""
    positions = _finite_position_rows(relative_positions)
    reference = np.asarray(reference_relative_position, dtype=np.float64)
    unavailable = {
        "actual_substeps": 0,
        "initial_wrist_relative_slip_mm": None,
        "max_wrist_relative_slip_mm": None,
        "end_wrist_relative_slip_mm": None,
    }
    if positions is None or reference.shape != (3,) or not np.all(np.isfinite(reference)):
        return unavailable
    slip_mm = np.linalg.norm(positions - reference[None, :], axis=1) * 1000.0
    return {
        "actual_substeps": int(positions.shape[0]),
        "initial_wrist_relative_slip_mm": _nullable_float(slip_mm[0], 4),
        "max_wrist_relative_slip_mm": _nullable_float(np.max(slip_mm), 4),
        "end_wrist_relative_slip_mm": _nullable_float(slip_mm[-1], 4),
    }


def compute_lift_metrics(
    object_positions: Any,
    *,
    initial_base_z_m: float,
    tabletop_z_m: float,
    clear_height_m: float,
) -> dict[str, Any]:
    """Report actual base-height gains and clear-of-table evidence."""
    positions = _finite_position_rows(object_positions)
    scalars = (initial_base_z_m, tabletop_z_m, clear_height_m)
    unavailable = {
        "actual_substeps": 0,
        "initial_height_gain_mm": None,
        "max_height_gain_mm": None,
        "end_height_gain_mm": None,
        "end_base_above_table_mm": None,
        "end_clear_of_table": None,
    }
    if positions is None or not all(math.isfinite(float(v)) for v in scalars):
        return unavailable
    if clear_height_m < 0.0:
        return unavailable
    gains_mm = (positions[:, 2] - float(initial_base_z_m)) * 1000.0
    end_above_mm = (float(positions[-1, 2]) - float(tabletop_z_m)) * 1000.0
    return {
        "actual_substeps": int(positions.shape[0]),
        "initial_height_gain_mm": _nullable_float(gains_mm[0], 4),
        "max_height_gain_mm": _nullable_float(np.max(gains_mm), 4),
        "end_height_gain_mm": _nullable_float(gains_mm[-1], 4),
        "end_base_above_table_mm": _nullable_float(end_above_mm, 4),
        "end_clear_of_table": bool(end_above_mm >= float(clear_height_m) * 1000.0),
    }


def compute_hold_metrics(object_positions: Any, *, dt_s: float) -> dict[str, Any]:
    """Measure hold drift and finite-difference object speeds over actual samples."""
    positions = _finite_position_rows(object_positions)
    unavailable = {
        "actual_substeps": 0,
        "max_hold_drift_mm": None,
        "end_hold_drift_mm": None,
        "max_object_speed_mps": None,
        "end_object_speed_mps": None,
    }
    if positions is None:
        return unavailable
    drift_mm = np.linalg.norm(positions - positions[0][None, :], axis=1) * 1000.0
    speeds = _speed_rows(positions, dt_s)
    valid_speeds = None if speeds is None else speeds[np.isfinite(speeds)]
    return {
        "actual_substeps": int(positions.shape[0]),
        "max_hold_drift_mm": _nullable_float(np.max(drift_mm), 4),
        "end_hold_drift_mm": _nullable_float(drift_mm[-1], 4),
        "max_object_speed_mps": (
            _nullable_float(np.max(valid_speeds))
            if valid_speeds is not None and valid_speeds.size
            else None
        ),
        "end_object_speed_mps": (
            _nullable_float(speeds[-1])
            if speeds is not None and math.isfinite(float(speeds[-1]))
            else None
        ),
    }


def compute_transport_metrics(
    object_positions: Any,
    *,
    target_position: np.ndarray | tuple[float, float, float],
    tote_positions: Any,
    initial_tote_position: np.ndarray | tuple[float, float, float],
) -> dict[str, Any]:
    """Measure fixed-target tracking and unwanted dynamic-tote displacement."""
    positions = _finite_position_rows(object_positions)
    tote = _finite_position_rows(tote_positions)
    target = np.asarray(target_position, dtype=np.float64)
    tote_initial = np.asarray(initial_tote_position, dtype=np.float64)
    unavailable = {
        "actual_substeps": 0,
        "max_target_error_mm": None,
        "end_target_error_mm": None,
        "end_xy_target_error_mm": None,
        "max_tote_displacement_mm": None,
        "end_tote_displacement_mm": None,
    }
    if (
        positions is None
        or tote is None
        or tote.shape != positions.shape
        or target.shape != (3,)
        or tote_initial.shape != (3,)
        or not np.all(np.isfinite(target))
        or not np.all(np.isfinite(tote_initial))
    ):
        return unavailable
    errors_mm = np.linalg.norm(positions - target[None, :], axis=1) * 1000.0
    tote_displacement_mm = np.linalg.norm(tote - tote_initial[None, :], axis=1) * 1000.0
    end_xy_error_mm = float(
        np.linalg.norm(positions[-1, :2] - target[:2]) * 1000.0
    )
    return {
        "actual_substeps": int(positions.shape[0]),
        "max_target_error_mm": _nullable_float(np.max(errors_mm), 4),
        "end_target_error_mm": _nullable_float(errors_mm[-1], 4),
        "end_xy_target_error_mm": _nullable_float(end_xy_error_mm, 4),
        "max_tote_displacement_mm": _nullable_float(np.max(tote_displacement_mm), 4),
        "end_tote_displacement_mm": _nullable_float(tote_displacement_mm[-1], 4),
    }


def compute_placement_metrics(
    object_positions: Any,
    upright_cosines: Any,
    table_supported: Any,
    hand_released: Any,
    *,
    place_target: np.ndarray | tuple[float, float, float],
    dt_s: float,
    max_settling_speed_mps: float,
    required_settle_dwell_substeps: int,
) -> dict[str, Any]:
    """Measure final placement, support/release, upright pose, and end-settling dwell."""
    unavailable = {
        "actual_substeps": 0,
        "final_horizontal_error_mm": None,
        "final_base_height_error_mm": None,
        "upright_cosine": None,
        "upright_tilt_deg": None,
        "table_supported": None,
        "hand_released": None,
        "hand_release_dwell_substeps": None,
        "end_settling_speed_mps": None,
        "max_settling_speed_mps": None,
        "settled_dwell_substeps": None,
        "settled": None,
    }
    positions = _finite_position_rows(object_positions)
    target = np.asarray(place_target, dtype=np.float64)
    try:
        cosines = np.asarray(upright_cosines, dtype=np.float64)
        support = np.asarray(table_supported, dtype=bool)
        released = np.asarray(hand_released, dtype=bool)
    except (TypeError, ValueError):
        return unavailable
    if (
        positions is None
        or target.shape != (3,)
        or not np.all(np.isfinite(target))
        or cosines.shape != (positions.shape[0],)
        or support.shape != (positions.shape[0],)
        or released.shape != (positions.shape[0],)
        or not np.all(np.isfinite(cosines))
        or not math.isfinite(dt_s)
        or dt_s <= 0.0
        or not math.isfinite(max_settling_speed_mps)
        or max_settling_speed_mps < 0.0
        or required_settle_dwell_substeps < 1
    ):
        return unavailable

    speeds = _speed_rows(positions, dt_s)
    assert speeds is not None
    valid_speeds = speeds[np.isfinite(speeds)]
    release_dwell = 0
    for is_released in released[::-1]:
        if not bool(is_released):
            break
        release_dwell += 1
    settle_dwell = 0
    for index in range(positions.shape[0] - 1, -1, -1):
        if not (
            bool(support[index])
            and bool(released[index])
            and math.isfinite(float(speeds[index]))
            and float(speeds[index]) <= float(max_settling_speed_mps)
        ):
            break
        settle_dwell += 1

    upright_cosine = float(cosines[-1])
    horizontal_error_mm = float(
        np.linalg.norm(positions[-1, :2] - target[:2]) * 1000.0
    )
    base_height_error_mm = abs(float(positions[-1, 2] - target[2])) * 1000.0
    return {
        "actual_substeps": int(positions.shape[0]),
        "final_horizontal_error_mm": _nullable_float(horizontal_error_mm, 4),
        "final_base_height_error_mm": _nullable_float(base_height_error_mm, 4),
        "upright_cosine": _nullable_float(upright_cosine),
        "upright_tilt_deg": _nullable_float(
            math.degrees(math.acos(min(1.0, max(-1.0, upright_cosine)))), 4
        ),
        "table_supported": bool(support[-1]),
        "hand_released": bool(released[-1]),
        "hand_release_dwell_substeps": int(release_dwell),
        "end_settling_speed_mps": _nullable_float(speeds[-1]),
        "max_settling_speed_mps": (
            _nullable_float(np.max(valid_speeds)) if valid_speeds.size else None
        ),
        "settled_dwell_substeps": int(settle_dwell),
        "settled": bool(settle_dwell >= required_settle_dwell_substeps),
    }


def placement_failure_reasons(
    metrics: dict[str, Any],
    thresholds: dict[str, float | int],
) -> list[str]:
    """Fail closed on absent or out-of-threshold placement evidence."""
    required_numbers = (
        "final_horizontal_error_mm",
        "final_base_height_error_mm",
        "upright_cosine",
        "end_settling_speed_mps",
    )
    if any(metrics.get(name) is None for name in required_numbers):
        return ["placement_metrics_unavailable"]
    reasons: list[str] = []
    if float(metrics["final_horizontal_error_mm"]) > float(
        thresholds["max_place_horizontal_error_m"]
    ) * 1000.0:
        reasons.append("place_horizontal_error_above_threshold")
    if float(metrics["final_base_height_error_mm"]) > float(
        thresholds["max_place_base_height_error_m"]
    ) * 1000.0:
        reasons.append("place_base_height_error_above_threshold")
    if float(metrics["upright_cosine"]) < float(thresholds["min_upright_cosine"]):
        reasons.append("place_upright_cosine_below_threshold")
    if metrics.get("table_supported") is not True:
        reasons.append("place_table_support_not_confirmed")
    if metrics.get("hand_released") is not True:
        reasons.append("place_hand_release_not_confirmed")
    if float(metrics["end_settling_speed_mps"]) > float(
        thresholds["max_settling_speed_mps"]
    ):
        reasons.append("place_settling_speed_above_threshold")
    if int(metrics.get("settled_dwell_substeps") or 0) < int(
        thresholds["settle_dwell_substeps"]
    ):
        reasons.append("place_settle_dwell_below_threshold")
    return reasons


def _contact_group_report(records: tuple[TypedBodyContact, ...]) -> dict[str, Any]:
    force, finite = _positive_normal_force(records)
    maxima = [
        max(0.0, float(record.normal_force_n))
        for record in records
        if math.isfinite(float(record.normal_force_n))
    ]
    return {
        "contact_count": int(len(records)),
        "positive_normal_force_sum_n": _nullable_float(force) if finite else None,
        "max_normal_force_n": _nullable_float(max(maxima)) if maxima else 0.0,
        "bodies": sorted({record.body_name for record in records}),
    }


def _phase_contact_evidence(
    snapshots: list[PickPlaceContactSnapshot],
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "actual_substeps": int(len(snapshots)),
    }
    for group in _PICK_PLACE_CONTACT_GROUPS:
        records_by_step = [getattr(snapshot, group) for snapshot in snapshots]
        evidence[f"{group}_contact_substeps"] = sum(
            bool(records) for records in records_by_step
        )
        maxima: list[float] = []
        forces_finite = True
        for records in records_by_step:
            force, finite = _positive_normal_force(records)
            forces_finite = forces_finite and finite
            if finite:
                maxima.append(force)
        evidence[f"max_{group}_normal_force_n"] = (
            _nullable_float(max(maxima))
            if snapshots and forces_finite and maxima
            else (0.0 if snapshots and forces_finite else None)
        )
    evidence["end"] = (
        {
            group: _contact_group_report(getattr(snapshots[-1], group))
            for group in _PICK_PLACE_CONTACT_GROUPS
        }
        if snapshots
        else None
    )
    return evidence



def _new_pick_place_trace() -> dict[str, Any]:
    return {
        "grasp": [],
        "contacts": [],
        "object": [],
        "wrist": [],
        "wrist_local_object": [],
        "upright": [],
        "tote": [],
        "min_hand_clearance_mm": math.inf,
        "hand_penetration_substeps": 0,
        "max_hand_penetration_count": 0,
    }



def grasp_phase_failure_reasons(
    phase_name: str,
    metrics: dict[str, Any],
    thresholds: dict[str, float | int],
) -> list[str]:
    """Gate both phase-long retention and actual opposing contact at phase end."""
    reasons: list[str] = []
    retention = metrics.get("grasp_retention_ratio")
    if retention is None or float(retention) < float(
        thresholds["min_grasp_retention_ratio"]
    ):
        reasons.append(f"{phase_name}_grasp_retention_below_threshold")
    if metrics.get("end_grasp_retained") is not True:
        reasons.append(f"{phase_name}_grasp_not_retained_at_end")
    slip = metrics.get("max_wrist_relative_slip_mm")
    if slip is None or float(slip) > float(
        thresholds["max_wrist_relative_slip_m"]
    ) * 1000.0:
        reasons.append(f"{phase_name}_wrist_relative_slip_above_threshold")
    return reasons


def evaluate_pick_place_ik_pose(
    model: mujoco.MjModel,
    topology: CouplingTopology,
    targets: dict[str, np.ndarray],
    qpos: np.ndarray,
    *,
    pos_tol_m: float = 2e-4,
) -> dict[str, Any]:
    """Recompute IK diagnostics for the actual post-posture target pose."""
    data_check = mujoco.MjData(model)
    data_check.qpos[:ANTHRO_NQ] = qpos[:ANTHRO_NQ]
    mujoco.mj_fwdPosition(model, data_check)
    target_errors_mm: dict[str, float] = {}
    for body_name, target in targets.items():
        error_mm = float(
            np.linalg.norm(target - data_check.body(body_name).xpos) * 1000.0
        )
        target_errors_mm[body_name] = round(error_mm, 4)
    clearance = compute_hand_tabletop_clearance(
        model,
        data_check,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        hand_geoms=collect_hand_collision_geoms(model, HAND_COLLISION_BODIES_L),
        only_over_table=False,
    )
    max_error = max(target_errors_mm.values(), default=0.0)
    return {
        "converged": bool(
            max_error <= pos_tol_m * 1000.0 + 1e-6
            and clearance["penetration_count"] == 0
        ),
        "target_errors_mm": target_errors_mm,
        "max_target_error_mm": round(max_error, 4),
        "coupling_residual_rad": float(topology.max_coupling_residual(qpos)),
        "min_hand_clearance_mm": clearance["min_clearance_mm"],
        "tabletop_penetrations": int(clearance["penetration_count"]),
        "worst_clearance_body": clearance["worst_body"],
    }


def _phase_hand_table_metrics(trace: dict[str, Any]) -> dict[str, Any]:
    minimum = float(trace["min_hand_clearance_mm"])
    return {
        "min_clearance_mm": _nullable_float(minimum, 4),
        "penetration_substeps": int(trace["hand_penetration_substeps"]),
        "max_penetration_count": int(trace["max_hand_penetration_count"]),
        "contact_policy": (
            "Hand/table contacts are diagnostic; analytic hand penetration is a pass gate."
        ),
    }


def _build_pick_place_phase_metrics(
    phase_name: str,
    trace: dict[str, Any],
    *,
    grasp_dwell_substeps: int,
    min_normal_force_n: float,
    slip_reference: np.ndarray | None,
    lift_initial_base_z_m: float | None,
    targets: dict[str, np.ndarray],
    initial_tote_position: np.ndarray,
    dt_s: float,
    thresholds: dict[str, float | int],
) -> dict[str, Any]:
    grasp_samples: list[PinchContactSample] = trace["grasp"]
    contacts: list[PickPlaceContactSnapshot] = trace["contacts"]
    object_positions: list[np.ndarray] = trace["object"]
    wrist_positions: list[np.ndarray] = trace["wrist"]
    grasp = evaluate_grasp_dwell(
        grasp_samples,
        required_dwell_substeps=grasp_dwell_substeps,
        min_normal_force_n=min_normal_force_n,
    )
    sample_count = len(grasp_samples)
    if sample_count:
        last = grasp_samples[-1]
        end_retained = bool(
            last.finite
            and math.isfinite(float(last.thumb_normal_force_n))
            and math.isfinite(float(last.index_normal_force_n))
            and float(last.thumb_normal_force_n) >= min_normal_force_n
            and float(last.index_normal_force_n) >= min_normal_force_n
        )
    else:
        end_retained = None
    metrics: dict[str, Any] = {
        "grasp": grasp,
        "grasp_retention_ratio": (
            round(float(grasp["qualified_substeps"]) / float(sample_count), 6)
            if sample_count
            else None
        ),
        "end_grasp_retained": end_retained,
        "object_displacement_mm": (
            _nullable_float(
                np.linalg.norm(object_positions[-1] - object_positions[0]) * 1000.0, 4
            )
            if len(object_positions) > 1
            else (0.0 if object_positions else None)
        ),
    }

    if phase_name in ("lift", "hold", "transport"):
        wrist_local_positions: list[np.ndarray] = trace.get("wrist_local_object", [])
        if slip_reference is None:
            relative_positions: list[np.ndarray] = []
            reference = np.array([math.nan, math.nan, math.nan])
        elif wrist_local_positions and len(wrist_local_positions) == len(
            object_positions
        ):
            relative_positions = list(wrist_local_positions)
            reference = slip_reference
        elif len(object_positions) == len(wrist_positions):
            relative_positions = [
                object_pos - wrist_pos
                for object_pos, wrist_pos in zip(object_positions, wrist_positions)
            ]
            reference = slip_reference
        else:
            relative_positions = []
            reference = np.array([math.nan, math.nan, math.nan])
        metrics.update(compute_wrist_relative_slip_metrics(relative_positions, reference))

    if phase_name == "lift":
        metrics.update(
            compute_lift_metrics(
                object_positions,
                initial_base_z_m=(
                    math.nan if lift_initial_base_z_m is None else lift_initial_base_z_m
                ),
                tabletop_z_m=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                clear_height_m=float(thresholds["lift_clear_height_m"]),
            )
        )
    elif phase_name == "hold":
        metrics.update(compute_hold_metrics(object_positions, dt_s=dt_s))
    elif phase_name == "transport":
        metrics.update(
            compute_transport_metrics(
                object_positions,
                target_position=targets["transport_object"],
                tote_positions=trace["tote"],
                initial_tote_position=initial_tote_position,
            )
        )
    elif phase_name == "place":
        support: list[bool] = []
        released: list[bool] = []
        for snapshot in contacts:
            support_force, support_finite = _positive_normal_force(snapshot.vial_table)
            support.append(
                bool(support_finite and support_force >= min_normal_force_n)
            )
            released.append(
                not (
                    snapshot.thumb
                    or snapshot.index
                    or snapshot.other_left_hand
                    or snapshot.right_hand
                )
            )
        metrics.update(
            compute_placement_metrics(
                object_positions,
                trace["upright"],
                support,
                released,
                place_target=targets["place_object"],
                dt_s=dt_s,
                max_settling_speed_mps=float(thresholds["max_settling_speed_mps"]),
                required_settle_dwell_substeps=int(thresholds["settle_dwell_substeps"]),
            )
        )
    return metrics


def _pick_place_ik_report(ik_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "converged": bool(ik_info["converged"]),
        "iterations": int(ik_info["iterations"]),
        "target_error_mm": _nullable_float(ik_info["max_target_error_mm"], 4),
        "target_errors_mm": {
            name: _nullable_float(value, 4)
            for name, value in ik_info.get("target_errors_mm", {}).items()
        },
        "coupling_residual_rad": _nullable_float(
            ik_info["coupling_residual_rad"], 12
        ),
        "tabletop_penetrations": int(ik_info["tabletop_penetrations"]),
    }


def _skipped_pick_place_phase(
    spec: dict[str, Any],
    *,
    reason: str,
    grasp_dwell_substeps: int,
    min_normal_force_n: float,
    targets: dict[str, np.ndarray],
    initial_tote_position: np.ndarray,
    dt_s: float,
    thresholds: dict[str, float | int],
) -> dict[str, Any]:
    trace = _new_pick_place_trace()
    return {
        "phase": str(spec["name"]),
        "status": "skipped",
        "skip_reason": reason,
        "requested_steps": int(spec["steps"]),
        "requested_substeps": int(spec["steps"] * spec["frame_skip"]),
        "actual_steps": 0,
        "actual_substeps": 0,
        "metric_substeps": 0,
        "target_wrist_pos_m": _nullable_vector(spec["target"]),
        "start_wrist_pos_m": None,
        "end_wrist_pos_m": None,
        "end_wrist_error_mm": None,
        "end_thumb_pos_m": None,
        "end_index_pos_m": None,
        "thumb_target_error_mm": None,
        "index_target_error_mm": None,
        "end_left_arm_hand_q_error_rad": None,
        "ik": _pick_place_ik_report(spec["ik"]),
        "object_start_pos_m": None,
        "object_end_pos_m": None,
        "object_start_upright_cosine": None,
        "object_end_upright_cosine": None,
        "contact_evidence": _phase_contact_evidence([]),
        "control": {
            "mode": "not_executed",
            "feedback_ik_updates": 0,
            "max_reference_step_rad": None,
            "last_feedback_ik": None,
        },
        "hand_table": _phase_hand_table_metrics(trace),
        "wrist_velocity_rad_s": None,
        "place_segments": None,
        "metrics": _build_pick_place_phase_metrics(
            str(spec["name"]),
            trace,
            grasp_dwell_substeps=grasp_dwell_substeps,
            min_normal_force_n=min_normal_force_n,
            slip_reference=None,
            lift_initial_base_z_m=None,
            targets=targets,
            initial_tote_position=initial_tote_position,
            dt_s=dt_s,
            thresholds=thresholds,
        ),
    }


class WorkbenchPickPlaceStepper:
    """Two-stage 416-muscle operational-space QP controller for 7-phase pick/place."""

    R_T = np.array(
        [
            [-0.697979, 0.490853, -0.521429],
            [0.098534, 0.787036, 0.608988],
            [0.709307, 0.373682, -0.5977],
        ],
        dtype=np.float64,
    )
    D2 = np.array([-0.035054, -0.044098, -0.002037], dtype=np.float64)
    D3 = np.array([-0.024709, -0.048200, -0.011318], dtype=np.float64)
    D_MID_OPEN_TRUE = np.array([-0.100972, -0.038890, -0.041171], dtype=np.float64)
    D_MID_CLOSE_TRUE = np.array([-0.087718, -0.011903, -0.043533], dtype=np.float64)
    TI_NAMES: tuple[str, ...] = (
        "cmc_abduction_l",
        "cmc_flexion_l",
        "mp_flexion_l",
        "ip_flexion_l",
        "mcp2_flexion_l",
        "mcp2_abduction_l",
        "pm2_flexion_l",
        "md2_flexion_l",
    )
    Q_TI_BASE = np.array(
        [0.766746, -0.067442, -0.709735, 0.015624, 1.212839, -0.015274, 0.177341, 1.552141],
        dtype=np.float64,
    )
    Q_TI_OPEN = np.array(
        [0.780000, -0.161269, -0.568580, 0.043590, 0.588278, -0.002040, 0.000000, 1.542878],
        dtype=np.float64,
    )
    ARM_Q_BASE: dict[str, float] = {
        "axial_rotation": -0.015225,
        "deviation_l": 0.436332,
        "elbow_flexion_l": 0.922863,
        "elv_angle_l": 0.958394,
        "flex_extension": -0.443872,
        "flexion_l": 0.127033,
        "lat_bending": -0.005288,
        "pro_sup_l": 0.254192,
        "shoulder_elv_l": 1.133784,
        "shoulder_rot_l": 0.232922,
    }
    TH_MUSC_NAMES: tuple[str, ...] = ("OP_l", "APL_l", "EPB_l", "EPL_l", "FPL_l")
    TH_TARGET = np.array([0.80, 0.65, 0.52, 0.18, 0.50], dtype=np.float64)
    TH_BL_MAX: float = 0.89
    SQUEEZE_N: float = 18.0
    SQUEEZE_HOLD_N: float = 18.0
    LOCK_BLEND: float = 0.88
    OPEN_STRADDLE_DY_M: float = 0.008
    CALM_KP_P: float = 1920.0
    CALM_KD_P: float = 195.0
    CALM_KI_P: float = 680.0
    CALM_KP_TI: float = 17.0
    CALM_KD_TI: float = 0.28
    WRIST_DAMP_PRE_GRASP: float = 1.0
    WRIST_DAMP_PINCH_CLOSE: float = 1.0
    WRIST_DAMP_REG_SMOOTH: float = 0.18
    WRIST_DAMP_PROX_EMA: float = 0.45
    REACTIVE_INDEX_TRIGGER_N: float = 2.0
    REACTIVE_INDEX_TRIGGER_STEPS: int = 15
    REACTIVE_IP_FLEX_GATE_RAD: float = -1.10
    REACTIVE_THUMB_TARGET_N: float = 3.0
    REACTIVE_INDEX_TARGET_N: float = 8.0
    REACTIVE_SHEAR_RATIO_THRESHOLD: float = 0.25
    REACTIVE_EPL_GAIN: float = 0.25
    REACTIVE_EPL_CAP: float = 0.25
    REACTIVE_EPL_SHEAR_GAIN: float = 0.18
    REACTIVE_EPL_GAP_GAIN_PER_MM: float = 0.03
    REACTIVE_OP_EASE_RATIO: float = 0.35
    REACTIVE_EPB_EASE_RATIO: float = 0.15
    REACTIVE_SQ_TH_CAP_N: float = 10.0
    REACTIVE_SQ_IX_CAP_N: float = 6.0
    REACTIVE_EMA_ALPHA: float = 0.15
    TRIM_XY = np.array([0.04614, -0.032], dtype=np.float64)
    PLACE_EXTRA_XY = np.array([0.042, 0.012], dtype=np.float64)
    DEFAULT_PHASE_STEPS: dict[str, int] = {
        "hover": 160,
        "pre_grasp": 140,
        "pinch_close": 160,
        "lift": 100,
        "hold": 60,
        "transport": 120,
        "place": 160,
    }
    VIAL_TO_TOTE_PHASE_STEPS: dict[str, int] = {
        "hover": 160,
        "pre_grasp": 140,
        "pinch_close": 160,
        "lift": 160,
        "hold": 60,
        "transport": 220,
        "place": 220,
    }
    VIAL_TO_TOTE_LIFT_HEIGHT_M: float = 0.24
    VIAL_TO_TOTE_PLACE_DZ_M: float = 0.062
    VIAL_TO_TOTE_PLACE_OPEN_DZ_M: float = 0.020
    VIAL_TO_TOTE_PLACE_EXTRA_XY: tuple[float, float] = (0.045, 0.020)
    VIAL_TO_TOTE_RETRACT_OFFSET_M: tuple[float, float, float] = (0.020, 0.020, 0.135)

    def __init__(
        self,
        model: mujoco.MjModel,
        topology: CouplingTopology,
        *,
        initial_vial: np.ndarray,
        place_object: np.ndarray,
        q_start: np.ndarray | None = None,
        lift_height_m: float = 0.08,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
        place_dz_m: float = 0.002,
        place_open_dz_m: float = 0.012,
        place_extra_xy: tuple[float, float] | None = None,
        retract_offset_m: tuple[float, float, float] = (0.015, 0.015, 0.115),
        reactive_grasp: bool = True,
        q_stance_base: np.ndarray | None = None,
        arrival_yaw_rad: float = 0.0,
    ) -> None:
        self.topology = topology
        self.reactive_grasp = bool(reactive_grasp)
        self.arrival_yaw_rad = float(arrival_yaw_rad)
        self.wrist_body = "lunate_l"
        self.wrist_id = int(model.body(self.wrist_body).id)
        self.th_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "distal_thumb_coll_l")
        )
        self.ix_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "distph2_coll_l")
        )
        self.robot_body_ids: frozenset[int] = _robot_body_ids(model)
        try:
            self.table_body_id = int(model.body("workbench_workbench_table").id)
        except KeyError:
            self.table_body_id = -1
        self.thumb_body_id = int(model.body("distal_thumb_l").id)
        self.index_body_id = int(model.body("distph2_l").id)
        self._tactile_force_buf = np.zeros(6, dtype=np.float64)
        self.phase_steps = dict(
            self.DEFAULT_PHASE_STEPS if phase_steps is None else phase_steps
        )
        self.v0 = np.zeros(3, dtype=np.float64)

        d_init = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, d_init, 0)
        else:
            d_init.qpos[:ANTHRO_NQ] = np.array(
                reference_gait.build_standing_qpos(topology.rig_manifest),
                dtype=np.float64,
            )
        mujoco.mj_forward(model, d_init)
        q_stand = d_init.qpos[:ANTHRO_NQ].copy()

        self.ti_qadr = np.array(
            [
                int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
                for name in self.TI_NAMES
            ],
            dtype=np.int32,
        )
        f345_names = [
            name
            for name in topology.ind_names
            if any(
                key in name
                for key in ("mcp3", "pm3", "md3", "mcp4", "pm4", "md4", "mcp5", "pm5", "md5")
            )
            and name.endswith("_l")
        ]
        self.f345_qadr = np.array(
            [
                int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
                for name in f345_names
            ],
            dtype=np.int32,
        )

        q_sol_base = q_stand.copy()
        if q_stance_base is not None:
            q_arr = np.asarray(q_stance_base, dtype=np.float64)[:ANTHRO_NQ]
            # Preserve arrived XY position while keeping upright pelvis Z/orientation
            # (rotated by arrival_yaw_rad) to match bind_arrival_stance().
            q_sol_base[0:2] = q_arr[0:2]
            q_sol_base[2] = max(float(q_arr[2]), float(q_stand[2]))
            if abs(self.arrival_yaw_rad) > 1e-12:
                half = 0.5 * self.arrival_yaw_rad
                q_yaw = np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, q_yaw, q_stand[3:7])
                q_sol_base[3:7] = q_out
            else:
                q_sol_base[3:7] = q_stand[3:7]
            for jn in (
                "hip_adduction_r",
                "hip_adduction_l",
                "hip_rotation_r",
                "hip_rotation_l",
                "subtalar_angle_r",
                "subtalar_angle_l",
            ):
                ind_i = topology.name_to_ind[jn]
                qadr = int(topology.ind_qposadr[ind_i])
                q_sol_base[qadr] = float(q_arr[qadr])
        for jn, val in self.ARM_Q_BASE.items():
            qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            q_sol_base[qadr] = val
        q_sol_base[self.ti_qadr] = self.Q_TI_BASE
        q_sol_base[self.f345_qadr] = 0.05
        q_sol_base = topology.apply_couplings(q_sol_base, clamp_limits=True)

        prox_names = TRUNK_IND_JOINTS | LEG_IND_JOINTS | ARM_IND_JOINTS_L | ARM_IND_JOINTS_R
        self.prox_idx = np.array(sorted(topology.subset_indices(prox_names)), dtype=np.int32)
        self.ti_ind_idx = np.array(
            [topology.name_to_ind[name] for name in self.TI_NAMES], dtype=np.int32
        )
        prox_set = set(self.prox_idx.tolist())
        fing_all_idx = np.array(
            [idx for idx in range(topology.n_ind) if idx not in prox_set], dtype=np.int32
        )

        self._dense_moment = np.zeros((model.nu, model.nv), dtype=np.float64)
        mujoco.mju_sparse2dense(
            self._dense_moment,
            d_init.actuator_moment,
            d_init.moment_rownnz,
            d_init.moment_rowadr,
            d_init.moment_colind,
        )
        mr0 = _det_matmat(
            self._dense_moment[:ANTHRO_NU, :ANTHRO_NV],
            topology.coupling_jacobian(q_stand),
        ).T
        self.fing_musc = np.nonzero(np.max(np.abs(mr0[fing_all_idx, :]), axis=0) > 1e-6)[0]
        self.ti_musc = np.nonzero(np.max(np.abs(mr0[self.ti_ind_idx, :]), axis=0) > 1e-6)[0]
        self.prox_musc = np.nonzero(np.max(np.abs(mr0[fing_all_idx, :]), axis=0) <= 1e-6)[0]

        act_id = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, idx): idx
            for idx in range(ANTHRO_NU)
        }
        self.a_f_bg = np.full(ANTHRO_NU, 0.02, dtype=np.float64)
        for mn in ("EDC3_l", "EDC4_l", "EDC5_l", "EDM_l"):
            self.a_f_bg[act_id[mn]] = 0.75
        self.th_musc_ids = np.array(
            [act_id[name] for name in self.TH_MUSC_NAMES], dtype=np.int32
        )

        base_ctrl = HillMuscleQPController(topology)
        self.kp_jnt = base_ctrl.kp[self.prox_idx].copy()
        self.ki_jnt = base_ctrl.ki[self.prox_idx].copy()
        self.kd_jnt = base_ctrl.kd[self.prox_idx].copy()
        self.kp_null = 0.25 * base_ctrl.kp[self.prox_idx].copy()
        self.kd_null = 0.35 * base_ctrl.kd[self.prox_idx].copy()
        self.imp_p = base_ctrl.dof_importance[self.prox_idx].copy()
        self.wrist_mask_prox = np.zeros(len(self.prox_idx), dtype=bool)
        for k, ind_i in enumerate(self.prox_idx):
            jn = topology.ind_names[ind_i]
            if jn in TRUNK_IND_JOINTS:
                self.kp_jnt[k] = 520.0
                self.ki_jnt[k] = 180.0
            elif jn in {"pro_sup_l", "flexion_l", "deviation_l"}:
                self.wrist_mask_prox[k] = True
                self.imp_p[k] = 9.0
                self.kp_null[k] = 40.0
                self.kd_null[k] = 8.0
                self.kp_jnt[k] = 65.0
                self.ki_jnt[k] = 35.0
                self.kd_jnt[k] = 8.0
            elif jn in ARM_IND_JOINTS_L:
                self.kp_jnt[k] = 240.0
                self.ki_jnt[k] = 95.0
            elif jn in ARM_IND_JOINTS_R or jn in LEG_IND_JOINTS:
                self.kp_null[k] = base_ctrl.kp[ind_i]
                self.kd_null[k] = base_ctrl.kd[ind_i]

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_th = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_ix = np.zeros((3, model.nv), dtype=np.float64)

        vial_init = _required_vector3(initial_vial, "initial_vial")
        place_obj = _required_vector3(place_object, "place_object")
        dz_l = 0.072 * (float(lift_height_m) / 0.08)
        delta_place_xy = place_obj[:2] - vial_init[:2]
        if abs(self.arrival_yaw_rad) > 1e-12:
            c_y = math.cos(self.arrival_yaw_rad)
            s_y = math.sin(self.arrival_yaw_rad)
            rz = np.array(
                [[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            self.R_T = _det_matmat(rz, type(self).R_T)
            d2_vec = _det_matvec(rz, self.D2)
            d3_vec = _det_matvec(rz, self.D3)
            d_mid_open = _det_matvec(rz, self.D_MID_OPEN_TRUE)
            d_mid_close = _det_matvec(rz, self.D_MID_CLOSE_TRUE)
            trim_3 = _det_matvec(
                rz, np.array([self.TRIM_XY[0], self.TRIM_XY[1], 0.0], dtype=np.float64)
            )
            trim_xy = trim_3[:2]
            pl_raw = (
                self.PLACE_EXTRA_XY
                if place_extra_xy is None
                else np.asarray(place_extra_xy, dtype=np.float64).reshape(2)
            )
            pl_extra = _det_matvec(
                rz, np.array([pl_raw[0], pl_raw[1], 0.0], dtype=np.float64)
            )[:2]
            ho_off = _det_matvec(
                rz, np.array([-0.018, -0.011, 0.1220], dtype=np.float64)
            )
            tgt_off = _det_matvec(
                rz, np.array([-0.016, -0.010, 0.112], dtype=np.float64)
            )
            straddle_vec = _det_matvec(
                rz, np.array([0.0, self.OPEN_STRADDLE_DY_M, 0.0], dtype=np.float64)
            )
            ret_off = _det_matvec(rz, _required_vector3(retract_offset_m, "retract_offset_m"))
        else:
            d2_vec = self.D2
            d3_vec = self.D3
            d_mid_open = self.D_MID_OPEN_TRUE
            d_mid_close = self.D_MID_CLOSE_TRUE
            trim_xy = self.TRIM_XY
            pl_extra = (
                self.PLACE_EXTRA_XY
                if place_extra_xy is None
                else np.asarray(place_extra_xy, dtype=np.float64).reshape(2)
            )
            ho_off = np.array([-0.018, -0.011, 0.1220], dtype=np.float64)
            tgt_off = np.array([-0.016, -0.010, 0.112], dtype=np.float64)
            straddle_vec = np.array([0.0, self.OPEN_STRADDLE_DY_M, 0.0], dtype=np.float64)
            ret_off = _required_vector3(retract_offset_m, "retract_offset_m")

        sh_xy = np.array(
            [delta_place_xy[0] - trim_xy[0], delta_place_xy[1] - trim_xy[1]],
            dtype=np.float64,
        )

        self.w_ho_ref = (
            vial_init + ho_off - d_mid_open
        ) + np.array([0.0, 0.0, 0.108], dtype=np.float64)
        tgt_pt = vial_init + tgt_off
        w_open_base = tgt_pt - d_mid_open
        self.w_pi = 0.22 * w_open_base + 0.78 * (tgt_pt - d_mid_close)
        self.w_open = w_open_base + straddle_vec
        self.w_pr = self.w_open + np.array([0.0, 0.0, 0.072], dtype=np.float64)
        self.w_li = self.w_pi + np.array([0.0, 0.0, dz_l], dtype=np.float64)
        self.w_tr = self.w_li + np.array([sh_xy[0], sh_xy[1], 0.0], dtype=np.float64)
        self.w_pl = self.w_pi + np.array(
            [sh_xy[0] + pl_extra[0], sh_xy[1] + pl_extra[1], float(place_dz_m)],
            dtype=np.float64,
        )
        self.w_pl_open = self.w_pl + np.array(
            [0.0, 0.0, float(place_open_dz_m)], dtype=np.float64
        )
        self.w_ret = self.w_pl_open + ret_off

        active_arm = TRUNK_IND_JOINTS | ARM_IND_JOINTS_L

        def _sp_ik(wt: np.ndarray, qs: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
            ik_res = solve_coupling_aware_ik(
                model,
                topology,
                {
                    self.wrist_body: wt,
                    "secondmc_l": wt + d2_vec,
                    "thirdmc_l": wt + d3_vec,
                },
                q_init=qs,
                active_joint_names=active_arm,
                hand_posture=None,
                tabletop_z=tabletop_z,
                clearance_margin_m=0.020,
                max_iters=140,
            )
            return ik_res, topology.apply_couplings(ik_res["qpos"], clamp_limits=True)

        ik_ho_raw, q_ho_ref = _sp_ik(self.w_ho_ref, q_sol_base)
        self.q_ho_open = q_ho_ref.copy()
        self.q_ho_open[self.ti_qadr] = self.Q_TI_OPEN
        self.q_ho_open[self.f345_qadr] = 0.05
        self.q_ho_open = topology.apply_couplings(self.q_ho_open, clamp_limits=True)

        ik_pi_raw, self.q_pi = _sp_ik(self.w_pi, q_sol_base)
        _, q_op_base = _sp_ik(w_open_base, self.q_pi)
        _, self.q_op = _sp_ik(self.w_open, self.q_pi)
        ik_pr_raw, self.q_pr = _sp_ik(self.w_pr, q_op_base)
        ik_li_raw, self.q_li = _sp_ik(self.w_li, self.q_pi)
        ik_tr_raw, self.q_tr = _sp_ik(self.w_tr, self.q_li)
        ik_pl_raw, self.q_pl = _sp_ik(self.w_pl, self.q_tr)
        _, self.q_pl_op = _sp_ik(self.w_pl_open, self.q_pl)
        _, self.q_ret = _sp_ik(self.w_ret, self.q_pl_op)

        d_fk = mujoco.MjData(model)
        d_fk.qpos[:ANTHRO_NQ] = self.q_pi[:ANTHRO_NQ]
        mujoco.mj_fwdPosition(model, d_fk)
        self.pinch_thumb_target = d_fk.body("distal_thumb_l").xpos.copy()
        self.pinch_index_target = d_fk.body("distph2_l").xpos.copy()

        def _make_ik_info(
            raw: dict[str, Any], target_map: dict[str, np.ndarray], qpos: np.ndarray
        ) -> dict[str, Any]:
            info = evaluate_pick_place_ik_pose(model, topology, target_map, qpos)
            info["iterations"] = int(raw["iterations"])
            info["qpos"] = qpos.copy()
            return info

        self.ik_by_name: dict[str, dict[str, Any]] = {
            "hover": _make_ik_info(ik_ho_raw, {self.wrist_body: self.w_ho_ref}, self.q_ho_open),
            "pre_grasp": _make_ik_info(ik_pr_raw, {self.wrist_body: self.w_pr}, self.q_pr),
            "pinch_close": _make_ik_info(
                ik_pi_raw,
                {
                    self.wrist_body: self.w_pi,
                    "distal_thumb_l": self.pinch_thumb_target,
                    "distph2_l": self.pinch_index_target,
                },
                self.q_pi,
            ),
            "lift": _make_ik_info(ik_li_raw, {self.wrist_body: self.w_li}, self.q_li),
            "hold": _make_ik_info(ik_li_raw, {self.wrist_body: self.w_li}, self.q_li),
            "transport": _make_ik_info(ik_tr_raw, {self.wrist_body: self.w_tr}, self.q_tr),
            "place": _make_ik_info(ik_pl_raw, {self.wrist_body: self.w_pl}, self.q_pl),
        }
        self.wrist_target_by_phase: dict[str, np.ndarray] = {
            "hover": self.w_ho_ref,
            "pre_grasp": self.w_pr,
            "pinch_close": self.w_pi,
            "lift": self.w_li,
            "hold": self.w_li,
            "transport": self.w_tr,
            "place": self.w_pl,
        }
        self.q_by_phase: dict[str, np.ndarray] = {
            "hover": self.q_ho_open,
            "pre_grasp": self.q_pr,
            "pinch_close": self.q_pi,
            "lift": self.q_li,
            "hold": self.q_li,
            "transport": self.q_tr,
            "place": self.q_pl,
        }

        self.q_start = (
            q_stand.copy()
            if q_start is None
            else np.asarray(q_start, dtype=np.float64)[:ANTHRO_NQ].copy()
        )
        self.q_via = build_lifted_transit_waypoint(topology, self.q_start, self.q_ho_open)
        self.ap = self.a_f_bg.copy()
        self.ipos = np.zeros(3, dtype=np.float64)
        self.iori = np.zeros(3, dtype=np.float64)
        self.ijnt = np.zeros(len(self.prox_idx), dtype=np.float64)
        self.iti = np.zeros(len(self.TI_NAMES), dtype=np.float64)
        self._w_h_act: np.ndarray | None = None
        self._q_h_act: np.ndarray | None = None
        self._q_ti_seated: np.ndarray | None = None
        self._seated_gap_m: float | None = None
        self._ix_contact_steps: int = 0
        self._th_ramp_step: int = 0
        self._epl_boost: float = 0.0
        self._sq_th_boost: float = 0.0
        self._sq_ix_boost: float = 0.0
        self.last_tactile_feedback: HandTactileFeedback = HandTactileFeedback()
        self.last_reactive_telemetry: dict[str, Any] = self._build_reactive_telemetry(
            self.last_tactile_feedback
        )

    @classmethod
    def for_vial_to_tote(
        cls,
        model: mujoco.MjModel,
        topology: CouplingTopology,
        data: mujoco.MjData,
        *,
        initial_vial: np.ndarray | None = None,
        place_object: np.ndarray | None = None,
        q_start: np.ndarray | None = None,
        lift_height_m: float = VIAL_TO_TOTE_LIFT_HEIGHT_M,
        phase_steps: dict[str, int] | None = None,
        tabletop_z: float | None = compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp: bool = True,
        q_stance_base: np.ndarray | None = None,
        arrival_yaw_rad: float = 0.0,
    ) -> WorkbenchPickPlaceStepper:
        """Construct a calibrated stepper targeting the interior cavity of ``calibration_tote``."""
        if initial_vial is None:
            try:
                vial_pos = data.body("prop_calibration_vial").xpos.copy()
            except KeyError:
                vial_pos = np.array([0.175, -0.400, 0.800], dtype=np.float64)
        else:
            vial_pos = _required_vector3(initial_vial, "initial_vial")

        if place_object is None:
            try:
                tote_geom = inspect_tote_cavity_geometry(model, data)
                place_pos = np.array(
                    [
                        tote_geom["interior_center_world_m"][0],
                        tote_geom["interior_center_world_m"][1],
                        tote_geom["interior_floor_z_m"],
                    ],
                    dtype=np.float64,
                )
            except KeyError:
                place_pos = np.array([-0.185, -0.480, 0.813], dtype=np.float64)
        else:
            place_pos = _required_vector3(place_object, "place_object")

        steps_cfg = (
            dict(cls.VIAL_TO_TOTE_PHASE_STEPS)
            if phase_steps is None
            else dict(phase_steps)
        )
        return cls(
            model,
            topology,
            initial_vial=vial_pos,
            place_object=place_pos,
            q_start=data.qpos[:ANTHRO_NQ].copy() if q_start is None else q_start,
            lift_height_m=lift_height_m,
            phase_steps=steps_cfg,
            tabletop_z=tabletop_z,
            place_dz_m=cls.VIAL_TO_TOTE_PLACE_DZ_M,
            place_open_dz_m=cls.VIAL_TO_TOTE_PLACE_OPEN_DZ_M,
            place_extra_xy=cls.VIAL_TO_TOTE_PLACE_EXTRA_XY,
            retract_offset_m=cls.VIAL_TO_TOTE_RETRACT_OFFSET_M,
            reactive_grasp=reactive_grasp,
            q_stance_base=q_stance_base,
            arrival_yaw_rad=arrival_yaw_rad,
        )

    @staticmethod
    def place_segment_counts(n_steps: int) -> tuple[int, int, int]:
        if n_steps == 160:
            return 38, 28, 28
        lower_n = max(1, int(round(n_steps * 38 / 160)))
        rel_n = max(1, int(round(n_steps * 28 / 160)))
        if lower_n + rel_n >= n_steps:
            lower_n = max(1, n_steps - 2)
            rel_n = 1
        n_r = max(1, min(n_steps - lower_n - rel_n, int(round(n_steps * 28 / 160))))
        return lower_n, rel_n, n_r

    def _clear_reactive_state(self) -> None:
        self._seated_gap_m = None
        self._ix_contact_steps = 0
        self._th_ramp_step = 0
        self._epl_boost = 0.0
        self._sq_th_boost = 0.0
        self._sq_ix_boost = 0.0

    def _build_reactive_telemetry(
        self, fb: HandTactileFeedback
    ) -> dict[str, Any]:
        sq_boost = max(float(self._sq_th_boost), float(self._sq_ix_boost))
        active = bool(
            self.reactive_grasp
            and (
                self._epl_boost > 1e-4
                or self._sq_th_boost > 1e-4
                or self._sq_ix_boost > 1e-4
            )
        )
        return {
            "thumb_normal_force_n": round(float(fb.thumb_normal_force_n), 4),
            "thumb_shear_force_n": round(float(fb.thumb_shear_force_n), 4),
            "index_normal_force_n": round(float(fb.index_normal_force_n), 4),
            "index_shear_force_n": round(float(fb.index_shear_force_n), 4),
            "max_shear_ratio": round(float(fb.max_shear_ratio), 4),
            "fingertip_gap_mm": round(float(fb.fingertip_gap_m) * 1000.0, 3),
            "reactive_epl_boost": round(float(self._epl_boost), 4),
            "reactive_squeeze_th_boost_n": round(float(self._sq_th_boost), 4),
            "reactive_squeeze_ix_boost_n": round(float(self._sq_ix_boost), 4),
            "reactive_squeeze_boost_n": round(sq_boost, 4),
            "reactive_active": active,
            "finite": bool(fb.finite),
        }

    def read_tactile_feedback(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> HandTactileFeedback:
        """Sample live fingertip tactile contact forces and proprioceptive gap."""
        return read_hand_tactile_feedback(
            model,
            data,
            robot_body_ids=self.robot_body_ids,
            table_body_id=self.table_body_id,
            thumb_body_id=self.thumb_body_id,
            index_body_id=self.index_body_id,
            thumb_geom_id=self.th_gid,
            index_geom_id=self.ix_gid,
            force_buf=self._tactile_force_buf,
        )

    def reset_state(self, q_start: np.ndarray | None = None) -> None:
        if q_start is not None:
            self.q_start = np.asarray(q_start, dtype=np.float64)[:ANTHRO_NQ].copy()
            self.q_via = build_lifted_transit_waypoint(
                self.topology, self.q_start, self.q_ho_open
            )
        self.ap[:] = self.a_f_bg
        self.ipos.fill(0.0)
        self.iori.fill(0.0)
        self.ijnt.fill(0.0)
        self.iti.fill(0.0)
        self._w_h_act = None
        self._q_h_act = None
        self._q_ti_seated = None
        self._clear_reactive_state()
        self.last_tactile_feedback = HandTactileFeedback()
        self.last_reactive_telemetry = self._build_reactive_telemetry(
            self.last_tactile_feedback
        )

    def resync_from_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        nu = min(int(model.nu), ANTHRO_NU)
        self.ap[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
        self.ipos.fill(0.0)
        self.iori.fill(0.0)
        self.ijnt.fill(0.0)
        self.iti.fill(0.0)
        self._epl_boost = 0.0
        self._sq_th_boost = 0.0
        self._sq_ix_boost = 0.0
        fb = self.read_tactile_feedback(model, data)
        if fb.index_normal_force_n >= self.REACTIVE_INDEX_TRIGGER_N:
            self._ix_contact_steps = self.REACTIVE_INDEX_TRIGGER_STEPS
        else:
            self._ix_contact_steps = 0
        if (
            fb.index_normal_force_n >= self.REACTIVE_INDEX_TRIGGER_N
            and fb.thumb_normal_force_n >= 0.5
        ):
            self._th_ramp_step = max(self._th_ramp_step, 25)
        else:
            self._th_ramp_step = 0
            self._seated_gap_m = None
        self.last_tactile_feedback = fb
        self.last_reactive_telemetry = self._build_reactive_telemetry(fb)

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
        m_a = self._dense_moment[:ANTHRO_NU, :ANTHRO_NV]
        f0, slope = linearize_hill_muscles(model, data)
        qc = data.qpos[:ANTHRO_NQ]
        qdc = data.qvel[:ANTHRO_NV]
        jc = self.topology.coupling_jacobian(qc)
        mr_t = _det_matmat(m_a, jc).T
        tau0 = _det_matvec(mr_t, f0)
        ar = mr_t * slope[None, :]
        tb = _det_mattvec(jc, data.qfrc_bias[:ANTHRO_NV] - data.qfrc_passive[:ANTHRO_NV])

        q_ti_cur = qc[self.ti_qadr]
        qd_ti_cur = qdc[self.topology.ind_dofadr[self.ti_ind_idx]]
        ti_err = np.clip(q_ti_des - q_ti_cur, -0.8, 0.8)
        kp_base = (1.0 - calm_blend) * 6.5 + calm_blend * self.CALM_KP_TI
        kp_eff = kp_base + 22.0 * open_stiff_blend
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
            f_th_world = u / max(_det_norm(u), 1e-6)
            j_th_ti = _det_matmat(self._jac_th[:, :ANTHRO_NV], jc_ti)
            j_ix_ti = _det_matmat(self._jac_ix[:, :ANTHRO_NV], jc_ti)
            tau_des_ti = (
                tau_des_ti
                + _det_mattvec(j_th_ti, sq_th_n * f_th_world)
                + _det_mattvec(j_ix_ti, -sq_ix_n * f_th_world)
            )

        reg_sm_eff = (1.0 - calm_blend) * 1e-3 + calm_blend * 0.18
        a_ti_mat = ar[np.ix_(self.ti_ind_idx, self.ti_musc)]
        b_ti = tau_des_ti - tau0[self.ti_ind_idx]
        sc_ti = 1.0 / np.maximum(_det_row_norms(a_ti_mat), 0.025)
        a_ti, _ = solve_fista_box_qp(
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
        qerr_p = q_p[self.topology.ind_qposadr[self.prox_idx]] - qc[
            self.topology.ind_qposadr[self.prox_idx]
        ]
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
            jp = _det_matmat(self._jacp[:, :ANTHRO_NV], jcp)
            jr = _det_matmat(self._jacr[:, :ANTHRO_NV], jcp)
            wc = data.body(self.wrist_body).xpos
            rc = data.body(self.wrist_body).xmat.reshape(3, 3)
            pe = w_des - wc
            oe = 0.5 * (
                np.cross(rc[:, 0], self.R_T[:, 0])
                + np.cross(rc[:, 1], self.R_T[:, 1])
                + np.cross(rc[:, 2], self.R_T[:, 2])
            )
            self.ipos[:] = np.clip(
                0.995 * self.ipos + (1.0 - 0.5 * calm_blend) * pe * dt_ctrl, -0.025, 0.025
            )
            iori_decay = (1.0 - wd) * 0.995 + wd * 0.96
            self.iori[:] = np.clip(
                iori_decay * self.iori + (1.0 - 0.7 * wd) * oe * dt_ctrl,
                -0.15,
                0.15,
            )
            kp_p = (1.0 - calm_blend) * 2600.0 + calm_blend * self.CALM_KP_P
            kd_p = (1.0 - calm_blend) * 230.0 + calm_blend * self.CALM_KD_P
            ki_p = (1.0 - calm_blend) * 950.0 + calm_blend * self.CALM_KI_P
            kp_r = (1.0 - wd) * 85.0 + wd * 20.0
            ki_r = (1.0 - wd) * 35.0 + wd * 8.0
            kd_r = (1.0 - wd) * 8.5 + wd * 2.2
            ft = (
                kp_p * np.clip(pe, -0.06, 0.06)
                + ki_p * self.ipos
                + kd_p * (v_des - _det_matvec(jp, qdp))
            )
            mt = (
                kp_r * np.clip(oe, -0.5, 0.5)
                + ki_r * self.iori
                - kd_r * _det_matvec(jr, qdp)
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
                + _det_mattvec(jp, ft)
                + _det_mattvec(jr, mt)
                + kp_n * np.clip(qerr_p, -0.35, 0.35)
                - kd_n * qdp
            )
            reg_sm_prox = max(
                reg_sm_eff,
                (1.0 - float(wrist_damp_blend)) * 1e-3
                + float(wrist_damp_blend) * self.WRIST_DAMP_REG_SMOOTH,
            )

        bp = td - tau0[self.prox_idx] - _det_matvec(
            ar[np.ix_(self.prox_idx, self.fing_musc)], af
        )
        app = ar[np.ix_(self.prox_idx, self.prox_musc)]
        sc = imp_eff / np.maximum(_det_row_norms(app), 0.50)
        ap_prox, _ = solve_fista_box_qp(
            app * sc[:, None],
            bp * sc,
            a_prev=self.ap[self.prox_musc],
            reg_act=1e-4,
            reg_smooth=reg_sm_prox,
            max_iters=50 if use_joint_pid else 40,
        )
        a_full[self.prox_musc] = ap_prox
        if calm_blend > 0.0:
            a_eff = (1.0 - calm_blend) * 1.0 + calm_blend * 0.35
            a_full = (1.0 - a_eff) * self.ap + a_eff * a_full
        elif wrist_damp_blend > 0.0:
            a_eff_p = (
                (1.0 - float(wrist_damp_blend)) * 1.0
                + float(wrist_damp_blend) * self.WRIST_DAMP_PROX_EMA
            )
            a_full[self.prox_musc] = (
                (1.0 - a_eff_p) * self.ap[self.prox_musc]
                + a_eff_p * a_full[self.prox_musc]
            )
        self.ap[:] = a_full
        return a_full

    def step_phase(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        step: int,
        n_steps: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute one control step for the named pick/place phase."""
        fb = self.read_tactile_feedback(model, data)
        self.last_tactile_feedback = fb

        if phase_name == "hover":
            self._w_h_act = None
            self._q_h_act = None
            self._q_ti_seated = None
            self._clear_reactive_state()
            self.last_reactive_telemetry = self._build_reactive_telemetry(fb)
            n_m = 115 if n_steps == 160 else max(1, int(round(n_steps * 115 / 160)))
            a = min(1.0, float(step + 1) / float(n_m))
            s = a * a * (3.0 - 2.0 * a)
            dsv = 6.0 * a * (1.0 - a) / (float(n_m) * dt_ctrl) if a < 1.0 else 0.0
            qr_s, qd_s = interpolate_coupled_transit_pose_and_vel(
                self.topology, self.q_start, self.q_via, self.q_ho_open, s, dsv
            )
            ctrl = self._compute_ctrl(
                model,
                data,
                self.w_ho_ref,
                self.v0,
                qr_s,
                self.Q_TI_OPEN,
                0.0,
                dt_ctrl,
                open_stiff_blend=1.0,
                use_joint_pid=True,
                qd_p_ref=qd_s,
            )
            return ctrl, self.w_ho_ref

        if phase_name == "pre_grasp":
            self._clear_reactive_state()
            self.last_reactive_telemetry = self._build_reactive_telemetry(fb)
            if step == 0 or self._w_h_act is None or self._q_h_act is None:
                self._w_h_act = data.body(self.wrist_body).xpos.copy()
                self._q_h_act = self.topology.apply_couplings(
                    data.qpos[:ANTHRO_NQ], clamp_limits=True
                )
                self.ipos.fill(0.0)
                self.iori.fill(0.0)
            if n_steps > 15 and step == n_steps - 15:
                self.ipos.fill(0.0)
                self.iori.fill(0.0)
            n_m = 55 if n_steps == 140 else max(1, int(round(n_steps * 55 / 140)))
            a = min(1.0, float(step + 1) / float(n_m))
            s = a * a * (3.0 - 2.0 * a)
            dsv = 6.0 * a * (1.0 - a) / (float(n_m) * dt_ctrl) if a < 1.0 else 0.0
            wc = (1.0 - s) * self._w_h_act + s * self.w_pr
            vc = (self.w_pr - self._w_h_act) * dsv
            qr_s, _ = interpolate_coupled_pose_and_vel(
                self.topology, self._q_h_act, self.q_pr, s, 0.0
            )
            ctrl = self._compute_ctrl(
                model,
                data,
                wc,
                vc,
                qr_s,
                self.Q_TI_OPEN,
                0.0,
                dt_ctrl,
                open_stiff_blend=1.0,
                wrist_damp_blend=self.WRIST_DAMP_PRE_GRASP,
            )
            return ctrl, self.w_pr

        if phase_name == "pinch_close":
            self._q_ti_seated = None
            self._seated_gap_m = None
            os_bl = 0.0
            th_bl = 0.0
            th_tgt = self.TH_TARGET.copy()
            q_ip = float(data.qpos[self.ti_qadr[3]])
            if n_steps == 160:
                s1_end, s2_end, th_span = 40, 110, 25
            else:
                s1_end = max(1, int(round(n_steps * 40 / 160)))
                s2_end = max(s1_end + 1, int(round(n_steps * 110 / 160)))
                th_span = max(1, int(round(n_steps * 25 / 160)))
            s2_span = max(1, s2_end - s1_end)
            if step < s1_end:
                a1 = float(step + 1) / float(s1_end)
                s1 = a1 * a1 * (3.0 - 2.0 * a1)
                ds1 = 6.0 * a1 * (1.0 - a1) / (float(s1_end) * dt_ctrl)
                wc = (1.0 - s1) * self.w_pr + s1 * self.w_open
                vc = (self.w_open - self.w_pr) * ds1
                qr_s, _ = interpolate_coupled_pose_and_vel(
                    self.topology, self.q_pr, self.q_op, s1, 0.0
                )
                qt_c = self.Q_TI_OPEN
                sq_c = 0.0
                os_bl = 1.0
                self._clear_reactive_state()
            else:
                if (
                    self.reactive_grasp
                    and fb.index_normal_force_n >= self.REACTIVE_INDEX_TRIGGER_N
                ):
                    self._ix_contact_steps += 1
                if step < s2_end:
                    a2 = min(1.0, float(step - s1_end + 1) / float(s2_span))
                    s2 = a2 * a2 * (3.0 - 2.0 * a2)
                    ds2 = (
                        6.0 * a2 * (1.0 - a2) / (float(s2_span) * dt_ctrl)
                        if a2 < 1.0
                        else 0.0
                    )
                    wc = (1.0 - s2) * self.w_open + s2 * self.w_pi
                    vc = (self.w_pi - self.w_open) * ds2
                    qr_s, _ = interpolate_coupled_pose_and_vel(
                        self.topology, self.q_op, self.q_pi, s2, 0.0
                    )
                    qt_c = (1.0 - s2) * self.Q_TI_OPEN + s2 * self.Q_TI_BASE
                    sq_c = self.SQUEEZE_N * s2
                    os_bl = max(0.0, 1.0 - 2.0 * s2)
                else:
                    wc = self.w_pi
                    vc = self.v0
                    qr_s = self.q_pi
                    qt_c = self.Q_TI_BASE
                    sq_c = self.SQUEEZE_N

                if step >= s2_end or (
                    self.reactive_grasp
                    and self._ix_contact_steps >= self.REACTIVE_INDEX_TRIGGER_STEPS
                ):
                    if step >= s2_end and self._th_ramp_step < step - s2_end:
                        self._th_ramp_step = step - s2_end
                    self._th_ramp_step += 1
                    ab = min(1.0, float(self._th_ramp_step) / float(th_span))
                    th_bl = self.TH_BL_MAX * ab * ab * (3.0 - 2.0 * ab)
                    if (
                        self.reactive_grasp
                        and ab >= 1.0
                        and q_ip <= self.REACTIVE_IP_FLEX_GATE_RAD
                    ):
                        th_def = max(
                            0.0,
                            (self.REACTIVE_THUMB_TARGET_N - fb.thumb_normal_force_n)
                            / self.REACTIVE_THUMB_TARGET_N,
                        )
                        alpha = self.REACTIVE_EMA_ALPHA
                        target_epl = min(
                            self.REACTIVE_EPL_CAP, self.REACTIVE_EPL_GAIN * th_def
                        )
                        self._epl_boost = (
                            (1.0 - alpha) * self._epl_boost + alpha * target_epl
                        )
                        th_tgt[3] = min(0.75, th_tgt[3] + self._epl_boost)
                        th_tgt[0] = max(
                            0.50, th_tgt[0] - self.REACTIVE_OP_EASE_RATIO * self._epl_boost
                        )
                        th_tgt[2] = max(
                            0.25, th_tgt[2] - self.REACTIVE_EPB_EASE_RATIO * self._epl_boost
                        )
            self.last_reactive_telemetry = self._build_reactive_telemetry(fb)
            ctrl = self._compute_ctrl(
                model,
                data,
                wc,
                vc,
                qr_s,
                qt_c,
                sq_c,
                dt_ctrl,
                open_stiff_blend=os_bl,
                th_blend=th_bl,
                th_target=th_tgt,
                wrist_damp_blend=self.WRIST_DAMP_PINCH_CLOSE,
            )
            return ctrl, self.w_pi

        if phase_name in ("lift", "hold", "transport"):
            if phase_name == "lift":
                if step == 0 or self._q_ti_seated is None:
                    self._q_ti_seated = (
                        self.LOCK_BLEND * data.qpos[self.ti_qadr].copy()
                        + (1.0 - self.LOCK_BLEND) * self.Q_TI_BASE
                    )
                    self._seated_gap_m = fb.fingertip_gap_m
                a = float(step + 1) / float(n_steps)
                s = a * a * (3.0 - 2.0 * a)
                dsv = 6.0 * a * (1.0 - a) / (float(n_steps) * dt_ctrl)
                cb_span = 20.0 if n_steps == 100 else max(1.0, float(round(n_steps * 0.20)))
                cb = min(1.0, float(step + 1) / cb_span)
                wc = (1.0 - s) * self.w_pi + s * self.w_li
                vc = (self.w_li - self.w_pi) * dsv
                qr_s, _ = interpolate_coupled_pose_and_vel(
                    self.topology, self.q_pi, self.q_li, s, 0.0
                )
                target_wrist = self.w_li
            elif phase_name == "hold":
                wc = self.w_li
                vc = self.v0
                qr_s = self.q_li
                cb = 1.0
                target_wrist = self.w_li
            else:
                a = float(step + 1) / float(n_steps)
                s = a * a * (3.0 - 2.0 * a)
                dsv = 6.0 * a * (1.0 - a) / (float(n_steps) * dt_ctrl)
                cb = 1.0
                wc = (1.0 - s) * self.w_li + s * self.w_tr
                vc = (self.w_tr - self.w_li) * dsv
                qr_s, _ = interpolate_coupled_pose_and_vel(
                    self.topology, self.q_li, self.q_tr, s, 0.0
                )
                target_wrist = self.w_tr

            q_ti = self.Q_TI_BASE if self._q_ti_seated is None else self._q_ti_seated
            th_tgt = self.TH_TARGET.copy()
            if self.reactive_grasp:
                th_def = max(
                    0.0,
                    (self.REACTIVE_THUMB_TARGET_N - fb.thumb_normal_force_n)
                    / self.REACTIVE_THUMB_TARGET_N,
                )
                ix_def = max(
                    0.0,
                    (self.REACTIVE_INDEX_TARGET_N - fb.index_normal_force_n)
                    / self.REACTIVE_INDEX_TARGET_N,
                )
                shear_exc = max(
                    0.0, fb.max_shear_ratio - self.REACTIVE_SHEAR_RATIO_THRESHOLD
                )
                ref_gap = (
                    fb.fingertip_gap_m
                    if self._seated_gap_m is None
                    else float(self._seated_gap_m)
                )
                gap_open_mm = max(0.0, (fb.fingertip_gap_m - ref_gap) * 1000.0)
                alpha = self.REACTIVE_EMA_ALPHA
                target_epl = min(
                    self.REACTIVE_EPL_CAP,
                    self.REACTIVE_EPL_GAIN * th_def
                    + self.REACTIVE_EPL_SHEAR_GAIN * shear_exc
                    + self.REACTIVE_EPL_GAP_GAIN_PER_MM * gap_open_mm,
                )
                self._epl_boost = (1.0 - alpha) * self._epl_boost + alpha * target_epl
                th_tgt[3] = min(0.75, th_tgt[3] + self._epl_boost)
                th_tgt[0] = max(
                    0.50, th_tgt[0] - self.REACTIVE_OP_EASE_RATIO * self._epl_boost
                )
                th_tgt[2] = max(
                    0.25, th_tgt[2] - self.REACTIVE_EPB_EASE_RATIO * self._epl_boost
                )
                target_sq_th = min(
                    self.REACTIVE_SQ_TH_CAP_N,
                    5.0 * th_def + 6.0 * shear_exc + 1.5 * gap_open_mm,
                )
                target_sq_ix = min(
                    self.REACTIVE_SQ_IX_CAP_N,
                    4.0 * ix_def + 4.0 * shear_exc + 1.0 * gap_open_mm,
                )
                self._sq_th_boost = (
                    (1.0 - alpha) * self._sq_th_boost + alpha * target_sq_th
                )
                self._sq_ix_boost = (
                    (1.0 - alpha) * self._sq_ix_boost + alpha * target_sq_ix
                )
            else:
                self._epl_boost = 0.0
                self._sq_th_boost = 0.0
                self._sq_ix_boost = 0.0
            self.last_reactive_telemetry = self._build_reactive_telemetry(fb)
            ctrl = self._compute_ctrl(
                model,
                data,
                wc,
                vc,
                qr_s,
                q_ti,
                self.SQUEEZE_HOLD_N + self._sq_th_boost,
                dt_ctrl,
                squeeze_index_gain_n=self.SQUEEZE_HOLD_N + self._sq_ix_boost,
                th_blend=self.TH_BL_MAX,
                th_target=th_tgt,
                calm_blend=cb,
            )
            return ctrl, target_wrist

        self._epl_boost = 0.0
        self._sq_th_boost = 0.0
        self._sq_ix_boost = 0.0
        self.last_reactive_telemetry = self._build_reactive_telemetry(fb)
        lower_n, rel_n, n_r = self.place_segment_counts(n_steps)
        os_bl = 0.0
        th_bl = self.TH_BL_MAX
        if step < lower_n:
            a = float(step + 1) / float(lower_n)
            s = a * a * (3.0 - 2.0 * a)
            dsv = 6.0 * a * (1.0 - a) / (float(lower_n) * dt_ctrl)
            wc = (1.0 - s) * self.w_tr + s * self.w_pl
            vc = (self.w_pl - self.w_tr) * dsv
            qr_s, _ = interpolate_coupled_pose_and_vel(
                self.topology, self.q_tr, self.q_pl, s, 0.0
            )
            qt_c = self.Q_TI_BASE
            sq_now = self.SQUEEZE_N
        elif step < lower_n + rel_n:
            if step == lower_n:
                self.iti.fill(0.0)
            a = float(step - lower_n + 1) / float(rel_n)
            s = a * a * (3.0 - 2.0 * a)
            dsv = 6.0 * a * (1.0 - a) / (float(rel_n) * dt_ctrl)
            wc = (1.0 - s) * self.w_pl + s * self.w_pl_open
            vc = (self.w_pl_open - self.w_pl) * dsv
            qr_s, _ = interpolate_coupled_pose_and_vel(
                self.topology, self.q_pl, self.q_pl_op, s, 0.0
            )
            qt_c = (1.0 - s) * self.Q_TI_BASE + s * self.Q_TI_OPEN
            sq_now = self.SQUEEZE_N * (1.0 - s)
            th_bl = self.TH_BL_MAX * (1.0 - s)
            os_bl = s
        else:
            a = min(1.0, float(step - lower_n - rel_n + 1) / float(n_r))
            s = a * a * (3.0 - 2.0 * a)
            dsv = 6.0 * a * (1.0 - a) / (float(n_r) * dt_ctrl) if a < 1.0 else 0.0
            wc = (1.0 - s) * self.w_pl_open + s * self.w_ret
            vc = (self.w_ret - self.w_pl_open) * dsv
            qr_s, _ = interpolate_coupled_pose_and_vel(
                self.topology, self.q_pl_op, self.q_ret, s, 0.0
            )
            qt_c = self.Q_TI_OPEN
            sq_now = 0.0
            th_bl = 0.0
            os_bl = 1.0
        ctrl = self._compute_ctrl(
            model,
            data,
            wc,
            vc,
            qr_s,
            qt_c,
            sq_now,
            dt_ctrl,
            open_stiff_blend=os_bl,
            th_blend=th_bl,
            calm_blend=1.0,
        )
        return ctrl, self.w_pl

    def phase_info_at(self, global_ctrl_step: int) -> tuple[str, int, int, np.ndarray]:
        """Return ``(phase_name, phase_step, phase_n_steps, target_wrist)`` without side effects."""
        remaining = max(0, int(global_ctrl_step))
        chosen_phase = PICK_PLACE_PHASE_NAMES[-1]
        chosen_step = max(0, int(self.phase_steps[chosen_phase]) - 1)
        chosen_n = int(self.phase_steps[chosen_phase])
        for pname in PICK_PLACE_PHASE_NAMES:
            n_steps = int(self.phase_steps[pname])
            if remaining < n_steps:
                chosen_phase = pname
                chosen_step = remaining
                chosen_n = n_steps
                break
            remaining -= n_steps
        return chosen_phase, chosen_step, chosen_n, self.wrist_target_by_phase[chosen_phase]

    def step_at(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        global_ctrl_step: int,
        dt_ctrl: float,
    ) -> tuple[np.ndarray, str, np.ndarray]:
        """Map a monotonically increasing control step into the 7-phase sequence."""
        chosen_phase, chosen_step, chosen_n, _ = self.phase_info_at(global_ctrl_step)
        ctrl, target_wrist = self.step_phase(
            model, data, chosen_phase, chosen_step, chosen_n, dt_ctrl
        )
        return ctrl, chosen_phase, target_wrist


def _build_perturbed_pick_place_scene(
    *,
    vial_xy_offset_m: tuple[float, float] = (0.0, 0.0),
    vial_mass_scale: float = 1.0,
    vial_friction_scale: float = 1.0,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build the dynamic workbench scene with validated in-memory perturbations."""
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
        prop_pos=prop_pos,
        dynamic_props=True,
        pelvis_weld_stand=True,
    )
    if float(vial_mass_scale) != 1.0:
        vial_spec_body = spec.body("prop_calibration_vial")
        if vial_spec_body is None:
            raise KeyError("prop_calibration_vial body missing from composed spec")
        for geom in vial_spec_body.geoms:
            if float(geom.mass) > 0.0:
                geom.mass = float(geom.mass) * float(vial_mass_scale)

    model = spec.compile()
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
        # MuJoCo combines equal-priority contact friction via max(geom1, geom2).
        # Scale left-hand contact geoms by vial_friction_scale when < 1.0 so
        # low-friction vial perturbations (0.90x, 0.08x) genuinely reduce
        # hand-vial sliding friction instead of being masked by the 1.0 default
        # finger friction; scales >= 1.0 leave hand friction at 1.0 (scaling
        # vial-table friction only) to preserve M15/M16 high-friction semantics.
        hand_l_bids = {int(model.body(bname).id) for bname in HAND_COLLISION_BODIES_L}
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


def inspect_tote_cavity_geometry(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    vial_radius_m: float = 0.030,
) -> dict[str, Any]:
    """Compute exact world/local tote rim height, floor height, and interior cavity bounds."""
    if not math.isfinite(vial_radius_m) or vial_radius_m < 0.0:
        raise ValueError("vial_radius_m must be non-negative and finite")
    tote_bid = int(model.body("tote_calibration_tote").id)
    tote_pos = data.body(tote_bid).xpos.copy()
    tote_rot = data.body(tote_bid).xmat.reshape(3, 3).copy()

    rim_top_z = -math.inf
    floor_top_z = -math.inf
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != tote_bid:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        mid = int(model.geom_dataid[gid])
        if mid >= 0:
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            verts_local = model.mesh_vert[vadr : vadr + vnum]
            geom_rot = data.geom_xmat[gid].reshape(3, 3)
            geom_pos = data.geom_xpos[gid]
            verts_world = verts_local @ geom_rot.T + geom_pos
            g_max_z = float(np.max(verts_world[:, 2]))
        else:
            _, _, dz = _geom_world_half_extents(model, data, gid)
            g_max_z = float(data.geom_xpos[gid][2]) + dz
        rim_top_z = max(rim_top_z, g_max_z)
        gname = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), gid) or "")
        if "base" in gname:
            floor_top_z = max(floor_top_z, g_max_z)

    if not math.isfinite(rim_top_z) or not math.isfinite(floor_top_z):
        raise ValueError("Unable to determine tote rim/floor heights from collision geoms")

    site_id = int(model.site("tote_interior_center_site").id)
    site_world_pos = data.site_xpos[site_id].copy()
    site_local_pos = tote_rot.T @ (site_world_pos - tote_pos)
    site_half_local = np.asarray(model.site_size[site_id], dtype=np.float64).copy()
    site_world_half = np.abs(data.site_xmat[site_id].reshape(3, 3)) @ site_half_local
    return {
        "tote_body_pos_m": [round(float(x), 6) for x in tote_pos],
        "rim_top_z_m": round(float(rim_top_z), 6),
        "interior_floor_z_m": round(float(floor_top_z), 6),
        "interior_center_world_m": [round(float(x), 6) for x in site_world_pos],
        "interior_half_extents_world_m": [round(float(x), 6) for x in site_world_half],
        "interior_center_local_m": [round(float(x), 6) for x in site_local_pos],
        "interior_half_extents_local_m": [round(float(x), 6) for x in site_half_local],
        "vial_radius_m": round(float(vial_radius_m), 6),
    }


def compute_hand_tote_penetrations(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    body_ids: set[int] | None = None,
    tote_body_id: int | None = None,
    penetration_tol_m: float = 1e-4,
) -> dict[str, Any]:
    """Count hand/forearm-to-tote contacts and analytic geometric penetrations."""
    arm_hand_bodies = (
        HAND_COLLISION_BODIES_L
        + HAND_COLLISION_BODIES_R
        + ("ulna_l", "radius_l", "ulna_r", "radius_r")
    )
    if body_ids is None:
        check_ids: set[int] = set()
        for bname in arm_hand_bodies:
            try:
                check_ids.add(int(model.body(bname).id))
            except KeyError:
                continue
    else:
        check_ids = body_ids
    if tote_body_id is None:
        tote_bid = int(model.body("tote_calibration_tote").id)
    else:
        tote_bid = int(tote_body_id)

    contacts = 0
    penetrations = 0
    min_dist = math.inf
    for idx in range(int(data.ncon)):
        c = data.contact[idx]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        if (b1 in check_ids and b2 == tote_bid) or (b2 in check_ids and b1 == tote_bid):
            contacts += 1
            dist = float(c.dist)
            if math.isfinite(dist):
                min_dist = min(min_dist, dist)
                if dist < -float(penetration_tol_m):
                    penetrations += 1
    return {
        "contact_count": int(contacts),
        "penetration_count": int(penetrations),
        "min_dist_mm": _nullable_float(min_dist * 1000.0, 4) if math.isfinite(min_dist) else None,
    }


def evaluate_vial_in_tote_cavity(
    vial_pos: np.ndarray | tuple[float, float, float],
    tote_pos: np.ndarray | tuple[float, float, float],
    tote_xmat: np.ndarray | tuple[float, ...],
    tote_geometry: dict[str, Any],
    *,
    wall_margin_m: float = 0.025,
) -> dict[str, Any]:
    """Check whether ``vial_pos`` sits cleanly inside the tote interior cavity in tote frame."""
    vial = _required_vector3(vial_pos, "vial_pos")
    tote = _required_vector3(tote_pos, "tote_pos")
    rot = np.asarray(tote_xmat, dtype=np.float64)
    if rot.shape == (9,):
        rot = rot.reshape(3, 3)
    if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
        raise ValueError("tote_xmat must be a finite 3x3 rotation matrix")
    if not math.isfinite(wall_margin_m) or float(wall_margin_m) < 0.0:
        raise ValueError("wall_margin_m must be non-negative and finite")
    local_center = np.asarray(tote_geometry["interior_center_local_m"], dtype=np.float64)
    local_half = np.asarray(tote_geometry["interior_half_extents_local_m"], dtype=np.float64)
    vial_radius_m = float(tote_geometry.get("vial_radius_m", 0.030))
    rel_local = rot.T @ (vial - tote)
    dx_local = abs(float(rel_local[0] - local_center[0]))
    dy_local = abs(float(rel_local[1] - local_center[1]))
    wall_margin_x_m = float(local_half[0]) - dx_local
    wall_margin_y_m = float(local_half[1]) - dy_local
    min_wall_margin_m = min(wall_margin_x_m, wall_margin_y_m)
    inside_xy = bool(min_wall_margin_m >= float(wall_margin_m))
    rim_z = float(tote_geometry["rim_top_z_m"])
    floor_z = float(tote_geometry["interior_floor_z_m"])
    tote_init_z = float(tote_geometry["tote_body_pos_m"][2])
    floor_local_z = floor_z - tote_init_z
    rim_local_z = rim_z - tote_init_z
    inside_z = bool(
        float(rel_local[2]) >= floor_local_z - 0.010
        and float(rel_local[2]) <= rim_local_z - 0.020
    )
    return {
        "inside_xy": inside_xy,
        "inside_cavity": bool(inside_xy and inside_z),
        "radial_center_error_mm": _nullable_float(
            math.hypot(dx_local, dy_local) * 1000.0, 4
        ),
        "min_wall_margin_mm": _nullable_float(min_wall_margin_m * 1000.0, 4),
        "min_vial_edge_wall_clearance_mm": _nullable_float(
            (min_wall_margin_m - vial_radius_m) * 1000.0, 4
        ),
        "vial_local_xy_m": [round(float(rel_local[0]), 6), round(float(rel_local[1]), 6)],
    }


def run_workbench_pick_place_harness(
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
    pinch_feedback: bool = True,
    vial_xy_offset_m: tuple[float, float] = (0.0, 0.0),
    vial_mass_scale: float = 1.0,
    vial_friction_scale: float = 1.0,
    reactive_grasp: bool = True,
) -> dict[str, Any]:
    """Run the opt-in dynamic-vial seven-phase pick/place workbench core.

    Failure to acquire the qualified opposing pinch fails closed: all downstream
    phases are reported as skipped and no attachment or object-state reset is used.
    """
    del pinch_feedback
    requested = {
        "hover": hover_steps,
        "pre_grasp": pre_grasp_steps,
        "pinch_close": pinch_close_steps,
        "lift": lift_steps,
        "hold": hold_steps,
        "transport": transport_steps,
        "place": place_steps,
    }
    if any(int(value) < 1 for value in requested.values()) or frame_skip < 1:
        raise ValueError("all phase steps and frame_skip must be >= 1")
    if place_steps < 4:
        raise ValueError("place_steps must be >= 4 for lower, release, and settle")
    if grasp_dwell_substeps < 1:
        raise ValueError("grasp_dwell_substeps must be >= 1")
    if not math.isfinite(lift_height_m) or lift_height_m <= 0.0:
        raise ValueError("lift_height_m must be positive and finite")
    if not math.isfinite(min_normal_force_n) or min_normal_force_n <= 0.0:
        raise ValueError("min_normal_force_n must be positive and finite")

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

    topology = build_coupling_topology()
    model, data, perturbations_info = _build_perturbed_pick_place_scene(
        vial_xy_offset_m=vial_xy_offset_m,
        vial_mass_scale=vial_mass_scale,
        vial_friction_scale=vial_friction_scale,
    )

    vial_body = "prop_calibration_vial"
    tote_body = "tote_calibration_tote"
    wrist_body = "lunate_l"
    initial_vial = data.body(vial_body).xpos.copy()
    initial_tote = data.body(tote_body).xpos.copy()
    targets = build_pick_place_targets(
        initial_vial,
        data.site("prop_cap_top_site").xpos,
        data.site("prop_grasp_grip_site").xpos,
        data.site("workbench_prop_zone_site").xpos,
        lift_height_m=lift_height_m,
    )
    active_arm = TRUNK_IND_JOINTS | ARM_IND_JOINTS_L
    pinch_joint_names = frozenset(WorkbenchPickPlaceStepper.TI_NAMES)
    active_grip = active_arm | pinch_joint_names

    stepper = WorkbenchPickPlaceStepper(
        model,
        topology,
        initial_vial=initial_vial,
        place_object=targets["place_object"],
        q_start=data.qpos[:ANTHRO_NQ].copy(),
        lift_height_m=lift_height_m,
        phase_steps=requested,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp=reactive_grasp,
    )
    targets["hover_wrist"] = stepper.w_ho_ref.copy()
    targets["pre_grasp_wrist"] = stepper.w_pr.copy()
    targets["pinch_wrist"] = stepper.w_pi.copy()
    targets["pinch_thumb"] = stepper.pinch_thumb_target.copy()
    targets["pinch_index"] = stepper.pinch_index_target.copy()
    targets["lift_wrist"] = stepper.w_li.copy()
    targets["hold_wrist"] = stepper.w_li.copy()
    targets["transport_wrist"] = stepper.w_tr.copy()
    targets["place_wrist"] = stepper.w_pl.copy()

    phase_specs: list[dict[str, Any]] = []
    for phase_name in PICK_PLACE_PHASE_NAMES:
        phase_specs.append(
            {
                "name": phase_name,
                "steps": int(requested[phase_name]),
                "frame_skip": int(frame_skip),
                "target": stepper.wrist_target_by_phase[phase_name],
                "ik": stepper.ik_by_name[phase_name],
                "q_to": stepper.q_by_phase[phase_name],
            }
        )

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    hand_geoms = collect_hand_collision_geoms(model)
    wrist_vel_dofs: dict[str, int] = {
        jname: int(topology.ind_dofadr[topology.name_to_ind[jname]])
        for jname in WRIST_VELOCITY_JOINTS_L
    }
    phase_reports: list[dict[str, Any]] = []
    nan_free = True
    grasp_acquired = False
    slip_reference: np.ndarray | None = None
    lift_initial_base_z_m: float | None = None
    skip_reason: str | None = None
    reactive_peak_thumb_n = 0.0
    reactive_peak_index_n = 0.0
    reactive_peak_shear_ratio = 0.0
    reactive_peak_epl_boost = 0.0
    reactive_peak_squeeze_boost_n = 0.0
    reactive_active_steps = 0

    for phase_spec in phase_specs:
        phase_name = str(phase_spec["name"])
        if skip_reason is not None:
            phase_reports.append(
                _skipped_pick_place_phase(
                    phase_spec,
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

        n_steps = int(phase_spec["steps"])
        q_to = np.asarray(phase_spec["q_to"], dtype=np.float64)
        target_wrist = np.asarray(phase_spec["target"], dtype=np.float64)
        start_object = data.body(vial_body).xpos.copy()
        start_upright = float(data.body(vial_body).xmat[8])
        start_wrist = data.body(wrist_body).xpos.copy()
        trace = _new_pick_place_trace()
        wrist_vel_max: dict[str, float] = {jn: 0.0 for jn in WRIST_VELOCITY_JOINTS_L}
        wrist_vel_sq_sum: dict[str, float] = {jn: 0.0 for jn in WRIST_VELOCITY_JOINTS_L}
        wrist_vel_samples = 0
        physics_substeps = 0
        actual_steps = 0
        aborted = False
        lower_steps = 0
        release_steps = 0
        if phase_name == "place":
            lower_steps, release_steps, _ = WorkbenchPickPlaceStepper.place_segment_counts(
                n_steps
            )

        for step in range(n_steps):
            actual_steps = step + 1
            ctrl, _target_wrist = stepper.step_phase(
                model, data, phase_name, step, n_steps, dt_ctrl
            )
            rtel = stepper.last_reactive_telemetry
            reactive_peak_thumb_n = max(
                reactive_peak_thumb_n, float(rtel["thumb_normal_force_n"])
            )
            reactive_peak_index_n = max(
                reactive_peak_index_n, float(rtel["index_normal_force_n"])
            )
            reactive_peak_shear_ratio = max(
                reactive_peak_shear_ratio, float(rtel["max_shear_ratio"])
            )
            reactive_peak_epl_boost = max(
                reactive_peak_epl_boost, float(rtel["reactive_epl_boost"])
            )
            reactive_peak_squeeze_boost_n = max(
                reactive_peak_squeeze_boost_n, float(rtel["reactive_squeeze_boost_n"])
            )
            if rtel["reactive_active"]:
                reactive_active_steps += 1
            data.ctrl[:ANTHRO_NU] = ctrl[:ANTHRO_NU]
            for _substep in range(frame_skip):
                mujoco.mj_step(model, data)
                physics_substeps += 1
                if not pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                contacts = collect_pick_place_contacts(model, data)
                if not contacts.finite:
                    nan_free = False
                    aborted = True
                    break
                clearance = compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                clearance_mm = clearance["min_clearance_mm"]
                if clearance_mm is not None:
                    trace["min_hand_clearance_mm"] = min(
                        float(trace["min_hand_clearance_mm"]), float(clearance_mm)
                    )
                penetration_count = int(clearance["penetration_count"])
                if penetration_count:
                    trace["hand_penetration_substeps"] += 1
                    trace["max_hand_penetration_count"] = max(
                        int(trace["max_hand_penetration_count"]), penetration_count
                    )
                trace["contacts"].append(contacts)
                trace["grasp"].append(contacts.pinch_sample())
                obj_pos = data.body(vial_body).xpos.copy()
                wrist_pos = data.body(wrist_body).xpos.copy()
                trace["object"].append(obj_pos)
                trace["wrist"].append(wrist_pos)
                trace["wrist_local_object"].append(
                    compute_wrist_local_offset(
                        obj_pos, wrist_pos, data.body(wrist_body).xmat
                    )
                )
                trace["upright"].append(float(data.body(vial_body).xmat[8]))
                trace["tote"].append(data.body(tote_body).xpos.copy())
                for jn, d_idx in wrist_vel_dofs.items():
                    v_abs = abs(float(data.qvel[d_idx]))
                    if v_abs > wrist_vel_max[jn]:
                        wrist_vel_max[jn] = v_abs
                    wrist_vel_sq_sum[jn] += v_abs * v_abs
                wrist_vel_samples += 1
            if aborted:
                break

        phase_metrics = _build_pick_place_phase_metrics(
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
        state_finite = pick_place_state_is_finite(data) and not aborted
        end_object = data.body(vial_body).xpos.copy() if state_finite else None
        end_wrist = data.body(wrist_body).xpos.copy() if state_finite else None
        end_wrist_error_mm = (
            _nullable_float(np.linalg.norm(target_wrist - end_wrist) * 1000.0, 4)
            if end_wrist is not None
            else None
        )
        phase_reports.append(
            {
                "phase": phase_name,
                "status": "failed_nonfinite" if aborted else "completed",
                "skip_reason": None,
                "requested_steps": n_steps,
                "requested_substeps": n_steps * frame_skip,
                "actual_steps": int(actual_steps),
                "actual_substeps": int(physics_substeps),
                "metric_substeps": int(len(trace["object"])),
                "target_wrist_pos_m": _nullable_vector(target_wrist),
                "start_wrist_pos_m": _nullable_vector(start_wrist),
                "end_wrist_pos_m": _nullable_vector(end_wrist)
                if end_wrist is not None
                else None,
                "end_wrist_error_mm": end_wrist_error_mm,
                "end_thumb_pos_m": (
                    _nullable_vector(data.body("distal_thumb_l").xpos)
                    if state_finite
                    else None
                ),
                "end_index_pos_m": (
                    _nullable_vector(data.body("distph2_l").xpos)
                    if state_finite
                    else None
                ),
                "thumb_target_error_mm": (
                    _nullable_float(
                        np.linalg.norm(
                            targets["pinch_thumb"] - data.body("distal_thumb_l").xpos
                        )
                        * 1000.0,
                        4,
                    )
                    if phase_name == "pinch_close" and state_finite
                    else None
                ),
                "index_target_error_mm": (
                    _nullable_float(
                        np.linalg.norm(
                            targets["pinch_index"] - data.body("distph2_l").xpos
                        )
                        * 1000.0,
                        4,
                    )
                    if phase_name == "pinch_close" and state_finite
                    else None
                ),
                "end_left_arm_hand_q_error_rad": (
                    {
                        name: _nullable_float(
                            q_to[topology.ind_qposadr[topology.name_to_ind[name]]]
                            - data.qpos[topology.ind_qposadr[topology.name_to_ind[name]]]
                        )
                        for name in sorted(active_grip)
                    }
                    if phase_name == "pinch_close" and state_finite
                    else None
                ),
                "ik": _pick_place_ik_report(phase_spec["ik"]),
                "object_start_pos_m": _nullable_vector(start_object),
                "object_end_pos_m": _nullable_vector(end_object)
                if end_object is not None
                else None,
                "object_start_upright_cosine": _nullable_float(start_upright),
                "object_end_upright_cosine": (
                    _nullable_float(data.body(vial_body).xmat[8])
                    if state_finite
                    else None
                ),
                "contact_evidence": _phase_contact_evidence(trace["contacts"]),
                "control": {
                    "mode": "two_stage_operational_space_muscle_qp",
                    "feedback_ik_updates": 0,
                    "max_reference_step_rad": 0.0,
                    "last_feedback_ik": None,
                },
                "hand_table": _phase_hand_table_metrics(trace),
                "wrist_velocity_rad_s": {
                    "max": {
                        jn: _nullable_float(wrist_vel_max[jn], 4)
                        for jn in WRIST_VELOCITY_JOINTS_L
                    },
                    "rms": {
                        jn: (
                            _nullable_float(
                                math.sqrt(wrist_vel_sq_sum[jn] / float(wrist_vel_samples)),
                                4,
                            )
                            if wrist_vel_samples > 0
                            else None
                        )
                        for jn in WRIST_VELOCITY_JOINTS_L
                    },
                },
                "place_segments": (
                    {
                        "lower": {
                            "requested_steps": int(lower_steps),
                            "actual_steps": int(min(actual_steps, lower_steps)),
                        },
                        "release": {
                            "requested_steps": int(release_steps),
                            "actual_steps": int(
                                min(max(actual_steps - lower_steps, 0), release_steps)
                            ),
                        },
                        "settle": {
                            "requested_steps": int(
                                n_steps - lower_steps - release_steps
                            ),
                            "actual_steps": int(
                                max(actual_steps - lower_steps - release_steps, 0)
                            ),
                        },
                    }
                    if phase_name == "place"
                    else None
                ),
                "metrics": phase_metrics,
            }
        )

        if aborted:
            skip_reason = "nonfinite_state"
            continue
        if phase_name == "pinch_close":
            grasp_acquired = bool(phase_metrics["grasp"]["acquired"])
            if not grasp_acquired:
                skip_reason = "grasp_not_acquired"
            else:
                slip_reference = compute_wrist_local_offset(
                    data.body(vial_body).xpos,
                    data.body(wrist_body).xpos,
                    data.body(wrist_body).xmat,
                )
                lift_initial_base_z_m = float(data.body(vial_body).xpos[2])

    completed = bool(
        nan_free and skip_reason is None and grasp_acquired and len(phase_reports) == 7
    )
    by_phase = {report["phase"]: report for report in phase_reports}
    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not grasp_acquired:
        failure_reasons.append("grasp_not_acquired")

    if completed:
        lift_metrics = by_phase["lift"]["metrics"]
        lift_gain = lift_metrics.get("end_height_gain_mm")
        if lift_gain is None or float(lift_gain) < float(
            thresholds["min_lift_height_gain_m"]
        ) * 1000.0:
            failure_reasons.append("lift_height_gain_below_threshold")
        if lift_metrics.get("end_clear_of_table") is not True:
            failure_reasons.append("lift_clear_of_table_not_achieved")
        lift_contacts = by_phase["lift"]["contact_evidence"]
        if lift_contacts["vial_table_contact_substeps"] >= int(
            lift_contacts["actual_substeps"]
        ) and int(lift_contacts["actual_substeps"]) > 0:
            failure_reasons.append("lift_table_contact_persisted")

        for phase_name in ("lift", "hold", "transport"):
            failure_reasons.extend(
                grasp_phase_failure_reasons(
                    phase_name, by_phase[phase_name]["metrics"], thresholds
                )
            )

        for phase_report in phase_reports:
            if int(phase_report["hand_table"]["penetration_substeps"]) > 0:
                failure_reasons.append(
                    f"{phase_report['phase']}_hand_table_penetration"
                )

        hold_metrics = by_phase["hold"]["metrics"]
        hold_drift = hold_metrics.get("max_hold_drift_mm")
        if hold_drift is None or float(hold_drift) > float(
            thresholds["max_hold_drift_m"]
        ) * 1000.0:
            failure_reasons.append("hold_drift_above_threshold")
        for metric_name, threshold_name, reason in (
            ("max_object_speed_mps", "max_hold_speed_mps", "hold_speed_above_threshold"),
            (
                "end_object_speed_mps",
                "max_hold_end_speed_mps",
                "hold_end_speed_above_threshold",
            ),
        ):
            value = hold_metrics.get(metric_name)
            if value is None or float(value) > float(thresholds[threshold_name]):
                failure_reasons.append(reason)

        transport_metrics = by_phase["transport"]["metrics"]
        transport_error = transport_metrics.get("end_target_error_mm")
        if transport_error is None or float(transport_error) > float(
            thresholds["max_transport_end_target_error_m"]
        ) * 1000.0:
            failure_reasons.append("transport_end_target_error_above_threshold")
        tote_displacement = transport_metrics.get("max_tote_displacement_mm")
        if tote_displacement is None or float(tote_displacement) > float(
            thresholds["max_tote_displacement_m"]
        ) * 1000.0:
            failure_reasons.append("transport_tote_displacement_above_threshold")
        failure_reasons.extend(
            placement_failure_reasons(by_phase["place"]["metrics"], thresholds)
        )

    if not completed and not failure_reasons:
        failure_reasons.append("sequence_incomplete")
    passed = bool(completed and nan_free and grasp_acquired and not failure_reasons)
    total_actual_steps = sum(int(report["actual_steps"]) for report in phase_reports)
    total_actual_substeps = sum(
        int(report["actual_substeps"]) for report in phase_reports
    )
    summary = {
        "grasp_acquired": bool(grasp_acquired),
        "pinch_qualified_substeps": int(
            by_phase["pinch_close"]["metrics"]["grasp"]["qualified_substeps"]
        ),
        "pinch_max_dwell_substeps": int(
            by_phase["pinch_close"]["metrics"]["grasp"][
                "max_consecutive_qualified_substeps"
            ]
        ),
        "lift_end_height_gain_mm": by_phase["lift"]["metrics"].get(
            "end_height_gain_mm"
        ),
        "hold_max_drift_mm": by_phase["hold"]["metrics"].get("max_hold_drift_mm"),
        "transport_end_target_error_mm": by_phase["transport"]["metrics"].get(
            "end_target_error_mm"
        ),
        "transport_max_tote_displacement_mm": by_phase["transport"]["metrics"].get(
            "max_tote_displacement_mm"
        ),
        "place_horizontal_error_mm": by_phase["place"]["metrics"].get(
            "final_horizontal_error_mm"
        ),
        "place_base_height_error_mm": by_phase["place"]["metrics"].get(
            "final_base_height_error_mm"
        ),
        "place_upright_cosine": by_phase["place"]["metrics"].get("upright_cosine"),
        "place_table_supported": by_phase["place"]["metrics"].get("table_supported"),
        "place_hand_released": by_phase["place"]["metrics"].get("hand_released"),
        "place_settled_dwell_substeps": by_phase["place"]["metrics"].get(
            "settled_dwell_substeps"
        ),
    }
    return {
        "schema": PICK_PLACE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo simulation only under pelvis_weld_stand=True. "
            "A passing report is not physical grasp qualification, operational authorization, "
            "manufacturing release, or evidence of standing or walking."
        ),
        "completed": bool(completed),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "phase_order": list(PICK_PLACE_PHASE_NAMES),
        "fixed_place_target_m": _nullable_vector(targets["place_object"]),
        "fixed_targets_m": {
            name: _nullable_vector(value) for name, value in targets.items()
        },
        "thresholds": thresholds,
        "contact_policy": {
            "required_grasp_bodies": ["distal_thumb_l", "distph2_l"],
            "normal_force_semantics": (
                "The tiny min_normal_force_n threshold qualifies positive contact presence "
                "only; it is not a payload-qualified grip-force or safety threshold."
            ),
            "diagnostic_contacts": [
                "other_left_hand_vial",
                "right_hand_vial",
                "hand_table_contact_without_analytic_penetration",
                "vial_tote",
            ],
            "pass_gates": [
                "qualified_thumb_index_dwell_and_phase_end_retention",
                "analytic_hand_table_penetration",
                "persistent_vial_table_support_throughout_lift",
                "unwanted_tote_displacement",
                "final_table_support_release_and_settling",
            ],
        },
        "requested_steps": requested,
        "frame_skip": int(frame_skip),
        "physics_timestep_s": _nullable_float(dt_s, 9),
        "actual_steps": int(total_actual_steps),
        "actual_substeps": int(total_actual_substeps),
        "sim_time_s": _nullable_float(total_actual_substeps * dt_s, 6),
        "nan_free": bool(nan_free),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "dynamic_props": True,
            "pelvis_weld_stand": True,
            "vial_dynamic_under_gravity": True,
            "attachment_or_object_qpos_rewrite_used": False,
            "perturbations": perturbations_info,
        },
        "controller": {
            "type": "HillMuscleQPController",
            "persistent_across_phases": True,
            "shared_coupling_topology": True,
            "independent_dof_count": int(topology.n_ind),
            "reactive_grasp": bool(reactive_grasp),
            "tactile_feedback_mode": (
                "fingertip_contact_and_proprioception"
                if reactive_grasp
                else "open_loop_baseline"
            ),
        },
        "reactive_telemetry": {
            "peak_thumb_normal_force_n": _nullable_float(reactive_peak_thumb_n, 4),
            "peak_index_normal_force_n": _nullable_float(reactive_peak_index_n, 4),
            "peak_shear_ratio": _nullable_float(reactive_peak_shear_ratio, 4),
            "peak_epl_boost": _nullable_float(reactive_peak_epl_boost, 4),
            "peak_squeeze_boost_n": _nullable_float(reactive_peak_squeeze_boost_n, 4),
            "reactive_active_steps": int(reactive_active_steps),
        },
        "summary": summary,
        "phases": phase_reports,
    }


DEFAULT_PICK_PLACE_GAUNTLET_TRIALS: tuple[dict[str, Any], ...] = (
    {
        "name": "nominal",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 1.0,
        "vial_friction_scale": 1.0,
    },
    {
        "name": "xy_plus_8_0",
        "vial_xy_offset_m": (0.008, 0.0),
        "vial_mass_scale": 1.0,
        "vial_friction_scale": 1.0,
    },
    {
        "name": "xy_minus_5_4",
        "vial_xy_offset_m": (-0.005, -0.004),
        "vial_mass_scale": 1.0,
        "vial_friction_scale": 1.0,
    },
    {
        "name": "mass_light_0p95",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 0.95,
        "vial_friction_scale": 1.0,
    },
    {
        "name": "mass_heavy_1p15",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 1.15,
        "vial_friction_scale": 1.0,
    },
    {
        "name": "friction_low_0p90",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 1.0,
        "vial_friction_scale": 0.90,
    },
    {
        "name": "friction_high_1p05",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 1.0,
        "vial_friction_scale": 1.05,
    },
)


def run_workbench_pick_place_gauntlet(
    trials: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    **harness_kwargs: Any,
) -> dict[str, Any]:
    """Run a deterministic multi-trial perturbation gauntlet with fail-closed reporting."""
    trial_specs = (
        list(DEFAULT_PICK_PLACE_GAUNTLET_TRIALS) if trials is None else list(trials)
    )
    if not trial_specs:
        raise ValueError("trials must contain at least one perturbation trial")

    trial_reports: list[dict[str, Any]] = []
    failure_reasons: list[str] = []
    passed_count = 0
    all_nan_free = True

    worst_slip: float | None = None
    worst_drift: float | None = None
    worst_transport_err: float | None = None
    worst_tote_disp: float | None = None
    worst_place_xy: float | None = None
    min_upright: float | None = None
    min_retention: float | None = None
    total_penetrations = 0

    for idx, spec_item in enumerate(trial_specs):
        if not isinstance(spec_item, dict):
            raise ValueError(f"trial {idx} specification must be a dict")
        name = str(spec_item.get("name") or f"trial_{idx}")
        xy_raw = spec_item.get("vial_xy_offset_m", (0.0, 0.0))
        xy_arr = np.asarray(xy_raw, dtype=np.float64)
        if xy_arr.shape != (2,) or not np.all(np.isfinite(xy_arr)):
            raise ValueError(
                f"trial {name!r}: vial_xy_offset_m must be a finite two-vector"
            )
        mass_scale = float(spec_item.get("vial_mass_scale", 1.0))
        fric_scale = float(spec_item.get("vial_friction_scale", 1.0))
        trial_overrides = {
            k: v
            for k, v in spec_item.items()
            if k not in ("name", "vial_xy_offset_m", "vial_mass_scale", "vial_friction_scale")
        }
        call_kwargs = dict(harness_kwargs)
        call_kwargs.update(trial_overrides)

        report = run_workbench_pick_place_harness(
            vial_xy_offset_m=(float(xy_arr[0]), float(xy_arr[1])),
            vial_mass_scale=mass_scale,
            vial_friction_scale=fric_scale,
            **call_kwargs,
        )
        all_nan_free = all_nan_free and bool(report["nan_free"])
        if report["passed"]:
            passed_count += 1
        else:
            reasons = list(report.get("failure_reasons") or ["trial_failed"])
            for reason in reasons:
                failure_reasons.append(f"{name}:{reason}")

        by_phase = {phase["phase"]: phase for phase in report["phases"]}
        slips = [
            by_phase[p]["metrics"].get("max_wrist_relative_slip_mm")
            for p in ("lift", "hold", "transport")
            if p in by_phase
        ]
        finite_slips = [float(v) for v in slips if v is not None and math.isfinite(float(v))]
        trial_max_slip = max(finite_slips) if finite_slips else None

        rets = [
            by_phase[p]["metrics"].get("grasp_retention_ratio")
            for p in ("lift", "hold", "transport")
            if p in by_phase
        ]
        finite_rets = [float(v) for v in rets if v is not None and math.isfinite(float(v))]
        trial_min_ret = min(finite_rets) if finite_rets else None

        trial_pens = sum(
            int(phase["hand_table"]["penetration_substeps"])
            for phase in report["phases"]
        )
        total_penetrations += trial_pens

        summary = report["summary"]
        hold_drift = summary.get("hold_max_drift_mm")
        tr_err = summary.get("transport_end_target_error_mm")
        tote_disp = summary.get("transport_max_tote_displacement_mm")
        pl_xy = summary.get("place_horizontal_error_mm")
        pl_up = summary.get("place_upright_cosine")

        if trial_max_slip is not None:
            worst_slip = (
                trial_max_slip if worst_slip is None else max(worst_slip, trial_max_slip)
            )
        if hold_drift is not None and math.isfinite(float(hold_drift)):
            worst_drift = (
                float(hold_drift)
                if worst_drift is None
                else max(worst_drift, float(hold_drift))
            )
        if tr_err is not None and math.isfinite(float(tr_err)):
            worst_transport_err = (
                float(tr_err)
                if worst_transport_err is None
                else max(worst_transport_err, float(tr_err))
            )
        if tote_disp is not None and math.isfinite(float(tote_disp)):
            worst_tote_disp = (
                float(tote_disp)
                if worst_tote_disp is None
                else max(worst_tote_disp, float(tote_disp))
            )
        if pl_xy is not None and math.isfinite(float(pl_xy)):
            worst_place_xy = (
                float(pl_xy)
                if worst_place_xy is None
                else max(worst_place_xy, float(pl_xy))
            )
        if pl_up is not None and math.isfinite(float(pl_up)):
            min_upright = (
                float(pl_up)
                if min_upright is None
                else min(min_upright, float(pl_up))
            )
        if trial_min_ret is not None:
            min_retention = (
                trial_min_ret
                if min_retention is None
                else min(min_retention, trial_min_ret)
            )

        trial_reports.append(
            {
                "name": name,
                "perturbations": report["scene"]["perturbations"],
                "completed": bool(report["completed"]),
                "passed": bool(report["passed"]),
                "failure_reason": report["failure_reason"],
                "failure_reasons": list(report["failure_reasons"]),
                "nan_free": bool(report["nan_free"]),
                "sim_time_s": report["sim_time_s"],
                "max_wrist_relative_slip_mm": (
                    _nullable_float(trial_max_slip, 4)
                    if trial_max_slip is not None
                    else None
                ),
                "min_grasp_retention_ratio": (
                    _nullable_float(trial_min_ret, 6)
                    if trial_min_ret is not None
                    else None
                ),
                "hand_table_penetration_substeps": int(trial_pens),
                "reactive_telemetry": report["reactive_telemetry"],
                "summary": summary,
            }
        )

    total_trials = len(trial_reports)
    failed_count = total_trials - passed_count
    gauntlet_passed = bool(
        total_trials > 0
        and passed_count == total_trials
        and all_nan_free
        and not failure_reasons
    )
    return {
        "schema": PICK_PLACE_GAUNTLET_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo perturbation gauntlet under pelvis_weld_stand=True "
            "and dynamic_props=True. Fails closed on any trial failure; does not claim "
            "physical grasp qualification, operational authorization, or standing/walking."
        ),
        "passed": gauntlet_passed,
        "nan_free": bool(all_nan_free),
        "total_trials": int(total_trials),
        "passed_trials": int(passed_count),
        "failed_trials": int(failed_count),
        "pass_rate": round(float(passed_count) / float(total_trials), 6),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "worst_case": {
            "max_wrist_relative_slip_mm": (
                _nullable_float(worst_slip, 4) if worst_slip is not None else None
            ),
            "max_hold_drift_mm": (
                _nullable_float(worst_drift, 4) if worst_drift is not None else None
            ),
            "max_transport_end_target_error_mm": (
                _nullable_float(worst_transport_err, 4)
                if worst_transport_err is not None
                else None
            ),
            "max_tote_displacement_mm": (
                _nullable_float(worst_tote_disp, 4)
                if worst_tote_disp is not None
                else None
            ),
            "max_place_horizontal_error_mm": (
                _nullable_float(worst_place_xy, 4)
                if worst_place_xy is not None
                else None
            ),
            "min_place_upright_cosine": (
                _nullable_float(min_upright, 6) if min_upright is not None else None
            ),
            "min_grasp_retention_ratio": (
                _nullable_float(min_retention, 6) if min_retention is not None else None
            ),
            "total_hand_table_penetration_substeps": int(total_penetrations),
        },
        "trials": trial_reports,
    }


def run_workbench_vial_to_tote_harness(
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
    lift_height_m: float = WorkbenchPickPlaceStepper.VIAL_TO_TOTE_LIFT_HEIGHT_M,
    min_normal_force_n: float = 1e-5,
    vial_xy_offset_m: tuple[float, float] = (0.0, 0.0),
    vial_mass_scale: float = 1.0,
    vial_friction_scale: float = 1.0,
    reactive_grasp: bool = True,
) -> dict[str, Any]:
    """Run opt-in dynamic vial-into-tote insertion with rim clearance and cavity gating."""
    requested = {
        "hover": hover_steps,
        "pre_grasp": pre_grasp_steps,
        "pinch_close": pinch_close_steps,
        "lift": lift_steps,
        "hold": hold_steps,
        "transport": transport_steps,
        "place": place_steps,
    }
    if any(int(value) < 1 for value in requested.values()) or frame_skip < 1:
        raise ValueError("all phase steps and frame_skip must be >= 1")
    if place_steps < 4:
        raise ValueError("place_steps must be >= 4 for lower, release, and settle")
    if grasp_dwell_substeps < 1:
        raise ValueError("grasp_dwell_substeps must be >= 1")
    if not math.isfinite(lift_height_m) or lift_height_m <= 0.0:
        raise ValueError("lift_height_m must be positive and finite")
    if not math.isfinite(min_normal_force_n) or min_normal_force_n <= 0.0:
        raise ValueError("min_normal_force_n must be positive and finite")

    topology = build_coupling_topology()
    model, data, perturbations_info = _build_perturbed_pick_place_scene(
        vial_xy_offset_m=vial_xy_offset_m,
        vial_mass_scale=vial_mass_scale,
        vial_friction_scale=vial_friction_scale,
    )
    tote_geometry = inspect_tote_cavity_geometry(model, data)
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

    vial_body = "prop_calibration_vial"
    tote_body = "tote_calibration_tote"
    wrist_body = "lunate_l"
    initial_vial = data.body(vial_body).xpos.copy()
    initial_tote = data.body(tote_body).xpos.copy()
    tote_center = np.asarray(tote_geometry["interior_center_world_m"], dtype=np.float64)
    place_object = np.array([tote_center[0], tote_center[1], tote_floor_z_m], dtype=np.float64)
    transport_object = np.array(
        [tote_center[0], tote_center[1], initial_vial[2] + float(lift_height_m)],
        dtype=np.float64,
    )

    stepper = WorkbenchPickPlaceStepper.for_vial_to_tote(
        model,
        topology,
        data,
        initial_vial=initial_vial,
        place_object=place_object,
        q_start=data.qpos[:ANTHRO_NQ].copy(),
        lift_height_m=lift_height_m,
        phase_steps=requested,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp=reactive_grasp,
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
    phase_specs = [
        {
            "name": phase_name,
            "steps": int(requested[phase_name]),
            "frame_skip": int(frame_skip),
            "target": stepper.wrist_target_by_phase[phase_name],
            "ik": stepper.ik_by_name[phase_name],
            "q_to": stepper.q_by_phase[phase_name],
        }
        for phase_name in PICK_PLACE_PHASE_NAMES
    ]

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * int(frame_skip)
    hand_geoms = collect_hand_collision_geoms(model)
    arm_hand_ids = {
        int(model.body(bname).id)
        for bname in (
            HAND_COLLISION_BODIES_L
            + HAND_COLLISION_BODIES_R
            + ("ulna_l", "radius_l", "ulna_r", "radius_r")
        )
    }
    tote_bid = int(model.body(tote_body).id)
    wrist_vel_dofs: dict[str, int] = {
        jname: int(topology.ind_dofadr[topology.name_to_ind[jname]])
        for jname in WRIST_VELOCITY_JOINTS_L
    }

    phase_reports: list[dict[str, Any]] = []
    nan_free = True
    grasp_acquired = False
    slip_reference: np.ndarray | None = None
    lift_initial_base_z_m: float | None = None
    skip_reason: str | None = None
    reactive_peak_thumb_n = 0.0
    reactive_peak_index_n = 0.0
    reactive_peak_shear_ratio = 0.0
    reactive_peak_epl_boost = 0.0
    reactive_peak_squeeze_boost_n = 0.0
    reactive_active_steps = 0
    max_tote_disp_all_mm = 0.0
    min_tote_upright_all = 1.0

    for phase_spec in phase_specs:
        phase_name = str(phase_spec["name"])
        if skip_reason is not None:
            skipped = _skipped_pick_place_phase(
                phase_spec,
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
                "contact_substeps": 0,
                "penetration_substeps": 0,
                "max_penetration_count": 0,
            }
            phase_reports.append(skipped)
            continue

        n_steps = int(phase_spec["steps"])
        target_wrist = np.asarray(phase_spec["target"], dtype=np.float64)
        start_object = data.body(vial_body).xpos.copy()
        start_upright = float(data.body(vial_body).xmat[8])
        start_wrist = data.body(wrist_body).xpos.copy()
        trace = _new_pick_place_trace()
        wrist_vel_max: dict[str, float] = {jn: 0.0 for jn in WRIST_VELOCITY_JOINTS_L}
        wrist_vel_sq_sum: dict[str, float] = {jn: 0.0 for jn in WRIST_VELOCITY_JOINTS_L}
        wrist_vel_samples = 0
        hand_tote_contact_substeps = 0
        hand_tote_pen_substeps = 0
        hand_tote_max_pen = 0
        physics_substeps = 0
        actual_steps = 0
        aborted = False
        lower_steps = 0
        release_steps = 0
        if phase_name == "place":
            lower_steps, release_steps, _ = WorkbenchPickPlaceStepper.place_segment_counts(
                n_steps
            )

        for step in range(n_steps):
            actual_steps = step + 1
            ctrl, _target_wrist = stepper.step_phase(
                model, data, phase_name, step, n_steps, dt_ctrl
            )
            rtel = stepper.last_reactive_telemetry
            reactive_peak_thumb_n = max(
                reactive_peak_thumb_n, float(rtel["thumb_normal_force_n"])
            )
            reactive_peak_index_n = max(
                reactive_peak_index_n, float(rtel["index_normal_force_n"])
            )
            reactive_peak_shear_ratio = max(
                reactive_peak_shear_ratio, float(rtel["max_shear_ratio"])
            )
            reactive_peak_epl_boost = max(
                reactive_peak_epl_boost, float(rtel["reactive_epl_boost"])
            )
            reactive_peak_squeeze_boost_n = max(
                reactive_peak_squeeze_boost_n, float(rtel["reactive_squeeze_boost_n"])
            )
            if rtel["reactive_active"]:
                reactive_active_steps += 1
            data.ctrl[:ANTHRO_NU] = ctrl[:ANTHRO_NU]
            for _substep in range(frame_skip):
                mujoco.mj_step(model, data)
                physics_substeps += 1
                if not pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                contacts = collect_pick_place_contacts(model, data)
                if not contacts.finite:
                    nan_free = False
                    aborted = True
                    break
                clearance = compute_hand_tabletop_clearance(
                    model,
                    data,
                    tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
                    hand_geoms=hand_geoms,
                    only_over_table=True,
                )
                clearance_mm = clearance["min_clearance_mm"]
                if clearance_mm is not None:
                    trace["min_hand_clearance_mm"] = min(
                        float(trace["min_hand_clearance_mm"]), float(clearance_mm)
                    )
                penetration_count = int(clearance["penetration_count"])
                if penetration_count:
                    trace["hand_penetration_substeps"] += 1
                    trace["max_hand_penetration_count"] = max(
                        int(trace["max_hand_penetration_count"]), penetration_count
                    )
                ht_pen = compute_hand_tote_penetrations(
                    model, data, body_ids=arm_hand_ids, tote_body_id=tote_bid
                )
                if ht_pen["contact_count"] > 0:
                    hand_tote_contact_substeps += 1
                if ht_pen["penetration_count"] > 0:
                    hand_tote_pen_substeps += 1
                    hand_tote_max_pen = max(
                        hand_tote_max_pen, int(ht_pen["penetration_count"])
                    )
                trace["contacts"].append(contacts)
                trace["grasp"].append(contacts.pinch_sample())
                obj_pos = data.body(vial_body).xpos.copy()
                wrist_pos = data.body(wrist_body).xpos.copy()
                tote_pos = data.body(tote_body).xpos.copy()
                tote_up = float(data.body(tote_body).xmat[8])
                max_tote_disp_all_mm = max(
                    max_tote_disp_all_mm,
                    float(np.linalg.norm(tote_pos - initial_tote) * 1000.0),
                )
                min_tote_upright_all = min(min_tote_upright_all, tote_up)
                trace["object"].append(obj_pos)
                trace["wrist"].append(wrist_pos)
                trace["wrist_local_object"].append(
                    compute_wrist_local_offset(
                        obj_pos, wrist_pos, data.body(wrist_body).xmat
                    )
                )
                trace["upright"].append(float(data.body(vial_body).xmat[8]))
                trace["tote"].append(tote_pos)
                for jn, d_idx in wrist_vel_dofs.items():
                    v_abs = abs(float(data.qvel[d_idx]))
                    if v_abs > wrist_vel_max[jn]:
                        wrist_vel_max[jn] = v_abs
                    wrist_vel_sq_sum[jn] += v_abs * v_abs
                wrist_vel_samples += 1
            if aborted:
                break

        phase_metrics = _build_pick_place_phase_metrics(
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
        # Augment phase metrics with rim clearance and tote-floor placement evidence.
        if trace["object"]:
            obj_arr = np.asarray(trace["object"], dtype=np.float64)
            phase_metrics["min_base_z_m"] = _nullable_float(np.min(obj_arr[:, 2]), 6)
            phase_metrics["end_base_z_m"] = _nullable_float(obj_arr[-1, 2], 6)
            phase_metrics["min_rim_clearance_mm"] = _nullable_float(
                (float(np.min(obj_arr[:, 2])) - rim_top_z_m) * 1000.0, 4
            )
            phase_metrics["end_rim_clearance_mm"] = _nullable_float(
                (float(obj_arr[-1, 2]) - rim_top_z_m) * 1000.0, 4
            )
        else:
            phase_metrics["min_base_z_m"] = None
            phase_metrics["end_base_z_m"] = None
            phase_metrics["min_rim_clearance_mm"] = None
            phase_metrics["end_rim_clearance_mm"] = None

        if phase_name == "transport" and trace["object"]:
            phase_metrics["end_cavity"] = evaluate_vial_in_tote_cavity(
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
                s_force, s_fin = _positive_normal_force(snapshot.vial_tote)
                tote_support.append(bool(s_fin and s_force >= min_normal_force_n))
                released.append(
                    not (
                        snapshot.thumb
                        or snapshot.index
                        or snapshot.other_left_hand
                        or snapshot.right_hand
                    )
                )
            tote_place = compute_placement_metrics(
                trace["object"],
                trace["upright"],
                tote_support,
                released,
                place_target=place_object,
                dt_s=dt_s,
                max_settling_speed_mps=float(thresholds["max_settling_speed_mps"]),
                required_settle_dwell_substeps=int(thresholds["settle_dwell_substeps"]),
            )
            cavity_eval = evaluate_vial_in_tote_cavity(
                data.body(vial_body).xpos,
                data.body(tote_body).xpos,
                data.body(tote_body).xmat,
                tote_geometry,
                wall_margin_m=float(thresholds["cavity_wall_margin_m"]),
            )
            orig_table_supported = bool(phase_metrics.get("table_supported", False))
            phase_metrics.update(tote_place)
            phase_metrics["tote_supported"] = tote_place["table_supported"]
            phase_metrics["table_supported"] = orig_table_supported
            phase_metrics["cavity"] = cavity_eval
            phase_metrics["inside_tote_cavity"] = bool(cavity_eval["inside_cavity"])

        state_finite = pick_place_state_is_finite(data) and not aborted
        end_object = data.body(vial_body).xpos.copy() if state_finite else None
        end_wrist = data.body(wrist_body).xpos.copy() if state_finite else None
        end_wrist_error_mm = (
            _nullable_float(np.linalg.norm(target_wrist - end_wrist) * 1000.0, 4)
            if end_wrist is not None
            else None
        )
        phase_reports.append(
            {
                "phase": phase_name,
                "status": "failed_nonfinite" if aborted else "completed",
                "skip_reason": None,
                "requested_steps": n_steps,
                "requested_substeps": n_steps * frame_skip,
                "actual_steps": int(actual_steps),
                "actual_substeps": int(physics_substeps),
                "metric_substeps": int(len(trace["object"])),
                "target_wrist_pos_m": _nullable_vector(target_wrist),
                "start_wrist_pos_m": _nullable_vector(start_wrist),
                "end_wrist_pos_m": _nullable_vector(end_wrist)
                if end_wrist is not None
                else None,
                "end_wrist_error_mm": end_wrist_error_mm,
                "ik": _pick_place_ik_report(phase_spec["ik"]),
                "object_start_pos_m": _nullable_vector(start_object),
                "object_end_pos_m": _nullable_vector(end_object)
                if end_object is not None
                else None,
                "object_start_upright_cosine": _nullable_float(start_upright),
                "object_end_upright_cosine": (
                    _nullable_float(data.body(vial_body).xmat[8])
                    if state_finite
                    else None
                ),
                "contact_evidence": _phase_contact_evidence(trace["contacts"]),
                "hand_table": _phase_hand_table_metrics(trace),
                "wrist_velocity_rad_s": {
                    "max": {
                        jn: _nullable_float(wrist_vel_max[jn], 4)
                        for jn in WRIST_VELOCITY_JOINTS_L
                    },
                    "rms": {
                        jn: (
                            _nullable_float(
                                math.sqrt(wrist_vel_sq_sum[jn] / float(wrist_vel_samples)),
                                4,
                            )
                            if wrist_vel_samples > 0
                            else None
                        )
                        for jn in WRIST_VELOCITY_JOINTS_L
                    },
                },
                "hand_tote": {
                    "contact_substeps": int(hand_tote_contact_substeps),
                    "penetration_substeps": int(hand_tote_pen_substeps),
                    "max_penetration_count": int(hand_tote_max_pen),
                },
                "place_segments": (
                    {
                        "lower": {
                            "requested_steps": int(lower_steps),
                            "actual_steps": int(min(actual_steps, lower_steps)),
                        },
                        "release": {
                            "requested_steps": int(release_steps),
                            "actual_steps": int(
                                min(max(actual_steps - lower_steps, 0), release_steps)
                            ),
                        },
                        "settle": {
                            "requested_steps": int(
                                n_steps - lower_steps - release_steps
                            ),
                            "actual_steps": int(
                                max(actual_steps - lower_steps - release_steps, 0)
                            ),
                        },
                    }
                    if phase_name == "place"
                    else None
                ),
                "metrics": phase_metrics,
            }
        )

        if aborted:
            skip_reason = "nonfinite_state"
            continue
        if phase_name == "pinch_close":
            grasp_acquired = bool(phase_metrics["grasp"]["acquired"])
            if not grasp_acquired:
                skip_reason = "grasp_not_acquired"
            else:
                slip_reference = compute_wrist_local_offset(
                    data.body(vial_body).xpos,
                    data.body(wrist_body).xpos,
                    data.body(wrist_body).xmat,
                )
                lift_initial_base_z_m = float(data.body(vial_body).xpos[2])

    completed = bool(
        nan_free and skip_reason is None and grasp_acquired and len(phase_reports) == 7
    )
    by_phase = {report["phase"]: report for report in phase_reports}
    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not grasp_acquired:
        failure_reasons.append("grasp_not_acquired")

    if completed:
        lift_metrics = by_phase["lift"]["metrics"]
        lift_rim_clr = lift_metrics.get("end_rim_clearance_mm")
        if lift_rim_clr is None or float(lift_rim_clr) < float(
            thresholds["min_lift_rim_clearance_m"]
        ) * 1000.0:
            failure_reasons.append("lift_rim_clearance_below_threshold")
        lift_contacts = by_phase["lift"]["contact_evidence"]
        if (
            lift_contacts["vial_table_contact_substeps"] >= int(lift_contacts["actual_substeps"])
            and int(lift_contacts["actual_substeps"]) > 0
        ):
            failure_reasons.append("lift_table_contact_persisted")

        for phase_name in ("lift", "hold", "transport"):
            failure_reasons.extend(
                grasp_phase_failure_reasons(
                    phase_name, by_phase[phase_name]["metrics"], thresholds
                )
            )

        for phase_report in phase_reports:
            if int(phase_report["hand_table"]["penetration_substeps"]) > 0:
                failure_reasons.append(f"{phase_report['phase']}_hand_table_penetration")
            if int(phase_report["hand_tote"]["penetration_substeps"]) > 0:
                failure_reasons.append(f"{phase_report['phase']}_hand_tote_penetration")

        hold_metrics = by_phase["hold"]["metrics"]
        hold_drift = hold_metrics.get("max_hold_drift_mm")
        if hold_drift is None or float(hold_drift) > float(
            thresholds["max_hold_drift_m"]
        ) * 1000.0:
            failure_reasons.append("hold_drift_above_threshold")
        for metric_name, threshold_name, reason in (
            ("max_object_speed_mps", "max_hold_speed_mps", "hold_speed_above_threshold"),
            (
                "end_object_speed_mps",
                "max_hold_end_speed_mps",
                "hold_end_speed_above_threshold",
            ),
        ):
            value = hold_metrics.get(metric_name)
            if value is None or float(value) > float(thresholds[threshold_name]):
                failure_reasons.append(reason)

        tr_metrics = by_phase["transport"]["metrics"]
        tr_rim_clr = tr_metrics.get("min_rim_clearance_mm")
        if tr_rim_clr is None or float(tr_rim_clr) < float(
            thresholds["min_transport_rim_clearance_m"]
        ) * 1000.0:
            failure_reasons.append("transport_rim_clearance_below_threshold")
        tr_xy_err = tr_metrics.get("end_xy_target_error_mm")
        if tr_xy_err is None or float(tr_xy_err) > float(
            thresholds["max_transport_end_xy_error_m"]
        ) * 1000.0:
            failure_reasons.append("transport_end_xy_error_above_threshold")
        tr_cavity = tr_metrics.get("end_cavity") or {}
        if tr_cavity.get("inside_xy") is not True:
            failure_reasons.append("transport_end_outside_tote_cavity_xy")

        if max_tote_disp_all_mm > float(thresholds["max_tote_displacement_m"]) * 1000.0:
            failure_reasons.append("tote_displacement_above_threshold")
        if min_tote_upright_all < float(thresholds["min_tote_upright_cosine"]):
            failure_reasons.append("tote_upright_cosine_below_threshold")

        pl_metrics = by_phase["place"]["metrics"]
        if pl_metrics.get("inside_tote_cavity") is not True:
            failure_reasons.append("place_outside_tote_cavity")
        pl_z_err = pl_metrics.get("final_base_height_error_mm")
        if pl_z_err is None or float(pl_z_err) > float(
            thresholds["max_place_base_height_error_m"]
        ) * 1000.0:
            failure_reasons.append("place_base_height_error_above_threshold")
        pl_up = pl_metrics.get("upright_cosine")
        if pl_up is None or float(pl_up) < float(thresholds["min_upright_cosine"]):
            failure_reasons.append("place_upright_cosine_below_threshold")
        if pl_metrics.get("tote_supported") is not True:
            failure_reasons.append("place_tote_support_not_confirmed")
        if pl_metrics.get("hand_released") is not True:
            failure_reasons.append("place_hand_release_not_confirmed")
        pl_spd = pl_metrics.get("end_settling_speed_mps")
        if pl_spd is None or float(pl_spd) > float(thresholds["max_settling_speed_mps"]):
            failure_reasons.append("place_settling_speed_above_threshold")
        if int(pl_metrics.get("settled_dwell_substeps") or 0) < int(
            thresholds["settle_dwell_substeps"]
        ):
            failure_reasons.append("place_settle_dwell_below_threshold")

    if not completed and not failure_reasons:
        failure_reasons.append("sequence_incomplete")
    passed = bool(completed and nan_free and grasp_acquired and not failure_reasons)
    total_actual_steps = sum(int(report["actual_steps"]) for report in phase_reports)
    total_actual_substeps = sum(
        int(report["actual_substeps"]) for report in phase_reports
    )
    pl_m = by_phase["place"]["metrics"]
    summary = {
        "grasp_acquired": bool(grasp_acquired),
        "pinch_qualified_substeps": int(
            by_phase["pinch_close"]["metrics"]["grasp"]["qualified_substeps"]
        ),
        "pinch_max_dwell_substeps": int(
            by_phase["pinch_close"]["metrics"]["grasp"][
                "max_consecutive_qualified_substeps"
            ]
        ),
        "lift_end_height_gain_mm": by_phase["lift"]["metrics"].get("end_height_gain_mm"),
        "lift_end_rim_clearance_mm": by_phase["lift"]["metrics"].get(
            "end_rim_clearance_mm"
        ),
        "hold_max_drift_mm": by_phase["hold"]["metrics"].get("max_hold_drift_mm"),
        "transport_min_rim_clearance_mm": by_phase["transport"]["metrics"].get(
            "min_rim_clearance_mm"
        ),
        "transport_end_xy_error_mm": by_phase["transport"]["metrics"].get(
            "end_xy_target_error_mm"
        ),
        "max_tote_displacement_mm": _nullable_float(max_tote_disp_all_mm, 4),
        "min_tote_upright_cosine": _nullable_float(min_tote_upright_all, 6),
        "place_inside_tote_cavity": pl_m.get("inside_tote_cavity"),
        "place_radial_center_error_mm": (
            (pl_m.get("cavity") or {}).get("radial_center_error_mm")
            if isinstance(pl_m.get("cavity"), dict)
            else None
        ),
        "place_min_wall_margin_mm": (
            (pl_m.get("cavity") or {}).get("min_wall_margin_mm")
            if isinstance(pl_m.get("cavity"), dict)
            else None
        ),
        "place_base_height_error_mm": pl_m.get("final_base_height_error_mm"),
        "place_upright_cosine": pl_m.get("upright_cosine"),
        "place_tote_supported": pl_m.get("tote_supported"),
        "place_hand_released": pl_m.get("hand_released"),
        "place_settled_dwell_substeps": pl_m.get("settled_dwell_substeps"),
        "total_hand_table_penetration_substeps": sum(
            int(p["hand_table"]["penetration_substeps"]) for p in phase_reports
        ),
        "total_hand_tote_penetration_substeps": sum(
            int(p["hand_tote"]["penetration_substeps"]) for p in phase_reports
        ),
        "total_hand_tote_contact_substeps": sum(
            int(p["hand_tote"]["contact_substeps"]) for p in phase_reports
        ),
    }
    return {
        "schema": VIAL_TO_TOTE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo dynamic vial-into-tote insertion under "
            "pelvis_weld_stand=True and dynamic_props=True. Not physical grasp "
            "qualification, operational authorization, manufacturing release, or standing/walking."
        ),
        "completed": bool(completed),
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "phase_order": list(PICK_PLACE_PHASE_NAMES),
        "tote_geometry": tote_geometry,
        "fixed_place_target_m": _nullable_vector(place_object),
        "fixed_targets_m": {
            name: _nullable_vector(value) for name, value in targets.items()
        },
        "thresholds": thresholds,
        "requested_steps": requested,
        "frame_skip": int(frame_skip),
        "physics_timestep_s": _nullable_float(dt_s, 9),
        "actual_steps": int(total_actual_steps),
        "actual_substeps": int(total_actual_substeps),
        "sim_time_s": _nullable_float(total_actual_substeps * dt_s, 6),
        "nan_free": bool(nan_free),
        "scene": {
            "lod": "lod1",
            "covering": "none",
            "dynamic_props": True,
            "pelvis_weld_stand": True,
            "vial_dynamic_under_gravity": True,
            "tote_dynamic_under_gravity": True,
            "attachment_or_object_qpos_rewrite_used": False,
            "perturbations": perturbations_info,
        },
        "controller": {
            "type": "HillMuscleQPController",
            "persistent_across_phases": True,
            "shared_coupling_topology": True,
            "independent_dof_count": int(topology.n_ind),
            "reactive_grasp": bool(reactive_grasp),
            "tactile_feedback_mode": (
                "fingertip_contact_and_proprioception"
                if reactive_grasp
                else "open_loop_baseline"
            ),
        },
        "reactive_telemetry": {
            "peak_thumb_normal_force_n": _nullable_float(reactive_peak_thumb_n, 4),
            "peak_index_normal_force_n": _nullable_float(reactive_peak_index_n, 4),
            "peak_shear_ratio": _nullable_float(reactive_peak_shear_ratio, 4),
            "peak_epl_boost": _nullable_float(reactive_peak_epl_boost, 4),
            "peak_squeeze_boost_n": _nullable_float(reactive_peak_squeeze_boost_n, 4),
            "reactive_active_steps": int(reactive_active_steps),
        },
        "summary": summary,
        "phases": phase_reports,
    }


DEFAULT_VIAL_TO_TOTE_GAUNTLET_TRIALS: tuple[dict[str, Any], ...] = (
    DEFAULT_PICK_PLACE_GAUNTLET_TRIALS
)


def run_workbench_vial_to_tote_gauntlet(
    trials: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    **harness_kwargs: Any,
) -> dict[str, Any]:
    """Run a deterministic multi-trial dynamic vial-into-tote perturbation gauntlet."""
    trial_specs = (
        list(DEFAULT_VIAL_TO_TOTE_GAUNTLET_TRIALS) if trials is None else list(trials)
    )
    if not trial_specs:
        raise ValueError("trials must contain at least one perturbation trial")

    trial_reports: list[dict[str, Any]] = []
    failure_reasons: list[str] = []
    passed_count = 0
    all_nan_free = True

    worst_slip: float | None = None
    worst_drift: float | None = None
    min_lift_rim_clr: float | None = None
    min_transport_rim_clr: float | None = None
    worst_transport_xy_err: float | None = None
    worst_place_radial_err: float | None = None
    min_place_wall_margin: float | None = None
    worst_place_z_err: float | None = None
    worst_tote_disp: float | None = None
    min_tote_upright: float | None = None
    min_place_upright: float | None = None
    min_retention: float | None = None
    total_hand_table_pens = 0
    total_hand_tote_pens = 0
    total_hand_tote_contacts = 0

    for idx, spec_item in enumerate(trial_specs):
        if not isinstance(spec_item, dict):
            raise ValueError(f"trial {idx} specification must be a dict")
        name = str(spec_item.get("name") or f"trial_{idx}")
        xy_raw = spec_item.get("vial_xy_offset_m", (0.0, 0.0))
        xy_arr = np.asarray(xy_raw, dtype=np.float64)
        if xy_arr.shape != (2,) or not np.all(np.isfinite(xy_arr)):
            raise ValueError(
                f"trial {name!r}: vial_xy_offset_m must be a finite two-vector"
            )
        mass_scale = float(spec_item.get("vial_mass_scale", 1.0))
        fric_scale = float(spec_item.get("vial_friction_scale", 1.0))
        trial_overrides = {
            k: v
            for k, v in spec_item.items()
            if k not in ("name", "vial_xy_offset_m", "vial_mass_scale", "vial_friction_scale")
        }
        call_kwargs = dict(harness_kwargs)
        call_kwargs.update(trial_overrides)

        report = run_workbench_vial_to_tote_harness(
            vial_xy_offset_m=(float(xy_arr[0]), float(xy_arr[1])),
            vial_mass_scale=mass_scale,
            vial_friction_scale=fric_scale,
            **call_kwargs,
        )
        all_nan_free = all_nan_free and bool(report["nan_free"])
        if report["passed"]:
            passed_count += 1
        else:
            reasons = list(report.get("failure_reasons") or ["trial_failed"])
            for reason in reasons:
                failure_reasons.append(f"{name}:{reason}")

        by_phase = {phase["phase"]: phase for phase in report["phases"]}
        slips = [
            by_phase[p]["metrics"].get("max_wrist_relative_slip_mm")
            for p in ("lift", "hold", "transport")
            if p in by_phase
        ]
        finite_slips = [float(v) for v in slips if v is not None and math.isfinite(float(v))]
        trial_max_slip = max(finite_slips) if finite_slips else None

        rets = [
            by_phase[p]["metrics"].get("grasp_retention_ratio")
            for p in ("lift", "hold", "transport")
            if p in by_phase
        ]
        finite_rets = [float(v) for v in rets if v is not None and math.isfinite(float(v))]
        trial_min_ret = min(finite_rets) if finite_rets else None

        summary = report["summary"]
        trial_htbl_pens = int(summary["total_hand_table_penetration_substeps"])
        trial_htote_pens = int(summary["total_hand_tote_penetration_substeps"])
        trial_htote_contacts = int(summary["total_hand_tote_contact_substeps"])
        total_hand_table_pens += trial_htbl_pens
        total_hand_tote_pens += trial_htote_pens
        total_hand_tote_contacts += trial_htote_contacts

        hold_drift = summary.get("hold_max_drift_mm")
        lift_rim = summary.get("lift_end_rim_clearance_mm")
        tr_rim = summary.get("transport_min_rim_clearance_mm")
        tr_xy = summary.get("transport_end_xy_error_mm")
        pl_rad = summary.get("place_radial_center_error_mm")
        pl_wall = summary.get("place_min_wall_margin_mm")
        pl_z = summary.get("place_base_height_error_mm")
        tote_disp = summary.get("max_tote_displacement_mm")
        tote_up = summary.get("min_tote_upright_cosine")
        pl_up = summary.get("place_upright_cosine")

        if trial_max_slip is not None:
            worst_slip = (
                trial_max_slip if worst_slip is None else max(worst_slip, trial_max_slip)
            )
        if hold_drift is not None and math.isfinite(float(hold_drift)):
            worst_drift = (
                float(hold_drift)
                if worst_drift is None
                else max(worst_drift, float(hold_drift))
            )
        if lift_rim is not None and math.isfinite(float(lift_rim)):
            min_lift_rim_clr = (
                float(lift_rim)
                if min_lift_rim_clr is None
                else min(min_lift_rim_clr, float(lift_rim))
            )
        if tr_rim is not None and math.isfinite(float(tr_rim)):
            min_transport_rim_clr = (
                float(tr_rim)
                if min_transport_rim_clr is None
                else min(min_transport_rim_clr, float(tr_rim))
            )
        if tr_xy is not None and math.isfinite(float(tr_xy)):
            worst_transport_xy_err = (
                float(tr_xy)
                if worst_transport_xy_err is None
                else max(worst_transport_xy_err, float(tr_xy))
            )
        if pl_rad is not None and math.isfinite(float(pl_rad)):
            worst_place_radial_err = (
                float(pl_rad)
                if worst_place_radial_err is None
                else max(worst_place_radial_err, float(pl_rad))
            )
        if pl_wall is not None and math.isfinite(float(pl_wall)):
            min_place_wall_margin = (
                float(pl_wall)
                if min_place_wall_margin is None
                else min(min_place_wall_margin, float(pl_wall))
            )
        if pl_z is not None and math.isfinite(float(pl_z)):
            worst_place_z_err = (
                float(pl_z)
                if worst_place_z_err is None
                else max(worst_place_z_err, float(pl_z))
            )
        if tote_disp is not None and math.isfinite(float(tote_disp)):
            worst_tote_disp = (
                float(tote_disp)
                if worst_tote_disp is None
                else max(worst_tote_disp, float(tote_disp))
            )
        if tote_up is not None and math.isfinite(float(tote_up)):
            min_tote_upright = (
                float(tote_up)
                if min_tote_upright is None
                else min(min_tote_upright, float(tote_up))
            )
        if pl_up is not None and math.isfinite(float(pl_up)):
            min_place_upright = (
                float(pl_up)
                if min_place_upright is None
                else min(min_place_upright, float(pl_up))
            )
        if trial_min_ret is not None:
            min_retention = (
                trial_min_ret
                if min_retention is None
                else min(min_retention, trial_min_ret)
            )

        trial_reports.append(
            {
                "name": name,
                "perturbations": report["scene"]["perturbations"],
                "completed": bool(report["completed"]),
                "passed": bool(report["passed"]),
                "failure_reason": report["failure_reason"],
                "failure_reasons": list(report["failure_reasons"]),
                "nan_free": bool(report["nan_free"]),
                "sim_time_s": report["sim_time_s"],
                "max_wrist_relative_slip_mm": (
                    _nullable_float(trial_max_slip, 4)
                    if trial_max_slip is not None
                    else None
                ),
                "min_grasp_retention_ratio": (
                    _nullable_float(trial_min_ret, 6)
                    if trial_min_ret is not None
                    else None
                ),
                "hand_table_penetration_substeps": trial_htbl_pens,
                "hand_tote_penetration_substeps": trial_htote_pens,
                "hand_tote_contact_substeps": trial_htote_contacts,
                "reactive_telemetry": report["reactive_telemetry"],
                "summary": summary,
            }
        )

    total_trials = len(trial_reports)
    failed_count = total_trials - passed_count
    gauntlet_passed = bool(
        total_trials > 0
        and passed_count == total_trials
        and all_nan_free
        and not failure_reasons
    )
    return {
        "schema": VIAL_TO_TOTE_GAUNTLET_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "exploratory_note": (
            "Exploratory agent-run MuJoCo dynamic vial-into-tote perturbation gauntlet "
            "under pelvis_weld_stand=True and dynamic_props=True. Fails closed on any "
            "trial failure; does not claim physical grasp qualification, operational "
            "authorization, manufacturing release, or standing/walking."
        ),
        "passed": gauntlet_passed,
        "nan_free": bool(all_nan_free),
        "total_trials": int(total_trials),
        "passed_trials": int(passed_count),
        "failed_trials": int(failed_count),
        "pass_rate": round(float(passed_count) / float(total_trials), 6),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "worst_case": {
            "max_wrist_relative_slip_mm": (
                _nullable_float(worst_slip, 4) if worst_slip is not None else None
            ),
            "max_hold_drift_mm": (
                _nullable_float(worst_drift, 4) if worst_drift is not None else None
            ),
            "min_lift_end_rim_clearance_mm": (
                _nullable_float(min_lift_rim_clr, 4)
                if min_lift_rim_clr is not None
                else None
            ),
            "min_transport_rim_clearance_mm": (
                _nullable_float(min_transport_rim_clr, 4)
                if min_transport_rim_clr is not None
                else None
            ),
            "max_transport_end_xy_error_mm": (
                _nullable_float(worst_transport_xy_err, 4)
                if worst_transport_xy_err is not None
                else None
            ),
            "max_place_radial_center_error_mm": (
                _nullable_float(worst_place_radial_err, 4)
                if worst_place_radial_err is not None
                else None
            ),
            "min_place_wall_margin_mm": (
                _nullable_float(min_place_wall_margin, 4)
                if min_place_wall_margin is not None
                else None
            ),
            "max_place_base_height_error_mm": (
                _nullable_float(worst_place_z_err, 4)
                if worst_place_z_err is not None
                else None
            ),
            "max_tote_displacement_mm": (
                _nullable_float(worst_tote_disp, 4)
                if worst_tote_disp is not None
                else None
            ),
            "min_tote_upright_cosine": (
                _nullable_float(min_tote_upright, 6)
                if min_tote_upright is not None
                else None
            ),
            "min_place_upright_cosine": (
                _nullable_float(min_place_upright, 6)
                if min_place_upright is not None
                else None
            ),
            "min_grasp_retention_ratio": (
                _nullable_float(min_retention, 6) if min_retention is not None else None
            ),
            "total_hand_table_penetration_substeps": int(total_hand_table_pens),
            "total_hand_tote_penetration_substeps": int(total_hand_tote_pens),
            "total_hand_tote_contact_substeps": int(total_hand_tote_contacts),
        },
        "trials": trial_reports,
    }


DEFAULT_MULTI_AXIS_GAUNTLET_TRIALS: tuple[dict[str, Any], ...] = (
    {
        "name": "mass_light_0p95_friction_low_0p90",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 0.95,
        "vial_friction_scale": 0.90,
    },
    {
        "name": "mass_heavy_1p15_friction_low_0p90",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 1.15,
        "vial_friction_scale": 0.90,
    },
    {
        "name": "mass_light_0p95_friction_high_1p05",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 0.95,
        "vial_friction_scale": 1.05,
    },
    {
        "name": "mass_heavy_1p15_friction_high_1p05",
        "vial_xy_offset_m": (0.0, 0.0),
        "vial_mass_scale": 1.15,
        "vial_friction_scale": 1.05,
    },
    {
        "name": "xy_plus_6_0_mass_light_0p95_friction_low_0p90",
        "vial_xy_offset_m": (0.006, 0.0),
        "vial_mass_scale": 0.95,
        "vial_friction_scale": 0.90,
    },
    {
        "name": "xy_plus_8_0_mass_heavy_1p15_friction_low_0p90",
        "vial_xy_offset_m": (0.008, 0.0),
        "vial_mass_scale": 1.15,
        "vial_friction_scale": 0.90,
    },
    {
        "name": "xy_minus_5_4_mass_heavy_1p15_friction_low_0p90",
        "vial_xy_offset_m": (-0.005, -0.004),
        "vial_mass_scale": 1.15,
        "vial_friction_scale": 0.90,
    },
    {
        "name": "xy_minus_4_3_mass_light_0p95_friction_low_0p90",
        "vial_xy_offset_m": (-0.004, 0.003),
        "vial_mass_scale": 0.95,
        "vial_friction_scale": 0.90,
    },
)


def run_workbench_multi_axis_gauntlet(
    trials: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    *,
    task: str = "tabletop",
    **harness_kwargs: Any,
) -> dict[str, Any]:
    """Run opt-in simultaneous XY + mass + friction multi-axis perturbation gauntlet."""
    if task not in ("tabletop", "vial_to_tote"):
        raise ValueError("task must be 'tabletop' or 'vial_to_tote'")
    trial_specs = (
        list(DEFAULT_MULTI_AXIS_GAUNTLET_TRIALS) if trials is None else list(trials)
    )
    if not trial_specs:
        raise ValueError("trials must contain at least one perturbation trial")

    if task == "tabletop":
        base = run_workbench_pick_place_gauntlet(trials=trial_specs, **harness_kwargs)
    else:
        base = run_workbench_vial_to_tote_gauntlet(trials=trial_specs, **harness_kwargs)

    return {
        **base,
        "schema": MULTI_AXIS_GAUNTLET_SCHEMA,
        "task": task,
        "exploratory_note": (
            f"Exploratory agent-run MuJoCo 4.1.0 simultaneous multi-axis (XY + mass + friction) "
            f"{task} perturbation gauntlet under pelvis_weld_stand=True and dynamic_props=True. "
            "Fails closed on any trial failure; zero moving-object pose oracle."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "reach",
            "harness",
            "pick_place",
            "gauntlet",
            "multi_axis_gauntlet",
            "vial_to_tote",
            "vial_to_tote_gauntlet",
            "vial_to_tote_multi_axis_gauntlet",
            "bimanual_tote",
            "bimanual_tote_gauntlet",
            "stand_balance",
            "unwelded_pick_place",
            "unwelded_vial_to_tote",
            "unwelded_bimanual_tote",
            "unwelded_suite",
            "unwelded_gauntlet",
            "unwelded_chained",
            "unwelded_chained_suite",
            "unwelded_bipedal_step",
            "unwelded_bipedal_step_suite",
            "unwelded_locomotion_v2_suite",
            "unwelded_loco_manip",
            "unwelded_loco_manip_suite",
            "unwelded_env_covering_suite",
            "unwelded_modular_assembly",
            "unwelded_modular_assembly_suite",
            "unwelded_sapling_planting",
            "unwelded_sapling_planting_suite",
            "both",
        ),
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
    elif args.mode == "pick_place":
        payload = run_workbench_pick_place_harness()
    elif args.mode == "gauntlet":
        payload = run_workbench_pick_place_gauntlet()
    elif args.mode == "multi_axis_gauntlet":
        payload = run_workbench_multi_axis_gauntlet(task="tabletop")
    elif args.mode == "vial_to_tote":
        payload = run_workbench_vial_to_tote_harness()
    elif args.mode == "vial_to_tote_gauntlet":
        payload = run_workbench_vial_to_tote_gauntlet()
    elif args.mode == "vial_to_tote_multi_axis_gauntlet":
        payload = run_workbench_multi_axis_gauntlet(task="vial_to_tote")
    elif args.mode == "bimanual_tote":
        from tools.anthro import bimanual_tote_qp

        payload = bimanual_tote_qp.run_bimanual_tote_harness()
    elif args.mode == "bimanual_tote_gauntlet":
        from tools.anthro import bimanual_tote_qp

        payload = bimanual_tote_qp.run_bimanual_tote_gauntlet()
    elif args.mode == "stand_balance":
        from tools.anthro import stand_balance_qp

        payload = stand_balance_qp.run_stand_balance_suite()
    elif args.mode == "unwelded_pick_place":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_pick_place_harness()
    elif args.mode == "unwelded_vial_to_tote":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_vial_to_tote_harness()
    elif args.mode == "unwelded_bimanual_tote":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_bimanual_tote_harness()
    elif args.mode == "unwelded_suite":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_manipulation_suite()
    elif args.mode == "unwelded_gauntlet":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_perturbation_gauntlet()
    elif args.mode == "unwelded_chained":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_chained_workflow_harness()
    elif args.mode == "unwelded_chained_suite":
        from tools.anthro import unwelded_manipulation_qp

        payload = unwelded_manipulation_qp.run_unwelded_chained_workflow_suite()
    elif args.mode == "unwelded_bipedal_step":
        from tools.anthro import bipedal_step_qp

        payload = bipedal_step_qp.run_bipedal_step_harness()
    elif args.mode == "unwelded_bipedal_step_suite":
        from tools.anthro import bipedal_step_qp

        payload = bipedal_step_qp.run_bipedal_step_suite()
    elif args.mode == "unwelded_locomotion_v2_suite":
        from tools.anthro import bipedal_step_qp

        payload = bipedal_step_qp.run_locomotion_v2_suite()
    elif args.mode == "unwelded_loco_manip":
        from tools.anthro import loco_manipulation_qp

        payload = loco_manipulation_qp.run_unwelded_loco_manip_harness()
    elif args.mode == "unwelded_loco_manip_suite":
        from tools.anthro import loco_manipulation_qp

        payload = loco_manipulation_qp.run_unwelded_loco_manip_suite()
    elif args.mode == "unwelded_env_covering_suite":
        from tools.anthro import env_covering_suite

        payload = env_covering_suite.run_env_covering_suite()
    elif args.mode == "unwelded_modular_assembly":
        from tools.anthro import modular_plastic_assembly_qp

        payload = modular_plastic_assembly_qp.run_modular_assembly_trial(
            modular_plastic_assembly_qp.default_modular_assembly_suite_trials()[0]
        )
    elif args.mode == "unwelded_modular_assembly_suite":
        from tools.anthro import modular_plastic_assembly_qp

        payload = modular_plastic_assembly_qp.run_modular_assembly_suite()
    elif args.mode == "unwelded_sapling_planting":
        from tools.anthro import sapling_planting_qp

        payload = sapling_planting_qp.run_sapling_planting_trial(
            sapling_planting_qp.default_sapling_planting_suite_trials()[0]
        )
    elif args.mode == "unwelded_sapling_planting_suite":
        from tools.anthro import sapling_planting_qp

        payload = sapling_planting_qp.run_sapling_planting_suite()
    else:
        payload = {
            "reach_benchmark": run_workbench_reach_benchmark(steps=args.steps),
            "manipulation_harness": run_workbench_manipulation_harness(),
        }

    text = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False
    ) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="ascii")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
