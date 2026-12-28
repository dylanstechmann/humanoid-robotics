"""Physics-informed analytical calculations and muscle-torque operators for Anthro-01 ML.

Provides two layers of physics calculations that accelerate RL/DAgger training
and QP teacher calibration without adding inference overhead or mutating
canonical ``OBS_DIM = 1515`` / ``ACTION_DIM = 416`` schemas:

1. **Pure-stdlib analytical mechanics helpers** (zero third-party imports at
   load time):
   - ``compute_pancake_flip_kinematics``: projectile airtime & required spin
     rate for clean 180-deg spatula flips across mass/height variations.
   - ``compute_froude_gravity_cadence``: inverted-pendulum Froude scaling for
     Earth (``1.000 g``), Mars (``0.378 g``), and Moon (``0.165 g``) bipedal
     gait periods and gravity-scaled muscle torque ratios.
   - ``compute_zmp_margin_2d``: analytical 2D Zero-Moment-Point (ZMP) position
     and signed stability margin inside a bilateral support polygon.

2. **MuJoCo 4.1.0 muscle moment-arm torque-consistency operator**
   (``build_muscle_torque_operator``):
   - Extracts the sparse-to-dense ``(416, 122)`` musculotendon moment-arm
     Jacobian ``J_m`` via ``mujoco.mju_sparse2dense(data.actuator_moment, ...)``
     scaled by isometric peak force ``F0`` (``model.actuator_gainprm[:, 2]``).
   - Splits into branch-specific normalized torque operators
     ``T_bal (290, n_bal_dof)`` and ``T_man (126, n_man_dof)`` so
     ``DecoupledGRUSequenceTrainer`` penalizes coherent-sign agonist joint
     torque errors ``||(a_hat - a*) @ T_branch||^2`` directly on GPU with
     zero runtime parameters or inference latency overhead.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

STANDARD_GRAVITY_MPS2 = 9.81
ANTHRO_NU = 416

# Canonical base names (right + left `_l` = 62 actuators) of extrinsic and
# intrinsic hand/finger/thumb muscles whose small isometric F0 (46-259 N vs
# 1052-2151 N shoulder/arm muscles) gets starved by pure F0-weighted MSE.
HAND_FINGER_MUSCLE_BASE_NAMES: frozenset[str] = frozenset(
    {
        "FDS2",
        "FDS3",
        "FDS4",
        "FDS5",
        "FDP2",
        "FDP3",
        "FDP4",
        "FDP5",
        "EDC2",
        "EDC3",
        "EDC4",
        "EDC5",
        "EDM",
        "EIP",
        "EPL",
        "EPB",
        "FPL",
        "APL",
        "OP",
        "RI2",
        "RI3",
        "RI4",
        "RI5",
        "LU_RB2",
        "LU_RB3",
        "LU_RB4",
        "LU_RB5",
        "UI_UB2",
        "UI_UB3",
        "UI_UB4",
        "UI_UB5",
    }
)

# Canonical wrist actuator base names (6 bases = 12 bilateral actuators).
WRIST_MUSCLE_BASE_NAMES: frozenset[str] = frozenset(
    {
        "ECRL",
        "ECRB",
        "ECU",
        "FCR",
        "FCU",
        "PL",
    }
)

# Complete manipulation-hand base set (37 bases = 31 finger/thumb + 6 wrist = 74 actuators).
HAND_MUSCLE_BASE_NAMES: frozenset[str] = HAND_FINGER_MUSCLE_BASE_NAMES | WRIST_MUSCLE_BASE_NAMES


def remap_step_window_weights(
    step_weights: Sequence[Any],
    *,
    source_peak_weight: float,
    target_weight: float,
) -> list[Any]:
    """Linearly remap step weights from [1.0, source_peak_weight] to [1.0, target_weight]."""
    import numpy as np

    denom = max(float(source_peak_weight) - 1.0, 1e-6)
    tgt = float(target_weight)
    return [
        (
            1.0
            + (tgt - 1.0)
            * np.clip((np.asarray(sw, dtype=np.float32) - 1.0) / denom, 0.0, 1.0)
        ).astype(np.float32, copy=False)
        for sw in step_weights
    ]


def apply_hand_muscle_weight_boost(
    model: Any,
    base_weights: Any,
    *,
    hand_weight: float = 3.5,
) -> Any:
    """Boost finger/thumb actuator loss weights to counter F0-weighting starvation.

    When ``hand_weight <= 0.0``, returns a float32 copy of ``base_weights``
    unchanged (100% invariant default). Otherwise raises every actuator whose
    base name (ignoring trailing ``_l`` / ``_r``) belongs to
    :data:`HAND_FINGER_MUSCLE_BASE_NAMES` to ``max(base_weight, hand_weight)``
    while leaving balance-branch (leg/trunk) and shoulder/elbow weights untouched.
    """
    import mujoco
    import numpy as np

    out = np.asarray(base_weights, dtype=np.float32).copy()
    hw = float(hand_weight)
    if hw <= 0.0:
        return out
    nu = min(int(model.nu), int(out.shape[0]))
    for i in range(nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if not name:
            continue
        base = name[:-2] if (name.endswith("_l") or name.endswith("_r")) else name
        if base in HAND_FINGER_MUSCLE_BASE_NAMES:
            if float(out[i]) < hw:
                out[i] = np.float32(hw)
    return out


def compute_pancake_flip_kinematics(
    *,
    drop_height_m: float,
    initial_vz_mps: float = 0.0,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
    target_rot_rad: float = math.pi,
) -> dict[str, float]:
    """Compute exact projectile airtime and required angular velocity for a 180-deg flip."""
    h = max(0.0, float(drop_height_m))
    vz = float(initial_vz_mps)
    g = max(1e-6, float(gravity_mps2))
    disc = max(0.0, vz * vz + 2.0 * g * h)
    t_air = (vz + math.sqrt(disc)) / g
    omega_req = float(target_rot_rad) / max(1e-6, t_air)
    return {
        "drop_height_m": round(h, 5),
        "initial_vz_mps": round(vz, 5),
        "airtime_s": round(t_air, 5),
        "required_omega_radps": round(omega_req, 4),
        "target_rot_rad": round(float(target_rot_rad), 5),
    }


def compute_froude_gravity_cadence(
    *,
    earth_period_s: float = 7.2,
    gravity_g: float = 1.0,
    min_g: float = 0.15,
    max_cadence_scale: float = 2.0,
) -> dict[str, float]:
    """Compute inverted-pendulum Froude cadence scaling for reduced-gravity walking.

    For an inverted pendulum of leg length ``L``, natural frequency scales as
    ``sqrt(g / L)``, so dynamically similar gait period scales as ``1 / sqrt(g)``
    while quasi-static antigravity joint torques scale linearly with ``g``.
    """
    g_eff = max(float(min_g), float(gravity_g))
    cadence_scale = min(float(max_cadence_scale), 1.0 / math.sqrt(min(1.0, g_eff)))
    period_s = float(earth_period_s) * cadence_scale
    torque_scale = min(1.0, g_eff)
    return {
        "gravity_g": round(float(gravity_g), 4),
        "cadence_scale": round(cadence_scale, 4),
        "scaled_period_s": round(period_s, 4),
        "static_torque_scale": round(torque_scale, 4),
    }


def compute_zmp_margin_2d(
    *,
    com_xy: tuple[float, float],
    com_acc_xy: tuple[float, float],
    com_z_m: float,
    support_x_bounds: tuple[float, float],
    support_y_bounds: tuple[float, float],
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Compute analytical 2D Zero-Moment-Point (ZMP) and signed support-box margin."""
    g = max(1e-6, float(gravity_mps2))
    z = max(0.0, float(com_z_m))
    zmp_x = float(com_xy[0]) - (z / g) * float(com_acc_xy[0])
    zmp_y = float(com_xy[1]) - (z / g) * float(com_acc_xy[1])
    xmin, xmax = min(support_x_bounds), max(support_x_bounds)
    ymin, ymax = min(support_y_bounds), max(support_y_bounds)
    mx = min(zmp_x - xmin, xmax - zmp_x)
    my = min(zmp_y - ymin, ymax - zmp_y)
    return {
        "zmp_x_m": round(zmp_x, 5),
        "zmp_y_m": round(zmp_y, 5),
        "margin_x_m": round(mx, 5),
        "margin_y_m": round(my, 5),
        "min_margin_m": round(min(mx, my), 5),
    }


def build_muscle_torque_operator(
    model: Any,
    data_ref: Any | None = None,
    *,
    bal_indices: list[int] | tuple[int, ...] | None = None,
    man_indices: list[int] | tuple[int, ...] | None = None,
    dof_scale_floor_nm: float = 1.0,
) -> dict[str, Any]:
    """Extract normalized active-muscle-to-joint-torque operators from MuJoCo ``MjData``.

    Returns a dictionary containing:
    - ``torque_mat``: ``(416, n_act_dofs)`` column-normalized ``F0 * J_m`` matrix
      in float32 (scaled so each active DOF has unit RMS sensitivity per muscle
      group, preventing large hip torques from drowning out wrist/finger DOFs).
    - ``bal_op``: ``(len(bal_indices), n_bal_dofs)`` balance-branch torque operator.
    - ``man_op``: ``(len(man_indices), n_man_dofs)`` manip-branch torque operator.
    - ``muscle_leverage``: length-``416`` float32 leverage score (mean-normalized).
    - ``active_dof_count``: count of actuated internal DOFs with nonzero moment arm.
    """
    import mujoco
    import numpy as np

    from rl import decoupled_actor as da

    if data_ref is None:
        d = mujoco.MjData(model)
        if int(model.nkey) > 0:
            mujoco.mj_resetDataKeyframe(model, d, 0)
        mujoco.mj_forward(model, d)
    else:
        d = data_ref

    nu = min(ANTHRO_NU, int(model.nu))
    nv = int(model.nv)
    j_full = np.zeros((int(model.nu), nv), dtype=np.float64)
    mujoco.mju_sparse2dense(
        j_full,
        d.actuator_moment,
        d.moment_rownnz,
        d.moment_rowadr,
        d.moment_colind,
    )
    j_m = j_full[:nu, :]
    f0 = np.asarray(model.actuator_gainprm[:nu, 2], dtype=np.float64)
    raw_tau = f0[:, None] * j_m  # (416, nv) in N*m per unit muscle activation

    col_norm = np.linalg.norm(raw_tau, axis=0)
    active_cols = np.where(col_norm > 1e-6)[0]
    if active_cols.size == 0:
        raise RuntimeError("No active muscle moment-arm DOFs found in MuJoCo model")

    tau_act = raw_tau[:, active_cols]
    # Column-normalize by L2 torque capacity (floored at dof_scale_floor_nm) so
    # both high-torque hip/ankle DOFs and delicate wrist/finger DOFs stay balanced.
    denom = np.maximum(np.linalg.norm(tau_act, axis=0), float(dof_scale_floor_nm))
    tau_norm = (tau_act / denom[None, :]).astype(np.float32)

    if bal_indices is None or man_indices is None:
        bal_idx, man_idx = da.load_muscle_branch_partition()
    else:
        bal_idx = [int(i) for i in bal_indices]
        man_idx = [int(i) for i in man_indices]

    def _branch_op(indices: list[int]) -> np.ndarray:
        sub = tau_norm[indices, :]
        keep = np.where(np.linalg.norm(sub, axis=0) > 1e-5)[0]
        if keep.size == 0:
            return np.zeros((len(indices), 1), dtype=np.float32)
        op = sub[:, keep].astype(np.float32, copy=True)
        # Scale so ||err @ op||^2 / n_dofs has O(1) magnitude matching muscle MSE.
        op_rms = float(np.sqrt(np.mean(op * op)))
        if op_rms > 1e-6:
            op = op / np.float32(op_rms * math.sqrt(float(len(indices))))
        return op

    bal_op = _branch_op(bal_idx)
    man_op = _branch_op(man_idx)

    lev = np.linalg.norm(tau_norm, axis=1).astype(np.float64)
    mean_lev = float(np.mean(lev)) if float(np.mean(lev)) > 1e-8 else 1.0
    lev_norm = np.clip(lev / mean_lev, 0.5, 2.5)
    lev_norm = (lev_norm / float(np.mean(lev_norm))).astype(np.float32)

    return {
        "torque_mat": tau_norm,
        "bal_op": bal_op,
        "man_op": man_op,
        "muscle_leverage": lev_norm,
        "active_dof_count": int(active_cols.size),
        "bal_dof_count": int(bal_op.shape[1]),
        "man_dof_count": int(man_op.shape[1]),
    }


def build_manip_torque_synergy_basis(
    model: Any,
    data_ref: Any | None = None,
    *,
    rank: int = 28,
    man_indices: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Compute an orthonormal ``(126, rank)`` arm/hand torque-synergy basis via SVD.

    Extracts the normalized manipulation-branch moment-arm torque operator
    ``man_op (126, n_man_dofs)`` via :func:`build_muscle_torque_operator` and
    returns its top-``rank`` left singular vectors ``u_torque`` so closed-loop
    evolutionary fine-tuning perturbs ``branches["manip"]["head_w"]`` strictly
    along physically coherent shoulder/elbow/wrist/finger joint-torque
    synergies instead of canceling agonist/antagonist co-contraction noise.
    """
    import numpy as np

    ops = build_muscle_torque_operator(model, data_ref=data_ref, man_indices=man_indices)
    man_op = np.asarray(ops["man_op"], dtype=np.float64)
    u_mat, s_vals, _ = np.linalg.svd(man_op, full_matrices=False)
    max_r = int(min(u_mat.shape[1], s_vals.shape[0]))
    r = max(1, min(int(rank), max_r))
    tot_energy = float(np.sum(s_vals * s_vals)) + 1e-12
    kept_energy = float(np.sum(s_vals[:r] * s_vals[:r]))
    return {
        "u_torque": u_mat[:, :r].astype(np.float32, copy=True),
        "singular_values": s_vals[:r].astype(np.float32, copy=True),
        "rank": int(r),
        "man_muscle_count": int(man_op.shape[0]),
        "man_dof_count": int(man_op.shape[1]),
        "explained_variance_ratio": float(kept_energy / tot_energy),
    }


def build_balance_torque_synergy_basis(
    model: Any,
    data_ref: Any | None = None,
    *,
    rank: int = 24,
    bal_indices: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Compute an orthonormal ``(290, rank)`` leg/trunk torque-synergy basis via SVD.

    Extracts the normalized balance-branch moment-arm torque operator
    ``bal_op (290, n_bal_dofs)`` via :func:`build_muscle_torque_operator` and
    returns its top-``rank`` left singular vectors ``u_torque`` so hierarchical
    Stage-2 closed-loop ES perturbs ``branches["balance"]["head_w"]`` strictly
    along physically coherent hip/knee/ankle/lumbar stabilization torque
    synergies instead of canceling agonist/antagonist co-contraction noise.
    """
    import numpy as np

    ops = build_muscle_torque_operator(model, data_ref=data_ref, bal_indices=bal_indices)
    bal_op = np.asarray(ops["bal_op"], dtype=np.float64)
    u_mat, s_vals, _ = np.linalg.svd(bal_op, full_matrices=False)
    max_r = int(min(u_mat.shape[1], s_vals.shape[0]))
    r = max(1, min(int(rank), max_r))
    tot_energy = float(np.sum(s_vals * s_vals)) + 1e-12
    kept_energy = float(np.sum(s_vals[:r] * s_vals[:r]))
    return {
        "u_torque": u_mat[:, :r].astype(np.float32, copy=True),
        "singular_values": s_vals[:r].astype(np.float32, copy=True),
        "rank": int(r),
        "bal_muscle_count": int(bal_op.shape[0]),
        "bal_dof_count": int(bal_op.shape[1]),
        "explained_variance_ratio": float(kept_energy / tot_energy),
    }
