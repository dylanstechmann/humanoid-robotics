# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "mujoco-warp>=4.1.0",
#   "warp-lang>=1.20.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Cross-engine physics parity harness: MuJoCo C (float64) vs MJWarp (float32).

Implements Level 1 (single-state ``mj_forward`` vs ``mjw.forward`` stage-by-stage
isolation with actuation conditioning and CRB mass-matrix rounding bounds) and
Level 2 (batched single-step ``mj_step`` vs ``mjw.step`` with full
``mjSTATE_INTEGRATION`` synchronization and float32-perturbed CPU baseline)
on ``robots/anthro-01/model/anthro01_physics.xml``.

All runs are strictly simulation-only (``simulation_only: true``).
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sequence
import contextlib
import json
from pathlib import Path
import sys
from typing import Any

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src.types import ContactType
import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.export_policy import DEFAULT_PHYSICS_XML_PATH  # noqa: E402
from rl.reference_gait import (  # noqa: E402
    DEFAULT_RIG_MANIFEST_PATH,
    build_standing_qpos,
    load_rig_manifest,
)

MIN_NCONMAX = 64
MIN_NJMAX = 512
FLOAT32_ROUNDING_FACTOR = 8.0
DEFAULT_CONTACT_DIST_TOLERANCE = 1e-5
_PASSIVE_OR_SPECULATIVE_CONTACT = getattr(
    ContactType,
    "PASSIVE",
    getattr(ContactType, "SPECULATIVE", ContactType.CONSTRAINT),
)
EXPORTED_CONTACT_TYPES = int(ContactType.CONSTRAINT | _PASSIVE_OR_SPECULATIVE_CONTACT)
TOUCH_SENSOR_NAMES: tuple[str, ...] = ("r_foot", "r_toes", "l_foot", "l_toes")
REQUIRED_REPORTED_FIELDS: tuple[str, ...] = (
    "xpos",
    "xquat",
    "ten_length",
    "qfrc_passive",
    "qfrc_actuator",
    "qacc",
    "sensordata_touch",
)
ACTUATION_DOWNSTREAM_FIELDS: frozenset[str] = frozenset(
    {"qfrc_smooth", "qacc_smooth", "qfrc_constraint", "qacc"}
)

DEFAULT_FORWARD_TOLERANCES: dict[str, tuple[float, float]] = {
    "xpos": (1e-5, 1e-4),
    "xquat": (1e-5, 1e-4),
    "site_xpos": (1e-5, 1e-4),
    "subtree_com": (1e-5, 1e-4),
    "ten_length": (1e-5, 1e-4),
    "actuator_length": (1e-5, 1e-4),
    "M": (1e-8, 1e-5),
    "actuator_force": (1e-3, 1e-3),
    "qfrc_actuator": (1e-3, 1e-3),
    "qfrc_bias": (1e-3, 1e-3),
    "qfrc_passive": (1e-3, 1e-3),
    "qfrc_smooth": (1e-3, 1e-3),
    "qacc_smooth": (1e-2, 1e-3),
    "qfrc_constraint": (1e-1, 1e-2),
    "qacc": (1e-1, 1e-2),
    "sensordata_touch": (1e-3, 1e-3),
}


def resolve_device(device: str = "auto") -> str:
    """Resolve ``auto|cpu|cuda`` to an available Warp device string."""
    if device == "auto":
        return "cuda" if wp.is_cuda_available() else "cpu"
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if not wp.is_cuda_available():
            raise RuntimeError(
                "CUDA device requested, but no NVIDIA CUDA driver/device is available."
            )
        return "cuda"
    raise ValueError(f"Unsupported device {device!r}; expected auto, cpu, or cuda.")


def capacities(
    mjds: Sequence[mujoco.MjData],
    nconmax: int | None = None,
    njmax: int | None = None,
) -> tuple[int, int]:
    """Compute MJWarp ``(nconmax, njmax)`` sized to at least 2x peak CPU counts."""
    max_ncon = max((int(d.ncon) for d in mjds), default=0)
    max_nefc = max((int(d.nefc) for d in mjds), default=0)
    if nconmax is None:
        nconmax = max(MIN_NCONMAX, 2 * max_ncon)
    if njmax is None:
        njmax = max(MIN_NJMAX, 2 * max_nefc)
    return int(nconmax), int(njmax)


def check_overflow(d: mjw.Data) -> dict[str, Any]:
    """Verify MJWarp contact, constraint, and buffer capacities did not overflow."""
    nacon = int(d.nacon.numpy()[0])
    naconmax = int(d.naconmax)
    if nacon > naconmax:
        raise RuntimeError(
            f"MJWarp contact overflow ({nacon} > naconmax {naconmax}); increase nconmax."
        )
    max_nefc = int(d.nefc.numpy().max()) if d.nefc.size > 0 else 0
    njmax = int(d.njmax)
    if max_nefc > njmax:
        raise RuntimeError(
            f"MJWarp constraint overflow ({max_nefc} > njmax {njmax}); increase njmax."
        )

    iter_mask = int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
    raw_overflow = int(np.bitwise_or.reduce(d.overflow.numpy())) if d.overflow.size > 0 else 0
    buf_overflow = raw_overflow & (~iter_mask)
    if buf_overflow:
        raise RuntimeError(f"MJWarp buffer overflow: {mjw.OverflowType(buf_overflow)!r}")

    return {
        "nacon": nacon,
        "naconmax": naconmax,
        "max_nefc": max_nefc,
        "njmax": njmax,
        "overflow_bits": raw_overflow,
        "iteration_cap_hit": bool(raw_overflow & iter_mask),
    }


def copy_data(mjm: mujoco.MjModel, src: mujoco.MjData) -> mujoco.MjData:
    """Return an independent copy of ``src``."""
    dst = mujoco.MjData(mjm)
    mujoco.mj_copyData(dst, mjm, src)
    return dst


def set_states(
    mjm: mujoco.MjModel,
    m: mjw.Model,
    d: mjw.Data,
    states: Sequence[mujoco.MjData],
    *,
    device: str | None = None,
) -> None:
    """Copy full ``mjSTATE_INTEGRATION`` state from each CPU ``MjData`` to MJWarp."""
    if len(states) != d.nworld:
        raise ValueError(f"Got {len(states)} states for {d.nworld} worlds.")
    sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    size = int(mujoco.mj_stateSize(mjm, sig))
    mj_states = np.empty((len(states), size), dtype=np.float64)
    for idx, state in enumerate(states):
        mujoco.mj_getState(mjm, state, mj_states[idx], sig)
    mjw.set_state(m, d, wp.array(mj_states, dtype=float, device=device), sig)


def put_batched(
    mjm: mujoco.MjModel,
    mjds: Sequence[mujoco.MjData],
    nconmax: int | None = None,
    njmax: int | None = None,
    *,
    device: str = "cpu",
) -> tuple[mjw.Model, mjw.Data]:
    """Allocate MJWarp model/data on ``device`` and sync full integration states."""
    if not mjds:
        raise ValueError("mjds must be non-empty.")
    resolved_nconmax, resolved_njmax = capacities(mjds, nconmax, njmax)
    with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d = mjw.put_data(
            mjm,
            mjds[0],
            nworld=len(mjds),
            nconmax=resolved_nconmax,
            njmax=resolved_njmax,
        )
        set_states(mjm, m, d, mjds, device=device)
    return m, d


def actuator_rounding_atol(
    mjm: mujoco.MjModel, mjd: mujoco.MjData
) -> dict[str, np.ndarray]:
    """Return componentwise float32 rounding bounds for actuator forces."""
    if not mjm.nu or (mjm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ACTUATION):
        return {}
    eps = float(np.finfo(np.float32).eps)
    length, velocity = mjd.actuator_length, mjd.actuator_velocity
    gain, bias = mjm.actuator_gainprm, mjm.actuator_biasprm
    gaintype, biastype = mjm.actuator_gaintype, mjm.actuator_biastype

    ctrl = mjd.ctrl.copy()
    if not (mjm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL):
        limited = mjm.actuator_ctrllimited.astype(bool)
        ctrl[limited] = np.clip(
            ctrl[limited],
            mjm.actuator_ctrlrange[limited, 0],
            mjm.actuator_ctrlrange[limited, 1],
        )
    act_input = np.abs(ctrl)
    stateful = mjm.actuator_actnum > 0
    if np.any(stateful):
        act_ind = mjm.actuator_actadr[stateful] + mjm.actuator_actnum[stateful] - 1
        act = mjd.act[act_ind].copy()
        act_lim = mjm.actuator_actlimited[stateful].astype(bool)
        act[act_lim] = np.clip(
            act[act_lim],
            mjm.actuator_actrange[stateful][act_lim, 0],
            mjm.actuator_actrange[stateful][act_lim, 1],
        )
        act_input[stateful] = np.abs(act)

    gain_terms = np.abs(gain[:, 0]) + np.where(
        gaintype == mujoco.mjtGain.mjGAIN_AFFINE,
        np.abs(gain[:, 1] * length) + np.abs(gain[:, 2] * velocity),
        0.0,
    )
    bias_terms = np.where(
        biastype == mujoco.mjtBias.mjBIAS_AFFINE,
        np.abs(bias[:, 0]) + np.abs(bias[:, 1] * length) + np.abs(bias[:, 2] * velocity),
        0.0,
    )
    affine = np.isin(
        gaintype,
        [int(mujoco.mjtGain.mjGAIN_FIXED), int(mujoco.mjtGain.mjGAIN_AFFINE)],
    ) & np.isin(
        biastype,
        [int(mujoco.mjtBias.mjBIAS_NONE), int(mujoco.mjtBias.mjBIAS_AFFINE)],
    )
    force_atol = np.where(
        affine,
        FLOAT32_ROUNDING_FACTOR * eps * (gain_terms * act_input + bias_terms),
        0.0,
    )

    moment = np.zeros((mjm.nu, mjm.nv), dtype=np.float64)
    mujoco.mju_sparse2dense(
        moment,
        mjd.actuator_moment,
        mjd.moment_rownnz,
        mjd.moment_rowadr,
        mjd.moment_colind,
    )
    return {
        "actuator_force": force_atol,
        "qfrc_actuator": np.abs(moment).T @ force_atol,
    }


def mass_matrix_scale(mjm: mujoco.MjModel, mjd: mujoco.MjData) -> np.ndarray:
    """Magnitude of composite rigid-body inertia terms summed into ``M``."""
    cinert = np.abs(mjd.cinert)
    inertia = np.zeros((mjm.nbody, 6, 6), dtype=np.float64)
    for k, (r, c) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        inertia[:, r, c] = inertia[:, c, r] = cinert[:, k]
    mc = cinert[:, 6:9]
    skew = np.zeros((mjm.nbody, 3, 3), dtype=np.float64)
    skew[:, 0, 1] = skew[:, 1, 0] = mc[:, 2]
    skew[:, 0, 2] = skew[:, 2, 0] = mc[:, 1]
    skew[:, 1, 2] = skew[:, 2, 1] = mc[:, 0]
    inertia[:, :3, 3:] = skew
    inertia[:, 3:, :3] = skew
    inertia[:, 3:, 3:] = cinert[:, 9, None, None] * np.eye(3)

    for b in range(mjm.nbody - 1, 0, -1):
        inertia[mjm.body_parentid[b]] += inertia[b]

    cdof = np.abs(mjd.cdof)
    scale = np.zeros((mjm.nv, mjm.nv), dtype=np.float64)
    for i in range(mjm.nv):
        crb_cdof = inertia[mjm.dof_bodyid[i]] @ cdof[i]
        j = i
        while j >= 0:
            scale[i, j] = scale[j, i] = cdof[j] @ crb_cdof
            j = int(mjm.dof_parentid[j])
    scale[np.diag_indices(mjm.nv)] += mjm.dof_armature
    return scale


def mass_rounding_atol(
    mjm: mujoco.MjModel, mjd: mujoco.MjData
) -> dict[str, np.ndarray]:
    """Componentwise float32 forward-error bounds for ``M``, ``qacc_smooth``, ``qacc``."""
    if not mjm.nv:
        return {}
    eps = float(np.finfo(np.float32).eps)
    mass = np.zeros((mjm.nv, mjm.nv), dtype=np.float64)
    mujoco.mj_fullM(mjm, mjd, mass)
    scale = mass_matrix_scale(mjm, mjd)
    abs_inv = np.abs(np.linalg.inv(mass))

    def bound(x: np.ndarray, f: np.ndarray) -> np.ndarray:
        return FLOAT32_ROUNDING_FACTOR * eps * (abs_inv @ (scale @ np.abs(x) + f))

    rows = np.repeat(np.arange(mjm.nv), mjm.M_rownnz)
    return {
        "M": FLOAT32_ROUNDING_FACTOR * eps * scale[rows, mjm.M_colind],
        "qacc_smooth": bound(mjd.qacc_smooth, np.abs(mjd.qfrc_smooth)),
        "qacc": bound(
            mjd.qacc, np.abs(mjd.qfrc_smooth) + np.abs(mjd.qfrc_constraint)
        ),
    }


def actuation_conditioned(
    mjm: mujoco.MjModel, mjd: mujoco.MjData, warp_qfrc_actuator: np.ndarray
) -> mujoco.MjData:
    """Re-run CPU ``mj_forward`` using MJWarp's ``qfrc_actuator``."""
    conditioned = copy_data(mjm, mjd)
    conditioned.qfrc_applied += (
        np.asarray(warp_qfrc_actuator, dtype=np.float64) - mjd.qfrc_actuator
    )
    mujoco.mj_forward(mjm, conditioned)
    return conditioned


def _contact_counts(
    geoms: np.ndarray,
    dists: np.ndarray,
    includemargins: np.ndarray,
    dist_tolerance: float,
) -> collections.Counter[tuple[int, int]]:
    counts: collections.Counter[tuple[int, int]] = collections.Counter()
    for geom, dist, margin in zip(geoms, dists, includemargins, strict=True):
        if abs(float(dist) - float(margin)) <= dist_tolerance:
            continue
        counts[(int(min(geom)), int(max(geom)))] += 1
    return counts


def contact_mismatches(
    mjd: mujoco.MjData,
    d: mjw.Data,
    world: int = 0,
    dist_tolerance: float = DEFAULT_CONTACT_DIST_TOLERANCE,
) -> dict[tuple[int, int], tuple[int, int]]:
    """Order-insensitive contact count differences excluding grazing thresholds."""
    mj_c = mjd.contact
    mj_counts = _contact_counts(
        mj_c.geom, mj_c.dist, mj_c.includemargin, dist_tolerance
    )

    nacon = min(int(d.nacon.numpy()[0]), int(d.naconmax))
    exported = (d.contact.type.numpy()[:nacon] & EXPORTED_CONTACT_TYPES) != 0
    worldid = d.contact.worldid.numpy()[:nacon][exported]
    mask = worldid == world
    warp_counts = _contact_counts(
        d.contact.geom.numpy()[:nacon][exported][mask],
        d.contact.dist.numpy()[:nacon][exported][mask],
        d.contact.includemargin.numpy()[:nacon][exported][mask],
        dist_tolerance,
    )
    return {
        pair: (mj_counts[pair], warp_counts[pair])
        for pair in sorted(mj_counts.keys() | warp_counts.keys())
        if mj_counts[pair] != warp_counts[pair]
    }


def round_state_float32(mjm: mujoco.MjModel, d: mujoco.MjData) -> None:
    """Round full integration state in place through float32."""
    sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.empty(int(mujoco.mj_stateSize(mjm, sig)), dtype=np.float64)
    mujoco.mj_getState(mjm, d, state, sig)
    mujoco.mj_setState(mjm, d, state.astype(np.float32), sig)


def contacts_ambiguous(
    mjm: mujoco.MjModel,
    state: mujoco.MjData,
    dist_tolerance: float = DEFAULT_CONTACT_DIST_TOLERANCE,
    num_perturbations: int = 2,
    seed: int = 0,
) -> bool:
    """Return True if contact counts at ``state`` are sensitive to float32 / CCD tol."""

    def counts_at(
        qpos_delta: np.ndarray | None = None,
    ) -> tuple[bool, collections.Counter[tuple[int, int]]]:
        d = copy_data(mjm, state)
        if qpos_delta is not None:
            round_state_float32(mjm, d)
            mujoco.mj_integratePos(mjm, d.qpos, qpos_delta, 1.0)
        mujoco.mj_fwdPosition(mjm, d)
        c = d.contact
        near = bool(np.any(np.abs(c.dist - c.includemargin) <= dist_tolerance))
        return near, _contact_counts(
            c.geom, c.dist, c.includemargin, dist_tolerance
        )

    near, base_counts = counts_at()
    if near:
        return True
    rng = np.random.default_rng(seed)
    tol = float(mjm.opt.ccd_tolerance)
    deltas = [np.zeros(mjm.nv, dtype=np.float64)] + [
        rng.uniform(-tol, tol, mjm.nv) for _ in range(num_perturbations)
    ]
    if any(counts_at(dq)[1] != base_counts for dq in deltas):
        return True
    try:
        for factor in (10.0, 0.1):
            mjm.opt.ccd_tolerance = tol * factor
            if counts_at()[1] != base_counts:
                return True
        return False
    finally:
        mjm.opt.ccd_tolerance = tol


def float32_perturbation(
    mjm: mujoco.MjModel, d: mujoco.MjData, rng: np.random.Generator
) -> np.ndarray:
    """Sample a generalized force perturbation matching float32 rounding scale."""
    atol = actuator_rounding_atol(mjm, d) | mass_rounding_atol(mjm, d)
    if "qacc" not in atol:
        return np.zeros(mjm.nv, dtype=np.float64)
    mass = np.zeros((mjm.nv, mjm.nv), dtype=np.float64)
    mujoco.mj_fullM(mjm, d, mass)
    dqfrc = mass @ (atol["qacc"] * rng.uniform(-1.0, 1.0, mjm.nv))
    if "qfrc_actuator" in atol:
        dqfrc += atol["qfrc_actuator"] * rng.uniform(-1.0, 1.0, mjm.nv)
    return dqfrc / FLOAT32_ROUNDING_FACTOR


def _touch_sensor_indices(mjm: mujoco.MjModel) -> list[int]:
    return [int(mjm.sensor(name).adr[0]) for name in TOUCH_SENSOR_NAMES]


def _apply_ctrl(mjd: mujoco.MjData, ctrl: float | np.ndarray | None) -> None:
    if ctrl is None:
        return
    if np.ndim(ctrl) == 0:
        mjd.ctrl[:] = float(ctrl)
    else:
        mjd.ctrl[:] = np.asarray(ctrl, dtype=np.float64)


def run_level1_forward_parity(
    states: Sequence[mujoco.MjData],
    ctrl: float | np.ndarray | None = 0.05,
    *,
    model: mujoco.MjModel | None = None,
    device: str = "auto",
    tolerances: dict[str, tuple[float, float]] = DEFAULT_FORWARD_TOLERANCES,
    physics_xml_path: Path | str = DEFAULT_PHYSICS_XML_PATH,
) -> dict[str, Any]:
    """Run Level 1 ``mj_forward`` vs ``mjw.forward`` parity across ``states``."""
    if not states:
        raise ValueError("states must contain at least one MjData.")

    resolved_device = resolve_device(device)
    mjm = (
        model
        if model is not None
        else mujoco.MjModel.from_xml_path(str(physics_xml_path))
    )
    touch_indices = _touch_sensor_indices(mjm)

    mjds = [copy_data(mjm, s) for s in states]
    for mjd in mjds:
        _apply_ctrl(mjd, ctrl)
        mujoco.mj_forward(mjm, mjd)

    nconmax, njmax = capacities(mjds)
    m, d = put_batched(mjm, mjds, nconmax=nconmax, njmax=njmax, device=resolved_device)
    with wp.ScopedDevice(resolved_device):
        mjw.forward(m, d)
    overflow_info = check_overflow(d)

    raw_field_names = (set(tolerances) - {"sensordata_touch"}) | {"qfrc_actuator"}
    warp_fields: dict[str, np.ndarray] = {
        k: getattr(d, k).numpy() for k in raw_field_names
    }
    if "sensordata_touch" in tolerances:
        warp_fields["sensordata_touch"] = d.sensordata.numpy()[:, touch_indices]

    worst: dict[str, dict[str, Any]] = {
        name: {
            "max_norm_err": 0.0,
            "max_abs_err": 0.0,
            "atol": float(atol),
            "rtol": float(rtol),
            "within_tolerance": True,
            "non_finite": False,
            "worst_state": 0,
            "worst_index": [],
            "max_abs_index": [],
            "mujoco_val": 0.0,
            "warp_val": 0.0,
        }
        for name, (atol, rtol) in tolerances.items()
    }

    for i, mjd in enumerate(mjds):
        mjd_cond = actuation_conditioned(mjm, mjd, warp_fields["qfrc_actuator"][i])
        extra = actuator_rounding_atol(mjm, mjd) | mass_rounding_atol(mjm, mjd_cond)
        for name, (atol, rtol) in tolerances.items():
            ref_data = mjd_cond if name in ACTUATION_DOWNSTREAM_FIELDS else mjd
            if name == "sensordata_touch":
                ref = np.asarray(ref_data.sensordata[touch_indices], dtype=np.float64)
            else:
                ref = np.asarray(getattr(ref_data, name), dtype=np.float64)
            if ref.size == 0:
                continue
            act = np.asarray(warp_fields[name][i], dtype=np.float64).reshape(ref.shape)
            if name == "xquat":
                sign = np.where(np.sum(ref * act, axis=-1, keepdims=True) < 0, -1.0, 1.0)
                act = act * sign

            abs_err = np.abs(ref - act)
            norm = abs_err / (atol + rtol * np.abs(ref) + extra.get(name, 0.0))

            finite_mask = (
                np.isfinite(ref)
                & np.isfinite(act)
                & np.isfinite(abs_err)
                & np.isfinite(norm)
            )
            if not bool(np.all(finite_mask)):
                bad_idx = np.unravel_index(int(np.argmax(~finite_mask)), ref.shape)
                worst[name]["non_finite"] = True
                worst[name]["within_tolerance"] = False
                worst[name]["worst_state"] = int(i)
                worst[name]["worst_index"] = [int(j) for j in bad_idx]
                if not worst[name]["max_abs_index"]:
                    worst[name]["max_abs_index"] = [int(j) for j in bad_idx]
                worst[name]["mujoco_val"] = (
                    float(ref[bad_idx]) if np.isfinite(ref[bad_idx]) else None
                )
                worst[name]["warp_val"] = (
                    float(act[bad_idx]) if np.isfinite(act[bad_idx]) else None
                )
                continue

            max_abs_idx = np.unravel_index(int(np.argmax(abs_err)), ref.shape)
            max_norm_idx = np.unravel_index(int(np.argmax(norm)), ref.shape)
            max_abs_val = float(abs_err[max_abs_idx])
            max_norm_val = float(norm[max_norm_idx])

            if max_abs_val > worst[name]["max_abs_err"]:
                worst[name]["max_abs_err"] = max_abs_val
                worst[name]["max_abs_index"] = [int(j) for j in max_abs_idx]
            if max_norm_val > worst[name]["max_norm_err"]:
                worst[name]["max_norm_err"] = max_norm_val
                if not worst[name]["non_finite"]:
                    worst[name]["within_tolerance"] = bool(max_norm_val <= 1.0)
                worst[name]["worst_state"] = int(i)
                worst[name]["worst_index"] = [int(j) for j in max_norm_idx]
                worst[name]["mujoco_val"] = float(ref[max_norm_idx])
                worst[name]["warp_val"] = float(act[max_norm_idx])

    mismatches_out: dict[str, dict[str, list[int]]] = {}
    for i, mjd in enumerate(mjds):
        mm = contact_mismatches(mjd, d, world=i)
        if mm:
            mismatches_out[str(i)] = {
                f"{g1},{g2}": [int(c_mj), int(c_wp)]
                for (g1, g2), (c_mj, c_wp) in mm.items()
            }

    unsupported_or_divergent: list[str] = []
    qacc_smooth_ok = bool(worst.get("qacc_smooth", {}).get("within_tolerance", False))
    qacc_ok = bool(worst.get("qacc", {}).get("within_tolerance", False))
    for name, info in worst.items():
        if info["non_finite"]:
            unsupported_or_divergent.append(
                f"{name} produced non-finite values (NaN/Inf) at state "
                f"{info['worst_state']} index {info['worst_index']}."
            )
        elif not info["within_tolerance"]:
            if name == "M":
                unsupported_or_divergent.append(
                    "M sparse mass matrix entry exceeded strict atol=1e-8 "
                    f"(state={info['worst_state']}, index={info['worst_index']}, "
                    f"max_abs={info['max_abs_err']:.3e}, max_norm={info['max_norm_err']:.2f}, "
                    f"cpu={info['mujoco_val']:.3e}, warp={info['warp_val']:.3e}); "
                    "float32 cdof/cinert rounding is unmasked when M entries are near zero "
                    f"(qacc_smooth_within_tolerance={qacc_smooth_ok}, "
                    f"qacc_within_tolerance={qacc_ok})."
                )
            else:
                unsupported_or_divergent.append(
                    f"{name} exceeded normalized bound: max_norm={info['max_norm_err']:.3f}, "
                    f"max_abs={info['max_abs_err']:.3e}"
                )
    if mismatches_out:
        unsupported_or_divergent.append(
            f"Non-grazing contact count mismatch on worlds: {sorted(mismatches_out.keys())}"
        )

    all_within = all(bool(v["within_tolerance"]) for v in worst.values()) and not mismatches_out
    required_within = (
        all(bool(worst[name]["within_tolerance"]) for name in REQUIRED_REPORTED_FIELDS)
        and not mismatches_out
    )

    return {
        "schema": "humanoid-robotics/anthro-mjwarp-level1/1",
        "device": resolved_device,
        "n_states": len(mjds),
        "model_summary": {
            "nq": int(mjm.nq),
            "nv": int(mjm.nv),
            "nu": int(mjm.nu),
            "ntendon": int(mjm.ntendon),
            "neq": int(mjm.neq),
            "nbody": int(mjm.nbody),
        },
        "capacities": {"nconmax": nconmax, "njmax": njmax},
        "overflow": overflow_info,
        "fields": worst,
        "contact_mismatches": mismatches_out,
        "all_fields_within_tolerance": all_within,
        "required_fields_within_tolerance": required_within,
        "unsupported_or_divergent_terms": unsupported_or_divergent,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }


def run_level2_step_parity(
    states: Sequence[mujoco.MjData],
    ctrls: np.ndarray | Sequence[float] | Sequence[np.ndarray],
    *,
    model: mujoco.MjModel | None = None,
    device: str = "auto",
    seed: int = 42,
    physics_xml_path: Path | str = DEFAULT_PHYSICS_XML_PATH,
) -> dict[str, Any]:
    """Run Level 2 batched 1-step ``mj_step`` vs ``mjw.step`` parity check.

    If ``len(states) == 1`` and ``len(ctrls) > 1``, rolls out the CPU reference
    trajectory from ``states[0]`` across ``ctrls`` and evaluates all ``T``
    single-step transitions in parallel on MJWarp. If ``len(states) == len(ctrls)``,
    evaluates each ``(states[t], ctrls[t])`` single-step transition in parallel.
    """
    if not states:
        raise ValueError("states must contain at least one MjData.")

    resolved_device = resolve_device(device)
    mjm = (
        model
        if model is not None
        else mujoco.MjModel.from_xml_path(str(physics_xml_path))
    )

    ctrl_arr = np.asarray(ctrls, dtype=np.float64)
    if ctrl_arr.ndim == 1:
        if len(states) == 1 and ctrl_arr.shape[0] != mjm.nu:
            ctrl_arr = np.repeat(ctrl_arr[:, None], mjm.nu, axis=1)
        elif ctrl_arr.shape[0] == mjm.nu:
            ctrl_arr = ctrl_arr[None, :]
        else:
            ctrl_arr = np.repeat(ctrl_arr[:, None], mjm.nu, axis=1)
    if ctrl_arr.ndim != 2 or ctrl_arr.shape[1] != mjm.nu:
        raise ValueError(
            f"Expected ctrls shape (T, {mjm.nu}), got {ctrl_arr.shape}."
        )

    nstep = int(ctrl_arr.shape[0])
    if len(states) not in (1, nstep):
        raise ValueError(
            f"states length ({len(states)}) must be 1 or match ctrls length ({nstep})."
        )

    rng = np.random.default_rng(seed)
    pre_states: list[mujoco.MjData] = []
    post_states: list[mujoco.MjData] = []
    qvel_baseline = np.zeros(nstep, dtype=np.float64)
    ambiguous = np.zeros(nstep, dtype=bool)
    mjd_f32 = mujoco.MjData(mjm)

    rolling = copy_data(mjm, states[0]) if len(states) == 1 else None
    for idx in range(nstep):
        mjd = rolling if rolling is not None else copy_data(mjm, states[idx])
        mjd.ctrl[:] = ctrl_arr[idx]
        mujoco.mj_forward(mjm, mjd)
        ambiguous[idx] = contacts_ambiguous(mjm, mjd, seed=seed + idx)
        pre_states.append(copy_data(mjm, mjd))

        mujoco.mj_copyData(mjd_f32, mjm, mjd)
        round_state_float32(mjm, mjd_f32)
        mujoco.mj_forward(mjm, mjd_f32)
        mjd_f32.qfrc_applied[:] += float32_perturbation(mjm, mjd_f32, rng)
        mujoco.mj_step(mjm, mjd_f32)

        mujoco.mj_step(mjm, mjd)
        post_states.append(copy_data(mjm, mjd))
        qvel_baseline[idx] = float(
            np.max(np.abs(mjd.qvel - mjd_f32.qvel), initial=0.0)
        )

    nconmax, njmax = capacities([*pre_states, *post_states])
    m, d = put_batched(
        mjm, pre_states, nconmax=nconmax, njmax=njmax, device=resolved_device
    )
    with wp.ScopedDevice(resolved_device):
        mjw.step(m, d)
    overflow_info = check_overflow(d)

    qpos_mj = np.stack([s.qpos for s in post_states])
    qvel_mj = np.stack([s.qvel for s in post_states])
    qacc_mj = np.stack([s.qacc for s in post_states])

    qpos_wp = d.qpos.numpy()
    qvel_wp = d.qvel.numpy()
    qacc_wp = d.qacc.numpy()

    qpos_diff = np.abs(qpos_mj - qpos_wp)
    qvel_diff = np.abs(qvel_mj - qvel_wp)
    qacc_diff = np.abs(qacc_mj - qacc_wp)

    qpos_norm_arr = qpos_diff / (1e-5 + 1e-4 * np.abs(qpos_mj))
    qvel_norm_arr = qvel_diff / (1e-3 + 1e-3 * np.abs(qvel_mj))

    def _safe_step_metric(arr: np.ndarray) -> tuple[float | None, bool]:
        if not bool(np.all(np.isfinite(arr))):
            return None, False
        return float(np.max(arr)), True

    per_step: list[dict[str, Any]] = []
    any_non_finite = False
    all_steps_ok = True
    max_qpos_abs = 0.0
    max_qvel_abs = 0.0
    max_qacc_abs = 0.0
    max_qpos_norm = 0.0
    max_qvel_norm = 0.0
    max_qacc_norm = 0.0

    for idx, pre_s in enumerate(pre_states):
        extra = mass_rounding_atol(mjm, pre_s)
        denom = 1e-1 + 1e-2 * np.abs(qacc_mj[idx]) + extra.get("qacc", 0.0)
        qacc_norm_row = qacc_diff[idx] / denom

        qp_abs, qp_abs_fin = _safe_step_metric(qpos_diff[idx])
        qv_abs, qv_abs_fin = _safe_step_metric(qvel_diff[idx])
        qa_abs, qa_abs_fin = _safe_step_metric(qacc_diff[idx])
        qp_norm, qp_norm_fin = _safe_step_metric(qpos_norm_arr[idx])
        qv_norm, qv_norm_fin = _safe_step_metric(qvel_norm_arr[idx])
        qa_norm, qa_norm_fin = _safe_step_metric(qacc_norm_row)
        base_f32 = (
            float(qvel_baseline[idx]) if np.isfinite(qvel_baseline[idx]) else None
        )

        step_finite = bool(
            qp_abs_fin
            and qv_abs_fin
            and qa_abs_fin
            and qp_norm_fin
            and qv_norm_fin
            and qa_norm_fin
            and np.all(np.isfinite(qpos_wp[idx]))
            and np.all(np.isfinite(qvel_wp[idx]))
            and np.all(np.isfinite(qacc_wp[idx]))
        )
        if not step_finite:
            any_non_finite = True
            all_steps_ok = False
        else:
            assert qp_abs is not None and qv_abs is not None and qa_abs is not None
            assert qp_norm is not None and qv_norm is not None and qa_norm is not None
            max_qpos_abs = max(max_qpos_abs, qp_abs)
            max_qvel_abs = max(max_qvel_abs, qv_abs)
            max_qacc_abs = max(max_qacc_abs, qa_abs)
            max_qpos_norm = max(max_qpos_norm, qp_norm)
            max_qvel_norm = max(max_qvel_norm, qv_norm)
            max_qacc_norm = max(max_qacc_norm, qa_norm)
            if not (qp_norm <= 1.0 and qv_norm <= 1.0 and qa_norm <= 1.0):
                all_steps_ok = False

        per_step.append(
            {
                "step": int(idx),
                "non_finite": not step_finite,
                "qpos_max_abs": qp_abs,
                "qvel_max_abs": qv_abs,
                "qacc_max_abs": qa_abs,
                "qpos_max_norm": qp_norm,
                "qvel_max_norm": qv_norm,
                "qacc_max_norm": qa_norm,
                "qvel_baseline_f32": base_f32,
                "ambiguous_contacts": bool(ambiguous[idx]),
            }
        )

    finite_baselines = qvel_baseline[np.isfinite(qvel_baseline)]
    max_qvel_baseline = float(np.max(finite_baselines)) if finite_baselines.size else 0.0

    return {
        "schema": "humanoid-robotics/anthro-mjwarp-level2/1",
        "device": resolved_device,
        "n_steps": nstep,
        "capacities": {"nconmax": nconmax, "njmax": njmax},
        "overflow": overflow_info,
        "per_step": per_step,
        "summary": {
            "non_finite": any_non_finite,
            "max_qpos_abs": float(max_qpos_abs),
            "max_qvel_abs": float(max_qvel_abs),
            "max_qacc_abs": float(max_qacc_abs),
            "max_qpos_norm": float(max_qpos_norm),
            "max_qvel_norm": float(max_qvel_norm),
            "max_qacc_norm": float(max_qacc_norm),
            "max_qvel_baseline_f32": max_qvel_baseline,
            "ambiguous_steps": int(np.sum(ambiguous)),
            "all_steps_within_tolerance": bool(all_steps_ok and not any_non_finite),
        },
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }


def _build_initial_standing_states(
    mjm: mujoco.MjModel,
    *,
    steps: int,
    ctrl: float,
    rig_manifest_path: Path | str = DEFAULT_RIG_MANIFEST_PATH,
) -> tuple[list[mujoco.MjData], np.ndarray]:
    rig = load_rig_manifest(rig_manifest_path)
    q0 = np.asarray(build_standing_qpos(rig), dtype=np.float64)
    mjd = mujoco.MjData(mjm)
    mjd.qpos[:] = q0
    mjd.qvel[:] = 0.0
    mjd.act[:] = float(ctrl)
    mjd.ctrl[:] = float(ctrl)
    mujoco.mj_forward(mjm, mjd)

    states: list[mujoco.MjData] = []
    for _ in range(steps):
        states.append(copy_data(mjm, mjd))
        mjd.ctrl[:] = float(ctrl)
        mujoco.mj_step(mjm, mjd)
    ctrls = np.full((steps, mjm.nu), float(ctrl), dtype=np.float64)
    return states, ctrls


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run MuJoCo CPU (float64) vs MJWarp (float32) Level 1 & Level 2 "
            "physics parity checks on Anthro-01."
        )
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Warp execution device (default: auto).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Number of trajectory states/steps to evaluate (default: 10).",
    )
    parser.add_argument(
        "--ctrl",
        type=float,
        default=0.05,
        help="Constant tonic muscle control input in [0, 1] (default: 0.05).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--physics-xml",
        type=Path,
        default=DEFAULT_PHYSICS_XML_PATH,
        help="Path to anthro01_physics.xml.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure-ASCII JSON parity report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")

    wp.config.quiet = bool(args.json)
    stdout_ctx = (
        contextlib.redirect_stdout(sys.stderr)
        if args.json
        else contextlib.nullcontext()
    )
    with stdout_ctx:
        resolved_device = resolve_device(args.device)
        mjm = mujoco.MjModel.from_xml_path(str(args.physics_xml))
        states, ctrls = _build_initial_standing_states(
            mjm, steps=args.steps, ctrl=args.ctrl
        )

        level1 = run_level1_forward_parity(
            states, ctrl=args.ctrl, model=mjm, device=resolved_device
        )
        level2 = run_level2_step_parity(
            [states[0]], ctrls, model=mjm, device=resolved_device, seed=args.seed
        )
        cuda_available = bool(wp.is_cuda_available())

    report = {
        "schema": "humanoid-robotics/anthro-mjwarp-parity/1",
        "device": resolved_device,
        "cuda_available": cuda_available,
        "steps": int(args.steps),
        "ctrl": float(args.ctrl),
        "level1_forward": level1,
        "level2_step": level2,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }

    if args.json:
        print(
            json.dumps(
                report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False
            )
        )
    else:
        print(
            f"MJWarp Parity (device={resolved_device}, cuda_available={report['cuda_available']}, "
            f"steps={args.steps}, nconmax={level1['capacities']['nconmax']}, "
            f"njmax={level1['capacities']['njmax']}):"
        )
        for name in REQUIRED_REPORTED_FIELDS + ("M", "qacc_smooth"):
            info = level1["fields"][name]
            print(
                f"  L1 {name:16s}: max_norm={info['max_norm_err']:7.4f} "
                f"max_abs={info['max_abs_err']:.3e} ok={info['within_tolerance']}"
            )
        s2 = level2["summary"]
        print(
            f"  L2 step summary     : max_qpos_abs={s2['max_qpos_abs']:.3e} "
            f"max_qvel_abs={s2['max_qvel_abs']:.3e} max_qacc_abs={s2['max_qacc_abs']:.3e} "
            f"max_qacc_norm={s2['max_qacc_norm']:.4f} ok={s2['all_steps_within_tolerance']}"
        )
        if level1["unsupported_or_divergent_terms"]:
            for note in level1["unsupported_or_divergent_terms"]:
                print(f"  Note: {note}")

    ok = bool(
        level1["required_fields_within_tolerance"]
        and level2["summary"]["all_steps_within_tolerance"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
