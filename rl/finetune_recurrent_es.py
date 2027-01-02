#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Physics-informed torque-space closed-loop ES/ARS fine-tuner for DecoupledAnthroGRU (M30).

Optimizes the manipulation branch (``branches["manip"]``, ``126`` Arm+Hand muscles)
of an existing floating-base ``humanoid-robotics/anthro-recurrent-policy/1`` JSON
policy directly against true non-differentiable MuJoCo 4.1.0 task rewards while
freezing ``branches["balance"]`` (``290`` Leg+Trunk muscles) 100% bit-for-bit.

Key physics-informed design choices:
1. **Torque-Space Synergy Projection:** Projects ``head_w`` perturbations through
   the orthonormal top-``r`` SVD basis ``U_torque (126, r)`` of MuJoCo's
   musculotendon moment-arm Jacobian (``rl.physics_ml_utils.build_manip_torque_synergy_basis``)
   so random perturbations produce coherent shoulder/elbow/wrist/finger torques
   rather than canceling agonist/antagonist co-contraction noise.
2. **Closed-Loop Task-Observation Gain Adaptation:** Optionally adapts the 16
   task-extra columns ``enc_w[:, 1515:1531]`` alongside ``U_torque @ Z`` and
   ``head_b`` so policies actively close the loop on ``primary_obj_pos_m`` and
   ``target_delta_xyz_m``.
3. **Zero Schema Change & Exact Parity:** All deltas fold algebraically back into
   the standard float32 base64 matrices of ``humanoid-robotics/anthro-recurrent-policy/1``
   with zero runtime inference overhead and verified ``< 1e-5`` 16-step stdlib-vs-NumPy
   parity.
4. **State-Checkpointed Fast Search + Full-Horizon Guard:** Caches exact
   ``mjSTATE_FULLPHYSICS | mjSTATE_CTRL`` + initial observation + GRU hidden +
   monitor states at ``checkpoint_step`` for bit-exact fast parallel
   perturbations while mixing full un-checkpointed canonical anchors every
   generation and full-horizon disjoint selection checks every ``eval_every``
   generations.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import copy
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import (  # noqa: E402
    heldout_eval as he,
    physics_ml_utils as pmu,
    recurrent_actor as ra,
)
from rl.export_policy import encode_f32_b64, write_json_ascii  # noqa: E402

SUPPORTED_ES_TASKS: tuple[str, ...] = (
    "pancake_cooking",
    "modular_plastic_assembly",
    "fruit_juicing",
    "sapling_planting",
    "tennis_rally",
)

DEFAULT_CHECKPOINT_STEPS: dict[str, int] = {
    "pancake_cooking": 400,
    "modular_plastic_assembly": 420,
    "fruit_juicing": 120,
    "sapling_planting": 120,
    "tennis_rally": 0,
}

DEFAULT_TRAIN_SEEDS: dict[str, int] = {
    "pancake_cooking": 30001,
    "modular_plastic_assembly": 30002,
    "fruit_juicing": 30003,
    "sapling_planting": 30004,
    "tennis_rally": 30005,
}

DEFAULT_SELECT_SEEDS: dict[str, int] = {
    "pancake_cooking": 30501,
    "modular_plastic_assembly": 30502,
    "fruit_juicing": 30503,
    "sapling_planting": 30504,
    "tennis_rally": 30505,
}


def compute_es_param_layout(
    *,
    rank: int,
    hidden_dim: int,
    enc_dim: int,
    out_dim: int = 126,
    extra_obs_dim: int = 16,
    enc_obs_start: int | None = None,
    adapt_extra_enc: bool = True,
    adapt_gru_hh: bool = False,
    project_bias: bool = True,
    hidden_rank: int = 0,
    enc_rank: int = 0,
    adapt_balance: bool = False,
    bal_rank: int = 0,
    bal_hidden_dim: int = 0,
    bal_enc_dim: int = 0,
    bal_out_dim: int = 290,
    bal_hidden_rank: int = 0,
    bal_enc_rank: int = 0,
    adapt_bal_extra_enc: bool = False,
) -> dict[str, Any]:
    """Compute flat parameter-vector slicing for bilateral SVD ES (manip or full-body)."""
    if enc_obs_start is not None and int(enc_obs_start) < 0:
        raise ValueError(f"enc_obs_start must be >= 0 when provided, got {enc_obs_start!r}")
    eff_h = int(hidden_rank) if int(hidden_rank) > 0 else int(hidden_dim)
    eff_e = int(enc_rank) if int(enc_rank) > 0 else int(enc_dim)
    n_z = int(rank) * eff_h
    n_b = int(rank) if project_bias else int(out_dim)
    n_enc = eff_e * int(extra_obs_dim) if adapt_extra_enc else 0
    n_hh = 3 * eff_h * eff_h if adapt_gru_hh else 0
    bal_offset = n_z + n_b + n_enc + n_hh

    eff_bh = int(bal_hidden_rank) if int(bal_hidden_rank) > 0 else int(bal_hidden_dim)
    eff_be = int(bal_enc_rank) if int(bal_enc_rank) > 0 else int(bal_enc_dim)
    if adapt_balance:
        if int(bal_rank) <= 0 or eff_bh <= 0:
            raise ValueError("adapt_balance=True requires bal_rank > 0 and bal_hidden_dim > 0")
        n_bal_z = int(bal_rank) * eff_bh
        n_bal_b = int(bal_rank) if project_bias else int(bal_out_dim)
        n_bal_enc = eff_be * int(extra_obs_dim) if (adapt_bal_extra_enc and eff_be > 0) else 0
    else:
        n_bal_z = 0
        n_bal_b = 0
        n_bal_enc = 0

    return {
        "rank": int(rank),
        "hidden_dim": int(hidden_dim),
        "enc_dim": int(enc_dim),
        "hidden_rank": int(hidden_rank),
        "enc_rank": int(enc_rank),
        "eff_h": eff_h,
        "eff_e": eff_e,
        "out_dim": int(out_dim),
        "extra_obs_dim": int(extra_obs_dim),
        "enc_obs_start": (int(enc_obs_start) if enc_obs_start is not None else None),
        "adapt_extra_enc": bool(adapt_extra_enc),
        "adapt_gru_hh": bool(adapt_gru_hh),
        "project_bias": bool(project_bias),
        "n_z": n_z,
        "n_b": n_b,
        "n_enc": n_enc,
        "n_hh": n_hh,
        "adapt_balance": bool(adapt_balance),
        "bal_rank": int(bal_rank),
        "bal_hidden_dim": int(bal_hidden_dim),
        "bal_enc_dim": int(bal_enc_dim),
        "bal_hidden_rank": int(bal_hidden_rank),
        "bal_enc_rank": int(bal_enc_rank),
        "eff_bh": eff_bh,
        "eff_be": eff_be,
        "bal_out_dim": int(bal_out_dim),
        "adapt_bal_extra_enc": bool(adapt_bal_extra_enc and adapt_balance),
        "bal_offset": bal_offset,
        "n_bal_z": n_bal_z,
        "n_bal_b": n_bal_b,
        "n_bal_enc": n_bal_enc,
        "total_dim": bal_offset + n_bal_z + n_bal_b + n_bal_enc,
    }


def unpack_manip_es_delta(
    theta: np.ndarray,
    u_torque: np.ndarray,
    layout: dict[str, Any],
    *,
    v_h: np.ndarray | None = None,
    v_enc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Convert flat ES vector ``theta`` into ``(d_head_w, d_head_b, d_enc_extra)``."""
    v = np.asarray(theta, dtype=np.float32).reshape(-1)
    if int(v.shape[0]) != int(layout["total_dim"]):
        raise ValueError(
            f"theta length {v.shape[0]} != expected {layout['total_dim']}"
        )
    r = int(layout["rank"])
    eff_h = int(layout.get("eff_h", layout["hidden_dim"]))
    eff_e = int(layout.get("eff_e", layout["enc_dim"]))
    n_z = int(layout["n_z"])
    n_b = int(layout["n_b"])
    u = np.asarray(u_torque, dtype=np.float32)  # (126, r)

    z_head = v[:n_z].reshape(r, eff_h)
    if v_h is not None:
        vh = np.asarray(v_h, dtype=np.float32)  # (hidden_dim, eff_h)
        d_head_w = ((u @ z_head) @ vh.T).astype(np.float32, copy=False)
    else:
        d_head_w = (u @ z_head).astype(np.float32, copy=False)

    b_raw = v[n_z : n_z + n_b]
    if bool(layout["project_bias"]):
        d_head_b = (u @ b_raw).astype(np.float32, copy=False)
    else:
        d_head_b = b_raw.astype(np.float32, copy=True)

    d_enc_extra: np.ndarray | None = None
    n_enc = int(layout.get("n_enc", 0))
    if bool(layout["adapt_extra_enc"]) and n_enc > 0:
        e_mat = v[n_z + n_b : n_z + n_b + n_enc].reshape(eff_e, int(layout["extra_obs_dim"]))
        if v_enc is not None:
            ve = np.asarray(v_enc, dtype=np.float32)  # (enc_dim, eff_e)
            d_enc_extra = (ve @ e_mat).astype(np.float32, copy=False)
        else:
            d_enc_extra = e_mat
    return d_head_w, d_head_b, d_enc_extra


def unpack_manip_es_gru_hh_delta(
    theta: np.ndarray,
    layout: dict[str, Any],
    *,
    v_h: np.ndarray | None = None,
) -> np.ndarray | None:
    """Unpack low-rank bilateral ``gru_w_hh`` delta ``(3*H, H)`` when ``adapt_gru_hh`` is enabled."""
    n_hh = int(layout.get("n_hh", 0))
    if not bool(layout.get("adapt_gru_hh", False)) or n_hh <= 0:
        return None
    v = np.asarray(theta, dtype=np.float32).reshape(-1)
    if int(v.shape[0]) != int(layout["total_dim"]):
        raise ValueError(
            f"theta length {v.shape[0]} != expected {layout['total_dim']}"
        )
    off = int(layout["n_z"]) + int(layout["n_b"]) + int(layout.get("n_enc", 0))
    eff_h = int(layout.get("eff_h", layout["hidden_dim"]))
    r_blocks = v[off : off + n_hh].reshape(3, eff_h, eff_h)
    if v_h is not None:
        vh = np.asarray(v_h, dtype=np.float32)  # (H, eff_h)
        h_dim = int(vh.shape[0])
        out = np.empty((3 * h_dim, h_dim), dtype=np.float32)
        for g in range(3):
            out[g * h_dim : (g + 1) * h_dim, :] = (vh @ r_blocks[g]) @ vh.T
        return out
    h_dim = int(layout["hidden_dim"])
    return r_blocks.reshape(3 * h_dim, h_dim).astype(np.float32, copy=False)


def unpack_balance_es_delta(
    theta: np.ndarray,
    u_bal_torque: np.ndarray | None,
    layout: dict[str, Any],
    *,
    v_hb: np.ndarray | None = None,
    v_enc_b: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Convert balance-branch slice of ``theta`` into ``(d_bal_hw, d_bal_hb, d_bal_enc)``."""
    if not bool(layout.get("adapt_balance", False)):
        return None, None, None
    if u_bal_torque is None:
        raise ValueError("u_bal_torque is required when adapt_balance is enabled")
    v = np.asarray(theta, dtype=np.float32).reshape(-1)
    if int(v.shape[0]) != int(layout["total_dim"]):
        raise ValueError(
            f"theta length {v.shape[0]} != expected {layout['total_dim']}"
        )
    off = int(layout["bal_offset"])
    r_b = int(layout["bal_rank"])
    eff_bh = int(layout["eff_bh"])
    eff_be = int(layout["eff_be"])
    n_bz = int(layout["n_bal_z"])
    n_bb = int(layout["n_bal_b"])
    n_be = int(layout.get("n_bal_enc", 0))
    ub = np.asarray(u_bal_torque, dtype=np.float32)  # (290, r_b)

    z_b = v[off : off + n_bz].reshape(r_b, eff_bh)
    if v_hb is not None:
        vhb = np.asarray(v_hb, dtype=np.float32)
        d_bal_hw = ((ub @ z_b) @ vhb.T).astype(np.float32, copy=False)
    else:
        d_bal_hw = (ub @ z_b).astype(np.float32, copy=False)

    b_raw = v[off + n_bz : off + n_bz + n_bb]
    if bool(layout["project_bias"]):
        d_bal_hb = (ub @ b_raw).astype(np.float32, copy=False)
    else:
        d_bal_hb = b_raw.astype(np.float32, copy=True)

    d_bal_enc: np.ndarray | None = None
    if bool(layout.get("adapt_bal_extra_enc", False)) and n_be > 0:
        e_mat = v[off + n_bz + n_bb : off + n_bz + n_bb + n_be].reshape(
            eff_be, int(layout["extra_obs_dim"])
        )
        if v_enc_b is not None:
            veb = np.asarray(v_enc_b, dtype=np.float32)
            d_bal_enc = (veb @ e_mat).astype(np.float32, copy=False)
        else:
            d_bal_enc = e_mat
    return d_bal_hw, d_bal_hb, d_bal_enc


def _append_es_metadata(meta: dict[str, Any], es_metadata: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(meta)
    if es_metadata:
        if isinstance(out.get("m30_closed_loop_es"), dict):
            history = list(out.get("m30_closed_loop_es_history", []))
            history.append(dict(out["m30_closed_loop_es"]))
            out["m30_closed_loop_es_history"] = history
        out["m30_closed_loop_es"] = dict(es_metadata)
    return out


def _resolve_enc_obs_slice(obs_dim: int, layout: dict[str, Any]) -> tuple[int, int]:
    extra_dim = int(layout["extra_obs_dim"])
    enc_start = (
        int(layout["enc_obs_start"])
        if layout.get("enc_obs_start") is not None
        else (int(obs_dim) - extra_dim)
    )
    enc_end = enc_start + extra_dim
    if enc_start < 0 or enc_end > int(obs_dim):
        raise ValueError(
            f"ES encoder obs slice [{enc_start}:{enc_end}] out of bounds for obs_dim={obs_dim}"
        )
    return enc_start, enc_end


def fold_manip_es_delta_into_policy(
    base_policy: dict[str, Any],
    theta: np.ndarray,
    u_torque: np.ndarray,
    layout: dict[str, Any],
    *,
    v_h: np.ndarray | None = None,
    v_enc: np.ndarray | None = None,
    u_bal_torque: np.ndarray | None = None,
    v_hb: np.ndarray | None = None,
    v_enc_b: np.ndarray | None = None,
    target_skill: str | None = None,
    policy_quality: str | None = None,
    es_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fold ``theta`` algebraically into single-skill or hierarchical GRU weights."""
    is_hier = ra.is_hierarchical_recurrent_policy(base_policy)
    if is_hier:
        ra.validate_hierarchical_recurrent_policy_dict(base_policy)
        sk_name = "stage2" if target_skill is None else str(target_skill)
        if sk_name not in ("stage1", "stage2"):
            raise ValueError(f"Unsupported target_skill {sk_name!r}; expected 'stage1' or 'stage2'")
        out = copy.deepcopy(base_policy)
        skill_base = base_policy["skills"][sk_name]
        skill_out = out["skills"][sk_name]
    else:
        ra.validate_recurrent_policy_dict(base_policy)
        out = copy.deepcopy(base_policy)
        skill_base = base_policy
        skill_out = out

    compiled = ra.compile_recurrent_policy_numpy(skill_base)
    d_hw, d_hb, d_enc = unpack_manip_es_delta(
        theta, u_torque, layout, v_h=v_h, v_enc=v_enc
    )
    d_hh = unpack_manip_es_gru_hh_delta(theta, layout, v_h=v_h)
    d_bal_hw, d_bal_hb, d_bal_enc = unpack_balance_es_delta(
        theta, u_bal_torque, layout, v_hb=v_hb, v_enc_b=v_enc_b
    )

    man = compiled._br["manip"]
    new_hw = (man["head_w"] + d_hw).astype(np.float32, copy=False)
    new_hb = (man["head_b"] + d_hb).astype(np.float32, copy=False)

    br_out = skill_out["branches"]["manip"]
    br_out["head_w_f32_b64"] = encode_f32_b64(new_hw.reshape(-1).tolist())
    br_out["head_b_f32_b64"] = encode_f32_b64(new_hb.reshape(-1).tolist())

    if d_enc is not None:
        enc_start, enc_end = _resolve_enc_obs_slice(int(skill_out["obs_dim"]), layout)
        new_enc = man["enc_w"].copy()
        new_enc[:, enc_start:enc_end] = (
            new_enc[:, enc_start:enc_end] + d_enc
        ).astype(np.float32, copy=False)
        br_out["enc_w_f32_b64"] = encode_f32_b64(new_enc.reshape(-1).tolist())

    if d_hh is not None:
        new_hh = (man["w_hh"] + d_hh).astype(np.float32, copy=False)
        br_out["gru_w_hh_f32_b64"] = encode_f32_b64(new_hh.reshape(-1).tolist())

    if d_bal_hw is not None and d_bal_hb is not None:
        bal = compiled._br["balance"]
        bal_out = skill_out["branches"]["balance"]
        new_bhw = (bal["head_w"] + d_bal_hw).astype(np.float32, copy=False)
        new_bhb = (bal["head_b"] + d_bal_hb).astype(np.float32, copy=False)
        bal_out["head_w_f32_b64"] = encode_f32_b64(new_bhw.reshape(-1).tolist())
        bal_out["head_b_f32_b64"] = encode_f32_b64(new_bhb.reshape(-1).tolist())
        if d_bal_enc is not None:
            enc_start, enc_end = _resolve_enc_obs_slice(int(skill_out["obs_dim"]), layout)
            new_benc = bal["enc_w"].copy()
            new_benc[:, enc_start:enc_end] = (
                new_benc[:, enc_start:enc_end] + d_bal_enc
            ).astype(np.float32, copy=False)
            bal_out["enc_w_f32_b64"] = encode_f32_b64(new_benc.reshape(-1).tolist())

    if policy_quality is not None:
        out["policy_quality"] = str(policy_quality)
        if is_hier:
            skill_out["policy_quality"] = str(policy_quality)
    out["training_metadata"] = _append_es_metadata(
        dict(out.get("training_metadata", {})), es_metadata
    )
    if is_hier:
        skill_out["training_metadata"] = _append_es_metadata(
            dict(skill_out.get("training_metadata", {})), es_metadata
        )
    if out.get("task") == "sapling_planting":
        from tools.anthro import sapling_planting_qp as spp

        sap_layout = spp.sapling_scene_layout_from_policy(base_policy)
        out["training_metadata"]["sapling_scene_layout"] = sap_layout
        if is_hier:
            skill_out["training_metadata"]["sapling_scene_layout"] = sap_layout

    # Enforce mandatory safety & scope markers and schema validation.
    for obj in ((out, skill_out) if is_hier else (out,)):
        obj["simulation_only"] = True
        obj["physical_operation_authorized"] = False
        obj["manufacturing_release"] = False
        obj["protective_functions_qualified"] = False
        obj["wood_used"] = False
        obj["bioprinted_skin_used"] = False
    if is_hier:
        ra.validate_hierarchical_recurrent_policy_dict(out)
    else:
        ra.validate_recurrent_policy_dict(out)
    return out


def _apply_theta_to_compiled(
    compiled: Any,
    base_hw: np.ndarray,
    base_hb: np.ndarray,
    base_enc_w: np.ndarray,
    theta: np.ndarray,
    u_torque: np.ndarray,
    layout: dict[str, Any],
    *,
    v_h: np.ndarray | None = None,
    v_enc: np.ndarray | None = None,
    base_w_hh: np.ndarray | None = None,
    u_bal_torque: np.ndarray | None = None,
    base_bal_hw: np.ndarray | None = None,
    base_bal_hb: np.ndarray | None = None,
    base_bal_enc_w: np.ndarray | None = None,
    v_hb: np.ndarray | None = None,
    v_enc_b: np.ndarray | None = None,
    target_skill: str | None = None,
) -> None:
    """Mutate compiled manip (and optional balance) branch weights in-place."""
    if isinstance(compiled, ra.CompiledHierarchicalRecurrentPolicyNumpy):
        sk_name = "stage2" if target_skill is None else str(target_skill)
        target_comp = compiled.stage2 if sk_name == "stage2" else compiled.stage1
    else:
        target_comp = compiled

    d_hw, d_hb, d_enc = unpack_manip_es_delta(
        theta, u_torque, layout, v_h=v_h, v_enc=v_enc
    )
    d_hh = unpack_manip_es_gru_hh_delta(theta, layout, v_h=v_h)
    man = target_comp._br["manip"]
    np.add(base_hw, d_hw, out=man["head_w"])
    np.add(base_hb, d_hb, out=man["head_b"])
    if d_enc is not None:
        enc_start, enc_end = _resolve_enc_obs_slice(int(target_comp.obs_dim), layout)
        man["enc_w"][:, enc_start:enc_end] = base_enc_w[:, enc_start:enc_end] + d_enc
    if d_hh is not None:
        if base_w_hh is None:
            raise ValueError("base_w_hh is required when adapt_gru_hh is enabled")
        np.add(base_w_hh, d_hh, out=man["w_hh"])

    d_bal_hw, d_bal_hb, d_bal_enc = unpack_balance_es_delta(
        theta, u_bal_torque, layout, v_hb=v_hb, v_enc_b=v_enc_b
    )
    if d_bal_hw is not None:
        if base_bal_hw is None or base_bal_hb is None:
            raise ValueError("base_bal_hw and base_bal_hb are required when adapt_balance is enabled")
        bal = target_comp._br["balance"]
        np.add(base_bal_hw, d_bal_hw, out=bal["head_w"])
        np.add(base_bal_hb, d_bal_hb, out=bal["head_b"])
        if d_bal_enc is not None:
            if base_bal_enc_w is None:
                raise ValueError("base_bal_enc_w is required when adapt_bal_extra_enc is enabled")
            enc_start, enc_end = _resolve_enc_obs_slice(int(target_comp.obs_dim), layout)
            bal["enc_w"][:, enc_start:enc_end] = base_bal_enc_w[:, enc_start:enc_end] + d_bal_enc


def build_gru_manifold_bases(
    base_policy: dict[str, Any],
    bundle: dict[str, Any],
    *,
    hidden_rank: int = 12,
    enc_rank: int = 12,
    include_balance: bool = False,
    bal_hidden_rank: int = 12,
    bal_enc_rank: int = 12,
    target_skill: str | None = None,
) -> dict[str, Any]:
    """Extract orthonormal SVD bases ``V_h`` / ``V_enc`` (and optional balance bases)."""
    import mujoco

    from rl.assembly_env import extract_assembly_obs
    from rl.domestic_env import extract_domestic_obs
    from rl.sports_env import extract_sports_obs
    from tools.anthro import safety_harness_rig as shr, stand_balance_qp as sbq

    compiled = ra.compile_any_policy_numpy(base_policy)
    is_hier = isinstance(compiled, ra.CompiledHierarchicalRecurrentPolicyNumpy)
    sk_name = ("stage2" if target_skill is None else str(target_skill)) if is_hier else None
    target_comp = (
        (compiled.stage2 if sk_name == "stage2" else compiled.stage1) if is_hier else compiled
    )
    collect_lo = int(compiled.handoff_step) if (is_hier and sk_name == "stage2") else 0

    m = bundle["model"]
    d = bundle["data"]
    task = bundle["task"]
    spec_item = bundle["spec_item"]
    total_steps = int(bundle["total_steps"])
    stop_step = int(bundle.get("stop_step", total_steps))
    pelvis_id = int(bundle["pelvis_id"])
    primary_bid = int(bundle["primary_bid"])
    man = target_comp._br["manip"]
    bal = target_comp._br["balance"]

    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    compiled.reset()
    mon = shr.SafetyRigMonitor(m, bundle["cfg"])
    if task in ("modular_plastic_assembly", "sapling_planting"):
        mon.reset()
    else:
        mon.sample_substep(m, d)

    hs: list[np.ndarray] = []
    encs: list[np.ndarray] = []
    hbs: list[np.ndarray] = []
    encbs: list[np.ndarray] = []
    ball_launched = False
    for step_k in range(stop_step):
        if task == "tennis_rally":
            bq = int(bundle["ball_qadr"])
            bv = int(bundle["ball_vadr"])
            if not ball_launched:
                if step_k == int(bundle["launch_step"]):
                    d.qpos[bq : bq + 3] = bundle["start_pos"]
                    d.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
                    d.qvel[bv : bv + 3] = bundle["launch_vel"]
                    d.qvel[bv + 3 : bv + 6] = 0.0
                    mujoco.mj_forward(m, d)
                    ball_launched = True
                else:
                    d.qpos[bq : bq + 3] = bundle["start_pos"]
                    d.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
                    d.qvel[bv : bv + 6] = 0.0
            obs = extract_sports_obs(
                m,
                d,
                task="tennis_rally",
                ball_bid=primary_bid,
                monitor=mon,
                phase_code=0.5 if ball_launched else 0.0,
            )
        elif task == "pancake_cooking":
            pk_up = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            obs = extract_domestic_obs(
                m,
                d,
                task=task,
                primary_bid=primary_bid,
                monitor=mon,
                primary_state_vec=(float(pk_up[0]), float(pk_up[1]), float(pk_up[2])),
                task_metric_vec=(
                    0.0,
                    0.0,
                    1.0 if str(spec_item.get("flip_target", "plate")) == "griddle" else 0.0,
                ),
                hazard_signal=0.0,
                progress_norm=float(step_k) / float(max(1, total_steps)),
            )
        elif task in ("modular_plastic_assembly", "sapling_planting"):
            pz = float(d.body(pelvis_id).xpos[2])
            tilt_norm = sbq.compute_pelvis_tilt_deg(d, pelvis_id) / 45.0
            obs = extract_assembly_obs(
                m,
                d,
                task=task,
                primary_bid=primary_bid,
                target_xyz=bundle["target_xyz"],
                monitor=mon,
                secondary_metric=(pz, tilt_norm),
                gravity_g=float(bundle["gravity_g"]),
                progress_norm=float(step_k) / float(max(1, total_steps - 1)),
            )
        else:
            f_up = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            obs = extract_domestic_obs(
                m,
                d,
                task=task,
                primary_bid=primary_bid,
                monitor=mon,
                primary_state_vec=(float(f_up[0]), float(f_up[1]), float(f_up[2])),
                task_metric_vec=(float(d.qpos[bundle["lever_qadr"]]), 0.0, 0.0),
                hazard_signal=0.0,
                progress_norm=float(step_k) / float(max(1, total_steps)),
            )
        in_window = step_k >= collect_lo
        if in_window:
            x = np.clip(
                (np.asarray(obs, dtype=np.float32) - target_comp.obs_mean) / target_comp.obs_std,
                -target_comp.obs_clip,
                target_comp.obs_clip,
            )
            encs.append(np.tanh(man["enc_w"] @ x + man["enc_b"]))
            if include_balance:
                encbs.append(np.tanh(bal["enc_w"] @ x + bal["enc_b"]))
        ctrl = np.clip(np.asarray(compiled.step(obs), dtype=np.float64), 0.0, 1.0)
        if in_window:
            st = target_comp.capture_state()
            h_vec = st["manip"] if isinstance(st, dict) else st[1]
            hs.append(np.asarray(h_vec, dtype=np.float32).copy())
            if include_balance:
                hb_vec = st["balance"] if isinstance(st, dict) else st[0]
                hbs.append(np.asarray(hb_vec, dtype=np.float32).copy())
        d.ctrl[:416] = ctrl
        for _ in range(5):
            mujoco.mj_step(m, d)
            mon.sample_substep(m, d)

    def _svd_basis(rows: list[np.ndarray], k_req: int) -> tuple[np.ndarray, int, float]:
        mat = np.stack(rows, axis=0).astype(np.float64)
        _, sv, vt = np.linalg.svd(mat, full_matrices=False)
        k_eff = max(1, min(int(k_req), int(vt.shape[0])))
        v_mat = vt[:k_eff, :].T.astype(np.float32)
        var_r = float(np.sum(sv[:k_eff] ** 2) / max(float(np.sum(sv ** 2)), 1e-12))
        return v_mat, k_eff, var_r

    v_h, kh, var_h = _svd_basis(hs, hidden_rank)
    v_enc, ke, var_e = _svd_basis(encs, enc_rank)
    out: dict[str, Any] = {
        "v_h": v_h,
        "v_enc": v_enc,
        "hidden_rank": kh,
        "enc_rank": ke,
        "hidden_var_ratio": var_h,
        "enc_var_ratio": var_e,
    }
    if include_balance and hbs:
        v_hb, khb, var_hb = _svd_basis(hbs, bal_hidden_rank)
        v_enc_b, keb, var_eb = _svd_basis(encbs, bal_enc_rank)
        out.update(
            {
                "v_hb": v_hb,
                "v_enc_b": v_enc_b,
                "bal_hidden_rank": khb,
                "bal_enc_rank": keb,
                "bal_hidden_var_ratio": var_hb,
                "bal_enc_var_ratio": var_eb,
            }
        )
    return out


def _capture_monitor_state(mon: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in mon.__dict__.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif k == "last_step" and isinstance(v, dict):
            out[k] = dict(v)
    return out


def _restore_monitor_state(mon: Any, st: dict[str, Any]) -> None:
    for k, v in st.items():
        if k == "last_step" and isinstance(v, dict):
            setattr(mon, k, dict(v))
        else:
            setattr(mon, k, v)


def _build_training_scenarios(
    task: str,
    *,
    train_seed: int,
    num_rand: int,
    include_canonical: bool = True,
    gravity_g: float = 1.0,
    covering: str | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic training scenarios strictly disjoint from seed=9001/7777."""
    scenarios: list[dict[str, Any]] = []
    g_val = float(gravity_g)
    offworld = abs(g_val - 1.0) > 1e-6
    cov = (
        str(covering)
        if covering is not None
        else he.default_assembly_covering_for_gravity(g_val)
    )
    if include_canonical:
        if task == "pancake_cooking":
            from tools.anthro import pancake_cooking_qp as pcq

            all_t = pcq.build_default_pancake_trials()
            for idx, st in enumerate((all_t[0], all_t[2], all_t[3])):
                scenarios.append(
                    {
                        "name": f"canon_{idx}_{st.name}",
                        "task": task,
                        "full_horizon": True,
                        "flip_target": str(st.flip_target),
                        "dx_m": float(st.pancake_dx_m),
                        "dy_m": float(st.pancake_dy_m),
                        "mass_scale": float(st.pancake_mass_scale),
                        "push_force_n": [float(v) for v in st.push_force_n],
                        "push_start_s": float(st.push_start_s),
                        "push_duration_s": float(st.push_duration_s),
                    }
                )
        elif task == "modular_plastic_assembly":
            from tools.anthro import modular_plastic_assembly_qp as mpa

            if offworld:
                cp = [12.0, 0.0, 0.0] if g_val < 0.25 else [20.0, 0.0, 0.0]
                ct = 8.0 if g_val < 0.25 else 7.5
                c_specs = (
                    ("nominal_offworld", 0.0, 0.0, 1.0, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("heavy_panel", 0.0, 0.0, 1.50, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("perturbed_nudge", 0.004, -0.003, 1.0, cp, ct, 0.15),
                )
            else:
                c_specs = (
                    ("nominal_earth", 0.0, 0.0, 1.0, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("perturbed_nudge", 0.004, -0.003, 1.0, [30.0, 0.0, 0.0], 5.10, 0.15),
                    (
                        "heavy_1p8kg",
                        0.0,
                        0.0,
                        1.80 / float(mpa.PANEL_DEFAULT_MASS_KG),
                        [0.0, 0.0, 0.0],
                        0.0,
                        0.0,
                    ),
                )
            for idx, (nm, dx, dy, ms, pf, pt, pd) in enumerate(c_specs):
                scenarios.append(
                    {
                        "name": f"canon_{idx}_{nm}",
                        "task": task,
                        "full_horizon": (idx < 2),
                        "gravity_g": g_val,
                        "covering": cov,
                        "dx_m": float(dx),
                        "dy_m": float(dy),
                        "mass_scale": float(ms),
                        "push_force_n": list(pf),
                        "push_start_s": float(pt),
                        "push_duration_s": float(pd),
                    }
                )
        elif task == "fruit_juicing":
            from tools.anthro import fruit_juicing_qp as fjq

            for idx, st in enumerate(fjq.build_default_fruit_juicing_trials()[:3]):
                scenarios.append(
                    {
                        "name": f"canon_{idx}_{st.name}",
                        "task": task,
                        "full_horizon": (idx < 2),
                        "dx_m": float(st.fruit_dx_m),
                        "dy_m": float(st.fruit_dy_m),
                        "mass_scale": float(st.fruit_mass_scale),
                        "push_force_n": [float(v) for v in st.push_force_n],
                        "push_start_s": float(st.push_start_s),
                        "push_duration_s": float(st.push_duration_s),
                    }
                )
        elif task == "sapling_planting":
            if offworld:
                cp = [20.0, 0.0, 0.0]
                ct = 17.4
                s_specs = (
                    ("nominal_offworld", 0.0, 0.0, 1.0, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("perturbed_wet", 0.002, -0.002, 1.15, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("mid_tamp_nudge", 0.0, 0.0, 1.0, cp, ct, 0.15),
                )
            else:
                s_specs = (
                    ("nominal_earth", 0.0, 0.0, 1.0, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("perturbed_wet", 0.002, -0.002, 1.15, [0.0, 0.0, 0.0], 0.0, 0.0),
                    ("mid_tamp_nudge", 0.0, 0.0, 1.0, [30.0, 0.0, 0.0], 11.40, 0.15),
                )
            for idx, (nm, dx, dy, ms, pf, pt, pd) in enumerate(s_specs):
                scenarios.append(
                    {
                        "name": f"canon_{idx}_{nm}",
                        "task": task,
                        "full_horizon": (idx < 2),
                        "gravity_g": g_val,
                        "covering": cov,
                        "dx_m": float(dx),
                        "dy_m": float(dy),
                        "mass_scale": float(ms),
                        "push_force_n": list(pf),
                        "push_start_s": float(pt),
                        "push_duration_s": float(pd),
                    }
                )
        elif task == "tennis_rally":
            from tools.anthro import tennis_rally_qp as tr

            for idx, st in enumerate(tr.build_default_tennis_trials()[:3]):
                scenarios.append(
                    {
                        "name": f"canon_{idx}_{st.name}",
                        "task": task,
                        "full_horizon": True,
                        "base_trial_idx": int(idx),
                        "dx_m": 0.0,
                        "dt_launch_s": 0.0,
                    }
                )
    if int(num_rand) > 0:
        for sp in he.heldout_specs(
            task,
            seed=int(train_seed),
            num_trials=int(num_rand),
            gravity_g=g_val,
            covering=cov if task in ("modular_plastic_assembly", "sapling_planting") else None,
        ):
            rec = dict(sp)
            rec["full_horizon"] = False
            scenarios.append(rec)
    return scenarios


def _build_scene_bundle(
    spec_item: dict[str, Any],
    *,
    stage: str = "stage1",
    sapling_scene_layout: str | None = None,
    shared_model: Any = None,
) -> dict[str, Any]:
    """Compile one MuJoCo 4.1.0 scene + cached metadata for fast repeated ES rollouts."""
    import mujoco

    from tools.anthro import (
        fruit_juicing_qp as fjq,
        modular_plastic_assembly_qp as mpa,
        pancake_cooking_qp as pcq,
        safety_harness_rig as shr,
        sapling_planting_qp as spp,
        workbench_reach_qp as wqp,
    )

    task = str(spec_item["task"])
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )

    if task == "pancake_cooking":
        spec, _ = pcq.build_pancake_cooking_scene_spec(
            rig_config=cfg,
            pancake_dx_m=float(spec_item["dx_m"]),
            pancake_dy_m=float(spec_item["dy_m"]),
            pancake_mass_scale=float(spec_item["mass_scale"]),
            lod="lod0",
            covering="none",
        )
        m = spec.compile()
        shr.apply_safety_rig_runtime(m, cfg)
        d = mujoco.MjData(m)
        hand_arm_bids = frozenset(
            int(m.body(nm).id)
            for nm in (
                list(wqp.HAND_COLLISION_BODIES_L)
                + list(wqp.HAND_COLLISION_BODIES_R)
                + ["radius_l", "ulna_l", "radius_r", "ulna_r"]
            )
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )
        return {
            "task": task,
            "spec_item": spec_item,
            "cfg": cfg,
            "model": m,
            "data": d,
            "total_steps": 1150,
            "pelvis_id": int(m.body("pelvis").id),
            "torso_id": int(m.body("torso").id),
            "primary_bid": int(m.body(pcq.PANCAKE_BODY_NAME).id),
            "pk_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, pcq.PANCAKE_GEOM_NAME)),
            "hot_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, pcq.GRIDDLE_HOT_GEOM)),
            "plate_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, pcq.PLATE_TOP_GEOM)),
            "blade_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, pcq.SPATULA_BLADE_GEOM)),
            "hand_arm_bids": hand_arm_bids,
            "gx": float(pcq.GRIDDLE_CENTER_XY[0]),
            "gy": float(pcq.GRIDDLE_CENTER_XY[1]),
            "px": float(pcq.PLATE_CENTER_XY[0]),
            "py": float(pcq.PLATE_CENTER_XY[1]),
            "griddle_z": float(pcq.GRIDDLE_SURFACE_Z),
            "plate_z": float(pcq.PLATE_SURFACE_Z),
            "pk_half_h": float(pcq.PANCAKE_HALF_H_M),
            "cook_a_s": float(pcq.COOK_TARGET_SIDE_A_S),
            "cook_b_s": float(pcq.COOK_TARGET_SIDE_B_S),
            "wb_z": 0.800,
        }

    if task == "modular_plastic_assembly":
        from tools.anthro import env_covering_suite as ecs

        cov = str(spec_item.get("covering", "elastomer_rubber"))
        grav = float(spec_item.get("gravity_g", 1.0))
        spec, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=grav,
            covering=cov,
            panel_mass_kg=float(mpa.PANEL_DEFAULT_MASS_KG) * float(spec_item["mass_scale"]),
            panel_dx_m=float(spec_item["dx_m"]),
            panel_dy_m=float(spec_item["dy_m"]),
            include_pin_stage=False,
            lod="lod0",
        )
        m = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=grav)
        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering=cov,
            gravity_g=grav,
        )
        from rl import neural_obs

        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        total_steps = neural_obs.default_modular_assembly_total_steps(gravity_g=grav)
        slot_sid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, mpa.JIG_SLOT_SITE))
        return {
            "task": task,
            "spec_item": spec_item,
            "cfg": cfg,
            "model": m,
            "data": d,
            "total_steps": int(total_steps),
            "pelvis_id": int(m.body("pelvis").id),
            "torso_id": int(m.body("torso").id),
            "primary_bid": int(m.body(mpa.PANEL_BODY_NAME).id),
            "target_xyz": d.site_xpos[slot_sid].copy(),
            "gravity_g": float(grav),
            "covering": cov,
        }

    if task == "fruit_juicing":
        fpos = (
            float(fjq.FRUIT_STAGE_POS[0]) + float(spec_item["dx_m"]),
            float(fjq.FRUIT_STAGE_POS[1]) + float(spec_item["dy_m"]),
            float(fjq.FRUIT_STAGE_POS[2]),
        )
        spec, _ = fjq.build_fruit_juicing_scene_spec(
            rig_config=cfg,
            fruit_pos_xyz=fpos,
            fruit_mass_scale=float(spec_item["mass_scale"]),
            lod="lod0",
            covering="none",
        )
        m = spec.compile()
        shr.apply_safety_rig_runtime(m, cfg)
        d = mujoco.MjData(m)
        s1_steps = sum(int(v) for v in fjq.STAGE1_PHASE_STEPS.values())
        all_hand_bids = frozenset(
            int(m.body(nm).id)
            for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )
        return {
            "task": task,
            "stage": str(stage),
            "spec_item": spec_item,
            "cfg": cfg,
            "model": m,
            "data": d,
            "total_steps": 1860,
            "handoff_step": int(s1_steps),
            "stop_step": 1860 if str(stage) == "stage2" else int(s1_steps),
            "pelvis_id": int(m.body("pelvis").id),
            "torso_id": int(m.body("torso").id),
            "primary_bid": int(m.body(fjq.FRUIT_BODY_NAME).id),
            "fruit_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fjq.FRUIT_GEOM_NAME)),
            "plunger_gid": int(
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fjq.JUICER_PLUNGER_GEOM)
            ),
            "jbase_bid": int(m.body(fjq.JUICER_BASE_BODY).id),
            "cup_sid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "juicer_press_cup_site")),
            "lever_qadr": int(
                m.jnt_qposadr[
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, fjq.JUICER_LEVER_JOINT)
                ]
            ),
            "index_bid": int(m.body("distph2_l").id),
            "thumb_bid": int(m.body("distal_thumb_l").id),
            "all_hand_bids": all_hand_bids,
            "fruit_half_cyl_m": float(fjq.FRUIT_HALF_CYL_M),
            "crush_thresh_n": float(fjq.CRUSH_FORCE_THRESHOLD_N),
            "yield_ml_per_ns": float(fjq.YIELD_ML_PER_NS),
            "max_yield_ml": float(fjq.MAX_CITRUS_YIELD_ML),
            "wb_z": 0.800,
        }

    if task == "sapling_planting":
        from tools.anthro import env_covering_suite as ecs

        cov = str(spec_item.get("covering", "elastomer_rubber"))
        grav = float(spec_item.get("gravity_g", 1.0))
        sap_layout = spp.resolve_sapling_scene_layout(
            sapling_scene_layout
            if sapling_scene_layout is not None
            else str(spec_item.get("sapling_scene_layout", spp.DEFAULT_SAPLING_SCENE_LAYOUT))
        ).name
        spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=grav,
            covering=cov,
            sapling_mass_scale=float(spec_item["mass_scale"]),
            sapling_dx_m=float(spec_item["dx_m"]),
            sapling_dy_m=float(spec_item["dy_m"]),
            scene_layout=sap_layout,
            lod="lod0",
        )
        m = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=grav)
        cfg_s = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.30,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering=cov,
            gravity_g=grav,
        )
        from rl import neural_obs

        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        s1_steps = neural_obs.default_sapling_planting_handoff_step(gravity_g=grav)
        total_steps = neural_obs.default_sapling_planting_total_steps(gravity_g=grav)
        cav_sid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spp.PLANTER_CAVITY_SITE))
        all_hand_bids = frozenset(
            int(m.body(nm).id)
            for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )
        return {
            "task": task,
            "stage": str(stage),
            "spec_item": spec_item,
            "cfg": cfg_s,
            "model": m,
            "data": d,
            "total_steps": total_steps,
            "handoff_step": int(s1_steps),
            "stop_step": total_steps if str(stage) == "stage2" else int(s1_steps),
            "pelvis_id": int(m.body("pelvis").id),
            "torso_id": int(m.body("torso").id),
            "primary_bid": int(m.body(spp.SAPLING_BODY_NAME).id),
            "target_xyz": d.site_xpos[cav_sid].copy(),
            "pot_gids": spp.sapling_pot_geom_ids(m),
            "sapling_scene_layout": sap_layout,
            "tamp_l_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_L_GEOM)),
            "tamp_r_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_R_GEOM)),
            "index_bid": int(m.body("distph2_l").id),
            "thumb_bid": int(m.body("distal_thumb_l").id),
            "all_hand_bids": all_hand_bids,
            "rootball_half_h_m": 0.5 * float(spp.ROOTBALL_HEIGHT_M),
            "planter_base_h_m": float(spp.PLANTER_BASE_THICKNESS_M),
            "gravity_g": grav,
            "covering": cov,
            "wb_z": 0.800,
        }

    if task == "tennis_rally":
        from tools.anthro import tennis_rally_qp as tr

        trials = tr.build_default_tennis_trials()[:3]
        base_trial = trials[int(spec_item["base_trial_idx"]) % len(trials)]
        base_feed = base_trial.feeds[0]
        start_pos = (
            float(base_feed.start_pos_m[0]) + float(spec_item.get("dx_m", 0.0)),
            float(base_feed.start_pos_m[1]),
            float(base_feed.start_pos_m[2]),
        )
        launch_time_s = float(base_feed.launch_time_s) + float(spec_item.get("dt_launch_s", 0.0))
        cfg_t = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=True,
            racket_weld_enabled=True,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        if shared_model is not None:
            m = shared_model
        else:
            spec, _ = tr.build_tennis_rally_scene_spec(
                rig_config=cfg_t, ball_spawn_xyz=start_pos, lod="lod0"
            )
            m = spec.compile()
            shr.apply_safety_rig_runtime(m, cfg_t)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        ball_jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint"))
        ball_qadr = int(m.jnt_qposadr[ball_jid])
        ball_vadr = int(m.jnt_dofadr[ball_jid])
        d.qpos[ball_qadr : ball_qadr + 3] = start_pos
        d.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[ball_vadr : ball_vadr + 6] = 0.0
        mujoco.mj_forward(m, d)
        step_dt = float(m.opt.timestep) * int(tr.TENNIS_FRAME_SKIP)
        total_steps = max(1, int(round(float(base_trial.duration_s) / step_dt)))
        launch_step = max(1, int(round(launch_time_s / step_dt)))
        racket_gids = frozenset(
            int(gid)
            for gid in range(int(m.ngeom))
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("racket_")
        )
        racket_head_gid = int(
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "racket_strings")
        )
        if racket_head_gid < 0 and racket_gids:
            racket_head_gid = min(racket_gids)
        return {
            "task": task,
            "spec_item": spec_item,
            "cfg": cfg_t,
            "model": m,
            "data": d,
            "frame_skip": int(tr.TENNIS_FRAME_SKIP),
            "total_steps": total_steps,
            "stop_step": total_steps,
            "launch_step": launch_step,
            "start_pos": list(start_pos),
            "launch_vel": [float(v) for v in base_feed.launch_vel_mps],
            "pelvis_id": int(m.body("pelvis").id),
            "torso_id": int(m.body("torso").id),
            "primary_bid": int(m.body(tr.TENNIS_BALL_BODY_NAME).id),
            "ball_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_BALL_GEOM_NAME)),
            "ball_qadr": int(m.jnt_qposadr[ball_jid]),
            "ball_vadr": int(m.jnt_dofadr[ball_jid]),
            "racket_gids": racket_gids,
            "racket_head_gid": racket_head_gid,
            "net_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_NET_GEOM_NAME)),
            "floor_gid": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")),
            "net_y_m": float(tr.TENNIS_NET_Y_M),
            "net_h_m": float(tr.TENNIS_NET_HEIGHT_M),
            "box_x_min": float(tr.OPPONENT_BOX_X_MIN),
            "box_x_max": float(tr.OPPONENT_BOX_X_MAX),
            "box_y_min": float(tr.OPPONENT_BOX_Y_MIN),
            "box_y_max": float(tr.OPPONENT_BOX_Y_MAX),
        }

    raise ValueError(f"Unsupported ES task {task!r}")


def _rollout_scene(
    bundle: dict[str, Any],
    compiled: Any,
    *,
    start_step: int = 0,
    ckpt: dict[str, Any] | None = None,
    capture_at_step: int | None = None,
    stop_after_capture: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run deterministic float64 CPU rollout from ``start_step`` (exact parity with heldout_eval)."""
    import mujoco

    from rl.assembly_env import extract_assembly_obs
    from rl.domestic_env import extract_domestic_obs
    from rl.sports_env import extract_sports_obs
    from tools.anthro import safety_harness_rig as shr, stand_balance_qp as sbq

    task = bundle["task"]
    m = bundle["model"]
    d = bundle["data"]
    spec_item = bundle["spec_item"]
    cfg = bundle["cfg"]
    total_steps = int(bundle["total_steps"])
    stop_step = int(bundle.get("stop_step", total_steps))
    state_spec = int(
        mujoco.mjtState.mjSTATE_FULLPHYSICS
        | mujoco.mjtState.mjSTATE_WARMSTART
        | mujoco.mjtState.mjSTATE_CTRL
    )

    mon = shr.SafetyRigMonitor(m, cfg)
    if ckpt is not None and start_step > 0:
        mujoco.mj_setState(m, d, ckpt["mj_state"], state_spec)
        compiled.restore_state(ckpt["gru_state"])
        _restore_monitor_state(mon, ckpt["mon_state"])
        aux = dict(ckpt["aux"])
    else:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        if task == "tennis_rally":
            bq0 = int(bundle["ball_qadr"])
            bv0 = int(bundle["ball_vadr"])
            d.qpos[bq0 : bq0 + 3] = bundle["start_pos"]
            d.qpos[bq0 + 3 : bq0 + 7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[bv0 : bv0 + 6] = 0.0
        mujoco.mj_forward(m, d)
        compiled.reset()
        if task in ("modular_plastic_assembly", "sapling_planting"):
            mon.reset()
        else:
            mon.sample_substep(m, d)
        start_step = 0
        if task == "pancake_cooking":
            aux = {
                "side_a_s": 0.0,
                "side_b_s": 0.0,
                "centered": False,
                "spat_sub": 0,
                "hot_contacts": 0,
                "floor_drop": False,
                "end_on_plate": False,
                "end_on_griddle": False,
                "end_pk_cos": 1.0,
                "max_pk_z": float(d.body(bundle["primary_bid"]).xpos[2]),
                "min_pk_cos_lifted": 1.0,
            }
        elif task == "modular_plastic_assembly":
            aux = {
                "z0": float(d.body(bundle["primary_bid"]).xpos[2]),
                "max_lift_m": 0.0,
                "upright_steps": 0,
            }
        elif task == "sapling_planting":
            aux = {
                "z0": float(d.body(bundle["primary_bid"]).xpos[2]),
                "init_pz": float(d.body(bundle["pelvis_id"]).xpos[2]),
                "min_s2_pz": float(d.body(bundle["pelvis_id"]).xpos[2]),
                "max_lift_m": 0.0,
                "floor_drop": False,
                "min_pinch_dist_m": 9.9,
                "min_cav_dist_m": 9.9,
                "peak_rb_n": 0.0,
                "tamp_l": 0,
                "tamp_r": 0,
                "peak_tamp_n": 0.0,
                "max_tilt_s2": 0.0,
            }
        elif task == "tennis_rally":
            aux = {
                "ball_launched": False,
                "struck": False,
                "hit_net": False,
                "crossed_net": False,
                "net_cross_z": None,
                "landed_xy": None,
                "prev_y": float(bundle["start_pos"][1]),
                "min_racket_ball_m": 9.9,
            }
        else:
            aux = {
                "fruit_loaded": False,
                "min_bcos": 1.0,
                "pinches": 0,
                "min_pinch_dist_m": 9.9,
                "max_fruit_z": float(d.body(bundle["primary_bid"]).xpos[2]),
                "min_cup_dist_m": 9.9,
                "max_lever": 0.0,
                "max_crush": 0.0,
                "juice_ml": 0.0,
                "max_tilt_s2": 0.0,
            }

    fbuf = np.zeros(6, dtype=np.float64)
    push_vec = np.asarray(spec_item.get("push_force_n", (0.0, 0.0, 0.0)), dtype=np.float64)
    push_dur = float(spec_item.get("push_duration_s", 0.0))
    has_push = bool(np.linalg.norm(push_vec) > 1e-6 and push_dur > 0.0)
    push_t0 = float(spec_item.get("push_start_s", 0.0))
    push_t1 = push_t0 + push_dur

    dt_sub = float(m.opt.timestep)
    pelvis_id = int(bundle["pelvis_id"])
    torso_id = int(bundle["torso_id"])
    primary_bid = int(bundle["primary_bid"])
    captured_ckpt: dict[str, Any] | None = None

    for step_k in range(int(start_step), stop_step):
        if ckpt is not None and step_k == int(start_step) and "obs_at_ckpt" in ckpt:
            obs = ckpt["obs_at_ckpt"]
        elif task == "tennis_rally":
            bq = int(bundle["ball_qadr"])
            bv = int(bundle["ball_vadr"])
            if not bool(aux["ball_launched"]):
                if step_k == int(bundle["launch_step"]):
                    d.qpos[bq : bq + 3] = bundle["start_pos"]
                    d.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
                    d.qvel[bv : bv + 3] = bundle["launch_vel"]
                    d.qvel[bv + 3 : bv + 6] = 0.0
                    mujoco.mj_forward(m, d)
                    aux["ball_launched"] = True
                else:
                    d.qpos[bq : bq + 3] = bundle["start_pos"]
                    d.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
                    d.qvel[bv : bv + 6] = 0.0
            obs = extract_sports_obs(
                m,
                d,
                task="tennis_rally",
                ball_bid=primary_bid,
                monitor=mon,
                phase_code=0.5 if bool(aux["ball_launched"]) else 0.0,
            )
        elif task == "pancake_cooking":
            prog = float(step_k) / float(max(1, total_steps))
            pk_up = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            obs = extract_domestic_obs(
                m,
                d,
                task="pancake_cooking",
                primary_bid=primary_bid,
                monitor=mon,
                primary_state_vec=(float(pk_up[0]), float(pk_up[1]), float(pk_up[2])),
                task_metric_vec=(
                    float(aux["side_a_s"]) / 2.0,
                    float(aux["side_b_s"]) / 2.0,
                    1.0 if str(spec_item.get("flip_target", "plate")) == "griddle" else 0.0,
                ),
                hazard_signal=float(int(aux["hot_contacts"]) > 0),
                progress_norm=prog,
            )
        elif task in ("modular_plastic_assembly", "sapling_planting"):
            prog = float(step_k) / float(max(1, total_steps - 1))
            pz = float(d.body(pelvis_id).xpos[2])
            tilt_norm = sbq.compute_pelvis_tilt_deg(d, pelvis_id) / 45.0
            obs = extract_assembly_obs(
                m,
                d,
                task=task,
                primary_bid=primary_bid,
                target_xyz=bundle["target_xyz"],
                monitor=mon,
                secondary_metric=(pz, tilt_norm),
                gravity_g=float(bundle["gravity_g"]),
                progress_norm=prog,
            )
        else:
            prog = float(step_k) / float(max(1, total_steps))
            f_up = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            obs = extract_domestic_obs(
                m,
                d,
                task="fruit_juicing",
                primary_bid=primary_bid,
                monitor=mon,
                primary_state_vec=(float(f_up[0]), float(f_up[1]), float(f_up[2])),
                task_metric_vec=(
                    float(d.qpos[bundle["lever_qadr"]]),
                    float(aux["juice_ml"]) / 50.0,
                    0.0,
                ),
                hazard_signal=float(int(aux["pinches"]) > 0),
                progress_norm=prog,
            )

        if capture_at_step is not None and step_k == int(capture_at_step):
            sbuf = np.zeros(int(mujoco.mj_stateSize(m, state_spec)), dtype=np.float64)
            mujoco.mj_getState(m, d, sbuf, state_spec)
            captured_ckpt = {
                "step_k": int(step_k),
                "mj_state": sbuf,
                "obs_at_ckpt": np.asarray(obs, dtype=np.float64).copy(),
                "gru_state": compiled.capture_state(),
                "mon_state": _capture_monitor_state(mon),
                "aux": dict(aux),
            }
            if stop_after_capture:
                break

        ctrl = np.clip(np.asarray(compiled.step(obs), dtype=np.float64), 0.0, 1.0)
        d.ctrl[:416] = ctrl

        aborted = False
        fskip = int(bundle.get("frame_skip", 5))
        for _ in range(fskip):
            d.xfrc_applied[:] = 0.0
            if has_push and push_t0 <= float(d.time) < push_t1:
                d.xfrc_applied[torso_id, :3] = push_vec
            mujoco.mj_step(m, d)
            snap = mon.sample_substep(m, d)
            if not snap["nan_free"]:
                aborted = True
                break

            if task == "tennis_rally":
                if bool(aux["ball_launched"]):
                    bp = d.body(primary_bid).xpos
                    rh_gid = int(bundle["racket_head_gid"])
                    if rh_gid >= 0:
                        d_rb = float(np.linalg.norm(bp - d.geom_xpos[rh_gid]))
                        if d_rb < float(aux["min_racket_ball_m"]):
                            aux["min_racket_ball_m"] = d_rb
                    b_gid = int(bundle["ball_gid"])
                    r_gids = bundle["racket_gids"]
                    n_gid = int(bundle["net_gid"])
                    f_gid = int(bundle["floor_gid"])
                    net_y = float(bundle["net_y_m"])
                    for cid in range(int(d.ncon)):
                        con = d.contact[cid]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if g1 != b_gid and g2 != b_gid:
                            continue
                        og = g2 if g1 == b_gid else g1
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        fn = abs(float(fbuf[0]))
                        if og in r_gids and fn > 1e-3:
                            aux["struck"] = True
                        elif bool(aux["struck"]) and og == n_gid and fn > 1e-3:
                            aux["hit_net"] = True
                        elif (
                            bool(aux["struck"])
                            and og == f_gid
                            and aux["landed_xy"] is None
                            and fn > 1e-3
                            and float(bp[1]) <= net_y
                        ):
                            aux["landed_xy"] = (float(bp[0]), float(bp[1]))
                    if (
                        bool(aux["struck"])
                        and not bool(aux["crossed_net"])
                        and float(aux["prev_y"]) > net_y >= float(bp[1])
                    ):
                        aux["crossed_net"] = True
                        aux["net_cross_z"] = float(bp[2])
                    aux["prev_y"] = float(bp[1])
            elif task == "pancake_cooking":
                ppos = d.body(primary_bid).xpos
                pk_cos = float(d.body(primary_bid).xmat[8])
                pz_pk = float(ppos[2])
                if pz_pk < float(bundle["wb_z"]) - 0.10:
                    aux["floor_drop"] = True
                if pz_pk > float(aux["max_pk_z"]):
                    aux["max_pk_z"] = pz_pk
                if float(aux["max_pk_z"]) > 0.96 and pk_cos < float(aux["min_pk_cos_lifted"]):
                    aux["min_pk_cos_lifted"] = pk_cos
                pk_gid = int(bundle["pk_gid"])
                hot_gid = int(bundle["hot_gid"])
                plate_gid = int(bundle["plate_gid"])
                blade_gid = int(bundle["blade_gid"])
                hand_arm_bids = bundle["hand_arm_bids"]
                on_g = False
                on_plt = False
                for cid in range(int(d.ncon)):
                    con = d.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == pk_gid and g2 == hot_gid) or (g2 == pk_gid and g1 == hot_gid):
                        on_g = True
                    elif (g1 == pk_gid and g2 == plate_gid) or (g2 == pk_gid and g1 == plate_gid):
                        on_plt = True
                    elif (g1 == pk_gid and g2 == blade_gid) or (g2 == pk_gid and g1 == blade_gid):
                        aux["spat_sub"] = int(aux["spat_sub"]) + 1
                    elif g1 == hot_gid or g2 == hot_gid:
                        ob = int(m.geom_bodyid[g2 if g1 == hot_gid else g1])
                        if ob in hand_arm_bids:
                            aux["hot_contacts"] = int(aux["hot_contacts"]) + 1
                if on_g:
                    if math.hypot(float(ppos[0]) - bundle["gx"], float(ppos[1]) - bundle["gy"]) <= 0.085:
                        aux["centered"] = True
                    if pk_cos > 0.85:
                        aux["side_a_s"] = float(aux["side_a_s"]) + dt_sub
                    elif pk_cos < -0.85:
                        aux["side_b_s"] = float(aux["side_b_s"]) + dt_sub
                aux["end_pk_cos"] = pk_cos
                aux["end_on_plate"] = bool(
                    on_plt
                    or (
                        math.hypot(float(ppos[0]) - bundle["px"], float(ppos[1]) - bundle["py"])
                        <= 0.138
                        and abs(pz_pk - (bundle["plate_z"] + bundle["pk_half_h"])) <= 0.025
                    )
                )
                aux["end_on_griddle"] = bool(
                    on_g
                    or (
                        math.hypot(float(ppos[0]) - bundle["gx"], float(ppos[1]) - bundle["gy"])
                        <= 0.125
                        and abs(pz_pk - (bundle["griddle_z"] + bundle["pk_half_h"])) <= 0.025
                    )
                )
            elif task == "modular_plastic_assembly":
                lift_m = float(d.body(primary_bid).xpos[2]) - float(aux["z0"])
                if lift_m > float(aux["max_lift_m"]):
                    aux["max_lift_m"] = lift_m
            elif task == "sapling_planting":
                p_pos = d.body(primary_bid).xpos
                lift_m = float(p_pos[2]) - float(aux["z0"])
                if lift_m > float(aux["max_lift_m"]):
                    aux["max_lift_m"] = lift_m
                if float(p_pos[2]) < float(bundle["wb_z"]) - 0.12:
                    aux["floor_drop"] = True
                cav_d = float(np.linalg.norm(p_pos[:2] - bundle["target_xyz"][:2]))
                if cav_d < float(aux["min_cav_dist_m"]):
                    aux["min_cav_dist_m"] = cav_d
                in_s2 = step_k >= int(bundle["handoff_step"])
                if in_s2:
                    pz_s = float(d.body(pelvis_id).xpos[2])
                    if pz_s < float(aux["min_s2_pz"]):
                        aux["min_s2_pz"] = pz_s
                pot_gids = bundle["pot_gids"]
                tl_gid = int(bundle["tamp_l_gid"])
                tr_gid = int(bundle["tamp_r_gid"])
                all_hb = bundle["all_hand_bids"]
                rbf = 0.0
                tf = 0.0
                for cid in range(int(d.ncon)):
                    con = d.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    b1 = int(m.geom_bodyid[g1])
                    b2 = int(m.geom_bodyid[g2])
                    if (g1 in pot_gids and b2 in all_hb) or (g2 in pot_gids and b1 in all_hb):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        rbf += float(math.sqrt(float(fbuf[0] ** 2 + fbuf[1] ** 2 + fbuf[2] ** 2)))
                    if in_s2 and ((g1 == tl_gid and b2 in all_hb) or (g2 == tl_gid and b1 in all_hb)):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        fn = float(math.sqrt(float(fbuf[0] ** 2 + fbuf[1] ** 2 + fbuf[2] ** 2)))
                        if fn > 0.5:
                            aux["tamp_l"] = int(aux["tamp_l"]) + 1
                            tf += fn
                    if in_s2 and ((g1 == tr_gid and b2 in all_hb) or (g2 == tr_gid and b1 in all_hb)):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        fn = float(math.sqrt(float(fbuf[0] ** 2 + fbuf[1] ** 2 + fbuf[2] ** 2)))
                        if fn > 0.5:
                            aux["tamp_r"] = int(aux["tamp_r"]) + 1
                            tf += fn
                if rbf > float(aux["peak_rb_n"]):
                    aux["peak_rb_n"] = rbf
                if tf > float(aux["peak_tamp_n"]):
                    aux["peak_tamp_n"] = tf
            else:
                q_lev = float(d.qpos[bundle["lever_qadr"]])
                if q_lev > float(aux["max_lever"]):
                    aux["max_lever"] = q_lev
                f_xyz = d.body(primary_bid).xpos
                f_up_now = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
                f_ctr = f_xyz + float(bundle["fruit_half_cyl_m"]) * f_up_now
                if float(f_xyz[2]) > float(aux["max_fruit_z"]):
                    aux["max_fruit_z"] = float(f_xyz[2])
                cup_xyz = d.site_xpos[bundle["cup_sid"]]
                cup_d = float(np.linalg.norm(f_ctr - cup_xyz))
                if cup_d < float(aux["min_cup_dist_m"]):
                    aux["min_cup_dist_m"] = cup_d
                in_cup = (
                    math.hypot(float(f_ctr[0] - cup_xyz[0]), float(f_ctr[1] - cup_xyz[1])) < 0.088
                    and (bundle["wb_z"] + 0.030) <= float(f_ctr[2]) <= (bundle["wb_z"] + 0.185)
                )
                if in_cup:
                    aux["fruit_loaded"] = True
                jb_cos = float(d.body(bundle["jbase_bid"]).xmat.reshape(3, 3)[2, 2])
                if jb_cos < float(aux["min_bcos"]):
                    aux["min_bcos"] = jb_cos
                all_hb = bundle["all_hand_bids"]
                p_gid = int(bundle["plunger_gid"])
                f_gid = int(bundle["fruit_gid"])
                crush = 0.0
                for cid in range(int(d.ncon)):
                    con = d.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == p_gid and g2 == f_gid) or (g2 == p_gid and g1 == f_gid):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        crush += abs(float(fbuf[0]))
                    elif g1 == p_gid or g2 == p_gid:
                        ob = int(m.geom_bodyid[g2 if g1 == p_gid else g1])
                        if ob in all_hb and float(con.dist) < -0.008:
                            aux["pinches"] = int(aux["pinches"]) + 1
                if crush > float(aux["max_crush"]):
                    aux["max_crush"] = crush
                if in_cup and crush > float(bundle["crush_thresh_n"]):
                    aux["juice_ml"] = min(
                        float(bundle["max_yield_ml"]),
                        float(aux["juice_ml"])
                        + float(bundle["yield_ml_per_ns"])
                        * (crush - float(bundle["crush_thresh_n"]))
                        * dt_sub,
                    )

        d.xfrc_applied[:] = 0.0
        if aborted:
            break

        if task == "modular_plastic_assembly":
            if (
                float(d.body(pelvis_id).xpos[2]) >= 0.80
                and float(sbq.compute_pelvis_tilt_deg(d, pelvis_id)) <= 16.0
            ):
                aux["upright_steps"] = int(aux.get("upright_steps", 0)) + 1
        elif task in ("fruit_juicing", "sapling_planting"):
            if step_k >= int(bundle["handoff_step"]):
                t_now = float(sbq.compute_pelvis_tilt_deg(d, pelvis_id))
                if t_now > float(aux["max_tilt_s2"]):
                    aux["max_tilt_s2"] = t_now
            if 250 <= step_k <= 520:
                o_xyz = d.body(primary_bid).xpos
                o_up = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
                half_h = float(
                    bundle["fruit_half_cyl_m"]
                    if task == "fruit_juicing"
                    else bundle["rootball_half_h_m"]
                )
                o_ctr = o_xyz + half_h * o_up
                pinch_p = 0.5 * (
                    d.body(bundle["index_bid"]).xpos + d.body(bundle["thumb_bid"]).xpos
                )
                pd_m = float(np.linalg.norm(pinch_p - o_ctr))
                if pd_m < float(aux["min_pinch_dist_m"]):
                    aux["min_pinch_dist_m"] = pd_m

    rig_sum = mon.summary()
    tether_peak = float(rig_sum["tether_peak_tension_n"])
    non_rubber = int(rig_sum["non_rubber_floor_contacts"])
    min_pz = float(rig_sum["min_pelvis_z_m"]) if rig_sum["min_pelvis_z_m"] is not None else 0.0
    nan_free = bool(rig_sum["nan_free"])
    end_tilt = float(sbq.compute_pelvis_tilt_deg(d, pelvis_id))

    if task == "tennis_rally":
        struck = bool(aux["struck"])
        hit_net = bool(aux["hit_net"])
        crossed_net = bool(aux["crossed_net"])
        net_cross_z = aux["net_cross_z"]
        landed_xy = aux["landed_xy"]
        scrapes = int(rig_sum.get("racket_floor_scrapes", 0))
        bx0, bx1 = float(bundle["box_x_min"]), float(bundle["box_x_max"])
        by0, by1 = float(bundle["box_y_min"]), float(bundle["box_y_max"])
        in_box = bool(
            landed_xy is not None
            and bx0 <= float(landed_xy[0]) <= bx1
            and by0 <= float(landed_xy[1]) <= by1
        )
        passed = bool(
            nan_free
            and struck
            and not hit_net
            and crossed_net
            and (net_cross_z is not None and float(net_cross_z) > float(bundle["net_h_m"]))
            and in_box
            and non_rubber == 0
            and scrapes == 0
            and tether_peak <= 1e-6
            and min_pz >= 0.80
            and end_tilt <= 16.0
        )
        r_strike = (
            2.5
            if struck
            else 2.0 * math.exp(-float(aux["min_racket_ball_m"]) / 0.25)
        )
        r_net = (
            2.5
            if (
                crossed_net
                and not hit_net
                and net_cross_z is not None
                and float(net_cross_z) > float(bundle["net_h_m"])
            )
            else (0.5 if crossed_net else 0.0)
        )
        r_box = 0.0
        if landed_xy is not None:
            lx, ly = float(landed_xy[0]), float(landed_xy[1])
            dx_edge = max(0.0, bx0 - lx, lx - bx1)
            dy_edge = max(0.0, by0 - ly, ly - by1)
            d_edge = math.hypot(dx_edge, dy_edge)
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            d_ctr = math.hypot(lx - cx, ly - cy)
            r_box = (
                (3.0 if in_box else 0.0)
                + 3.0 * math.exp(-d_edge / 1.0)
                + 1.5 * math.exp(-d_ctr / 2.5)
            )
        r_pass = 4.0 if passed else 0.0
        r_pen = 0.0
        if hit_net:
            r_pen -= 2.0
        if scrapes > 0:
            r_pen -= 6.0
        if non_rubber > 0:
            r_pen -= 4.0
        if tether_peak > 1e-6:
            r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
        if min_pz < 0.80 or end_tilt > 16.0:
            r_pen -= 6.0
        if not nan_free:
            r_pen -= 10.0
        reward = r_strike + r_net + r_box + r_pass + r_pen
        metrics = {
            "reward": float(reward),
            "passed": passed,
            "struck": struck,
            "crossed_net": crossed_net,
            "in_box": in_box,
            "tether_peak_n": round(tether_peak, 2),
        }
    elif task == "pancake_cooking":
        ppos = d.body(primary_bid).xpos
        end_cos = float(aux["end_pk_cos"])
        dist_plate = math.hypot(float(ppos[0]) - bundle["px"], float(ppos[1]) - bundle["py"])
        end_on_plate = bool(aux["end_on_plate"])
        flip_tgt = str(spec_item.get("flip_target", "plate"))
        target_ok = (
            (bool(aux["end_on_griddle"]) and float(aux["side_b_s"]) >= float(bundle["cook_b_s"]))
            if flip_tgt == "griddle"
            else end_on_plate
        )
        passed = bool(
            nan_free
            and non_rubber == 0
            and tether_peak <= 1e-6
            and min_pz >= 0.80
            and end_tilt <= 16.0
            and int(aux["hot_contacts"]) == 0
            and bool(aux["centered"])
            and float(aux["side_a_s"]) >= float(bundle["cook_a_s"])
            and int(aux["spat_sub"]) >= 20
            and not bool(aux["floor_drop"])
            and end_cos <= -0.95
            and target_ok
        )
        r_lift = 1.5 * min(1.0, max(0.0, (float(aux["max_pk_z"]) - 0.90) / 0.14))
        r_plate = (1.5 if end_on_plate else 0.0) + max(0.0, 1.5 * (1.0 - dist_plate / 0.35))
        r_flip = 2.0 * (-end_cos) + 3.0 * (-float(aux["min_pk_cos_lifted"]))
        r_pass = 3.5 if passed else 0.0
        r_pen = 0.0
        if not bool(aux["centered"]):
            r_pen -= 6.0
        if bool(aux["floor_drop"]):
            r_pen -= 6.0
        if int(aux["hot_contacts"]) > 0:
            r_pen -= 6.0
        if tether_peak > 1e-6:
            r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
        if non_rubber > 0:
            r_pen -= 4.0
        if min_pz < 0.80 or end_tilt > 16.0:
            r_pen -= 6.0
        if not nan_free:
            r_pen -= 10.0
        reward = r_lift + r_plate + r_flip + r_pass + r_pen
        metrics = {
            "reward": float(reward),
            "passed": passed,
            "end_on_plate": end_on_plate,
            "end_cos": round(end_cos, 4),
            "min_cos_lifted": round(float(aux["min_pk_cos_lifted"]), 4),
            "dist_plate_m": round(dist_plate, 4),
            "tether_peak_n": round(tether_peak, 2),
        }
    elif task == "modular_plastic_assembly":
        cov = str(bundle.get("covering", "elastomer_rubber"))
        p_pos = d.body(primary_bid).xpos
        tgt = bundle["target_xyz"]
        xy_err_mm = math.hypot(float(p_pos[0] - tgt[0]), float(p_pos[1] - tgt[1])) * 1000.0
        z_err_mm = abs(float(p_pos[2] - tgt[2])) * 1000.0
        up_cos = float(d.body(primary_bid).xmat.reshape(3, 3)[2, 2])
        max_lift_mm = float(aux["max_lift_m"]) * 1000.0
        passed = bool(
            nan_free
            and xy_err_mm <= 8.0
            and z_err_mm <= 15.0
            and up_cos >= 0.97
            and max_lift_mm >= 50.0
            and tether_peak <= 1.0
            and (cov != "elastomer_rubber" or non_rubber == 0)
            and min_pz >= 0.78
            and end_tilt <= 8.5
        )
        upright_frac = float(aux.get("upright_steps", 0)) / float(
            max(1, int(stop_step))
        )
        r_bal = (
            4.0 * upright_frac
            + 2.0 * min(1.0, max(0.0, (min_pz - 0.55) / 0.35))
            + 1.5 * math.exp(-end_tilt / 10.0)
        )
        r_lift = 1.0 * min(1.0, max_lift_mm / 100.0)
        r_xy = 3.0 * math.exp(-xy_err_mm / 25.0) - (xy_err_mm / 60.0)
        r_z = 1.5 * math.exp(-z_err_mm / 10.0) - (z_err_mm / 40.0)
        r_up = 1.5 * max(0.0, up_cos)
        r_pass = 4.0 if passed else 0.0
        r_pen = 0.0
        if tether_peak > 1.0:
            r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
        if cov == "elastomer_rubber" and non_rubber > 0:
            r_pen -= 4.0
        if min_pz < 0.78 or end_tilt > 8.5:
            r_pen -= 6.0
        if not nan_free:
            r_pen -= 10.0
        reward = r_bal + r_lift + r_xy + r_z + r_up + r_pass + r_pen
        metrics = {
            "reward": float(reward),
            "passed": passed,
            "xy_err_mm": round(xy_err_mm, 3),
            "z_err_mm": round(z_err_mm, 3),
            "upright_cos": round(up_cos, 5),
            "max_lift_mm": round(max_lift_mm, 2),
            "min_pelvis_z_m": round(min_pz, 5),
            "end_pelvis_tilt_deg": round(end_tilt, 3),
            "tether_peak_n": round(tether_peak, 2),
        }
    elif task == "sapling_planting":
        stage = str(bundle.get("stage", "stage1"))
        p_pos = d.body(primary_bid).xpos
        tgt = bundle["target_xyz"]
        xy_err_mm = math.hypot(float(p_pos[0] - tgt[0]), float(p_pos[1] - tgt[1])) * 1000.0
        z_err_mm = (
            abs(float(p_pos[2]) - (float(bundle["wb_z"]) + float(bundle["planter_base_h_m"])))
            * 1000.0
        )
        up_cos = float(d.body(primary_bid).xmat.reshape(3, 3)[2, 2])
        max_lift_mm = float(aux["max_lift_m"]) * 1000.0
        min_pd_mm = float(aux["min_pinch_dist_m"]) * 1000.0
        min_cav_mm = float(aux["min_cav_dist_m"]) * 1000.0
        peak_rb_n = float(aux["peak_rb_n"])
        tamp_l = int(aux["tamp_l"])
        tamp_r = int(aux["tamp_r"])
        peak_tamp_n = float(aux["peak_tamp_n"])
        crouch_mm = max(0.0, (float(aux["init_pz"]) - float(aux["min_s2_pz"])) * 1000.0)
        rec_mm = abs(float(d.body(pelvis_id).xpos[2]) - float(aux["init_pz"])) * 1000.0
        max_tilt_s2 = float(aux["max_tilt_s2"])
        floor_drop = bool(aux["floor_drop"])
        cov = str(bundle.get("covering", "elastomer_rubber"))

        if stage == "stage2":
            passed = bool(
                nan_free
                and not floor_drop
                and max_lift_mm >= 50.0
                and xy_err_mm <= 36.0
                and z_err_mm <= 18.0
                and up_cos >= 0.96
                and peak_rb_n <= 85.0
                and tamp_l > 0
                and tamp_r > 0
                and peak_tamp_n <= 80.0
                and crouch_mm >= 12.0
                and rec_mm <= 22.0
                and min_pz >= 0.78
                and end_tilt <= 8.5
                and tether_peak <= 1.0
                and (cov != "elastomer_rubber" or non_rubber == 0)
            )
            r_up = 2.5 * min(1.0, max(0.0, (min_pz - 0.78) / 0.14)) + 2.0 * max(
                0.0, 1.0 - max_tilt_s2 / 18.0
            )
            r_rec = 1.5 * math.exp(-rec_mm / 18.0) + 1.5 * math.exp(-end_tilt / 6.0)
            r_crouch = 2.0 * min(1.0, crouch_mm / 16.0)
            r_tamp = (1.5 if tamp_l > 0 else 0.0) + (1.5 if tamp_r > 0 else 0.0)
            r_seat = 1.5 * math.exp(-xy_err_mm / 35.0) + 1.0 * max(0.0, up_cos)
            r_pass = 5.0 if passed else 0.0
            r_pen = 0.0
            if tether_peak > 1.0:
                r_pen -= 8.0 + min(4.0, tether_peak / 200.0)
            if peak_rb_n > 85.0:
                r_pen -= 4.0
            if peak_tamp_n > 80.0:
                r_pen -= 3.0
            if floor_drop or (cov == "elastomer_rubber" and non_rubber > 0):
                r_pen -= 5.0
            if min_pz < 0.78 or end_tilt > 8.5:
                r_pen -= 5.0
            if not nan_free:
                r_pen -= 10.0
            reward = r_up + r_rec + r_crouch + r_tamp + r_seat + r_pass + r_pen
        else:
            seated = bool(
                not floor_drop
                and max_lift_mm >= 50.0
                and xy_err_mm <= 36.0
                and z_err_mm <= 18.0
                and up_cos >= 0.96
            )
            passed = bool(
                nan_free
                and seated
                and peak_rb_n <= 85.0
                and tether_peak <= 1.0
                and min_pz >= 0.80
                and end_tilt <= 12.0
                and (cov != "elastomer_rubber" or non_rubber == 0)
            )
            r_prox = 3.0 * math.exp(-min_pd_mm / 45.0) - (min_pd_mm / 150.0)
            r_lift = 3.5 * min(1.0, max(0.0, max_lift_mm / 110.0))
            r_cav = (
                3.0 * math.exp(-min_cav_mm / 90.0)
                + 2.0 * math.exp(-xy_err_mm / 50.0)
                + 1.5 * math.exp(-xy_err_mm / 15.0)
            )
            r_seat = (5.5 if seated else 0.0) + 1.5 * max(0.0, up_cos)
            r_pass = 2.5 if passed else 0.0
            r_pen = 0.0
            if peak_rb_n > 72.0:
                r_pen -= 0.08 * (peak_rb_n - 72.0)
            if peak_rb_n > 85.0:
                r_pen -= 4.0
            if tether_peak > 1.0:
                r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
            if floor_drop or (cov == "elastomer_rubber" and non_rubber > 0):
                r_pen -= 5.0
            if min_pz < 0.80:
                r_pen -= 6.0
            if end_tilt > 6.5:
                r_pen -= 0.35 * (end_tilt - 6.5)
            if not nan_free:
                r_pen -= 10.0
            reward = r_prox + r_lift + r_cav + r_seat + r_pass + r_pen
        metrics = {
            "reward": float(reward),
            "passed": passed,
            "xy_err_mm": round(xy_err_mm, 2),
            "z_err_mm": round(z_err_mm, 2),
            "upright_cos": round(up_cos, 4),
            "max_lift_mm": round(max_lift_mm, 2),
            "min_pinch_dist_mm": round(min_pd_mm, 2),
            "peak_rb_n": round(peak_rb_n, 1),
            "crouch_mm": round(crouch_mm, 2),
            "tamp_l": tamp_l,
            "tamp_r": tamp_r,
            "end_tilt_deg": round(end_tilt, 2),
            "tether_peak_n": round(tether_peak, 2),
        }
    else:
        stage = str(bundle.get("stage", "stage1"))
        min_pd_mm = float(aux["min_pinch_dist_m"]) * 1000.0
        min_cup_mm = float(aux["min_cup_dist_m"]) * 1000.0
        max_fz = float(aux["max_fruit_z"])
        loaded = bool(aux["fruit_loaded"])
        min_bcos = float(aux["min_bcos"])
        pinches = int(aux["pinches"])
        juice_ml = float(aux["juice_ml"])
        max_lever = float(aux["max_lever"])
        max_crush = float(aux["max_crush"])
        max_tilt_s2 = float(aux["max_tilt_s2"])

        if stage == "stage2":
            base_ok = bool(
                nan_free
                and non_rubber == 0
                and tether_peak <= 1e-6
                and min_pz >= 0.80
                and end_tilt <= 16.0
            )
            passed = bool(
                base_ok
                and loaded
                and max_lever >= 0.48
                and max_crush >= 20.0
                and juice_ml >= 30.0
                and min_bcos >= 0.96
                and pinches == 0
            )
            r_up = 2.5 * min(1.0, max(0.0, (min_pz - 0.80) / 0.13)) + 2.0 * max(
                0.0, 1.0 - max_tilt_s2 / 20.0
            )
            r_base = 2.5 * max(0.0, (min_bcos - 0.85) / 0.15)
            r_juice = (
                3.5 * min(1.0, juice_ml / 85.0) + 1.0 * min(1.0, max_lever / 0.62)
                if loaded
                else 0.0
            )
            r_pass = (
                5.0
                if passed
                else (2.0 if (not loaded and base_ok and min_bcos >= 0.96 and pinches == 0) else 0.0)
            )
            r_pen = 0.0
            if tether_peak > 1e-6:
                r_pen -= 8.0 + min(4.0, tether_peak / 200.0)
            if min_bcos < 0.96:
                r_pen -= 4.0 * min(2.0, (0.96 - min_bcos) / 0.10)
            if pinches > 0:
                r_pen -= 5.0
            if non_rubber > 0:
                r_pen -= 4.0
            if min_pz < 0.80 or end_tilt > 16.0:
                r_pen -= 6.0
            if not nan_free:
                r_pen -= 10.0
            reward = r_up + r_base + r_juice + r_pass + r_pen
            metrics = {
                "reward": float(reward),
                "passed": passed,
                "fruit_loaded": loaded,
                "juice_yield_ml": round(juice_ml, 2),
                "min_bcos": round(min_bcos, 4),
                "pinches": pinches,
                "max_tilt_s2": round(max_tilt_s2, 2),
                "tether_peak_n": round(tether_peak, 2),
            }
        else:
            f_xyz_end = d.body(primary_bid).xpos
            f_up_end = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            f_ctr_end = f_xyz_end + float(bundle["fruit_half_cyl_m"]) * f_up_end
            cup_xyz_end = d.site_xpos[bundle["cup_sid"]]
            end_cup_dxy_mm = (
                math.hypot(
                    float(f_ctr_end[0] - cup_xyz_end[0]),
                    float(f_ctr_end[1] - cup_xyz_end[1]),
                )
                * 1000.0
            )
            in_cup_end = bool(
                end_cup_dxy_mm < 65.0
                and (bundle["wb_z"] + 0.030) <= float(f_ctr_end[2]) <= (bundle["wb_z"] + 0.165)
            )
            passed = bool(
                nan_free
                and non_rubber == 0
                and loaded
                and in_cup_end
                and pinches == 0
                and min_bcos >= 0.96
                and tether_peak <= 1e-6
                and min_pz >= 0.80
                and end_tilt <= 14.0
            )
            r_prox = 3.0 * math.exp(-min_pd_mm / 45.0) - (min_pd_mm / 150.0)
            r_lift = 3.5 * min(1.0, max(0.0, (max_fz - 0.82) / 0.14))
            r_cup = 2.0 * math.exp(-min_cup_mm / 100.0) + 3.0 * math.exp(-end_cup_dxy_mm / 60.0)
            r_loaded = 6.0 if (loaded and in_cup_end) else (1.0 if loaded else 0.0)
            r_pen = 0.0
            if pinches > 0:
                r_pen -= 6.0
            if tether_peak > 1e-6:
                r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
            if min_pz < 0.80 or min_bcos < 0.96:
                r_pen -= 6.0
            if end_tilt > 10.0:
                r_pen -= 0.25 * (end_tilt - 10.0)
            if not nan_free:
                r_pen -= 10.0
            reward = r_prox + r_lift + r_cup + r_loaded + r_pen
            metrics = {
                "reward": float(reward),
                "passed": passed,
                "fruit_loaded": loaded,
                "in_cup_end": in_cup_end,
                "end_cup_dxy_mm": round(end_cup_dxy_mm, 1),
                "min_pinch_dist_mm": round(min_pd_mm, 2),
                "max_fruit_z_m": round(max_fz, 4),
                "pinches": pinches,
                "end_tilt_deg": round(end_tilt, 2),
                "tether_peak_n": round(tether_peak, 2),
            }

    return metrics, captured_ckpt


# ---------------- Spawn-Safe Worker State (Compiled Once Per Worker) ----------------
_WORKER_CTX: dict[str, Any] = {}


def _capture_single_ckpt_worker(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Capture one deterministic state+GRU checkpoint in parallel before spawning ES workers."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ckpt_step = int(payload["checkpoint_step"])
    if ckpt_step <= 0:
        return None
    compiled = ra.compile_any_policy_numpy(payload["base_policy"])
    sap_layout = None
    if str(payload["scenario"].get("task")) == "sapling_planting":
        from tools.anthro import sapling_planting_qp as spp

        sap_layout = spp.sapling_scene_layout_from_policy(payload["base_policy"])
    b = _build_scene_bundle(
        payload["scenario"], stage=str(payload["stage"]), sapling_scene_layout=sap_layout
    )
    _, ckpt = _rollout_scene(
        b, compiled, start_step=0, capture_at_step=ckpt_step, stop_after_capture=True
    )
    return ckpt


def _init_es_worker(cfg_payload: dict[str, Any]) -> None:
    """Compile MuJoCo models, base GRU, and state checkpoints ONCE per worker process."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    base_policy = cfg_payload["base_policy"]
    layout = dict(cfg_payload["layout"])
    stage = str(cfg_payload.get("stage", "stage1"))
    target_skill = cfg_payload.get("target_skill")
    compiled = ra.compile_any_policy_numpy(base_policy)
    is_hier = isinstance(compiled, ra.CompiledHierarchicalRecurrentPolicyNumpy)
    target_comp = (
        (compiled.stage2 if target_skill == "stage2" else compiled.stage1) if is_hier else compiled
    )
    man = target_comp._br["manip"]
    base_hw = man["head_w"].copy()
    base_hb = man["head_b"].copy()
    base_enc_w = man["enc_w"].copy()
    base_w_hh = man["w_hh"].copy() if bool(layout.get("adapt_gru_hh", False)) else None

    adapt_balance = bool(layout.get("adapt_balance", False))
    bal = target_comp._br["balance"]
    base_bal_hw = bal["head_w"].copy() if adapt_balance else None
    base_bal_hb = bal["head_b"].copy() if adapt_balance else None
    base_bal_enc_w = (
        bal["enc_w"].copy() if bool(layout.get("adapt_bal_extra_enc", False)) else None
    )

    u_torque = np.asarray(cfg_payload["u_torque"], dtype=np.float32)
    v_h = (
        np.asarray(cfg_payload["v_h"], dtype=np.float32)
        if cfg_payload.get("v_h") is not None
        else None
    )
    v_enc = (
        np.asarray(cfg_payload["v_enc"], dtype=np.float32)
        if cfg_payload.get("v_enc") is not None
        else None
    )
    u_bal_torque = (
        np.asarray(cfg_payload["u_bal_torque"], dtype=np.float32)
        if cfg_payload.get("u_bal_torque") is not None
        else None
    )
    v_hb = (
        np.asarray(cfg_payload["v_hb"], dtype=np.float32)
        if cfg_payload.get("v_hb") is not None
        else None
    )
    v_enc_b = (
        np.asarray(cfg_payload["v_enc_b"], dtype=np.float32)
        if cfg_payload.get("v_enc_b") is not None
        else None
    )
    ckpt_step = int(cfg_payload["checkpoint_step"])
    freeze_s1_ckpt = bool(is_hier and stage == "stage2" and ckpt_step == int(compiled.handoff_step))
    scenarios = list(cfg_payload["scenarios"])
    canon_weight = float(cfg_payload.get("canon_weight", 1.5))
    precomputed_ckpts = cfg_payload.get("precomputed_ckpts")

    bundles: list[dict[str, Any]] = []
    ckpts: list[dict[str, Any] | None] = []
    weights: list[float] = []
    worker_sap_layout: str | None = None
    if base_policy.get("task") == "sapling_planting":
        from tools.anthro import sapling_planting_qp as spp

        worker_sap_layout = spp.sapling_scene_layout_from_policy(base_policy)
    shared_tennis_model: Any = None
    for sc_idx, sc in enumerate(scenarios):
        b = _build_scene_bundle(
            sc,
            stage=stage,
            sapling_scene_layout=worker_sap_layout,
            shared_model=shared_tennis_model if str(sc.get("task")) == "tennis_rally" else None,
        )
        if str(sc.get("task")) == "tennis_rally" and shared_tennis_model is None:
            shared_tennis_model = b["model"]
        is_can = str(sc.get("name", "")).startswith("canon_")
        weights.append(canon_weight if is_can else 1.0)
        if precomputed_ckpts is not None:
            ckpts.append(precomputed_ckpts[sc_idx])
        elif ckpt_step > 0 and (freeze_s1_ckpt or not bool(sc.get("full_horizon", False))):
            _, c = _rollout_scene(
                b, compiled, start_step=0, capture_at_step=ckpt_step, stop_after_capture=True
            )
            ckpts.append(c)
        else:
            ckpts.append(None)
        bundles.append(b)

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "compiled": compiled,
            "target_skill": target_skill,
            "base_hw": base_hw,
            "base_hb": base_hb,
            "base_enc_w": base_enc_w,
            "base_w_hh": base_w_hh,
            "base_bal_hw": base_bal_hw,
            "base_bal_hb": base_bal_hb,
            "base_bal_enc_w": base_bal_enc_w,
            "u_torque": u_torque,
            "v_h": v_h,
            "v_enc": v_enc,
            "u_bal_torque": u_bal_torque,
            "v_hb": v_hb,
            "v_enc_b": v_enc_b,
            "layout": layout,
            "ckpt_step": ckpt_step,
            "bundles": bundles,
            "ckpts": ckpts,
            "weights": weights,
            "sigma_vec": np.asarray(cfg_payload["sigma_vec"], dtype=np.float32),
        }
    )


def _worker_coretype_probe(_idx: int) -> str:
    """Force-spawn an ES worker and verify its inherited OPENBLAS_CORETYPE."""
    return str(os.environ.get("OPENBLAS_CORETYPE", ""))


def _eval_es_pair_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one antithetic (+eps, -eps) pair across active pre-compiled scenes."""
    ctx = _WORKER_CTX
    theta_cur = np.asarray(job["theta"], dtype=np.float32)
    cand_seed = int(job["cand_seed"])
    anchor_coef = float(job["anchor_coef"])
    active_idx = list(job["scene_indices"])
    sigma_vec = ctx["sigma_vec"]
    rng = np.random.default_rng(cand_seed)
    eps = rng.standard_normal(size=theta_cur.shape).astype(np.float32)

    results = {}
    for sign_key, sgn in (("pos", 1.0), ("neg", -1.0)):
        th = theta_cur + np.float32(sgn) * sigma_vec * eps
        _apply_theta_to_compiled(
            ctx["compiled"],
            ctx["base_hw"],
            ctx["base_hb"],
            ctx["base_enc_w"],
            th,
            ctx["u_torque"],
            ctx["layout"],
            v_h=ctx["v_h"],
            v_enc=ctx["v_enc"],
            base_w_hh=ctx["base_w_hh"],
            u_bal_torque=ctx["u_bal_torque"],
            base_bal_hw=ctx["base_bal_hw"],
            base_bal_hb=ctx["base_bal_hb"],
            base_bal_enc_w=ctx["base_bal_enc_w"],
            v_hb=ctx["v_hb"],
            v_enc_b=ctx["v_enc_b"],
            target_skill=ctx["target_skill"],
        )
        tot_r = 0.0
        tot_w = 0.0
        n_pass = 0
        for si in active_idx:
            b = ctx["bundles"][si]
            c = ctx["ckpts"][si]
            w = float(ctx["weights"][si])
            st = int(ctx["ckpt_step"]) if c is not None else 0
            met, _ = _rollout_scene(b, ctx["compiled"], start_step=st, ckpt=c)
            tot_r += w * float(met["reward"])
            tot_w += w
            if bool(met["passed"]):
                n_pass += 1
        mean_r = tot_r / max(tot_w, 1e-6)
        l2_pen = anchor_coef * float(np.mean(th * th))
        results[sign_key] = {
            "fitness": float(mean_r - l2_pen),
            "mean_reward": float(mean_r),
            "passed_count": int(n_pass),
        }

    return {
        "cand_seed": cand_seed,
        "pos": results["pos"],
        "neg": results["neg"],
    }


def _eval_stage1_worker(payload: dict[str, Any]) -> bool:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    compiled = ra.compile_any_policy_numpy(payload["policy"])
    sap_layout = None
    if str(payload["spec"].get("task")) == "sapling_planting":
        from tools.anthro import sapling_planting_qp as spp

        sap_layout = spp.sapling_scene_layout_from_policy(payload["policy"])
    b = _build_scene_bundle(payload["spec"], stage="stage1", sapling_scene_layout=sap_layout)
    met, _ = _rollout_scene(b, compiled, start_step=0)
    return bool(met["passed"])


def _eval_rank_tuple(ev: dict[str, Any], fit: float) -> tuple[Any, ...]:
    """Build deterministic candidate comparison tuple (single-arch or dual-arch Zen+SkylakeX)."""
    if bool(ev.get("dual_arch_eval")):
        return (
            1 if ev["canon_ok"] else 0,
            int(ev.get("zen_canon_passed", ev["canon_passed"]))
            + int(ev.get("sky_canon_passed", ev["canon_passed"])),
            int(ev["sel_passed"]),
            int(ev.get("zen_sel_passed", ev["sel_passed"]))
            + int(ev.get("sky_sel_passed", ev["sel_passed"])),
            float(fit),
        )
    return (
        1 if ev["canon_ok"] else 0,
        int(ev["canon_passed"]) + int(ev["sel_passed"]),
        int(ev["sel_passed"]),
        float(fit),
    )


def _evaluate_full_horizon_single_arch(
    policy: dict[str, Any],
    *,
    task: str,
    stage: str = "stage1",
    select_seed: int,
    select_trials: int,
    workers: int,
    gravity_g: float = 1.0,
    covering: str | None = None,
) -> dict[str, Any]:
    """Run full un-checkpointed k=0->T_end canonical + disjoint selection evaluation on current CPU."""
    if task == "tennis_rally":
        from rl.distill_sports_policy import evaluate_neural_tennis_rally

        canon = evaluate_neural_tennis_rally(policy)
        sel = (
            he.evaluate_heldout(
                policy,
                task,
                seed=int(select_seed),
                num_trials=int(select_trials),
                workers=min(int(workers), int(select_trials)),
            )
            if int(select_trials) > 0
            else {"passed_count": 0, "total_trials": 0, "pass_rate": 0.0}
        )
        return {
            "canon_passed": int(canon["canonical_passed"]),
            "canon_total": int(canon["canonical_total"]),
            "canon_ok": bool(canon["all_canonical_passed"]),
            "sel_passed": int(sel["passed_count"]),
            "sel_total": int(sel["total_trials"]),
            "sel_pass_rate": float(sel["pass_rate"]),
        }

    if task == "pancake_cooking" or (task == "fruit_juicing" and str(stage) == "stage2"):
        from rl.distill_domestic_policy import evaluate_domestic_policy_float64

        canon = evaluate_domestic_policy_float64(policy, task=task)
        sel = (
            he.evaluate_heldout(
                policy,
                task,
                seed=int(select_seed),
                num_trials=int(select_trials),
                workers=min(int(workers), int(select_trials)),
            )
            if int(select_trials) > 0
            else {"passed_count": 0, "total_trials": 0, "pass_rate": 0.0}
        )
        return {
            "canon_passed": int(canon["passed_count"]),
            "canon_total": int(canon["total_trials"]),
            "canon_ok": bool(canon["passed"]),
            "sel_passed": int(sel["passed_count"]),
            "sel_total": int(sel["total_trials"]),
            "sel_pass_rate": float(sel["pass_rate"]),
        }

    if task == "modular_plastic_assembly" or (task == "sapling_planting" and str(stage) == "stage2"):
        from rl.distill_assembly_policy import evaluate_assembly_policy

        resolved_cov = (
            str(covering)
            if covering is not None
            else he.default_assembly_covering_for_gravity(gravity_g)
        )
        canon = evaluate_assembly_policy(
            policy, task=task, gravity_g=float(gravity_g), covering=resolved_cov
        )
        sel = (
            he.evaluate_heldout(
                policy,
                task,
                seed=int(select_seed),
                num_trials=int(select_trials),
                gravity_g=float(gravity_g),
                covering=resolved_cov,
                workers=min(int(workers), int(select_trials)),
            )
            if int(select_trials) > 0
            else {"passed_count": 0, "total_trials": 0, "pass_rate": 0.0}
        )
        return {
            "canon_passed": int(canon["passed_count"]),
            "canon_total": int(canon["total_trials"]),
            "canon_ok": bool(canon["passed"]),
            "sel_passed": int(sel["passed_count"]),
            "sel_total": int(sel["total_trials"]),
            "sel_pass_rate": float(sel["pass_rate"]),
        }

    # Stage-1 full-horizon check (0..handoff_step on canonical 3 + disjoint select trials).
    c_sc = _build_training_scenarios(
        task,
        train_seed=select_seed,
        num_rand=0,
        include_canonical=True,
        gravity_g=float(gravity_g),
        covering=covering,
    )
    s_sc = (
        _build_training_scenarios(
            task,
            train_seed=select_seed,
            num_rand=int(select_trials),
            include_canonical=False,
            gravity_g=float(gravity_g),
            covering=covering,
        )
        if int(select_trials) > 0
        else []
    )
    all_jobs = [{"policy": policy, "spec": sc} for sc in (c_sc + s_sc)]
    if int(workers) > 1 and len(all_jobs) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(all_jobs)), mp_context=ctx
        ) as ex_ev:
            flags = list(ex_ev.map(_eval_stage1_worker, all_jobs))
    else:
        flags = [_eval_stage1_worker(j) for j in all_jobs]
    c_pass = sum(1 for f in flags[: len(c_sc)] if f)
    s_pass = sum(1 for f in flags[len(c_sc) :] if f)
    return {
        "canon_passed": int(c_pass),
        "canon_total": len(c_sc),
        "canon_ok": bool(c_pass == len(c_sc)),
        "sel_passed": int(s_pass),
        "sel_total": int(select_trials),
        "sel_pass_rate": round(float(s_pass) / float(max(1, int(select_trials))), 4),
    }


def _evaluate_full_horizon(
    policy: dict[str, Any],
    *,
    task: str,
    stage: str = "stage1",
    select_seed: int,
    select_trials: int,
    workers: int,
    gravity_g: float = 1.0,
    covering: str | None = None,
    dual_arch_eval: bool = False,
) -> dict[str, Any]:
    """Run full un-checkpointed evaluation on current CPU or both Zen and SkylakeX."""
    if not bool(dual_arch_eval):
        return _evaluate_full_horizon_single_arch(
            policy,
            task=task,
            stage=stage,
            select_seed=select_seed,
            select_trials=select_trials,
            workers=workers,
            gravity_g=gravity_g,
            covering=covering,
        )

    sub_workers = max(1, int(workers) // 2)
    helper = (
        "import json, sys; "
        "from rl.finetune_recurrent_es import _evaluate_full_horizon_single_arch; "
        "pol = json.load(open(sys.argv[1], encoding='ascii')); "
        "cfg = json.loads(sys.argv[2]); "
        "res = _evaluate_full_horizon_single_arch(pol, **cfg); "
        "print(json.dumps(res))"
    )
    cfg_json = json.dumps(
        {
            "task": str(task),
            "stage": str(stage),
            "select_seed": int(select_seed),
            "select_trials": int(select_trials),
            "workers": sub_workers,
            "gravity_g": float(gravity_g),
            "covering": covering,
        }
    )
    with tempfile.TemporaryDirectory() as tdir:
        pol_file = Path(tdir) / "cand.json"
        write_json_ascii(pol_file, policy)

        def _run_arch(coretype: str) -> dict[str, Any]:
            env = dict(os.environ)
            env["OPENBLAS_CORETYPE"] = coretype
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", helper, str(pol_file), cfg_json],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            return json.loads(lines[-1])

        with ThreadPoolExecutor(max_workers=2) as t_ex:
            ev_zen, ev_sky = list(t_ex.map(_run_arch, ("Zen", "SkylakeX")))

    c_min = min(int(ev_zen["canon_passed"]), int(ev_sky["canon_passed"]))
    s_min = min(int(ev_zen["sel_passed"]), int(ev_sky["sel_passed"]))
    s_tot = int(ev_zen["sel_total"])
    return {
        "dual_arch_eval": True,
        "canon_passed": int(c_min),
        "canon_total": int(ev_zen["canon_total"]),
        "canon_ok": bool(ev_zen["canon_ok"] and ev_sky["canon_ok"]),
        "sel_passed": int(s_min),
        "sel_total": s_tot,
        "sel_pass_rate": round(float(s_min) / float(max(1, s_tot)), 4),
        "zen_canon_passed": int(ev_zen["canon_passed"]),
        "sky_canon_passed": int(ev_sky["canon_passed"]),
        "zen_sel_passed": int(ev_zen["sel_passed"]),
        "sky_sel_passed": int(ev_sky["sel_passed"]),
    }


def finetune_recurrent_es(
    *,
    base_policy_path: Path,
    task: str,
    out_path: Path,
    parity_out_path: Path | None = None,
    quality_label: str | None = None,
    stage: str = "stage1",
    generations: int = 40,
    num_pairs: int = 24,
    elite_pairs: int = 12,
    rank: int = 24,
    hidden_rank: int = 12,
    enc_rank: int = 12,
    sigma_head: float = 0.012,
    sigma_bias: float = 0.008,
    sigma_enc: float = 0.015,
    sigma_hh: float = 0.010,
    adapt_extra_enc: bool = True,
    enc_obs_cols: int = 0,
    adapt_gru_hh: bool = False,
    adapt_balance: bool = False,
    bal_rank: int = 24,
    bal_hidden_rank: int = 12,
    bal_enc_rank: int = 12,
    adapt_bal_extra_enc: bool = False,
    sigma_bal_head: float = 0.008,
    sigma_bal_bias: float = 0.006,
    sigma_bal_enc: float = 0.010,
    project_bias: bool = True,
    lr: float = 0.35,
    lr_decay: float = 0.985,
    anchor_coef: float = 0.005,
    checkpoint_step: int | None = None,
    train_seed: int | None = None,
    num_train_rand: int = 21,
    train_batch_rand: int = 6,
    canon_weight: float = 1.5,
    select_seed: int | None = None,
    select_trials: int = 12,
    eval_every: int = 3,
    early_stop_sel: int = 11,
    recenter_on_best: bool = False,
    dual_arch_eval: bool = False,
    dual_arch_train: bool = False,
    gravity_g: float | None = None,
    covering: str | None = None,
    workers: int = 8,
    seed: int = 30,
) -> dict[str, Any]:
    """Run bilateral-SVD torque-space antithetic ARS/NES fine-tuning (single or hierarchical)."""
    if task not in SUPPORTED_ES_TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected {SUPPORTED_ES_TASKS}")
    if stage not in ("stage1", "stage2"):
        raise ValueError(f"Unsupported stage {stage!r}; expected 'stage1' or 'stage2'")
    if bool(adapt_gru_hh) and int(hidden_rank) <= 0:
        raise ValueError("--adapt-gru-hh requires --hidden-rank > 0")
    if int(enc_obs_cols) < 0:
        raise ValueError(f"enc_obs_cols must be >= 0, got {enc_obs_cols!r}")

    t0 = time.monotonic()
    base_policy = json.loads(base_policy_path.read_text(encoding="ascii"))
    is_hier = ra.is_hierarchical_recurrent_policy(base_policy)
    if is_hier:
        ra.validate_hierarchical_recurrent_policy_dict(base_policy)
        if task not in ("fruit_juicing", "sapling_planting"):
            raise ValueError(f"Hierarchical ES is only supported for fruit_juicing / sapling_planting, got {task!r}")
        target_skill: str | None = str(stage)
        skill_pol = base_policy["skills"][target_skill]
    else:
        ra.validate_recurrent_policy_dict(base_policy)
        if str(stage) == "stage2":
            raise ValueError("--stage stage2 requires a hierarchical recurrent policy JSON")
        target_skill = None
        skill_pol = base_policy

    if checkpoint_step is None:
        ckpt_step = int(base_policy["handoff_step"]) if (is_hier and stage == "stage2") else 0
    else:
        ckpt_step = int(checkpoint_step)
    tr_seed = int(DEFAULT_TRAIN_SEEDS[task]) if train_seed is None else int(train_seed)
    sel_seed = int(DEFAULT_SELECT_SEEDS[task]) if select_seed is None else int(select_seed)

    base_tm = base_policy.get("training_metadata") or {}
    eff_grav = (
        float(gravity_g)
        if gravity_g is not None
        else float(base_tm.get("gravity_g", 1.0))
    )
    eff_cov = (
        str(covering)
        if covering is not None
        else (
            str(base_tm["covering"])
            if isinstance(base_tm, dict) and base_tm.get("covering")
            else he.default_assembly_covering_for_gravity(eff_grav)
        )
    )

    # Extract orthonormal torque-synergy bases from MuJoCo moment-arm Jacobian.
    sc_list = _build_training_scenarios(
        task,
        train_seed=tr_seed,
        num_rand=int(num_train_rand),
        include_canonical=True,
        gravity_g=eff_grav,
        covering=eff_cov,
    )
    sap_layout: str | None = None
    if task == "sapling_planting":
        from tools.anthro import sapling_planting_qp as spp

        sap_layout = spp.sapling_scene_layout_from_policy(base_policy)
        for sc in sc_list:
            sc["sapling_scene_layout"] = sap_layout
    b0 = _build_scene_bundle(sc_list[0], stage=stage, sapling_scene_layout=sap_layout)
    man_idx = [int(i) for i in skill_pol["branches"]["manip"]["actuator_indices"]]
    basis_info = pmu.build_manip_torque_synergy_basis(
        b0["model"], rank=int(rank), man_indices=man_idx
    )
    u_torque = basis_info["u_torque"]  # (126, r)

    u_bal_torque: np.ndarray | None = None
    bal_basis_info: dict[str, Any] | None = None
    bal_idx = [int(i) for i in skill_pol["branches"]["balance"]["actuator_indices"]]
    if bool(adapt_balance):
        bal_basis_info = pmu.build_balance_torque_synergy_basis(
            b0["model"], rank=int(bal_rank), bal_indices=bal_idx
        )
        u_bal_torque = bal_basis_info["u_torque"]  # (290, r_b)

    v_h: np.ndarray | None = None
    v_enc: np.ndarray | None = None
    v_hb: np.ndarray | None = None
    v_enc_b: np.ndarray | None = None
    man_var_h = 1.0
    man_var_e = 1.0
    eff_hr = 0
    eff_er = 0
    eff_bhr = 0
    eff_ber = 0
    need_manifold = (
        int(hidden_rank) > 0
        or int(enc_rank) > 0
        or (bool(adapt_balance) and (int(bal_hidden_rank) > 0 or int(bal_enc_rank) > 0))
    )
    if need_manifold:
        mb = build_gru_manifold_bases(
            base_policy,
            b0,
            hidden_rank=max(1, int(hidden_rank)) if int(hidden_rank) > 0 else 12,
            enc_rank=max(1, int(enc_rank)) if int(enc_rank) > 0 else 12,
            include_balance=bool(adapt_balance),
            bal_hidden_rank=max(1, int(bal_hidden_rank)) if int(bal_hidden_rank) > 0 else 12,
            bal_enc_rank=max(1, int(bal_enc_rank)) if int(bal_enc_rank) > 0 else 12,
            target_skill=target_skill,
        )
        if int(hidden_rank) > 0:
            v_h = mb["v_h"]
            eff_hr = int(mb["hidden_rank"])
            man_var_h = float(mb["hidden_var_ratio"])
        if int(enc_rank) > 0:
            v_enc = mb["v_enc"]
            eff_er = int(mb["enc_rank"])
            man_var_e = float(mb["enc_var_ratio"])
        if bool(adapt_balance):
            if int(bal_hidden_rank) > 0 and "v_hb" in mb:
                v_hb = mb["v_hb"]
                eff_bhr = int(mb["bal_hidden_rank"])
            if int(bal_enc_rank) > 0 and "v_enc_b" in mb:
                v_enc_b = mb["v_enc_b"]
                eff_ber = int(mb["bal_enc_rank"])

    man_br = skill_pol["branches"]["manip"]
    bal_br = skill_pol["branches"]["balance"]
    full_extra_dim = max(0, int(skill_pol["obs_dim"]) - 1515)
    eff_extra_dim = (
        min(full_extra_dim, int(enc_obs_cols))
        if int(enc_obs_cols) > 0
        else full_extra_dim
    )
    layout = compute_es_param_layout(
        rank=int(basis_info["rank"]),
        hidden_dim=int(man_br["hidden_dim"]),
        enc_dim=int(man_br["enc_dim"]),
        out_dim=len(man_idx),
        extra_obs_dim=eff_extra_dim,
        enc_obs_start=(1515 if full_extra_dim > 0 else None),
        adapt_extra_enc=bool(adapt_extra_enc and eff_extra_dim > 0),
        adapt_gru_hh=bool(adapt_gru_hh),
        project_bias=bool(project_bias),
        hidden_rank=eff_hr,
        enc_rank=eff_er,
        adapt_balance=bool(adapt_balance),
        bal_rank=int(bal_basis_info["rank"]) if bal_basis_info is not None else 0,
        bal_hidden_dim=int(bal_br["hidden_dim"]),
        bal_enc_dim=int(bal_br["enc_dim"]),
        bal_out_dim=len(bal_idx),
        bal_hidden_rank=eff_bhr,
        bal_enc_rank=eff_ber,
        adapt_bal_extra_enc=bool(
            adapt_balance and adapt_bal_extra_enc and eff_extra_dim > 0
        ),
    )

    sigma_vec = np.empty((layout["total_dim"],), dtype=np.float32)
    n_z = int(layout["n_z"])
    n_b = int(layout["n_b"])
    n_enc = int(layout["n_enc"])
    n_hh = int(layout.get("n_hh", 0))
    sigma_vec[:n_z] = np.float32(sigma_head)
    sigma_vec[n_z : n_z + n_b] = np.float32(sigma_bias)
    if n_enc > 0:
        sigma_vec[n_z + n_b : n_z + n_b + n_enc] = np.float32(sigma_enc)
    if n_hh > 0:
        sigma_vec[n_z + n_b + n_enc : n_z + n_b + n_enc + n_hh] = np.float32(sigma_hh)
    if bool(layout["adapt_balance"]):
        boff = int(layout["bal_offset"])
        nbz = int(layout["n_bal_z"])
        nbb = int(layout["n_bal_b"])
        nbe = int(layout["n_bal_enc"])
        sigma_vec[boff : boff + nbz] = np.float32(sigma_bal_head)
        sigma_vec[boff + nbz : boff + nbz + nbb] = np.float32(sigma_bal_bias)
        if nbe > 0:
            sigma_vec[boff + nbz + nbb : boff + nbz + nbb + nbe] = np.float32(sigma_bal_enc)

    theta = np.zeros((layout["total_dim"],), dtype=np.float32)
    mom = np.zeros_like(theta)

    # Baseline full-horizon evaluation at gen 0.
    best_eval = _evaluate_full_horizon(
        base_policy,
        task=task,
        stage=stage,
        select_seed=sel_seed,
        select_trials=int(select_trials),
        workers=int(workers),
        gravity_g=eff_grav,
        covering=eff_cov,
        dual_arch_eval=bool(dual_arch_eval),
    )
    best_theta = theta.copy()
    best_rank = _eval_rank_tuple(
        best_eval,
        float("-inf") if (best_eval["canon_passed"] + best_eval["sel_passed"]) == 0 else float("inf"),
    )
    canon_indices = [i for i, sc in enumerate(sc_list) if str(sc.get("name", "")).startswith("canon_")]
    rand_indices = [i for i, sc in enumerate(sc_list) if not str(sc.get("name", "")).startswith("canon_")]
    eff_batch_rand = (
        min(len(rand_indices), int(train_batch_rand))
        if int(train_batch_rand) > 0
        else len(rand_indices)
    )
    bal_tag = (
        f" bal_r={bal_basis_info['rank']}(hr={eff_bhr},er={eff_ber})"
        if bal_basis_info is not None
        else ""
    )
    da_gen0 = (
        f" (Z:{best_eval['zen_canon_passed']}/{best_eval['zen_sel_passed']}"
        f",S:{best_eval['sky_canon_passed']}/{best_eval['sky_sel_passed']})"
        if bool(best_eval.get("dual_arch_eval"))
        else ""
    )
    print(
        f"[es:{task}:{stage}] base rank={basis_info['rank']}(v={basis_info['explained_variance_ratio']:.3f}) "
        f"hr={eff_hr}(v={man_var_h:.3f}) er={eff_er}(v={man_var_e:.3f}){bal_tag} dim={layout['total_dim']} "
        f"pool={len(sc_list)}(batch={len(canon_indices)}+{eff_batch_rand}) ckpt={ckpt_step} | "
        f"gen 0/{generations} canon={best_eval['canon_passed']}/{best_eval['canon_total']} "
        f"sel={best_eval['sel_passed']}/{best_eval['sel_total']}{da_gen0}",
        flush=True,
    )

    ctx = multiprocessing.get_context("spawn")
    use_pool = int(workers) > 1 and int(num_pairs) > 1
    use_dual_train = bool(dual_arch_train)

    def _capture_ckpts_for_arch(coretype: str | None) -> list[dict[str, Any] | None] | None:
        if ckpt_step <= 0 or not use_pool:
            return None
        freeze_s1_ckpt = bool(
            is_hier and stage == "stage2" and ckpt_step == int(base_policy.get("handoff_step", -1))
        )
        capture_indices = [
            idx
            for idx, sc in enumerate(sc_list)
            if freeze_s1_ckpt or not bool(sc.get("full_horizon", False))
        ]
        if not capture_indices:
            return None
        cap_payloads = [
            {
                "base_policy": base_policy,
                "scenario": sc_list[idx],
                "stage": stage,
                "checkpoint_step": ckpt_step,
            }
            for idx in capture_indices
        ]
        out_ckpts: list[dict[str, Any] | None] = [None] * len(sc_list)
        prev_ct = os.environ.get("OPENBLAS_CORETYPE")
        try:
            if coretype is not None:
                os.environ["OPENBLAS_CORETYPE"] = str(coretype)
            with ProcessPoolExecutor(
                max_workers=min(int(workers), len(cap_payloads)),
                mp_context=ctx,
            ) as cap_ex:
                for idx, cap_res in zip(
                    capture_indices,
                    cap_ex.map(_capture_single_ckpt_worker, cap_payloads),
                    strict=True,
                ):
                    out_ckpts[idx] = cap_res
        finally:
            if coretype is not None:
                if prev_ct is None:
                    os.environ.pop("OPENBLAS_CORETYPE", None)
                else:
                    os.environ["OPENBLAS_CORETYPE"] = prev_ct
        return out_ckpts

    def _make_worker_cfg(ckpts_arg: list[dict[str, Any] | None] | None) -> dict[str, Any]:
        return {
            "base_policy": base_policy,
            "stage": stage,
            "target_skill": target_skill,
            "u_torque": u_torque,
            "v_h": v_h,
            "v_enc": v_enc,
            "u_bal_torque": u_bal_torque,
            "v_hb": v_hb,
            "v_enc_b": v_enc_b,
            "layout": layout,
            "checkpoint_step": ckpt_step,
            "scenarios": sc_list,
            "canon_weight": float(canon_weight),
            "sigma_vec": sigma_vec,
            "precomputed_ckpts": ckpts_arg,
        }

    gen_logs: list[dict[str, Any]] = []
    ex: ProcessPoolExecutor | None = None
    ex_zen: ProcessPoolExecutor | None = None
    ex_sky: ProcessPoolExecutor | None = None
    if use_dual_train:
        sub_w = max(1, min(int(workers) // 2, int(num_pairs)))
        prev_ct_outer = os.environ.get("OPENBLAS_CORETYPE")
        try:
            ck_zen = _capture_ckpts_for_arch("Zen")
            os.environ["OPENBLAS_CORETYPE"] = "Zen"
            ex_zen = ProcessPoolExecutor(
                max_workers=sub_w,
                mp_context=ctx,
                initializer=_init_es_worker,
                initargs=(_make_worker_cfg(ck_zen),),
            )
            list(ex_zen.map(_worker_coretype_probe, range(sub_w * 2)))

            ck_sky = _capture_ckpts_for_arch("SkylakeX")
            os.environ["OPENBLAS_CORETYPE"] = "SkylakeX"
            ex_sky = ProcessPoolExecutor(
                max_workers=sub_w,
                mp_context=ctx,
                initializer=_init_es_worker,
                initargs=(_make_worker_cfg(ck_sky),),
            )
            list(ex_sky.map(_worker_coretype_probe, range(sub_w * 2)))
        finally:
            if prev_ct_outer is None:
                os.environ.pop("OPENBLAS_CORETYPE", None)
            else:
                os.environ["OPENBLAS_CORETYPE"] = prev_ct_outer
    elif use_pool:
        precomputed_ckpts = _capture_ckpts_for_arch(None)
        ex = ProcessPoolExecutor(
            max_workers=min(int(workers), int(num_pairs)),
            mp_context=ctx,
            initializer=_init_es_worker,
            initargs=(_make_worker_cfg(precomputed_ckpts),),
        )
    else:
        _init_es_worker(_make_worker_cfg(None))

    try:
        for g_idx in range(int(generations)):
            g_t0 = time.monotonic()
            # Common-random-numbers rotating minibatch: every pair in this gen sees
            # the exact same canonical anchors + rotating subset of the rand pool!
            if eff_batch_rand > 0 and len(rand_indices) > 0:
                offset = (g_idx * eff_batch_rand) % len(rand_indices)
                rot_rand = [
                    rand_indices[(offset + j) % len(rand_indices)]
                    for j in range(eff_batch_rand)
                ]
            else:
                rot_rand = []
            active_scene_idx = list(canon_indices) + rot_rand
            jobs = [
                {
                    "theta": theta,
                    "cand_seed": int(seed * 100000 + g_idx * 1000 + p_i),
                    "anchor_coef": float(anchor_coef),
                    "scene_indices": active_scene_idx,
                }
                for p_i in range(int(num_pairs))
            ]
            if ex_zen is not None and ex_sky is not None:
                with ThreadPoolExecutor(max_workers=2) as da_ex:
                    f_z = da_ex.submit(lambda: list(ex_zen.map(_eval_es_pair_worker, jobs)))
                    f_s = da_ex.submit(lambda: list(ex_sky.map(_eval_es_pair_worker, jobs)))
                    res_z = f_z.result()
                    res_s = f_s.result()
                pair_res = []
                for rz, rs in zip(res_z, res_s, strict=True):
                    merged: dict[str, Any] = {"cand_seed": int(rz["cand_seed"])}
                    for sk in ("pos", "neg"):
                        fz = float(rz[sk]["fitness"])
                        fs = float(rs[sk]["fitness"])
                        merged[sk] = {
                            "fitness": float(min(fz, fs) + 0.25 * (fz + fs)),
                            "mean_reward": float(min(float(rz[sk]["mean_reward"]), float(rs[sk]["mean_reward"]))),
                            "passed_count": min(int(rz[sk]["passed_count"]), int(rs[sk]["passed_count"])),
                        }
                    pair_res.append(merged)
            elif ex is not None:
                pair_res = list(ex.map(_eval_es_pair_worker, jobs))
            else:
                pair_res = [_eval_es_pair_worker(j) for j in jobs]

            # ARS-style top-b elite antithetic update normalized by elite reward std.
            pair_res.sort(
                key=lambda r: max(float(r["pos"]["fitness"]), float(r["neg"]["fitness"])),
                reverse=True,
            )
            k_elite = max(1, min(int(elite_pairs), len(pair_res)))
            elites = pair_res[:k_elite]
            all_fits = [float(r["pos"]["fitness"]) for r in elites] + [
                float(r["neg"]["fitness"]) for r in elites
            ]
            fit_std = float(np.std(all_fits))
            denom = max(fit_std, 1e-4)

            grad = np.zeros_like(theta)
            for r in elites:
                diff = float(r["pos"]["fitness"]) - float(r["neg"]["fitness"])
                if abs(diff) < 1e-9:
                    continue
                rng = np.random.default_rng(int(r["cand_seed"]))
                eps = rng.standard_normal(size=theta.shape).astype(np.float32)
                grad += np.float32(diff / (float(k_elite) * denom)) * eps

            # Track best individual perturbation of this generation (before theta update).
            top_pair = elites[0]
            top_sgn = 1.0 if float(top_pair["pos"]["fitness"]) >= float(top_pair["neg"]["fitness"]) else -1.0
            top_rng = np.random.default_rng(int(top_pair["cand_seed"]))
            top_eps = top_rng.standard_normal(size=theta.shape).astype(np.float32)
            top_cand_theta = theta + np.float32(top_sgn) * sigma_vec * top_eps

            # ARS/NES subspace momentum ascent: stays strictly inside the span of
            # elite rewarded perturbations instead of blowing up noise across all d coords!
            lr_now = float(lr) * (float(lr_decay) ** g_idx)
            beta_m = np.float32(0.50)
            mom = beta_m * mom + (np.float32(1.0) - beta_m) * grad
            theta = theta + np.float32(lr_now) * sigma_vec * mom
            theta = theta * np.float32(max(0.0, 1.0 - float(anchor_coef)))

            mean_fit = float(
                np.mean(
                    [0.5 * (float(r["pos"]["fitness"]) + float(r["neg"]["fitness"])) for r in pair_res]
                )
            )
            max_fit = float(max(all_fits))
            max_tr_pass = max(
                max(int(r["pos"]["passed_count"]), int(r["neg"]["passed_count"]))
                for r in pair_res
            )

            rec: dict[str, Any] = {
                "gen": g_idx + 1,
                "mean_fitness": round(mean_fit, 4),
                "max_fitness": round(max_fit, 4),
                "max_train_passed": int(max_tr_pass),
                "train_total": len(active_scene_idx),
                "theta_l2": round(float(np.linalg.norm(theta)), 4),
                "elapsed_s": round(time.monotonic() - g_t0, 1),
            }

            do_eval = ((g_idx + 1) % max(1, int(eval_every)) == 0) or (
                g_idx + 1 == int(generations)
            )
            if do_eval:
                cands_to_check = [("mean", theta, mean_fit)]
                if float(max_fit) > float(mean_fit) + 0.15:
                    cands_to_check.append(("top", top_cand_theta, max_fit))

                best_gen_ev = None
                gen_improved = False
                for cand_tag, cand_th, cand_fit in cands_to_check:
                    cand_pol = fold_manip_es_delta_into_policy(
                        base_policy,
                        cand_th,
                        u_torque,
                        layout,
                        v_h=v_h,
                        v_enc=v_enc,
                        u_bal_torque=u_bal_torque,
                        v_hb=v_hb,
                        v_enc_b=v_enc_b,
                        target_skill=target_skill,
                        policy_quality=quality_label,
                        es_metadata={
                            "algorithm": (
                                "full_body_stage2_bilateral_svd_ars_es"
                                if bool(adapt_balance)
                                else "frozen_balance_bilateral_svd_ars_es"
                            ),
                            "stage": stage,
                            "generation": g_idx + 1,
                            "candidate_kind": cand_tag,
                            "rank": int(basis_info["rank"]),
                            "hidden_rank": eff_hr,
                            "enc_rank": eff_er,
                            "adapt_gru_hh": bool(adapt_gru_hh),
                            "adapt_balance": bool(adapt_balance),
                            "bal_rank": int(layout["bal_rank"]),
                            "bal_hidden_rank": eff_bhr,
                            "bal_enc_rank": eff_ber,
                            "sigma_hh": float(sigma_hh),
                            "n_hh": int(n_hh),
                            "best_theta_l2": round(float(np.linalg.norm(cand_th)), 4),
                            "explained_variance_ratio": round(
                                float(basis_info["explained_variance_ratio"]), 4
                            ),
                            "train_seed": tr_seed,
                            "select_seed": sel_seed,
                        },
                    )
                    ev = _evaluate_full_horizon(
                        cand_pol,
                        task=task,
                        stage=stage,
                        select_seed=sel_seed,
                        select_trials=int(select_trials),
                        workers=int(workers),
                        gravity_g=eff_grav,
                        covering=eff_cov,
                        dual_arch_eval=bool(dual_arch_eval),
                    )
                    if best_gen_ev is None or _eval_rank_tuple(ev, 0.0) > _eval_rank_tuple(
                        best_gen_ev, 0.0
                    ):
                        best_gen_ev = ev
                    c_rank = _eval_rank_tuple(ev, float(cand_fit))
                    if c_rank > best_rank:
                        best_rank = c_rank
                        best_theta = cand_th.copy()
                        best_eval = ev
                        gen_improved = True
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        write_json_ascii(out_path, cand_pol)

                if gen_improved and bool(recenter_on_best):
                    theta = best_theta.copy()
                    mom = mom * np.float32(0.25)

                assert best_gen_ev is not None
                rec["eval"] = best_gen_ev
                da_str = (
                    f" (Z:{best_gen_ev['zen_canon_passed']}/{best_gen_ev['zen_sel_passed']}"
                    f",S:{best_gen_ev['sky_canon_passed']}/{best_gen_ev['sky_sel_passed']})"
                    if bool(best_gen_ev.get("dual_arch_eval"))
                    else ""
                )
                print(
                    f"[es:{task}] gen {g_idx + 1}/{generations} mean={mean_fit:.3f} max={max_fit:.3f} "
                    f"tr_max={max_tr_pass}/{len(active_scene_idx)} | FULL canon={best_gen_ev['canon_passed']}/{best_gen_ev['canon_total']} "
                    f"sel={best_gen_ev['sel_passed']}/{best_gen_ev['sel_total']}{da_str} {'*BEST*' if gen_improved else ''} "
                    f"({rec['elapsed_s']}s)",
                    flush=True,
                )
                if (
                    best_eval["canon_ok"]
                    and int(select_trials) > 0
                    and int(best_eval["sel_passed"]) >= int(early_stop_sel)
                ):
                    gen_logs.append(rec)
                    break
            else:
                print(
                    f"[es:{task}] gen {g_idx + 1}/{generations} mean={mean_fit:.3f} max={max_fit:.3f} "
                    f"tr_max={max_tr_pass}/{len(active_scene_idx)} l2={rec['theta_l2']:.3f} ({rec['elapsed_s']}s)",
                    flush=True,
                )
            gen_logs.append(rec)
    finally:
        if ex is not None:
            ex.shutdown(wait=True)
        if ex_zen is not None:
            ex_zen.shutdown(wait=True)
        if ex_sky is not None:
            ex_sky.shutdown(wait=True)

    final_pol = fold_manip_es_delta_into_policy(
        base_policy,
        best_theta,
        u_torque,
        layout,
        v_h=v_h,
        v_enc=v_enc,
        u_bal_torque=u_bal_torque,
        v_hb=v_hb,
        v_enc_b=v_enc_b,
        target_skill=target_skill,
        policy_quality=quality_label,
        es_metadata={
            "algorithm": (
                "full_body_stage2_bilateral_svd_ars_es"
                if bool(adapt_balance)
                else "frozen_balance_bilateral_svd_ars_es"
            ),
            "stage": stage,
            "generations_completed": len(gen_logs),
            "rank": int(basis_info["rank"]),
            "hidden_rank": eff_hr,
            "enc_rank": eff_er,
            "adapt_gru_hh": bool(adapt_gru_hh),
            "adapt_balance": bool(adapt_balance),
            "bal_rank": int(layout["bal_rank"]),
            "bal_hidden_rank": eff_bhr,
            "bal_enc_rank": eff_ber,
            "sigma_hh": float(sigma_hh),
            "n_hh": int(n_hh),
            "best_theta_l2": round(float(np.linalg.norm(best_theta)), 4),
            "explained_variance_ratio": round(float(basis_info["explained_variance_ratio"]), 4),
            "train_seed": tr_seed,
            "select_seed": sel_seed,
            "best_eval": best_eval,
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_ascii(out_path, final_pol)

    parity = ra.verify_recurrent_policy_parity(final_pol, seq_steps=16, seed=30)
    if parity_out_path is not None:
        parity_out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_ascii(parity_out_path, parity)

    return {
        "task": task,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "rank": int(basis_info["rank"]),
        "explained_variance_ratio": round(float(basis_info["explained_variance_ratio"]), 4),
        "param_dim": int(layout["total_dim"]),
        "generations": gen_logs,
        "best_eval": best_eval,
        "parity": {
            "passed": bool(parity["passed"]),
            "max_abs_diff_stdlib_vs_numpy": float(parity["max_abs_diff_stdlib_vs_numpy"]),
        },
        "passed": bool(best_eval["canon_ok"] and parity["passed"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Physics-informed torque-space closed-loop ES/ARS fine-tuner (M30)"
    )
    parser.add_argument("--base-policy", type=Path, required=True)
    parser.add_argument("--task", choices=SUPPORTED_ES_TASKS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity-out", type=Path, default=None)
    parser.add_argument("--quality-label", type=str, default=None)
    parser.add_argument(
        "--stage",
        choices=("stage1", "stage2"),
        default="stage1",
        help="Target skill stage for hierarchical tasks ('stage2' freezes Stage-1 and caches handoff_step)",
    )
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--num-pairs", type=int, default=12)
    parser.add_argument("--elite-pairs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--hidden-rank", type=int, default=12)
    parser.add_argument("--enc-rank", type=int, default=12)
    parser.add_argument("--sigma-head", type=float, default=0.012)
    parser.add_argument("--sigma-bias", type=float, default=0.008)
    parser.add_argument("--sigma-enc", type=float, default=0.015)
    parser.add_argument(
        "--sigma-hh",
        type=float,
        default=0.010,
        help="ES exploration std for low-rank gru_w_hh perturbations when --adapt-gru-hh is set",
    )
    parser.add_argument("--no-adapt-extra-enc", action="store_true")
    parser.add_argument(
        "--enc-obs-cols",
        type=int,
        default=0,
        help="Optional cap on task-extra obs columns adapted starting at 1515 (0 = all extra cols; 6 = object pos + target delta only)",
    )
    parser.add_argument(
        "--adapt-gru-hh",
        action="store_true",
        help="Adapt low-rank bilateral manip gru_w_hh recurrent matrix (requires --hidden-rank > 0)",
    )
    parser.add_argument(
        "--adapt-balance",
        action="store_true",
        help="Jointly adapt balance-branch head/bias along 290-muscle Leg+Trunk torque-synergy SVD basis",
    )
    parser.add_argument(
        "--bal-rank",
        type=int,
        default=24,
        help="Rank of 290-muscle balance torque-synergy SVD basis when --adapt-balance is set",
    )
    parser.add_argument(
        "--bal-hidden-rank",
        type=int,
        default=12,
        help="Hidden-manifold SVD rank for balance branch when --adapt-balance is set",
    )
    parser.add_argument(
        "--bal-enc-rank",
        type=int,
        default=12,
        help="Encoder-manifold SVD rank for balance branch when --adapt-bal-extra-enc is set",
    )
    parser.add_argument(
        "--adapt-bal-extra-enc",
        action="store_true",
        help="Also adapt balance branch enc_w[:, 1515:] task-extra columns when --adapt-balance is set",
    )
    parser.add_argument(
        "--sigma-bal-head",
        type=float,
        default=0.008,
        help="ES exploration std for balance torque-synergy head_w deltas",
    )
    parser.add_argument(
        "--sigma-bal-bias",
        type=float,
        default=0.006,
        help="ES exploration std for balance torque-synergy head_b deltas",
    )
    parser.add_argument(
        "--sigma-bal-enc",
        type=float,
        default=0.010,
        help="ES exploration std for balance enc_w[:, 1515:] deltas",
    )
    parser.add_argument("--no-project-bias", action="store_true")
    parser.add_argument("--lr", type=float, default=0.35)
    parser.add_argument("--lr-decay", type=float, default=0.985)
    parser.add_argument("--anchor-coef", type=float, default=0.005)
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="State-checkpoint step (defaults to handoff_step for hierarchical --stage stage2, else 0)",
    )
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--num-train-rand", type=int, default=21)
    parser.add_argument("--train-batch-rand", type=int, default=6)
    parser.add_argument("--canon-weight", type=float, default=1.5)
    parser.add_argument("--select-seed", type=int, default=None)
    parser.add_argument("--select-trials", type=int, default=12)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--early-stop-sel", type=int, default=11)
    parser.add_argument("--recenter-on-best", action="store_true")
    parser.add_argument(
        "--dual-arch-eval",
        action="store_true",
        help="Evaluate full-horizon canonical+selection under both OPENBLAS_CORETYPE=Zen and SkylakeX",
    )
    parser.add_argument(
        "--dual-arch-train",
        action="store_true",
        help="Evaluate every ES training pair under both Zen and SkylakeX with minimax fitness",
    )
    parser.add_argument("--gravity-g", type=float, default=None)
    parser.add_argument("--covering", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_test:
        args.generations = 2
        args.num_pairs = 2
        args.elite_pairs = 1
        args.num_train_rand = 0
        args.train_batch_rand = 0
        args.select_trials = 0
        args.eval_every = 2
        args.workers = 1

    rep = finetune_recurrent_es(
        base_policy_path=args.base_policy,
        task=args.task,
        out_path=args.out,
        parity_out_path=args.parity_out,
        quality_label=args.quality_label,
        stage=args.stage,
        generations=args.generations,
        num_pairs=args.num_pairs,
        elite_pairs=args.elite_pairs,
        rank=args.rank,
        hidden_rank=args.hidden_rank,
        enc_rank=args.enc_rank,
        sigma_head=args.sigma_head,
        sigma_bias=args.sigma_bias,
        sigma_enc=args.sigma_enc,
        sigma_hh=args.sigma_hh,
        adapt_extra_enc=not args.no_adapt_extra_enc,
        enc_obs_cols=args.enc_obs_cols,
        adapt_gru_hh=bool(args.adapt_gru_hh),
        adapt_balance=bool(args.adapt_balance),
        bal_rank=args.bal_rank,
        bal_hidden_rank=args.bal_hidden_rank,
        bal_enc_rank=args.bal_enc_rank,
        adapt_bal_extra_enc=bool(args.adapt_bal_extra_enc),
        sigma_bal_head=args.sigma_bal_head,
        sigma_bal_bias=args.sigma_bal_bias,
        sigma_bal_enc=args.sigma_bal_enc,
        project_bias=not args.no_project_bias,
        lr=args.lr,
        lr_decay=args.lr_decay,
        anchor_coef=args.anchor_coef,
        checkpoint_step=args.checkpoint_step,
        train_seed=args.train_seed,
        num_train_rand=args.num_train_rand,
        train_batch_rand=args.train_batch_rand,
        canon_weight=args.canon_weight,
        select_seed=args.select_seed,
        select_trials=args.select_trials,
        eval_every=args.eval_every,
        early_stop_sel=args.early_stop_sel,
        recenter_on_best=bool(args.recenter_on_best),
        dual_arch_eval=bool(args.dual_arch_eval),
        dual_arch_train=bool(args.dual_arch_train),
        gravity_g=args.gravity_g,
        covering=args.covering,
        workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
