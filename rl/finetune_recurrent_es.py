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
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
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
)

DEFAULT_CHECKPOINT_STEPS: dict[str, int] = {
    "pancake_cooking": 400,
    "modular_plastic_assembly": 420,
    "fruit_juicing": 120,
}

DEFAULT_TRAIN_SEEDS: dict[str, int] = {
    "pancake_cooking": 30001,
    "modular_plastic_assembly": 30002,
    "fruit_juicing": 30003,
}

DEFAULT_SELECT_SEEDS: dict[str, int] = {
    "pancake_cooking": 30501,
    "modular_plastic_assembly": 30502,
    "fruit_juicing": 30503,
}


def compute_es_param_layout(
    *,
    rank: int,
    hidden_dim: int,
    enc_dim: int,
    out_dim: int = 126,
    extra_obs_dim: int = 16,
    adapt_extra_enc: bool = True,
    adapt_gru_hh: bool = False,
    project_bias: bool = True,
    hidden_rank: int = 0,
    enc_rank: int = 0,
) -> dict[str, Any]:
    """Compute flat parameter-vector slicing for frozen-balance bilateral SVD ES."""
    eff_h = int(hidden_rank) if int(hidden_rank) > 0 else int(hidden_dim)
    eff_e = int(enc_rank) if int(enc_rank) > 0 else int(enc_dim)
    n_z = int(rank) * eff_h
    n_b = int(rank) if project_bias else int(out_dim)
    n_enc = eff_e * int(extra_obs_dim) if adapt_extra_enc else 0
    n_hh = 3 * eff_h * eff_h if adapt_gru_hh else 0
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
        "adapt_extra_enc": bool(adapt_extra_enc),
        "adapt_gru_hh": bool(adapt_gru_hh),
        "project_bias": bool(project_bias),
        "n_z": n_z,
        "n_b": n_b,
        "n_enc": n_enc,
        "n_hh": n_hh,
        "total_dim": n_z + n_b + n_enc + n_hh,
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


def fold_manip_es_delta_into_policy(
    base_policy: dict[str, Any],
    theta: np.ndarray,
    u_torque: np.ndarray,
    layout: dict[str, Any],
    *,
    v_h: np.ndarray | None = None,
    v_enc: np.ndarray | None = None,
    policy_quality: str | None = None,
    es_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fold ``theta`` algebraically into ``branches['manip']`` (balance 100% frozen)."""
    ra.validate_recurrent_policy_dict(base_policy)
    out = copy.deepcopy(base_policy)
    compiled = ra.compile_recurrent_policy_numpy(base_policy)
    d_hw, d_hb, d_enc = unpack_manip_es_delta(
        theta, u_torque, layout, v_h=v_h, v_enc=v_enc
    )
    d_hh = unpack_manip_es_gru_hh_delta(theta, layout, v_h=v_h)

    man = compiled._br["manip"]
    new_hw = (man["head_w"] + d_hw).astype(np.float32, copy=False)
    new_hb = (man["head_b"] + d_hb).astype(np.float32, copy=False)

    br_out = out["branches"]["manip"]
    br_out["head_w_f32_b64"] = encode_f32_b64(new_hw.reshape(-1).tolist())
    br_out["head_b_f32_b64"] = encode_f32_b64(new_hb.reshape(-1).tolist())

    if d_enc is not None:
        base_obs_dim = int(out["obs_dim"]) - int(layout["extra_obs_dim"])
        new_enc = man["enc_w"].copy()
        new_enc[:, base_obs_dim:] = (
            new_enc[:, base_obs_dim:] + d_enc
        ).astype(np.float32, copy=False)
        br_out["enc_w_f32_b64"] = encode_f32_b64(new_enc.reshape(-1).tolist())

    if d_hh is not None:
        new_hh = (man["w_hh"] + d_hh).astype(np.float32, copy=False)
        br_out["gru_w_hh_f32_b64"] = encode_f32_b64(new_hh.reshape(-1).tolist())

    if policy_quality is not None:
        out["policy_quality"] = str(policy_quality)
    meta = dict(out.get("training_metadata", {}))
    if es_metadata:
        if isinstance(meta.get("m30_closed_loop_es"), dict):
            history = list(meta.get("m30_closed_loop_es_history", []))
            history.append(dict(meta["m30_closed_loop_es"]))
            meta["m30_closed_loop_es_history"] = history
        meta["m30_closed_loop_es"] = dict(es_metadata)
    out["training_metadata"] = meta

    # Enforce mandatory safety & scope markers and schema validation.
    out["simulation_only"] = True
    out["physical_operation_authorized"] = False
    out["manufacturing_release"] = False
    out["protective_functions_qualified"] = False
    out["wood_used"] = False
    out["bioprinted_skin_used"] = False
    ra.validate_recurrent_policy_dict(out)
    return out


def _apply_theta_to_compiled(
    compiled: ra.CompiledRecurrentPolicyNumpy,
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
) -> None:
    """Mutate compiled manip branch weights in-place (zero allocation, balance untouched)."""
    d_hw, d_hb, d_enc = unpack_manip_es_delta(
        theta, u_torque, layout, v_h=v_h, v_enc=v_enc
    )
    d_hh = unpack_manip_es_gru_hh_delta(theta, layout, v_h=v_h)
    man = compiled._br["manip"]
    np.add(base_hw, d_hw, out=man["head_w"])
    np.add(base_hb, d_hb, out=man["head_b"])
    if d_enc is not None:
        base_obs_dim = int(compiled.obs_dim) - int(layout["extra_obs_dim"])
        man["enc_w"][:, base_obs_dim:] = base_enc_w[:, base_obs_dim:] + d_enc
    if d_hh is not None:
        if base_w_hh is None:
            raise ValueError("base_w_hh is required when adapt_gru_hh is enabled")
        np.add(base_w_hh, d_hh, out=man["w_hh"])


def build_gru_manifold_bases(
    base_policy: dict[str, Any],
    bundle: dict[str, Any],
    *,
    hidden_rank: int = 12,
    enc_rank: int = 12,
) -> dict[str, Any]:
    """Extract orthonormal SVD bases ``V_h`` and ``V_enc`` of the manip GRU manifold."""
    import mujoco

    from rl.assembly_env import extract_assembly_obs
    from rl.domestic_env import extract_domestic_obs
    from tools.anthro import safety_harness_rig as shr, stand_balance_qp as sbq

    compiled = ra.compile_recurrent_policy_numpy(base_policy)
    m = bundle["model"]
    d = bundle["data"]
    task = bundle["task"]
    spec_item = bundle["spec_item"]
    total_steps = int(bundle["total_steps"])
    stop_step = int(bundle.get("stop_step", total_steps))
    pelvis_id = int(bundle["pelvis_id"])
    primary_bid = int(bundle["primary_bid"])
    man = compiled._br["manip"]

    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    compiled.reset()
    mon = shr.SafetyRigMonitor(m, bundle["cfg"])
    mon.sample_substep(m, d)

    hs: list[np.ndarray] = []
    encs: list[np.ndarray] = []
    for step_k in range(stop_step):
        if task == "pancake_cooking":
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
        elif task == "modular_plastic_assembly":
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
        x = (np.asarray(obs, dtype=np.float32) - compiled.obs_mean) / compiled.obs_std
        encs.append(np.tanh(man["enc_w"] @ x + man["enc_b"]))
        ctrl = np.clip(np.asarray(compiled.step(obs), dtype=np.float64), 0.0, 1.0)
        st = compiled.capture_state()
        h_vec = st["manip"] if isinstance(st, dict) else st[1]
        hs.append(np.asarray(h_vec, dtype=np.float32).copy())
        d.ctrl[:416] = ctrl
        for _ in range(5):
            mujoco.mj_step(m, d)
            mon.sample_substep(m, d)

    H = np.stack(hs, axis=0).astype(np.float64)
    E = np.stack(encs, axis=0).astype(np.float64)
    _, sh, vht = np.linalg.svd(H, full_matrices=False)
    _, se, vet = np.linalg.svd(E, full_matrices=False)
    kh = max(1, min(int(hidden_rank), int(vht.shape[0])))
    ke = max(1, min(int(enc_rank), int(vet.shape[0])))
    v_h = vht[:kh, :].T.astype(np.float32)  # (hidden_dim, kh)
    v_enc = vet[:ke, :].T.astype(np.float32)  # (enc_dim, ke)
    var_h = float(np.sum(sh[:kh] ** 2) / max(float(np.sum(sh ** 2)), 1e-12))
    var_e = float(np.sum(se[:ke] ** 2) / max(float(np.sum(se ** 2)), 1e-12))
    return {
        "v_h": v_h,
        "v_enc": v_enc,
        "hidden_rank": kh,
        "enc_rank": ke,
        "hidden_var_ratio": var_h,
        "enc_var_ratio": var_e,
    }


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
) -> list[dict[str, Any]]:
    """Build deterministic training scenarios strictly disjoint from seed=9001/7777."""
    scenarios: list[dict[str, Any]] = []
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

            for idx, (nm, dx, dy, ms, pf, pt, pd) in enumerate(
                (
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
            ):
                scenarios.append(
                    {
                        "name": f"canon_{idx}_{nm}",
                        "task": task,
                        "full_horizon": (idx < 2),
                        "gravity_g": 1.0,
                        "covering": "elastomer_rubber",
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
    if int(num_rand) > 0:
        for sp in he.heldout_specs(task, seed=int(train_seed), num_trials=int(num_rand)):
            rec = dict(sp)
            rec["full_horizon"] = False
            scenarios.append(rec)
    return scenarios


def _build_scene_bundle(spec_item: dict[str, Any]) -> dict[str, Any]:
    """Compile one MuJoCo 4.1.0 scene + cached metadata for fast repeated ES rollouts."""
    import mujoco

    from tools.anthro import (
        fruit_juicing_qp as fjq,
        modular_plastic_assembly_qp as mpa,
        pancake_cooking_qp as pcq,
        safety_harness_rig as shr,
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
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        bm_steps = dict(mpa.DEFAULT_STAGE1_PHASE_STEPS)
        bm_steps["settle"] = max(int(bm_steps.get("settle", 90)), 140)
        total_steps = sum(int(v) for v in bm_steps.values()) + 40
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
            "gravity_g": float(spec_item.get("gravity_g", 1.0)),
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
            "spec_item": spec_item,
            "cfg": cfg,
            "model": m,
            "data": d,
            "total_steps": 1860,
            "stop_step": int(s1_steps),
            "pelvis_id": int(m.body("pelvis").id),
            "torso_id": int(m.body("torso").id),
            "primary_bid": int(m.body(fjq.FRUIT_BODY_NAME).id),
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
            "wb_z": 0.800,
        }

    raise ValueError(f"Unsupported ES task {task!r}")


def _rollout_scene(
    bundle: dict[str, Any],
    compiled: ra.CompiledRecurrentPolicyNumpy,
    *,
    start_step: int = 0,
    ckpt: dict[str, Any] | None = None,
    capture_at_step: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run deterministic float64 CPU rollout from ``start_step`` (exact parity with heldout_eval)."""
    import mujoco

    from rl.assembly_env import extract_assembly_obs
    from rl.domestic_env import extract_domestic_obs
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
        mujoco.mj_forward(m, d)
        compiled.reset()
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
            }
        else:
            aux = {
                "fruit_loaded": False,
                "min_bcos": 1.0,
                "pinches": 0,
                "min_pinch_dist_m": 9.9,
                "max_fruit_z": float(d.body(bundle["primary_bid"]).xpos[2]),
                "min_cup_dist_m": 9.9,
            }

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
        elif task == "modular_plastic_assembly":
            prog = float(step_k) / float(max(1, total_steps - 1))
            pz = float(d.body(pelvis_id).xpos[2])
            tilt_norm = sbq.compute_pelvis_tilt_deg(d, pelvis_id) / 45.0
            obs = extract_assembly_obs(
                m,
                d,
                task="modular_plastic_assembly",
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
                task_metric_vec=(float(d.qpos[bundle["lever_qadr"]]), 0.0, 0.0),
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

        ctrl = np.clip(np.asarray(compiled.step(obs), dtype=np.float64), 0.0, 1.0)
        d.ctrl[:416] = ctrl

        aborted = False
        for _ in range(5):
            d.xfrc_applied[:] = 0.0
            if has_push and push_t0 <= float(d.time) < push_t1:
                d.xfrc_applied[torso_id, :3] = push_vec
            mujoco.mj_step(m, d)
            snap = mon.sample_substep(m, d)
            if not snap["nan_free"]:
                aborted = True
                break

            if task == "pancake_cooking":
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
            else:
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
                for cid in range(int(d.ncon)):
                    con = d.contact[cid]
                    b1 = int(m.geom_bodyid[int(con.geom1)])
                    b2 = int(m.geom_bodyid[int(con.geom2)])
                    if (b1 in all_hb) != (b2 in all_hb) and float(con.dist) < -0.012:
                        aux["pinches"] = int(aux["pinches"]) + 1

        d.xfrc_applied[:] = 0.0
        if aborted:
            break

        if task == "fruit_juicing" and 250 <= step_k <= 520:
            f_xyz = d.body(primary_bid).xpos
            f_up_now = d.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            f_ctr = f_xyz + float(bundle["fruit_half_cyl_m"]) * f_up_now
            pinch_p = 0.5 * (d.body(bundle["index_bid"]).xpos + d.body(bundle["thumb_bid"]).xpos)
            pd_m = float(np.linalg.norm(pinch_p - f_ctr))
            if pd_m < float(aux["min_pinch_dist_m"]):
                aux["min_pinch_dist_m"] = pd_m

    rig_sum = mon.summary()
    tether_peak = float(rig_sum["tether_peak_tension_n"])
    non_rubber = int(rig_sum["non_rubber_floor_contacts"])
    min_pz = float(rig_sum["min_pelvis_z_m"]) if rig_sum["min_pelvis_z_m"] is not None else 0.0
    nan_free = bool(rig_sum["nan_free"])
    end_tilt = float(sbq.compute_pelvis_tilt_deg(d, pelvis_id))

    if task == "pancake_cooking":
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
        p_pos = d.body(primary_bid).xpos
        tgt = bundle["target_xyz"]
        xy_err_mm = math.hypot(float(p_pos[0] - tgt[0]), float(p_pos[1] - tgt[1])) * 1000.0
        z_err_mm = abs(float(p_pos[2] - tgt[2])) * 1000.0
        up_cos = float(d.body(primary_bid).xmat.reshape(3, 3)[2, 2])
        max_lift_mm = float(aux["max_lift_m"]) * 1000.0
        passed = bool(
            nan_free
            and xy_err_mm <= 8.0
            and z_err_mm <= 5.0
            and up_cos >= 0.96
            and max_lift_mm >= 85.0
            and tether_peak <= 1e-6
            and non_rubber == 0
            and min_pz >= 0.80
            and end_tilt <= 22.0
        )
        r_lift = 1.0 * min(1.0, max_lift_mm / 100.0)
        r_xy = 3.0 * math.exp(-xy_err_mm / 25.0) - (xy_err_mm / 60.0)
        r_z = 1.5 * math.exp(-z_err_mm / 10.0) - (z_err_mm / 40.0)
        r_up = 1.5 * max(0.0, up_cos)
        r_pass = 4.0 if passed else 0.0
        r_pen = 0.0
        if tether_peak > 1e-6:
            r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
        if non_rubber > 0:
            r_pen -= 4.0
        if min_pz < 0.80 or end_tilt > 22.0:
            r_pen -= 6.0
        if not nan_free:
            r_pen -= 10.0
        reward = r_lift + r_xy + r_z + r_up + r_pass + r_pen
        metrics = {
            "reward": float(reward),
            "passed": passed,
            "xy_err_mm": round(xy_err_mm, 3),
            "z_err_mm": round(z_err_mm, 3),
            "upright_cos": round(up_cos, 5),
            "max_lift_mm": round(max_lift_mm, 2),
            "tether_peak_n": round(tether_peak, 2),
        }
    else:
        min_pd_mm = float(aux["min_pinch_dist_m"]) * 1000.0
        min_cup_mm = float(aux["min_cup_dist_m"]) * 1000.0
        max_fz = float(aux["max_fruit_z"])
        loaded = bool(aux["fruit_loaded"])
        passed = bool(
            nan_free
            and loaded
            and int(aux["pinches"]) == 0
            and float(aux["min_bcos"]) >= 0.90
            and tether_peak <= 1e-6
            and min_pz >= 0.80
        )
        r_prox = 3.0 * math.exp(-min_pd_mm / 45.0) - (min_pd_mm / 150.0)
        r_lift = 3.5 * min(1.0, max(0.0, (max_fz - 0.82) / 0.14))
        r_cup = 3.0 * math.exp(-min_cup_mm / 100.0)
        r_loaded = 6.0 if loaded else 0.0
        r_pen = 0.0
        if int(aux["pinches"]) > 0:
            r_pen -= 4.0
        if tether_peak > 1e-6:
            r_pen -= 6.0 + min(4.0, tether_peak / 200.0)
        if min_pz < 0.80 or float(aux["min_bcos"]) < 0.90:
            r_pen -= 6.0
        if not nan_free:
            r_pen -= 10.0
        reward = r_prox + r_lift + r_cup + r_loaded + r_pen
        metrics = {
            "reward": float(reward),
            "passed": passed,
            "fruit_loaded": loaded,
            "min_pinch_dist_mm": round(min_pd_mm, 2),
            "max_fruit_z_m": round(max_fz, 4),
            "tether_peak_n": round(tether_peak, 2),
        }

    return metrics, captured_ckpt


# ---------------- Spawn-Safe Worker State (Compiled Once Per Worker) ----------------
_WORKER_CTX: dict[str, Any] = {}


def _init_es_worker(cfg_payload: dict[str, Any]) -> None:
    """Compile MuJoCo models, base GRU, and state checkpoints ONCE per worker process."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    base_policy = cfg_payload["base_policy"]
    layout = dict(cfg_payload["layout"])
    compiled = ra.compile_recurrent_policy_numpy(base_policy)
    man = compiled._br["manip"]
    base_hw = man["head_w"].copy()
    base_hb = man["head_b"].copy()
    base_enc_w = man["enc_w"].copy()
    base_w_hh = man["w_hh"].copy() if bool(layout.get("adapt_gru_hh", False)) else None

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
    ckpt_step = int(cfg_payload["checkpoint_step"])
    scenarios = list(cfg_payload["scenarios"])
    canon_weight = float(cfg_payload.get("canon_weight", 1.5))

    bundles: list[dict[str, Any]] = []
    ckpts: list[dict[str, Any] | None] = []
    weights: list[float] = []
    for sc in scenarios:
        b = _build_scene_bundle(sc)
        is_can = str(sc.get("name", "")).startswith("canon_")
        weights.append(canon_weight if is_can else 1.0)
        if not bool(sc.get("full_horizon", False)) and ckpt_step > 0:
            _, c = _rollout_scene(b, compiled, start_step=0, capture_at_step=ckpt_step)
            ckpts.append(c)
        else:
            ckpts.append(None)
        bundles.append(b)

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "compiled": compiled,
            "base_hw": base_hw,
            "base_hb": base_hb,
            "base_enc_w": base_enc_w,
            "base_w_hh": base_w_hh,
            "u_torque": u_torque,
            "v_h": v_h,
            "v_enc": v_enc,
            "layout": layout,
            "ckpt_step": ckpt_step,
            "bundles": bundles,
            "ckpts": ckpts,
            "weights": weights,
            "sigma_vec": np.asarray(cfg_payload["sigma_vec"], dtype=np.float32),
        }
    )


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


def _evaluate_full_horizon(
    policy: dict[str, Any],
    *,
    task: str,
    select_seed: int,
    select_trials: int,
    workers: int,
) -> dict[str, Any]:
    """Run full un-checkpointed k=0->T_end canonical + disjoint selection evaluation."""
    if task == "pancake_cooking":
        from rl.distill_domestic_policy import evaluate_domestic_policy_float64

        canon = evaluate_domestic_policy_float64(policy, task="pancake_cooking")
        sel = (
            he.evaluate_heldout(
                policy,
                "pancake_cooking",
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

    if task == "modular_plastic_assembly":
        from rl.distill_assembly_policy import evaluate_assembly_policy

        canon = evaluate_assembly_policy(policy, task="modular_plastic_assembly")
        sel = (
            he.evaluate_heldout(
                policy,
                "modular_plastic_assembly",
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

    # fruit_juicing Stage-1 full-horizon check (0..1070 cup loading on canonical 3 + select)
    compiled = ra.compile_recurrent_policy_numpy(policy)
    c_sc = _build_training_scenarios(
        "fruit_juicing", train_seed=select_seed, num_rand=0, include_canonical=True
    )
    c_pass = 0
    for sc in c_sc:
        b = _build_scene_bundle(sc)
        met, _ = _rollout_scene(b, compiled, start_step=0)
        if bool(met["passed"]):
            c_pass += 1
    s_pass = 0
    if int(select_trials) > 0:
        s_sc = _build_training_scenarios(
            "fruit_juicing",
            train_seed=select_seed,
            num_rand=int(select_trials),
            include_canonical=False,
        )
        for sc in s_sc:
            b = _build_scene_bundle(sc)
            met, _ = _rollout_scene(b, compiled, start_step=0)
            if bool(met["passed"]):
                s_pass += 1
    return {
        "canon_passed": int(c_pass),
        "canon_total": len(c_sc),
        "canon_ok": bool(c_pass == len(c_sc)),
        "sel_passed": int(s_pass),
        "sel_total": int(select_trials),
        "sel_pass_rate": round(float(s_pass) / float(max(1, int(select_trials))), 4),
    }


def finetune_recurrent_es(
    *,
    base_policy_path: Path,
    task: str,
    out_path: Path,
    parity_out_path: Path | None = None,
    quality_label: str | None = None,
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
    adapt_gru_hh: bool = False,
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
    workers: int = 8,
    seed: int = 30,
) -> dict[str, Any]:
    """Run frozen-balance bilateral-SVD torque-space antithetic ARS/NES fine-tuning."""
    if task not in SUPPORTED_ES_TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected {SUPPORTED_ES_TASKS}")
    if bool(adapt_gru_hh) and int(hidden_rank) <= 0:
        raise ValueError("--adapt-gru-hh requires --hidden-rank > 0")

    t0 = time.monotonic()
    base_policy = json.loads(base_policy_path.read_text(encoding="ascii"))
    ra.validate_recurrent_policy_dict(base_policy)

    ckpt_step = 0 if checkpoint_step is None else int(checkpoint_step)
    tr_seed = int(DEFAULT_TRAIN_SEEDS[task]) if train_seed is None else int(train_seed)
    sel_seed = int(DEFAULT_SELECT_SEEDS[task]) if select_seed is None else int(select_seed)

    # Extract orthonormal (126, rank) torque-synergy basis from MuJoCo moment-arm Jacobian.
    sc_list = _build_training_scenarios(
        task, train_seed=tr_seed, num_rand=int(num_train_rand), include_canonical=True
    )
    b0 = _build_scene_bundle(sc_list[0])
    man_idx = [int(i) for i in base_policy["branches"]["manip"]["actuator_indices"]]
    basis_info = pmu.build_manip_torque_synergy_basis(
        b0["model"], rank=int(rank), man_indices=man_idx
    )
    u_torque = basis_info["u_torque"]  # (126, r)

    v_h: np.ndarray | None = None
    v_enc: np.ndarray | None = None
    man_var_h = 1.0
    man_var_e = 1.0
    eff_hr = 0
    eff_er = 0
    if int(hidden_rank) > 0 or int(enc_rank) > 0:
        mb = build_gru_manifold_bases(
            base_policy,
            b0,
            hidden_rank=max(1, int(hidden_rank)) if int(hidden_rank) > 0 else 12,
            enc_rank=max(1, int(enc_rank)) if int(enc_rank) > 0 else 12,
        )
        if int(hidden_rank) > 0:
            v_h = mb["v_h"]
            eff_hr = int(mb["hidden_rank"])
            man_var_h = float(mb["hidden_var_ratio"])
        if int(enc_rank) > 0:
            v_enc = mb["v_enc"]
            eff_er = int(mb["enc_rank"])
            man_var_e = float(mb["enc_var_ratio"])

    man_br = base_policy["branches"]["manip"]
    layout = compute_es_param_layout(
        rank=int(basis_info["rank"]),
        hidden_dim=int(man_br["hidden_dim"]),
        enc_dim=int(man_br["enc_dim"]),
        out_dim=len(man_idx),
        extra_obs_dim=max(0, int(base_policy["obs_dim"]) - 1515),
        adapt_extra_enc=bool(adapt_extra_enc and int(base_policy["obs_dim"]) > 1515),
        adapt_gru_hh=bool(adapt_gru_hh),
        project_bias=bool(project_bias),
        hidden_rank=eff_hr,
        enc_rank=eff_er,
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
        sigma_vec[n_z + n_b + n_enc :] = np.float32(sigma_hh)

    theta = np.zeros((layout["total_dim"],), dtype=np.float32)
    mom = np.zeros_like(theta)

    # Baseline full-horizon evaluation at gen 0.
    best_eval = _evaluate_full_horizon(
        base_policy,
        task=task,
        select_seed=sel_seed,
        select_trials=int(select_trials),
        workers=int(workers),
    )
    best_theta = theta.copy()
    best_rank = (
        1 if best_eval["canon_ok"] else 0,
        int(best_eval["canon_passed"]) + int(best_eval["sel_passed"]),
        int(best_eval["sel_passed"]),
        float("-inf") if (best_eval["canon_passed"] + best_eval["sel_passed"]) == 0 else float("inf"),
    )
    canon_indices = [i for i, sc in enumerate(sc_list) if str(sc.get("name", "")).startswith("canon_")]
    rand_indices = [i for i, sc in enumerate(sc_list) if not str(sc.get("name", "")).startswith("canon_")]
    eff_batch_rand = (
        min(len(rand_indices), int(train_batch_rand))
        if int(train_batch_rand) > 0
        else len(rand_indices)
    )
    print(
        f"[es:{task}] base rank={basis_info['rank']}(v={basis_info['explained_variance_ratio']:.3f}) "
        f"hr={eff_hr}(v={man_var_h:.3f}) er={eff_er}(v={man_var_e:.3f}) dim={layout['total_dim']} "
        f"pool={len(sc_list)}(batch={len(canon_indices)}+{eff_batch_rand}) ckpt={ckpt_step} | "
        f"gen 0/{generations} canon={best_eval['canon_passed']}/{best_eval['canon_total']} "
        f"sel={best_eval['sel_passed']}/{best_eval['sel_total']}",
        flush=True,
    )

    worker_cfg = {
        "base_policy": base_policy,
        "u_torque": u_torque,
        "v_h": v_h,
        "v_enc": v_enc,
        "layout": layout,
        "checkpoint_step": ckpt_step,
        "scenarios": sc_list,
        "canon_weight": float(canon_weight),
        "sigma_vec": sigma_vec,
    }

    gen_logs: list[dict[str, Any]] = []
    ctx = multiprocessing.get_context("spawn")
    use_pool = int(workers) > 1 and int(num_pairs) > 1
    ex: ProcessPoolExecutor | None = None
    if use_pool:
        ex = ProcessPoolExecutor(
            max_workers=min(int(workers), int(num_pairs)),
            mp_context=ctx,
            initializer=_init_es_worker,
            initargs=(worker_cfg,),
        )
    else:
        _init_es_worker(worker_cfg)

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
            if ex is not None:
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
                        policy_quality=quality_label,
                        es_metadata={
                            "algorithm": "frozen_balance_bilateral_svd_ars_es",
                            "generation": g_idx + 1,
                            "candidate_kind": cand_tag,
                            "rank": int(basis_info["rank"]),
                            "hidden_rank": eff_hr,
                            "enc_rank": eff_er,
                            "adapt_gru_hh": bool(adapt_gru_hh),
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
                        select_seed=sel_seed,
                        select_trials=int(select_trials),
                        workers=int(workers),
                    )
                    if best_gen_ev is None or (
                        int(ev["canon_ok"]),
                        int(ev["canon_passed"]) + int(ev["sel_passed"]),
                        int(ev["sel_passed"]),
                    ) > (
                        int(best_gen_ev["canon_ok"]),
                        int(best_gen_ev["canon_passed"]) + int(best_gen_ev["sel_passed"]),
                        int(best_gen_ev["sel_passed"]),
                    ):
                        best_gen_ev = ev
                    c_rank = (
                        1 if ev["canon_ok"] else 0,
                        int(ev["canon_passed"]) + int(ev["sel_passed"]),
                        int(ev["sel_passed"]),
                        float(cand_fit),
                    )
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
                print(
                    f"[es:{task}] gen {g_idx + 1}/{generations} mean={mean_fit:.3f} max={max_fit:.3f} "
                    f"tr_max={max_tr_pass}/{len(active_scene_idx)} | FULL canon={best_gen_ev['canon_passed']}/{best_gen_ev['canon_total']} "
                    f"sel={best_gen_ev['sel_passed']}/{best_gen_ev['sel_total']} {'*BEST*' if gen_improved else ''} "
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

    final_pol = fold_manip_es_delta_into_policy(
        base_policy,
        best_theta,
        u_torque,
        layout,
        v_h=v_h,
        v_enc=v_enc,
        policy_quality=quality_label,
        es_metadata={
            "algorithm": "frozen_balance_bilateral_svd_ars_es",
            "generations_completed": len(gen_logs),
            "rank": int(basis_info["rank"]),
            "hidden_rank": eff_hr,
            "enc_rank": eff_er,
            "adapt_gru_hh": bool(adapt_gru_hh),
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
        "--adapt-gru-hh",
        action="store_true",
        help="Adapt low-rank bilateral manip gru_w_hh recurrent matrix (requires --hidden-rank > 0)",
    )
    parser.add_argument("--no-project-bias", action="store_true")
    parser.add_argument("--lr", type=float, default=0.35)
    parser.add_argument("--lr-decay", type=float, default=0.985)
    parser.add_argument("--anchor-coef", type=float, default=0.005)
    parser.add_argument("--checkpoint-step", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--num-train-rand", type=int, default=21)
    parser.add_argument("--train-batch-rand", type=int, default=6)
    parser.add_argument("--canon-weight", type=float, default=1.5)
    parser.add_argument("--select-seed", type=int, default=None)
    parser.add_argument("--select-trials", type=int, default=12)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--early-stop-sel", type=int, default=11)
    parser.add_argument("--recenter-on-best", action="store_true")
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
        adapt_gru_hh=bool(args.adapt_gru_hh),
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
        workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
