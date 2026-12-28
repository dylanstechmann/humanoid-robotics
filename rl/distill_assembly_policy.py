#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Decoupled-branch F0-weighted DART/DAgger distillation for Milestone 23 tasks.

Distills deterministic floating-base 416-muscle Milestone 23 QP teachers
(``UnweldedModularAssemblyController`` and ``UnweldedSaplingPlantingController``)
into self-contained pure-ASCII ``humanoid-robotics/anthro-assembly-policy/1``
JSON neural policies (``1531 -> 416``) with live ``SafetyHarnessRig`` enforcement
and paired float32 stdlib-vs-NumPy inference parity fixtures.

Supports ``--arch decoupled`` (default, 290-muscle Leg+Trunk balance branch +
126-muscle Arm+Hand manipulation branch packed block-diagonally into standard
``[320, 320]`` JSON layers for zero inter-branch gradient cross-talk and
``< 5e-6`` float32 parity) as well as standard ``--arch mlp``.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import decoupled_actor as da  # noqa: E402
from rl import physics_ml_utils as pmu  # noqa: E402
from rl import recurrent_actor as ra  # noqa: E402
from rl.assembly_env import (  # noqa: E402
    ASSEMBLY_OBS_DIM,
    SUPPORTED_ASSEMBLY_TASKS,
    build_assembly_policy_dict,
    extract_assembly_obs,
    verify_assembly_policy_parity,
)
from rl.distill_qp_policy import (  # noqa: E402
    _NumpyAdamMLP,
    compute_f0_loss_weights,
)
from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    OBS_CLIP_DEFAULT,
    encode_f32_b64,
    write_json_ascii,
)
from tools.anthro import (  # noqa: E402
    compose_anthro_scene,
    env_covering_suite as ecs,
    modular_plastic_assembly_qp as mpa,
    safety_harness_rig as shr,
    sapling_planting_qp as spp,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)


@functools.lru_cache(maxsize=1)
def _get_manip_muscle_indices() -> tuple[int, ...]:
    """Return cached 126 manipulation-branch actuator indices."""
    return da.load_muscle_branch_partition()[1]


def _sync_teacher_aprev(teacher: Any, ctrl: np.ndarray) -> None:
    """Sync teacher internal action memory to executed ctrl without clobbering leg/arm masks."""
    c = np.clip(ctrl[:ACTION_DIM], 0.0, 1.0)
    for attr in ("stage1", "stage2", "pin_stage", "bm_stage"):
        st = getattr(teacher, attr, None)
        if st is None:
            continue
        sb = getattr(st, "stand_balance", None)
        if sb is not None and hasattr(sb, "_a_prev"):
            leg_m = getattr(st, "_leg_musc", None)
            if leg_m is not None:
                sb._a_prev[leg_m] = c[leg_m]
            else:
                sb._a_prev[:ACTION_DIM] = c
        ctrl_obj = getattr(st, "controller", None)
        if ctrl_obj is not None and hasattr(ctrl_obj, "_a_prev"):
            ctrl_obj._a_prev[:ACTION_DIM] = c
        if hasattr(st, "ap"):
            st.ap[:ACTION_DIM] = c
    if hasattr(teacher, "s2_balance") and teacher.s2_balance is not None:
        teacher.s2_balance._a_prev[:ACTION_DIM] = c


def _step_assembly_episode(
    *,
    task: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    monitor: shr.SafetyRigMonitor,
    compiled: Any | None,
    teacher: Any | None,
    beta: float,
    total_steps: int,
    gravity_g: float = 1.0,
    covering: str = "elastomer_rubber",
    include_pin_stage: bool = False,
    push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_start_s: float = 0.0,
    push_duration_s: float = 0.0,
    dart_action_sigma: float = 0.0,
    dart_push_n: float = 0.0,
    rescue_tilt_deg: float = 0.0,
    rescue_steps: int = 35,
    rng: np.random.Generator | None = None,
    collect: bool = False,
    stage1_compiled: Any | None = None,
    handoff_step: int | None = None,
    collect_range: tuple[int, int] | None = None,
    stop_step: int | None = None,
    stage1_end_jitter_sigma: float = 0.0,
    pinch_window_weight: float = 1.0,
    dock_window_weight: float = 1.0,
    handoff_weight: float = 1.0,
    stage2_man_ema_alpha: float = 1.0,
) -> dict[str, Any]:
    """Run one Milestone 23 episode (teacher/DAgger collection, hybrid, or pure zero-QP eval)."""
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    dt_sub = float(model.opt.timestep)
    frame_skip = 5
    dt_ctrl = dt_sub * frame_skip
    wb_z = compose_anthro_scene.WORKBENCH_SURFACE_Z
    init_pz = float(data.body(pelvis_id).xpos[2])

    push_vec = np.asarray(push_force_n, dtype=np.float64)
    has_push = bool(float(wqp._det_norm(push_vec)) > 1e-6 and float(push_duration_s) > 0.0)
    push_t0 = float(push_start_s)
    push_t1 = push_t0 + float(push_duration_s)

    from rl import neural_obs as _nobs_dart

    dart_pushes: list[tuple[int, int, np.ndarray]] = []
    # Sapling Stage-1 (k < handoff_step) has zero pushes in heldout_eval,
    # so avoid slamming the robot with lateral forces mid-pinch during Stage-1 collection.
    offworld_dart = abs(float(gravity_g) - 1.0) > 1e-3
    sapling_s1_only = bool(
        task == "sapling_planting"
        and stop_step is not None
        and int(stop_step)
        <= _nobs_dart.default_sapling_planting_handoff_step(gravity_g=gravity_g)
    )
    if float(dart_push_n) > 1e-6 and rng is not None and (offworld_dart or not sapling_s1_only):
        p_lo = int(handoff_step) + 10 if (stage1_compiled is not None and handoff_step is not None) else (35 if offworld_dart else 45)
        p_stride = 160 if offworld_dart else 150
        p_end = int(stop_step) - 50 if (sapling_s1_only and stop_step is not None) else (int(total_steps) - 70)
        for p_start in range(p_lo, max(p_lo + 1, p_end), p_stride):
            s0 = max(20, p_start + int(rng.integers(-18, 19)))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(0.55 * float(dart_push_n), float(dart_push_n)))
            dart_pushes.append(
                (s0, s0 + 12, np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0], dtype=np.float64))
            )

    if task == "modular_plastic_assembly":
        primary_bid = int(model.body(mpa.PANEL_BODY_NAME).id)
        target_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, mpa.JIG_SLOT_SITE))
    else:
        primary_bid = int(model.body(spp.SAPLING_BODY_NAME).id)
        target_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, spp.PLANTER_CAVITY_SITE))
        tamp_l_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_L_GEOM))
        tamp_r_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_R_GEOM))
        pot_gids = spp.sapling_pot_geom_ids(model)
        hand_bids = frozenset(
            int(model.body(nm).id)
            for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )

    target_xyz = data.site_xpos[target_sid].copy()
    obj_z0 = float(data.body(primary_bid).xpos[2])
    fbuf = np.zeros(6, dtype=np.float64)

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    weight_list: list[float] = []
    s2_ema_a = float(stage2_man_ema_alpha)
    use_s2_man_ema = bool(stage1_compiled is not None and 0.0 < s2_ema_a < 1.0)
    s2_man_idx: list[int] = list(_get_manip_muscle_indices()) if use_s2_man_ema else []
    s2_man_ema_buf: np.ndarray | None = None
    ra.reset_any_policy_numpy(compiled)
    ra.reset_any_policy_numpy(stage1_compiled)
    rescue_rem = 0
    effective_stop = (
        min(int(total_steps), int(stop_step)) if stop_step is not None else int(total_steps)
    )
    c_lo, c_hi = collect_range if collect_range is not None else (0, int(total_steps))
    max_lift_mm = 0.0
    floor_drop = False
    min_pz = init_pz
    min_s2_pz = init_pz
    max_tilt = 0.0
    from rl import neural_obs

    tamp_l = 0
    tamp_r = 0
    peak_rb_n = 0.0
    peak_tamp_n = 0.0
    nan_free = True
    s1_steps_ref = (
        neural_obs.default_sapling_planting_handoff_step(gravity_g=gravity_g)
        if task == "sapling_planting"
        else int(total_steps)
    )

    for k in range(effective_stop):
        prog = float(k) / float(max(1, int(total_steps) - 1))
        pz = float(data.body(pelvis_id).xpos[2])
        tilt_norm = sbq.compute_pelvis_tilt_deg(data, pelvis_id) / 45.0
        obs = extract_assembly_obs(
            model,
            data,
            task=task,
            primary_bid=primary_bid,
            target_xyz=target_xyz,
            monitor=monitor,
            secondary_metric=(pz, tilt_norm),
            gravity_g=gravity_g,
            progress_norm=prog,
        )

        in_frozen_s1 = bool(
            stage1_compiled is not None
            and handoff_step is not None
            and k < int(handoff_step)
        )
        u_teacher: np.ndarray | None = None
        if in_frozen_s1:
            ctrl = np.clip(
                np.asarray(ra.step_any_policy_numpy(stage1_compiled, obs), dtype=np.float64),
                0.0,
                1.0,
            )
            if use_s2_man_ema:
                s2_man_ema_buf = ctrl.copy()
            if (
                float(stage1_end_jitter_sigma) > 0.0
                and rng is not None
                and handoff_step is not None
                and k >= int(handoff_step) - 50
            ):
                ctrl = np.clip(
                    ctrl + rng.normal(0.0, float(stage1_end_jitter_sigma), size=ACTION_DIM),
                    0.0,
                    1.0,
                )
        else:
            if (
                stage1_compiled is not None
                and handoff_step is not None
                and k == int(handoff_step)
            ):
                ra.reset_any_policy_numpy(compiled)
                rescue_rem = 0

            if teacher is not None:
                u_teacher, _ = teacher.compute_ctrl(model, data, ctrl_step=k, dt_ctrl=dt_ctrl)
                u_teacher = np.clip(np.asarray(u_teacher, dtype=np.float64), 0.0, 1.0)
                if use_s2_man_ema and s2_man_idx:
                    u_t_raw = u_teacher
                    if s2_man_ema_buf is None:
                        s2_man_ema_buf = u_t_raw.copy()
                    else:
                        s2_man_ema_buf = (1.0 - s2_ema_a) * s2_man_ema_buf + s2_ema_a * u_t_raw
                    u_teacher = u_t_raw.copy()
                    u_teacher[s2_man_idx] = s2_man_ema_buf[s2_man_idx]

            u_policy: np.ndarray | None = None
            if compiled is not None:
                u_policy = np.clip(
                    np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float64),
                    0.0,
                    1.0,
                )

            if u_teacher is not None and u_policy is not None:
                if float(beta) >= 1.0:
                    ctrl = u_teacher.copy()
                else:
                    tilt_now = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
                    if (
                        float(rescue_tilt_deg) > 0.0
                        and rescue_rem <= 0
                        and (tilt_now > float(rescue_tilt_deg) or pz < 0.85)
                    ):
                        rescue_rem = max(1, int(rescue_steps))
                    if rescue_rem > 0:
                        ctrl = u_teacher.copy()
                        rescue_rem -= 1
                    elif float(beta) <= 0.0:
                        ctrl = u_policy.copy()
                    else:
                        # Smooth convex DAgger blending (zero 100 Hz Bernoulli chatter).
                        ctrl = np.clip(
                            float(beta) * u_teacher + (1.0 - float(beta)) * u_policy,
                            0.0,
                            1.0,
                        )
            elif u_teacher is not None:
                ctrl = u_teacher.copy()
            elif u_policy is not None:
                ctrl = u_policy.copy()
            else:
                ctrl = np.full(ACTION_DIM, 0.05, dtype=np.float64)

            if float(dart_action_sigma) > 0.0 and rng is not None and u_teacher is not None:
                ctrl = np.clip(
                    ctrl + rng.normal(0.0, float(dart_action_sigma), size=ACTION_DIM),
                    0.0,
                    1.0,
                )

            offworld_step = abs(float(gravity_g) - 1.0) > 1e-6
            in_env_collect = True
            if offworld_step:
                tilt_c = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
                teth_c = float(monitor.last_step.get("tether_tension_n", 0.0) or 0.0)
                in_env_collect = bool(
                    math.isfinite(pz)
                    and math.isfinite(tilt_c)
                    and pz >= 0.78
                    and tilt_c <= 20.0
                    and teth_c <= 15.0
                )
            if collect and u_teacher is not None and c_lo <= k < c_hi and in_env_collect:
                obs_list.append(obs)
                act_list.append(u_teacher.astype(np.float32))
                step_w = 1.0
                if task == "modular_plastic_assembly" and float(dock_window_weight) > 1.0:
                    # Emphasize bimanual pinch-lift and precision dock/lower/release
                    # on man_branch only via branch-split BPTT while keeping bal_branch = 1.0x!
                    m_scale = float(total_steps) / 1093.0
                    k_lo1 = int(round(220.0 * m_scale))
                    k_mid = int(round(460.0 * m_scale))
                    k_hi1 = int(round(860.0 * m_scale))
                    if k_mid <= k < k_hi1:
                        step_w = float(dock_window_weight)
                    elif k_lo1 <= k < k_mid:
                        step_w = max(1.0, 0.70 * float(dock_window_weight))
                elif (
                    task == "sapling_planting"
                    and float(pinch_window_weight) > 1.0
                    and k < s1_steps_ref
                ):
                    s1_scale = float(s1_steps_ref) / 1070.0
                    p_lo = int(round(160.0 * s1_scale))
                    p_hi = int(round(610.0 * s1_scale))
                    p_rel = int(round(850.0 * s1_scale))
                    if p_lo <= k < p_hi:
                        step_w = float(pinch_window_weight)
                    elif p_rel <= k < s1_steps_ref:
                        step_w = max(1.0, 0.75 * float(pinch_window_weight))
                elif (
                    task == "sapling_planting"
                    and handoff_step is not None
                    and k >= int(handoff_step)
                    and float(handoff_weight) > 1.0
                ):
                    s2_loc = k - int(handoff_step)
                    if s2_loc < 45:
                        step_w = float(handoff_weight)
                    elif s2_loc < 420:
                        step_w = max(1.0, 0.85 * float(handoff_weight))
                    elif s2_loc < 560:
                        step_w = max(1.0, 0.60 * float(handoff_weight))
                weight_list.append(float(step_w))

            if teacher is not None and (
                (u_policy is not None and float(beta) < 1.0)
                or (float(dart_action_sigma) > 0.0 and rng is not None)
            ):
                _sync_teacher_aprev(teacher, ctrl)

        dp_vec = None
        if not in_frozen_s1:
            for s0, s1, pv in dart_pushes:
                if s0 <= k < s1:
                    dp_vec = pv
                    break

        data.ctrl[:ACTION_DIM] = ctrl
        in_s2 = bool(task == "sapling_planting" and k >= s1_steps_ref)
        for _ in range(frame_skip):
            t_now = float(data.time)
            if has_push and push_t0 <= t_now < push_t1:
                data.xfrc_applied[torso_id, :3] = push_vec
            elif dp_vec is not None:
                data.xfrc_applied[torso_id, :3] = dp_vec
            else:
                data.xfrc_applied[torso_id, :3] = 0.0
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)

            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                nan_free = False
                break
            pz_s = float(data.body(pelvis_id).xpos[2])
            if pz_s < min_pz:
                min_pz = pz_s
            if in_s2 and pz_s < min_s2_pz:
                min_s2_pz = pz_s
            t_deg = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
            if t_deg > max_tilt:
                max_tilt = t_deg

            p_pos = data.body(primary_bid).xpos
            lift_mm = (float(p_pos[2]) - obj_z0) * 1000.0
            if lift_mm > max_lift_mm:
                max_lift_mm = lift_mm
            if float(p_pos[2]) < wb_z - 0.12:
                floor_drop = True

            if task == "sapling_planting":
                rbf = 0.0
                tf = 0.0
                for ci in range(int(data.ncon)):
                    con = data.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                    if (g1 in pot_gids and b2 in hand_bids) or (g2 in pot_gids and b1 in hand_bids):
                        mujoco.mj_contactForce(model, data, ci, fbuf)
                        rbf += float(wqp._det_norm(fbuf[:3]))
                    if in_s2 and ((g1 == tamp_l_gid and b2 in hand_bids) or (g2 == tamp_l_gid and b1 in hand_bids)):
                        mujoco.mj_contactForce(model, data, ci, fbuf)
                        fn = float(wqp._det_norm(fbuf[:3]))
                        if fn > 0.5:
                            tamp_l += 1
                            tf += fn
                    if in_s2 and ((g1 == tamp_r_gid and b2 in hand_bids) or (g2 == tamp_r_gid and b1 in hand_bids)):
                        mujoco.mj_contactForce(model, data, ci, fbuf)
                        fn = float(wqp._det_norm(fbuf[:3]))
                        if fn > 0.5:
                            tamp_r += 1
                            tf += fn
                if rbf > peak_rb_n:
                    peak_rb_n = rbf
                if tf > peak_tamp_n:
                    peak_tamp_n = tf

        if not nan_free or (collect and min_pz < 0.62):
            break
        if collect and abs(float(gravity_g) - 1.0) > 1e-6 and (min_pz < 0.72 or max_tilt > 26.0):
            break
        if collect and in_frozen_s1:
            pz_chk = float(data.body(pelvis_id).xpos[2])
            t_chk = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
            if pz_chk < 0.80 or t_chk > 18.0:
                break

    rs = monitor.summary()
    obj_end = data.body(primary_bid).xpos.copy()
    obj_up = float(data.body(primary_bid).xmat.reshape(3, 3)[2, 2]) if nan_free else 0.0
    xy_err_mm = (
        math.hypot(float(obj_end[0] - target_xyz[0]), float(obj_end[1] - target_xyz[1])) * 1000.0
        if nan_free
        else 999.0
    )
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id) if nan_free else 999.0
    peak_tether = float(rs["tether_peak_tension_n"])
    non_rub = int(rs["non_rubber_floor_contacts"])

    if task == "modular_plastic_assembly":
        z_err_mm = abs(float(obj_end[2]) - wb_z) * 1000.0 if nan_free else 999.0
        passed = bool(
            nan_free
            and not floor_drop
            and max_lift_mm >= 50.0
            and xy_err_mm <= 8.0
            and z_err_mm <= 15.0
            and obj_up >= 0.97
            and min_pz >= 0.78
            and end_tilt <= 8.5
            and peak_tether <= 1.0
            and (covering != "elastomer_rubber" or non_rub == 0)
        )
    else:
        z_err_mm = (
            abs(float(obj_end[2]) - (wb_z + spp.PLANTER_BASE_THICKNESS_M)) * 1000.0
            if nan_free
            else 999.0
        )
        crouch_mm = max(0.0, (init_pz - min_s2_pz) * 1000.0)
        rec_mm = abs(float(data.body(pelvis_id).xpos[2]) - init_pz) * 1000.0 if nan_free else 999.0
        passed = bool(
            nan_free
            and not floor_drop
            and max_lift_mm >= 50.0
            and xy_err_mm <= 36.0
            and z_err_mm <= 18.0
            and obj_up >= 0.96
            and peak_rb_n <= 85.0
            and tamp_l > 0
            and tamp_r > 0
            and peak_tamp_n <= 80.0
            and crouch_mm >= 12.0
            and rec_mm <= 22.0
            and min_pz >= 0.78
            and end_tilt <= 8.5
            and peak_tether <= 1.0
            and (covering != "elastomer_rubber" or non_rub == 0)
        )

    out: dict[str, Any] = {
        "passed": passed,
        "nan_free": nan_free,
        "xy_err_mm": round(xy_err_mm, 3),
        "z_err_mm": round(z_err_mm, 3),
        "upright_cos": round(obj_up, 5),
        "max_lift_mm": round(max_lift_mm, 2),
        "min_pelvis_z_m": round(min_pz, 5),
        "end_pelvis_tilt_deg": round(end_tilt, 3),
        "peak_tether_tension_n": round(peak_tether, 3),
        "non_rubber_floor_contacts": non_rub,
        "steps_executed": len(obs_list) if collect else int(total_steps),
    }
    if task == "sapling_planting":
        out["tamp_l"] = int(tamp_l)
        out["tamp_r"] = int(tamp_r)
        out["peak_rb_n"] = round(peak_rb_n, 2)
        out["crouch_mm"] = round(max(0.0, (init_pz - min_s2_pz) * 1000.0), 2)
    if collect:
        out["obs"] = (
            np.stack(obs_list, axis=0) if obs_list else np.zeros((0, ASSEMBLY_OBS_DIM), dtype=np.float32)
        )
        out["act"] = (
            np.stack(act_list, axis=0) if act_list else np.zeros((0, ACTION_DIM), dtype=np.float32)
        )
        out["step_weights"] = (
            np.asarray(weight_list, dtype=np.float32)
            if weight_list
            else np.zeros((0,), dtype=np.float32)
        )
    return out


def _sapling_stage1_clean_seated(
    res: dict[str, Any], *, covering: str = "elastomer_rubber"
) -> bool:
    """Return True iff a Stage-1 sapling_planting rollout cleanly lifted & seated upright."""
    return bool(
        res.get("nan_free", False)
        and float(res.get("max_lift_mm", 0.0)) >= 50.0
        and float(res.get("xy_err_mm", 999.0)) <= 36.0
        and float(res.get("z_err_mm", 999.0)) <= 18.0
        and float(res.get("upright_cos", 0.0)) >= 0.96
        and float(res.get("peak_rb_n", 999.0)) <= 85.0
        and float(res.get("peak_tether_tension_n", 999.0)) <= 1.0
        and (
            covering != "elastomer_rubber"
            or int(res.get("non_rubber_floor_contacts", 0)) == 0
        )
    )


def _collect_worker(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    task = str(payload["task"])
    ep_seed = int(payload["seed"])
    beta = float(payload["beta"])
    policy_dict = payload["policy_dict"]
    gravity_g = float(payload["gravity_g"])
    covering = str(payload["covering"])
    dx_m = float(payload["dx_m"])
    dy_m = float(payload["dy_m"])
    mass_scale = float(payload["mass_scale"])
    dart_sigma = float(payload["dart_sigma"])
    dart_push_n = float(payload["dart_push_n"])
    rescue_tilt_deg = float(payload.get("rescue_tilt_deg", 0.0))
    rescue_steps = int(payload.get("rescue_steps", 35))
    use_pose_fb = bool(payload.get("use_initial_pose_feedback", True))
    push_force_n = tuple(float(v) for v in payload.get("push_force_n", (0.0, 0.0, 0.0)))
    push_start_s = float(payload.get("push_start_s", 0.0))
    push_duration_s = float(payload.get("push_duration_s", 0.0))
    max_steps = int(payload["max_steps"])
    stage1_policy_dict = payload.get("stage1_policy_dict")
    handoff_step = payload.get("handoff_step")
    collect_range = payload.get("collect_range")
    stop_step = payload.get("stop_step")
    stage1_end_jitter_sigma = float(payload.get("stage1_end_jitter_sigma", 0.0))
    pinch_window_weight = float(payload.get("pinch_window_weight", 1.0))
    dock_window_weight = float(payload.get("dock_window_weight", 1.0))
    handoff_weight = float(payload.get("handoff_weight", 1.0))
    stage2_man_ema_alpha = float(payload.get("stage2_man_ema_alpha", 1.0))
    stage2_high_clearance = bool(payload.get("stage2_high_clearance", False))
    stage1_squeeze_n = payload.get("stage1_squeeze_n")
    stage1_lift_height_m = payload.get("stage1_lift_height_m")
    stage1_reactive_grasp = bool(payload.get("stage1_reactive_grasp", True))
    best_of_teacher_s1 = bool(payload.get("best_of_teacher_s1", False))
    sapling_scene_layout = str(
        payload.get("sapling_scene_layout", spp.DEFAULT_SAPLING_SCENE_LAYOUT)
    )
    sapling_teacher_profile = spp.resolve_sapling_teacher_profile(
        str(
            payload.get(
                "sapling_teacher_profile", spp.DEFAULT_SAPLING_TEACHER_PROFILE
            )
        )
    )
    modular_teacher_profile = mpa.resolve_modular_teacher_profile(
        str(
            payload.get(
                "modular_teacher_profile", mpa.DEFAULT_MODULAR_TEACHER_PROFILE
            )
        )
    )

    compiled = ra.compile_any_policy_numpy(policy_dict) if policy_dict is not None else None
    stage1_compiled = (
        ra.compile_any_policy_numpy(stage1_policy_dict)
        if stage1_policy_dict is not None
        else None
    )

    if task == "modular_plastic_assembly":
        rng = np.random.default_rng(ep_seed)
        spec, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=gravity_g,
            covering=covering,
            panel_mass_kg=mpa.PANEL_DEFAULT_MASS_KG * mass_scale,
            panel_dx_m=dx_m,
            panel_dy_m=dy_m,
            include_pin_stage=False,
            lod="lod0",
        )
        m = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(m, covering=covering, gravity_g=gravity_g)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        rig_cfg = shr.SafetyHarnessConfig(
            enable_tether=True, tether_slack_m=0.28, court_protection=True, court_covering=covering, gravity_g=gravity_g
        )
        mon = shr.SafetyRigMonitor(m, rig_cfg)
        mon.reset()
        teacher = mpa.UnweldedModularAssemblyController(
            m,
            wqp.build_coupling_topology(),
            data_ref=d,
            covering=covering,
            gravity_g=gravity_g,
            include_pin_stage=False,
            use_initial_pose_feedback=use_pose_fb,
            teacher_profile=modular_teacher_profile,
        )
        teacher.reset(0.05, 0.0, data=d)
        steps = min(max_steps, int(teacher.total_steps) + 40)
        res = _step_assembly_episode(
            task=task,
            model=m,
            data=d,
            monitor=mon,
            compiled=compiled,
            teacher=teacher,
            beta=beta,
            total_steps=steps,
            gravity_g=gravity_g,
            covering=covering,
            push_force_n=push_force_n,
            push_start_s=push_start_s,
            push_duration_s=push_duration_s,
            dart_action_sigma=dart_sigma,
            dart_push_n=dart_push_n,
            rescue_tilt_deg=rescue_tilt_deg,
            rescue_steps=rescue_steps,
            rng=rng,
            collect=True,
            stage1_compiled=stage1_compiled,
            handoff_step=(int(handoff_step) if handoff_step is not None else None),
            collect_range=(
                (int(collect_range[0]), int(collect_range[1]))
                if collect_range is not None
                else None
            ),
            stop_step=(int(stop_step) if stop_step is not None else None),
            stage1_end_jitter_sigma=stage1_end_jitter_sigma,
            pinch_window_weight=pinch_window_weight,
            dock_window_weight=dock_window_weight,
            handoff_weight=handoff_weight,
            stage2_man_ema_alpha=stage2_man_ema_alpha,
        )
        obs = res.pop("obs")
        act = res.pop("act")
        return obs, act, res

    # sapling_planting: optionally try best-of-mode teacher configs for pure Stage-1 demos
    # (fb=False primary -> fb=True fallback -> gentle squeeze=15 N fallback), keeping the
    # first verified clean upright cavity seating (covers ~11/12 of the unseen envelope).
    spec, _ = spp.build_sapling_planting_scene_spec(
        gravity_g=gravity_g,
        covering=covering,
        sapling_mass_scale=mass_scale,
        sapling_dx_m=dx_m,
        sapling_dy_m=dy_m,
        scene_layout=sapling_scene_layout,
        lod="lod0",
    )
    m = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(m, covering=covering, gravity_g=gravity_g)
    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.30,
        court_protection=True,
        court_covering=covering,
        gravity_g=gravity_g,
    )
    topo = wqp.build_coupling_topology()
    if best_of_teacher_s1 and beta >= 0.99 and stage1_compiled is None:
        raw_attempts: list[tuple[bool, float | None]] = [
            (bool(use_pose_fb), float(stage1_squeeze_n) if stage1_squeeze_n is not None else None),
            (not bool(use_pose_fb), float(stage1_squeeze_n) if stage1_squeeze_n is not None else None),
            (False, 15.0),
        ]
        attempts: list[tuple[bool, float | None]] = []
        for att in raw_attempts:
            if att not in attempts:
                attempts.append(att)
    else:
        attempts = [
            (bool(use_pose_fb), float(stage1_squeeze_n) if stage1_squeeze_n is not None else None)
        ]

    best_out: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None
    best_rank = (-1, -1e9)
    for att_idx, (att_fb, att_sq) in enumerate(attempts):
        rng = np.random.default_rng(ep_seed + att_idx * 7919)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        mon = shr.SafetyRigMonitor(m, rig_cfg)
        mon.reset()
        teacher = spp.UnweldedSaplingPlantingController(
            m,
            topo,
            data_ref=d,
            covering=covering,
            gravity_g=gravity_g,
            use_initial_pose_feedback=att_fb,
            stage2_high_clearance=stage2_high_clearance,
            stage1_squeeze_n=att_sq,
            stage1_lift_height_m=(
                float(stage1_lift_height_m) if stage1_lift_height_m is not None else None
            ),
            stage1_reactive_grasp=stage1_reactive_grasp,
            teacher_profile=sapling_teacher_profile,
        )
        teacher.reset(0.05, 0.0)
        steps = min(max_steps, int(teacher.total_steps) + 30)
        res = _step_assembly_episode(
            task=task,
            model=m,
            data=d,
            monitor=mon,
            compiled=compiled,
            teacher=teacher,
            beta=beta,
            total_steps=steps,
            gravity_g=gravity_g,
            covering=covering,
            push_force_n=push_force_n,
            push_start_s=push_start_s,
            push_duration_s=push_duration_s,
            dart_action_sigma=dart_sigma,
            dart_push_n=dart_push_n,
            rescue_tilt_deg=rescue_tilt_deg,
            rescue_steps=rescue_steps,
            rng=rng,
            collect=True,
            stage1_compiled=stage1_compiled,
            handoff_step=(int(handoff_step) if handoff_step is not None else None),
            collect_range=(
                (int(collect_range[0]), int(collect_range[1]))
                if collect_range is not None
                else None
            ),
            stop_step=(int(stop_step) if stop_step is not None else None),
            stage1_end_jitter_sigma=stage1_end_jitter_sigma,
            pinch_window_weight=pinch_window_weight,
            dock_window_weight=dock_window_weight,
            handoff_weight=handoff_weight,
            stage2_man_ema_alpha=stage2_man_ema_alpha,
        )
        obs = res.pop("obs")
        act = res.pop("act")
        clean_ok = _sapling_stage1_clean_seated(res, covering=covering)
        res["s1_clean_seated"] = bool(clean_ok)
        res["s1_teacher_attempt"] = int(att_idx)
        res["s1_teacher_fb"] = bool(att_fb)
        res["s1_teacher_squeeze_n"] = att_sq
        rank = (
            1 if clean_ok else 0,
            float(res.get("max_lift_mm", 0.0)) - float(res.get("xy_err_mm", 999.0)),
        )
        if best_out is None or rank > best_rank:
            best_rank = rank
            best_out = (obs, act, res)
        if clean_ok:
            break
    assert best_out is not None
    return best_out


def evaluate_assembly_policy(
    policy: dict[str, Any],
    *,
    task: str,
    gravity_g: float | None = None,
    covering: str | None = None,
) -> dict[str, Any]:
    """Run independent pure zero-QP float64 CPU multi-trial evaluation for an M23/M24/M36 policy."""
    from rl import heldout_eval as he, neural_obs

    compiled = ra.compile_any_policy_numpy(policy)
    trials: dict[str, dict[str, Any]] = {}
    passed_count = 0
    tm = (policy.get("training_metadata") or {}) if isinstance(policy, dict) else {}
    g_val = float(gravity_g) if gravity_g is not None else float(tm.get("gravity_g", 1.0))
    cov_val = (
        str(covering)
        if covering is not None
        else (
            str(tm["covering"])
            if isinstance(tm, dict) and tm.get("covering")
            else he.default_assembly_covering_for_gravity(g_val)
        )
    )
    offworld = abs(g_val - 1.0) > 1e-6

    if task == "modular_plastic_assembly":
        if offworld:
            cp = (12.0, 0.0, 0.0) if g_val < 0.25 else (20.0, 0.0, 0.0)
            ct = 8.0 if g_val < 0.25 else 7.5
            eval_specs = (
                ("nominal_offworld", g_val, cov_val, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
                ("heavy_panel", g_val, cov_val, 1.50, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
                ("perturbed_nudge", g_val, cov_val, 1.0, 0.004, -0.003, cp, ct),
            )
        else:
            eval_specs = (
                ("nominal_earth", 1.0, cov_val, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
                ("perturbed_nudge", 1.0, cov_val, 1.0, 0.004, -0.003, (30.0, 0.0, 0.0), 5.10),
                ("heavy_1p8kg", 1.0, cov_val, 1.50, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
            )
        for name, g, cov, ms, dx, dy, pf, pt in eval_specs:
            spec, _ = mpa.build_modular_assembly_scene_spec(
                gravity_g=g,
                covering=cov,
                panel_mass_kg=mpa.PANEL_DEFAULT_MASS_KG * ms,
                panel_dx_m=dx,
                panel_dy_m=dy,
                include_pin_stage=False,
                lod="lod0",
            )
            m = spec.compile()
            ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            rig_cfg = shr.SafetyHarnessConfig(enable_tether=True, tether_slack_m=0.28, court_protection=True, court_covering=cov, gravity_g=g)
            mon = shr.SafetyRigMonitor(m, rig_cfg)
            mon.reset()
            steps = neural_obs.default_modular_assembly_total_steps(gravity_g=g)
            res = _step_assembly_episode(
                task=task, model=m, data=d, monitor=mon, compiled=compiled, teacher=None,
                beta=0.0, total_steps=steps, gravity_g=g, covering=cov,
                push_force_n=pf, push_start_s=pt, push_duration_s=0.15 if pt > 0 else 0.0,
            )
            trials[name] = res
            if res["passed"]:
                passed_count += 1
    else:
        sap_layout = spp.sapling_scene_layout_from_policy(policy)
        if offworld:
            eval_specs = (
                ("nominal_offworld", g_val, cov_val, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
                ("perturbed_wet", g_val, cov_val, 1.15, 0.002, -0.002, (0.0, 0.0, 0.0), 0.0),
                ("mid_tamp_nudge", g_val, cov_val, 1.0, 0.0, 0.0, (20.0, 0.0, 0.0), 17.4),
            )
        else:
            eval_specs = (
                ("nominal_earth", 1.0, cov_val, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
                ("perturbed_wet", 1.0, cov_val, 1.15, 0.002, -0.002, (0.0, 0.0, 0.0), 0.0),
                ("mid_tamp_nudge", 1.0, cov_val, 1.0, 0.0, 0.0, (30.0, 0.0, 0.0), 11.40),
            )
        for name, g, cov, ms, dx, dy, pf, pt in eval_specs:
            spec, _ = spp.build_sapling_planting_scene_spec(
                gravity_g=g,
                covering=cov,
                sapling_mass_scale=ms,
                sapling_dx_m=dx,
                sapling_dy_m=dy,
                scene_layout=sap_layout,
                lod="lod0",
            )
            m = spec.compile()
            ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            rig_cfg = shr.SafetyHarnessConfig(enable_tether=True, tether_slack_m=0.30, court_protection=True, court_covering=cov, gravity_g=g)
            mon = shr.SafetyRigMonitor(m, rig_cfg)
            mon.reset()
            steps = neural_obs.default_sapling_planting_total_steps(gravity_g=g)
            res = _step_assembly_episode(
                task=task, model=m, data=d, monitor=mon, compiled=compiled, teacher=None,
                beta=0.0, total_steps=steps, gravity_g=g, covering=cov,
                push_force_n=pf, push_start_s=pt, push_duration_s=0.15 if pt > 0 else 0.0,
            )
            trials[name] = res
            if res["passed"]:
                passed_count += 1

    total = len(trials)
    return {
        "task": task,
        "gravity_g": round(float(g_val), 4),
        "covering": cov_val,
        "passed_count": int(passed_count),
        "total_trials": int(total),
        "passed": bool(passed_count == total and total > 0),
        "trials": trials,
    }


def _eval_sapling_stage1_hybrid_worker(
    payload: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Evaluate (Skill-1 GRU -> Stage-2 QP teacher) on one sapling_planting trial."""
    stage1_pol = payload["stage1_policy"]
    handoff_step = int(payload["handoff_step"])
    use_pose_fb = bool(payload["use_initial_pose_feedback"])
    stage2_high_clearance = bool(payload.get("stage2_high_clearance", False))
    sap_layout = str(
        payload.get("sapling_scene_layout")
        or spp.sapling_scene_layout_from_policy(stage1_pol)
    )
    sap_teacher_profile = spp.resolve_sapling_teacher_profile(
        str(
            payload.get(
                "sapling_teacher_profile", spp.DEFAULT_SAPLING_TEACHER_PROFILE
            )
        )
    )
    name = str(payload["name"])
    g = float(payload["gravity_g"])
    cov = str(payload["covering"])
    ms = float(payload["mass_scale"])
    dx = float(payload["dx_m"])
    dy = float(payload["dy_m"])
    pf = tuple(float(v) for v in payload["push_force_n"])
    pt = float(payload["push_start_s"])
    pd = float(payload["push_duration_s"])

    spec, _ = spp.build_sapling_planting_scene_spec(
        gravity_g=g,
        covering=cov,
        sapling_mass_scale=ms,
        sapling_dx_m=dx,
        sapling_dy_m=dy,
        scene_layout=sap_layout,
        lod="lod0",
    )
    m = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True, tether_slack_m=0.30, court_protection=True, court_covering=cov, gravity_g=g
    )
    mon = shr.SafetyRigMonitor(m, rig_cfg)
    mon.reset()
    teacher = spp.UnweldedSaplingPlantingController(
        m,
        wqp.build_coupling_topology(),
        data_ref=d,
        covering=cov,
        gravity_g=g,
        use_initial_pose_feedback=use_pose_fb,
        stage2_high_clearance=stage2_high_clearance,
        teacher_profile=sap_teacher_profile,
    )
    teacher.reset(0.05, 0.0)
    from rl import neural_obs

    s1_comp = ra.compile_any_policy_numpy(stage1_pol)
    tot_n = neural_obs.default_sapling_planting_total_steps(gravity_g=g)
    res = _step_assembly_episode(
        task="sapling_planting",
        model=m,
        data=d,
        monitor=mon,
        compiled=None,
        teacher=teacher,
        beta=1.0,
        total_steps=tot_n,
        gravity_g=g,
        covering=cov,
        push_force_n=pf,
        push_start_s=pt,
        push_duration_s=pd,
        collect=False,
        stage1_compiled=s1_comp,
        handoff_step=handoff_step,
    )
    return name, res


def evaluate_sapling_stage1_hybrid(
    stage1_policy: dict[str, Any],
    *,
    handoff_step: int,
    use_initial_pose_feedback: bool = True,
    stage2_high_clearance: bool = False,
    sapling_scene_layout: str | None = None,
    sapling_teacher_profile: str = spp.DEFAULT_SAPLING_TEACHER_PROFILE,
    gravity_g: float = 1.0,
    covering: str | None = None,
    specs: list[dict[str, Any]] | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Verify sapling Skill-1 GRU handoff contract by continuing Stage 2 with the QP teacher."""
    from rl import heldout_eval as he

    resolved_layout = (
        spp.resolve_sapling_scene_layout(sapling_scene_layout).name
        if sapling_scene_layout is not None
        else spp.sapling_scene_layout_from_policy(stage1_policy)
    )
    resolved_teacher_profile = spp.resolve_sapling_teacher_profile(
        sapling_teacher_profile
    )
    g_val = float(gravity_g)
    cov_val = (
        str(covering)
        if covering is not None
        else he.default_assembly_covering_for_gravity(g_val)
    )
    offworld = abs(g_val - 1.0) > 1e-6
    if specs is None:
        if offworld:
            canon = (
                ("nominal_offworld", g_val, cov_val, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0),
                ("perturbed_wet", g_val, cov_val, 1.15, 0.002, -0.002, (0.0, 0.0, 0.0), 0.0, 0.0),
                ("mid_tamp_nudge", g_val, cov_val, 1.0, 0.0, 0.0, (20.0, 0.0, 0.0), 17.4, 0.15),
            )
        else:
            canon = (
                ("nominal_earth", 1.0, cov_val, 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0),
                ("perturbed_wet", 1.0, cov_val, 1.15, 0.002, -0.002, (0.0, 0.0, 0.0), 0.0, 0.0),
                ("mid_tamp_nudge", 1.0, cov_val, 1.0, 0.0, 0.0, (30.0, 0.0, 0.0), 11.40, 0.15),
            )
        jobs = [
            {
                "name": name,
                "stage1_policy": stage1_policy,
                "handoff_step": int(handoff_step),
                "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                "stage2_high_clearance": bool(stage2_high_clearance),
                "sapling_scene_layout": resolved_layout,
                "sapling_teacher_profile": resolved_teacher_profile,
                "gravity_g": g,
                "covering": cov,
                "mass_scale": ms,
                "dx_m": dx,
                "dy_m": dy,
                "push_force_n": list(pf),
                "push_start_s": pt,
                "push_duration_s": pd,
            }
            for name, g, cov, ms, dx, dy, pf, pt, pd in canon
        ]
    else:
        jobs = [
            {
                "name": str(sp["name"]),
                "stage1_policy": stage1_policy,
                "handoff_step": int(handoff_step),
                "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                "stage2_high_clearance": bool(stage2_high_clearance),
                "sapling_scene_layout": resolved_layout,
                "sapling_teacher_profile": resolved_teacher_profile,
                "gravity_g": float(sp["gravity_g"]),
                "covering": str(sp["covering"]),
                "mass_scale": float(sp["mass_scale"]),
                "dx_m": float(sp["dx_m"]),
                "dy_m": float(sp["dy_m"]),
                "push_force_n": list(sp["push_force_n"]),
                "push_start_s": float(sp["push_start_s"]),
                "push_duration_s": float(sp["push_duration_s"]),
            }
            for sp in specs
        ]
    if int(workers) > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
            pairs = list(ex.map(_eval_sapling_stage1_hybrid_worker, jobs))
    else:
        pairs = [_eval_sapling_stage1_hybrid_worker(j) for j in jobs]
    trials = dict(pairs)
    passed_count = sum(1 for r in trials.values() if bool(r.get("passed", False)))
    return {
        "task": "sapling_planting",
        "passed_count": int(passed_count),
        "total_trials": len(trials),
        "passed": bool(passed_count == len(trials) and len(trials) > 0),
        "trials": trials,
    }


class _DecoupledTorchTrainer:
    """Isolated two-branch Balance (290) + Manip (126) PyTorch trainer."""

    def __init__(
        self,
        obs_dim: int,
        *,
        bal_hidden: tuple[int, int] = (160, 160),
        man_hidden: tuple[int, int] = (160, 160),
        seed: int = 23,
        device: str = "auto",
        weight_decay: float = 1e-5,
    ) -> None:
        import torch

        torch.manual_seed(seed)
        if (device == "cuda" or device == "auto") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._torch = torch
        self.device = torch.device(
            "cuda"
            if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        self.model = da.build_torch_decoupled_actor(
            obs_dim, bal_hidden=bal_hidden, man_hidden=man_hidden
        ).to(self.device)
        self._weight_decay = float(weight_decay)

    def train_epochs(
        self,
        x_norm: np.ndarray,
        y: np.ndarray,
        f0_weights: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        lr: float,
        rng: np.random.Generator,
        man_weight_cap: float = 1.8,
    ) -> tuple[float, float]:
        torch = self._torch
        opt_bal = torch.optim.AdamW(
            self.model.bal_net.parameters(), lr=float(lr), weight_decay=self._weight_decay
        )
        opt_man = torch.optim.AdamW(
            self.model.man_net.parameters(), lr=float(lr) * 1.15, weight_decay=self._weight_decay
        )
        sched_bal = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_bal, T_max=max(1, int(epochs)), eta_min=max(2e-5, float(lr) * 0.02)
        )
        sched_man = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_man, T_max=max(1, int(epochs)), eta_min=max(2e-5, float(lr) * 0.02)
        )

        bal_idx = self.model.bal_idx_t
        man_idx = self.model.man_idx_t
        x_t = torch.from_numpy(x_norm).to(self.device)
        y_t = torch.from_numpy(y).to(self.device)
        y_bal = y_t.index_select(1, bal_idx)
        y_man = y_t.index_select(1, man_idx)

        w_all = torch.from_numpy(f0_weights.astype(np.float32)).to(self.device)
        w_bal = torch.clamp(w_all.index_select(0, bal_idx), 0.6, 2.5).reshape(1, -1)
        w_bal = w_bal / torch.mean(w_bal)
        w_man = torch.clamp(
            w_all.index_select(0, man_idx), 0.8, max(1.8, float(man_weight_cap))
        ).reshape(1, -1)
        w_man = w_man / torch.mean(w_man)

        n = int(x_t.shape[0])
        self.model.train()
        last_b = 0.0
        last_m = 0.0
        for _ in range(int(epochs)):
            perm = torch.from_numpy(rng.permutation(n)).to(self.device)
            eb = 0.0
            em = 0.0
            nb = 0
            for start in range(0, n, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                pb, pm = self.model.forward_branches(x_t[idx])
                lb = torch.mean(w_bal * (pb - y_bal[idx]) ** 2)
                lm = torch.mean(w_man * (pm - y_man[idx]) ** 2)
                opt_bal.zero_grad(set_to_none=True)
                opt_man.zero_grad(set_to_none=True)
                lb.backward()
                lm.backward()
                torch.nn.utils.clip_grad_norm_(self.model.bal_net.parameters(), 2.0)
                torch.nn.utils.clip_grad_norm_(self.model.man_net.parameters(), 2.0)
                opt_bal.step()
                opt_man.step()
                eb += float(lb.detach().cpu().item())
                em += float(lm.detach().cpu().item())
                nb += 1
            sched_bal.step()
            sched_man.step()
            last_b = eb / max(1, nb)
            last_m = em / max(1, nb)
        return float(last_b), float(last_m)

    def to_policy_layers(self) -> list[dict[str, Any]]:
        return self.model.to_policy_layers()


def distill_assembly_policy(
    *,
    task: str,
    arch: str = "decoupled",
    rounds: int = 10,
    episodes_per_round: int = 8,
    bal_hidden: tuple[int, int] = (160, 160),
    man_hidden: tuple[int, int] = (160, 160),
    gru_dim: int = 128,
    chunk_len: int = 128,
    transition_weight: float = 0.0,
    pinch_window_weight: float = 1.0,
    bal_pinch_weight: float = 1.0,
    hand_muscle_weight: float = 0.0,
    dock_window_weight: float = 1.0,
    torque_loss_weight: float = 0.0,
    rescue_tilt_deg: float = 0.0,
    rescue_steps: int = 35,
    use_initial_pose_feedback: bool = True,
    select_heldout: int = 0,
    epochs: int = 90,
    batch_size: int = 512,
    ep_batch_size: int = 8,
    lr: float = 1.5e-3,
    lr_decay: float = 0.90,
    beta_min: float = 0.05,
    weight_decay: float = 1e-5,
    init_policy_path: Path | str | None = None,
    workers: int = 4,
    device: str = "auto",
    max_steps: int = 2600,
    out_path: Path | None = None,
    parity_out_path: Path | None = None,
    seed: int = 23,
    gravity_g: float = 1.0,
    covering: str | None = None,
    hierarchical: bool = False,
    stage1_rounds: int | None = None,
    stage2_rounds: int | None = None,
    stage1_gru_dim: int | None = None,
    stage2_gru_dim: int | None = None,
    stage1_gate_min: int = 0,
    resume_stage1_path: Path | str | None = None,
    init_stage1_path: Path | str | None = None,
    init_stage2_path: Path | str | None = None,
    stage2_man_ema_alpha: float = 1.0,
    stage2_bal_handoff_weight: float | None = None,
    stage2_high_clearance: bool = False,
    filter_s1_success: bool = False,
    best_of_teacher_s1: bool = False,
    stage1_lift_height_m: float | None = None,
    stage1_squeeze_n: float | None = None,
    stage1_reactive_grasp: bool = True,
    sapling_scene_layout: str = spp.DEFAULT_SAPLING_SCENE_LAYOUT,
    sapling_teacher_profile: str = spp.DEFAULT_SAPLING_TEACHER_PROFILE,
    modular_teacher_profile: str = mpa.DEFAULT_MODULAR_TEACHER_PROFILE,
) -> dict[str, Any]:
    """Run DART + F0-weighted beta-annealed DAgger for a Milestone 23/24/36 task."""
    from rl import heldout_eval as he

    if task not in SUPPORTED_ASSEMBLY_TASKS:
        raise ValueError(f"Unsupported assembly task {task!r}")
    if arch not in ("decoupled", "decoupled_gru", "mlp"):
        raise ValueError(f"Unsupported arch {arch!r}")
    eff_grav = float(gravity_g)
    eff_cov = (
        str(covering)
        if covering is not None
        else he.default_assembly_covering_for_gravity(eff_grav)
    )
    resolved_sapling_layout = spp.resolve_sapling_scene_layout(sapling_scene_layout).name
    resolved_teacher_profile = spp.resolve_sapling_teacher_profile(
        sapling_teacher_profile
    )
    resolved_modular_profile = mpa.resolve_modular_teacher_profile(
        modular_teacher_profile
    )
    if (
        resolved_sapling_layout != spp.DEFAULT_SAPLING_SCENE_LAYOUT
        and task != "sapling_planting"
    ):
        raise ValueError(
            "--sapling-scene-layout is only supported with --task sapling_planting"
        )
    if (
        resolved_teacher_profile != spp.DEFAULT_SAPLING_TEACHER_PROFILE
        and task != "sapling_planting"
    ):
        raise ValueError(
            "--sapling-teacher-profile is only supported with --task sapling_planting"
        )
    if (
        resolved_modular_profile != mpa.DEFAULT_MODULAR_TEACHER_PROFILE
        and task != "modular_plastic_assembly"
    ):
        raise ValueError(
            "--modular-teacher-profile is only supported with --task modular_plastic_assembly"
        )
    resume_p = Path(resume_stage1_path) if resume_stage1_path is not None else None
    init_s1_p = Path(init_stage1_path) if init_stage1_path is not None else None
    init_s2_p = Path(init_stage2_path) if init_stage2_path is not None else None
    if resume_p is not None and not (bool(hierarchical) and task == "sapling_planting"):
        raise ValueError("--resume-stage1 requires --hierarchical with --task sapling_planting")
    if init_s1_p is not None and not (bool(hierarchical) and task == "sapling_planting"):
        raise ValueError("--init-stage1 requires --hierarchical with --task sapling_planting")
    if init_s2_p is not None and not (bool(hierarchical) and task == "sapling_planting"):
        raise ValueError("--init-stage2 requires --hierarchical with --task sapling_planting")
    if (bool(filter_s1_success) or bool(best_of_teacher_s1)) and not (
        bool(hierarchical) and task == "sapling_planting"
    ):
        raise ValueError(
            "--filter-s1-success and --best-of-teacher-s1 require --hierarchical with --task sapling_planting"
        )
    if stage1_lift_height_m is not None:
        if task != "sapling_planting":
            raise ValueError("--stage1-lift-height-m is only supported with --task sapling_planting")
        if not math.isfinite(float(stage1_lift_height_m)) or float(stage1_lift_height_m) <= 0.0:
            raise ValueError(
                f"stage1_lift_height_m must be finite and > 0.0, got {stage1_lift_height_m!r}"
            )
    if stage1_squeeze_n is not None:
        if task != "sapling_planting":
            raise ValueError("--stage1-squeeze-n is only supported with --task sapling_planting")
        if not math.isfinite(float(stage1_squeeze_n)) or float(stage1_squeeze_n) <= 0.0:
            raise ValueError(
                f"stage1_squeeze_n must be finite and > 0.0, got {stage1_squeeze_n!r}"
            )
    if resume_p is not None and init_s1_p is not None:
        raise ValueError("--resume-stage1 and --init-stage1 are mutually exclusive")
    if not math.isfinite(float(stage2_man_ema_alpha)) or not (
        0.0 < float(stage2_man_ema_alpha) <= 1.0
    ):
        raise ValueError(
            f"stage2_man_ema_alpha must be finite in (0.0, 1.0], got {stage2_man_ema_alpha!r}"
        )
    if stage2_bal_handoff_weight is not None and (
        not math.isfinite(float(stage2_bal_handoff_weight))
        or float(stage2_bal_handoff_weight) <= 0.0
    ):
        raise ValueError(
            f"stage2_bal_handoff_weight must be finite and > 0.0, got {stage2_bal_handoff_weight!r}"
        )
    if hierarchical:
        if task != "sapling_planting":
            raise ValueError("--hierarchical assembly distillation is currently only for sapling_planting")
        if arch != "decoupled_gru":
            raise ValueError("--hierarchical requires --arch decoupled_gru")
        return _distill_hierarchical_sapling_planting(
            gru_dim=int(stage1_gru_dim) if stage1_gru_dim is not None else int(gru_dim),
            stage2_gru_dim=int(stage2_gru_dim) if stage2_gru_dim is not None else int(gru_dim),
            stage1_rounds=int(stage1_rounds) if stage1_rounds is not None else int(rounds),
            stage2_rounds=int(stage2_rounds) if stage2_rounds is not None else int(rounds),
            episodes_per_round=int(episodes_per_round),
            ep_batch_size=int(ep_batch_size),
            chunk_len=int(chunk_len),
            transition_weight=float(transition_weight),
            pinch_window_weight=float(pinch_window_weight),
            bal_pinch_weight=float(bal_pinch_weight),
            hand_muscle_weight=float(hand_muscle_weight),
            torque_loss_weight=float(torque_loss_weight),
            rescue_tilt_deg=float(rescue_tilt_deg),
            rescue_steps=int(rescue_steps),
            use_initial_pose_feedback=bool(use_initial_pose_feedback),
            select_heldout=int(select_heldout),
            stage1_gate_min=int(stage1_gate_min),
            resume_stage1_path=resume_p,
            init_stage1_path=init_s1_p,
            init_stage2_path=init_s2_p,
            stage2_man_ema_alpha=float(stage2_man_ema_alpha),
            stage2_bal_handoff_weight=(
                float(stage2_bal_handoff_weight)
                if stage2_bal_handoff_weight is not None
                else None
            ),
            stage2_high_clearance=bool(stage2_high_clearance),
            filter_s1_success=bool(filter_s1_success),
            best_of_teacher_s1=bool(best_of_teacher_s1),
            stage1_lift_height_m=(
                float(stage1_lift_height_m) if stage1_lift_height_m is not None else None
            ),
            stage1_squeeze_n=(
                float(stage1_squeeze_n) if stage1_squeeze_n is not None else None
            ),
            stage1_reactive_grasp=bool(stage1_reactive_grasp),
            sapling_scene_layout=resolved_sapling_layout,
            sapling_teacher_profile=resolved_teacher_profile,
            gravity_g=eff_grav,
            covering=eff_cov,
            epochs=int(epochs),
            lr=float(lr),
            lr_decay=float(lr_decay),
            beta_min=float(beta_min),
            weight_decay=float(weight_decay),
            workers=int(workers),
            device=str(device),
            max_steps=int(max_steps),
            out_path=out_path,
            parity_out_path=parity_out_path,
            seed=int(seed),
        )

    t_start = time.monotonic()
    m0 = mujoco.MjModel.from_xml_path(str(da.DEFAULT_PHYSICS_XML_PATH))
    f0_w_base = np.clip(compute_f0_loss_weights(m0).astype(np.float32), 0.6, 2.5)
    f0_w_base = (f0_w_base / float(np.mean(f0_w_base))).astype(np.float32)
    f0_w = (
        pmu.apply_hand_muscle_weight_boost(
            m0, f0_w_base, hand_weight=float(hand_muscle_weight)
        )
        if float(hand_muscle_weight) > 0.0
        else f0_w_base
    )
    man_w_cap = max(1.8, float(hand_muscle_weight))
    torque_ops = (
        pmu.build_muscle_torque_operator(m0)
        if (arch == "decoupled_gru" and float(torque_loss_weight) > 0.0)
        else None
    )

    use_torch = False
    try:
        import torch  # noqa: F401

        use_torch = True
    except ImportError:
        use_torch = False

    init_pol: dict[str, Any] | None = None
    if init_policy_path is not None:
        init_p = Path(init_policy_path)
        init_pol = json.loads(init_p.read_text(encoding="ascii"))
        ra.validate_recurrent_policy_dict(init_pol)
        if str(init_pol.get("task", "")) != task:
            raise ValueError(f"--init-policy task {init_pol.get('task')!r} != {task!r}")
        if int(init_pol.get("obs_dim", -1)) != ASSEMBLY_OBS_DIM:
            raise ValueError(f"--init-policy obs_dim {init_pol.get('obs_dim')!r} != {ASSEMBLY_OBS_DIM}")

    rng = np.random.default_rng(int(seed))
    trainer: Any
    if arch == "decoupled_gru":
        if not use_torch:
            raise RuntimeError("arch='decoupled_gru' requires PyTorch")
        eff_bal_dim = (
            int(init_pol["branches"]["balance"]["hidden_dim"])
            if init_pol is not None
            else int(gru_dim)
        )
        eff_man_dim = (
            int(init_pol["branches"]["manip"]["hidden_dim"])
            if init_pol is not None
            else int(gru_dim)
        )
        trainer = ra.DecoupledGRUSequenceTrainer(
            ASSEMBLY_OBS_DIM,
            bal_dim=eff_bal_dim,
            man_dim=eff_man_dim,
            seed=seed,
            device=device,
            weight_decay=float(weight_decay),
        )
        if init_pol is not None:
            trainer.load_branches_from_policy(init_pol)
    elif use_torch and arch == "decoupled":
        trainer = _DecoupledTorchTrainer(
            ASSEMBLY_OBS_DIM,
            bal_hidden=bal_hidden,
            man_hidden=man_hidden,
            seed=seed,
            device=device,
        )
    else:
        trainer = _NumpyAdamMLP(
            ASSEMBLY_OBS_DIM,
            [int(bal_hidden[0]), int(bal_hidden[1])],
            ACTION_DIM,
            seed=seed,
        )

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    anchor_ep_count = 0
    cur_policy: dict[str, Any] | None = init_pol
    best_policy: dict[str, Any] | None = None
    best_eval: dict[str, Any] | None = None
    best_score = -1.0
    history: list[dict[str, Any]] = []
    obs_mean = (
        np.asarray(init_pol["obs_mean"], dtype=np.float32)
        if init_pol is not None
        else np.zeros(ASSEMBLY_OBS_DIM, dtype=np.float32)
    )
    obs_std = (
        np.asarray(init_pol["obs_std"], dtype=np.float32)
        if init_pol is not None
        else np.ones(ASSEMBLY_OBS_DIM, dtype=np.float32)
    )

    offworld_main = abs(eff_grav - 1.0) > 1e-6
    for rd in range(int(rounds)):
        if init_pol is not None:
            beta = max(float(beta_min), 0.35 * (0.76 ** rd))
        else:
            beta = 1.0 if rd == 0 else max(float(beta_min), 0.72 * (0.76 ** (rd - 1)))
        if offworld_main:
            # Low-g positive-clipped Gaussian muscle noise topples the Mars teacher,
            # whereas pure lateral torso pushes (dart_sig=0.0, dart_push=16-22 N) keep
            # min_pz >= 0.93 while generating rich 2-8 deg tilt-recovery supervision so
            # the balance GRU learns true closed-loop upright feedback from Round 0.
            dart_sig = 0.0
            dart_push = 16.0 if rd < 2 else 22.0
        else:
            dart_sig = 0.011 if rd == 0 else max(0.003, 0.010 * (0.85**rd))
            dart_push = 18.0 if rd < 2 else 30.0

        n_eps_rd = (
            max(int(episodes_per_round), 10)
            if (rd == 0 and int(rounds) > 1 and int(episodes_per_round) >= 4)
            else int(episodes_per_round)
        )
        jobs: list[dict[str, Any]] = []
        for ep in range(n_eps_rd):
            ep_push_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
            ep_push_start = 0.0
            ep_push_dur = 0.0
            if rd == 0 and init_pol is None:
                ep_beta = 1.0
                use_dart = ep >= 3
            elif ep < 3:
                ep_beta = 1.0
                use_dart = False
            elif ep % 5 == 1:
                ep_beta = 1.0
                use_dart = True
            elif ep % 5 == 4:
                ep_beta = 0.0
                use_dart = False
            else:
                ep_beta = beta
                use_dart = False
            ep_dart_sig = dart_sig if use_dart else 0.0
            ep_dart_push = dart_push if use_dart else 0.0
            if task == "sapling_planting":
                if ep == 0:
                    dx, dy, ms = 0.0, 0.0, 1.0
                elif ep == 1:
                    dx, dy, ms = 0.002, -0.002, 1.15
                elif ep == 2:
                    dx, dy, ms = 0.0, 0.0, 1.0
                    ep_push_force = (20.0, 0.0, 0.0) if offworld_main else (30.0, 0.0, 0.0)
                    ep_push_start = 17.40 if offworld_main else 11.40
                    ep_push_dur = 0.15
                else:
                    dx = float(rng.uniform(-0.0024, 0.0024))
                    dy = float(rng.uniform(-0.0024, 0.0024))
                    ms = float(rng.uniform(0.95, 1.18))
                    if ep % 2 == 1:
                        pmin, pmax = (12.0, 24.0) if offworld_main else (15.0, 30.0)
                        t0, t1 = (16.5, 18.2) if offworld_main else (10.5, 12.2)
                        pmag = float(rng.uniform(pmin, pmax))
                        pang = float(rng.uniform(0.0, 2.0 * math.pi))
                        ep_push_force = (pmag * math.cos(pang), pmag * math.sin(pang), 0.0)
                        ep_push_start = float(rng.uniform(t0, t1))
                        ep_push_dur = 0.15
            else:
                offworld = abs(eff_grav - 1.0) > 1e-6
                if ep == 0:
                    dx, dy, ms = 0.0, 0.0, 1.0
                elif ep == 1:
                    dx, dy, ms = 0.0, 0.0, 1.50
                elif ep == 2:
                    dx, dy, ms = 0.004, -0.003, 1.0
                    ep_push_force = (
                        (12.0, 0.0, 0.0)
                        if eff_grav < 0.25
                        else ((20.0, 0.0, 0.0) if offworld else (30.0, 0.0, 0.0))
                    )
                    ep_push_start = (
                        8.0 if eff_grav < 0.25 else (7.5 if offworld else 5.10)
                    )
                    ep_push_dur = 0.15
                else:
                    dx = float(rng.uniform(-0.005, 0.005))
                    dy = float(rng.uniform(-0.004, 0.004))
                    ms = float(rng.uniform(0.95, 1.55))
                    if ep % 2 == 1:
                        pmin, pmax = (
                            (8.0, 16.0)
                            if eff_grav < 0.25
                            else ((12.0, 24.0) if offworld else (15.0, 30.0))
                        )
                        t0, t1 = (
                            (7.0, 10.5)
                            if eff_grav < 0.25
                            else ((6.5, 9.5) if offworld else (4.2, 6.2))
                        )
                        pmag = float(rng.uniform(pmin, pmax))
                        pang = float(rng.uniform(0.0, 2.0 * math.pi))
                        ep_push_force = (pmag * math.cos(pang), pmag * math.sin(pang), 0.0)
                        ep_push_start = float(rng.uniform(t0, t1))
                        ep_push_dur = 0.15
            jobs.append(
                {
                    "task": task,
                    "seed": int(seed * 1000 + rd * 100 + ep),
                    "beta": float(ep_beta),
                    "policy_dict": cur_policy,
                    "gravity_g": eff_grav,
                    "covering": eff_cov,
                    "dx_m": dx,
                    "dy_m": dy,
                    "mass_scale": ms,
                    "push_force_n": ep_push_force,
                    "push_start_s": ep_push_start,
                    "push_duration_s": ep_push_dur,
                    "dart_sigma": ep_dart_sig,
                    "dart_push_n": ep_dart_push,
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "dock_window_weight": float(dock_window_weight),
                    "pinch_window_weight": float(pinch_window_weight),
                    "sapling_scene_layout": resolved_sapling_layout,
                    "sapling_teacher_profile": resolved_teacher_profile,
                    "modular_teacher_profile": resolved_modular_profile,
                    "max_steps": int(max_steps),
                }
            )

        if int(workers) > 1 and len(jobs) > 1:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                batch = list(ex.map(_collect_worker, jobs))
        else:
            batch = [_collect_worker(j) for j in jobs]

        for job, (o_ep, a_ep, res_ep) in zip(jobs, batch, strict=True):
            if o_ep.shape[0] <= 0:
                continue
            if offworld_main:
                if float(job["beta"]) >= 0.999 and (
                    float(res_ep.get("min_pelvis_z_m", 0.0)) < 0.76
                    or float(res_ep.get("peak_tether_tension_n", 0.0)) > 80.0
                ):
                    continue
                if o_ep.shape[0] < 40:
                    continue
            if (
                job["beta"] >= 0.999
                and job["dart_sigma"] <= 0.0
                and job["dart_push_n"] <= 0.0
                and not bool(res_ep.get("passed", False))
            ):
                continue
            all_obs.append(o_ep)
            all_act.append(a_ep)
            all_weights.append(res_ep["step_weights"])
        if rd == 0 and not all_obs:
            for o_ep, a_ep, res_ep in batch:
                if o_ep.shape[0] > 0:
                    all_obs.append(o_ep)
                    all_act.append(a_ep)
                    all_weights.append(res_ep["step_weights"])
        if rd == 0:
            anchor_ep_count = len(all_obs)

        x_all = np.concatenate(all_obs, axis=0)
        y_all = np.concatenate(all_act, axis=0)
        if rd == 0 and init_pol is None:
            obs_mean = np.mean(x_all, axis=0).astype(np.float32)
            # M22 lesson: 1e-2 std floor prevents clipping pelvis pitch/roll beyond 0.6 deg.
            obs_std = np.maximum(np.std(x_all, axis=0), 1e-2).astype(np.float32)
        x_norm = np.clip((x_all - obs_mean) / obs_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(
            np.float32, copy=False
        )

        lr_now = float(lr) * (float(lr_decay) ** rd)
        if isinstance(trainer, ra.DecoupledGRUSequenceTrainer):
            max_ep_buf = 300
            if len(all_obs) > max_ep_buf:
                anchor_n = max(1, min(anchor_ep_count, max_ep_buf // 3))
                keep_recent = max_ep_buf - anchor_n
                win_obs = all_obs[:anchor_n] + all_obs[-keep_recent:]
                win_act = all_act[:anchor_n] + all_act[-keep_recent:]
                win_w = all_weights[:anchor_n] + all_weights[-keep_recent:]
            else:
                win_obs = all_obs
                win_act = all_act
                win_w = all_weights
            ep_obs_n = [
                np.clip((o_ep - obs_mean) / obs_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(
                    np.float32, copy=False
                )
                for o_ep in win_obs
            ]
            lb, lm = trainer.train_episodes(
                ep_obs_n,
                win_act,
                f0_w,
                epochs=epochs,
                ep_batch_size=max(4, min(int(ep_batch_size), len(ep_obs_n))),
                chunk_len=int(chunk_len),
                lr=lr_now,
                transition_weight=float(transition_weight),
                ep_bal_step_weights=(
                    pmu.remap_step_window_weights(
                        win_w,
                        source_peak_weight=float(pinch_window_weight),
                        target_weight=float(bal_pinch_weight),
                    )
                    if (
                        task == "sapling_planting"
                        and float(pinch_window_weight) > 1.0
                        and float(bal_pinch_weight) > 1.0
                    )
                    else None
                ),
                ep_man_step_weights=(
                    win_w
                    if (
                        (task == "modular_plastic_assembly" and float(dock_window_weight) > 1.0)
                        or (task == "sapling_planting" and float(pinch_window_weight) > 1.0)
                    )
                    else None
                ),
                torque_ops=torque_ops,
                torque_loss_weight=float(torque_loss_weight),
                man_weight_cap=man_w_cap,
                rng=rng,
            )
            loss_info = {"loss_bal": round(lb, 6), "loss_man": round(lm, 6)}
            cur_policy = ra.build_recurrent_policy_dict(
                task=task,
                task_family="assembly",
                obs_dim=ASSEMBLY_OBS_DIM,
                branches=trainer.export_branches(),
                obs_mean=obs_mean,
                obs_std=obs_std,
                policy_quality="distilled_qp_decoupled_gru",
                training_metadata={
                    "arch": arch,
                    "round": rd,
                    "total_samples": int(x_all.shape[0]),
                    "num_episodes": len(ep_obs_n),
                    "gru_dim": int(gru_dim),
                    "chunk_len": int(chunk_len),
                    "torque_loss_weight": float(torque_loss_weight),
                    "hand_muscle_weight": float(hand_muscle_weight),
                    "bal_pinch_weight": float(bal_pinch_weight),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "gravity_g": round(eff_grav, 4),
                    "covering": eff_cov,
                    **(
                        {"modular_teacher_profile": resolved_modular_profile}
                        if task == "modular_plastic_assembly"
                        else {}
                    ),
                    **(
                        {
                            "sapling_scene_layout": resolved_sapling_layout,
                            "sapling_teacher_profile": resolved_teacher_profile,
                        }
                        if task == "sapling_planting"
                        else {}
                    ),
                    **loss_info,
                },
            )
        else:
            if isinstance(trainer, _DecoupledTorchTrainer):
                lb, lm = trainer.train_epochs(
                    x_norm,
                    y_all,
                    f0_w,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr_now,
                    rng=rng,
                    man_weight_cap=man_w_cap,
                )
                layers = trainer.to_policy_layers()
                loss_info = {"loss_bal": round(lb, 6), "loss_man": round(lm, 6)}
            else:
                loss_v = trainer.train_epochs(
                    x_norm,
                    y_all,
                    f0_w,
                    epochs=max(2, int(epochs)),
                    batch_size=min(int(batch_size), max(16, x_norm.shape[0])),
                    lr=lr_now,
                    weight_decay=1e-5,
                    rng=rng,
                )
                layers = []
                for li, (w_m, b_v) in enumerate(zip(trainer.weights, trainer.biases, strict=True)):
                    is_last = li == len(trainer.weights) - 1
                    layers.append(
                        {
                            "name": "action_out" if is_last else f"policy_hidden_{li}",
                            "in_dim": int(w_m.shape[1]),
                            "out_dim": int(w_m.shape[0]),
                            "activation": "linear" if is_last else "tanh",
                            "weight_f32_b64": encode_f32_b64(w_m.astype("<f4").reshape(-1).tolist()),
                            "bias_f32_b64": encode_f32_b64(b_v.astype("<f4").reshape(-1).tolist()),
                        }
                    )
                loss_info = {"loss": round(float(loss_v), 6)}

            cur_policy = build_assembly_policy_dict(
                task=task,
                layers=layers,
                obs_mean=obs_mean,
                obs_std=obs_std,
                policy_quality=f"distilled_qp_{arch}",
                training_metadata={
                    "arch": arch,
                    "round": rd,
                    "total_samples": int(x_all.shape[0]),
                    "bal_hidden": list(bal_hidden),
                    "man_hidden": list(man_hidden),
                    "hand_muscle_weight": float(hand_muscle_weight),
                    "bal_pinch_weight": float(bal_pinch_weight),
                    "gravity_g": round(eff_grav, 4),
                    "covering": eff_cov,
                    **(
                        {
                            "sapling_scene_layout": resolved_sapling_layout,
                            "sapling_teacher_profile": resolved_teacher_profile,
                        }
                        if task == "sapling_planting"
                        else {}
                    ),
                    **loss_info,
                },
            )
        ev = evaluate_assembly_policy(
            cur_policy, task=task, gravity_g=eff_grav, covering=eff_cov
        )
        upright_cnt = sum(1 for r in ev["trials"].values() if float(r["min_pelvis_z_m"]) >= 0.78)
        sel_passed = 0
        sel_total = 0
        if int(select_heldout) > 0 and (ev["passed"] or upright_cnt >= ev["total_trials"]):
            sel_ev = he.evaluate_heldout(
                cur_policy,
                task,
                seed=int(seed) + 5000,
                num_trials=int(select_heldout),
                gravity_g=eff_grav,
                covering=eff_cov,
                workers=min(int(workers), int(select_heldout)),
            )
            sel_passed = int(sel_ev["passed_count"])
            sel_total = int(sel_ev["total_trials"])
        score = (
            float(ev["passed_count"]) * 100.0
            + float(sel_passed) * 25.0
            + float(upright_cnt) * 10.0
            - float(np.mean([float(r["xy_err_mm"]) for r in ev["trials"].values()])) * 0.01
        )
        if score > best_score or best_policy is None:
            best_score = score
            best_policy = cur_policy
            best_eval = ev
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_path, best_policy)
        rec = {
            "round": rd,
            "beta": round(beta, 4),
            "samples": int(x_all.shape[0]),
            **loss_info,
            "eval_passed": f"{ev['passed_count']}/{ev['total_trials']}",
            "upright": f"{upright_cnt}/{ev['total_trials']}",
        }
        if sel_total > 0:
            rec["sel_heldout"] = f"{sel_passed}/{sel_total}"
        history.append(rec)
        print(json.dumps(rec), flush=True)
        sel_ok = (int(select_heldout) <= 0) or (
            sel_total > 0 and sel_passed >= int(math.ceil(0.85 * sel_total))
        )
        min_stop_r = min(5, max(2, int(rounds) // 3))
        if ev["passed"] and sel_ok and rd >= min_stop_r:
            par_chk = (
                ra.verify_recurrent_policy_parity(cur_policy)
                if ra.is_recurrent_policy(cur_policy)
                else verify_assembly_policy_parity(cur_policy)
            )
            if par_chk["passed"]:
                best_policy = cur_policy
                best_eval = ev
                if out_path is not None:
                    write_json_ascii(out_path, best_policy)
                break

    assert best_policy is not None and best_eval is not None
    parity = (
        ra.verify_recurrent_policy_parity(best_policy)
        if ra.is_recurrent_policy(best_policy)
        else verify_assembly_policy_parity(best_policy)
    )
    if out_path is not None:
        write_json_ascii(out_path, best_policy)
    if parity_out_path is not None:
        write_json_ascii(parity_out_path, parity)

    return {
        "task": task,
        "arch": arch,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "history": history,
        "best_eval": best_eval,
        "parity": {
            "passed": parity["passed"],
            "max_abs_diff_stdlib_vs_numpy": parity["max_abs_diff_stdlib_vs_numpy"],
        },
    }


def _distill_hierarchical_sapling_planting(
    *,
    gru_dim: int,
    stage2_gru_dim: int,
    stage1_rounds: int,
    stage2_rounds: int,
    episodes_per_round: int,
    ep_batch_size: int,
    chunk_len: int,
    transition_weight: float,
    pinch_window_weight: float,
    bal_pinch_weight: float,
    hand_muscle_weight: float,
    torque_loss_weight: float,
    rescue_tilt_deg: float,
    rescue_steps: int,
    use_initial_pose_feedback: bool,
    select_heldout: int,
    stage1_gate_min: int,
    resume_stage1_path: Path | str | None,
    init_stage1_path: Path | str | None = None,
    init_stage2_path: Path | str | None = None,
    stage2_man_ema_alpha: float = 1.0,
    stage2_bal_handoff_weight: float | None = None,
    stage2_high_clearance: bool = False,
    filter_s1_success: bool = False,
    best_of_teacher_s1: bool = False,
    stage1_lift_height_m: float | None = None,
    stage1_squeeze_n: float | None = None,
    stage1_reactive_grasp: bool = True,
    sapling_scene_layout: str = spp.DEFAULT_SAPLING_SCENE_LAYOUT,
    sapling_teacher_profile: str = spp.DEFAULT_SAPLING_TEACHER_PROFILE,
    gravity_g: float = 1.0,
    covering: str | None = None,
    epochs: int,
    lr: float,
    lr_decay: float,
    beta_min: float,
    weight_decay: float = 1e-5,
    workers: int,
    device: str,
    max_steps: int,
    out_path: Path | None,
    parity_out_path: Path | None,
    seed: int,
) -> dict[str, Any]:
    """Two-stage handoff-aware hierarchical GRU distillation for 16.5 s sapling_planting."""
    import torch  # noqa: F401

    from rl import heldout_eval as he

    resume_p = Path(resume_stage1_path) if resume_stage1_path is not None else None
    init_s1_p = Path(init_stage1_path) if init_stage1_path is not None else None
    init_s2_p = Path(init_stage2_path) if init_stage2_path is not None else None
    resolved_sapling_layout = spp.resolve_sapling_scene_layout(sapling_scene_layout).name
    resolved_teacher_profile = spp.resolve_sapling_teacher_profile(
        sapling_teacher_profile
    )
    if resume_p is not None and init_s1_p is not None:
        raise ValueError("--resume-stage1 and --init-stage1 are mutually exclusive")
    if not math.isfinite(float(stage2_man_ema_alpha)) or not (
        0.0 < float(stage2_man_ema_alpha) <= 1.0
    ):
        raise ValueError(
            f"stage2_man_ema_alpha must be finite in (0.0, 1.0], got {stage2_man_ema_alpha!r}"
        )
    if stage2_bal_handoff_weight is not None and (
        not math.isfinite(float(stage2_bal_handoff_weight))
        or float(stage2_bal_handoff_weight) <= 0.0
    ):
        raise ValueError(
            f"stage2_bal_handoff_weight must be finite and > 0.0, got {stage2_bal_handoff_weight!r}"
        )

    best_s1: dict[str, Any] | None = None
    if resume_p is not None:
        best_s1 = json.loads(resume_p.read_text(encoding="ascii"))
        ra.validate_recurrent_policy_dict(best_s1)
        if best_s1.get("schema") != ra.RECURRENT_POLICY_SCHEMA:
            raise ValueError(
                f"Resumed Stage-1 policy schema {best_s1.get('schema')!r} != {ra.RECURRENT_POLICY_SCHEMA!r}"
            )
        if best_s1.get("task") != "sapling_planting":
            raise ValueError(
                f"Resumed Stage-1 policy task {best_s1.get('task')!r} != 'sapling_planting'"
            )
        if int(best_s1.get("obs_dim", -1)) != ASSEMBLY_OBS_DIM:
            raise ValueError(
                f"Resumed Stage-1 policy obs_dim {best_s1.get('obs_dim')!r} != {ASSEMBLY_OBS_DIM}"
            )
        if spp.sapling_scene_layout_from_policy(best_s1) != resolved_sapling_layout:
            raise ValueError(
                f"Resumed Stage-1 policy layout {spp.sapling_scene_layout_from_policy(best_s1)!r} "
                f"!= requested sapling_scene_layout {resolved_sapling_layout!r}"
            )

    init_s1_pol: dict[str, Any] | None = None
    if init_s1_p is not None:
        init_s1_pol = json.loads(init_s1_p.read_text(encoding="ascii"))
        ra.validate_recurrent_policy_dict(init_s1_pol)
        if init_s1_pol.get("schema") != ra.RECURRENT_POLICY_SCHEMA:
            raise ValueError(
                f"Warm-start Stage-1 policy schema {init_s1_pol.get('schema')!r} != {ra.RECURRENT_POLICY_SCHEMA!r}"
            )
        if init_s1_pol.get("task") != "sapling_planting":
            raise ValueError(
                f"Warm-start Stage-1 policy task {init_s1_pol.get('task')!r} != 'sapling_planting'"
            )
        if int(init_s1_pol.get("obs_dim", -1)) != ASSEMBLY_OBS_DIM:
            raise ValueError(
                f"Warm-start Stage-1 policy obs_dim {init_s1_pol.get('obs_dim')!r} != {ASSEMBLY_OBS_DIM}"
            )
    init_s2_pol: dict[str, Any] | None = None
    if init_s2_p is not None:
        raw_s2 = json.loads(init_s2_p.read_text(encoding="ascii"))
        if ra.is_hierarchical_recurrent_policy(raw_s2):
            ra.validate_hierarchical_recurrent_policy_dict(raw_s2)
            init_s2_pol = raw_s2["skills"]["stage2"]
        else:
            ra.validate_recurrent_policy_dict(raw_s2)
            init_s2_pol = raw_s2
        if init_s2_pol.get("task") != "sapling_planting":
            raise ValueError(
                f"Warm-start Stage-2 policy task {init_s2_pol.get('task')!r} != 'sapling_planting'"
            )
        if int(init_s2_pol.get("obs_dim", -1)) != ASSEMBLY_OBS_DIM:
            raise ValueError(
                f"Warm-start Stage-2 policy obs_dim {init_s2_pol.get('obs_dim')!r} != {ASSEMBLY_OBS_DIM}"
            )

    from rl import neural_obs

    eff_grav = float(gravity_g)
    eff_cov = (
        str(covering)
        if covering is not None
        else he.default_assembly_covering_for_gravity(eff_grav)
    )
    offworld = abs(eff_grav - 1.0) > 1e-6
    t_start = time.monotonic()
    handoff_step = neural_obs.default_sapling_planting_handoff_step(gravity_g=eff_grav)
    total_steps = neural_obs.default_sapling_planting_total_steps(gravity_g=eff_grav)
    m0 = mujoco.MjModel.from_xml_path(str(da.DEFAULT_PHYSICS_XML_PATH))
    f0_w_base = np.clip(compute_f0_loss_weights(m0).astype(np.float32), 0.6, 2.5)
    f0_w_base = (f0_w_base / float(np.mean(f0_w_base))).astype(np.float32)
    f0_w = (
        pmu.apply_hand_muscle_weight_boost(
            m0, f0_w_base, hand_weight=float(hand_muscle_weight)
        )
        if float(hand_muscle_weight) > 0.0
        else f0_w_base
    )
    man_w_cap = max(1.8, float(hand_muscle_weight))
    torque_ops = (
        pmu.build_muscle_torque_operator(m0) if float(torque_loss_weight) > 0.0 else None
    )
    rng = np.random.default_rng(int(seed))
    ctx = multiprocessing.get_context("spawn")
    sel_specs = (
        he.heldout_specs(
            "sapling_planting",
            seed=int(seed) + 5000,
            num_trials=int(select_heldout),
            gravity_g=eff_grav,
            covering=eff_cov,
        )
        if int(select_heldout) > 0
        else []
    )

    def _sapling_job_geometry(ep: int, rd_idx: int) -> tuple[float, float, float, tuple[float, float, float], float, float]:
        del rd_idx
        if ep == 0:
            return 0.0, 0.0, 1.0, (0.0, 0.0, 0.0), 0.0, 0.0
        if ep == 1:
            return 0.002, -0.002, 1.15, (0.0, 0.0, 0.0), 0.0, 0.0
        if ep == 2:
            if offworld:
                return 0.0, 0.0, 1.0, (20.0, 0.0, 0.0), 17.4, 0.15
            return 0.0, 0.0, 1.0, (30.0, 0.0, 0.0), 11.40, 0.15
        dx = float(rng.uniform(-0.0024, 0.0024))
        dy = float(rng.uniform(-0.0024, 0.0024))
        ms = float(rng.uniform(0.95, 1.18))
        if ep % 2 == 1:
            pmin, pmax = (12.0, 24.0) if offworld else (15.0, 30.0)
            t0, t1 = (16.5, 18.2) if offworld else (10.5, 12.2)
            pmag = float(rng.uniform(pmin, pmax))
            pang = float(rng.uniform(0.0, 2.0 * math.pi))
            return (
                dx,
                dy,
                ms,
                (pmag * math.cos(pang), pmag * math.sin(pang), 0.0),
                float(rng.uniform(t0, t1)),
                0.15,
            )
        return dx, dy, ms, (0.0, 0.0, 0.0), 0.0, 0.0

    # ---------------- Phase 1: Skill 1 (0..handoff_step-1) ----------------
    s1_trainer: ra.DecoupledGRUSequenceTrainer | None = None
    s1_obs: list[np.ndarray] = []
    s1_act: list[np.ndarray] = []
    s1_w_bal: list[np.ndarray] = []
    s1_w_man: list[np.ndarray] = []
    s1_anchor_n = 0
    s1_mean: np.ndarray | None = None
    s1_std: np.ndarray | None = None
    cur_s1: dict[str, Any] | None = None
    if resume_p is None:
        s1_dim_bal = (
            int(init_s1_pol["branches"]["balance"]["hidden_dim"])
            if init_s1_pol is not None
            else int(gru_dim)
        )
        s1_dim_man = (
            int(init_s1_pol["branches"]["manip"]["hidden_dim"])
            if init_s1_pol is not None
            else int(gru_dim)
        )
        s1_trainer = ra.DecoupledGRUSequenceTrainer(
            ASSEMBLY_OBS_DIM,
            bal_dim=s1_dim_bal,
            man_dim=s1_dim_man,
            seed=int(seed),
            device=device,
            weight_decay=float(weight_decay),
        )
        if init_s1_pol is not None:
            assert init_s1_p is not None
            s1_trainer.load_branches_from_policy(init_s1_pol)
            s1_mean = np.asarray(init_s1_pol["obs_mean"], dtype=np.float32)
            s1_std = np.asarray(init_s1_pol["obs_std"], dtype=np.float32)
            cur_s1 = init_s1_pol
            print(
                json.dumps(
                    {
                        "stage": "stage1_warm_start",
                        "path": init_s1_p.name,
                        "bal_dim": s1_dim_bal,
                        "man_dim": s1_dim_man,
                    }
                ),
                flush=True,
            )
    best_s1_canon = 0
    best_s1_eval: dict[str, Any] | None = None
    best_s1_score = -1e9
    s1_hist: list[dict[str, Any]] = []

    if resume_p is not None:
        assert best_s1 is not None
        ev1_res = evaluate_sapling_stage1_hybrid(
            best_s1,
            handoff_step=handoff_step,
            use_initial_pose_feedback=use_initial_pose_feedback,
            stage2_high_clearance=stage2_high_clearance,
            sapling_scene_layout=resolved_sapling_layout,
            sapling_teacher_profile=resolved_teacher_profile,
            gravity_g=eff_grav,
            covering=eff_cov,
            workers=min(int(workers), 3),
        )
        best_s1_canon = int(ev1_res["passed_count"])
        best_s1_eval = ev1_res
        s1_hist.append(
            {
                "stage": "stage1",
                "resumed": True,
                "path": resume_p.name,
                "round": 0,
                "hybrid_canon": f"{best_s1_canon}/{ev1_res['total_trials']}",
            }
        )
        print(
            json.dumps(
                {
                    "stage": "stage1_resumed",
                    "path": resume_p.name,
                    "hybrid_canon": f"{best_s1_canon}/{ev1_res['total_trials']}",
                }
            ),
            flush=True,
        )

    for rd in () if resume_p is not None else range(int(stage1_rounds)):
        beta = 1.0 if rd == 0 else max(float(beta_min), 0.72 * (0.78 ** (rd - 1)))
        dart_sig = (
            0.0
            if (rd == 0 or offworld)
            else max(0.001, 0.0025 * (0.85**rd))
        )
        dart_push = (10.0 if rd < 2 else 12.0) if offworld else 0.0
        n_eps = (
            max(int(episodes_per_round), 12 if offworld else 10)
            if (rd == 0 and int(stage1_rounds) > 1)
            else int(episodes_per_round)
        )
        jobs = []
        for ep in range(n_eps):
            dx, dy, ms, pf, pt, pd = _sapling_job_geometry(ep, rd)
            if rd == 0:
                ep_beta = 1.0
                use_dart = bool(offworld and ep >= (n_eps // 2))
            elif ep % 5 == 0:
                ep_beta, use_dart = 1.0, False
            elif ep % 5 == 1:
                ep_beta, use_dart = 1.0, True
            elif ep % 5 == 4:
                ep_beta, use_dart = 0.0, False
            else:
                ep_beta, use_dart = float(beta), False
            jobs.append(
                {
                    "task": "sapling_planting",
                    "seed": int(seed * 1000 + rd * 100 + ep),
                    "beta": float(ep_beta),
                    "policy_dict": cur_s1,
                    "gravity_g": eff_grav,
                    "covering": eff_cov,
                    "dx_m": dx,
                    "dy_m": dy,
                    "mass_scale": ms,
                    "push_force_n": pf,
                    "push_start_s": pt,
                    "push_duration_s": pd,
                    "dart_sigma": float(dart_sig if (use_dart and ep >= 3) else 0.0),
                    "dart_push_n": float(dart_push if (use_dart and ep >= 3) else 0.0),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "best_of_teacher_s1": bool(best_of_teacher_s1),
                    "stage1_lift_height_m": stage1_lift_height_m,
                    "stage1_squeeze_n": stage1_squeeze_n,
                    "stage1_reactive_grasp": bool(stage1_reactive_grasp),
                    "sapling_scene_layout": resolved_sapling_layout,
                    "sapling_teacher_profile": resolved_teacher_profile,
                    "pinch_window_weight": float(pinch_window_weight),
                    "max_steps": int(max_steps),
                    "collect_range": (0, handoff_step),
                    "stop_step": handoff_step,
                }
            )
        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                batch = list(ex.map(_collect_worker, jobs))
        else:
            batch = [_collect_worker(j) for j in jobs]
        s1_kept = 0
        s1_man_kept = 0
        for job_cfg, (o_ep, a_ep, res_ep) in zip(jobs, batch, strict=True):
            if o_ep.shape[0] <= 0 or (offworld and o_ep.shape[0] < 40):
                continue
            if offworld and float(job_cfg["beta"]) >= 0.999 and (
                float(res_ep.get("min_pelvis_z_m", 0.0)) < 0.76
                or float(res_ep.get("peak_tether_tension_n", 0.0)) > 80.0
            ):
                continue
            sw_ep = np.asarray(res_ep["step_weights"], dtype=np.float32)
            if bool(filter_s1_success):
                bal_ok = bool(
                    res_ep.get("nan_free", False)
                    and float(res_ep.get("min_pelvis_z_m", 0.0)) >= 0.78
                    and float(res_ep.get("peak_tether_tension_n", 999.0)) <= 1.0
                )
                if not bal_ok:
                    continue
                if float(job_cfg["beta"]) >= 0.99:
                    man_ok = bool(
                        res_ep.get(
                            "s1_clean_seated",
                            _sapling_stage1_clean_seated(res_ep, covering=eff_cov),
                        )
                    )
                else:
                    man_ok = bool(
                        res_ep.get(
                            "s1_clean_seated",
                            _sapling_stage1_clean_seated(res_ep, covering=eff_cov),
                        )
                        or (
                            not bool(res_ep.get("floor_drop", False))
                            and float(res_ep.get("max_lift_mm", 0.0)) >= 120.0
                            and float(res_ep.get("xy_err_mm", 999.0)) <= 65.0
                            and float(res_ep.get("upright_cos", 0.0)) >= 0.85
                            and float(res_ep.get("peak_rb_n", 999.0)) <= 85.0
                        )
                    )
                sw_bal = sw_ep
                sw_man = sw_ep if (man_ok and float(job_cfg["dart_push_n"]) <= 0.0) else np.zeros_like(sw_ep)
                if man_ok and float(job_cfg["dart_push_n"]) <= 0.0:
                    s1_man_kept += 1
            else:
                sw_bal = sw_ep
                if offworld and float(job_cfg["dart_push_n"]) > 0.0:
                    # Train bal_branch on DART lateral pushes while keeping man_branch clean!
                    sw_man = np.zeros_like(sw_ep)
                else:
                    sw_man = sw_ep
                    s1_man_kept += 1
            s1_obs.append(o_ep)
            s1_act.append(a_ep)
            s1_w_bal.append(sw_bal)
            s1_w_man.append(sw_man)
            s1_kept += 1
        if not s1_obs:
            # Safety fallback: never crash if every episode in round 0 was filtered out.
            fallback_ep = max(
                (item for item in batch if item[0].shape[0] > 0),
                key=lambda item: float(item[2].get("max_lift_mm", 0.0))
                - float(item[2].get("xy_err_mm", 999.0)),
            )
            sw_fb = np.asarray(fallback_ep[2]["step_weights"], dtype=np.float32)
            s1_obs.append(fallback_ep[0])
            s1_act.append(fallback_ep[1])
            s1_w_bal.append(sw_fb)
            s1_w_man.append(sw_fb)
            s1_kept = 1
            s1_man_kept = 1
        if rd == 0:
            s1_anchor_n = len(s1_obs)
        x_cat = np.concatenate(s1_obs, axis=0)
        if s1_mean is None or s1_std is None:
            s1_mean = np.mean(x_cat, axis=0).astype(np.float32)
            s1_std = np.maximum(np.std(x_cat, axis=0), 1e-2).astype(np.float32)
        max_buf = 260
        if len(s1_obs) > max_buf:
            an = max(1, min(s1_anchor_n, max_buf // 3))
            kr = max_buf - an
            w_obs = s1_obs[:an] + s1_obs[-kr:]
            w_act = s1_act[:an] + s1_act[-kr:]
            w_sw_bal = s1_w_bal[:an] + s1_w_bal[-kr:]
            w_sw_man = s1_w_man[:an] + s1_w_man[-kr:]
        else:
            w_obs, w_act, w_sw_bal, w_sw_man = s1_obs, s1_act, s1_w_bal, s1_w_man
        ep_x = [
            np.clip((o - s1_mean) / s1_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(np.float32, copy=False)
            for o in w_obs
        ]
        assert s1_trainer is not None
        lr_now = float(lr) * (float(lr_decay) ** rd)
        ep_bal_w = (
            pmu.remap_step_window_weights(
                w_sw_bal,
                source_peak_weight=float(pinch_window_weight),
                target_weight=float(bal_pinch_weight),
            )
            if (float(pinch_window_weight) > 1.0 and float(bal_pinch_weight) > 1.0)
            else None
        )
        ep_man_w = (
            w_sw_man
            if (float(pinch_window_weight) > 1.0 or bool(filter_s1_success) or offworld)
            else None
        )
        lb, lm = s1_trainer.train_episodes(
            ep_x,
            w_act,
            f0_w,
            epochs=int(epochs),
            ep_batch_size=max(4, min(int(ep_batch_size), len(ep_x))),
            chunk_len=int(chunk_len),
            lr=lr_now,
            transition_weight=float(transition_weight),
            ep_bal_step_weights=ep_bal_w,
            ep_man_step_weights=ep_man_w,
            torque_ops=torque_ops,
            torque_loss_weight=float(torque_loss_weight),
            man_weight_cap=man_w_cap,
            rng=rng,
        )
        cur_s1 = ra.build_recurrent_policy_dict(
            task="sapling_planting",
            task_family="assembly",
            obs_dim=ASSEMBLY_OBS_DIM,
            branches=s1_trainer.export_branches(),
            obs_mean=s1_mean,
            obs_std=s1_std,
            policy_quality="distilled_qp_sapling_planting_stage1_gru",
            training_metadata={
                "stage": "stage1",
                "handoff_step": int(handoff_step),
                "round": rd,
                "gru_dim": int(gru_dim),
                "hand_muscle_weight": float(hand_muscle_weight),
                "bal_pinch_weight": float(bal_pinch_weight),
                "sapling_scene_layout": resolved_sapling_layout,
                "sapling_teacher_profile": resolved_teacher_profile,
                "gravity_g": round(eff_grav, 4),
                "covering": eff_cov,
                "loss_bal": round(lb, 6),
                "loss_man": round(lm, 6),
            },
        )
        ev1 = evaluate_sapling_stage1_hybrid(
            cur_s1,
            handoff_step=handoff_step,
            use_initial_pose_feedback=use_initial_pose_feedback,
            stage2_high_clearance=stage2_high_clearance,
            sapling_scene_layout=resolved_sapling_layout,
            sapling_teacher_profile=resolved_teacher_profile,
            gravity_g=eff_grav,
            covering=eff_cov,
            workers=min(int(workers), 3),
        )
        up1 = sum(1 for r in ev1["trials"].values() if float(r["min_pelvis_z_m"]) >= 0.78)
        s1_canon_clean = sum(
            1
            for r in ev1["trials"].values()
            if _sapling_stage1_clean_seated(r, covering=eff_cov)
        )
        sel_p, sel_t, s1_sel_clean = 0, 0, 0
        if sel_specs and (ev1["passed"] or up1 >= ev1["total_trials"]):
            sev1 = evaluate_sapling_stage1_hybrid(
                cur_s1,
                handoff_step=handoff_step,
                use_initial_pose_feedback=use_initial_pose_feedback,
                stage2_high_clearance=stage2_high_clearance,
                sapling_scene_layout=resolved_sapling_layout,
                sapling_teacher_profile=resolved_teacher_profile,
                gravity_g=eff_grav,
                covering=eff_cov,
                specs=sel_specs,
                workers=min(int(workers), len(sel_specs)),
            )
            sel_p = int(sev1["passed_count"])
            sel_t = int(sev1["total_trials"])
            s1_sel_clean = sum(
                1
                for r in sev1["trials"].values()
                if _sapling_stage1_clean_seated(r, covering=eff_cov)
            )
        if filter_s1_success:
            score1 = (
                float(s1_canon_clean) * 50.0
                + float(s1_sel_clean) * 35.0
                + float(ev1["passed_count"]) * 25.0
                + float(sel_p) * 15.0
                + float(up1) * 10.0
                - float(np.mean([float(r["xy_err_mm"]) for r in ev1["trials"].values()])) * 0.01
            )
        else:
            score1 = (
                float(ev1["passed_count"]) * 60.0
                + float(sel_p) * 30.0
                + float(up1) * 10.0
                - float(np.mean([float(r["xy_err_mm"]) for r in ev1["trials"].values()])) * 0.01
            )
        if score1 > best_s1_score or best_s1 is None:
            best_s1_score = score1
            best_s1 = cur_s1
            best_s1_canon = int(ev1["passed_count"])
            best_s1_eval = ev1
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_path.with_name(f"{out_path.stem}_stage1.json"), best_s1)
        rec1 = {
            "stage": "stage1",
            "round": rd,
            "beta": round(beta, 4),
            "samples": int(x_cat.shape[0]),
            "loss_bal": round(lb, 6),
            "loss_man": round(lm, 6),
            "hybrid_canon": f"{ev1['passed_count']}/{ev1['total_trials']}",
            "upright": f"{up1}/{ev1['total_trials']}",
            "hybrid_sel": f"{sel_p}/{sel_t}" if sel_t > 0 else "0/0",
            "s1_kept": f"{s1_kept}/{len(batch)}",
            "s1_man_kept": f"{s1_man_kept}/{len(batch)}",
        }
        if filter_s1_success:
            rec1["s1_canon_clean"] = f"{s1_canon_clean}/{ev1['total_trials']}"
            rec1["s1_sel_clean"] = f"{s1_sel_clean}/{sel_t}" if sel_t > 0 else "0/0"
        s1_hist.append(rec1)
        print(json.dumps(rec1), flush=True)
        sel_ok1 = (sel_t == 0) or (sel_p >= int(math.ceil(0.85 * sel_t)))
        if ev1["passed"] and sel_ok1 and rd >= 3:
            break

    assert best_s1 is not None
    if int(stage1_gate_min) > 0 and best_s1_canon < int(stage1_gate_min):
        print(
            json.dumps(
                {
                    "stage": "stage1_gate_stop",
                    "best_s1_canon": int(best_s1_canon),
                    "stage1_gate_min": int(stage1_gate_min),
                }
            ),
            flush=True,
        )
        return {
            "task": "sapling_planting",
            "arch": "hierarchical_decoupled_gru",
            "hierarchical": True,
            "handoff_step": int(handoff_step),
            "stage1_gate_failed": True,
            "best_s1_canon": int(best_s1_canon),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "stage1_history": s1_hist,
            "stage2_history": [],
            "best_eval": best_s1_eval or {"passed": False, "passed_count": 0, "total_trials": 3},
            "parity": {"passed": False, "max_abs_diff_stdlib_vs_numpy": 1.0},
        }

    if int(stage2_rounds) <= 0:
        s1_par = ra.verify_recurrent_policy_parity(best_s1, seq_steps=16, seed=int(seed))
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_ascii(out_path.with_name(f"{out_path.stem}_stage1.json"), best_s1)
        if parity_out_path is not None:
            parity_out_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_ascii(parity_out_path, s1_par)
        return {
            "task": "sapling_planting",
            "arch": "hierarchical_decoupled_gru",
            "hierarchical": True,
            "stage1_only": True,
            "handoff_step": int(handoff_step),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "stage1_history": s1_hist,
            "stage2_history": [],
            "best_eval": best_s1_eval or {"passed": False, "passed_count": 0, "total_trials": 3},
            "parity": {
                "passed": bool(s1_par["passed"]),
                "max_abs_diff_stdlib_vs_numpy": float(s1_par["max_abs_diff_stdlib_vs_numpy"]),
            },
        }

    # ---------------- Phase 2: Skill 2 (handoff_step..total_steps-1) on Skill-1 states ----------------
    s1_actual_dim = int(best_s1["branches"]["balance"]["hidden_dim"])
    s1_actual_man_dim = int(best_s1["branches"]["manip"]["hidden_dim"])
    s2_dim_bal = (
        int(init_s2_pol["branches"]["balance"]["hidden_dim"])
        if init_s2_pol is not None
        else int(stage2_gru_dim)
    )
    s2_dim_man = (
        int(init_s2_pol["branches"]["manip"]["hidden_dim"])
        if init_s2_pol is not None
        else int(stage2_gru_dim)
    )
    s2_trainer = ra.DecoupledGRUSequenceTrainer(
        ASSEMBLY_OBS_DIM,
        bal_dim=s2_dim_bal,
        man_dim=s2_dim_man,
        seed=int(seed) + 202,
        device=device,
        weight_decay=float(weight_decay),
    )
    s2_obs: list[np.ndarray] = []
    s2_act: list[np.ndarray] = []
    s2_w: list[np.ndarray] = []
    s2_anchor_n = 0
    s2_mean: np.ndarray | None = None
    s2_std: np.ndarray | None = None
    cur_s2: dict[str, Any] | None = None
    if init_s2_pol is not None:
        assert init_s2_p is not None
        s2_trainer.load_branches_from_policy(init_s2_pol)
        s2_mean = np.asarray(init_s2_pol["obs_mean"], dtype=np.float32)
        s2_std = np.asarray(init_s2_pol["obs_std"], dtype=np.float32)
        cur_s2 = init_s2_pol
        print(
            json.dumps(
                {
                    "stage": "stage2_warm_start",
                    "path": init_s2_p.name,
                    "bal_dim": s2_dim_bal,
                    "man_dim": s2_dim_man,
                }
            ),
            flush=True,
        )
    best_hier: dict[str, Any] | None = None
    best_eval: dict[str, Any] | None = None
    best_score2 = -1e9
    s2_hist: list[dict[str, Any]] = []

    for rd in range(int(stage2_rounds)):
        beta = 1.0 if rd == 0 else max(float(beta_min), 0.72 * (0.76 ** (rd - 1)))
        if offworld:
            dart_sig = 0.0
            dart_push = 10.0 if rd < 2 else 12.0
        else:
            dart_sig = 0.010 if rd == 0 else max(0.003, 0.009 * (0.85**rd))
            dart_push = 16.0 if rd < 2 else 26.0
        n_eps = max(int(episodes_per_round), 10) if (rd == 0 and int(stage2_rounds) > 1) else int(episodes_per_round)
        jobs = []
        for ep in range(n_eps):
            dx, dy, ms, pf, pt, pd = _sapling_job_geometry(ep, rd)
            s1_jit = (
                0.0
                if offworld
                else (0.004 if (ep >= 3 and ep % 4 == 1) else 0.0)
            )
            if rd == 0:
                ep_beta, use_dart = 1.0, (ep >= (4 if offworld else 3))
            elif ep % 5 == 0:
                ep_beta, use_dart = 1.0, False
            elif ep % 5 == 1:
                ep_beta, use_dart = 1.0, True
            elif ep % 5 == 4:
                ep_beta, use_dart = 0.0, False
            else:
                ep_beta, use_dart = float(beta), False
            jobs.append(
                {
                    "task": "sapling_planting",
                    "seed": int(seed * 1000 + 50000 + rd * 100 + ep),
                    "beta": float(ep_beta),
                    "policy_dict": cur_s2,
                    "stage1_policy_dict": best_s1,
                    "handoff_step": int(handoff_step),
                    "collect_range": (handoff_step, total_steps),
                    "stage1_end_jitter_sigma": float(s1_jit),
                    "handoff_weight": 3.0,
                    "stage2_man_ema_alpha": float(stage2_man_ema_alpha),
                    "stage2_high_clearance": bool(stage2_high_clearance),
                    "sapling_scene_layout": resolved_sapling_layout,
                    "sapling_teacher_profile": resolved_teacher_profile,
                    "gravity_g": eff_grav,
                    "covering": eff_cov,
                    "dx_m": dx,
                    "dy_m": dy,
                    "mass_scale": ms,
                    "push_force_n": pf,
                    "push_start_s": pt,
                    "push_duration_s": pd,
                    "dart_sigma": float(dart_sig if (use_dart and ep >= 3) else 0.0),
                    "dart_push_n": float(dart_push if (use_dart and ep >= 3) else 0.0),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "max_steps": int(max_steps),
                }
            )
        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                batch = list(ex.map(_collect_worker, jobs))
        else:
            batch = [_collect_worker(j) for j in jobs]
        for job_cfg2, (o_ep, a_ep, res_ep) in zip(jobs, batch, strict=True):
            if o_ep.shape[0] <= 0:
                continue
            if offworld:
                if float(job_cfg2["beta"]) >= 0.999 and (
                    float(res_ep.get("min_pelvis_z_m", 0.0)) < 0.80
                    or float(res_ep.get("peak_tether_tension_n", 0.0)) > 25.0
                ):
                    continue
                if o_ep.shape[0] < 30:
                    continue
            s2_obs.append(o_ep)
            s2_act.append(a_ep)
            s2_w.append(res_ep["step_weights"])
        if offworld and not s2_obs:
            for o_ep, a_ep, res_ep in batch:
                if o_ep.shape[0] > 0:
                    s2_obs.append(o_ep)
                    s2_act.append(a_ep)
                    s2_w.append(res_ep["step_weights"])
        if not s2_obs:
            raise RuntimeError("Stage-2 sapling_planting collected zero valid episodes after Stage-1 handoff")
        if rd == 0:
            s2_anchor_n = len(s2_obs)
        x_cat2 = np.concatenate(s2_obs, axis=0)
        if s2_mean is None or s2_std is None:
            s2_mean = np.mean(x_cat2, axis=0).astype(np.float32)
            s2_std = np.maximum(np.std(x_cat2, axis=0), 1e-2).astype(np.float32)
        max_buf = 260
        if len(s2_obs) > max_buf:
            an = max(1, min(s2_anchor_n, max_buf // 3))
            kr = max_buf - an
            w_obs = s2_obs[:an] + s2_obs[-kr:]
            w_act = s2_act[:an] + s2_act[-kr:]
            w_sw = s2_w[:an] + s2_w[-kr:]
        else:
            w_obs, w_act, w_sw = s2_obs, s2_act, s2_w
        ep_x2 = [
            np.clip((o - s2_mean) / s2_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(np.float32, copy=False)
            for o in w_obs
        ]
        lr_now = float(lr) * (float(lr_decay) ** rd)
        if stage2_bal_handoff_weight is None:
            s2_ep_sw = w_sw
            s2_ep_bal_sw = None
            s2_ep_man_sw = None
        else:
            s2_ep_sw = None
            s2_ep_bal_sw = pmu.remap_step_window_weights(
                w_sw,
                source_peak_weight=3.0,
                target_weight=float(stage2_bal_handoff_weight),
            )
            s2_ep_man_sw = w_sw
        lb, lm = s2_trainer.train_episodes(
            ep_x2,
            w_act,
            f0_w_base,
            epochs=int(epochs),
            ep_batch_size=max(4, min(int(ep_batch_size), len(ep_x2))),
            chunk_len=int(chunk_len),
            lr=lr_now,
            transition_weight=float(transition_weight),
            ep_step_weights=s2_ep_sw,
            ep_bal_step_weights=s2_ep_bal_sw,
            ep_man_step_weights=s2_ep_man_sw,
            torque_ops=torque_ops,
            torque_loss_weight=float(torque_loss_weight),
            man_weight_cap=1.8,
            rng=rng,
        )
        cur_s2 = ra.build_recurrent_policy_dict(
            task="sapling_planting",
            task_family="assembly",
            obs_dim=ASSEMBLY_OBS_DIM,
            branches=s2_trainer.export_branches(),
            obs_mean=s2_mean,
            obs_std=s2_std,
            policy_quality="distilled_qp_sapling_planting_stage2_gru",
            training_metadata={
                "stage": "stage2",
                "handoff_step": int(handoff_step),
                "round": rd,
                "gru_dim": int(stage2_gru_dim),
                "stage2_bal_handoff_weight": (
                    float(stage2_bal_handoff_weight)
                    if stage2_bal_handoff_weight is not None
                    else None
                ),
                "stage2_man_ema_alpha": float(stage2_man_ema_alpha),
                "sapling_scene_layout": resolved_sapling_layout,
                "sapling_teacher_profile": resolved_teacher_profile,
                "gravity_g": round(eff_grav, 4),
                "covering": eff_cov,
                "loss_bal": round(lb, 6),
                "loss_man": round(lm, 6),
            },
        )
        hier_pol = ra.build_hierarchical_recurrent_policy_dict(
            task="sapling_planting",
            task_family="assembly",
            handoff_step=int(handoff_step),
            stage1_policy=best_s1,
            stage2_policy=cur_s2,
            policy_quality="distilled_qp_assembly_hierarchical_gru",
            training_metadata={
                "algorithm": "hierarchical_2skill_handoff_dagger_gru",
                "handoff_step": int(handoff_step),
                "gravity_g": round(eff_grav, 4),
                "covering": eff_cov,
                "sapling_scene_layout": resolved_sapling_layout,
                "sapling_teacher_profile": resolved_teacher_profile,
                "stage1_gru_dim": s1_actual_dim,
                "stage1_man_gru_dim": s1_actual_man_dim,
                "stage2_gru_dim": int(stage2_gru_dim),
                "stage2_round": rd,
                "hand_muscle_weight": float(hand_muscle_weight),
                "bal_pinch_weight": float(bal_pinch_weight),
                "stage2_bal_handoff_weight": (
                    float(stage2_bal_handoff_weight)
                    if stage2_bal_handoff_weight is not None
                    else None
                ),
                "stage2_man_ema_alpha": float(stage2_man_ema_alpha),
                "resumed_stage1": resume_p.name if resume_p is not None else None,
                "loss_bal_s2": round(lb, 6),
                "loss_man_s2": round(lm, 6),
            },
        )
        ev2 = evaluate_assembly_policy(
            hier_pol, task="sapling_planting", gravity_g=eff_grav, covering=eff_cov
        )
        up2 = sum(1 for r in ev2["trials"].values() if float(r["min_pelvis_z_m"]) >= 0.78)
        sel_p, sel_t = 0, 0
        if int(select_heldout) > 0 and (ev2["passed"] or up2 >= ev2["total_trials"]):
            sev2 = he.evaluate_heldout(
                hier_pol,
                "sapling_planting",
                seed=int(seed) + 5000,
                num_trials=int(select_heldout),
                gravity_g=eff_grav,
                covering=eff_cov,
                workers=min(int(workers), int(select_heldout)),
            )
            sel_p = int(sev2["passed_count"])
            sel_t = int(sev2["total_trials"])
        score2 = (
            float(ev2["passed_count"]) * 100.0
            + float(sel_p) * 25.0
            + float(up2) * 10.0
            - float(np.mean([float(r["xy_err_mm"]) for r in ev2["trials"].values()])) * 0.01
        )
        if score2 > best_score2 or best_hier is None:
            best_score2 = score2
            best_hier = hier_pol
            best_eval = ev2
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_path, best_hier)
        rec2 = {
            "stage": "stage2",
            "round": rd,
            "beta": round(beta, 4),
            "samples": int(x_cat2.shape[0]),
            "loss_bal": round(lb, 6),
            "loss_man": round(lm, 6),
            "e2e_canon": f"{ev2['passed_count']}/{ev2['total_trials']}",
            "upright": f"{up2}/{ev2['total_trials']}",
            "sel_heldout": f"{sel_p}/{sel_t}" if sel_t > 0 else "0/0",
        }
        s2_hist.append(rec2)
        print(json.dumps(rec2), flush=True)
        sel_ok2 = (int(select_heldout) <= 0) or (sel_t > 0 and sel_p >= int(math.ceil(0.85 * sel_t)))
        if ev2["passed"] and sel_ok2 and rd >= 2:
            par_chk = ra.verify_hierarchical_recurrent_policy_parity(hier_pol, seq_steps=16, seed=int(seed))
            if par_chk["passed"]:
                best_hier = hier_pol
                best_eval = ev2
                if out_path is not None:
                    write_json_ascii(out_path, best_hier)
                break

    assert best_hier is not None and best_eval is not None
    parity = ra.verify_hierarchical_recurrent_policy_parity(best_hier, seq_steps=16, seed=int(seed))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_ascii(out_path, best_hier)
    if parity_out_path is not None:
        parity_out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_ascii(parity_out_path, parity)
    return {
        "task": "sapling_planting",
        "arch": "hierarchical_decoupled_gru",
        "hierarchical": True,
        "handoff_step": int(handoff_step),
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stage1_history": s1_hist,
        "stage2_history": s2_hist,
        "best_eval": best_eval,
        "parity": {
            "passed": parity["passed"],
            "max_abs_diff_stdlib_vs_numpy": parity["max_abs_diff_stdlib_vs_numpy"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distill Milestone 23 assembly/planting policies with decoupled actor."
    )
    parser.add_argument("--task", choices=SUPPORTED_ASSEMBLY_TASKS, required=True)
    parser.add_argument("--arch", choices=("decoupled", "decoupled_gru", "mlp"), default="decoupled")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--episodes-per-round", type=int, default=8)
    parser.add_argument("--bal-hidden", type=str, default="160,160")
    parser.add_argument("--man-hidden", type=str, default="160,160")
    parser.add_argument("--gru-dim", type=int, default=128)
    parser.add_argument("--chunk-len", type=int, default=128)
    parser.add_argument("--transition-weight", type=float, default=0.0)
    parser.add_argument("--pinch-window-weight", type=float, default=1.0)
    parser.add_argument(
        "--bal-pinch-weight",
        type=float,
        default=1.0,
        help="Balance-branch step loss multiplier during sapling_planting pinch/lift window",
    )
    parser.add_argument(
        "--hand-muscle-weight",
        type=float,
        default=0.0,
        help="Minimum F0 loss weight floor for 62 finger/thumb muscles (0 disables boost)",
    )
    parser.add_argument("--dock-window-weight", type=float, default=1.0)
    parser.add_argument("--torque-loss-weight", type=float, default=0.0)
    parser.add_argument("--rescue-tilt-deg", type=float, default=0.0)
    parser.add_argument("--rescue-steps", type=int, default=35)
    parser.add_argument("--no-initial-pose-feedback", action="store_true")
    parser.add_argument("--select-heldout", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--ep-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--lr-decay", type=float, default=0.90)
    parser.add_argument("--beta-min", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--init-policy", type=Path, default=None)
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--stage1-rounds", type=int, default=None)
    parser.add_argument("--stage2-rounds", type=int, default=None)
    parser.add_argument("--stage1-gru-dim", type=int, default=None)
    parser.add_argument("--stage2-gru-dim", type=int, default=None)
    parser.add_argument("--stage1-gate-min", type=int, default=0)
    parser.add_argument(
        "--resume-stage1",
        type=Path,
        default=None,
        help="Path to saved Stage-1 GRU JSON to freeze Stage-1 and start hierarchical sapling_planting at Stage-2",
    )
    parser.add_argument(
        "--init-stage1",
        type=Path,
        default=None,
        help="Path to saved Stage-1 GRU JSON to warm-start and continue Stage-1 DAgger",
    )
    parser.add_argument(
        "--init-stage2",
        type=Path,
        default=None,
        help="Path to saved Stage-2 or hierarchical GRU JSON to warm-start Stage-2 DAgger",
    )
    parser.add_argument(
        "--stage2-man-ema-alpha",
        type=float,
        default=1.0,
        help="Stage-2 teacher manip-branch EMA smoothing alpha in (0, 1] (1.0 disables EMA)",
    )
    parser.add_argument(
        "--stage2-bal-handoff-weight",
        type=float,
        default=None,
        help="Opt-in Stage-2 balance-branch step loss peak weight at handoff (None preserves default)",
    )
    parser.add_argument(
        "--stage2-high-clearance",
        action="store_true",
        help="Opt-in high-clearance Stage-2 sapling extraction & deeper crouch teacher (default False)",
    )
    parser.add_argument(
        "--filter-s1-success",
        action="store_true",
        help="Opt-in Stage-1 sapling buffer filter keeping only clean seated teacher demos & lifted recoveries (default False)",
    )
    parser.add_argument(
        "--best-of-teacher-s1",
        action="store_true",
        help="Opt-in best-of-mode Stage-1 sapling teacher collection (fb=F -> fb=T -> squeeze=15N fallback, default False)",
    )
    parser.add_argument(
        "--stage1-lift-height-m",
        type=float,
        default=None,
        help="Opt-in Stage-1 sapling lift height in meters (None preserves default)",
    )
    parser.add_argument(
        "--stage1-squeeze-n",
        type=float,
        default=None,
        help="Opt-in Stage-1 sapling pinch squeeze force in Newtons (None preserves default)",
    )
    parser.add_argument(
        "--no-stage1-reactive-grasp",
        action="store_true",
        help="Disable Stage-1 sapling reactive tactile state machine for smoother Markovian demos (default False)",
    )
    parser.add_argument(
        "--sapling-scene-layout",
        type=str,
        default=spp.DEFAULT_SAPLING_SCENE_LAYOUT,
        choices=tuple(spp.SAPLING_SCENE_LAYOUTS.keys()),
        help="Declared sapling_planting scene layout (default v1)",
    )
    parser.add_argument(
        "--sapling-teacher-profile",
        type=str,
        default=spp.DEFAULT_SAPLING_TEACHER_PROFILE,
        choices=spp.VALID_SAPLING_TEACHER_PROFILES,
        help="Declared sapling_planting QP teacher profile (default v1)",
    )
    parser.add_argument(
        "--modular-teacher-profile",
        type=str,
        default=mpa.DEFAULT_MODULAR_TEACHER_PROFILE,
        choices=mpa.VALID_MODULAR_TEACHER_PROFILES,
        help="Declared modular_plastic_assembly QP teacher profile (default v1)",
    )
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--covering", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-steps", type=int, default=2600)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--parity-out", type=Path, default=None)
    args = parser.parse_args(argv)

    bh = tuple(int(x) for x in args.bal_hidden.split(","))
    mh = tuple(int(x) for x in args.man_hidden.split(","))
    report = distill_assembly_policy(
        task=args.task,
        arch=args.arch,
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        bal_hidden=(bh[0], bh[1]),
        man_hidden=(mh[0], mh[1]),
        gru_dim=args.gru_dim,
        chunk_len=args.chunk_len,
        transition_weight=args.transition_weight,
        pinch_window_weight=args.pinch_window_weight,
        bal_pinch_weight=args.bal_pinch_weight,
        hand_muscle_weight=args.hand_muscle_weight,
        dock_window_weight=args.dock_window_weight,
        torque_loss_weight=args.torque_loss_weight,
        rescue_tilt_deg=args.rescue_tilt_deg,
        rescue_steps=args.rescue_steps,
        use_initial_pose_feedback=not args.no_initial_pose_feedback,
        select_heldout=args.select_heldout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        ep_batch_size=args.ep_batch_size,
        lr=args.lr,
        lr_decay=args.lr_decay,
        beta_min=args.beta_min,
        weight_decay=args.weight_decay,
        init_policy_path=args.init_policy,
        workers=args.workers,
        device=args.device,
        max_steps=args.max_steps,
        out_path=args.out,
        parity_out_path=args.parity_out,
        seed=args.seed,
        gravity_g=float(args.gravity_g),
        covering=args.covering,
        hierarchical=bool(args.hierarchical),
        stage1_rounds=args.stage1_rounds,
        stage2_rounds=args.stage2_rounds,
        stage1_gru_dim=args.stage1_gru_dim,
        stage2_gru_dim=args.stage2_gru_dim,
        stage1_gate_min=args.stage1_gate_min,
        resume_stage1_path=args.resume_stage1,
        init_stage1_path=args.init_stage1,
        init_stage2_path=args.init_stage2,
        stage2_man_ema_alpha=args.stage2_man_ema_alpha,
        stage2_bal_handoff_weight=args.stage2_bal_handoff_weight,
        stage2_high_clearance=bool(args.stage2_high_clearance),
        filter_s1_success=bool(args.filter_s1_success),
        best_of_teacher_s1=bool(args.best_of_teacher_s1),
        stage1_lift_height_m=args.stage1_lift_height_m,
        stage1_squeeze_n=args.stage1_squeeze_n,
        stage1_reactive_grasp=not bool(args.no_stage1_reactive_grasp),
        sapling_scene_layout=args.sapling_scene_layout,
        sapling_teacher_profile=args.sapling_teacher_profile,
        modular_teacher_profile=args.modular_teacher_profile,
    )
    print(json.dumps(report, indent=2))
    return 0 if (report["best_eval"]["passed"] and report["parity"]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
