#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""F0-weighted beta-annealed DAgger distillation for Milestone 22 domestic policies.

Distills deterministic floating-base 416-muscle domestic QP teachers
(``UnweldedFruitJuicingController``, ``UnweldedPancakeCookingController``, or
``UnweldedLaundryHandlingController``) into self-contained pure-ASCII
``humanoid-robotics/anthro-domestic-policy/1`` JSON neural policies
(``1531 -> 416``) with live ``SafetyHarnessRig`` enforcement and paired float32
stdlib-vs-NumPy inference parity fixtures.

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
from rl.distill_qp_policy import (  # noqa: E402
    _NumpyAdamMLP,
    compute_f0_loss_weights,
)
from rl.domestic_env import (  # noqa: E402
    DOMESTIC_OBS_DIM,
    SUPPORTED_DOMESTIC_TASKS,
    build_domestic_policy_dict,
    extract_domestic_obs,
    verify_domestic_policy_parity,
)
from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    OBS_CLIP_DEFAULT,
    encode_f32_b64,
    write_json_ascii,
)
from tools.anthro import (  # noqa: E402
    compose_anthro_scene,
    fruit_juicing_qp as fjq,
    laundry_handling_qp as lhq,
    pancake_cooking_qp as pcq,
    safety_harness_rig as shr,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)


@functools.lru_cache(maxsize=1)
def _get_manip_muscle_indices() -> tuple[int, ...]:
    """Return cached 126 manipulation-branch actuator indices."""
    return da.load_muscle_branch_partition()[1]


def _sync_teacher_aprev(teacher: Any, ctrl: np.ndarray) -> None:
    """Sync domestic teacher internal action memory to executed ``ctrl``."""
    c = np.clip(ctrl[:ACTION_DIM], 0.0, 1.0)
    st1 = getattr(teacher, "stage1", None)
    if st1 is not None:
        sb1 = getattr(st1, "stand_balance", None)
        if sb1 is not None and hasattr(sb1, "_a_prev"):
            leg_m = getattr(st1, "_leg_musc", None)
            if leg_m is not None:
                sb1._a_prev[leg_m] = c[leg_m]
            else:
                sb1._a_prev[:ACTION_DIM] = c
        if hasattr(st1, "ap"):
            st1.ap[:ACTION_DIM] = c
    for bal_attr in ("balance", "stand_balance", "s2_balance"):
        bal_obj = getattr(teacher, bal_attr, None)
        if bal_obj is not None and hasattr(bal_obj, "_a_prev"):
            bal_obj._a_prev[:ACTION_DIM] = c


def _step_domestic_episode(
    *,
    task: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    monitor: shr.SafetyRigMonitor,
    compiled: Any | None,
    teacher: Any | None,
    beta: float,
    total_steps: int,
    flip_target: str = "plate",
    garment_tier: str = "hinged_garment",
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
    flip_window_weight: float = 1.0,
    fold_window_weight: float = 1.0,
    pinch_window_weight: float = 1.0,
    handoff_weight: float = 1.0,
    stage2_man_ema_alpha: float = 1.0,
) -> dict[str, Any]:
    """Run one domestic episode (teacher/DAgger collection, hybrid, or pure zero-QP eval)."""
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    dt_sub = float(model.opt.timestep)
    frame_skip = 5
    fbuf = np.zeros(6, dtype=np.float64)
    push_vec = np.asarray(push_force_n, dtype=np.float64)
    has_push = bool(np.linalg.norm(push_vec) > 1e-6 and push_duration_s > 0.0)
    push_t0 = float(push_start_s)
    push_t1 = push_t0 + float(push_duration_s)
    dart_pushes: list[tuple[int, int, np.ndarray]] = []
    if float(dart_push_n) > 1e-6 and rng is not None:
        stride = 140 if task != "fruit_juicing" else 190
        for p_start in range(35, max(36, int(total_steps) - 70), stride):
            jit = int(rng.integers(-18, 19))
            s0 = max(15, p_start + jit)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(0.55 * float(dart_push_n), float(dart_push_n)))
            pvec = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0], dtype=np.float64)
            dart_pushes.append((s0, s0 + 12, pvec))

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    weight_list: list[float] = []
    s2_ema_a = float(stage2_man_ema_alpha)
    use_s2_man_ema = bool(stage1_compiled is not None and 0.0 < s2_ema_a < 1.0)
    s2_man_idx: list[int] = list(_get_manip_muscle_indices()) if use_s2_man_ema else []
    s2_man_ema_buf: np.ndarray | None = None
    ra.reset_any_policy_numpy(compiled)
    ra.reset_any_policy_numpy(stage1_compiled)
    end_tilt = 0.0
    rescue_rem = 0
    effective_stop = (
        min(int(total_steps), int(stop_step)) if stop_step is not None else int(total_steps)
    )
    c_lo, c_hi = collect_range if collect_range is not None else (0, int(total_steps))

    # Task-specific handles & accumulators
    if task == "fruit_juicing":
        primary_bid = int(model.body(fjq.FRUIT_BODY_NAME).id)
        fruit_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fjq.FRUIT_GEOM_NAME))
        plunger_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fjq.JUICER_PLUNGER_GEOM)
        )
        jbase_bid = int(model.body(fjq.JUICER_BASE_BODY).id)
        cup_sid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_press_cup_site")
        )
        lever_qadr = int(
            model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fjq.JUICER_LEVER_JOINT)
            ]
        )
        all_hand_bids = frozenset(
            int(model.body(nm).id)
            for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )
        max_lever = 0.0
        max_crush = 0.0
        juice_ml = 0.0
        fruit_loaded = False
        min_bcos = 1.0
        pinches = 0
    elif task == "pancake_cooking":
        primary_bid = int(model.body(pcq.PANCAKE_BODY_NAME).id)
        pk_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.PANCAKE_GEOM_NAME))
        hot_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.GRIDDLE_HOT_GEOM))
        plate_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.PLATE_TOP_GEOM))
        blade_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.SPATULA_BLADE_GEOM)
        )
        hand_arm_bids = frozenset(
            int(model.body(nm).id)
            for nm in (
                list(wqp.HAND_COLLISION_BODIES_L)
                + list(wqp.HAND_COLLISION_BODIES_R)
                + ["radius_l", "ulna_l", "radius_r", "ulna_r"]
            )
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )
        side_a_s = 0.0
        side_b_s = 0.0
        centered = False
        spat_sub = 0
        hot_contacts = 0
        floor_drop = False
        end_pk_cos = 1.0
        end_on_plate = False
        end_on_griddle = False
        gx, gy = pcq.GRIDDLE_CENTER_XY
        px, py = pcq.PLATE_CENTER_XY
    else:
        panel_bids = (
            tuple(int(model.body(nm).id) for nm in lhq.GARMENT_PANEL_BODIES)
            if garment_tier == "hinged_garment"
            else ()
        )
        primary_bid = panel_bids[0] if panel_bids else -1
        hinge_qadrs = (
            tuple(
                int(
                    model.jnt_qposadr[
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                    ]
                )
                for jn in lhq.FOLD_HINGE_NAMES
            )
            if garment_tier == "hinged_garment"
            else ()
        )
        init_gm = lhq._measure_garment_geometry(
            model, data, garment_tier=garment_tier, panel_bids=panel_bids
        )
        init_area = init_gm["area_m2"]
        min_area_ratio = 1.0
        min_g_z = init_gm["min_z_m"]
        end_in_basket = 0.0
        cur_gm = init_gm

    for step_k in range(effective_stop):
        prog = float(step_k) / max(1.0, float(total_steps))
        if task == "fruit_juicing":
            f_up = data.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            obs = extract_domestic_obs(
                model,
                data,
                task=task,
                primary_bid=primary_bid,
                monitor=monitor,
                primary_state_vec=(float(f_up[0]), float(f_up[1]), float(f_up[2])),
                task_metric_vec=(float(data.qpos[lever_qadr]), juice_ml / 50.0, 0.0),
                hazard_signal=float(pinches > 0),
                progress_norm=prog,
            )
        elif task == "pancake_cooking":
            pk_up = data.body(primary_bid).xmat.reshape(3, 3)[:, 2]
            obs = extract_domestic_obs(
                model,
                data,
                task=task,
                primary_bid=primary_bid,
                monitor=monitor,
                primary_state_vec=(float(pk_up[0]), float(pk_up[1]), float(pk_up[2])),
                task_metric_vec=(
                    side_a_s / 2.0,
                    side_b_s / 2.0,
                    1.0 if flip_target == "griddle" else 0.0,
                ),
                hazard_signal=float(hot_contacts > 0),
                progress_norm=prog,
            )
        else:
            h_vals = (
                tuple(float(data.qpos[q]) / math.pi for q in hinge_qadrs)
                if hinge_qadrs
                else (cur_gm["span_x_m"], cur_gm["span_y_m"], cur_gm["min_z_m"])
            )
            obs = extract_domestic_obs(
                model,
                data,
                task=task,
                primary_bid=primary_bid,
                monitor=monitor,
                primary_state_vec=(float(h_vals[0]), float(h_vals[1]), float(h_vals[2])),
                task_metric_vec=(
                    cur_gm["area_m2"] / max(init_area, 1e-6),
                    cur_gm["in_basket_fraction"],
                    cur_gm["min_z_m"],
                ),
                hazard_signal=0.0,
                progress_norm=prog,
            )

        in_frozen_s1 = bool(
            stage1_compiled is not None
            and handoff_step is not None
            and step_k < int(handoff_step)
        )
        u_teacher: np.ndarray | None = None
        if in_frozen_s1:
            ctrl = np.asarray(ra.step_any_policy_numpy(stage1_compiled, obs), dtype=np.float64)
            if use_s2_man_ema:
                s2_man_ema_buf = ctrl.copy()
            if (
                float(stage1_end_jitter_sigma) > 0.0
                and rng is not None
                and handoff_step is not None
                and step_k >= int(handoff_step) - 50
            ):
                ctrl = np.clip(
                    ctrl + rng.normal(0.0, float(stage1_end_jitter_sigma), size=ctrl.shape),
                    0.0,
                    1.0,
                )
        else:
            if (
                stage1_compiled is not None
                and handoff_step is not None
                and step_k == int(handoff_step)
            ):
                if teacher is not None and hasattr(teacher, "_step_k"):
                    teacher._step_k = int(handoff_step)
                ra.reset_any_policy_numpy(compiled)
                rescue_rem = 0

            t_info: dict[str, Any] | None = None
            if teacher is not None:
                u_teacher, t_info = teacher.compute_ctrl(model, data)
                if use_s2_man_ema and s2_man_idx:
                    u_t_raw = np.asarray(u_teacher, dtype=np.float64)
                    if s2_man_ema_buf is None:
                        s2_man_ema_buf = u_t_raw.copy()
                    else:
                        s2_man_ema_buf = (1.0 - s2_ema_a) * s2_man_ema_buf + s2_ema_a * u_t_raw
                    u_teacher = u_t_raw.copy()
                    u_teacher[s2_man_idx] = s2_man_ema_buf[s2_man_idx]
                if collect and c_lo <= step_k < c_hi:
                    obs_list.append(obs)
                    act_list.append(np.asarray(u_teacher, dtype=np.float32))
                    step_w = 1.0
                    if task == "pancake_cooking" and float(flip_window_weight) > 1.0:
                        t_phase = str((t_info or {}).get("phase", ""))
                        if t_phase in (
                            "s2_spatula_slide_under",
                            "s2_spatula_lift_clear",
                            "s2_spatula_move_to_drop",
                            "s2_spatula_flip_invert",
                        ):
                            step_w = float(flip_window_weight)
                        elif t_phase.startswith("s2_spatula_"):
                            step_w = max(1.0, 0.75 * float(flip_window_weight))
                    elif task == "laundry_handling" and float(fold_window_weight) > 1.0:
                        t_phase = str((t_info or {}).get("phase", ""))
                        if t_phase in (
                            "s0_raise_clear_board",
                            "s1_fold1_approach_lever",
                            "s1_fold1_press_wing_left",
                        ):
                            # Cold-start h_man=0 raise + Fold-1 lever press needs full weight
                            # so the right arm clears z=1.30m and engages board_left_lever cleanly!
                            step_w = float(fold_window_weight)
                        elif t_phase in (
                            "s2_fold2_press_wing_front",
                            "s3_transfer_tilt_to_basket",
                            "s3_transfer_hold_tilt",
                        ):
                            step_w = max(1.0, 0.75 * float(fold_window_weight))
                        elif "approach_lever" in t_phase or "release_wing" in t_phase:
                            step_w = max(1.0, 0.55 * float(fold_window_weight))
                    elif (
                        task == "fruit_juicing"
                        and float(pinch_window_weight) > 1.0
                        and (handoff_step is None or step_k < int(handoff_step))
                    ):
                        # Up-weight Stage-1 pre_grasp / pinch_close / lift (160..610),
                        # cold-start hover (0..160) & place (850..1070) on man_branch only.
                        if 160 <= step_k < 610:
                            step_w = float(pinch_window_weight)
                        elif step_k < 160 or (850 <= step_k < 1070):
                            step_w = max(1.0, 0.65 * float(pinch_window_weight))
                    elif (
                        task == "fruit_juicing"
                        and handoff_step is not None
                        and step_k >= int(handoff_step)
                        and float(handoff_weight) > 1.0
                    ):
                        s2_loc = step_k - int(handoff_step)
                        if s2_loc < 45:
                            step_w = float(handoff_weight)
                        elif 45 <= s2_loc < 480:
                            step_w = max(1.0, 0.75 * float(handoff_weight))
                        elif 480 <= s2_loc < 650:
                            step_w = max(1.0, 0.60 * float(handoff_weight))
                    weight_list.append(float(step_w))

            if compiled is not None and teacher is None:
                ctrl = np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float64)
            elif compiled is not None and float(beta) < 1.0:
                u_stu = np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float64)
                assert u_teacher is not None
                tilt_now = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
                pz_now = float(data.body(pelvis_id).xpos[2])
                if (
                    float(rescue_tilt_deg) > 0.0
                    and rescue_rem <= 0
                    and (tilt_now > float(rescue_tilt_deg) or pz_now < 0.85)
                ):
                    rescue_rem = max(1, int(rescue_steps))
                if rescue_rem > 0:
                    ctrl = u_teacher
                    rescue_rem -= 1
                else:
                    # Smooth convex DAgger blending (zero 100 Hz Bernoulli chatter!).
                    ctrl = float(beta) * u_teacher + (1.0 - float(beta)) * u_stu
            else:
                assert u_teacher is not None
                ctrl = u_teacher
                if float(dart_action_sigma) > 0.0 and rng is not None:
                    ctrl = np.clip(
                        u_teacher
                        + rng.normal(0.0, float(dart_action_sigma), size=u_teacher.shape),
                        0.0,
                        1.0,
                    )

        active_dart_push: np.ndarray | None = None
        if dart_pushes and not in_frozen_s1:
            for ps0, ps1, pvec in dart_pushes:
                if ps0 <= step_k < ps1:
                    active_dart_push = pvec
                    break

        data.ctrl[:ACTION_DIM] = ctrl
        # Anchor teacher smoothness state to actual executed ctrl during DAgger/DART
        # so _a_prev never diverges into an unexecuted parallel trajectory (zero phase lag!).
        if teacher is not None and not in_frozen_s1:
            _sync_teacher_aprev(teacher, ctrl)
        aborted = False
        for _ in range(frame_skip):
            data.xfrc_applied[:] = 0.0
            if has_push and push_t0 <= float(data.time) < push_t1:
                data.xfrc_applied[torso_id, :3] = push_vec
            elif active_dart_push is not None:
                data.xfrc_applied[torso_id, :3] = active_dart_push
            mujoco.mj_step(model, data)
            snap = monitor.sample_substep(model, data)
            if not snap["nan_free"]:
                aborted = True
                break
            if task == "fruit_juicing":
                max_lever = max(max_lever, float(data.qpos[lever_qadr]))
                f_xyz = data.body(primary_bid).xpos
                cup_xyz = data.site_xpos[cup_sid]
                f_center = f_xyz + fjq.FRUIT_HALF_CYL_M * data.body(primary_bid).xmat.reshape(
                    3, 3
                )[:, 2]
                in_cup = bool(
                    math.hypot(float(f_center[0] - cup_xyz[0]), float(f_center[1] - cup_xyz[1]))
                    < 0.088
                    and (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.030)
                    <= float(f_center[2])
                    <= (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.185)
                )
                if in_cup:
                    fruit_loaded = True
                min_bcos = min(min_bcos, float(data.body(jbase_bid).xmat[8]))
                crush = 0.0
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == plunger_gid and g2 == fruit_gid) or (
                        g2 == plunger_gid and g1 == fruit_gid
                    ):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(model, data, cid, fbuf)
                        crush += abs(float(fbuf[0]))
                    elif g1 == plunger_gid or g2 == plunger_gid:
                        ob = int(model.geom_bodyid[g2 if g1 == plunger_gid else g1])
                        if ob in all_hand_bids and float(con.dist) < -0.008:
                            pinches += 1
                if crush > max_crush:
                    max_crush = crush
                if in_cup and crush > fjq.CRUSH_FORCE_THRESHOLD_N:
                    juice_ml = min(
                        fjq.MAX_CITRUS_YIELD_ML,
                        juice_ml
                        + fjq.YIELD_ML_PER_NS * (crush - fjq.CRUSH_FORCE_THRESHOLD_N) * dt_sub,
                    )
            elif task == "pancake_cooking":
                pk_xyz = data.body(primary_bid).xpos
                pk_z = float(pk_xyz[2])
                if pk_z < compose_anthro_scene.WORKBENCH_SURFACE_Z - 0.10:
                    floor_drop = True
                pk_cos = float(data.body(primary_bid).xmat[8])
                on_grid = False
                on_plt = False
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == pk_gid and g2 == hot_gid) or (g2 == pk_gid and g1 == hot_gid):
                        on_grid = True
                    elif (g1 == pk_gid and g2 == plate_gid) or (g2 == pk_gid and g1 == plate_gid):
                        on_plt = True
                    elif (g1 == pk_gid and g2 == blade_gid) or (g2 == pk_gid and g1 == blade_gid):
                        spat_sub += 1
                    elif g1 == hot_gid or g2 == hot_gid:
                        ob = int(model.geom_bodyid[g2 if g1 == hot_gid else g1])
                        if ob in hand_arm_bids:
                            hot_contacts += 1
                if on_grid:
                    if math.hypot(float(pk_xyz[0]) - gx, float(pk_xyz[1]) - gy) <= 0.085:
                        centered = True
                    if pk_cos > 0.85:
                        side_a_s += dt_sub
                    elif pk_cos < -0.85:
                        side_b_s += dt_sub
                end_pk_cos = pk_cos
                end_on_plate = bool(
                    on_plt
                    or (
                        math.hypot(float(pk_xyz[0]) - px, float(pk_xyz[1]) - py) <= 0.138
                        and abs(pk_z - (pcq.PLATE_SURFACE_Z + pcq.PANCAKE_HALF_H_M)) <= 0.025
                    )
                )
                end_on_griddle = bool(
                    on_grid
                    or (
                        math.hypot(float(pk_xyz[0]) - gx, float(pk_xyz[1]) - gy) <= 0.125
                        and abs(pk_z - (pcq.GRIDDLE_SURFACE_Z + pcq.PANCAKE_HALF_H_M)) <= 0.025
                    )
                )
        data.xfrc_applied[:] = 0.0
        if aborted:
            break
        if task == "laundry_handling":
            cur_gm = lhq._measure_garment_geometry(
                model, data, garment_tier=garment_tier, panel_bids=panel_bids
            )
            min_area_ratio = min(min_area_ratio, cur_gm["area_m2"] / max(init_area, 1e-6))
            min_g_z = min(min_g_z, cur_gm["min_z_m"])
            end_in_basket = cur_gm["in_basket_fraction"]
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        if collect:
            pel_z_now = float(data.body(pelvis_id).xpos[2])
            tet_now = float(monitor.last_step.get("tether_tension_n", 0.0) or 0.0)
            # Stop collecting BEFORE tether arrest so dangling-from-harness states
            # never poison the DAgger training dataset!
            if pel_z_now < 0.85 or tet_now > 2.0 or end_tilt > 18.0:
                if len(obs_list) > 5:
                    del obs_list[-5:]
                    del act_list[-5:]
                    del weight_list[-5:]
                break

    rig_sum = monitor.summary()
    base_ok = bool(
        rig_sum["nan_free"]
        and rig_sum["non_rubber_floor_contacts"] == 0
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
        and end_tilt <= 16.0
    )
    if task == "fruit_juicing":
        passed = bool(
            base_ok
            and fruit_loaded
            and max_lever >= 0.48
            and max_crush >= 20.0
            and juice_ml >= 30.0
            and min_bcos >= 0.96
            and pinches == 0
        )
        metrics: dict[str, Any] = {
            "fruit_loaded_in_cup": fruit_loaded,
            "max_lever_rad": round(max_lever, 4),
            "max_crush_force_n": round(max_crush, 2),
            "juice_yield_ml": round(juice_ml, 2),
            "min_base_upright_cos": round(min_bcos, 5),
            "finger_pinch_penetrations": int(pinches),
        }
    elif task == "pancake_cooking":
        target_ok = (
            (end_on_griddle and side_b_s >= pcq.COOK_TARGET_SIDE_B_S)
            if flip_target == "griddle"
            else end_on_plate
        )
        passed = bool(
            base_ok
            and hot_contacts == 0
            and centered
            and side_a_s >= pcq.COOK_TARGET_SIDE_A_S
            and spat_sub >= 20
            and not floor_drop
            and end_pk_cos <= -0.95
            and target_ok
        )
        metrics = {
            "batter_centered_on_griddle": centered,
            "side_a_cook_s": round(side_a_s, 3),
            "side_b_cook_s": round(side_b_s, 3),
            "spatula_contact_substeps": int(spat_sub),
            "end_pancake_up_cos": round(end_pk_cos, 4),
            "end_on_plate": end_on_plate,
            "end_on_griddle": end_on_griddle,
            "floor_drop": floor_drop,
            "hot_zone_hand_contacts": int(hot_contacts),
        }
    else:
        floor_drop = bool(min_g_z < compose_anthro_scene.WORKBENCH_SURFACE_Z - 0.10)
        passed = bool(
            base_ok
            and min_area_ratio <= 0.50
            and end_in_basket >= 0.99
            and not floor_drop
        )
        metrics = {
            "min_folded_area_ratio": round(min_area_ratio, 4),
            "end_in_basket_fraction": round(end_in_basket, 4),
            "min_garment_z_m": round(min_g_z, 4),
            "floor_drop": floor_drop,
        }

    out: dict[str, Any] = {
        "passed": passed,
        "end_pelvis_tilt_deg": round(float(end_tilt), 3),
        "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
        "tether_peak_tension_n": rig_sum["tether_peak_tension_n"],
        "non_rubber_floor_contacts": rig_sum["non_rubber_floor_contacts"],
        "nan_free": rig_sum["nan_free"],
        **metrics,
    }
    if collect:
        out["obs"] = (
            np.stack(obs_list, axis=0)
            if obs_list
            else np.zeros((0, DOMESTIC_OBS_DIM), dtype=np.float32)
        )
        out["act"] = (
            np.stack(act_list, axis=0)
            if act_list
            else np.zeros((0, ACTION_DIM), dtype=np.float32)
        )
        out["step_weights"] = (
            np.asarray(weight_list, dtype=np.float32)
            if weight_list
            else np.zeros((0,), dtype=np.float32)
        )
    return out


def _collect_domestic_episode(job: dict[str, Any]) -> dict[str, Any]:
    """Collect one domestic DAgger episode (worker-safe for multiprocessing spawn)."""
    task = str(job["task"])
    seed = int(job["seed"])
    beta = float(job["beta"])
    dart_action_sigma = float(job.get("dart_action_sigma", 0.0))
    dart_push_n = float(job.get("dart_push_n", 0.0))
    rescue_tilt_deg = float(job.get("rescue_tilt_deg", 0.0))
    rescue_steps = int(job.get("rescue_steps", 35))
    use_pose_fb = bool(job.get("use_initial_pose_feedback", True))
    policy_dict = job["policy_dict"]
    stage1_policy_dict = job.get("stage1_policy_dict")
    handoff_step = job.get("handoff_step")
    collect_range = job.get("collect_range")
    stop_step = job.get("stop_step")
    stage1_end_jitter_sigma = float(job.get("stage1_end_jitter_sigma", 0.0))
    flip_window_weight = float(job.get("flip_window_weight", 1.0))
    fold_window_weight = float(job.get("fold_window_weight", 1.0))
    pinch_window_weight = float(job.get("pinch_window_weight", 1.0))
    handoff_weight = float(job.get("handoff_weight", 1.0))
    stage2_man_ema_alpha = float(job.get("stage2_man_ema_alpha", 1.0))
    compiled = ra.compile_any_policy_numpy(policy_dict) if policy_dict is not None else None
    stage1_compiled = (
        ra.compile_any_policy_numpy(stage1_policy_dict)
        if stage1_policy_dict is not None
        else None
    )
    rng = np.random.default_rng(seed)

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    flip_target = "plate"
    push_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_start = 0.0
    push_dur = 0.0

    if task == "fruit_juicing":
        ep_mod = seed % 100
        if ep_mod == 0:
            dx, dy, m_scale = 0.0, 0.0, 1.0
        elif ep_mod == 1:
            dx, dy, m_scale = 0.003, -0.002, 1.12
        elif ep_mod == 2:
            dx, dy, m_scale = 0.0, 0.0, 1.0
            push_force = (35.0, 0.0, 0.0)
            push_start = 14.5
            push_dur = 0.15
        else:
            dx = float(rng.uniform(-0.003, 0.003))
            dy = float(rng.uniform(-0.003, 0.003))
            m_scale = float(rng.uniform(0.92, 1.14))
            if ep_mod % 2 == 1:
                sign = 1.0 if (ep_mod % 4 == 1) else -1.0
                push_force = (sign * float(rng.uniform(18.0, 35.0)), 0.0, 0.0)
                push_start = float(rng.uniform(14.0, 15.2))
                push_dur = 0.15
        fpos = (
            fjq.FRUIT_STAGE_POS[0] + dx,
            fjq.FRUIT_STAGE_POS[1] + dy,
            fjq.FRUIT_STAGE_POS[2],
        )
        spec, _ = fjq.build_fruit_juicing_scene_spec(
            rig_config=cfg, fruit_pos_xyz=fpos, fruit_mass_scale=m_scale, lod="lod0", covering="none"
        )
        total_steps = 1860
    elif task == "pancake_cooking":
        ep_mod = seed % 100
        if ep_mod == 0:
            dx, dy, m_scale = 0.0, 0.0, 1.0
        elif ep_mod == 1:
            dx, dy, m_scale = 0.005, -0.005, 1.15
        elif ep_mod == 2:
            dx, dy, m_scale = 0.0, 0.0, 1.0
            push_force = (35.0, 0.0, 0.0)
            push_start = 5.80
            push_dur = 0.15
        else:
            dx = float(rng.uniform(-0.0065, 0.0065))
            dy = float(rng.uniform(-0.0065, 0.0065))
            m_scale = float(rng.uniform(0.90, 1.20))
            if ep_mod % 2 == 1:
                sign = 1.0 if (ep_mod % 4 == 1) else -1.0
                push_force = (sign * float(rng.uniform(18.0, 35.0)), 0.0, 0.0)
                push_start = float(rng.uniform(5.2, 6.2))
                push_dur = 0.15
        spec, _ = pcq.build_pancake_cooking_scene_spec(
            rig_config=cfg,
            pancake_dx_m=dx,
            pancake_dy_m=dy,
            pancake_mass_scale=m_scale,
            lod="lod0",
            covering="none",
        )
        total_steps = 1150
    else:
        ep_mod = seed % 100
        if ep_mod == 0:
            dx, dy, f_scale = 0.0, 0.0, 1.0
        elif ep_mod == 1:
            dx, dy, f_scale = 0.006, -0.005, 1.15
        elif ep_mod == 2:
            # Mirror +Y anchor so clean ep<3 anchors span [-5mm, +5mm] symmetrically!
            dx, dy, f_scale = -0.005, 0.005, 0.95
        else:
            dx = float(rng.uniform(-0.007, 0.007))
            dy = float(rng.uniform(-0.006, 0.006))
            f_scale = float(rng.uniform(0.90, 1.18))
        spec, _ = lhq.build_laundry_handling_scene_spec(
            rig_config=cfg,
            garment_tier="hinged_garment",
            garment_dx_m=dx,
            garment_dy_m=dy,
            friction_scale=f_scale,
            lod="lod0",
            covering="none",
        )
        total_steps = 1120

    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    if task == "fruit_juicing":
        teacher: Any = fjq.UnweldedFruitJuicingController(
            model, topo, data_ref=data, use_initial_pose_feedback=use_pose_fb
        )
    elif task == "pancake_cooking":
        teacher = pcq.UnweldedPancakeCookingController(
            model,
            topo,
            data_ref=data,
            flip_target=flip_target,
            use_initial_pose_feedback=use_pose_fb,
        )
    else:
        teacher = lhq.UnweldedLaundryHandlingController(
            model,
            topo,
            data_ref=data,
            garment_tier="hinged_garment",
            use_initial_pose_feedback=use_pose_fb,
        )
    teacher.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    return _step_domestic_episode(
        task=task,
        model=model,
        data=data,
        monitor=monitor,
        compiled=compiled,
        teacher=teacher,
        beta=beta,
        total_steps=total_steps,
        flip_target=flip_target,
        garment_tier="hinged_garment",
        push_force_n=push_force,
        push_start_s=push_start,
        push_duration_s=push_dur,
        dart_action_sigma=dart_action_sigma,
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
        flip_window_weight=flip_window_weight,
        fold_window_weight=fold_window_weight,
        pinch_window_weight=pinch_window_weight,
        handoff_weight=handoff_weight,
        stage2_man_ema_alpha=stage2_man_ema_alpha,
    )


def evaluate_domestic_policy_float64(
    policy: dict[str, Any],
    *,
    task: str,
) -> dict[str, Any]:
    """Independently evaluate a zero-QP domestic neural policy on float64 CPU MuJoCo 4.1.0."""
    compiled = ra.compile_any_policy_numpy(policy)
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    trials: dict[str, Any] = {}
    passed_count = 0

    if task == "fruit_juicing":
        eval_specs = fjq.build_default_fruit_juicing_trials()[:3]
        for st in eval_specs:
            fpos = (
                fjq.FRUIT_STAGE_POS[0] + float(st.fruit_dx_m),
                fjq.FRUIT_STAGE_POS[1] + float(st.fruit_dy_m),
                fjq.FRUIT_STAGE_POS[2],
            )
            spec, _ = fjq.build_fruit_juicing_scene_spec(
                rig_config=cfg,
                fruit_pos_xyz=fpos,
                fruit_mass_scale=st.fruit_mass_scale,
                lod="lod0",
                covering="none",
            )
            m = spec.compile()
            shr.apply_safety_rig_runtime(m, cfg)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            mon = shr.SafetyRigMonitor(m, cfg)
            mon.sample_substep(m, d)
            res = _step_domestic_episode(
                task=task,
                model=m,
                data=d,
                monitor=mon,
                compiled=compiled,
                teacher=None,
                beta=0.0,
                total_steps=int(round(st.duration_s / (float(m.opt.timestep) * 5))),
                push_force_n=st.push_force_n,
                push_start_s=st.push_start_s,
                push_duration_s=st.push_duration_s,
                collect=False,
            )
            trials[st.name] = res
            if res["passed"]:
                passed_count += 1
    elif task == "pancake_cooking":
        all_t = pcq.build_default_pancake_trials()
        eval_specs = (all_t[0], all_t[2], all_t[3])  # nominal plate, perturbed plate, mid-flip nudge
        for st in eval_specs:
            spec, _ = pcq.build_pancake_cooking_scene_spec(
                rig_config=cfg,
                pancake_dx_m=st.pancake_dx_m,
                pancake_dy_m=st.pancake_dy_m,
                pancake_mass_scale=st.pancake_mass_scale,
                lod="lod0",
                covering="none",
            )
            m = spec.compile()
            shr.apply_safety_rig_runtime(m, cfg)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            mon = shr.SafetyRigMonitor(m, cfg)
            mon.sample_substep(m, d)
            res = _step_domestic_episode(
                task=task,
                model=m,
                data=d,
                monitor=mon,
                compiled=compiled,
                teacher=None,
                beta=0.0,
                total_steps=int(round(st.duration_s / (float(m.opt.timestep) * 5))),
                flip_target=st.flip_target,
                push_force_n=st.push_force_n,
                push_start_s=st.push_start_s,
                push_duration_s=st.push_duration_s,
                collect=False,
            )
            trials[st.name] = res
            if res["passed"]:
                passed_count += 1
    else:
        eval_specs = lhq.build_default_laundry_trials()[:2]  # tier1 nominal + tier1 perturbed
        for st in eval_specs:
            spec, _ = lhq.build_laundry_handling_scene_spec(
                rig_config=cfg,
                garment_tier="hinged_garment",
                garment_dx_m=st.garment_dx_m,
                garment_dy_m=st.garment_dy_m,
                friction_scale=st.friction_scale,
                lod="lod0",
                covering="none",
            )
            m = spec.compile()
            shr.apply_safety_rig_runtime(m, cfg)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            mon = shr.SafetyRigMonitor(m, cfg)
            mon.sample_substep(m, d)
            res = _step_domestic_episode(
                task=task,
                model=m,
                data=d,
                monitor=mon,
                compiled=compiled,
                teacher=None,
                beta=0.0,
                total_steps=int(round(st.duration_s / (float(m.opt.timestep) * 5))),
                garment_tier="hinged_garment",
                collect=False,
            )
            trials[st.name] = res
            if res["passed"]:
                passed_count += 1

    total = len(trials)
    return {
        "task": task,
        "passed_count": passed_count,
        "total_trials": total,
        "passed": bool(passed_count == total and total > 0),
        "trials": trials,
    }


def _eval_fruit_juicing_stage1_hybrid_worker(
    payload: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Evaluate (Skill-1 GRU -> Stage-2 QP teacher) on one fruit_juicing trial."""
    stage1_pol = payload["stage1_policy"]
    handoff_step = int(payload["handoff_step"])
    use_pose_fb = bool(payload["use_initial_pose_feedback"])
    name = str(payload["name"])
    dx = float(payload["dx_m"])
    dy = float(payload["dy_m"])
    m_scale = float(payload["mass_scale"])
    pf = tuple(float(v) for v in payload["push_force_n"])
    pt = float(payload["push_start_s"])
    pd = float(payload["push_duration_s"])
    total_steps = int(payload["total_steps"])

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    fpos = (
        fjq.FRUIT_STAGE_POS[0] + dx,
        fjq.FRUIT_STAGE_POS[1] + dy,
        fjq.FRUIT_STAGE_POS[2],
    )
    spec, _ = fjq.build_fruit_juicing_scene_spec(
        rig_config=cfg,
        fruit_pos_xyz=fpos,
        fruit_mass_scale=m_scale,
        lod="lod0",
        covering="none",
    )
    m = spec.compile()
    shr.apply_safety_rig_runtime(m, cfg)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    topo = wqp.build_coupling_topology()
    teacher = fjq.UnweldedFruitJuicingController(
        m, topo, data_ref=d, use_initial_pose_feedback=use_pose_fb
    )
    teacher.reset(0.05, float(d.time))
    mon = shr.SafetyRigMonitor(m, cfg)
    mon.sample_substep(m, d)
    s1_comp = ra.compile_any_policy_numpy(stage1_pol)
    res = _step_domestic_episode(
        task="fruit_juicing",
        model=m,
        data=d,
        monitor=mon,
        compiled=None,
        teacher=teacher,
        beta=1.0,
        total_steps=total_steps,
        push_force_n=pf,
        push_start_s=pt,
        push_duration_s=pd,
        collect=False,
        stage1_compiled=s1_comp,
        handoff_step=handoff_step,
    )
    return name, res


def evaluate_fruit_juicing_stage1_hybrid(
    stage1_policy: dict[str, Any],
    *,
    handoff_step: int,
    use_initial_pose_feedback: bool = True,
    specs: list[dict[str, Any]] | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Verify Skill-1 GRU handoff contract by continuing Stage 2 with the QP teacher."""
    if specs is None:
        jobs = [
            {
                "name": st.name,
                "stage1_policy": stage1_policy,
                "handoff_step": int(handoff_step),
                "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                "dx_m": float(st.fruit_dx_m),
                "dy_m": float(st.fruit_dy_m),
                "mass_scale": float(st.fruit_mass_scale),
                "push_force_n": list(st.push_force_n),
                "push_start_s": float(st.push_start_s),
                "push_duration_s": float(st.push_duration_s),
                "total_steps": 1860,
            }
            for st in fjq.build_default_fruit_juicing_trials()[:3]
        ]
    else:
        jobs = [
            {
                "name": str(sp["name"]),
                "stage1_policy": stage1_policy,
                "handoff_step": int(handoff_step),
                "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                "dx_m": float(sp["dx_m"]),
                "dy_m": float(sp["dy_m"]),
                "mass_scale": float(sp["mass_scale"]),
                "push_force_n": list(sp["push_force_n"]),
                "push_start_s": float(sp["push_start_s"]),
                "push_duration_s": float(sp["push_duration_s"]),
                "total_steps": 1860,
            }
            for sp in specs
        ]
    if int(workers) > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
            pairs = list(ex.map(_eval_fruit_juicing_stage1_hybrid_worker, jobs))
    else:
        pairs = [_eval_fruit_juicing_stage1_hybrid_worker(j) for j in jobs]
    trials = dict(pairs)
    passed_count = sum(1 for r in trials.values() if bool(r.get("passed", False)))
    return {
        "task": "fruit_juicing",
        "passed_count": int(passed_count),
        "total_trials": len(trials),
        "passed": bool(passed_count == len(trials) and len(trials) > 0),
        "trials": trials,
    }


class _DomesticTorchMLP:
    """GPU/CPU PyTorch Tanh MLP with cosine-annealed AdamW for sub-4e-4 MSE distillation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        *,
        seed: int,
        device: str,
        lr: float,
        weight_decay: float = 1e-5,
    ) -> None:
        import torch

        torch.manual_seed(seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._torch = torch
        self.device = torch.device(
            "cuda"
            if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        mods: list[Any] = []
        prev = in_dim
        for h in hidden_dims:
            lin = torch.nn.Linear(prev, h)
            torch.nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            torch.nn.init.zeros_(lin.bias)
            mods.append(lin)
            mods.append(torch.nn.Tanh())
            prev = h
        out_lin = torch.nn.Linear(prev, out_dim)
        torch.nn.init.orthogonal_(out_lin.weight, gain=0.1)
        torch.nn.init.constant_(out_lin.bias, 0.05)
        mods.append(out_lin)
        self.net = torch.nn.Sequential(*mods).to(self.device)
        self._weight_decay = float(weight_decay)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=float(lr), weight_decay=self._weight_decay
        )

    def train_epochs(
        self,
        x_norm: np.ndarray,
        y: np.ndarray,
        f0_weights: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        rng: np.random.Generator,
        man_weight_cap: float = 1.8,
    ) -> float:
        del weight_decay
        torch = self._torch
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=float(lr), weight_decay=self._weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, int(epochs)), eta_min=max(2e-5, float(lr) * 0.02)
        )
        x_t = torch.from_numpy(x_norm).to(self.device)
        y_t = torch.from_numpy(y).to(self.device)
        w_t = torch.from_numpy(f0_weights.reshape(1, -1)).to(self.device)
        n = int(x_t.shape[0])
        self.net.train()
        last_loss = 0.0
        for _ in range(int(epochs)):
            perm = torch.from_numpy(rng.permutation(n)).to(self.device)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                pred = self.net(x_t[idx])
                diff = pred - y_t[idx]
                loss = torch.mean(w_t * (diff * diff))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                self.optimizer.step()
                ep_loss += float(loss.detach().cpu().item())
                n_batches += 1
            sched.step()
            last_loss = ep_loss / max(1, n_batches)
        return float(last_loss)

    def to_policy_layers(self) -> list[dict[str, Any]]:
        torch = self._torch
        linears = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        layers: list[dict[str, Any]] = []
        for idx, lin in enumerate(linears):
            is_last = idx == len(linears) - 1
            w = lin.weight.detach().cpu().to(torch.float32).contiguous().numpy()
            b = lin.bias.detach().cpu().to(torch.float32).contiguous().numpy()
            out_dim, in_dim = w.shape
            layers.append(
                {
                    "name": "action_out" if is_last else f"policy_hidden_{idx}",
                    "in_dim": int(in_dim),
                    "out_dim": int(out_dim),
                    "activation": "linear" if is_last else "tanh",
                    "weight_f32_b64": encode_f32_b64(w.reshape(-1).tolist()),
                    "bias_f32_b64": encode_f32_b64(b.reshape(-1).tolist()),
                }
            )
        return layers


class _DecoupledDomesticTorchMLP:
    """Isolated two-branch (290 Leg+Trunk / 126 Arm+Hand) PyTorch trainer for domestic tasks."""

    def __init__(
        self,
        in_dim: int,
        bal_hidden: tuple[int, int],
        man_hidden: tuple[int, int],
        *,
        seed: int,
        device: str,
        lr: float,
        weight_decay: float = 1e-5,
    ) -> None:
        import torch

        torch.manual_seed(seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._torch = torch
        self.device = torch.device(
            "cuda"
            if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        self.model = da.build_torch_decoupled_actor(
            in_dim, bal_hidden=bal_hidden, man_hidden=man_hidden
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
        weight_decay: float,
        rng: np.random.Generator,
        man_weight_cap: float = 1.8,
    ) -> float:
        del weight_decay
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
        last_loss = 0.0
        for _ in range(int(epochs)):
            perm = torch.from_numpy(rng.permutation(n)).to(self.device)
            ep_loss = 0.0
            n_batches = 0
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
                ep_loss += 0.5 * (
                    float(lb.detach().cpu().item()) + float(lm.detach().cpu().item())
                )
                n_batches += 1
            sched_bal.step()
            sched_man.step()
            last_loss = ep_loss / max(1, n_batches)
        return float(last_loss)

    def to_policy_layers(self) -> list[dict[str, Any]]:
        return self.model.to_policy_layers()


def distill_domestic_policy(
    *,
    task: str,
    arch: str = "mlp",
    rounds: int = 8,
    episodes_per_round: int = 6,
    hidden_dims: tuple[int, ...] = (256, 256),
    gru_dim: int = 128,
    chunk_len: int = 128,
    transition_weight: float = 0.0,
    flip_window_weight: float = 1.0,
    fold_window_weight: float = 1.0,
    pinch_window_weight: float = 1.0,
    bal_pinch_weight: float = 1.0,
    hand_muscle_weight: float = 0.0,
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
    beta_min: float = 0.0,
    workers: int = 4,
    device: str = "auto",
    out_path: Path | None = None,
    parity_out_path: Path | None = None,
    seed: int = 22,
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
) -> dict[str, Any]:
    """Run F0-weighted beta-annealed DAgger distillation for a Milestone 22 domestic task."""
    if task not in SUPPORTED_DOMESTIC_TASKS:
        raise ValueError(f"Unsupported domestic task {task!r}")
    resume_p = Path(resume_stage1_path) if resume_stage1_path is not None else None
    init_s1_p = Path(init_stage1_path) if init_stage1_path is not None else None
    init_s2_p = Path(init_stage2_path) if init_stage2_path is not None else None
    if resume_p is not None and not (bool(hierarchical) and task == "fruit_juicing"):
        raise ValueError("--resume-stage1 requires --hierarchical with --task fruit_juicing")
    if init_s1_p is not None and not (bool(hierarchical) and task == "fruit_juicing"):
        raise ValueError("--init-stage1 requires --hierarchical with --task fruit_juicing")
    if init_s2_p is not None and not (bool(hierarchical) and task == "fruit_juicing"):
        raise ValueError("--init-stage2 requires --hierarchical with --task fruit_juicing")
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
        if task != "fruit_juicing":
            raise ValueError("--hierarchical domestic distillation is currently only for fruit_juicing")
        if arch != "decoupled_gru":
            raise ValueError("--hierarchical requires --arch decoupled_gru")
        return _distill_hierarchical_fruit_juicing(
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
            epochs=int(epochs),
            lr=float(lr),
            lr_decay=float(lr_decay),
            beta_min=float(beta_min),
            workers=int(workers),
            device=str(device),
            out_path=out_path,
            parity_out_path=parity_out_path,
            seed=int(seed),
        )
    t_start = time.monotonic()

    # Compute isometric F0 muscle loss weights on canonical model.
    cfg0 = shr.SafetyHarnessConfig()
    if task == "fruit_juicing":
        spec0, _ = fjq.build_fruit_juicing_scene_spec(rig_config=cfg0, lod="lod0", covering="none")
    elif task == "pancake_cooking":
        spec0, _ = pcq.build_pancake_cooking_scene_spec(rig_config=cfg0, lod="lod0", covering="none")
    else:
        spec0, _ = lhq.build_laundry_handling_scene_spec(
            rig_config=cfg0, garment_tier="hinged_garment", lod="lod0", covering="none"
        )
    m0 = spec0.compile()
    # Balanced F0 weights (0.6..2.5) prioritize high-F0 leg/trunk muscles while
    # keeping low-inertia wrist/finger muscles accurately supervised (prevents
    # 50 ms finger-velocity explosions that destabilize closed-loop MLP balance).
    f0_weights = compute_f0_loss_weights(m0, min_weight=0.6, max_weight=2.5)
    if float(hand_muscle_weight) > 0.0:
        f0_weights = pmu.apply_hand_muscle_weight_boost(
            m0, f0_weights, hand_weight=float(hand_muscle_weight)
        )
    man_w_cap = max(1.8, float(hand_muscle_weight))
    torque_ops = (
        pmu.build_muscle_torque_operator(m0)
        if (arch == "decoupled_gru" and float(torque_loss_weight) > 0.0)
        else None
    )

    use_torch = False
    if device != "numpy":
        try:
            import torch

            if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
                use_torch = True
                torch_dev = "cuda"
            elif device in ("torch_cpu", "cpu") or (device == "auto" and arch == "decoupled_gru"):
                use_torch = True
                torch_dev = "cpu"
            else:
                torch_dev = "cpu"
        except ImportError:
            torch_dev = "cpu"
    else:
        torch_dev = "cpu"

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    anchor_ep_count = 0
    obs_mean: np.ndarray | None = None
    obs_std: np.ndarray | None = None
    current_policy: dict[str, Any] | None = None
    best_policy: dict[str, Any] | None = None
    best_eval: dict[str, Any] | None = None
    best_rank: tuple[int, int, int, int, float, float] = (-1, -1, -1, -1, -1e9, -1e9)
    round_logs: list[dict[str, Any]] = []
    ctx = multiprocessing.get_context("spawn")
    train_rng = np.random.default_rng(int(seed) + 1000)

    # Warm-start a single actor across DAgger rounds with frozen Round-0 DART normalization
    # (std floor 1e-2 prevents 0.6-deg pelvis-tilt clipping!) and cosine LR decay per round.
    if arch == "decoupled_gru":
        if not use_torch:
            raise RuntimeError("arch='decoupled_gru' requires PyTorch")
        mlp: Any = ra.DecoupledGRUSequenceTrainer(
            DOMESTIC_OBS_DIM,
            bal_dim=int(gru_dim),
            man_dim=int(gru_dim),
            seed=seed,
            device=torch_dev,
            weight_decay=1e-5,
        )
    elif use_torch and arch == "decoupled":
        bh = (int(hidden_dims[0]), int(hidden_dims[1] if len(hidden_dims) > 1 else hidden_dims[0]))
        mlp = _DecoupledDomesticTorchMLP(
            in_dim=DOMESTIC_OBS_DIM,
            bal_hidden=bh,
            man_hidden=bh,
            seed=seed,
            device=torch_dev,
            lr=float(lr),
            weight_decay=1e-5,
        )
    elif use_torch:
        mlp = _DomesticTorchMLP(
            in_dim=DOMESTIC_OBS_DIM,
            hidden_dims=list(hidden_dims),
            out_dim=ACTION_DIM,
            seed=seed,
            device=torch_dev,
            lr=float(lr),
            weight_decay=1e-5,
        )
    else:
        mlp = _NumpyAdamMLP(
            in_dim=DOMESTIC_OBS_DIM,
            hidden_dims=list(hidden_dims),
            out_dim=ACTION_DIM,
            seed=seed,
        )

    dart_sigma_task = 0.010 if task == "fruit_juicing" else 0.012
    dart_push_task = 14.0 if task == "fruit_juicing" else 18.0

    for r_idx in range(int(rounds)):
        base_beta = 1.0 if r_idx == 0 else max(float(beta_min), 0.72 * (0.72 ** (r_idx - 1)))
        n_eps_round = (
            max(int(episodes_per_round), 10)
            if (r_idx == 0 and int(rounds) > 1 and int(episodes_per_round) >= 4)
            else int(episodes_per_round)
        )
        jobs = []
        for ep_i in range(n_eps_round):
            if r_idx == 0:
                ep_beta = 1.0
                # First 3 episodes are canonical eval geometries; remaining episodes apply
                # in-envelope DART disturbances so MLP learns stabilizing feedback gradients.
                use_dart = ep_i >= 3
            else:
                # Keep canonical geometries (ep_i in 0,1,2) as clean beta=1.0 teacher anchors
                # (~19% of 16 eps), plus ~19% DART recovery, ~43% blended DAgger, ~19% pure-student.
                if ep_i < 3:
                    ep_beta = 1.0
                    use_dart = False
                elif ep_i % 5 == 1:
                    ep_beta = 1.0
                    use_dart = True
                elif ep_i % 5 == 4:
                    ep_beta = 0.0
                    use_dart = False
                else:
                    ep_beta = base_beta
                    use_dart = False
            jobs.append(
                {
                    "task": task,
                    "seed": int(seed * 1000 + r_idx * 100 + ep_i),
                    "beta": float(ep_beta),
                    "dart_action_sigma": float(dart_sigma_task if use_dart else 0.0),
                    "dart_push_n": float(dart_push_task if use_dart else 0.0),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "flip_window_weight": float(flip_window_weight),
                    "fold_window_weight": float(fold_window_weight),
                    "pinch_window_weight": float(pinch_window_weight),
                    "policy_dict": current_policy,
                }
            )
        if int(workers) > 1:
            with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
                eps = list(ex.map(_collect_domestic_episode, jobs))
        else:
            eps = [_collect_domestic_episode(j) for j in jobs]

        for job, ep in zip(jobs, eps, strict=True):
            if ep["obs"].shape[0] <= 0:
                continue
            # Filter out failed clean-teacher (no-DART) demonstrations so rare misses never
            # pollute canonical anchors while preserving DART balance-recovery rollouts!
            if (
                job["beta"] >= 0.999
                and job["dart_action_sigma"] <= 0.0
                and not bool(ep.get("passed", False))
            ):
                continue
            all_obs.append(ep["obs"])
            all_act.append(ep["act"])
            all_weights.append(ep["step_weights"])
        if r_idx == 0 and not all_obs:
            for ep in eps:
                if ep["obs"].shape[0] > 0:
                    all_obs.append(ep["obs"])
                    all_act.append(ep["act"])
                    all_weights.append(ep["step_weights"])
        if r_idx == 0:
            anchor_ep_count = len(all_obs)

        x_all = np.concatenate(all_obs, axis=0).astype(np.float32, copy=False)[-240000:]
        y_all = np.concatenate(all_act, axis=0).astype(np.float32, copy=False)[-240000:]
        if obs_mean is None or obs_std is None:
            obs_mean = np.mean(x_all, axis=0, dtype=np.float64).astype(np.float32)
            # 1e-2 std floor avoids 10,000x noise amplification & pelvis-tilt clipping at 0.6 deg!
            obs_std = np.maximum(np.std(x_all, axis=0, dtype=np.float64), 1e-2).astype(np.float32)
        x_norm = np.clip((x_all - obs_mean) / obs_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT)

        lr_now = float(lr) * (float(lr_decay) ** r_idx)
        if isinstance(mlp, ra.DecoupledGRUSequenceTrainer):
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
            ep_act_w = win_act
            lb, lm = mlp.train_episodes(
                ep_obs_n,
                ep_act_w,
                f0_weights,
                epochs=int(epochs),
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
                        task == "fruit_juicing"
                        and float(pinch_window_weight) > 1.0
                        and float(bal_pinch_weight) > 1.0
                    )
                    else None
                ),
                ep_man_step_weights=(
                    win_w
                    if (
                        (task == "pancake_cooking" and float(flip_window_weight) > 1.0)
                        or (task == "laundry_handling" and float(fold_window_weight) > 1.0)
                        or (task == "fruit_juicing" and float(pinch_window_weight) > 1.0)
                    )
                    else None
                ),
                torque_ops=torque_ops,
                torque_loss_weight=float(torque_loss_weight),
                man_weight_cap=man_w_cap,
                rng=train_rng,
            )
            train_loss = 0.5 * (lb + lm)
            current_policy = ra.build_recurrent_policy_dict(
                task=task,
                task_family="domestic",
                obs_dim=DOMESTIC_OBS_DIM,
                branches=mlp.export_branches(),
                obs_mean=obs_mean,
                obs_std=obs_std,
                obs_clip=OBS_CLIP_DEFAULT,
                policy_quality="distilled_qp_domestic_decoupled_gru",
                training_metadata={
                    "algorithm": "f0_weighted_bptt_dagger_decoupled_gru",
                    "round": r_idx + 1,
                    "total_rounds": int(rounds),
                    "dataset_samples": int(x_all.shape[0]),
                    "num_episodes": len(ep_obs_n),
                    "gru_dim": int(gru_dim),
                    "chunk_len": int(chunk_len),
                    "torque_loss_weight": float(torque_loss_weight),
                    "hand_muscle_weight": float(hand_muscle_weight),
                    "bal_pinch_weight": float(bal_pinch_weight),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "loss_bal": round(lb, 6),
                    "loss_man": round(lm, 6),
                    "train_mse": round(float(train_loss), 6),
                    "device": torch_dev,
                },
            )
        else:
            if isinstance(mlp, _DecoupledDomesticTorchMLP):
                train_loss = mlp.train_epochs(
                    x_norm,
                    y_all,
                    f0_weights,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    lr=lr_now,
                    weight_decay=1e-5,
                    rng=train_rng,
                    man_weight_cap=man_w_cap,
                )
            else:
                train_loss = mlp.train_epochs(
                    x_norm,
                    y_all,
                    f0_weights,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    lr=lr_now,
                    weight_decay=1e-5,
                    rng=train_rng,
                )

            current_policy = build_domestic_policy_dict(
                task=task,
                layers=mlp.to_policy_layers(),
                obs_mean=obs_mean,
                obs_std=obs_std,
                obs_clip=OBS_CLIP_DEFAULT,
                policy_quality="distilled_qp_domestic",
                training_metadata={
                    "algorithm": "f0_weighted_beta_annealed_dagger",
                    "round": r_idx + 1,
                    "total_rounds": int(rounds),
                    "dataset_samples": int(x_all.shape[0]),
                    "hidden_dims": list(hidden_dims),
                    "hand_muscle_weight": float(hand_muscle_weight),
                    "bal_pinch_weight": float(bal_pinch_weight),
                    "train_mse": round(float(train_loss), 6),
                    "device": torch_dev if use_torch else "numpy",
                },
            )
        ev = evaluate_domestic_policy_float64(current_policy, task=task)
        score = int(ev["passed_count"])
        trial_vals = list(ev["trials"].values())
        upright_cnt = sum(
            1
            for tv in trial_vals
            if float(tv.get("tether_peak_tension_n", 999.0)) <= 1e-6
            and float(tv.get("min_pelvis_z_m") or 0.0) >= 0.80
        )
        mean_min_pz = float(
            np.mean([float(tv.get("min_pelvis_z_m") or 0.0) for tv in trial_vals])
        )
        max_tet = max(float(tv.get("tether_peak_tension_n", 0.0)) for tv in trial_vals)
        sel_passed = 0
        sel_total = 0
        if int(select_heldout) > 0 and (ev["passed"] or upright_cnt >= int(ev["total_trials"])):
            from rl import heldout_eval as he

            sel_ev = he.evaluate_heldout(
                current_policy,
                task,
                seed=int(seed) + 5000,
                num_trials=int(select_heldout),
                workers=min(int(workers), int(select_heldout)),
            )
            sel_passed = int(sel_ev["passed_count"])
            sel_total = int(sel_ev["total_trials"])
        rank = (
            1 if bool(ev["passed"]) else 0,
            int(score) + int(sel_passed),
            int(sel_passed),
            int(upright_cnt),
            -max_tet,
            -float(train_loss),
        )
        r_rec: dict[str, Any] = {
            "round": r_idx + 1,
            "beta": round(float(base_beta), 4),
            "samples": int(x_all.shape[0]),
            "train_mse": round(float(train_loss), 6),
            "eval_passed_count": score,
            "eval_total": int(ev["total_trials"]),
            "eval_upright_count": int(upright_cnt),
            "mean_min_pelvis_z_m": round(mean_min_pz, 4),
            "max_tether_n": round(max_tet, 2),
            "eval_passed": bool(ev["passed"]),
        }
        if sel_total > 0:
            r_rec["sel_heldout_passed"] = sel_passed
            r_rec["sel_heldout_total"] = sel_total
        round_logs.append(r_rec)
        sel_str = f" sel={sel_passed}/{sel_total}" if sel_total > 0 else ""
        print(
            f"[{task}] round {r_idx + 1}/{rounds} beta={base_beta:.2f} samples={x_all.shape[0]} "
            f"mse={train_loss:.6f} eval={score}/{ev['total_trials']} up={upright_cnt}/{ev['total_trials']}"
            f"{sel_str} pz={mean_min_pz:.3f} tet={max_tet:.1f}N pass={ev['passed']}",
            flush=True,
        )
        if rank > best_rank:
            best_rank = rank
            best_policy = current_policy
            best_eval = ev
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_path, best_policy)
        sel_ok = (int(select_heldout) <= 0) or (
            sel_total > 0 and sel_passed >= int(math.ceil(0.85 * sel_total))
        )
        min_stop_r = min(5, max(1, int(rounds) // 3))
        if ev["passed"] and sel_ok and r_idx >= min_stop_r:
            par_chk = (
                ra.verify_recurrent_policy_parity(current_policy)
                if ra.is_recurrent_policy(current_policy)
                else verify_domestic_policy_parity(current_policy)
            )
            if par_chk["passed"]:
                best_policy = current_policy
                best_eval = ev
                if out_path is not None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    write_json_ascii(out_path, best_policy)
                break

    assert best_policy is not None and best_eval is not None
    parity = (
        ra.verify_recurrent_policy_parity(best_policy)
        if ra.is_recurrent_policy(best_policy)
        else verify_domestic_policy_parity(best_policy)
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_ascii(out_path, best_policy)
    if parity_out_path is not None:
        parity_out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_ascii(parity_out_path, parity)

    return {
        "task": task,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "rounds": round_logs,
        "best_eval": best_eval,
        "parity": {
            "passed": parity["passed"],
            "max_abs_diff_stdlib_vs_numpy": parity["max_abs_diff_stdlib_vs_numpy"],
        },
        "passed": bool(best_eval["passed"] and parity["passed"]),
    }


def _distill_hierarchical_fruit_juicing(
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
    stage2_man_ema_alpha: float,
    stage2_bal_handoff_weight: float | None = None,
    epochs: int,
    lr: float,
    lr_decay: float,
    beta_min: float,
    workers: int,
    device: str,
    out_path: Path | None,
    parity_out_path: Path | None,
    seed: int,
) -> dict[str, Any]:
    """Two-stage handoff-aware hierarchical GRU distillation for 18.6 s fruit_juicing."""
    import torch

    from rl import heldout_eval as he

    resume_p = Path(resume_stage1_path) if resume_stage1_path is not None else None
    init_s1_p = Path(init_stage1_path) if init_stage1_path is not None else None
    init_s2_p = Path(init_stage2_path) if init_stage2_path is not None else None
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
        if best_s1.get("task") != "fruit_juicing":
            raise ValueError(
                f"Resumed Stage-1 policy task {best_s1.get('task')!r} != 'fruit_juicing'"
            )
        if int(best_s1.get("obs_dim", -1)) != DOMESTIC_OBS_DIM:
            raise ValueError(
                f"Resumed Stage-1 policy obs_dim {best_s1.get('obs_dim')!r} != {DOMESTIC_OBS_DIM}"
            )

    init_s1_pol: dict[str, Any] | None = None
    if init_s1_p is not None:
        init_s1_pol = json.loads(init_s1_p.read_text(encoding="ascii"))
        ra.validate_recurrent_policy_dict(init_s1_pol)
        if init_s1_pol.get("schema") != ra.RECURRENT_POLICY_SCHEMA:
            raise ValueError(
                f"Warm-start Stage-1 policy schema {init_s1_pol.get('schema')!r} != {ra.RECURRENT_POLICY_SCHEMA!r}"
            )
        if init_s1_pol.get("task") != "fruit_juicing":
            raise ValueError(
                f"Warm-start Stage-1 policy task {init_s1_pol.get('task')!r} != 'fruit_juicing'"
            )
        if int(init_s1_pol.get("obs_dim", -1)) != DOMESTIC_OBS_DIM:
            raise ValueError(
                f"Warm-start Stage-1 policy obs_dim {init_s1_pol.get('obs_dim')!r} != {DOMESTIC_OBS_DIM}"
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
        if init_s2_pol.get("task") != "fruit_juicing":
            raise ValueError(
                f"Warm-start Stage-2 policy task {init_s2_pol.get('task')!r} != 'fruit_juicing'"
            )
        if int(init_s2_pol.get("obs_dim", -1)) != DOMESTIC_OBS_DIM:
            raise ValueError(
                f"Warm-start Stage-2 policy obs_dim {init_s2_pol.get('obs_dim')!r} != {DOMESTIC_OBS_DIM}"
            )

    t_start = time.monotonic()
    handoff_step = sum(int(v) for v in fjq.STAGE1_PHASE_STEPS.values())
    total_steps = 1860
    torch_dev = (
        "cuda"
        if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
        else "cpu"
    )
    cfg0 = shr.SafetyHarnessConfig()
    spec0, _ = fjq.build_fruit_juicing_scene_spec(rig_config=cfg0, lod="lod0", covering="none")
    m0 = spec0.compile()
    f0_weights_base = compute_f0_loss_weights(m0, min_weight=0.6, max_weight=2.5)
    f0_weights = (
        pmu.apply_hand_muscle_weight_boost(
            m0, f0_weights_base, hand_weight=float(hand_muscle_weight)
        )
        if float(hand_muscle_weight) > 0.0
        else f0_weights_base
    )
    man_w_cap = max(1.8, float(hand_muscle_weight))
    torque_ops = (
        pmu.build_muscle_torque_operator(m0) if float(torque_loss_weight) > 0.0 else None
    )
    ctx = multiprocessing.get_context("spawn")
    train_rng = np.random.default_rng(int(seed) + 1000)
    sel_specs = (
        he.heldout_specs("fruit_juicing", seed=int(seed) + 5000, num_trials=int(select_heldout))
        if int(select_heldout) > 0
        else []
    )

    # ---------------- Phase 1: Skill 1 (0..handoff_step-1) ----------------
    s1_trainer: ra.DecoupledGRUSequenceTrainer | None = None
    s1_obs: list[np.ndarray] = []
    s1_act: list[np.ndarray] = []
    s1_w: list[np.ndarray] = []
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
            DOMESTIC_OBS_DIM,
            bal_dim=s1_dim_bal,
            man_dim=s1_dim_man,
            seed=int(seed),
            device=torch_dev,
            weight_decay=1e-5,
        )
        if init_s1_pol is not None:
            assert init_s1_p is not None
            s1_trainer.load_branches_from_policy(init_s1_pol)
            s1_mean = np.asarray(init_s1_pol["obs_mean"], dtype=np.float32)
            s1_std = np.asarray(init_s1_pol["obs_std"], dtype=np.float32)
            cur_s1 = init_s1_pol
            print(
                f"[fruit_juicing:S1] WARM-START from {init_s1_p.name} "
                f"(bal={s1_dim_bal}, man={s1_dim_man})",
                flush=True,
            )
    best_s1_canon = 0
    best_s1_eval: dict[str, Any] | None = None
    best_s1_rank: tuple[int, int, int, int, float, float] = (-1, -1, -1, -1, -1e9, -1e9)
    s1_logs: list[dict[str, Any]] = []

    if resume_p is not None:
        assert best_s1 is not None
        ev1_res = evaluate_fruit_juicing_stage1_hybrid(
            best_s1,
            handoff_step=handoff_step,
            use_initial_pose_feedback=use_initial_pose_feedback,
            workers=min(int(workers), 3),
        )
        best_s1_canon = int(ev1_res["passed_count"])
        best_s1_eval = ev1_res
        s1_logs.append(
            {
                "stage": "stage1",
                "resumed": True,
                "path": resume_p.name,
                "round": 0,
                "hybrid_canon": f"{best_s1_canon}/{ev1_res['total_trials']}",
            }
        )
        print(
            f"[fruit_juicing:S1] RESUMED {resume_p.name}: "
            f"hybrid_canon={best_s1_canon}/{ev1_res['total_trials']}",
            flush=True,
        )

    for r_idx in () if resume_p is not None else range(int(stage1_rounds)):
        base_beta = 1.0 if r_idx == 0 else max(float(beta_min), 0.72 * (0.74 ** (r_idx - 1)))
        n_eps = max(int(episodes_per_round), 10) if (r_idx == 0 and int(stage1_rounds) > 1) else int(episodes_per_round)
        jobs = []
        for ep_i in range(n_eps):
            if r_idx == 0:
                ep_beta, use_dart = 1.0, (ep_i >= 3)
            elif ep_i % 5 == 0:
                ep_beta, use_dart = 1.0, False
            elif ep_i % 5 == 1:
                ep_beta, use_dart = 1.0, True
            elif ep_i % 5 == 4:
                ep_beta, use_dart = 0.0, False
            else:
                ep_beta, use_dart = base_beta, False
            jobs.append(
                {
                    "task": "fruit_juicing",
                    "seed": int(seed * 1000 + r_idx * 100 + ep_i),
                    "beta": float(ep_beta),
                    "dart_action_sigma": float(0.010 if use_dart else 0.0),
                    "dart_push_n": float(14.0 if use_dart else 0.0),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "pinch_window_weight": float(pinch_window_weight),
                    "policy_dict": cur_s1,
                    "collect_range": (0, handoff_step),
                    "stop_step": handoff_step,
                }
            )
        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                eps = list(ex.map(_collect_domestic_episode, jobs))
        else:
            eps = [_collect_domestic_episode(j) for j in jobs]
        for ep in eps:
            if ep["obs"].shape[0] > 0:
                s1_obs.append(ep["obs"])
                s1_act.append(ep["act"])
                s1_w.append(ep["step_weights"])
        if r_idx == 0:
            s1_anchor_n = len(s1_obs)
        x_cat = np.concatenate(s1_obs, axis=0).astype(np.float32, copy=False)[-240000:]
        if s1_mean is None or s1_std is None:
            s1_mean = np.mean(x_cat, axis=0, dtype=np.float64).astype(np.float32)
            s1_std = np.maximum(np.std(x_cat, axis=0, dtype=np.float64), 1e-2).astype(np.float32)
        max_buf = 260
        if len(s1_obs) > max_buf:
            an = max(1, min(s1_anchor_n, max_buf // 3))
            kr = max_buf - an
            w_obs = s1_obs[:an] + s1_obs[-kr:]
            w_act = s1_act[:an] + s1_act[-kr:]
            w_sw1 = s1_w[:an] + s1_w[-kr:]
        else:
            w_obs, w_act, w_sw1 = s1_obs, s1_act, s1_w
        ep_x = [
            np.clip((o - s1_mean) / s1_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(np.float32, copy=False)
            for o in w_obs
        ]
        assert s1_trainer is not None
        lr_now = float(lr) * (float(lr_decay) ** r_idx)
        lb, lm = s1_trainer.train_episodes(
            ep_x,
            w_act,
            f0_weights,
            epochs=int(epochs),
            ep_batch_size=max(4, min(int(ep_batch_size), len(ep_x))),
            chunk_len=int(chunk_len),
            lr=lr_now,
            transition_weight=float(transition_weight),
            ep_bal_step_weights=(
                pmu.remap_step_window_weights(
                    w_sw1,
                    source_peak_weight=float(pinch_window_weight),
                    target_weight=float(bal_pinch_weight),
                )
                if (float(pinch_window_weight) > 1.0 and float(bal_pinch_weight) > 1.0)
                else None
            ),
            ep_man_step_weights=(w_sw1 if float(pinch_window_weight) > 1.0 else None),
            torque_ops=torque_ops,
            torque_loss_weight=float(torque_loss_weight),
            man_weight_cap=man_w_cap,
            rng=train_rng,
        )
        tloss = 0.5 * (lb + lm)
        cur_s1 = ra.build_recurrent_policy_dict(
            task="fruit_juicing",
            task_family="domestic",
            obs_dim=DOMESTIC_OBS_DIM,
            branches=s1_trainer.export_branches(),
            obs_mean=s1_mean,
            obs_std=s1_std,
            obs_clip=OBS_CLIP_DEFAULT,
            policy_quality="distilled_qp_fruit_juicing_stage1_gru",
            training_metadata={
                "stage": "stage1",
                "handoff_step": int(handoff_step),
                "round": r_idx + 1,
                "gru_dim": int(gru_dim),
                "hand_muscle_weight": float(hand_muscle_weight),
                "bal_pinch_weight": float(bal_pinch_weight),
                "loss_bal": round(lb, 6),
                "loss_man": round(lm, 6),
            },
        )
        ev1 = evaluate_fruit_juicing_stage1_hybrid(
            cur_s1,
            handoff_step=handoff_step,
            use_initial_pose_feedback=use_initial_pose_feedback,
            workers=min(int(workers), 3),
        )
        tvals = list(ev1["trials"].values())
        up_cnt = sum(
            1
            for tv in tvals
            if float(tv.get("tether_peak_tension_n", 999.0)) <= 1e-6
            and float(tv.get("min_pelvis_z_m") or 0.0) >= 0.80
        )
        max_tet = max(float(tv.get("tether_peak_tension_n", 0.0)) for tv in tvals)
        sel_p, sel_t = 0, 0
        if sel_specs and (ev1["passed"] or up_cnt >= int(ev1["total_trials"])):
            sev1 = evaluate_fruit_juicing_stage1_hybrid(
                cur_s1,
                handoff_step=handoff_step,
                use_initial_pose_feedback=use_initial_pose_feedback,
                specs=sel_specs,
                workers=min(int(workers), len(sel_specs)),
            )
            sel_p = int(sev1["passed_count"])
            sel_t = int(sev1["total_trials"])
        rank1 = (
            1 if bool(ev1["passed"]) else 0,
            int(ev1["passed_count"]) + sel_p,
            sel_p,
            up_cnt,
            -max_tet,
            -tloss,
        )
        if rank1 > best_s1_rank:
            best_s1_rank = rank1
            best_s1 = cur_s1
            best_s1_canon = int(ev1["passed_count"])
            best_s1_eval = ev1
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_path.with_name(f"{out_path.stem}_stage1.json"), best_s1)
        s1_logs.append(
            {
                "stage": "stage1",
                "round": r_idx + 1,
                "beta": round(base_beta, 4),
                "samples": int(x_cat.shape[0]),
                "mse": round(tloss, 6),
                "hybrid_canon": f"{ev1['passed_count']}/{ev1['total_trials']}",
                "hybrid_sel": f"{sel_p}/{sel_t}" if sel_t > 0 else "0/0",
            }
        )
        print(
            f"[fruit_juicing:S1] round {r_idx + 1}/{stage1_rounds} beta={base_beta:.2f} "
            f"eps={len(w_obs)} mse={tloss:.6f} hybrid_canon={ev1['passed_count']}/{ev1['total_trials']} "
            f"up={up_cnt}/{ev1['total_trials']} sel={sel_p}/{sel_t} tet={max_tet:.1f}N",
            flush=True,
        )
        sel_ok1 = (sel_t == 0) or (sel_p >= int(math.ceil(0.85 * sel_t)))
        if ev1["passed"] and sel_ok1 and r_idx >= 3:
            break

    assert best_s1 is not None
    if int(stage1_gate_min) > 0 and best_s1_canon < int(stage1_gate_min):
        print(
            f"[fruit_juicing:S1] GATE STOP: best hybrid_canon={best_s1_canon} < gate={stage1_gate_min}; skipping Stage-2.",
            flush=True,
        )
        return {
            "task": "fruit_juicing",
            "hierarchical": True,
            "handoff_step": int(handoff_step),
            "stage1_gate_failed": True,
            "best_s1_canon": int(best_s1_canon),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "stage1_rounds": s1_logs,
            "stage2_rounds": [],
            "best_eval": best_s1_eval or {"passed": False, "passed_count": 0, "total_trials": 3},
            "parity": {"passed": False, "max_abs_diff_stdlib_vs_numpy": 1.0},
            "passed": False,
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
        DOMESTIC_OBS_DIM,
        bal_dim=s2_dim_bal,
        man_dim=s2_dim_man,
        seed=int(seed) + 202,
        device=torch_dev,
        weight_decay=1e-5,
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
            f"[fruit_juicing:S2] WARM-START from {init_s2_p.name} "
            f"(bal={s2_dim_bal}, man={s2_dim_man})",
            flush=True,
        )
    best_hier: dict[str, Any] | None = None
    best_eval: dict[str, Any] | None = None
    best_rank2: tuple[int, int, int, int, float, float] = (-1, -1, -1, -1, -1e9, -1e9)
    s2_logs: list[dict[str, Any]] = []

    for r_idx in range(int(stage2_rounds)):
        base_beta = 1.0 if r_idx == 0 else max(float(beta_min), 0.72 * (0.74 ** (r_idx - 1)))
        n_eps = max(int(episodes_per_round), 10) if (r_idx == 0 and int(stage2_rounds) > 1) else int(episodes_per_round)
        jobs = []
        for ep_i in range(n_eps):
            if r_idx == 0:
                ep_beta, use_dart = 1.0, (ep_i >= 3)
            elif ep_i % 5 == 0:
                ep_beta, use_dart = 1.0, False
            elif ep_i % 5 == 1:
                ep_beta, use_dart = 1.0, True
            elif ep_i % 5 == 4:
                ep_beta, use_dart = 0.0, False
            else:
                ep_beta, use_dart = base_beta, False
            s1_jit = 0.004 if (ep_i >= 3 and ep_i % 4 == 1) else 0.0
            jobs.append(
                {
                    "task": "fruit_juicing",
                    "seed": int(seed * 1000 + 50000 + r_idx * 100 + ep_i),
                    "beta": float(ep_beta),
                    "dart_action_sigma": float(0.010 if use_dart else 0.0),
                    "dart_push_n": float((24.0 if r_idx >= 2 else 16.0) if use_dart else 0.0),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    "policy_dict": cur_s2,
                    "stage1_policy_dict": best_s1,
                    "handoff_step": int(handoff_step),
                    "collect_range": (handoff_step, total_steps),
                    "stage1_end_jitter_sigma": float(s1_jit),
                    "handoff_weight": 3.0,
                    "stage2_man_ema_alpha": float(stage2_man_ema_alpha),
                }
            )
        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                eps = list(ex.map(_collect_domestic_episode, jobs))
        else:
            eps = [_collect_domestic_episode(j) for j in jobs]
        for ep in eps:
            if ep["obs"].shape[0] > 0:
                s2_obs.append(ep["obs"])
                s2_act.append(ep["act"])
                s2_w.append(ep["step_weights"])
        if not s2_obs:
            raise RuntimeError("Stage-2 fruit_juicing collected zero valid episodes after Stage-1 handoff")
        if r_idx == 0:
            s2_anchor_n = len(s2_obs)
        x_cat2 = np.concatenate(s2_obs, axis=0).astype(np.float32, copy=False)[-240000:]
        if s2_mean is None or s2_std is None:
            s2_mean = np.mean(x_cat2, axis=0, dtype=np.float64).astype(np.float32)
            s2_std = np.maximum(np.std(x_cat2, axis=0, dtype=np.float64), 1e-2).astype(np.float32)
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
        lr_now = float(lr) * (float(lr_decay) ** r_idx)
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
            f0_weights_base,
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
            rng=train_rng,
        )
        tloss = 0.5 * (lb + lm)
        cur_s2 = ra.build_recurrent_policy_dict(
            task="fruit_juicing",
            task_family="domestic",
            obs_dim=DOMESTIC_OBS_DIM,
            branches=s2_trainer.export_branches(),
            obs_mean=s2_mean,
            obs_std=s2_std,
            obs_clip=OBS_CLIP_DEFAULT,
            policy_quality="distilled_qp_fruit_juicing_stage2_gru",
            training_metadata={
                "stage": "stage2",
                "handoff_step": int(handoff_step),
                "round": r_idx + 1,
                "gru_dim": int(stage2_gru_dim),
                "stage2_bal_handoff_weight": (
                    float(stage2_bal_handoff_weight)
                    if stage2_bal_handoff_weight is not None
                    else None
                ),
                "stage2_man_ema_alpha": float(stage2_man_ema_alpha),
                "loss_bal": round(lb, 6),
                "loss_man": round(lm, 6),
            },
        )
        hier_pol = ra.build_hierarchical_recurrent_policy_dict(
            task="fruit_juicing",
            task_family="domestic",
            handoff_step=int(handoff_step),
            stage1_policy=best_s1,
            stage2_policy=cur_s2,
            policy_quality="distilled_qp_domestic_hierarchical_gru",
            training_metadata={
                "algorithm": "hierarchical_2skill_handoff_dagger_gru",
                "handoff_step": int(handoff_step),
                "stage1_gru_dim": s1_actual_dim,
                "stage1_man_gru_dim": s1_actual_man_dim,
                "stage2_gru_dim": int(stage2_gru_dim),
                "stage2_round": r_idx + 1,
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
                "device": torch_dev,
            },
        )
        ev2 = evaluate_domestic_policy_float64(hier_pol, task="fruit_juicing")
        tvals = list(ev2["trials"].values())
        up_cnt = sum(
            1
            for tv in tvals
            if float(tv.get("tether_peak_tension_n", 999.0)) <= 1e-6
            and float(tv.get("min_pelvis_z_m") or 0.0) >= 0.80
        )
        max_tet = max(float(tv.get("tether_peak_tension_n", 0.0)) for tv in tvals)
        sel_p, sel_t = 0, 0
        if int(select_heldout) > 0 and (ev2["passed"] or up_cnt >= int(ev2["total_trials"])):
            sev2 = he.evaluate_heldout(
                hier_pol,
                "fruit_juicing",
                seed=int(seed) + 5000,
                num_trials=int(select_heldout),
                workers=min(int(workers), int(select_heldout)),
            )
            sel_p = int(sev2["passed_count"])
            sel_t = int(sev2["total_trials"])
        rank2 = (
            1 if bool(ev2["passed"]) else 0,
            int(ev2["passed_count"]) + sel_p,
            sel_p,
            up_cnt,
            -max_tet,
            -tloss,
        )
        if rank2 > best_rank2:
            best_rank2 = rank2
            best_hier = hier_pol
            best_eval = ev2
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_path, best_hier)
        s2_logs.append(
            {
                "stage": "stage2",
                "round": r_idx + 1,
                "beta": round(base_beta, 4),
                "samples": int(x_cat2.shape[0]),
                "mse": round(tloss, 6),
                "eval_passed": f"{ev2['passed_count']}/{ev2['total_trials']}",
                "sel_heldout": f"{sel_p}/{sel_t}" if sel_t > 0 else "0/0",
            }
        )
        print(
            f"[fruit_juicing:S2] round {r_idx + 1}/{stage2_rounds} beta={base_beta:.2f} "
            f"eps={len(w_obs)} mse={tloss:.6f} e2e_canon={ev2['passed_count']}/{ev2['total_trials']} "
            f"up={up_cnt}/{ev2['total_trials']} sel={sel_p}/{sel_t} tet={max_tet:.1f}N",
            flush=True,
        )
        sel_ok2 = (int(select_heldout) <= 0) or (sel_t > 0 and sel_p >= int(math.ceil(0.85 * sel_t)))
        if ev2["passed"] and sel_ok2 and r_idx >= 2:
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
        "task": "fruit_juicing",
        "hierarchical": True,
        "handoff_step": int(handoff_step),
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stage1_rounds": s1_logs,
        "stage2_rounds": s2_logs,
        "best_eval": best_eval,
        "parity": {
            "passed": parity["passed"],
            "max_abs_diff_stdlib_vs_numpy": parity["max_abs_diff_stdlib_vs_numpy"],
        },
        "passed": bool(best_eval["passed"] and parity["passed"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Milestone 22 Track D domestic DAgger distiller.")
    parser.add_argument("--task", choices=SUPPORTED_DOMESTIC_TASKS, required=True)
    parser.add_argument("--arch", choices=("mlp", "decoupled", "decoupled_gru"), default="mlp")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--episodes-per-round", type=int, default=6)
    parser.add_argument("--hidden", type=str, default="256,256")
    parser.add_argument("--gru-dim", type=int, default=128)
    parser.add_argument("--chunk-len", type=int, default=128)
    parser.add_argument("--transition-weight", type=float, default=0.0)
    parser.add_argument("--flip-window-weight", type=float, default=1.0)
    parser.add_argument("--fold-window-weight", type=float, default=1.0)
    parser.add_argument("--pinch-window-weight", type=float, default=1.0)
    parser.add_argument(
        "--bal-pinch-weight",
        type=float,
        default=1.0,
        help="Balance-branch step loss multiplier during fruit_juicing pinch/lift window",
    )
    parser.add_argument(
        "--hand-muscle-weight",
        type=float,
        default=0.0,
        help="Minimum F0 loss weight floor for 62 finger/thumb muscles (0 disables boost)",
    )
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
    parser.add_argument("--beta-min", type=float, default=0.0)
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
        help="Path to saved Stage-1 GRU JSON to freeze Stage-1 and start hierarchical fruit_juicing at Stage-2",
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "torch_cpu", "numpy"), default="auto")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity-out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=22)
    args = parser.parse_args(argv)

    hidden_dims = tuple(int(x.strip()) for x in args.hidden.split(",") if x.strip())
    rep = distill_domestic_policy(
        task=args.task,
        arch=args.arch,
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        hidden_dims=hidden_dims,
        gru_dim=args.gru_dim,
        chunk_len=args.chunk_len,
        transition_weight=args.transition_weight,
        flip_window_weight=args.flip_window_weight,
        fold_window_weight=args.fold_window_weight,
        pinch_window_weight=args.pinch_window_weight,
        bal_pinch_weight=args.bal_pinch_weight,
        hand_muscle_weight=args.hand_muscle_weight,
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
        workers=args.workers,
        device=args.device,
        out_path=args.out,
        parity_out_path=args.parity_out,
        seed=args.seed,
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
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
