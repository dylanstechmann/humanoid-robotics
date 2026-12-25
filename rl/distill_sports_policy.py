#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""F0-weighted beta-annealed DAgger distillation for Milestone 21 sports policies.

Distills deterministic floating-base 416-muscle sports QP teachers
(``UnweldedSoccerGoalieController`` or ``UnweldedTennisRallyController``) into
self-contained pure-ASCII ``humanoid-robotics/anthro-sports-policy/1`` JSON
neural policies (``1531 -> 416``) with live ``SafetyHarnessRig`` enforcement
and paired float32 stdlib-vs-NumPy inference parity fixtures.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

from rl import physics_ml_utils as pmu  # noqa: E402
from rl import recurrent_actor as ra  # noqa: E402
from rl.distill_qp_policy import (  # noqa: E402
    _NumpyAdamMLP,
    _TorchAdamMLP,
    compute_f0_loss_weights,
)
from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    OBS_CLIP_DEFAULT,
    write_json_ascii,
)
from rl.sports_env import (  # noqa: E402
    SPORTS_OBS_DIM,
    SUPPORTED_SPORTS_TASKS,
    build_sports_policy_dict,
    extract_sports_obs,
    verify_sports_policy_parity,
)
from tools.anthro import (  # noqa: E402
    safety_harness_rig as shr,
    soccer_goalie_qp as sg,
    stand_balance_qp as sbq,
    tennis_rally_qp as tr,
    workbench_reach_qp as wqp,
)


def _collect_sports_episode(job: dict[str, Any]) -> dict[str, Any]:
    """Collect one sports DAgger episode (worker-safe for multiprocessing spawn)."""
    task = str(job["task"])
    seed = int(job["seed"])
    beta = float(job["beta"])
    horizon_steps = int(job["horizon_steps"])
    policy_dict = job["policy_dict"]
    compiled = ra.compile_any_policy_numpy(policy_dict) if policy_dict is not None else None
    ra.reset_any_policy_numpy(compiled)
    rng = np.random.default_rng(seed)

    if task == "soccer_goalie":
        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        # Mix canonical 5 shots (50%) and continuous randomized shots across save envelope (50%).
        canonical = sg.build_default_soccer_shots()[:5]
        if seed % 2 == 0:
            shot = canonical[(seed // 2) % len(canonical)]
            start_pos = shot.start_pos_m
            launch_vel = shot.launch_vel_mps
            launch_time_s = float(shot.launch_time_s)
        else:
            tx = float(rng.uniform(-0.30, 0.28))
            tz = float(rng.uniform(0.74, 1.44))
            tf = float(rng.uniform(0.43, 0.58))
            sx = float(rng.uniform(-0.14, 0.14))
            start_pos = (sx, -4.82, 0.25)
            launch_vel = sg._solve_launch_vel(start_pos, (tx, sg.INTERCEPT_PLANE_Y_M, tz), tf)
            launch_time_s = float(rng.uniform(0.50, 0.65))
        spec, _ = sg.build_soccer_goalie_scene_spec(
            rig_config=cfg, ball_spawn_xyz=start_pos, lod="lod0"
        )
        frame_skip = 5
        ball_body_name = sg.BALL_BODY_NAME
        ball_joint_name = "soccer_ball_freejoint"
    elif task == "tennis_rally":
        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=True,
            racket_weld_enabled=True,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        trials = tr.build_default_tennis_trials()[:3]
        ep_idx_opt = job.get("ep_idx")
        if ep_idx_opt is not None and int(ep_idx_opt) < len(trials):
            base_feed = trials[int(ep_idx_opt)].feeds[0]
            start_pos = base_feed.start_pos_m
            launch_vel = base_feed.launch_vel_mps
            launch_time_s = float(base_feed.launch_time_s)
        elif ep_idx_opt is not None:
            # Balanced 1/3 FH-ST, 1/3 FH-CC, 1/3 BH randomized sampling matching heldout_eval
            # (dx in [-0.032, +0.032], dt in [-0.022, +0.022], zero uncalibrated velocity drift).
            t_slot = (int(ep_idx_opt) - len(trials)) % len(trials)
            base_feed = trials[t_slot].feeds[0]
            dx = float(rng.uniform(-0.032, 0.032))
            start_pos = (
                base_feed.start_pos_m[0] + dx,
                base_feed.start_pos_m[1],
                base_feed.start_pos_m[2],
            )
            launch_vel = base_feed.launch_vel_mps
            launch_time_s = float(base_feed.launch_time_s + rng.uniform(-0.022, 0.022))
        elif seed % 2 == 0:
            base_feed = trials[(seed // 2) % len(trials)].feeds[0]
            start_pos = base_feed.start_pos_m
            launch_vel = base_feed.launch_vel_mps
            launch_time_s = float(base_feed.launch_time_s)
        else:
            base_feed = trials[seed % len(trials)].feeds[0]
            dx = float(rng.uniform(-0.03, 0.03))
            start_pos = (
                base_feed.start_pos_m[0] + dx,
                base_feed.start_pos_m[1],
                base_feed.start_pos_m[2],
            )
            launch_vel = base_feed.launch_vel_mps
            launch_time_s = float(base_feed.launch_time_s + rng.uniform(-0.02, 0.02))
        spec, _ = tr.build_tennis_rally_scene_spec(
            rig_config=cfg, ball_spawn_xyz=start_pos, lod="lod0"
        )
        frame_skip = tr.TENNIS_FRAME_SKIP
        ball_body_name = tr.TENNIS_BALL_BODY_NAME
        ball_joint_name = "tennis_ball_freejoint"
    else:
        raise ValueError(f"Unsupported sports task {task!r}")

    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topology = wqp.build_coupling_topology()
    if task == "soccer_goalie":
        teacher: Any = sg.UnweldedSoccerGoalieController(model, topology, data_ref=data)
    else:
        teacher = tr.UnweldedTennisRallyController(
            model,
            topology,
            data_ref=data,
            aim_center_court=bool(job.get("aim_center_court", False)),
        )
    teacher.reset(0.05, float(data.time))
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    ball_bid = int(model.body(ball_body_name).id)
    ball_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, ball_joint_name))
    ball_qadr = int(model.jnt_qposadr[ball_jid])
    ball_vadr = int(model.jnt_dofadr[ball_jid])
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    dart_sigma = float(job.get("dart_action_sigma", 0.0) or 0.0)
    dart_push_n = float(job.get("dart_push_n", 0.0) or 0.0)
    dart_pushes: list[tuple[int, int, np.ndarray]] = []
    if dart_push_n > 1e-6 and horizon_steps > 80:
        for _ in range(2):
            s0 = int(rng.integers(20, max(21, horizon_steps - 40)))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(0.55 * dart_push_n, dart_push_n))
            dart_pushes.append(
                (s0, s0 + 12, np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0], dtype=np.float64))
            )

    launch_step = int(round(launch_time_s / (float(model.opt.timestep) * frame_skip)))
    rescue_tilt_deg = float(job.get("rescue_tilt_deg", 0.0) or 0.0)
    rescue_steps = int(job.get("rescue_steps", 35) or 35)
    strike_window_weight = float(job.get("strike_window_weight", 1.0) or 1.0)
    rescue_rem = 0
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    weight_list: list[float] = []
    ball_launched = False

    for step_k in range(horizon_steps):
        if not ball_launched:
            if step_k == launch_step:
                data.qpos[ball_qadr : ball_qadr + 3] = start_pos
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 3] = launch_vel
                data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                mujoco.mj_forward(model, data)
                ball_launched = True
            else:
                data.qpos[ball_qadr : ball_qadr + 3] = start_pos
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 6] = 0.0

        phase_code = 0.5 if ball_launched else 0.0
        obs = extract_sports_obs(
            model,
            data,
            task=task,
            ball_bid=ball_bid,
            monitor=monitor,
            phase_code=phase_code,
        )
        u_teacher, t_info = teacher.compute_ctrl(model, data)
        u_teacher = np.clip(np.asarray(u_teacher[:ACTION_DIM], dtype=np.float32), 0.0, 1.0)
        obs_list.append(obs)
        act_list.append(u_teacher)
        step_w = 1.0
        if task == "tennis_rally" and strike_window_weight > 1.0:
            t_phase = str((t_info or {}).get("phase", "ready"))
            t_side = str((t_info or {}).get("stroke_side", "forehand"))
            if t_phase == "strike":
                step_w = strike_window_weight * (1.2 if t_side == "backhand" else 1.0)
            elif t_phase in ("backswing", "follow_through"):
                step_w = max(1.0, 0.5 * strike_window_weight)
            elif t_phase == "recover":
                step_w = max(1.0, 0.3 * strike_window_weight)
        weight_list.append(float(step_w))

        pel_z_now = float(data.body(pelvis_id).xpos[2])
        tilt_now = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        if compiled is not None:
            u_stu = np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float32)
            if beta < 1.0:
                if (
                    rescue_tilt_deg > 0.0
                    and rescue_rem <= 0
                    and (tilt_now > rescue_tilt_deg or pel_z_now < 0.84)
                ):
                    rescue_rem = max(1, rescue_steps)
                if rescue_rem > 0:
                    u_exec = u_teacher
                    rescue_rem -= 1
                else:
                    u_exec = np.clip(
                        float(beta) * u_teacher + (1.0 - float(beta)) * u_stu, 0.0, 1.0
                    ).astype(np.float32)
            else:
                u_exec = u_teacher
        else:
            u_exec = u_teacher
        if dart_sigma > 0.0:
            u_exec = np.clip(
                u_exec + rng.normal(0.0, dart_sigma, size=ACTION_DIM).astype(np.float32),
                0.0,
                1.0,
            ).astype(np.float32)

        # Keep teacher smoothness state anchored to executed muscle activations during
        # DAgger/DART so _a_prev never diverges into an unexecuted parallel trajectory.
        if hasattr(teacher, "stand_balance") and hasattr(teacher.stand_balance, "_a_prev"):
            teacher.stand_balance._a_prev[:ACTION_DIM] = u_exec

        active_push: np.ndarray | None = None
        for ps0, ps1, pvec in dart_pushes:
            if ps0 <= step_k < ps1:
                active_push = pvec
                break

        data.ctrl[:ACTION_DIM] = u_exec
        aborted = False
        for _ in range(frame_skip):
            if active_push is not None:
                data.xfrc_applied[torso_id, :3] = active_push
            else:
                data.xfrc_applied[torso_id, :3] = 0.0
            mujoco.mj_step(model, data)
            snap = monitor.sample_substep(model, data)
            if not snap["nan_free"]:
                aborted = True
                break
        data.xfrc_applied[torso_id, :3] = 0.0
        if aborted:
            break
        pel_z = float(data.body(pelvis_id).xpos[2])
        tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        tet_now = float(monitor.last_step.get("tether_tension_n", 0.0) or 0.0)
        if pel_z < 0.78 or tilt > 22.0 or tet_now > 5.0:
            if len(obs_list) > 3:
                del obs_list[-3:]
                del act_list[-3:]
                del weight_list[-3:]
            break

    return {
        "obs": np.stack(obs_list, axis=0) if obs_list else np.zeros((0, SPORTS_OBS_DIM), dtype=np.float32),
        "act": np.stack(act_list, axis=0) if act_list else np.zeros((0, ACTION_DIM), dtype=np.float32),
        "step_weights": (
            np.asarray(weight_list, dtype=np.float32)
            if weight_list
            else np.zeros((0,), dtype=np.float32)
        ),
        "steps": len(obs_list),
    }


def evaluate_neural_soccer_goalie(
    policy: dict[str, Any],
    *,
    num_random_shots: int = 0,
    seed: int = 21,
    eval_shots_limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate a pure-JSON neural soccer goalie policy on float64 CPU MuJoCo."""
    compiled = ra.compile_any_policy_numpy(policy)
    shots = list(sg.build_default_soccer_shots()[:5])
    if eval_shots_limit is not None:
        shots = shots[: max(1, int(eval_shots_limit))]
    if int(num_random_shots) > 0:
        rng = np.random.default_rng(seed)
        for i in range(int(num_random_shots)):
            tx = float(rng.uniform(-0.28, 0.26))
            tz = float(rng.uniform(0.76, 1.40))
            tf = float(rng.uniform(0.45, 0.56))
            sx = float(rng.uniform(-0.10, 0.10))
            sp = (sx, -4.82, 0.25)
            shots.append(
                sg.SoccerShotSpec(
                    name=f"unseen_rand_{i}",
                    start_pos_m=sp,
                    launch_vel_mps=sg._solve_launch_vel(sp, (tx, sg.INTERCEPT_PLANE_Y_M, tz), tf),
                    expect_saved=True,
                )
            )

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    results: dict[str, dict[str, Any]] = {}
    canonical_passed = 0
    total_passed = 0

    for idx, shot in enumerate(shots):
        spec, _ = sg.build_soccer_goalie_scene_spec(
            rig_config=cfg, ball_spawn_xyz=shot.start_pos_m, lod="lod0"
        )
        model = spec.compile()
        shr.apply_safety_rig_runtime(model, cfg)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        monitor = shr.SafetyRigMonitor(model, cfg)
        monitor.sample_substep(model, data)
        ra.reset_any_policy_numpy(compiled)

        ball_bid = int(model.body(sg.BALL_BODY_NAME).id)
        ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sg.BALL_GEOM_NAME))
        ball_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint"))
        ball_qadr = int(model.jnt_qposadr[ball_jid])
        ball_vadr = int(model.jnt_dofadr[ball_jid])
        pelvis_id = int(model.body("pelvis").id)
        humanoid_bodies = frozenset(range(1, min(104, int(model.nbody))))

        frame_skip = 5
        step_dt = float(model.opt.timestep) * frame_skip
        total_steps = max(1, int(round(float(shot.duration_s) / step_dt)))
        launch_step = int(round(float(shot.launch_time_s) / step_dt))
        ball_launched = False
        ball_blocked = False
        goal_conceded = False
        end_tilt = 0.0
        fbuf = np.zeros(6, dtype=np.float64)

        for step_k in range(total_steps):
            if not ball_launched:
                if step_k == launch_step:
                    data.qpos[ball_qadr : ball_qadr + 3] = shot.start_pos_m
                    data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    data.qvel[ball_vadr : ball_vadr + 3] = shot.launch_vel_mps
                    data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                    mujoco.mj_forward(model, data)
                    ball_launched = True
                else:
                    data.qpos[ball_qadr : ball_qadr + 3] = shot.start_pos_m
                    data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    data.qvel[ball_vadr : ball_vadr + 6] = 0.0

            obs = extract_sports_obs(
                model,
                data,
                task="soccer_goalie",
                ball_bid=ball_bid,
                monitor=monitor,
                phase_code=0.5 if ball_launched else 0.0,
            )
            data.ctrl[:ACTION_DIM] = ra.step_any_policy_numpy(compiled, obs)
            aborted = False
            for _ in range(frame_skip):
                mujoco.mj_step(model, data)
                snap = monitor.sample_substep(model, data)
                if not snap["nan_free"]:
                    aborted = True
                    break
                if ball_launched:
                    for cid in range(int(data.ncon)):
                        con = data.contact[cid]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if g1 != ball_gid and g2 != ball_gid:
                            continue
                        ob = int(model.geom_bodyid[g2 if g1 == ball_gid else g1])
                        if ob in humanoid_bodies:
                            fbuf.fill(0.0)
                            mujoco.mj_contactForce(model, data, cid, fbuf)
                            if abs(float(fbuf[0])) > 1e-3:
                                ball_blocked = True
                    bp = data.body(ball_bid).xpos
                    if (
                        float(bp[1]) >= sg.GOAL_LINE_Y_M
                        and abs(float(bp[0]) - sg.GOAL_CENTER_X_M) <= sg.GOAL_HALF_WIDTH_M
                        and 0.0 <= float(bp[2]) <= sg.GOAL_HEIGHT_M
                    ):
                        goal_conceded = True
            if aborted:
                break
            end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)

        rig_sum = monitor.summary()
        saved = bool(ball_blocked and not goal_conceded)
        ok = bool(
            rig_sum["nan_free"]
            and saved
            and rig_sum["non_rubber_floor_contacts"] == 0
            and rig_sum["tether_peak_tension_n"] <= 1e-6
            and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
            and end_tilt <= 16.0
        )
        if ok:
            total_passed += 1
            if idx < 5:
                canonical_passed += 1
        results[shot.name] = {
            "passed": ok,
            "saved": saved,
            "goal_conceded": goal_conceded,
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "tether_peak_tension_n": rig_sum["tether_peak_tension_n"],
            "non_rubber_floor_contacts": rig_sum["non_rubber_floor_contacts"],
        }

    return {
        "canonical_passed": canonical_passed,
        "canonical_total": 5,
        "total_passed": total_passed,
        "total_shots": len(shots),
        "all_canonical_passed": bool(canonical_passed == 5),
        "shots": results,
    }


def evaluate_neural_tennis_rally(
    policy: dict[str, Any],
    *,
    eval_trials_limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate a pure-JSON neural tennis rally policy on float64 CPU MuJoCo."""
    compiled = ra.compile_any_policy_numpy(policy)
    trials = list(tr.build_default_tennis_trials()[:3])
    if eval_trials_limit is not None:
        trials = trials[: max(1, int(eval_trials_limit))]

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=True,
        racket_weld_enabled=True,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    results: dict[str, dict[str, Any]] = {}
    canonical_passed = 0
    if not trials:
        return {
            "canonical_passed": 0,
            "canonical_total": 0,
            "total_passed": 0,
            "total_shots": 0,
            "all_canonical_passed": False,
            "trials": results,
        }

    spec, _ = tr.build_tennis_rally_scene_spec(
        rig_config=cfg, ball_spawn_xyz=trials[0].feeds[0].start_pos_m, lod="lod0"
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    ball_bid = int(model.body(tr.TENNIS_BALL_BODY_NAME).id)
    ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_BALL_GEOM_NAME))
    ball_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint"))
    ball_qadr = int(model.jnt_qposadr[ball_jid])
    ball_vadr = int(model.jnt_dofadr[ball_jid])
    racket_gids = frozenset(
        int(gid)
        for gid in range(int(model.ngeom))
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("racket_")
    )
    net_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_NET_GEOM_NAME))
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    pelvis_id = int(model.body("pelvis").id)

    for trial in trials:
        feed = trial.feeds[0]
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[ball_qadr : ball_qadr + 3] = feed.start_pos_m
        data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[ball_vadr : ball_vadr + 6] = 0.0
        mujoco.mj_forward(model, data)
        monitor = shr.SafetyRigMonitor(model, cfg)
        monitor.sample_substep(model, data)
        ra.reset_any_policy_numpy(compiled)

        step_dt = float(model.opt.timestep) * tr.TENNIS_FRAME_SKIP
        total_steps = max(1, int(round(float(trial.duration_s) / step_dt)))
        launch_step = int(round(float(feed.launch_time_s) / step_dt))
        ball_launched = False
        struck = False
        hit_net = False
        crossed_net = False
        net_cross_z = None
        landed_xy = None
        prev_y = float(feed.start_pos_m[1])
        end_tilt = 0.0
        fbuf = np.zeros(6, dtype=np.float64)

        for step_k in range(total_steps):
            if not ball_launched:
                if step_k == launch_step:
                    data.qpos[ball_qadr : ball_qadr + 3] = feed.start_pos_m
                    data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    data.qvel[ball_vadr : ball_vadr + 3] = feed.launch_vel_mps
                    data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                    mujoco.mj_forward(model, data)
                    ball_launched = True
                else:
                    data.qpos[ball_qadr : ball_qadr + 3] = feed.start_pos_m
                    data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    data.qvel[ball_vadr : ball_vadr + 6] = 0.0

            obs = extract_sports_obs(
                model,
                data,
                task="tennis_rally",
                ball_bid=ball_bid,
                monitor=monitor,
                phase_code=0.5 if ball_launched else 0.0,
            )
            data.ctrl[:ACTION_DIM] = ra.step_any_policy_numpy(compiled, obs)
            aborted = False
            for _ in range(tr.TENNIS_FRAME_SKIP):
                mujoco.mj_step(model, data)
                snap = monitor.sample_substep(model, data)
                if not snap["nan_free"]:
                    aborted = True
                    break
                if ball_launched:
                    bp = data.body(ball_bid).xpos
                    for cid in range(int(data.ncon)):
                        con = data.contact[cid]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if g1 != ball_gid and g2 != ball_gid:
                            continue
                        og = g2 if g1 == ball_gid else g1
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(model, data, cid, fbuf)
                        fn = abs(float(fbuf[0]))
                        if og in racket_gids and fn > 1e-3:
                            struck = True
                        elif struck and og == net_gid and fn > 1e-3:
                            hit_net = True
                        elif struck and og == floor_gid and fn > 1e-3 and landed_xy is None and float(bp[1]) < tr.TENNIS_NET_Y_M:
                            landed_xy = (float(bp[0]), float(bp[1]))
                    if struck and not crossed_net and prev_y > tr.TENNIS_NET_Y_M >= float(bp[1]):
                        crossed_net = True
                        net_cross_z = float(bp[2])
                    prev_y = float(bp[1])
            if aborted:
                break
            end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)

        rig_sum = monitor.summary()
        in_box = bool(
            landed_xy is not None
            and tr.OPPONENT_BOX_X_MIN <= landed_xy[0] <= tr.OPPONENT_BOX_X_MAX
            and tr.OPPONENT_BOX_Y_MIN <= landed_xy[1] <= tr.OPPONENT_BOX_Y_MAX
        )
        ok = bool(
            rig_sum["nan_free"]
            and struck
            and not hit_net
            and crossed_net
            and (net_cross_z is not None and net_cross_z > tr.TENNIS_NET_HEIGHT_M)
            and in_box
            and rig_sum["non_rubber_floor_contacts"] == 0
            and rig_sum["racket_floor_scrapes"] == 0
            and rig_sum["tether_peak_tension_n"] <= 1e-6
            and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
            and end_tilt <= 16.0
        )
        if ok:
            canonical_passed += 1
        results[trial.name] = {
            "passed": ok,
            "struck": struck,
            "hit_net": hit_net,
            "crossed_net": crossed_net,
            "net_cross_z_m": round(float(net_cross_z), 3) if net_cross_z is not None else None,
            "landed_xy_m": [round(landed_xy[0], 3), round(landed_xy[1], 3)] if landed_xy is not None else None,
            "in_box": in_box,
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "tether_peak_tension_n": rig_sum["tether_peak_tension_n"],
            "racket_floor_scrapes": rig_sum["racket_floor_scrapes"],
            "non_rubber_floor_contacts": rig_sum["non_rubber_floor_contacts"],
        }

    return {
        "canonical_passed": canonical_passed,
        "canonical_total": len(trials),
        "total_passed": canonical_passed,
        "total_shots": len(trials),
        "all_canonical_passed": bool(canonical_passed == len(trials)),
        "trials": results,
    }


def run_sports_dagger_distillation(
    *,
    task: str = "soccer_goalie",
    arch: str = "mlp",
    gru_dim: int = 192,
    chunk_len: int = 128,
    transition_weight: float = 0.0,
    strike_window_weight: float = 1.0,
    aim_center_court: bool = False,
    torque_loss_weight: float = 0.0,
    rescue_tilt_deg: float = 0.0,
    rescue_steps: int = 35,
    select_heldout: int = 0,
    rounds: int = 4,
    episodes_per_round: int = 8,
    horizon_steps: int = 320,
    net_arch: list[int] | None = None,
    epochs_per_round: int = 30,
    batch_size: int = 256,
    ep_batch_size: int = 8,
    learning_rate: float = 1e-3,
    lr_decay: float = 0.90,
    weight_decay: float = 1e-4,
    beta_start: float = 1.0,
    beta_decay: float = 0.55,
    beta_min: float = 0.0,
    seed: int = 42,
    backend: str = "numpy",
    device: str = "auto",
    workers: int = 1,
    num_random_eval: int = 0,
    eval_shots_limit: int | None = None,
    out_policy_path: Path | None = None,
    out_parity_path: Path | None = None,
    out_metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Run F0-weighted beta-annealed DAgger distillation for a floating-base sports task."""
    if task not in SUPPORTED_SPORTS_TASKS:
        raise ValueError(f"Unsupported sports task {task!r}")
    if arch not in ("mlp", "decoupled_gru"):
        raise ValueError(f"Unsupported sports arch {arch!r}")
    hidden_dims = list(net_arch) if net_arch is not None else [256, 256]

    base_spec, _ = sg.build_soccer_goalie_scene_spec(lod="lod0")
    base_model = base_spec.compile()
    if arch == "decoupled_gru":
        f0_weights = compute_f0_loss_weights(
            base_model, use_f0_weighting=True, min_weight=0.6, max_weight=2.5
        )
    else:
        f0_weights = compute_f0_loss_weights(base_model, use_f0_weighting=True)
    torque_ops = (
        pmu.build_muscle_torque_operator(base_model)
        if (arch == "decoupled_gru" and float(torque_loss_weight) > 0.0)
        else None
    )

    rng = np.random.default_rng(seed)
    if arch == "decoupled_gru":
        if backend != "torch":
            raise ValueError("arch='decoupled_gru' requires --backend torch")
        trainer: Any = ra.DecoupledGRUSequenceTrainer(
            SPORTS_OBS_DIM,
            bal_dim=int(gru_dim),
            man_dim=int(gru_dim),
            seed=seed,
            device=device,
            weight_decay=weight_decay,
        )
        resolved_device = str(trainer.device)
    elif backend == "torch":
        trainer = _TorchAdamMLP(
            SPORTS_OBS_DIM,
            hidden_dims,
            ACTION_DIM,
            seed=seed,
            device=device,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        resolved_device = str(trainer.device)
    elif backend == "numpy":
        trainer = _NumpyAdamMLP(SPORTS_OBS_DIM, hidden_dims, ACTION_DIM, seed=seed)
        resolved_device = "cpu"
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    obs_buf: np.ndarray | None = None
    act_buf: np.ndarray | None = None
    ep_obs_buf: list[np.ndarray] = []
    ep_act_buf: list[np.ndarray] = []
    ep_w_buf: list[np.ndarray] = []
    anchor_ep_count = 0
    obs_mean: np.ndarray | None = None
    obs_std: np.ndarray | None = None
    cur_policy: dict[str, Any] | None = None
    best_policy: dict[str, Any] | None = None
    best_eval: dict[str, Any] | None = None
    best_key = (-1, -1, -1, -1, -1e9)
    round_logs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for r_idx in range(int(rounds)):
        beta = 1.0 if r_idx == 0 else max(float(beta_min), float(beta_start) * (float(beta_decay) ** r_idx))
        if arch == "decoupled_gru":
            if task == "tennis_rally":
                # Tennis canonical & held-out trials have zero external torso pushes;
                # gentle action DART (ablation-verified: 6/12 & 12/12 0 N tether vs 3/12 at 0.0)
                # preserves balance & strike generalization across unseen ball launch offsets.
                dart_sig = max(0.0015, 0.005 * (0.85**r_idx))
                dart_push = 0.0
            else:
                dart_sig = 0.011 if r_idx == 0 else max(0.003, 0.010 * (0.85**r_idx))
                dart_push = 16.0 if r_idx < 3 else 20.0
        else:
            dart_sig = 0.0
            dart_push = 0.0
        jobs = []
        for ep_i in range(int(episodes_per_round)):
            # Keep ALL 3 canonical strokes (ep_i in 0,1,2) plus 1 randomized anchor (ep_i==3)
            # at clean beta=1.0 (~20% of 18-20 episodes) so FH-ST, FH-CC & BH all stay anchored!
            is_clean_anchor = bool(task == "tennis_rally" and (r_idx == 0 or ep_i < 4))
            ep_beta = 1.0 if is_clean_anchor else float(beta)
            ep_dart_sig = 0.0 if (ep_i < 4 and task == "tennis_rally") or ep_i < 3 else float(dart_sig)
            ep_dart_push = 0.0 if (ep_i < 4 and task == "tennis_rally") or ep_i < 3 else float(dart_push)
            jobs.append(
                {
                    "task": task,
                    "ep_idx": int(ep_i),
                    "seed": int(seed + r_idx * 1000 + ep_i),
                    "beta": float(ep_beta),
                    "horizon_steps": int(horizon_steps),
                    "policy_dict": cur_policy,
                    "dart_action_sigma": float(ep_dart_sig),
                    "dart_push_n": float(ep_dart_push),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "strike_window_weight": float(strike_window_weight),
                    "aim_center_court": bool(aim_center_court),
                }
            )
        if int(workers) > 1 and len(jobs) > 1:
            mp_method = "spawn" if (backend == "torch" or not sys.platform.startswith("linux")) else "fork"
            ctx = multiprocessing.get_context(mp_method)
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                eps = list(ex.map(_collect_sports_episode, jobs))
        else:
            eps = [_collect_sports_episode(j) for j in jobs]

        valid_eps = [e for e in eps if e["steps"] > 0]
        ep_obs_buf.extend([e["obs"] for e in valid_eps])
        ep_act_buf.extend([e["act"] for e in valid_eps])
        ep_w_buf.extend([e["step_weights"] for e in valid_eps])
        if r_idx == 0:
            anchor_ep_count = len(valid_eps)
        max_ep_buf = 400
        if len(ep_obs_buf) > max_ep_buf:
            keep_recent = max_ep_buf - anchor_ep_count
            ep_obs_buf = ep_obs_buf[:anchor_ep_count] + ep_obs_buf[-keep_recent:]
            ep_act_buf = ep_act_buf[:anchor_ep_count] + ep_act_buf[-keep_recent:]
            ep_w_buf = ep_w_buf[:anchor_ep_count] + ep_w_buf[-keep_recent:]
        new_obs = np.concatenate([e["obs"] for e in valid_eps], axis=0)
        new_act = np.concatenate([e["act"] for e in valid_eps], axis=0)
        if obs_buf is None:
            obs_buf = new_obs
            act_buf = new_act
        else:
            obs_buf = np.concatenate((obs_buf, new_obs), axis=0)[-250000:]
            act_buf = np.concatenate((act_buf, new_act), axis=0)[-250000:]

        if arch == "decoupled_gru":
            if obs_mean is None or obs_std is None:
                obs_mean = np.mean(obs_buf, axis=0, dtype=np.float64).astype(np.float32)
                obs_std = np.maximum(np.std(obs_buf, axis=0, dtype=np.float64), 1e-2).astype(
                    np.float32
                )
        else:
            obs_mean = np.mean(obs_buf, axis=0, dtype=np.float64).astype(np.float32)
            obs_std = np.maximum(np.std(obs_buf, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        assert obs_mean is not None and obs_std is not None
        x_norm = np.clip((obs_buf - obs_mean) / obs_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(np.float32)

        lr_now = float(learning_rate) * (
            float(lr_decay) ** r_idx if arch == "decoupled_gru" else 0.85 ** r_idx
        )
        if isinstance(trainer, ra.DecoupledGRUSequenceTrainer):
            ep_x_norm = [
                np.clip((o_ep - obs_mean) / obs_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(
                    np.float32, copy=False
                )
                for o_ep in ep_obs_buf
            ]
            lb, lm = trainer.train_episodes(
                ep_x_norm,
                ep_act_buf,
                f0_weights,
                epochs=int(epochs_per_round),
                ep_batch_size=max(4, min(int(ep_batch_size), len(ep_x_norm))),
                chunk_len=int(chunk_len),
                lr=lr_now,
                transition_weight=float(transition_weight),
                ep_step_weights=(ep_w_buf if float(strike_window_weight) > 1.0 else None),
                torque_ops=torque_ops,
                torque_loss_weight=float(torque_loss_weight),
                rng=rng,
            )
            loss = 0.5 * (lb + lm)
            cur_policy = ra.build_recurrent_policy_dict(
                task=task,
                task_family="sports",
                obs_dim=SPORTS_OBS_DIM,
                branches=trainer.export_branches(),
                obs_mean=obs_mean,
                obs_std=obs_std,
                policy_quality=f"distilled_qp_{task}_gru_colab",
                training_metadata={
                    "algorithm": "f0_weighted_bptt_dagger_decoupled_gru",
                    "round": r_idx + 1,
                    "rounds_total": int(rounds),
                    "dataset_samples": int(obs_buf.shape[0]),
                    "num_episodes": len(ep_x_norm),
                    "gru_dim": int(gru_dim),
                    "chunk_len": int(chunk_len),
                    "transition_weight": float(transition_weight),
                    "strike_window_weight": float(strike_window_weight),
                    "aim_center_court": bool(aim_center_court),
                    "torque_loss_weight": float(torque_loss_weight),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "lr_decay": float(lr_decay),
                    "backend": backend,
                    "device": resolved_device,
                    "seed": int(seed),
                    "loss_bal": round(lb, 6),
                    "loss_man": round(lm, 6),
                    "train_loss": round(float(loss), 6),
                },
            )
        else:
            loss = trainer.train_epochs(
                x_norm,
                act_buf,
                f0_weights,
                epochs=int(epochs_per_round),
                batch_size=int(batch_size),
                lr=lr_now,
                weight_decay=float(weight_decay),
                rng=rng,
            )
            cur_policy = build_sports_policy_dict(
                task=task,
                layers=trainer.to_policy_layers(),
                obs_mean=obs_mean,
                obs_std=obs_std,
                policy_quality=f"distilled_qp_{task}_colab",
                training_metadata={
                    "algorithm": "f0_weighted_beta_annealed_dagger",
                    "round": r_idx + 1,
                    "rounds_total": int(rounds),
                    "dataset_samples": int(obs_buf.shape[0]),
                    "net_arch": hidden_dims,
                    "backend": backend,
                    "device": resolved_device,
                    "seed": int(seed),
                    "train_loss": round(float(loss), 6),
                },
            )
        ev = (
            evaluate_neural_soccer_goalie(
                cur_policy,
                num_random_shots=int(num_random_eval),
                seed=seed + 99,
                eval_shots_limit=eval_shots_limit,
            )
            if task == "soccer_goalie"
            else evaluate_neural_tennis_rally(
                cur_policy,
                eval_trials_limit=eval_shots_limit,
            )
        )
        sel_passed = 0
        sel_total = 0
        if int(select_heldout) > 0 and task == "tennis_rally" and int(ev["canonical_passed"]) >= 1:
            from rl import heldout_eval as he

            sel_ev = he.evaluate_heldout(
                cur_policy,
                task,
                seed=int(seed) + 5000,
                num_trials=int(select_heldout),
                workers=min(int(workers), int(select_heldout)),
            )
            sel_passed = int(sel_ev["passed_count"])
            sel_total = int(sel_ev["total_trials"])
        key = (
            1 if ev["all_canonical_passed"] else 0,
            int(ev["canonical_passed"]) + sel_passed,
            sel_passed,
            int(ev["total_passed"]),
            -float(loss),
        )
        if key > best_key:
            best_key = key
            best_policy = cur_policy
            best_eval = ev
            if out_policy_path is not None:
                out_policy_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_policy_path, best_policy)
        round_logs.append(
            {
                "round": r_idx + 1,
                "beta": round(float(beta), 4),
                "dataset_samples": int(obs_buf.shape[0]),
                "train_loss": round(float(loss), 6),
                "canonical_passed": int(ev["canonical_passed"]),
                "total_passed": int(ev["total_passed"]),
                "sel_heldout_passed": sel_passed,
                "sel_heldout_total": sel_total,
            }
        )
        sel_str = f" sel={sel_passed}/{sel_total}" if sel_total > 0 else ""
        print(
            f"[sports-dagger:{task}] round={r_idx + 1}/{rounds} beta={beta:.2f} "
            f"samples={obs_buf.shape[0]} loss={loss:.6f} eval={ev['canonical_passed']}/{ev['canonical_total']} "
            f"total={ev['total_passed']}/{ev['total_shots']}{sel_str}",
            flush=True,
        )
        sel_ok = (int(select_heldout) <= 0) or (
            sel_total > 0 and sel_passed >= sel_total
        )
        min_stop_round = min(5, max(2, int(rounds) // 3))
        if ev["all_canonical_passed"] and sel_ok and r_idx >= min_stop_round and eval_shots_limit is None:
            par_chk = (
                ra.verify_recurrent_policy_parity(cur_policy, seq_steps=16, seed=seed)
                if ra.is_recurrent_policy(cur_policy)
                else verify_sports_policy_parity(cur_policy, num_samples=4, seed=seed)
            )
            if par_chk["passed"]:
                best_policy = cur_policy
                best_eval = ev
                if out_policy_path is not None:
                    write_json_ascii(out_policy_path, best_policy)
                break

    assert best_policy is not None
    parity = (
        ra.verify_recurrent_policy_parity(best_policy, seq_steps=16, seed=seed)
        if ra.is_recurrent_policy(best_policy)
        else verify_sports_policy_parity(best_policy, num_samples=4, seed=seed)
    )
    metrics = {
        "schema": "humanoid-robotics/anthro-sports-distill-report/1",
        "simulation_only": True,
        "physical_operation_authorized": False,
        "task": task,
        "backend": backend,
        "device": resolved_device,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rounds": round_logs,
        "best_eval": best_eval,
        "parity": {
            "max_abs_diff_stdlib_vs_numpy": parity["max_abs_diff_stdlib_vs_numpy"],
            "passed": parity["passed"],
        },
    }
    if out_policy_path is not None:
        write_json_ascii(out_policy_path, best_policy)
    if out_parity_path is not None:
        write_json_ascii(out_parity_path, parity)
    if out_metrics_path is not None:
        write_json_ascii(out_metrics_path, metrics)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill Milestone 21 sports QP teachers into neural JSON policies.")
    parser.add_argument("--task", choices=SUPPORTED_SPORTS_TASKS, default="soccer_goalie")
    parser.add_argument("--arch", choices=("mlp", "decoupled_gru"), default="mlp")
    parser.add_argument("--gru-dim", type=int, default=192)
    parser.add_argument("--chunk-len", type=int, default=128)
    parser.add_argument("--transition-weight", type=float, default=0.0)
    parser.add_argument("--strike-window-weight", type=float, default=1.0)
    parser.add_argument("--aim-center-court", action="store_true")
    parser.add_argument("--torque-loss-weight", type=float, default=0.0)
    parser.add_argument("--rescue-tilt-deg", type=float, default=0.0)
    parser.add_argument("--rescue-steps", type=int, default=35)
    parser.add_argument("--select-heldout", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--episodes-per-round", type=int, default=16)
    parser.add_argument("--horizon-steps", type=int, default=320)
    parser.add_argument("--net-arch", type=str, default="256,256")
    parser.add_argument("--epochs-per-round", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ep-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-decay", type=float, default=0.90)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--beta-decay", type=float, default=0.55)
    parser.add_argument("--beta-min", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--num-random-eval", type=int, default=5)
    parser.add_argument("--out-policy", type=Path, required=True)
    parser.add_argument("--out-parity", type=Path, required=True)
    parser.add_argument("--out-metrics", type=Path, default=None)
    args = parser.parse_args(argv)
    arch_dims = [int(x.strip()) for x in args.net_arch.split(",") if x.strip()]
    report = run_sports_dagger_distillation(
        task=args.task,
        arch=args.arch,
        gru_dim=args.gru_dim,
        chunk_len=args.chunk_len,
        transition_weight=args.transition_weight,
        strike_window_weight=args.strike_window_weight,
        aim_center_court=bool(args.aim_center_court),
        torque_loss_weight=args.torque_loss_weight,
        rescue_tilt_deg=args.rescue_tilt_deg,
        rescue_steps=args.rescue_steps,
        select_heldout=args.select_heldout,
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        horizon_steps=args.horizon_steps,
        net_arch=arch_dims,
        epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size,
        ep_batch_size=args.ep_batch_size,
        learning_rate=args.learning_rate,
        lr_decay=args.lr_decay,
        weight_decay=args.weight_decay,
        beta_decay=args.beta_decay,
        beta_min=args.beta_min,
        seed=args.seed,
        backend=args.backend,
        device=args.device,
        workers=args.workers,
        num_random_eval=args.num_random_eval,
        out_policy_path=args.out_policy,
        out_parity_path=args.out_parity,
        out_metrics_path=args.out_metrics,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
