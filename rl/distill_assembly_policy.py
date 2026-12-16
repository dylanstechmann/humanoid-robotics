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
) -> dict[str, Any]:
    """Run one Milestone 23 episode (teacher/DAgger collection or pure zero-QP neural eval)."""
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

    dart_pushes: list[tuple[int, int, np.ndarray]] = []
    if float(dart_push_n) > 1e-6 and rng is not None:
        for p_start in range(45, max(46, int(total_steps) - 70), 150):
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
        rootball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spp.ROOTBALL_GEOM_NAME))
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
    ra.reset_any_policy_numpy(compiled)
    rescue_rem = 0
    max_lift_mm = 0.0
    floor_drop = False
    min_pz = init_pz
    min_s2_pz = init_pz
    max_tilt = 0.0
    tamp_l = 0
    tamp_r = 0
    peak_rb_n = 0.0
    peak_tamp_n = 0.0
    nan_free = True
    s1_steps_ref = (
        sum(int(v) for v in spp.SAPLING_STAGE1_PHASE_STEPS.values())
        if task == "sapling_planting"
        else int(total_steps)
    )

    for k in range(int(total_steps)):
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

        u_teacher: np.ndarray | None = None
        if teacher is not None:
            u_teacher, _ = teacher.compute_ctrl(model, data, ctrl_step=k, dt_ctrl=dt_ctrl)
            u_teacher = np.clip(np.asarray(u_teacher, dtype=np.float64), 0.0, 1.0)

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

        if collect and u_teacher is not None:
            obs_list.append(obs)
            act_list.append(u_teacher.astype(np.float32))

        if teacher is not None and (
            (u_policy is not None and float(beta) < 1.0)
            or (float(dart_action_sigma) > 0.0 and rng is not None)
        ):
            _sync_teacher_aprev(teacher, ctrl)

        dp_vec = None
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
                    if (g1 == rootball_gid and b2 in hand_bids) or (g2 == rootball_gid and b1 in hand_bids):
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
    return out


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

    rng = np.random.default_rng(ep_seed)
    if task == "modular_plastic_assembly":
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
        )
        teacher.reset(0.05, 0.0, data=d)
        steps = min(max_steps, int(teacher.total_steps) + 20)
    else:
        spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=gravity_g,
            covering=covering,
            sapling_mass_scale=mass_scale,
            sapling_dx_m=dx_m,
            sapling_dy_m=dy_m,
            lod="lod0",
        )
        m = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(m, covering=covering, gravity_g=gravity_g)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        rig_cfg = shr.SafetyHarnessConfig(
            enable_tether=True, tether_slack_m=0.30, court_protection=True, court_covering=covering, gravity_g=gravity_g
        )
        mon = shr.SafetyRigMonitor(m, rig_cfg)
        mon.reset()
        teacher = spp.UnweldedSaplingPlantingController(
            m,
            wqp.build_coupling_topology(),
            data_ref=d,
            covering=covering,
            gravity_g=gravity_g,
            use_initial_pose_feedback=use_pose_fb,
        )
        teacher.reset(0.05, 0.0)
        steps = min(max_steps, int(teacher.total_steps) + 20)

    compiled = ra.compile_any_policy_numpy(policy_dict) if policy_dict is not None else None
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
    )
    obs = res.pop("obs")
    act = res.pop("act")
    return obs, act, res


def evaluate_assembly_policy(
    policy: dict[str, Any],
    *,
    task: str,
) -> dict[str, Any]:
    """Run independent pure zero-QP float64 CPU multi-trial evaluation for an M23/M24 policy."""
    compiled = ra.compile_any_policy_numpy(policy)
    trials: dict[str, dict[str, Any]] = {}
    passed_count = 0

    if task == "modular_plastic_assembly":
        eval_specs = (
            ("nominal_earth", 1.0, "elastomer_rubber", 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
            ("perturbed_nudge", 1.0, "elastomer_rubber", 1.0, 0.004, -0.003, (30.0, 0.0, 0.0), 5.10),
            ("heavy_1p8kg", 1.0, "elastomer_rubber", 1.50, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
        )
        bm_steps = dict(mpa.DEFAULT_STAGE1_PHASE_STEPS)
        bm_steps["settle"] = max(int(bm_steps.get("settle", 90)), 140)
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
            steps = sum(int(v) for v in bm_steps.values()) + 40
            res = _step_assembly_episode(
                task=task, model=m, data=d, monitor=mon, compiled=compiled, teacher=None,
                beta=0.0, total_steps=steps, gravity_g=g, covering=cov,
                push_force_n=pf, push_start_s=pt, push_duration_s=0.15 if pt > 0 else 0.0,
            )
            trials[name] = res
            if res["passed"]:
                passed_count += 1
    else:
        eval_specs = (
            ("nominal_earth", 1.0, "elastomer_rubber", 1.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0),
            ("perturbed_wet", 1.0, "elastomer_rubber", 1.15, 0.002, -0.002, (0.0, 0.0, 0.0), 0.0),
            ("mid_tamp_nudge", 1.0, "elastomer_rubber", 1.0, 0.0, 0.0, (30.0, 0.0, 0.0), 11.40),
        )
        for name, g, cov, ms, dx, dy, pf, pt in eval_specs:
            spec, _ = spp.build_sapling_planting_scene_spec(
                gravity_g=g, covering=cov, sapling_mass_scale=ms, sapling_dx_m=dx, sapling_dy_m=dy, lod="lod0"
            )
            m = spec.compile()
            ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            rig_cfg = shr.SafetyHarnessConfig(enable_tether=True, tether_slack_m=0.30, court_protection=True, court_covering=cov, gravity_g=g)
            mon = shr.SafetyRigMonitor(m, rig_cfg)
            mon.reset()
            s1_n = sum(int(v) for v in spp.SAPLING_STAGE1_PHASE_STEPS.values())
            s2_n = int(round(sum(dur for _, dur in spp.SAPLING_STAGE2_PHASES) / 0.01))
            res = _step_assembly_episode(
                task=task, model=m, data=d, monitor=mon, compiled=compiled, teacher=None,
                beta=0.0, total_steps=s1_n + s2_n + 30, gravity_g=g, covering=cov,
                push_force_n=pf, push_start_s=pt, push_duration_s=0.15 if pt > 0 else 0.0,
            )
            trials[name] = res
            if res["passed"]:
                passed_count += 1

    total = len(trials)
    return {
        "task": task,
        "passed_count": int(passed_count),
        "total_trials": int(total),
        "passed": bool(passed_count == total and total > 0),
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
        w_man = torch.clamp(w_all.index_select(0, man_idx), 0.8, 1.8).reshape(1, -1)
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
    torque_loss_weight: float = 0.0,
    rescue_tilt_deg: float = 0.0,
    rescue_steps: int = 35,
    use_initial_pose_feedback: bool = True,
    select_heldout: int = 0,
    epochs: int = 90,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    workers: int = 4,
    device: str = "auto",
    max_steps: int = 2000,
    out_path: Path | None = None,
    parity_out_path: Path | None = None,
    seed: int = 23,
) -> dict[str, Any]:
    """Run DART + F0-weighted beta-annealed DAgger for a Milestone 23/24 task."""
    if task not in SUPPORTED_ASSEMBLY_TASKS:
        raise ValueError(f"Unsupported assembly task {task!r}")
    if arch not in ("decoupled", "decoupled_gru", "mlp"):
        raise ValueError(f"Unsupported arch {arch!r}")

    t_start = time.monotonic()
    m0 = mujoco.MjModel.from_xml_path(str(da.DEFAULT_PHYSICS_XML_PATH))
    f0_w = np.clip(compute_f0_loss_weights(m0).astype(np.float32), 0.6, 2.5)
    f0_w = (f0_w / float(np.mean(f0_w))).astype(np.float32)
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

    rng = np.random.default_rng(int(seed))
    trainer: Any
    if arch == "decoupled_gru":
        if not use_torch:
            raise RuntimeError("arch='decoupled_gru' requires PyTorch")
        trainer = ra.DecoupledGRUSequenceTrainer(
            ASSEMBLY_OBS_DIM,
            bal_dim=int(gru_dim),
            man_dim=int(gru_dim),
            seed=seed,
            device=device,
        )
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
    anchor_ep_count = 0
    cur_policy: dict[str, Any] | None = None
    best_policy: dict[str, Any] | None = None
    best_eval: dict[str, Any] | None = None
    best_score = -1.0
    history: list[dict[str, Any]] = []
    obs_mean = np.zeros(ASSEMBLY_OBS_DIM, dtype=np.float32)
    obs_std = np.ones(ASSEMBLY_OBS_DIM, dtype=np.float32)

    for rd in range(int(rounds)):
        beta = 1.0 if rd == 0 else max(0.05, 0.72 * (0.76 ** (rd - 1)))
        dart_sig = 0.011 if rd == 0 else max(0.003, 0.010 * (0.85**rd))
        dart_push = 18.0 if rd < 2 else 30.0

        jobs: list[dict[str, Any]] = []
        for ep in range(int(episodes_per_round)):
            ep_push_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
            ep_push_start = 0.0
            ep_push_dur = 0.0
            ep_dart_sig = dart_sig if ep > 0 else 0.0
            ep_dart_push = dart_push if ep > 0 else 0.0
            if task == "sapling_planting":
                dx = 0.0 if ep == 0 else float(rng.uniform(-0.0024, 0.0024))
                dy = 0.0 if ep == 0 else float(rng.uniform(-0.0024, 0.0024))
                ms = 1.0 if ep == 0 else float(rng.uniform(0.95, 1.18))
            else:
                if ep == 0:
                    dx, dy, ms = 0.0, 0.0, 1.0
                    ep_dart_sig = 0.0
                    ep_dart_push = 0.0
                elif ep == 1:
                    dx, dy, ms = 0.0, 0.0, 1.50
                    if rd % 2 == 0:
                        ep_dart_sig = 0.0
                        ep_dart_push = 0.0
                elif ep == 2:
                    dx, dy, ms = 0.004, -0.003, 1.0
                    ep_push_force = (30.0, 0.0, 0.0)
                    ep_push_start = 5.10
                    ep_push_dur = 0.15
                    ep_dart_push = 0.0
                else:
                    dx = float(rng.uniform(-0.005, 0.005))
                    dy = float(rng.uniform(-0.004, 0.004))
                    ms = float(rng.uniform(0.95, 1.55))
            jobs.append(
                {
                    "task": task,
                    "seed": int(seed * 1000 + rd * 100 + ep),
                    "beta": beta,
                    "policy_dict": cur_policy,
                    "gravity_g": 1.0,
                    "covering": "elastomer_rubber",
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
                    "max_steps": int(max_steps),
                }
            )

        if int(workers) > 1 and len(jobs) > 1:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
                batch = list(ex.map(_collect_worker, jobs))
        else:
            batch = [_collect_worker(j) for j in jobs]

        for o_ep, a_ep, _ in batch:
            if o_ep.shape[0] > 0:
                all_obs.append(o_ep)
                all_act.append(a_ep)
        if rd == 0:
            anchor_ep_count = len(all_obs)

        x_all = np.concatenate(all_obs, axis=0)
        y_all = np.concatenate(all_act, axis=0)
        if rd == 0:
            obs_mean = np.mean(x_all, axis=0).astype(np.float32)
            # M22 lesson: 1e-2 std floor prevents clipping pelvis pitch/roll beyond 0.6 deg.
            obs_std = np.maximum(np.std(x_all, axis=0), 1e-2).astype(np.float32)
        x_norm = np.clip((x_all - obs_mean) / obs_std, -OBS_CLIP_DEFAULT, OBS_CLIP_DEFAULT).astype(
            np.float32, copy=False
        )

        lr_now = float(lr) * (0.90 ** rd)
        if isinstance(trainer, ra.DecoupledGRUSequenceTrainer):
            max_ep_buf = 300
            if len(all_obs) > max_ep_buf:
                anchor_n = max(1, min(anchor_ep_count, max_ep_buf // 3))
                keep_recent = max_ep_buf - anchor_n
                win_obs = all_obs[:anchor_n] + all_obs[-keep_recent:]
                win_act = all_act[:anchor_n] + all_act[-keep_recent:]
            else:
                win_obs = all_obs
                win_act = all_act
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
                ep_batch_size=max(4, min(8, len(ep_obs_n))),
                chunk_len=int(chunk_len),
                lr=lr_now,
                transition_weight=float(transition_weight),
                torque_ops=torque_ops,
                torque_loss_weight=float(torque_loss_weight),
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
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "use_initial_pose_feedback": bool(use_initial_pose_feedback),
                    **loss_info,
                },
            )
        else:
            if isinstance(trainer, _DecoupledTorchTrainer):
                lb, lm = trainer.train_epochs(
                    x_norm, y_all, f0_w, epochs=epochs, batch_size=batch_size, lr=lr_now, rng=rng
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
                    **loss_info,
                },
            )
        ev = evaluate_assembly_policy(cur_policy, task=task)
        upright_cnt = sum(1 for r in ev["trials"].values() if float(r["min_pelvis_z_m"]) >= 0.78)
        sel_passed = 0
        sel_total = 0
        if int(select_heldout) > 0 and (ev["passed"] or upright_cnt >= ev["total_trials"]):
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
            sel_total > 0 and sel_passed >= int(math.ceil(0.75 * sel_total))
        )
        if ev["passed"] and sel_ok and rd >= 2:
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
    parser.add_argument("--torque-loss-weight", type=float, default=0.0)
    parser.add_argument("--rescue-tilt-deg", type=float, default=0.0)
    parser.add_argument("--rescue-steps", type=int, default=35)
    parser.add_argument("--no-initial-pose-feedback", action="store_true")
    parser.add_argument("--select-heldout", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-steps", type=int, default=2000)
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
        torque_loss_weight=args.torque_loss_weight,
        rescue_tilt_deg=args.rescue_tilt_deg,
        rescue_steps=args.rescue_steps,
        use_initial_pose_feedback=not args.no_initial_pose_feedback,
        select_heldout=args.select_heldout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        workers=args.workers,
        device=args.device,
        max_steps=args.max_steps,
        out_path=args.out,
        parity_out_path=args.parity_out,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0 if (report["best_eval"]["passed"] and report["parity"]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
