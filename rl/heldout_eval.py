#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Seeded held-out perturbation evaluator for Milestone 25 zero-QP policies.

Generates deterministic, unseen perturbation specifications inside each task's
training envelope using a held-out seed (default ``9001``, strictly disjoint
from training and round-selection seeds) and evaluates policies on independent
float64 CPU MuJoCo ``4.1.0`` using the exact canonical episode steppers.

``heldout_specs`` is pure Python stdlib (zero third-party imports at load time)
so pure-stdlib CI tests can verify determinism and seed-disjointness directly.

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
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HELDOUT_EVAL_SCHEMA = "humanoid-robotics/anthro-heldout-eval/1"
HELDOUT_TRIALS_DEFAULT = 12
HELDOUT_SEED_DEFAULT = 9001
HELDOUT_MIN_PASS_DEFAULT = 9

RESERVED_TRAINING_SEEDS: frozenset[int] = frozenset({20, 21, 22, 23, 24, 25, 26, 27, 28, 42})

SUPPORTED_HELDOUT_TASKS: tuple[str, ...] = (
    "modular_plastic_assembly",
    "sapling_planting",
    "laundry_handling",
    "pancake_cooking",
    "tennis_rally",
    "bipedal_step",
    "fruit_juicing",
    "soccer_goalie",
)


def default_assembly_covering_for_gravity(gravity_g: float) -> str:
    """Resolve canonical non-biological covering for Earth/Mars/Moon manipulation."""
    g = float(gravity_g)
    return "printed_polymer" if (0.25 <= g < 0.60) else "elastomer_rubber"


def heldout_specs(
    task: str,
    *,
    seed: int = HELDOUT_SEED_DEFAULT,
    num_trials: int = HELDOUT_TRIALS_DEFAULT,
    gravity_g: float = 1.0,
    covering: str | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic unseen held-out perturbation specs (pure stdlib)."""
    if task not in SUPPORTED_HELDOUT_TASKS:
        raise ValueError(f"Unsupported held-out task {task!r}; expected {SUPPORTED_HELDOUT_TASKS}")
    if int(num_trials) <= 0:
        raise ValueError(f"num_trials must be > 0, got {num_trials}")

    g_val = float(gravity_g)
    offworld = abs(g_val - 1.0) > 1e-6
    g_salt = int(round(g_val * 1000)) if offworld else 0
    prng = random.Random(
        int(seed) * 1009 + SUPPORTED_HELDOUT_TASKS.index(task) * 97 + g_salt * 31
    )
    specs: list[dict[str, Any]] = []

    for idx in range(int(num_trials)):
        name = (
            f"heldout_{task}_g{g_salt:04d}_{idx:02d}"
            if offworld
            else f"heldout_{task}_{idx:02d}"
        )
        if task == "modular_plastic_assembly":
            cov = (
                str(covering)
                if covering is not None
                else default_assembly_covering_for_gravity(g_val)
            )
            has_push = idx % 2 == 1
            if offworld:
                pmin, pmax = (8.0, 16.0) if g_val < 0.25 else (12.0, 24.0)
                t0, t1 = (7.0, 10.5) if g_val < 0.25 else (6.5, 9.5)
            else:
                pmin, pmax = (15.0, 30.0)
                t0, t1 = (4.2, 6.2)
            push_mag = prng.uniform(pmin, pmax) if has_push else 0.0
            push_ang = prng.uniform(0.0, 2.0 * math.pi) if has_push else 0.0
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "gravity_g": g_val,
                    "covering": cov,
                    "dx_m": round(prng.uniform(-0.005, 0.005), 6),
                    "dy_m": round(prng.uniform(-0.004, 0.004), 6),
                    "mass_scale": round(prng.uniform(0.95, 1.55), 4),
                    "push_force_n": [
                        round(push_mag * math.cos(push_ang), 3),
                        round(push_mag * math.sin(push_ang), 3),
                        0.0,
                    ],
                    "push_start_s": round(prng.uniform(t0, t1), 3) if has_push else 0.0,
                    "push_duration_s": 0.15 if has_push else 0.0,
                }
            )
        elif task == "sapling_planting":
            cov = (
                str(covering)
                if covering is not None
                else default_assembly_covering_for_gravity(g_val)
            )
            has_push = idx % 2 == 1
            if offworld:
                pmin, pmax = (12.0, 24.0)
                t0, t1 = (16.5, 18.2)
            else:
                pmin, pmax = (15.0, 30.0)
                t0, t1 = (10.5, 12.2)
            push_mag = prng.uniform(pmin, pmax) if has_push else 0.0
            push_ang = prng.uniform(0.0, 2.0 * math.pi) if has_push else 0.0
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "gravity_g": g_val,
                    "covering": cov,
                    "dx_m": round(prng.uniform(-0.0024, 0.0024), 6),
                    "dy_m": round(prng.uniform(-0.0024, 0.0024), 6),
                    "mass_scale": round(prng.uniform(0.95, 1.18), 4),
                    "push_force_n": [
                        round(push_mag * math.cos(push_ang), 3),
                        round(push_mag * math.sin(push_ang), 3),
                        0.0,
                    ],
                    "push_start_s": round(prng.uniform(t0, t1), 3) if has_push else 0.0,
                    "push_duration_s": 0.15 if has_push else 0.0,
                }
            )
        elif task == "laundry_handling":
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "garment_tier": "hinged_garment",
                    "dx_m": round(prng.uniform(-0.007, 0.007), 6),
                    "dy_m": round(prng.uniform(-0.006, 0.006), 6),
                    "friction_scale": round(prng.uniform(0.90, 1.18), 4),
                }
            )
        elif task == "pancake_cooking":
            has_push = idx % 2 == 1
            sign = 1.0 if (idx % 4 == 1) else -1.0
            push_x = sign * prng.uniform(18.0, 35.0) if has_push else 0.0
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "flip_target": "plate",
                    "dx_m": round(prng.uniform(-0.006, 0.006), 6),
                    "dy_m": round(prng.uniform(-0.006, 0.006), 6),
                    "mass_scale": round(prng.uniform(0.90, 1.20), 4),
                    "push_force_n": [round(push_x, 3), 0.0, 0.0],
                    "push_start_s": round(prng.uniform(5.2, 6.2), 3) if has_push else 0.0,
                    "push_duration_s": 0.15 if has_push else 0.0,
                }
            )
        elif task == "tennis_rally":
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "base_trial_idx": idx % 3,
                    "dx_m": round(prng.uniform(-0.03, 0.03), 6),
                    "dt_launch_s": round(prng.uniform(-0.02, 0.02), 5),
                }
            )
        elif task == "bipedal_step":
            has_push = idx % 2 == 1
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "eval_steps": 720,
                    "gait_period_s": 7.2,
                    "push_force_n": round(prng.uniform(10.0, 25.0), 3) if has_push else 0.0,
                }
            )
        elif task == "fruit_juicing":
            has_push = idx % 2 == 1
            sign = 1.0 if (idx % 4 == 1) else -1.0
            push_x = sign * prng.uniform(18.0, 35.0) if has_push else 0.0
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "dx_m": round(prng.uniform(-0.003, 0.003), 6),
                    "dy_m": round(prng.uniform(-0.003, 0.003), 6),
                    "mass_scale": round(prng.uniform(0.92, 1.14), 4),
                    "push_force_n": [round(push_x, 3), 0.0, 0.0],
                    "push_start_s": round(prng.uniform(14.0, 15.2), 3) if has_push else 0.0,
                    "push_duration_s": 0.15 if has_push else 0.0,
                }
            )
        else:  # soccer_goalie
            tx = round(prng.uniform(-0.28, 0.26), 5)
            tz = round(prng.uniform(0.76, 1.42), 5)
            tf = round(prng.uniform(0.44, 0.57), 5)
            sx = round(prng.uniform(-0.12, 0.12), 5)
            lt = round(prng.uniform(0.50, 0.65), 5)
            specs.append(
                {
                    "name": name,
                    "task": task,
                    "trial_seed": int(seed * 100 + idx),
                    "start_pos_m": [sx, -4.82, 0.25],
                    "target_xyz_m": [tx, -0.22, tz],
                    "flight_time_s": tf,
                    "launch_time_s": lt,
                    "duration_s": 3.20,
                }
            )
    return specs


def _eval_single_heldout_worker(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Run one unseen held-out float64 CPU trial (multiprocessing spawn-safe)."""
    import time

    import mujoco
    import numpy as np

    from rl import recurrent_actor as ra
    from tools.anthro import env_covering_suite as ecs, safety_harness_rig as shr

    def _compile_retry(spec_obj: Any) -> Any:
        for attempt in range(4):
            try:
                return spec_obj.compile()
            except ValueError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
        raise RuntimeError("unreachable")

    policy = payload["policy"]
    spec_item = payload["spec"]
    task = str(spec_item["task"])
    name = str(spec_item["name"])
    compiled = ra.compile_any_policy_numpy(policy)

    if task in ("modular_plastic_assembly", "sapling_planting"):
        from rl import neural_obs
        from rl.distill_assembly_policy import _step_assembly_episode
        from tools.anthro import modular_plastic_assembly_qp as mpa, sapling_planting_qp as spp

        g = float(spec_item["gravity_g"])
        cov = str(spec_item["covering"])
        dx = float(spec_item["dx_m"])
        dy = float(spec_item["dy_m"])
        ms = float(spec_item["mass_scale"])
        pf = tuple(float(v) for v in spec_item["push_force_n"])
        pt = float(spec_item["push_start_s"])
        pd = float(spec_item["push_duration_s"])

        if task == "modular_plastic_assembly":
            spec, _ = mpa.build_modular_assembly_scene_spec(
                gravity_g=g,
                covering=cov,
                panel_mass_kg=mpa.PANEL_DEFAULT_MASS_KG * ms,
                panel_dx_m=dx,
                panel_dy_m=dy,
                include_pin_stage=False,
                lod="lod0",
            )
            steps = neural_obs.default_modular_assembly_total_steps(gravity_g=g)
            slack = 0.28
        else:
            spec, _ = spp.build_sapling_planting_scene_spec(
                gravity_g=g,
                covering=cov,
                sapling_mass_scale=ms,
                sapling_dx_m=dx,
                sapling_dy_m=dy,
                scene_layout=spp.sapling_scene_layout_from_policy(policy),
                lod="lod0",
            )
            steps = neural_obs.default_sapling_planting_total_steps(gravity_g=g)
            slack = 0.30

        m = _compile_retry(spec)
        ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        rig_cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=slack,
            court_protection=True,
            court_covering=cov,
            gravity_g=g,
        )
        mon = shr.SafetyRigMonitor(m, rig_cfg)
        mon.reset()
        res = _step_assembly_episode(
            task=task,
            model=m,
            data=d,
            monitor=mon,
            compiled=compiled,
            teacher=None,
            beta=0.0,
            total_steps=steps,
            gravity_g=g,
            covering=cov,
            push_force_n=pf,
            push_start_s=pt,
            push_duration_s=pd,
            collect=False,
        )
        return name, res

    if task in ("laundry_handling", "pancake_cooking", "fruit_juicing"):
        from rl.distill_domestic_policy import _step_domestic_episode
        from tools.anthro import (
            fruit_juicing_qp as fjq,
            laundry_handling_qp as lhq,
            pancake_cooking_qp as pcq,
        )

        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        if task == "fruit_juicing":
            fpos = (
                fjq.FRUIT_STAGE_POS[0] + float(spec_item["dx_m"]),
                fjq.FRUIT_STAGE_POS[1] + float(spec_item["dy_m"]),
                fjq.FRUIT_STAGE_POS[2],
            )
            spec, _ = fjq.build_fruit_juicing_scene_spec(
                rig_config=cfg,
                fruit_pos_xyz=fpos,
                fruit_mass_scale=float(spec_item["mass_scale"]),
                lod="lod0",
                covering="none",
            )
            m = _compile_retry(spec)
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
                total_steps=1860,
                push_force_n=tuple(float(v) for v in spec_item["push_force_n"]),
                push_start_s=float(spec_item["push_start_s"]),
                push_duration_s=float(spec_item["push_duration_s"]),
                collect=False,
            )
            return name, res
        if task == "laundry_handling":
            spec, _ = lhq.build_laundry_handling_scene_spec(
                rig_config=cfg,
                garment_tier=str(spec_item["garment_tier"]),
                garment_dx_m=float(spec_item["dx_m"]),
                garment_dy_m=float(spec_item["dy_m"]),
                friction_scale=float(spec_item["friction_scale"]),
                lod="lod0",
                covering="none",
            )
            m = _compile_retry(spec)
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
                total_steps=1120,
                garment_tier="hinged_garment",
                collect=False,
            )
            return name, res

        spec, _ = pcq.build_pancake_cooking_scene_spec(
            rig_config=cfg,
            pancake_dx_m=float(spec_item["dx_m"]),
            pancake_dy_m=float(spec_item["dy_m"]),
            pancake_mass_scale=float(spec_item["mass_scale"]),
            lod="lod0",
            covering="none",
        )
        m = _compile_retry(spec)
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
            total_steps=1150,
            flip_target=str(spec_item["flip_target"]),
            push_force_n=tuple(float(v) for v in spec_item["push_force_n"]),
            push_start_s=float(spec_item["push_start_s"]),
            push_duration_s=float(spec_item["push_duration_s"]),
            collect=False,
        )
        return name, res

    if task == "tennis_rally":
        from rl.export_policy import ACTION_DIM
        from rl.sports_env import extract_sports_obs
        from tools.anthro import stand_balance_qp as sbq, tennis_rally_qp as tr

        trials = tr.build_default_tennis_trials()[:3]
        base_trial = trials[int(spec_item["base_trial_idx"]) % len(trials)]
        base_feed = base_trial.feeds[0]
        start_pos = (
            float(base_feed.start_pos_m[0]) + float(spec_item["dx_m"]),
            float(base_feed.start_pos_m[1]),
            float(base_feed.start_pos_m[2]),
        )
        launch_time_s = float(base_feed.launch_time_s) + float(spec_item["dt_launch_s"])

        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=True,
            racket_weld_enabled=True,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        spec, _ = tr.build_tennis_rally_scene_spec(
            rig_config=cfg, ball_spawn_xyz=start_pos, lod="lod0"
        )
        model = _compile_retry(spec)
        shr.apply_safety_rig_runtime(model, cfg)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        monitor = shr.SafetyRigMonitor(model, cfg)
        monitor.sample_substep(model, data)
        ra.reset_any_policy_numpy(compiled)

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

        step_dt = float(model.opt.timestep) * tr.TENNIS_FRAME_SKIP
        total_steps = max(1, int(round(float(base_trial.duration_s) / step_dt)))
        launch_step = max(1, int(round(launch_time_s / step_dt)))
        ball_launched = False
        struck = False
        hit_net = False
        crossed_net = False
        net_cross_z = None
        landed_xy = None
        prev_y = float(start_pos[1])
        end_tilt = 0.0
        fbuf = np.zeros(6, dtype=np.float64)

        for step_k in range(total_steps):
            if not ball_launched:
                if step_k == launch_step:
                    data.qpos[ball_qadr : ball_qadr + 3] = start_pos
                    data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    data.qvel[ball_vadr : ball_vadr + 3] = base_feed.launch_vel_mps
                    data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                    mujoco.mj_forward(model, data)
                    ball_launched = True
                else:
                    data.qpos[ball_qadr : ball_qadr + 3] = start_pos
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
                        elif struck and og == floor_gid and landed_xy is None and fn > 1e-3:
                            if float(bp[1]) <= tr.TENNIS_NET_Y_M:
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
            and crossed_net
            and not hit_net
            and (net_cross_z or 0.0) > tr.TENNIS_NET_HEIGHT_M
            and in_box
            and rig_sum["racket_floor_scrapes"] == 0
            and rig_sum["non_rubber_floor_contacts"] == 0
            and rig_sum["tether_peak_tension_n"] <= 1e-6
            and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
            and end_tilt <= 16.0
        )
        return name, {
            "passed": ok,
            "struck": struck,
            "crossed_net": crossed_net,
            "hit_net": hit_net,
            "net_cross_z_m": round(float(net_cross_z), 4) if net_cross_z is not None else None,
            "in_opponent_box": in_box,
            "racket_floor_scrapes": int(rig_sum["racket_floor_scrapes"]),
            "tether_peak_tension_n": float(rig_sum["tether_peak_tension_n"]),
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "nan_free": bool(rig_sum["nan_free"]),
        }

    if task == "soccer_goalie":
        from rl.export_policy import ACTION_DIM
        from rl.sports_env import extract_sports_obs
        from tools.anthro import soccer_goalie_qp as sg, stand_balance_qp as sbq

        start_pos = tuple(float(v) for v in spec_item["start_pos_m"])
        target_xyz = tuple(float(v) for v in spec_item["target_xyz_m"])
        flight_time_s = float(spec_item["flight_time_s"])
        launch_time_s = float(spec_item["launch_time_s"])
        duration_s = float(spec_item.get("duration_s", 3.20))
        launch_vel = sg._solve_launch_vel(start_pos, target_xyz, flight_time_s)

        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        spec, _ = sg.build_soccer_goalie_scene_spec(
            rig_config=cfg, ball_spawn_xyz=start_pos, lod="lod0"
        )
        model = _compile_retry(spec)
        shr.apply_safety_rig_runtime(model, cfg)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        monitor = shr.SafetyRigMonitor(model, cfg)
        monitor.sample_substep(model, data)
        ra.reset_any_policy_numpy(compiled)

        ball_bid = int(model.body(sg.BALL_BODY_NAME).id)
        ball_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sg.BALL_GEOM_NAME)
        )
        ball_jid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint")
        )
        ball_qadr = int(model.jnt_qposadr[ball_jid])
        ball_vadr = int(model.jnt_dofadr[ball_jid])
        pelvis_id = int(model.body("pelvis").id)
        humanoid_bodies = frozenset(range(1, min(104, int(model.nbody))))

        frame_skip = 5
        step_dt = float(model.opt.timestep) * frame_skip
        total_steps = max(1, int(round(duration_s / step_dt)))
        launch_step = max(1, int(round(launch_time_s / step_dt)))
        ball_launched = False
        ball_blocked = False
        goal_conceded = False
        end_tilt = 0.0
        fbuf = np.zeros(6, dtype=np.float64)

        for step_k in range(total_steps):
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
        return name, {
            "passed": ok,
            "saved": saved,
            "ball_contacted": bool(ball_blocked),
            "goal_conceded": bool(goal_conceded),
            "non_rubber_floor_contacts": int(rig_sum["non_rubber_floor_contacts"]),
            "tether_peak_tension_n": float(rig_sum["tether_peak_tension_n"]),
            "min_pelvis_z_m": rig_sum["min_pelvis_z_m"],
            "end_pelvis_tilt_deg": round(float(end_tilt), 3),
            "nan_free": bool(rig_sum["nan_free"]),
        }

    # bipedal_step
    from rl.distill_qp_policy import _evaluate_student_closed_loop
    from rl.export_policy import DEFAULT_PHYSICS_XML_PATH

    grav_g = float(spec_item.get("gravity_g", 1.0))
    ev = _evaluate_student_closed_loop(
        policy,
        task="bipedal_step",
        physics_xml=DEFAULT_PHYSICS_XML_PATH,
        eval_episodes=1,
        eval_steps=int(spec_item["eval_steps"]),
        frame_skip=5,
        seed=int(spec_item["trial_seed"]),
        gait_period_s=float(spec_item["gait_period_s"]),
        push_force_n=float(spec_item["push_force_n"]),
        gravities=(grav_g,),
    )
    ok = bool(ev["all_finite"] and int(ev["collapsed_episodes"]) == 0)
    if abs(grav_g - 1.0) > 1e-6:
        ok = bool(
            ok
            and float(ev["min_pelvis_z_m"]) >= 0.80
            and float(ev["mean_max_tilt_deg"]) <= 25.0
        )
    return name, {
        "passed": ok,
        "gravity_g": grav_g,
        "survival_s": float(ev["mean_survival_s"]),
        "forward_progress_m": float(ev["mean_forward_progress_m"]),
        "max_tilt_deg": float(ev["mean_max_tilt_deg"]),
        "min_pelvis_z_m": float(ev["min_pelvis_z_m"]),
        "all_finite": bool(ev["all_finite"]),
    }


def multigravity_bipedal_specs(
    *,
    seed: int = HELDOUT_SEED_DEFAULT,
    gravities: tuple[float, ...] = (1.0, 0.378, 0.165),
    trials_per_gravity: int = 4,
) -> list[dict[str, Any]]:
    """Build deterministic unseen Earth/Mars/Moon bipedal held-out specs (pure stdlib)."""
    prng = random.Random(int(seed) * 2027 + 313)
    specs: list[dict[str, Any]] = []
    idx = 0
    for grav in gravities:
        g = float(grav)
        g_tag = f"g{int(round(g * 1000)):04d}"
        for local_i in range(int(trials_per_gravity)):
            has_push = local_i % 2 == 1
            push_n = round(prng.uniform(10.0, 25.0) * g, 3) if has_push else 0.0
            specs.append(
                {
                    "name": f"heldout_bipedal_{g_tag}_{local_i:02d}",
                    "task": "bipedal_step",
                    "trial_seed": int(seed * 100 + idx),
                    "gravity_g": g,
                    "eval_steps": 720,
                    "gait_period_s": 7.2,
                    "push_force_n": push_n,
                }
            )
            idx += 1
    return specs


def evaluate_multigravity_bipedal_heldout(
    policy: dict[str, Any],
    *,
    seed: int = HELDOUT_SEED_DEFAULT,
    gravities: tuple[float, ...] = (1.0, 0.378, 0.165),
    trials_per_gravity: int = 4,
    workers: int = 4,
) -> dict[str, Any]:
    """Evaluate a single zero-QP bipedal policy across Earth/Mars/Moon on float64 CPU."""
    specs = multigravity_bipedal_specs(
        seed=seed, gravities=gravities, trials_per_gravity=trials_per_gravity
    )
    payloads = [{"policy": policy, "spec": sp} for sp in specs]
    if int(workers) > 1 and len(payloads) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(payloads)), mp_context=ctx
        ) as ex:
            results = list(ex.map(_eval_single_heldout_worker, payloads))
    else:
        results = [_eval_single_heldout_worker(p) for p in payloads]

    trials_map = {name: res for name, res in results}
    passed_count = sum(1 for res in trials_map.values() if bool(res.get("passed", False)))
    total = len(trials_map)
    by_gravity: dict[str, dict[str, int]] = {}
    for g in gravities:
        g_key = f"{float(g):.3f}g"
        g_items = [
            res for res in trials_map.values() if abs(float(res.get("gravity_g", 1.0)) - float(g)) < 1e-6
        ]
        by_gravity[g_key] = {
            "passed": sum(1 for r in g_items if bool(r.get("passed", False))),
            "total": len(g_items),
        }
    return {
        "schema": HELDOUT_EVAL_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "task": "bipedal_step_multigravity",
        "seed": int(seed),
        "gravities": [float(g) for g in gravities],
        "passed_count": int(passed_count),
        "total_trials": int(total),
        "pass_rate": round(float(passed_count) / float(max(1, total)), 4),
        "by_gravity": by_gravity,
        "trials": trials_map,
    }


def evaluate_heldout(
    policy: dict[str, Any],
    task: str,
    *,
    seed: int = HELDOUT_SEED_DEFAULT,
    num_trials: int = HELDOUT_TRIALS_DEFAULT,
    gravity_g: float = 1.0,
    covering: str | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Run unseen held-out perturbation trials on float64 CPU MuJoCo 4.1.0."""
    specs = heldout_specs(
        task,
        seed=seed,
        num_trials=num_trials,
        gravity_g=gravity_g,
        covering=covering,
    )
    payloads = [{"policy": policy, "spec": sp} for sp in specs]
    if int(workers) > 1 and len(payloads) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(payloads)), mp_context=ctx
        ) as ex:
            results = list(ex.map(_eval_single_heldout_worker, payloads))
    else:
        results = [_eval_single_heldout_worker(p) for p in payloads]

    trials_map = {name: res for name, res in results}
    passed_count = sum(1 for res in trials_map.values() if bool(res.get("passed", False)))
    total = len(trials_map)
    return {
        "schema": HELDOUT_EVAL_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "task": str(task),
        "gravity_g": round(float(gravity_g), 4),
        "covering": (
            str(covering)
            if covering is not None
            else default_assembly_covering_for_gravity(gravity_g)
            if task in ("modular_plastic_assembly", "sapling_planting")
            else "elastomer_rubber"
        ),
        "seed": int(seed),
        "passed_count": int(passed_count),
        "total_trials": int(total),
        "pass_rate": round(float(passed_count) / float(max(1, total)), 4),
        "trials": trials_map,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unseen held-out perturbation trials on a zero-QP policy (float64 CPU)."
    )
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--task", choices=SUPPORTED_HELDOUT_TASKS, required=True)
    parser.add_argument("--seed", type=int, default=HELDOUT_SEED_DEFAULT)
    parser.add_argument("--num-trials", "--trials", dest="num_trials", type=int, default=HELDOUT_TRIALS_DEFAULT)
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--covering", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-pass", type=int, default=0)
    args = parser.parse_args(argv)

    pol = json.loads(args.policy.read_text(encoding="ascii"))
    rep = evaluate_heldout(
        pol,
        args.task,
        seed=int(args.seed),
        num_trials=int(args.num_trials),
        gravity_g=float(args.gravity_g),
        covering=args.covering,
        workers=int(args.workers),
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if int(rep["passed_count"]) >= int(args.min_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
