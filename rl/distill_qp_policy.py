#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""F0-weighted clean beta-annealed DAgger distillation from Anthro-01 QP teachers.

Distills deterministic 416-muscle QP teachers into self-contained
``humanoid-robotics/anthro-policy/1`` JSON neural policies (1515 -> 416) with
exact observation layout parity against ``rl/anthro_env.py`` and
``rl/batch_rollout.py``.

Supports:
- ``--task stand_balance``: stateless Markovian floating-base balance teacher
  (``UnweldedStandBalanceController(..., markovian_mode=True)``) with optional
  360-degree torso push randomization and non-biological covering/gravity
  randomization.
- ``--task bipedal_step``: phase-conditioned floating-base bipedal stepping
  teacher (``UnweldedBipedalStepController``) mapped to ``obs[1513:1515]``
  (exported with ``task="track_reference_gait"`` for ``rl/batch_rollout.py``
  compatibility).
- ``--backend numpy`` (zero PyTorch dependency, fast CPU CI smoke runs) and
  ``--backend torch --device cuda|cpu`` (high-throughput GPU training on Colab
  or RTX 3080 workstations).

All runs are strictly simulation-only (``simulation_only: true``).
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
from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    CONTACT_THRESHOLD_N,
    DEFAULT_PHYSICS_XML_PATH,
    OBS_CLIP_DEFAULT,
    OBS_DIM,
    build_parity_fixture,
    build_policy_dict,
    compute_file_sha256,
    encode_f32_b64,
    infer_policy_numpy,
    infer_policy_stdlib,
    write_json_ascii,
)
from rl.reference_gait import (  # noqa: E402
    DEFAULT_RIG_MANIFEST_PATH,
    apply_equality_couplings,
    build_standing_qpos,
    load_rig_manifest,
)
from tools.anthro import (  # noqa: E402
    bipedal_step_qp as bsq,
    env_covering_suite as ecs,
    stand_balance_qp as sbq,
    workbench_reach_qp as wqp,
)

ANTHRO_NQ = 129
ANTHRO_NV = 128
OBS_BOUND = 1e6
SUPPORTED_DISTILL_TASKS: tuple[str, ...] = ("stand_balance", "bipedal_step")


def extract_anthro_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    phase: float = 0.0,
) -> np.ndarray:
    """Build exact 1515-dim float32 Anthro-01 observation matching ``rl/anthro_env.py``."""
    mujoco.mj_subtreeVel(model, data)
    full_body_id = int(model.body("Full Body").id)
    com_pos = data.body(full_body_id).subtree_com
    com_vel = data.subtree_linvel[full_body_id]

    r_foot_z = float(data.body("calcn_r").xpos[2])
    l_foot_z = float(data.body("calcn_l").xpos[2])
    r_toes_z = float(data.body("toes_r").xpos[2])
    l_toes_z = float(data.body("toes_l").xpos[2])

    r_touch = float(data.sensor("r_foot").data[0]) + float(
        data.sensor("r_toes").data[0]
    )
    l_touch = float(data.sensor("l_foot").data[0]) + float(
        data.sensor("l_toes").data[0]
    )
    r_contact = 1.0 if r_touch > CONTACT_THRESHOLD_N else 0.0
    l_contact = 1.0 if l_touch > CONTACT_THRESHOLD_N else 0.0

    angle = 2.0 * math.pi * float(phase)
    obs = np.concatenate(
        (
            data.qpos[2:ANTHRO_NQ],
            data.qvel[:ANTHRO_NV],
            data.actuator_length[:ACTION_DIM],
            data.actuator_velocity[:ACTION_DIM],
            data.act[:ACTION_DIM],
            np.array(
                [float(com_pos[2]), float(com_vel[0]), float(com_vel[1]), float(com_vel[2])],
                dtype=np.float64,
            ),
            np.array(
                [r_foot_z, l_foot_z, r_toes_z, l_toes_z, r_contact, l_contact],
                dtype=np.float64,
            ),
            np.array([math.sin(angle), math.cos(angle)], dtype=np.float64),
        )
    )
    obs = np.nan_to_num(obs, nan=0.0, posinf=OBS_BOUND, neginf=-OBS_BOUND)
    obs = np.clip(obs, -OBS_BOUND, OBS_BOUND)
    return obs.astype(np.float32, copy=False)


def compute_f0_loss_weights(
    model: mujoco.MjModel,
    *,
    use_f0_weighting: bool = True,
    min_weight: float = 0.15,
    max_weight: float = 10.0,
) -> np.ndarray:
    """Compute per-muscle loss weights proportional to isometric peak force F0."""
    if not use_f0_weighting:
        return np.ones(ACTION_DIM, dtype=np.float32)
    f0 = np.asarray(model.actuator_gainprm[:ACTION_DIM, 2], dtype=np.float64)
    mean_f0 = float(np.mean(f0)) if float(np.mean(f0)) > 1e-6 else 1.0
    weights = np.clip(f0 / mean_f0, float(min_weight), float(max_weight))
    weights = weights / float(np.mean(weights))
    return weights.astype(np.float32)


def _init_episode_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rig_manifest: dict[str, Any],
    standing_qpos: np.ndarray,
    indep_adrs: list[int],
    rng: np.random.Generator,
    reset_noise_scale: float,
) -> None:
    mujoco.mj_resetData(model, data)
    qpos = standing_qpos.copy()
    if reset_noise_scale > 0.0:
        for adr in indep_adrs:
            qpos[adr] += float(rng.normal(0.0, reset_noise_scale))
        qpos = np.asarray(
            apply_equality_couplings(rig_manifest, qpos.tolist(), clamp_limits=True),
            dtype=np.float64,
        )
    data.qpos[:ANTHRO_NQ] = qpos
    if reset_noise_scale > 0.0:
        data.qvel[:ANTHRO_NV] = rng.normal(0.0, reset_noise_scale, size=ANTHRO_NV)
    else:
        data.qvel[:ANTHRO_NV] = 0.0
    data.act[:ACTION_DIM] = 0.05
    data.ctrl[:ACTION_DIM] = 0.05
    mujoco.mj_forward(model, data)


def _build_env_model(
    physics_xml_path: Path,
    *,
    covering: str = "none",
    gravity_g: float = 1.0,
) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(physics_xml_path))
    if covering != "none" or abs(float(gravity_g) - 1.0) > 1e-12:
        ecs.apply_non_bio_covering_and_gravity(
            model,
            covering=covering,
            gravity_g=float(gravity_g),
        )
    return model


def _collect_single_episode(job: dict[str, Any]) -> dict[str, Any]:
    """Collect one clean in-envelope teacher/DAgger episode (worker-safe)."""
    task = str(job["task"])
    ep_seed = int(job["seed"])
    horizon_steps = int(job["horizon_steps"])
    frame_skip = int(job["frame_skip"])
    beta = float(job["beta"])
    reset_noise_scale = float(job["reset_noise_scale"])
    push_max_n = float(job["push_max_n"])
    push_prob = float(job["push_prob"])
    covering = str(job["covering"])
    gravity_g = float(job["gravity_g"])
    gait_period_s = float(job["gait_period_s"])
    max_tilt_deg = float(job["max_tilt_deg"])
    min_pelvis_z = float(job["min_pelvis_z"])
    physics_xml = Path(job["physics_xml"])
    policy_dict = job["policy_dict"]
    compiled_policy = (
        ra.compile_any_policy_numpy(policy_dict) if policy_dict is not None else None
    )
    ra.reset_any_policy_numpy(compiled_policy)

    rng = np.random.default_rng(ep_seed)
    rig_manifest = load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)
    standing_qpos = np.asarray(build_standing_qpos(rig_manifest), dtype=np.float64)
    driven_adrs = {
        int(eq["driven_qposadr"])
        for eq in rig_manifest["equality_couplings"]
        if eq.get("active", True)
    }
    indep_adrs = [
        int(j["qposadr"])
        for j in rig_manifest["joints"]
        if j["type"] != "free" and int(j["qposadr"]) not in driven_adrs
    ]

    model = _build_env_model(physics_xml, covering=covering, gravity_g=gravity_g)
    data = mujoco.MjData(model)
    d_ref = mujoco.MjData(model)
    d_ref.qpos[:ANTHRO_NQ] = standing_qpos
    d_ref.act[:ACTION_DIM] = 0.05
    mujoco.mj_forward(model, d_ref)

    topology = wqp.build_coupling_topology(rig_manifest)
    sole_mu = float(ecs.NON_BIO_COVERING_PROFILES[covering]["sole_friction"])
    ctrl_mu = min(0.70, max(0.08, 0.85 * sole_mu))

    if task == "stand_balance":
        teacher: Any = sbq.UnweldedStandBalanceController(
            model,
            topology,
            data_ref=d_ref,
            markovian_mode=True,
            gravity_scale_gains=(abs(gravity_g - 1.0) > 1e-6),
            friction_coeff=ctrl_mu,
        )
    elif task == "bipedal_step":
        # Earth (1.000 g): 120 shift + 50 swing = 170 steps/leg (exact M25 schedule).
        # Mars (0.378 g) / Moon (0.165 g): Froude-informed reduced-gravity cadence & stride
        # matching env_covering_suite so zero-oracle GRU observes clean planetary gaits.
        if gravity_g < 0.25:
            first_sh, trans_sh, sw_st, st_scale = 125, 135, 60, 0.60
        elif gravity_g < 0.50:
            first_sh, trans_sh, sw_st, st_scale = 120, 155, 50, 0.70
        else:
            first_sh, trans_sh, sw_st, st_scale = 120, 120, 50, 0.75
        step_per_leg = float(trans_sh + sw_st)
        n_steps_walk = max(4, min(8, int(math.ceil(horizon_steps / step_per_leg))))
        teacher = bsq.UnweldedBipedalStepController(
            model,
            topology,
            data_ref=d_ref,
            num_steps=n_steps_walk,
            stride_scale=st_scale,
            recover_steps=max(200, horizon_steps),
            heading_frame=True,
            preserve_stance_width=True,
            gravity_scale_gains=(abs(gravity_g - 1.0) > 1e-6),
            friction_coeff=ctrl_mu,
            init_steps=40,
            first_shift_steps=first_sh,
            transfer_shift_steps=trans_sh,
            swing_steps=sw_st,
        )
    else:
        raise ValueError(f"Unsupported distill task {task!r}")

    _init_episode_state(
        model, data, rig_manifest, standing_qpos, indep_adrs, rng, reset_noise_scale
    )
    if task == "stand_balance":
        teacher.reset(0.05, float(data.time))
    else:
        teacher.reset(0.05, data=data)

    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    dt_s = float(model.opt.timestep)
    dt_ctrl = dt_s * frame_skip

    # Optional random 360-degree horizontal torso push schedule.
    pushes: list[tuple[int, int, np.ndarray]] = []
    if push_max_n > 0.0 and rng.random() < push_prob:
        n_pushes = 1 if horizon_steps < 500 else 2
        for p_idx in range(n_pushes):
            lo = int(horizon_steps * (0.18 + 0.38 * p_idx))
            hi = max(lo + 5, int(horizon_steps * (0.35 + 0.38 * p_idx)))
            p_start = int(rng.integers(lo, min(hi, max(lo + 1, horizon_steps - 25))))
            p_dur = int(rng.integers(12, 20))  # 0.12 - 0.19 s
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(0.35 * push_max_n, push_max_n)) * float(gravity_g)
            fvec = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0], dtype=np.float64)
            pushes.append((p_start, p_start + p_dur, fvec))

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    survived = 0
    rescue_tilt_deg = float(job.get("rescue_tilt_deg", 0.0))
    rescue_steps = int(job.get("rescue_steps", 40))
    rescue_rem = 0
    rescue_triggers = 0
    for step_idx in range(horizon_steps):
        if task == "stand_balance":
            phase = 0.0
        else:
            phase = ((step_idx * dt_ctrl) / gait_period_s) % 1.0

        obs = extract_anthro_obs(model, data, phase=phase)
        if task == "stand_balance":
            u_teacher, _ = teacher.compute_ctrl(model, data)
        else:
            u_teacher, _ = teacher.step_at(model, data, step_idx, dt_ctrl)
        u_t = np.clip(np.asarray(u_teacher[:ACTION_DIM], dtype=np.float32), 0.0, 1.0)

        tilt_deg = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        pel_z = float(data.body(pelvis_id).xpos[2])
        in_envelope = bool(
            math.isfinite(tilt_deg)
            and math.isfinite(pel_z)
            and tilt_deg <= max_tilt_deg
            and pel_z >= min_pelvis_z
        )
        if in_envelope:
            obs_list.append(obs)
            act_list.append(u_t)

        if compiled_policy is not None and beta < 1.0:
            u_student = ra.step_any_policy_numpy(compiled_policy, obs)
            if (
                rescue_tilt_deg > 0.0
                and rescue_rem <= 0
                and (tilt_deg > rescue_tilt_deg or pel_z < 0.84)
            ):
                rescue_rem = max(1, rescue_steps)
                rescue_triggers += 1
            if rescue_rem > 0:
                u_exec = u_t
                rescue_rem -= 1
            else:
                u_exec = np.clip(beta * u_t + (1.0 - beta) * u_student, 0.0, 1.0)
        else:
            u_exec = u_t

        # Keep teacher smoothness buffer synchronized with executed control during blended DAgger.
        if compiled_policy is not None and beta < 1.0:
            bal_obj = getattr(teacher, "_balance", teacher)
            if hasattr(bal_obj, "_a_prev"):
                bal_obj._a_prev[:ACTION_DIM] = u_exec

        # Determine active external push for this control step.
        f_ext = np.zeros(3, dtype=np.float64)
        for p0, p1, fvec in pushes:
            if p0 <= step_idx < p1:
                f_ext += fvec

        data.ctrl[:ACTION_DIM] = u_exec
        aborted = False
        for _ in range(frame_skip):
            data.xfrc_applied[:] = 0.0
            if float(np.dot(f_ext, f_ext)) > 0.0:
                data.xfrc_applied[torso_id, :3] = f_ext
            mujoco.mj_step(model, data)
            if not wqp.pick_place_state_is_finite(data):
                aborted = True
                break
        data.xfrc_applied[:] = 0.0
        if aborted:
            break
        survived += 1
        if float(data.body(pelvis_id).xpos[2]) < 0.45:
            break

    if obs_list:
        obs_arr = np.stack(obs_list, axis=0).astype(np.float32)
        act_arr = np.stack(act_list, axis=0).astype(np.float32)
    else:
        obs_arr = np.zeros((0, OBS_DIM), dtype=np.float32)
        act_arr = np.zeros((0, ACTION_DIM), dtype=np.float32)

    return {
        "obs": obs_arr,
        "act": act_arr,
        "survived_steps": survived,
        "rescue_triggers": rescue_triggers,
    }


def _evaluate_student_closed_loop(
    policy_dict: dict[str, Any],
    *,
    task: str,
    physics_xml: Path,
    eval_episodes: int,
    eval_steps: int,
    frame_skip: int,
    seed: int,
    gait_period_s: float,
    push_force_n: float = 0.0,
    gravities: tuple[float, ...] = (1.0,),
    coverings: tuple[str, ...] = ("none",),
) -> dict[str, Any]:
    """Closed-loop float64 MuJoCo CPU evaluation of distilled neural policy."""
    compiled = ra.compile_any_policy_numpy(policy_dict)
    rig_manifest = load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)
    standing_qpos = np.asarray(build_standing_qpos(rig_manifest), dtype=np.float64)
    driven_adrs = {
        int(eq["driven_qposadr"])
        for eq in rig_manifest["equality_couplings"]
        if eq.get("active", True)
    }
    indep_adrs = [
        int(j["qposadr"])
        for j in rig_manifest["joints"]
        if j["type"] != "free" and int(j["qposadr"]) not in driven_adrs
    ]
    combos = [(float(g), str(c)) for g in gravities for c in coverings]
    model_cache: dict[tuple[float, str], tuple[Any, Any]] = {}
    base_model = mujoco.MjModel.from_xml_path(str(physics_xml))
    dt_ctrl = float(base_model.opt.timestep) * frame_skip

    lengths: list[int] = []
    collapsed_flags: list[bool] = []
    max_tilts: list[float] = []
    min_zs: list[float] = []
    fwd_progs: list[float] = []
    all_finite = True

    for ep in range(eval_episodes):
        g_ep, cov_ep = combos[ep % len(combos)]
        is_planetary = abs(g_ep - 1.0) > 1e-6
        key = (g_ep, cov_ep)
        if key not in model_cache:
            m_ep = mujoco.MjModel.from_xml_path(str(physics_xml))
            if cov_ep != "none" or is_planetary:
                ecs.apply_non_bio_covering_and_gravity(
                    m_ep, covering=cov_ep, gravity_g=g_ep
                )
            model_cache[key] = (m_ep, mujoco.MjData(m_ep))
        model, data = model_cache[key]
        pelvis_id = int(model.body("pelvis").id)
        torso_id = int(model.body("torso").id)
        rng = np.random.default_rng(seed + 10000 + ep)
        # Anchor ep=0 of multi-episode planetary canonical eval at exact zero noise
        # (matching MuJoCo Studio & showcase clip initial states) so tipping never hides.
        eval_noise = (
            0.0
            if (is_planetary and ep == 0 and eval_episodes >= 2 and push_force_n <= 0.0)
            else 0.005
        )
        _init_episode_state(
            model, data, rig_manifest, standing_qpos, indep_adrs, rng, eval_noise
        )
        ra.reset_any_policy_numpy(compiled)
        pel_y0 = float(data.body(pelvis_id).xpos[1])
        ep_len = 0
        ep_max_tilt = 0.0
        ep_min_z = math.inf
        push_start = int(eval_steps * 0.35)
        push_end = push_start + 15
        for step_idx in range(eval_steps):
            phase = (
                0.0
                if task == "stand_balance"
                else ((step_idx * dt_ctrl) / gait_period_s) % 1.0
            )
            obs = extract_anthro_obs(model, data, phase=phase)
            u = ra.step_any_policy_numpy(compiled, obs)
            data.ctrl[:ACTION_DIM] = u
            aborted = False
            for _ in range(frame_skip):
                data.xfrc_applied[:] = 0.0
                if push_force_n > 0.0 and push_start <= step_idx < push_end:
                    data.xfrc_applied[torso_id, 0] = push_force_n
                mujoco.mj_step(model, data)
                if not wqp.pick_place_state_is_finite(data):
                    all_finite = False
                    aborted = True
                    break
            data.xfrc_applied[:] = 0.0
            if aborted:
                break
            ep_len += 1
            pz = float(data.body(pelvis_id).xpos[2])
            tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
            ep_min_z = min(ep_min_z, pz)
            ep_max_tilt = max(ep_max_tilt, tilt)
            if pz < 0.45:
                break
        lengths.append(ep_len)
        ep_min_z_clean = ep_min_z if math.isfinite(ep_min_z) else 0.0
        # On reduced-gravity planets (t_fall ~ 1/sqrt(g)), a late tip can remain above
        # 0.45 m at t=7.2 s; require upright posture (min_z >= 0.80 m, tilt <= 25 deg).
        ep_col = bool(
            ep_len < eval_steps
            or (is_planetary and (ep_min_z_clean < 0.80 or ep_max_tilt > 25.0))
        )
        collapsed_flags.append(ep_col)
        max_tilts.append(ep_max_tilt)
        min_zs.append(ep_min_z_clean)
        fwd_progs.append(pel_y0 - float(data.body(pelvis_id).xpos[1]))

    mean_len = float(np.mean(lengths)) if lengths else 0.0
    return {
        "eval_episodes": int(eval_episodes),
        "eval_steps": int(eval_steps),
        "mean_survival_steps": round(mean_len, 2),
        "mean_survival_s": round(mean_len * dt_ctrl, 3),
        "min_survival_steps": int(min(lengths)) if lengths else 0,
        "collapsed_episodes": int(sum(1 for f in collapsed_flags if f)),
        "mean_max_tilt_deg": round(float(np.mean(max_tilts)), 3) if max_tilts else 0.0,
        "min_pelvis_z_m": round(float(min(min_zs)), 4) if min_zs else 0.0,
        "mean_forward_progress_m": round(float(np.mean(fwd_progs)), 4) if fwd_progs else 0.0,
        "all_finite": bool(all_finite),
    }


class _NumpyAdamMLP:
    """Lightweight pure-NumPy Tanh MLP + Adam trainer (zero PyTorch dependency)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        dims = [in_dim, *hidden_dims, out_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for idx in range(len(dims) - 1):
            d_in, d_out = dims[idx], dims[idx + 1]
            scale = math.sqrt(2.0 / float(d_in + d_out))
            w = rng.normal(0.0, scale, size=(d_out, d_in)).astype(np.float32)
            b = np.zeros(d_out, dtype=np.float32)
            if idx == len(dims) - 2:
                w *= 0.1
                b.fill(0.05)
            self.weights.append(w)
            self.biases.append(b)
        self.m_w = [np.zeros_like(w) for w in self.weights]
        self.v_w = [np.zeros_like(w) for w in self.weights]
        self.m_b = [np.zeros_like(b) for b in self.biases]
        self.v_b = [np.zeros_like(b) for b in self.biases]
        self.t = 0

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
    ) -> float:
        n = int(x_norm.shape[0])
        w_vec = f0_weights.reshape(1, -1).astype(np.float32)
        last_loss = 0.0
        for _ in range(epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_norm[idx]
                yb = y[idx]
                bs = float(xb.shape[0])

                # Forward pass.
                acts = [xb]
                h = xb
                for li in range(len(self.weights)):
                    z = h @ self.weights[li].T + self.biases[li]
                    if li < len(self.weights) - 1:
                        h = np.tanh(z)
                    else:
                        h = z
                    acts.append(h)

                diff = h - yb
                loss = float(np.mean(w_vec * (diff * diff)))
                ep_loss += loss
                n_batches += 1

                # Backward pass.
                grad = (2.0 / (bs * float(y.shape[1]))) * (w_vec * diff)
                self.t += 1
                bc1 = 1.0 - 0.9**self.t
                bc2 = 1.0 - 0.999**self.t
                for li in range(len(self.weights) - 1, -1, -1):
                    h_prev = acts[li]
                    gw = grad.T @ h_prev + weight_decay * self.weights[li]
                    gb = np.sum(grad, axis=0)
                    if li > 0:
                        dh = grad @ self.weights[li]
                        grad = dh * (1.0 - h_prev * h_prev)

                    self.m_w[li] = 0.9 * self.m_w[li] + 0.1 * gw
                    self.v_w[li] = 0.999 * self.v_w[li] + 0.001 * (gw * gw)
                    self.weights[li] -= lr * (self.m_w[li] / bc1) / (
                        np.sqrt(self.v_w[li] / bc2) + 1e-8
                    )
                    self.m_b[li] = 0.9 * self.m_b[li] + 0.1 * gb
                    self.v_b[li] = 0.999 * self.v_b[li] + 0.001 * (gb * gb)
                    self.biases[li] -= lr * (self.m_b[li] / bc1) / (
                        np.sqrt(self.v_b[li] / bc2) + 1e-8
                    )
            last_loss = ep_loss / max(1, n_batches)
        return float(last_loss)

    def to_policy_layers(self) -> list[dict[str, Any]]:
        layers: list[dict[str, Any]] = []
        for idx, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            is_last = idx == len(self.weights) - 1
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


class _TorchAdamMLP:
    """GPU/CPU PyTorch Tanh MLP + AdamW trainer for fast Colab/workstation DAgger."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        *,
        seed: int,
        device: str,
        lr: float,
        weight_decay: float,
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
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=lr, weight_decay=weight_decay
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
    ) -> float:
        del weight_decay
        torch = self._torch
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)
        x_t = torch.from_numpy(x_norm).to(self.device)
        y_t = torch.from_numpy(y).to(self.device)
        w_t = torch.from_numpy(f0_weights.reshape(1, -1)).to(self.device)
        n = int(x_t.shape[0])
        self.net.train()
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(n)).to(self.device)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                pred = self.net(x_t[idx])
                diff = pred - y_t[idx]
                loss = torch.mean(w_t * (diff * diff))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                self.optimizer.step()
                ep_loss += float(loss.detach().cpu().item())
                n_batches += 1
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


class _DecoupledTorchAdamMLP:
    """Isolated two-branch (290 Leg+Trunk / 126 Arm+Hand) PyTorch trainer for 1515->416 DAgger."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        *,
        seed: int = 42,
        device: str = "auto",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        del out_dim
        import torch

        torch.manual_seed(seed)
        if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
            self.device = torch.device("cuda")
            torch.cuda.manual_seed_all(seed)
        else:
            self.device = torch.device("cpu")
        self._torch = torch
        h0 = int(hidden_dims[0]) if len(hidden_dims) >= 1 else 160
        h1 = int(hidden_dims[1]) if len(hidden_dims) >= 2 else h0
        self.model = da.build_torch_decoupled_actor(
            in_dim, bal_hidden=(h0, h1), man_hidden=(h0, h1)
        ).to(self.device)
        self._weight_decay = float(weight_decay)
        self._opt_bal = torch.optim.AdamW(
            self.model.bal_net.parameters(), lr=float(lr), weight_decay=self._weight_decay
        )
        self._opt_man = torch.optim.AdamW(
            self.model.man_net.parameters(), lr=float(lr) * 1.15, weight_decay=self._weight_decay
        )

    def fit_epoch(
        self,
        obs_norm: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
        *,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        rng: np.random.Generator,
    ) -> float:
        del weight_decay
        torch = self._torch
        opt_bal = self._opt_bal
        opt_man = self._opt_man
        for pg in opt_bal.param_groups:
            pg["lr"] = float(lr)
        for pg in opt_man.param_groups:
            pg["lr"] = float(lr) * 1.15
        bal_idx = self.model.bal_idx_t
        man_idx = self.model.man_idx_t
        x_t = torch.from_numpy(obs_norm.astype(np.float32, copy=False)).to(self.device)
        y_t = torch.from_numpy(targets.astype(np.float32, copy=False)).to(self.device)
        y_bal = y_t.index_select(1, bal_idx)
        y_man = y_t.index_select(1, man_idx)
        w_all = torch.from_numpy(weights.astype(np.float32, copy=False)).to(self.device)
        w_bal = torch.clamp(w_all.index_select(0, bal_idx), 0.6, 2.5).reshape(1, -1)
        w_bal = w_bal / torch.mean(w_bal)
        w_man = torch.clamp(w_all.index_select(0, man_idx), 0.8, 1.8).reshape(1, -1)
        w_man = w_man / torch.mean(w_man)

        n = int(x_t.shape[0])
        perm = torch.from_numpy(rng.permutation(n)).to(self.device)
        self.model.train()
        tot = 0.0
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
            tot += 0.5 * (float(lb.detach().cpu().item()) + float(lm.detach().cpu().item()))
            nb += 1
        return tot / max(1, nb)

    def train_epochs(
        self,
        obs_norm: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
        *,
        epochs: int,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        rng: np.random.Generator,
    ) -> float:
        last_loss = 0.0
        for _ in range(int(epochs)):
            last_loss = self.fit_epoch(
                obs_norm,
                targets,
                weights,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                rng=rng,
            )
        return float(last_loss)

    def to_policy_layers(self) -> list[dict[str, Any]]:
        return self.model.to_policy_layers()


def run_dagger_distillation(
    *,
    task: str = "stand_balance",
    rounds: int = 3,
    episodes_per_round: int = 4,
    horizon_steps: int = 200,
    eval_episodes: int = 2,
    eval_steps: int = 200,
    net_arch: list[int] | None = None,
    arch: str = "mlp",
    gru_dim: int = 128,
    chunk_len: int = 128,
    transition_weight: float = 0.0,
    late_window_weight: float = 1.0,
    torque_loss_weight: float = 0.0,
    rescue_tilt_deg: float = 0.0,
    rescue_steps: int = 40,
    select_heldout: int = 0,
    epochs_per_round: int = 25,
    batch_size: int = 256,
    ep_batch_size: int = 16,
    learning_rate: float = 1e-3,
    lr_decay: float = 0.90,
    weight_decay: float = 1e-4,
    beta_start: float = 1.0,
    beta_decay: float = 0.5,
    beta_min: float = 0.0,
    use_f0_weighting: bool = True,
    reset_noise_scale: float = 0.006,
    push_max_n: float = 0.0,
    push_prob: float = 0.5,
    coverings: tuple[str, ...] = ("none",),
    gravities: tuple[float, ...] = (1.0,),
    gait_period_s: float = 3.4,
    max_tilt_deg: float = 16.0,
    min_pelvis_z: float = 0.78,
    max_buffer_samples: int = 250000,
    frame_skip: int = 5,
    seed: int = 42,
    backend: str = "numpy",
    device: str = "auto",
    workers: int = 1,
    quality_label: str | None = None,
    physics_xml_path: Path = DEFAULT_PHYSICS_XML_PATH,
    out_policy_path: Path | None = None,
    out_parity_fixture_path: Path | None = None,
    out_metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Run F0-weighted clean beta-annealed DAgger distillation and export policy JSON."""
    if task not in SUPPORTED_DISTILL_TASKS:
        raise ValueError(
            f"Unsupported task {task!r}; expected one of {SUPPORTED_DISTILL_TASKS!r}"
        )
    for cov in coverings:
        if cov in ecs.DEFERRED_COVERINGS:
            raise ValueError(
                f"Covering {cov!r} is deferred ({ecs.DEFERRED_COVERINGS[cov]})"
            )
        if cov not in ecs.NON_BIO_COVERING_PROFILES:
            raise ValueError(f"Unsupported covering {cov!r}")

    hidden_dims = list(net_arch) if net_arch is not None else [128, 128]
    export_task = "stand_balance" if task == "stand_balance" else "track_reference_gait"
    resolved_quality = (
        str(quality_label)
        if quality_label
        else (
            "distilled_qp_stand"
            if task == "stand_balance"
            else "distilled_qp_walk"
        )
    )

    base_model = mujoco.MjModel.from_xml_path(str(physics_xml_path))
    f0_weights = compute_f0_loss_weights(base_model, use_f0_weighting=use_f0_weighting)
    torque_ops = (
        pmu.build_muscle_torque_operator(base_model)
        if (arch == "decoupled_gru" and float(torque_loss_weight) > 0.0)
        else None
    )
    physics_sha256 = compute_file_sha256(physics_xml_path)

    rng = np.random.default_rng(seed)
    if arch == "decoupled_gru":
        if backend != "torch":
            raise ValueError("arch='decoupled_gru' requires --backend torch")
        trainer: Any = ra.DecoupledGRUSequenceTrainer(
            OBS_DIM,
            bal_dim=int(gru_dim),
            man_dim=int(gru_dim),
            seed=seed,
            device=device,
            weight_decay=weight_decay,
        )
        resolved_device = str(trainer.device)
    elif backend == "torch" and arch == "decoupled":
        trainer = _DecoupledTorchAdamMLP(
            OBS_DIM,
            hidden_dims,
            ACTION_DIM,
            seed=seed,
            device=device,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        resolved_device = str(trainer.device)
    elif backend == "torch":
        trainer = _TorchAdamMLP(
            OBS_DIM,
            hidden_dims,
            ACTION_DIM,
            seed=seed,
            device=device,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        resolved_device = str(trainer.device)
    elif backend == "numpy":
        trainer = _NumpyAdamMLP(OBS_DIM, hidden_dims, ACTION_DIM, seed=seed)
        resolved_device = "cpu"
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected numpy or torch")

    obs_buf: np.ndarray | None = None
    act_buf: np.ndarray | None = None
    ep_obs_buf: list[np.ndarray] = []
    ep_act_buf: list[np.ndarray] = []
    anchor_ep_count = 0
    obs_mean: np.ndarray | None = None
    obs_std: np.ndarray | None = None
    cur_policy: dict[str, Any] | None = None
    best_policy: dict[str, Any] | None = None
    best_eval_report: dict[str, Any] | None = None
    best_score: tuple[int, int, float, float] = (-1, -1, -1.0, -1e9)
    total_teacher_steps = 0
    round_logs: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for r_idx in range(int(rounds)):
        beta = (
            1.0
            if r_idx == 0
            else max(float(beta_min), float(beta_start) * (float(beta_decay) ** r_idx))
        )
        jobs: list[dict[str, Any]] = []
        for ep_i in range(int(episodes_per_round)):
            cov = coverings[(r_idx * int(episodes_per_round) + ep_i) % len(coverings)]
            grav = float(
                gravities[(r_idx * int(episodes_per_round) + ep_i) % len(gravities)]
            )
            # Anchor exact zero-noise Studio initial state on ep_i < 2 for planetary walks,
            # and keep 20% clean beta=1.0 teacher episodes every round to prevent late drift.
            is_planetary_g = abs(grav - 1.0) > 1e-6
            is_zero_anchor = is_planetary_g and ep_i < 2
            ep_beta = 1.0 if (is_planetary_g and r_idx > 0 and ep_i % 5 == 0) else float(beta)
            jobs.append(
                {
                    "task": task,
                    "seed": int(seed + r_idx * 1000 + ep_i),
                    "horizon_steps": int(horizon_steps),
                    "frame_skip": int(frame_skip),
                    "beta": float(ep_beta),
                    "reset_noise_scale": 0.0 if is_zero_anchor else float(reset_noise_scale),
                    "push_max_n": 0.0 if is_zero_anchor else float(push_max_n),
                    "push_prob": 0.0 if is_zero_anchor else float(push_prob),
                    "covering": cov,
                    "gravity_g": grav,
                    "gait_period_s": float(gait_period_s),
                    "max_tilt_deg": float(max_tilt_deg),
                    "min_pelvis_z": float(min_pelvis_z),
                    "rescue_tilt_deg": float(rescue_tilt_deg),
                    "rescue_steps": int(rescue_steps),
                    "physics_xml": str(physics_xml_path),
                    "policy_dict": cur_policy,
                }
            )

        t_col0 = time.perf_counter()
        if int(workers) > 1 and len(jobs) > 1:
            # Never fork after initializing a CUDA context (deadlocks on Linux).
            mp_method = (
                "spawn"
                if (backend == "torch" or not sys.platform.startswith("linux"))
                else "fork"
            )
            ctx = multiprocessing.get_context(mp_method)
            with ProcessPoolExecutor(
                max_workers=min(int(workers), len(jobs)), mp_context=ctx
            ) as ex:
                ep_results = list(ex.map(_collect_single_episode, jobs))
        else:
            ep_results = [_collect_single_episode(j) for j in jobs]
        collect_s = time.perf_counter() - t_col0

        new_obs = [r["obs"] for r in ep_results if r["obs"].shape[0] > 0]
        new_act = [r["act"] for r in ep_results if r["act"].shape[0] > 0]
        if not new_obs:
            raise RuntimeError(f"DAgger round {r_idx} collected zero in-envelope samples")
        ep_obs_buf.extend(new_obs)
        ep_act_buf.extend(new_act)
        if r_idx == 0:
            anchor_ep_count = len(new_obs)
        max_ep_buf = 400
        if len(ep_obs_buf) > max_ep_buf:
            keep_recent = max_ep_buf - anchor_ep_count
            ep_obs_buf = ep_obs_buf[:anchor_ep_count] + ep_obs_buf[-keep_recent:]
            ep_act_buf = ep_act_buf[:anchor_ep_count] + ep_act_buf[-keep_recent:]
        r_obs = np.concatenate(new_obs, axis=0)
        r_act = np.concatenate(new_act, axis=0)
        total_teacher_steps += int(r_obs.shape[0])

        std_floor = 1e-2 if arch == "decoupled_gru" else 1e-3
        if obs_buf is None or act_buf is None:
            obs_buf = r_obs
            act_buf = r_act
            obs_mean = np.mean(obs_buf, axis=0, dtype=np.float64).astype(np.float32)
            obs_std = np.maximum(
                np.sqrt(np.var(obs_buf, axis=0, dtype=np.float64) + 1e-8),
                std_floor,
            ).astype(np.float32)
        else:
            obs_buf = np.concatenate((obs_buf, r_obs), axis=0)
            act_buf = np.concatenate((act_buf, r_act), axis=0)
            if obs_buf.shape[0] > int(max_buffer_samples):
                obs_buf = obs_buf[-int(max_buffer_samples) :]
                act_buf = act_buf[-int(max_buffer_samples) :]

        assert obs_mean is not None and obs_std is not None
        x_norm = np.clip(
            (obs_buf - obs_mean[None, :]) / obs_std[None, :],
            -float(OBS_CLIP_DEFAULT),
            float(OBS_CLIP_DEFAULT),
        ).astype(np.float32)

        t_tr0 = time.perf_counter()
        lr_now = float(learning_rate) * (
            float(lr_decay) ** r_idx if arch == "decoupled_gru" else 0.85**r_idx
        )
        if isinstance(trainer, ra.DecoupledGRUSequenceTrainer):
            ep_x_norm = [
                np.clip(
                    (o_ep - obs_mean[None, :]) / obs_std[None, :],
                    -float(OBS_CLIP_DEFAULT),
                    float(OBS_CLIP_DEFAULT),
                ).astype(np.float32)
                for o_ep in ep_obs_buf
            ]
            ep_w_buf: list[np.ndarray] | None = None
            if float(late_window_weight) > 1.0:
                late_start = int(0.62 * int(horizon_steps))
                lw = float(late_window_weight)
                ep_w_buf = []
                for o_ep in ep_x_norm:
                    w_arr = np.ones((int(o_ep.shape[0]),), dtype=np.float32)
                    if late_start < w_arr.shape[0]:
                        w_arr[late_start:] = lw
                    ep_w_buf.append(w_arr)
            lb, lm = trainer.train_episodes(
                ep_x_norm,
                ep_act_buf,
                f0_weights,
                epochs=int(epochs_per_round),
                ep_batch_size=max(4, min(int(ep_batch_size), len(ep_x_norm))),
                chunk_len=int(chunk_len),
                lr=lr_now,
                transition_weight=float(transition_weight),
                ep_step_weights=ep_w_buf,
                torque_ops=torque_ops,
                torque_loss_weight=float(torque_loss_weight),
                rng=rng,
            )
            train_loss = 0.5 * (lb + lm)
            train_s = time.perf_counter() - t_tr0
            cur_policy = ra.build_recurrent_policy_dict(
                task=export_task,
                task_family="locomotion",
                obs_dim=OBS_DIM,
                branches=trainer.export_branches(),
                obs_mean=obs_mean.tolist(),
                obs_std=obs_std.tolist(),
                obs_clip=OBS_CLIP_DEFAULT,
                policy_quality=resolved_quality,
                physics_xml_path=physics_xml_path,
                training_metadata={
                    "arch": arch,
                    "round": int(r_idx),
                    "gru_dim": int(gru_dim),
                    "chunk_len": int(chunk_len),
                    "lr_decay": float(lr_decay),
                    "torque_loss_weight": float(torque_loss_weight),
                    "gravities": [float(g) for g in gravities],
                    "total_teacher_samples": int(total_teacher_steps),
                    "loss_bal": round(lb, 6),
                    "loss_man": round(lm, 6),
                },
            )
        else:
            train_loss = trainer.train_epochs(
                x_norm,
                act_buf,
                f0_weights,
                epochs=int(epochs_per_round),
                batch_size=int(batch_size),
                lr=lr_now,
                weight_decay=float(weight_decay),
                rng=rng,
            )
            train_s = time.perf_counter() - t_tr0

            cur_policy = build_policy_dict(
                layers=trainer.to_policy_layers(),
                obs_mean=obs_mean.tolist(),
                obs_std=obs_std.tolist(),
                task=export_task,
                quality=resolved_quality,
                training_steps=total_teacher_steps,
                seed=seed,
                physics_xml_sha256=physics_sha256,
                obs_clip=OBS_CLIP_DEFAULT,
            )

        eval_rep = _evaluate_student_closed_loop(
            cur_policy,
            task=task,
            physics_xml=physics_xml_path,
            eval_episodes=int(eval_episodes),
            eval_steps=int(eval_steps),
            frame_skip=int(frame_skip),
            seed=42 if int(select_heldout) > 0 else seed + r_idx * 17,
            gait_period_s=gait_period_s,
            push_force_n=0.0,
            gravities=gravities,
            coverings=coverings,
        )
        sel_passed = 0
        sel_total = 0
        if (
            int(select_heldout) > 0
            and task == "bipedal_step"
            and float(eval_rep["mean_survival_steps"]) >= 0.80 * float(eval_steps)
        ):
            from rl import heldout_eval as he

            if len(gravities) > 1 or abs(float(gravities[0]) - 1.0) > 1e-6:
                per_g = max(1, int(select_heldout) // len(gravities))
                sel_ev = he.evaluate_multigravity_bipedal_heldout(
                    cur_policy,
                    seed=int(seed) + 5000,
                    gravities=gravities,
                    trials_per_gravity=per_g,
                    workers=min(int(workers), per_g * len(gravities)),
                )
            else:
                sel_ev = he.evaluate_heldout(
                    cur_policy,
                    "bipedal_step",
                    seed=int(seed) + 5000,
                    num_trials=int(select_heldout),
                    workers=min(int(workers), int(select_heldout)),
                )
            sel_passed = int(sel_ev["passed_count"])
            sel_total = int(sel_ev["total_trials"])
        score = (
            int(eval_rep["eval_episodes"]) - int(eval_rep["collapsed_episodes"]),
            sel_passed,
            float(eval_rep["mean_survival_steps"]),
            -float(eval_rep["mean_max_tilt_deg"]),
        )
        if score >= best_score:
            best_score = score
            best_policy = cur_policy
            best_eval_report = eval_rep
            if out_policy_path is not None:
                out_policy_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_ascii(out_policy_path, best_policy)

        r_log: dict[str, Any] = {
            "round": int(r_idx),
            "beta": round(float(beta), 4),
            "new_samples": int(r_obs.shape[0]),
            "buffer_samples": int(obs_buf.shape[0]),
            "train_f0_mse": round(float(train_loss), 6),
            "collect_s": round(float(collect_s), 2),
            "train_s": round(float(train_s), 2),
            "eval": eval_rep,
        }
        if sel_total > 0:
            r_log["sel_heldout_passed"] = sel_passed
            r_log["sel_heldout_total"] = sel_total
        round_logs.append(r_log)
        sel_str = f" sel={sel_passed}/{sel_total}" if sel_total > 0 else ""
        print(
            f"[DAgger r={r_idx}/{int(rounds)-1}] beta={beta:.2f} "
            f"samples={obs_buf.shape[0]} f0_mse={train_loss:.5f} "
            f"eval_surv={eval_rep['mean_survival_s']:.2f}s "
            f"col={eval_rep['collapsed_episodes']}/{eval_rep['eval_episodes']}{sel_str} "
            f"tilt={eval_rep['mean_max_tilt_deg']:.2f}deg "
            f"fwd={eval_rep['mean_forward_progress_m']:+.3f}m "
            f"(col={collect_s:.1f}s, tr={train_s:.1f}s)",
            flush=True,
        )
        if (
            int(select_heldout) > 0
            and int(eval_rep["collapsed_episodes"]) == 0
            and sel_total > 0
            and sel_passed >= sel_total
            and r_idx >= 5
        ):
            break

    assert best_policy is not None
    max_parity_err = 0.0
    if out_policy_path is not None:
        write_json_ascii(out_policy_path, best_policy)
        if out_parity_fixture_path is not None:
            if ra.is_recurrent_policy(best_policy):
                fixture = ra.verify_recurrent_policy_parity(best_policy, seq_steps=16, seed=seed)
                max_parity_err = float(fixture["max_abs_diff_stdlib_vs_numpy"])
                if not fixture["passed"]:
                    raise RuntimeError(
                        f"Recurrent policy stdlib vs numpy error too large: {max_parity_err:.3e}"
                    )
                write_json_ascii(out_parity_fixture_path, fixture)
            else:
                fixture = build_parity_fixture(
                    best_policy,
                    policy_file=out_policy_path.name,
                    seed=seed,
                )
                for case in fixture["cases"]:
                    s_out = np.asarray(
                        infer_policy_stdlib(best_policy, case["obs"]), dtype=np.float64
                    )
                    n_out = infer_policy_numpy(best_policy, case["obs"]).astype(np.float64)
                    max_parity_err = max(max_parity_err, float(np.max(np.abs(s_out - n_out))))
                if max_parity_err > 1e-5:
                    raise RuntimeError(
                        f"Distilled policy stdlib vs numpy error too large: {max_parity_err:.3e}"
                    )
                write_json_ascii(out_parity_fixture_path, fixture)

    report = {
        "schema": "humanoid-robotics/anthro-dagger-distill/1",
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "task": task,
        "exported_task": export_task,
        "quality": resolved_quality,
        "backend": backend,
        "device": resolved_device,
        "net_arch": hidden_dims,
        "use_f0_weighting": bool(use_f0_weighting),
        "total_teacher_samples": int(total_teacher_steps),
        "elapsed_s": round(float(time.perf_counter() - t_start), 2),
        "max_stdlib_vs_numpy_err": float(max_parity_err),
        "best_eval": (
            best_eval_report
            if best_eval_report is not None
            else max(
                round_logs,
                key=lambda r: (
                    r["eval"]["mean_survival_steps"],
                    -r["eval"]["mean_max_tilt_deg"],
                ),
            )["eval"]
        ),
        "rounds": round_logs,
        "policy": best_policy if out_policy_path is None else out_policy_path.name,
    }
    if out_metrics_path is not None:
        metrics_to_write = dict(report)
        if isinstance(metrics_to_write.get("policy"), dict):
            metrics_to_write["policy"] = "<in-memory>"
        write_json_ascii(out_metrics_path, metrics_to_write)
    return report


def _parse_net_arch(spec: str) -> list[int]:
    widths = [int(p.strip()) for p in spec.split(",") if p.strip()]
    if not widths or any(w <= 0 for w in widths):
        raise argparse.ArgumentTypeError("--net-arch must be positive comma-separated integers")
    return widths


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SUPPORTED_DISTILL_TASKS, default="stand_balance")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--episodes-per-round", type=int, default=4)
    parser.add_argument("--horizon-steps", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--net-arch", type=_parse_net_arch, default=[128, 128])
    parser.add_argument("--arch", choices=("mlp", "decoupled", "decoupled_gru"), default="mlp")
    parser.add_argument("--gru-dim", type=int, default=128)
    parser.add_argument("--chunk-len", type=int, default=128)
    parser.add_argument("--transition-weight", type=float, default=0.0)
    parser.add_argument("--late-window-weight", type=float, default=1.0)
    parser.add_argument("--torque-loss-weight", type=float, default=0.0)
    parser.add_argument("--rescue-tilt-deg", type=float, default=0.0)
    parser.add_argument("--rescue-steps", type=int, default=40)
    parser.add_argument("--select-heldout", type=int, default=0)
    parser.add_argument("--epochs-per-round", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ep-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-decay", type=float, default=0.90)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--beta-start", type=float, default=1.0)
    parser.add_argument("--beta-decay", type=float, default=0.5)
    parser.add_argument("--beta-min", type=float, default=0.0)
    parser.add_argument("--no-f0-weighting", action="store_true")
    parser.add_argument("--reset-noise-scale", type=float, default=0.006)
    parser.add_argument("--push-max-n", type=float, default=0.0)
    parser.add_argument("--push-prob", type=float, default=0.5)
    parser.add_argument("--coverings", type=str, default="none")
    parser.add_argument("--gravities", type=str, default="1.0")
    parser.add_argument("--gait-period-s", type=float, default=3.4)
    parser.add_argument("--max-tilt-deg", type=float, default=16.0)
    parser.add_argument("--min-pelvis-z", type=float, default=0.78)
    parser.add_argument("--max-buffer-samples", type=int, default=250000)
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quality-label", type=str, default=None)
    parser.add_argument("--physics-xml", type=Path, default=DEFAULT_PHYSICS_XML_PATH)
    parser.add_argument("--out-policy", type=Path, required=True)
    parser.add_argument("--export-parity-fixture", type=Path, default=None)
    parser.add_argument("--out-metrics", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    coverings = tuple(c.strip() for c in args.coverings.split(",") if c.strip())
    gravities = tuple(float(g.strip()) for g in args.gravities.split(",") if g.strip())
    report = run_dagger_distillation(
        task=args.task,
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        horizon_steps=args.horizon_steps,
        eval_episodes=args.eval_episodes,
        eval_steps=args.eval_steps,
        net_arch=args.net_arch,
        arch=args.arch,
        gru_dim=args.gru_dim,
        chunk_len=args.chunk_len,
        transition_weight=args.transition_weight,
        late_window_weight=args.late_window_weight,
        torque_loss_weight=args.torque_loss_weight,
        rescue_tilt_deg=args.rescue_tilt_deg,
        rescue_steps=args.rescue_steps,
        select_heldout=args.select_heldout,
        epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size,
        ep_batch_size=args.ep_batch_size,
        learning_rate=args.learning_rate,
        lr_decay=args.lr_decay,
        weight_decay=args.weight_decay,
        beta_start=args.beta_start,
        beta_decay=args.beta_decay,
        beta_min=args.beta_min,
        use_f0_weighting=not args.no_f0_weighting,
        reset_noise_scale=args.reset_noise_scale,
        push_max_n=args.push_max_n,
        push_prob=args.push_prob,
        coverings=coverings,
        gravities=gravities,
        gait_period_s=args.gait_period_s,
        max_tilt_deg=args.max_tilt_deg,
        min_pelvis_z=args.min_pelvis_z,
        max_buffer_samples=args.max_buffer_samples,
        frame_skip=args.frame_skip,
        seed=args.seed,
        backend=args.backend,
        device=args.device,
        workers=args.workers,
        quality_label=args.quality_label,
        physics_xml_path=args.physics_xml,
        out_policy_path=args.out_policy,
        out_parity_fixture_path=args.export_parity_fixture,
        out_metrics_path=args.out_metrics,
    )
    print(
        json.dumps(
            {
                "schema": report["schema"],
                "task": report["task"],
                "quality": report["quality"],
                "total_teacher_samples": report["total_teacher_samples"],
                "best_eval": report["best_eval"],
                "elapsed_s": report["elapsed_s"],
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
