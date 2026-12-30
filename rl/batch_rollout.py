# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Multi-threaded CPU batch policy evaluator and stateless rollout helper.

Uses ``mujoco.batch.Batch`` for parallel closed-loop evaluation of
``humanoid-robotics/anthro-policy/1`` JSON policies across ``MjData`` instances
and ``mujoco.rollout.rollout`` for open-loop stateless trajectory rollouts on
``robots/anthro-01/model/anthro01_physics.xml``.

All runs are strictly simulation-only (``simulation_only: true``).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
from mujoco import batch, rollout
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    CONTACT_THRESHOLD_N,
    DEFAULT_PHYSICS_XML_PATH,
    OBS_DIM,
    OBS_STD_FLOOR,
    validate_policy_dict,
)
from rl.reference_gait import (  # noqa: E402
    DEFAULT_RIG_MANIFEST_PATH,
    apply_equality_couplings,
    build_standing_qpos,
    load_rig_manifest,
)

SUPPORTED_TASKS: tuple[str, ...] = ("stand_balance", "track_reference_gait")
OBS_BOUND = 1e6
COLLAPSE_PELVIS_Z = 0.45
ANTHRO_NQ = 129
ANTHRO_NV = 128
ANTHRO_NBODY = 104


def _build_model(
    xml_path: Path,
    rig_manifest: dict[str, Any],
    *,
    pelvis_weld_stand: bool = False,
    gravity_g: float = 1.0,
    covering: str = "none",
) -> mujoco.MjModel:
    """Compile canonical physics XML with optional standing pelvis weld and covering/gravity."""
    if not pelvis_weld_stand:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    else:
        spec = mujoco.MjSpec.from_file(str(xml_path))
        base_model = spec.compile()
        base_data = mujoco.MjData(base_model)
        base_data.qpos[:ANTHRO_NQ] = np.asarray(
            build_standing_qpos(rig_manifest), dtype=np.float64
        )
        mujoco.mj_fwdPosition(base_model, base_data)
        pelvis_pos = base_data.body("pelvis").xpos.copy()
        pelvis_quat = base_data.body("pelvis").xquat.copy()

        eq = spec.add_equality()
        eq.name = "pelvis_weld_stand"
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1 = "world"
        eq.name2 = "pelvis"
        eq.data[0:3] = [0.0, 0.0, 0.0]
        eq.data[3:6] = pelvis_pos.tolist()
        eq.data[6:10] = pelvis_quat.tolist()
        eq.data[10] = 1.0
        eq.solref = [0.005, 1.0]
        eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        model = spec.compile()

    if str(covering) != "none" or abs(float(gravity_g) - 1.0) > 1e-12:
        from tools.anthro.env_covering_suite import (
            apply_non_bio_covering_and_gravity,
        )

        apply_non_bio_covering_and_gravity(
            model,
            covering=str(covering),
            gravity_g=float(gravity_g),
        )
    return model


def _compile_numpy_policy(policy_dict: dict[str, Any]) -> dict[str, Any]:
    """Pre-decode policy normalization stats and float32 MLP weights once."""
    obs_mean = np.asarray(policy_dict["obs_mean"], dtype=np.float32).reshape(1, -1)
    obs_std = np.maximum(
        np.asarray(policy_dict["obs_std"], dtype=np.float32).reshape(1, -1),
        np.float32(OBS_STD_FLOOR),
    )
    obs_clip = np.float32(policy_dict["obs_clip"])

    compiled_layers: list[tuple[np.ndarray, np.ndarray, str]] = []
    for layer in policy_dict["layers"]:
        in_dim = int(layer["in_dim"])
        out_dim = int(layer["out_dim"])
        activation = str(layer["activation"])
        w_raw = base64.b64decode(layer["weight_f32_b64"].encode("ascii"), validate=True)
        b_raw = base64.b64decode(layer["bias_f32_b64"].encode("ascii"), validate=True)
        weight_t = (
            np.frombuffer(w_raw, dtype="<f4")
            .reshape(out_dim, in_dim)
            .T.copy()
        )
        bias = np.frombuffer(b_raw, dtype="<f4").reshape(1, out_dim).copy()
        compiled_layers.append((weight_t, bias, activation))

    return {
        "obs_dim": int(policy_dict["obs_dim"]),
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "obs_clip": obs_clip,
        "layers": compiled_layers,
        "action_squash": str(policy_dict["action_squash"]),
    }


def _infer_policy_batch_numpy(
    compiled_policy: dict[str, Any], obs_batch: np.ndarray
) -> np.ndarray:
    """Batched float32 MLP inference over ``(n_envs, obs_dim)`` observations."""
    obs_dim = compiled_policy["obs_dim"]
    x = np.asarray(obs_batch, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != obs_dim:
        raise ValueError(f"Expected obs_batch shape (N, {obs_dim}), got {x.shape}")

    obs_clip = compiled_policy["obs_clip"]
    x = np.clip(
        (x - compiled_policy["obs_mean"]) / compiled_policy["obs_std"],
        -obs_clip,
        obs_clip,
    )

    for weight_t, bias, activation in compiled_policy["layers"]:
        x = x @ weight_t + bias
        if activation == "tanh":
            x = np.tanh(x)
        elif activation == "relu":
            x = np.maximum(x, np.float32(0.0))
        elif activation != "linear":
            raise ValueError(f"Unsupported activation {activation!r}")

    squash = compiled_policy["action_squash"]
    if squash == "clip_0_1":
        return np.clip(x, np.float32(0.0), np.float32(1.0)).astype(
            np.float32, copy=False
        )
    raise ValueError(f"Unsupported action_squash {squash!r}")


def _safe_rel_path(path: Path | str) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _initial_qpos_batch(
    rig_manifest: dict[str, Any],
    n_envs: int,
    rng: np.random.Generator,
    reset_noise_scale: float,
) -> np.ndarray:
    standing = np.asarray(build_standing_qpos(rig_manifest), dtype=np.float64)
    if reset_noise_scale <= 0.0:
        return np.repeat(standing[None, :], n_envs, axis=0)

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

    qpos_batch = np.empty((n_envs, standing.shape[0]), dtype=np.float64)
    for env_idx in range(n_envs):
        qpos = standing.copy()
        for adr in indep_adrs:
            qpos[adr] += float(rng.normal(0.0, reset_noise_scale))
        qpos_batch[env_idx] = np.asarray(
            apply_equality_couplings(rig_manifest, qpos.tolist(), clamp_limits=True),
            dtype=np.float64,
        )
    return qpos_batch


def _build_batch_observations(
    *,
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    act_len: np.ndarray,
    act_vel: np.ndarray,
    act: np.ndarray,
    xpos: np.ndarray,
    cvel: np.ndarray,
    xipos: np.ndarray,
    subtree_com: np.ndarray,
    sensordata: np.ndarray,
    phases: np.ndarray,
    full_body_id: int,
    body_ids: tuple[int, int, int, int],
    sensor_adrs: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_envs = qpos.shape[0]
    calcn_r_id, calcn_l_id, toes_r_id, toes_l_id = body_ids
    r_foot_adr, r_toes_adr, l_foot_adr, l_toes_adr = sensor_adrs

    # Exact mass-weighted subtree linear velocity matching mj_subtreeVel (Anthro-01 bodies 1..103).
    n_anthro_bodies = min(ANTHRO_NBODY, int(model.nbody))
    masses = model.body_mass[1:n_anthro_bodies, None]
    cvel_ang = cvel[:, 1:n_anthro_bodies, :3]
    cvel_lin = cvel[:, 1:n_anthro_bodies, 3:]
    rel_pos = (
        xipos[:, 1:n_anthro_bodies, :]
        - subtree_com[:, full_body_id : full_body_id + 1, :]
    )
    body_linvel = cvel_lin + np.cross(cvel_ang, rel_pos)
    com_vel = np.sum(masses[None, :, :] * body_linvel, axis=1) / float(
        model.body_subtreemass[full_body_id]
    )

    com_z = subtree_com[:, full_body_id, 2]
    com_feats = np.column_stack((com_z, com_vel))

    r_touch = sensordata[:, r_foot_adr] + sensordata[:, r_toes_adr]
    l_touch = sensordata[:, l_foot_adr] + sensordata[:, l_toes_adr]
    r_contact = (r_touch > CONTACT_THRESHOLD_N).astype(np.float64)
    l_contact = (l_touch > CONTACT_THRESHOLD_N).astype(np.float64)

    feet_feats = np.column_stack(
        (
            xpos[:, calcn_r_id, 2],
            xpos[:, calcn_l_id, 2],
            xpos[:, toes_r_id, 2],
            xpos[:, toes_l_id, 2],
            r_contact,
            l_contact,
        )
    )

    angles = 2.0 * math.pi * phases
    phase_feats = np.column_stack((np.sin(angles), np.cos(angles)))

    obs = np.concatenate(
        (
            qpos[:, 2:ANTHRO_NQ],
            qvel[:, :ANTHRO_NV],
            act_len[:, :ACTION_DIM],
            act_vel[:, :ACTION_DIM],
            act[:, :ACTION_DIM],
            com_feats,
            feet_feats,
            phase_feats,
        ),
        axis=1,
    )
    if obs.shape != (n_envs, OBS_DIM):
        raise ValueError(f"Expected obs shape ({n_envs}, {OBS_DIM}), got {obs.shape}")

    obs = np.nan_to_num(obs, nan=0.0, posinf=OBS_BOUND, neginf=-OBS_BOUND)
    obs = np.clip(obs, -OBS_BOUND, OBS_BOUND).astype(np.float32, copy=False)
    return obs, com_z, r_contact, l_contact


def evaluate_policy_batch(
    policy_path: Path | str,
    *,
    task: str = "stand_balance",
    n_envs: int = 4,
    steps: int = 100,
    nthread: int = 2,
    seed: int = 42,
    frame_skip: int = 5,
    reset_noise_scale: float = 0.005,
    gait_period_s: float = 1.2,
    pelvis_weld_stand: bool = False,
    gravity_g: float = 1.0,
    covering: str = "none",
    terminate_on_collapse: bool = False,
    collapse_pelvis_z: float = COLLAPSE_PELVIS_Z,
    physics_xml_path: Path | str | None = None,
    rig_manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a JSON policy across parallel CPU MuJoCo environments via ``Batch``."""
    if task not in SUPPORTED_TASKS:
        valid = ", ".join(SUPPORTED_TASKS)
        raise ValueError(f"Unsupported task {task!r}; expected one of: {valid}")
    if n_envs < 1:
        raise ValueError("n_envs must be >= 1")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if nthread < 0:
        raise ValueError("nthread must be >= 0")
    if frame_skip < 1:
        raise ValueError("frame_skip must be >= 1")
    if gait_period_s <= 0.0:
        raise ValueError("gait_period_s must be positive")
    if not math.isfinite(collapse_pelvis_z):
        raise ValueError("collapse_pelvis_z must be finite")

    policy_file = Path(policy_path)
    policy_dict = json.loads(policy_file.read_text(encoding="utf-8"))
    validate_policy_dict(policy_dict)
    compiled_policy = _compile_numpy_policy(policy_dict)

    xml_path = (
        Path(physics_xml_path)
        if physics_xml_path is not None
        else DEFAULT_PHYSICS_XML_PATH
    )
    rig_path = (
        Path(rig_manifest_path)
        if rig_manifest_path is not None
        else DEFAULT_RIG_MANIFEST_PATH
    )

    rig_manifest = load_rig_manifest(rig_path)
    model = _build_model(
        xml_path,
        rig_manifest,
        pelvis_weld_stand=bool(pelvis_weld_stand),
        gravity_g=float(gravity_g),
        covering=str(covering),
    )
    if model.nq < ANTHRO_NQ or model.nv < ANTHRO_NV or model.nu < ACTION_DIM:
        raise ValueError(
            f"Unexpected Anthro-01 dimensions: nq={model.nq}, nv={model.nv}, nu={model.nu}"
        )

    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    body_ids = (
        int(model.body("calcn_r").id),
        int(model.body("calcn_l").id),
        int(model.body("toes_r").id),
        int(model.body("toes_l").id),
    )
    sensor_adrs = (
        int(model.sensor("r_foot").adr[0]),
        int(model.sensor("r_toes").adr[0]),
        int(model.sensor("l_foot").adr[0]),
        int(model.sensor("l_toes").adr[0]),
    )

    sim_batch = batch.Batch(model, nsim=n_envs, nthread=nthread)

    # Bind state and derived views before forward()/step() so Batch refreshes them.
    qpos = sim_batch.bind("qpos")
    qvel = sim_batch.bind("qvel")
    act = sim_batch.bind("act")
    ctrl = sim_batch.bind("ctrl")
    act_len = sim_batch.bind("actuator_length")
    act_vel = sim_batch.bind("actuator_velocity")
    xpos = sim_batch.bind("xpos")
    cvel = sim_batch.bind("cvel")
    xipos = sim_batch.bind("xipos")
    subtree_com = sim_batch.bind("subtree_com")
    sensordata = sim_batch.bind("sensordata")

    rng = np.random.default_rng(seed)
    qpos[:, :ANTHRO_NQ] = _initial_qpos_batch(
        rig_manifest, n_envs, rng, reset_noise_scale
    )
    if reset_noise_scale > 0.0:
        qvel[:, :ANTHRO_NV] = rng.normal(
            0.0, reset_noise_scale, size=(n_envs, ANTHRO_NV)
        )
    else:
        qvel[:, :ANTHRO_NV] = 0.0
    act[:, :ACTION_DIM] = 0.05
    ctrl[:, :ACTION_DIM] = 0.05

    if task == "track_reference_gait":
        phase_offsets = rng.uniform(0.0, 1.0, size=n_envs)
    else:
        phase_offsets = np.zeros(n_envs, dtype=np.float64)

    sim_batch.forward(stage=mujoco.mjtStage.mjSTAGE_ACC)

    dt_ctrl = float(model.opt.timestep) * frame_skip
    active = np.ones(n_envs, dtype=bool)
    collapsed = np.zeros(n_envs, dtype=bool)
    episode_lengths = np.zeros(n_envs, dtype=np.int64)
    com_z_sum = 0.0
    min_com_z = float("inf")
    r_contact_hits = 0.0
    l_contact_hits = 0.0
    total_env_steps = 0
    all_finite = True

    t0 = time.perf_counter()
    for step_idx in range(steps):
        if not bool(np.any(active)):
            break

        if task == "stand_balance":
            phases = phase_offsets
        else:
            phases = (phase_offsets + (step_idx * dt_ctrl) / gait_period_s) % 1.0

        obs_batch, _, _, _ = _build_batch_observations(
            model=model,
            qpos=qpos,
            qvel=qvel,
            act_len=act_len,
            act_vel=act_vel,
            act=act,
            xpos=xpos,
            cvel=cvel,
            xipos=xipos,
            subtree_com=subtree_com,
            sensordata=sensordata,
            phases=phases,
            full_body_id=full_body_id,
            body_ids=body_ids,
            sensor_adrs=sensor_adrs,
        )

        actions = _infer_policy_batch_numpy(compiled_policy, obs_batch)
        all_active = bool(np.all(active))
        if all_active:
            ctrl[:, :ACTION_DIM] = actions
            step_ids: np.ndarray | None = None
        else:
            ctrl[active, :ACTION_DIM] = actions[active]
            step_ids = np.flatnonzero(active).astype(np.int32)

        try:
            sim_batch.step(
                ids=step_ids,
                nstep=frame_skip,
                stage=mujoco.mjtStage.mjSTAGE_NONE,
            )
        except batch.SimulationError:
            all_finite = False
            break

        step_finite = bool(
            np.all(np.isfinite(qpos[active]))
            and np.all(np.isfinite(qvel[active]))
            and np.all(np.isfinite(act[active]))
            and np.all(np.isfinite(act_len[active]))
            and np.all(np.isfinite(act_vel[active]))
            and np.all(np.isfinite(subtree_com[active, full_body_id, :]))
        )
        if not step_finite:
            all_finite = False
            break

        com_z = subtree_com[active, full_body_id, 2]
        r_touch = sensordata[active, sensor_adrs[0]] + sensordata[active, sensor_adrs[1]]
        l_touch = sensordata[active, sensor_adrs[2]] + sensordata[active, sensor_adrs[3]]

        com_z_sum += float(np.sum(com_z))
        min_com_z = min(min_com_z, float(np.min(com_z)))
        r_contact_hits += float(np.sum(r_touch > CONTACT_THRESHOLD_N))
        l_contact_hits += float(np.sum(l_touch > CONTACT_THRESHOLD_N))
        active_count = int(np.sum(active))
        total_env_steps += active_count
        episode_lengths[active] += 1

        if terminate_on_collapse:
            newly_collapsed = active & (xpos[:, pelvis_id, 2] < float(collapse_pelvis_z))
            if bool(np.any(newly_collapsed)):
                collapsed |= newly_collapsed
                active &= ~newly_collapsed

    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    total_physics_steps = total_env_steps * frame_skip

    if total_env_steps == 0:
        mean_com_z = 0.0
        min_com_z = 0.0
        r_foot_duty_cycle = 0.0
        l_foot_duty_cycle = 0.0
    else:
        mean_com_z = com_z_sum / float(total_env_steps)
        r_foot_duty_cycle = r_contact_hits / float(total_env_steps)
        l_foot_duty_cycle = l_contact_hits / float(total_env_steps)

    return {
        "schema": "humanoid-robotics/anthro-batch-eval/1",
        "policy": _safe_rel_path(policy_file),
        "task": task,
        "quality": str(policy_dict["quality"]),
        "policy_task": str(policy_dict["task"]),
        "n_envs": int(n_envs),
        "steps": int(steps),
        "frame_skip": int(frame_skip),
        "nthread": int(nthread),
        "seed": int(seed),
        "pelvis_weld_stand": bool(pelvis_weld_stand),
        "gravity_g": float(gravity_g),
        "covering": str(covering),
        "terminate_on_collapse": bool(terminate_on_collapse),
        "collapsed_envs": int(np.sum(collapsed)),
        "episode_lengths": [int(v) for v in episode_lengths.tolist()],
        "mean_episode_length": float(np.mean(episode_lengths)),
        "completed_env_steps": int(total_env_steps),
        "mean_com_z": float(mean_com_z),
        "min_com_z": float(min_com_z),
        "r_foot_duty_cycle": float(r_foot_duty_cycle),
        "l_foot_duty_cycle": float(l_foot_duty_cycle),
        "elapsed_s": float(elapsed_s),
        "steps_per_sec": float(total_physics_steps / elapsed_s),
        "control_steps_per_sec": float(total_env_steps / elapsed_s),
        "all_finite": bool(all_finite),
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }


def run_stateless_rollout(
    *,
    n_envs: int = 2,
    steps: int = 20,
    ctrl_value: float = 0.05,
    seed: int = 42,
    reset_noise_scale: float = 0.0,
    pelvis_weld_stand: bool = False,
    physics_xml_path: Path | str | None = None,
    rig_manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute open-loop stateless trajectory rollouts via ``mujoco.rollout.rollout``."""
    if n_envs < 1:
        raise ValueError("n_envs must be >= 1")
    if steps < 1:
        raise ValueError("steps must be >= 1")

    xml_path = (
        Path(physics_xml_path)
        if physics_xml_path is not None
        else DEFAULT_PHYSICS_XML_PATH
    )
    rig_path = (
        Path(rig_manifest_path)
        if rig_manifest_path is not None
        else DEFAULT_RIG_MANIFEST_PATH
    )

    rig_manifest = load_rig_manifest(rig_path)
    model = _build_model(
        xml_path,
        rig_manifest,
        pelvis_weld_stand=bool(pelvis_weld_stand),
    )
    data = mujoco.MjData(model)

    sig = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
    state_size = int(mujoco.mj_stateSize(model, sig))
    rng = np.random.default_rng(seed)
    qpos_batch = _initial_qpos_batch(rig_manifest, n_envs, rng, reset_noise_scale)

    initial_state = np.empty((n_envs, state_size), dtype=np.float64)
    for env_idx in range(n_envs):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = qpos_batch[env_idx]
        data.qvel[:] = (
            rng.normal(0.0, reset_noise_scale, size=model.nv)
            if reset_noise_scale > 0.0
            else 0.0
        )
        data.act[:] = float(ctrl_value)
        mujoco.mj_getState(model, data, initial_state[env_idx], sig)

    control = np.full((n_envs, steps, model.nu), float(ctrl_value), dtype=np.float64)

    t0 = time.perf_counter()
    state_out, sensor_out = rollout.rollout(model, data, initial_state, control)
    elapsed_s = max(time.perf_counter() - t0, 1e-9)

    r_foot_adr = int(model.sensor("r_foot").adr[0])
    r_toes_adr = int(model.sensor("r_toes").adr[0])
    l_foot_adr = int(model.sensor("l_foot").adr[0])
    l_toes_adr = int(model.sensor("l_toes").adr[0])

    # mjSTATE_FULLPHYSICS layout: [time (1), qpos (nq), qvel (nv), act (na)].
    root_z = state_out[:, :, 3]
    r_touch = sensor_out[:, :, r_foot_adr] + sensor_out[:, :, r_toes_adr]
    l_touch = sensor_out[:, :, l_foot_adr] + sensor_out[:, :, l_toes_adr]
    all_finite = bool(np.all(np.isfinite(state_out)) and np.all(np.isfinite(sensor_out)))

    return {
        "schema": "humanoid-robotics/anthro-stateless-rollout/1",
        "n_envs": int(n_envs),
        "steps": int(steps),
        "ctrl_value": float(ctrl_value),
        "pelvis_weld_stand": bool(pelvis_weld_stand),
        "state_shape": [int(dim) for dim in state_out.shape],
        "sensordata_shape": [int(dim) for dim in sensor_out.shape],
        "mean_root_z": float(np.mean(root_z)),
        "min_root_z": float(np.min(root_z)),
        "r_foot_duty_cycle": float(np.mean(r_touch > CONTACT_THRESHOLD_N)),
        "l_foot_duty_cycle": float(np.mean(l_touch > CONTACT_THRESHOLD_N)),
        "elapsed_s": float(elapsed_s),
        "steps_per_sec": float((n_envs * steps) / elapsed_s),
        "all_finite": all_finite,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an Anthro-01 JSON policy using multi-threaded MuJoCo CPU "
            "Batch simulation (and optional stateless mujoco.rollout check)."
        )
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=REPO_ROOT / "robots" / "anthro-01" / "policies" / "smoke_untrained.json",
        help="Path to humanoid-robotics/anthro-policy/1 JSON file.",
    )
    parser.add_argument(
        "--task",
        choices=SUPPORTED_TASKS,
        default="stand_balance",
        help="Evaluation task (default: stand_balance).",
    )
    parser.add_argument("--n-envs", type=int, default=4, help="Parallel environments.")
    parser.add_argument("--steps", type=int, default=100, help="Control steps per env.")
    parser.add_argument(
        "--nthread",
        type=int,
        default=2,
        help="Worker thread count for mujoco.batch.Batch (default: 2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=5,
        help="Physics substeps per control step (default: 5).",
    )
    parser.add_argument(
        "--pelvis-weld-stand",
        action="store_true",
        help="Weld pelvis to world at standing pose (matching AnthroEnv --pelvis-weld-stand).",
    )
    parser.add_argument(
        "--gravity-g",
        type=float,
        default=1.0,
        help="Planetary gravity multiplier relative to Earth 1.0 g (e.g. 0.378 Mars, 0.165 Moon).",
    )
    parser.add_argument(
        "--covering",
        type=str,
        default="none",
        help="Non-biological covering overlay (none, printed_polymer, printed_metal, elastomer_rubber).",
    )
    parser.add_argument(
        "--terminate-on-collapse",
        action="store_true",
        help=(
            "Stop accumulating metrics for environments whose pelvis_z drops "
            "below 0.45 m (matching AnthroEnv early termination)."
        ),
    )
    parser.add_argument(
        "--physics-xml",
        type=Path,
        default=DEFAULT_PHYSICS_XML_PATH,
        help="Path to anthro01_physics.xml.",
    )
    parser.add_argument(
        "--stateless-check",
        action="store_true",
        help="Also run open-loop mujoco.rollout.rollout smoke check.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure-ASCII JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = evaluate_policy_batch(
        args.policy,
        task=args.task,
        n_envs=args.n_envs,
        steps=args.steps,
        nthread=args.nthread,
        seed=args.seed,
        frame_skip=args.frame_skip,
        pelvis_weld_stand=args.pelvis_weld_stand,
        gravity_g=args.gravity_g,
        covering=args.covering,
        terminate_on_collapse=args.terminate_on_collapse,
        physics_xml_path=args.physics_xml,
    )
    if args.stateless_check:
        report["stateless_rollout"] = run_stateless_rollout(
            n_envs=args.n_envs,
            steps=min(args.steps, 20),
            seed=args.seed,
            pelvis_weld_stand=args.pelvis_weld_stand,
            physics_xml_path=args.physics_xml,
        )

    if args.json:
        print(
            json.dumps(
                report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False
            )
        )
    else:
        extra_parts: list[str] = []
        if report["pelvis_weld_stand"]:
            extra_parts.append("pelvis_weld=True")
        if report["terminate_on_collapse"]:
            extra_parts.append(
                f"collapsed={report['collapsed_envs']}/{report['n_envs']}, "
                f"mean_ep_len={report['mean_episode_length']:.1f}"
            )
        extra_str = (", " + ", ".join(extra_parts)) if extra_parts else ""
        print(
            f"Batch eval ({report['policy']}, quality={report['quality']}, "
            f"task={report['task']}, n_envs={report['n_envs']}, steps={report['steps']}, "
            f"nthread={report['nthread']}{extra_str}): "
            f"mean_com_z={report['mean_com_z']:.4f} m, min_com_z={report['min_com_z']:.4f} m, "
            f"r_duty={report['r_foot_duty_cycle']:.3f}, l_duty={report['l_foot_duty_cycle']:.3f}, "
            f"sps={report['steps_per_sec']:.1f} phys/s, all_finite={report['all_finite']}, "
            f"simulation_only={report['simulation_only']}"
        )
        if "stateless_rollout" in report:
            sr = report["stateless_rollout"]
            print(
                f"Stateless rollout: shape={sr['state_shape']}, "
                f"mean_root_z={sr['mean_root_z']:.4f} m, "
                f"sps={sr['steps_per_sec']:.1f} phys/s, all_finite={sr['all_finite']}"
            )
    return 0 if report["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
