#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Gymnasium RL environments & neural policy helpers for Milestone 23 assembly & planting.

Preserves canonical ``OBS_DIM = 1515`` in ``rl/export_policy.py`` and
``rl/anthro_env.py`` untouched by appending a fixed 16-dimensional assembly/stewardship
observation slice (``ASSEMBLY_OBS_DIM = 1531``) for floating-base 416-muscle
``modular_plastic_assembly`` (Earth/Mars/Moon printable materials, zero wood) and
``sapling_planting`` (non-destructive nursery stewardship) tasks with
``SafetyHarnessRig`` active.

All environments and exported policies are strictly simulation-only
(``simulation_only: true``, ``physical_operation_authorized: false``,
``manufacturing_release: false``, ``protective_functions_qualified: false``,
``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.distill_qp_policy import extract_anthro_obs  # noqa: E402
from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    OBS_CLIP_DEFAULT,
    OBS_DIM,
    compile_policy_numpy,
    decode_f32_b64,
    encode_f32_b64,
    infer_compiled_policy_numpy,
    infer_policy_stdlib,
)
from tools.anthro import (  # noqa: E402
    env_covering_suite as ecs,
    modular_plastic_assembly_qp as mpa,
    safety_harness_rig as shr,
    sapling_planting_qp as spp,
    stand_balance_qp as sbq,
)

SUPPORTED_ASSEMBLY_TASKS: tuple[str, ...] = (
    "modular_plastic_assembly",
    "sapling_planting",
)
ASSEMBLY_EXTRA_DIM: int = 16
ASSEMBLY_OBS_DIM: int = OBS_DIM + ASSEMBLY_EXTRA_DIM
ASSEMBLY_POLICY_SCHEMA = "humanoid-robotics/anthro-assembly-policy/1"
ASSEMBLY_PARITY_FIXTURE_SCHEMA = "humanoid-robotics/anthro-assembly-policy-parity/1"
OBS_BOUND = 1e6

ASSEMBLY_EXTRA_LAYOUT: tuple[dict[str, Any], ...] = (
    {"name": "primary_obj_pos_m", "start": OBS_DIM + 0, "size": 3},
    {"name": "target_delta_xyz_m", "start": OBS_DIM + 3, "size": 3},
    {"name": "primary_upright_cos", "start": OBS_DIM + 6, "size": 1},
    {"name": "secondary_metric_vec", "start": OBS_DIM + 7, "size": 2},
    {"name": "gravity_g", "start": OBS_DIM + 9, "size": 1},
    {"name": "tether_length_m", "start": OBS_DIM + 10, "size": 1},
    {"name": "tether_tension_scaled", "start": OBS_DIM + 11, "size": 1},
    {"name": "court_shear_scaled", "start": OBS_DIM + 12, "size": 1},
    {"name": "task_progress_norm", "start": OBS_DIM + 13, "size": 1},
    {"name": "task_progress_sin", "start": OBS_DIM + 14, "size": 1},
    {"name": "task_progress_cos", "start": OBS_DIM + 15, "size": 1},
)


def extract_assembly_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    task: str,
    primary_bid: int,
    target_xyz: np.ndarray,
    monitor: shr.SafetyRigMonitor | None = None,
    secondary_metric: tuple[float, float] = (0.0, 0.0),
    gravity_g: float = 1.0,
    progress_norm: float = 0.0,
) -> np.ndarray:
    """Build exact 1531-dim float32 assembly/planting observation (1515 + 16)."""
    if task not in SUPPORTED_ASSEMBLY_TASKS:
        raise ValueError(f"Unsupported assembly task {task!r}")
    prog = float(np.clip(progress_norm, 0.0, 1.0))
    base_obs = extract_anthro_obs(model, data, phase=prog)

    if primary_bid >= 0:
        p_pos = data.body(primary_bid).xpos
        ox, oy, oz = float(p_pos[0]), float(p_pos[1]), float(p_pos[2])
        p_up = float(data.body(primary_bid).xmat.reshape(3, 3)[2, 2])
    else:
        ox, oy, oz, p_up = 0.0, 0.0, 0.0, 1.0

    dx = float(target_xyz[0]) - ox
    dy = float(target_xyz[1]) - oy
    dz = float(target_xyz[2]) - oz

    last_rig = monitor.last_step if monitor is not None else {}
    tether_len = float(last_rig.get("tether_length_m", 0.0) or 0.0)
    tether_ten = float(last_rig.get("tether_tension_n", 0.0) or 0.0) / 1000.0
    court_shear = float(last_rig.get("court_shear_n", 0.0) or 0.0) / 500.0

    ang = 2.0 * math.pi * prog
    extra = np.array(
        [
            ox,
            oy,
            oz,
            dx,
            dy,
            dz,
            p_up,
            float(secondary_metric[0]),
            float(secondary_metric[1]),
            float(gravity_g),
            tether_len,
            tether_ten,
            court_shear,
            prog,
            math.sin(ang),
            math.cos(ang),
        ],
        dtype=np.float32,
    )
    obs = np.concatenate((base_obs, extra), axis=0).astype(np.float32, copy=False)
    np.clip(obs, -OBS_BOUND, OBS_BOUND, out=obs)
    return obs


def build_assembly_policy_dict(
    *,
    task: str,
    layers: list[dict[str, Any]],
    obs_mean: list[float] | np.ndarray,
    obs_std: list[float] | np.ndarray,
    obs_clip: float = OBS_CLIP_DEFAULT,
    policy_quality: str = "distilled_qp_assembly_decoupled",
    training_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a self-contained pure-ASCII M23 assembly/planting policy JSON payload."""
    if task not in SUPPORTED_ASSEMBLY_TASKS:
        raise ValueError(f"Unsupported assembly task {task!r}")
    mean_arr = np.asarray(obs_mean, dtype=np.float32).reshape(-1)
    std_arr = np.asarray(obs_std, dtype=np.float32).reshape(-1)
    if mean_arr.shape != (ASSEMBLY_OBS_DIM,) or std_arr.shape != (ASSEMBLY_OBS_DIM,):
        raise ValueError(
            f"Expected obs_mean/obs_std length {ASSEMBLY_OBS_DIM}, got {mean_arr.shape}/{std_arr.shape}"
        )
    return {
        "schema": ASSEMBLY_POLICY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": False,
        "robot_id": "anthro-01",
        "task": str(task),
        "policy_quality": str(policy_quality),
        "obs_dim": ASSEMBLY_OBS_DIM,
        "base_obs_dim": OBS_DIM,
        "assembly_extra_dim": ASSEMBLY_EXTRA_DIM,
        "action_dim": ACTION_DIM,
        "action_range": [0.0, 1.0],
        "action_squash": "clip_0_1",
        "obs_mean": [float(v) for v in mean_arr.tolist()],
        "obs_std": [float(v) for v in std_arr.tolist()],
        "obs_clip": float(obs_clip),
        "assembly_extra_layout": [dict(entry) for entry in ASSEMBLY_EXTRA_LAYOUT],
        "layers": layers,
        "training_metadata": dict(training_metadata) if training_metadata else {},
    }


def verify_assembly_policy_parity(
    policy: dict[str, Any],
    *,
    num_samples: int = 4,
    seed: int = 23,
) -> dict[str, Any]:
    """Verify exact float32 stdlib-vs-NumPy inference parity for a 1531->416 M23 policy."""
    if int(policy.get("obs_dim", -1)) != ASSEMBLY_OBS_DIM:
        raise ValueError(f"Expected obs_dim={ASSEMBLY_OBS_DIM}, got {policy.get('obs_dim')!r}")
    if int(policy.get("action_dim", -1)) != ACTION_DIM:
        raise ValueError(f"Expected action_dim={ACTION_DIM}, got {policy.get('action_dim')!r}")
    for layer in policy.get("layers", ()):
        decode_f32_b64(layer["weight_f32_b64"], int(layer["in_dim"]) * int(layer["out_dim"]))
        decode_f32_b64(layer["bias_f32_b64"], int(layer["out_dim"]))

    compiled = compile_policy_numpy(policy)
    rng = np.random.default_rng(seed)
    max_abs_diff = 0.0
    samples: list[dict[str, Any]] = []
    for idx in range(int(num_samples)):
        obs = rng.normal(0.0, 0.5, size=(ASSEMBLY_OBS_DIM,)).astype(np.float32)
        act_np = infer_compiled_policy_numpy(compiled, obs)
        act_std = np.asarray(infer_policy_stdlib(policy, obs.tolist()), dtype=np.float32)
        diff = float(np.max(np.abs(act_np - act_std)))
        max_abs_diff = max(max_abs_diff, diff)
        samples.append(
            {
                "sample_index": idx,
                "obs_f32_b64": encode_f32_b64(obs.tolist()),
                "action_f32_b64": encode_f32_b64(act_np.tolist()),
                "max_abs_diff_stdlib_vs_numpy": diff,
            }
        )
    return {
        "schema": ASSEMBLY_PARITY_FIXTURE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "task": str(policy.get("task", "")),
        "obs_dim": ASSEMBLY_OBS_DIM,
        "action_dim": ACTION_DIM,
        "max_abs_diff_stdlib_vs_numpy": float(max_abs_diff),
        "passed": bool(max_abs_diff < 1e-5),
        "samples": samples,
    }


class AnthroAssemblyEnv(gym.Env):
    """Gymnasium environment for Milestone 23 printable modular assembly & sapling planting."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        task: str = "modular_plastic_assembly",
        gravity_g: float = 1.0,
        covering: str = "elastomer_rubber",
        frame_skip: int = 5,
        max_episode_steps: int | None = None,
        seed: int = 23,
        sapling_scene_layout: str = spp.DEFAULT_SAPLING_SCENE_LAYOUT,
    ) -> None:
        super().__init__()
        if task not in SUPPORTED_ASSEMBLY_TASKS:
            raise ValueError(
                f"Unsupported assembly task {task!r}; expected one of {SUPPORTED_ASSEMBLY_TASKS!r}"
            )
        if covering in ecs.DEFERRED_COVERINGS:
            raise ValueError(
                f"Covering {covering!r} is deferred ({ecs.DEFERRED_COVERINGS[covering]})"
            )
        self.task = str(task)
        self.gravity_g = float(gravity_g)
        self.covering = str(covering)
        self.frame_skip = int(frame_skip)
        self.sapling_scene_layout = spp.resolve_sapling_scene_layout(
            sapling_scene_layout
        ).name
        self._rng = np.random.default_rng(int(seed))

        if self.task == "modular_plastic_assembly":
            spec, _ = mpa.build_modular_assembly_scene_spec(
                gravity_g=self.gravity_g,
                covering=self.covering,
                include_pin_stage=False,
            )
            default_steps = 1100
        else:
            spec, _ = spp.build_sapling_planting_scene_spec(
                gravity_g=self.gravity_g,
                covering=self.covering,
                scene_layout=self.sapling_scene_layout,
            )
            default_steps = 1620

        self.max_episode_steps = (
            int(max_episode_steps) if max_episode_steps is not None else default_steps
        )
        self.model = spec.compile()
        ecs.apply_non_bio_covering_and_gravity(
            self.model, covering=self.covering, gravity_g=self.gravity_g
        )
        self.data = mujoco.MjData(self.model)
        self.rig_cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.30,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering=self.covering,
            gravity_g=self.gravity_g,
        )
        self.monitor = shr.SafetyRigMonitor(self.model, self.rig_cfg)
        self.pelvis_id = int(self.model.body("pelvis").id)
        if self.task == "modular_plastic_assembly":
            self.primary_bid = int(self.model.body(mpa.PANEL_BODY_NAME).id)
            self._target_sid = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, mpa.JIG_SLOT_SITE)
            )
        else:
            self.primary_bid = int(self.model.body(spp.SAPLING_BODY_NAME).id)
            self._target_sid = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, spp.PLANTER_CAVITY_SITE)
            )

        self.observation_space = spaces.Box(
            low=-OBS_BOUND, high=OBS_BOUND, shape=(ASSEMBLY_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )
        self._step_count = 0
        self._target_xyz = np.zeros(3, dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        prog = float(self._step_count) / float(max(1, self.max_episode_steps))
        pz = float(self.data.body(self.pelvis_id).xpos[2])
        tilt = sbq.compute_pelvis_tilt_deg(self.data, self.pelvis_id) / 45.0
        return extract_assembly_obs(
            self.model,
            self.data,
            task=self.task,
            primary_bid=self.primary_bid,
            target_xyz=self._target_xyz,
            monitor=self.monitor,
            secondary_metric=(pz, tilt),
            gravity_g=self.gravity_g,
            progress_norm=prog,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.act[:ACTION_DIM] = 0.05
        self.data.ctrl[:ACTION_DIM] = 0.05
        mujoco.mj_forward(self.model, self.data)
        self.monitor.reset()
        self._step_count = 0
        self._target_xyz = self.data.site_xpos[self._target_sid].copy()
        return self._get_obs(), {
            "task": self.task,
            "gravity_g": self.gravity_g,
            "covering": self.covering,
            "simulation_only": True,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), 0.0, 1.0)
        self.data.ctrl[:ACTION_DIM] = act
        nan_free = True
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self.monitor.sample_substep(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                nan_free = False
                break
        self._step_count += 1

        if not nan_free:
            return (
                np.zeros(ASSEMBLY_OBS_DIM, dtype=np.float32),
                -5.0,
                True,
                False,
                {"nan_free": False, "simulation_only": True},
            )

        p_pos = self.data.body(self.primary_bid).xpos
        dist_xy = math.hypot(
            float(p_pos[0] - self._target_xyz[0]),
            float(p_pos[1] - self._target_xyz[1]),
        )
        p_up = float(self.data.body(self.primary_bid).xmat.reshape(3, 3)[2, 2])
        pel_z = float(self.data.body(self.pelvis_id).xpos[2])
        tether_n = float(self.monitor.last_step.get("tether_tension_n", 0.0) or 0.0)
        reward = (
            0.30
            + 0.40 * max(0.0, p_up)
            - 1.20 * dist_xy
            - 0.002 * tether_n
            - 0.02 * float(np.mean(act * act))
        )
        terminated = bool(pel_z < 0.55)
        truncated = bool(self._step_count >= self.max_episode_steps)
        info = {
            "task": self.task,
            "pelvis_z_m": round(pel_z, 4),
            "target_xy_err_mm": round(dist_xy * 1000.0, 2),
            "primary_upright_cos": round(p_up, 4),
            "tether_tension_n": round(tether_n, 2),
            "simulation_only": True,
        }
        return self._get_obs(), float(reward), terminated, truncated, info
