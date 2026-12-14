#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Gymnasium RL environments & neural policy helpers for Milestone 22 domestic tasks.

Preserves canonical ``OBS_DIM = 1515`` in ``rl/export_policy.py`` and
``rl/anthro_env.py`` untouched by appending a fixed 16-dimensional domestic-task
observation slice (``DOMESTIC_OBS_DIM = 1531``) for floating-base 416-muscle
``fruit_juicing``, ``pancake_cooking``, and ``laundry_handling`` tasks with
``SafetyHarnessRig`` active.

All environments and exported domestic policies are strictly simulation-only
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
    fruit_juicing_qp as fjq,
    laundry_handling_qp as lhq,
    pancake_cooking_qp as pcq,
    safety_harness_rig as shr,
    stand_balance_qp as sbq,
)

SUPPORTED_DOMESTIC_TASKS: tuple[str, ...] = (
    "fruit_juicing",
    "pancake_cooking",
    "laundry_handling",
)
DOMESTIC_EXTRA_DIM: int = 16
DOMESTIC_OBS_DIM: int = OBS_DIM + DOMESTIC_EXTRA_DIM
DOMESTIC_POLICY_SCHEMA = "humanoid-robotics/anthro-domestic-policy/1"
DOMESTIC_PARITY_FIXTURE_SCHEMA = "humanoid-robotics/anthro-domestic-policy-parity/1"
OBS_BOUND = 1e6

DOMESTIC_EXTRA_LAYOUT: tuple[dict[str, Any], ...] = (
    {"name": "primary_obj_pos_m", "start": OBS_DIM + 0, "size": 3},
    {"name": "primary_obj_state_vec", "start": OBS_DIM + 3, "size": 3},
    {"name": "task_metric_vec", "start": OBS_DIM + 6, "size": 3},
    {"name": "tether_length_m", "start": OBS_DIM + 9, "size": 1},
    {"name": "tether_tension_scaled", "start": OBS_DIM + 10, "size": 1},
    {"name": "court_shear_scaled", "start": OBS_DIM + 11, "size": 1},
    {"name": "hazard_signal", "start": OBS_DIM + 12, "size": 1},
    {"name": "task_progress_norm", "start": OBS_DIM + 13, "size": 1},
    {"name": "task_progress_sin", "start": OBS_DIM + 14, "size": 1},
    {"name": "task_progress_cos", "start": OBS_DIM + 15, "size": 1},
)


def extract_domestic_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    task: str,
    primary_bid: int,
    monitor: shr.SafetyRigMonitor | None = None,
    primary_state_vec: tuple[float, float, float] = (0.0, 0.0, 1.0),
    task_metric_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hazard_signal: float = 0.0,
    progress_norm: float = 0.0,
) -> np.ndarray:
    """Build exact 1531-dim float32 domestic observation (1515 canonical + 16 domestic)."""
    if task not in SUPPORTED_DOMESTIC_TASKS:
        raise ValueError(f"Unsupported domestic task {task!r}")
    prog = float(np.clip(progress_norm, 0.0, 1.0))
    base_obs = extract_anthro_obs(model, data, phase=prog)

    if primary_bid >= 0:
        p_pos = data.body(primary_bid).xpos
        ox, oy, oz = float(p_pos[0]), float(p_pos[1]), float(p_pos[2])
    else:
        ox, oy, oz = 0.0, 0.0, 0.0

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
            float(primary_state_vec[0]),
            float(primary_state_vec[1]),
            float(primary_state_vec[2]),
            float(task_metric_vec[0]),
            float(task_metric_vec[1]),
            float(task_metric_vec[2]),
            tether_len,
            tether_ten,
            court_shear,
            float(hazard_signal),
            prog,
            math.sin(ang),
            math.cos(ang),
        ],
        dtype=np.float32,
    )
    obs = np.concatenate((base_obs, extra), axis=0).astype(np.float32, copy=False)
    np.clip(obs, -OBS_BOUND, OBS_BOUND, out=obs)
    return obs


def build_domestic_policy_dict(
    *,
    task: str,
    layers: list[dict[str, Any]],
    obs_mean: list[float] | np.ndarray,
    obs_std: list[float] | np.ndarray,
    obs_clip: float = OBS_CLIP_DEFAULT,
    policy_quality: str = "distilled_qp_domestic",
    training_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a self-contained pure-ASCII domestic policy JSON payload (1531 -> 416)."""
    if task not in SUPPORTED_DOMESTIC_TASKS:
        raise ValueError(f"Unsupported domestic task {task!r}")
    mean_arr = np.asarray(obs_mean, dtype=np.float32).reshape(-1)
    std_arr = np.asarray(obs_std, dtype=np.float32).reshape(-1)
    if mean_arr.shape != (DOMESTIC_OBS_DIM,) or std_arr.shape != (DOMESTIC_OBS_DIM,):
        raise ValueError(
            f"Expected obs_mean/obs_std length {DOMESTIC_OBS_DIM}, got {mean_arr.shape}/{std_arr.shape}"
        )
    return {
        "schema": DOMESTIC_POLICY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "robot_id": "anthro-01",
        "task": str(task),
        "policy_quality": str(policy_quality),
        "obs_dim": DOMESTIC_OBS_DIM,
        "base_obs_dim": OBS_DIM,
        "domestic_extra_dim": DOMESTIC_EXTRA_DIM,
        "action_dim": ACTION_DIM,
        "action_range": [0.0, 1.0],
        "action_squash": "clip_0_1",
        "obs_mean": [float(v) for v in mean_arr.tolist()],
        "obs_std": [float(v) for v in std_arr.tolist()],
        "obs_clip": float(obs_clip),
        "domestic_extra_layout": [dict(entry) for entry in DOMESTIC_EXTRA_LAYOUT],
        "layers": layers,
        "training_metadata": dict(training_metadata) if training_metadata else {},
    }


def verify_domestic_policy_parity(
    policy: dict[str, Any],
    *,
    num_samples: int = 4,
    seed: int = 22,
) -> dict[str, Any]:
    """Verify exact float32 stdlib-vs-NumPy inference parity for a 1531->416 domestic policy."""
    if int(policy.get("obs_dim", -1)) != DOMESTIC_OBS_DIM:
        raise ValueError(f"Expected obs_dim={DOMESTIC_OBS_DIM}, got {policy.get('obs_dim')!r}")
    if int(policy.get("action_dim", -1)) != ACTION_DIM:
        raise ValueError(f"Expected action_dim={ACTION_DIM}, got {policy.get('action_dim')!r}")
    if len(policy.get("obs_mean", ())) != DOMESTIC_OBS_DIM:
        raise ValueError("Invalid obs_mean length in domestic policy")
    if len(policy.get("obs_std", ())) != DOMESTIC_OBS_DIM:
        raise ValueError("Invalid obs_std length in domestic policy")
    for layer in policy.get("layers", ()):
        w_cnt = int(layer["in_dim"]) * int(layer["out_dim"])
        b_cnt = int(layer["out_dim"])
        decode_f32_b64(layer["weight_f32_b64"], w_cnt)
        decode_f32_b64(layer["bias_f32_b64"], b_cnt)

    compiled = compile_policy_numpy(policy)
    rng = np.random.default_rng(seed)
    max_abs_diff = 0.0
    samples: list[dict[str, Any]] = []
    for idx in range(int(num_samples)):
        obs = rng.normal(0.0, 0.5, size=(DOMESTIC_OBS_DIM,)).astype(np.float32)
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
        "schema": DOMESTIC_PARITY_FIXTURE_SCHEMA,
        "simulation_only": True,
        "task": str(policy.get("task")),
        "obs_dim": DOMESTIC_OBS_DIM,
        "action_dim": ACTION_DIM,
        "max_abs_diff_stdlib_vs_numpy": max_abs_diff,
        "passed": bool(max_abs_diff < 1e-5),
        "samples": samples,
    }


class AnthroDomesticEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium floating-base 416-muscle domestic environment with SafetyHarnessRig."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        task: str = "pancake_cooking",
        garment_tier: str = "hinged_garment",
        flip_target: str = "plate",
        max_episode_steps: int | None = None,
        rig_config: shr.SafetyHarnessConfig | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if task not in SUPPORTED_DOMESTIC_TASKS:
            raise ValueError(
                f"Unsupported domestic task {task!r}; expected one of {SUPPORTED_DOMESTIC_TASKS!r}"
            )
        self.task = str(task)
        self.garment_tier = str(garment_tier)
        self.flip_target = str(flip_target)
        self._rng = np.random.default_rng(seed)
        self.frame_skip = 5
        self.rig_config = (
            rig_config
            if rig_config is not None
            else shr.SafetyHarnessConfig(
                enable_tether=True,
                tether_slack_m=0.28,
                enable_racket_anchor=False,
                court_protection=True,
                court_covering="elastomer_rubber",
            )
        )

        if self.task == "fruit_juicing":
            spec, self.rig_meta = fjq.build_fruit_juicing_scene_spec(
                rig_config=self.rig_config, lod="lod0", covering="none"
            )
            default_steps = 1860
        elif self.task == "pancake_cooking":
            spec, self.rig_meta = pcq.build_pancake_cooking_scene_spec(
                rig_config=self.rig_config, lod="lod0", covering="none"
            )
            default_steps = 1150
        else:
            spec, self.rig_meta = lhq.build_laundry_handling_scene_spec(
                rig_config=self.rig_config,
                garment_tier=self.garment_tier,
                lod="lod0",
                covering="none",
            )
            default_steps = 1120

        self.max_episode_steps = int(default_steps if max_episode_steps is None else max_episode_steps)
        self.model = spec.compile()
        shr.apply_safety_rig_runtime(self.model, self.rig_config)
        self.data = mujoco.MjData(self.model)
        self.monitor = shr.SafetyRigMonitor(self.model, self.rig_config)
        self.pelvis_id = int(self.model.body("pelvis").id)

        if self.task == "fruit_juicing":
            self._primary_bid = int(self.model.body(fjq.FRUIT_BODY_NAME).id)
            self._lever_qadr = int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, fjq.JUICER_LEVER_JOINT)
                ]
            )
            self._plunger_gid = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, fjq.JUICER_PLUNGER_GEOM)
            )
            self._fruit_gid = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, fjq.FRUIT_GEOM_NAME)
            )
        elif self.task == "pancake_cooking":
            self._primary_bid = int(self.model.body(pcq.PANCAKE_BODY_NAME).id)
            self._pk_gid = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, pcq.PANCAKE_GEOM_NAME)
            )
            self._hot_gid = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, pcq.GRIDDLE_HOT_GEOM)
            )
        else:
            self._panel_bids = (
                tuple(int(self.model.body(nm).id) for nm in lhq.GARMENT_PANEL_BODIES)
                if self.garment_tier == "hinged_garment"
                else ()
            )
            self._primary_bid = self._panel_bids[0] if self._panel_bids else -1
            self._hinge_qadrs = (
                tuple(
                    int(
                        self.model.jnt_qposadr[
                            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                        ]
                    )
                    for jn in lhq.FOLD_HINGE_NAMES
                )
                if self.garment_tier == "hinged_garment"
                else ()
            )

        self.observation_space = spaces.Box(
            low=-OBS_BOUND, high=OBS_BOUND, shape=(DOMESTIC_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )
        self._step_count = 0
        self._juice_yield_ml = 0.0
        self._side_a_s = 0.0
        self._side_b_s = 0.0
        self._init_area = 0.05
        self._fbuf = np.zeros(6, dtype=np.float64)

    def _current_obs(self) -> np.ndarray:
        prog = float(self._step_count) / max(1.0, float(self.max_episode_steps))
        if self.task == "fruit_juicing":
            f_up = self.data.body(self._primary_bid).xmat.reshape(3, 3)[:, 2]
            lev = float(self.data.qpos[self._lever_qadr])
            return extract_domestic_obs(
                self.model,
                self.data,
                task=self.task,
                primary_bid=self._primary_bid,
                monitor=self.monitor,
                primary_state_vec=(float(f_up[0]), float(f_up[1]), float(f_up[2])),
                task_metric_vec=(lev, self._juice_yield_ml / 50.0, 0.0),
                hazard_signal=0.0,
                progress_norm=prog,
            )
        if self.task == "pancake_cooking":
            pk_up = self.data.body(self._primary_bid).xmat.reshape(3, 3)[:, 2]
            return extract_domestic_obs(
                self.model,
                self.data,
                task=self.task,
                primary_bid=self._primary_bid,
                monitor=self.monitor,
                primary_state_vec=(float(pk_up[0]), float(pk_up[1]), float(pk_up[2])),
                task_metric_vec=(
                    self._side_a_s / 2.0,
                    self._side_b_s / 2.0,
                    1.0 if self.flip_target == "griddle" else 0.0,
                ),
                hazard_signal=0.0,
                progress_norm=prog,
            )
        gm = lhq._measure_garment_geometry(
            self.model, self.data, garment_tier=self.garment_tier, panel_bids=self._panel_bids
        )
        h_vals = (
            tuple(float(self.data.qpos[q]) / math.pi for q in self._hinge_qadrs)
            if self._hinge_qadrs
            else (gm["span_x_m"], gm["span_y_m"], gm["min_z_m"])
        )
        return extract_domestic_obs(
            self.model,
            self.data,
            task=self.task,
            primary_bid=self._primary_bid,
            monitor=self.monitor,
            primary_state_vec=(float(h_vals[0]), float(h_vals[1]), float(h_vals[2])),
            task_metric_vec=(
                gm["area_m2"] / max(self._init_area, 1e-6),
                gm["in_basket_fraction"],
                gm["min_z_m"],
            ),
            hazard_signal=0.0,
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
            self._rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.monitor = shr.SafetyRigMonitor(self.model, self.rig_config)
        self.monitor.sample_substep(self.model, self.data)
        self._step_count = 0
        self._juice_yield_ml = 0.0
        self._side_a_s = 0.0
        self._side_b_s = 0.0
        if self.task == "laundry_handling":
            gm = lhq._measure_garment_geometry(
                self.model, self.data, garment_tier=self.garment_tier, panel_bids=self._panel_bids
            )
            self._init_area = gm["area_m2"]
        return self._current_obs(), {"task": self.task, "simulation_only": True}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if act.shape != (ACTION_DIM,):
            raise ValueError(f"Expected action shape {(ACTION_DIM,)}, got {act.shape}")
        self.data.ctrl[:ACTION_DIM] = act
        dt_sub = float(self.model.opt.timestep)
        nan_free = True
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            snap = self.monitor.sample_substep(self.model, self.data)
            if not snap["nan_free"]:
                nan_free = False
                break
            if self.task == "fruit_juicing":
                crush = 0.0
                for cid in range(int(self.data.ncon)):
                    con = self.data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == self._plunger_gid and g2 == self._fruit_gid) or (
                        g2 == self._plunger_gid and g1 == self._fruit_gid
                    ):
                        self._fbuf.fill(0.0)
                        mujoco.mj_contactForce(self.model, self.data, cid, self._fbuf)
                        crush += abs(float(self._fbuf[0]))
                if crush > fjq.CRUSH_FORCE_THRESHOLD_N:
                    self._juice_yield_ml = min(
                        fjq.MAX_CITRUS_YIELD_ML,
                        self._juice_yield_ml
                        + fjq.YIELD_ML_PER_NS * (crush - fjq.CRUSH_FORCE_THRESHOLD_N) * dt_sub,
                    )
            elif self.task == "pancake_cooking":
                pk_cos = float(self.data.body(self._primary_bid).xmat[8])
                for cid in range(int(self.data.ncon)):
                    con = self.data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == self._pk_gid and g2 == self._hot_gid) or (
                        g2 == self._pk_gid and g1 == self._hot_gid
                    ):
                        if pk_cos > 0.85:
                            self._side_a_s += dt_sub
                        elif pk_cos < -0.85:
                            self._side_b_s += dt_sub
                        break

        self._step_count += 1
        pelvis_z = float(self.data.body(self.pelvis_id).xpos[2])
        tilt_deg = sbq.compute_pelvis_tilt_deg(self.data, self.pelvis_id)
        tether_ten = float(self.monitor.last_step.get("tether_tension_n", 0.0) or 0.0)
        reward = 0.20 - 0.01 * tilt_deg - 0.002 * tether_ten
        terminated = bool((not nan_free) or pelvis_z < 0.62)
        truncated = bool(self._step_count >= self.max_episode_steps)
        return (
            self._current_obs(),
            float(reward),
            terminated,
            truncated,
            {
                "task": self.task,
                "pelvis_z_m": pelvis_z,
                "pelvis_tilt_deg": tilt_deg,
                "tether_tension_n": tether_ten,
                "nan_free": nan_free,
            },
        )
