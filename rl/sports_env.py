#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Gymnasium RL environments & neural policy helpers for Milestone 21 sports pilots.

Preserves canonical ``OBS_DIM = 1515`` in ``rl/export_policy.py`` and
``rl/anthro_env.py`` untouched by appending a fixed 16-dimensional sports-state
observation slice (``SPORTS_OBS_DIM = 1531``) for floating-base 416-muscle
``soccer_goalie`` and ``tennis_rally`` tasks with ``SafetyHarnessRig`` active.

All environments and exported sports policies are strictly simulation-only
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
    safety_harness_rig as shr,
    soccer_goalie_qp as sg,
    stand_balance_qp as sbq,
    tennis_rally_qp as tr,
    workbench_reach_qp as wqp,
)

SUPPORTED_SPORTS_TASKS: tuple[str, ...] = ("soccer_goalie", "tennis_rally")
SPORTS_EXTRA_DIM: int = 16
SPORTS_OBS_DIM: int = OBS_DIM + SPORTS_EXTRA_DIM
SPORTS_POLICY_SCHEMA = "humanoid-robotics/anthro-sports-policy/1"
SPORTS_PARITY_FIXTURE_SCHEMA = "humanoid-robotics/anthro-sports-policy-parity/1"
OBS_BOUND = 1e6

SPORTS_EXTRA_LAYOUT: tuple[dict[str, Any], ...] = (
    {"name": "ball_pos_m", "start": OBS_DIM + 0, "size": 3},
    {"name": "ball_vel_mps", "start": OBS_DIM + 3, "size": 3},
    {"name": "pred_intercept_x_m", "start": OBS_DIM + 6, "size": 1},
    {"name": "pred_intercept_z_m", "start": OBS_DIM + 7, "size": 1},
    {"name": "pred_intercept_t_s", "start": OBS_DIM + 8, "size": 1},
    {"name": "pred_valid_flag", "start": OBS_DIM + 9, "size": 1},
    {"name": "tether_length_m", "start": OBS_DIM + 10, "size": 1},
    {"name": "tether_tension_scaled", "start": OBS_DIM + 11, "size": 1},
    {"name": "court_shear_scaled", "start": OBS_DIM + 12, "size": 1},
    {"name": "racket_clearance_m", "start": OBS_DIM + 13, "size": 1},
    {"name": "racket_released_flag", "start": OBS_DIM + 14, "size": 1},
    {"name": "task_phase_code", "start": OBS_DIM + 15, "size": 1},
)


def extract_sports_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    task: str,
    ball_bid: int,
    monitor: shr.SafetyRigMonitor | None = None,
    phase_code: float = 0.0,
) -> np.ndarray:
    """Build exact 1531-dim float32 sports observation (1515 canonical + 16 sports)."""
    base_obs = extract_anthro_obs(model, data, phase=0.0)
    bp = data.body(ball_bid).xpos
    v6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, int(mujoco.mjtObj.mjOBJ_BODY), ball_bid, v6, 0)
    bv = v6[3:6]

    grav = float(abs(model.opt.gravity[2]))
    if task == "soccer_goalie":
        valid, x_int, z_int, t_int = sg.predict_ball_intercept(
            bp, bv, gravity_mps2=grav
        )
    elif task == "tennis_rally":
        valid, _side, x_int, z_int, t_int, _b = tr.predict_tennis_strike(
            bp, bv, gravity_mps2=grav
        )
    else:
        raise ValueError(f"Unsupported sports task {task!r}")

    last_rig = monitor.last_step if monitor is not None else {}
    tether_len = float(last_rig.get("tether_length_m", 0.0) or 0.0)
    tether_ten = float(last_rig.get("tether_tension_n", 0.0) or 0.0) / 1000.0
    court_shear = float(last_rig.get("court_shear_n", 0.0) or 0.0) / 500.0
    racket_clr = float(last_rig.get("racket_floor_clearance_mm", 0.0) or 0.0) / 1000.0
    racket_rel = 1.0 if last_rig.get("racket_released", False) else 0.0

    extra = np.array(
        [
            float(bp[0]),
            float(bp[1]),
            float(bp[2]),
            float(bv[0]),
            float(bv[1]),
            float(bv[2]),
            float(x_int),
            float(z_int),
            float(t_int),
            1.0 if valid else 0.0,
            tether_len,
            tether_ten,
            court_shear,
            racket_clr,
            racket_rel,
            float(phase_code),
        ],
        dtype=np.float32,
    )
    obs = np.concatenate((base_obs, extra), axis=0).astype(np.float32, copy=False)
    np.clip(obs, -OBS_BOUND, OBS_BOUND, out=obs)
    return obs


def build_sports_policy_dict(
    *,
    task: str,
    layers: list[dict[str, Any]],
    obs_mean: list[float] | np.ndarray,
    obs_std: list[float] | np.ndarray,
    obs_clip: float = OBS_CLIP_DEFAULT,
    policy_quality: str = "distilled_qp_sports",
    training_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a self-contained pure-ASCII sports policy JSON payload (1531 -> 416)."""
    if task not in SUPPORTED_SPORTS_TASKS:
        raise ValueError(f"Unsupported sports task {task!r}")
    mean_arr = np.asarray(obs_mean, dtype=np.float32).reshape(-1)
    std_arr = np.asarray(obs_std, dtype=np.float32).reshape(-1)
    if mean_arr.shape != (SPORTS_OBS_DIM,) or std_arr.shape != (SPORTS_OBS_DIM,):
        raise ValueError(
            f"Expected obs_mean/obs_std length {SPORTS_OBS_DIM}, got {mean_arr.shape}/{std_arr.shape}"
        )
    return {
        "schema": SPORTS_POLICY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "robot_id": "anthro-01",
        "task": str(task),
        "policy_quality": str(policy_quality),
        "obs_dim": SPORTS_OBS_DIM,
        "base_obs_dim": OBS_DIM,
        "sports_extra_dim": SPORTS_EXTRA_DIM,
        "action_dim": ACTION_DIM,
        "action_range": [0.0, 1.0],
        "action_squash": "clip_0_1",
        "obs_mean": [float(v) for v in mean_arr.tolist()],
        "obs_std": [float(v) for v in std_arr.tolist()],
        "obs_clip": float(obs_clip),
        "sports_extra_layout": [dict(entry) for entry in SPORTS_EXTRA_LAYOUT],
        "layers": layers,
        "training_metadata": dict(training_metadata) if training_metadata else {},
    }


def verify_sports_policy_parity(
    policy: dict[str, Any],
    *,
    num_samples: int = 4,
    seed: int = 21,
) -> dict[str, Any]:
    """Verify exact float32 stdlib-vs-NumPy inference parity for a 1531->416 sports policy."""
    if int(policy.get("obs_dim", -1)) != SPORTS_OBS_DIM:
        raise ValueError(f"Expected obs_dim={SPORTS_OBS_DIM}, got {policy.get('obs_dim')!r}")
    if int(policy.get("action_dim", -1)) != ACTION_DIM:
        raise ValueError(f"Expected action_dim={ACTION_DIM}, got {policy.get('action_dim')!r}")
    if len(policy.get("obs_mean", ())) != SPORTS_OBS_DIM:
        raise ValueError("Invalid obs_mean length in sports policy")
    if len(policy.get("obs_std", ())) != SPORTS_OBS_DIM:
        raise ValueError("Invalid obs_std length in sports policy")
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
        obs = rng.normal(0.0, 0.5, size=(SPORTS_OBS_DIM,)).astype(np.float32)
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
        "schema": SPORTS_PARITY_FIXTURE_SCHEMA,
        "simulation_only": True,
        "task": str(policy.get("task")),
        "obs_dim": SPORTS_OBS_DIM,
        "action_dim": ACTION_DIM,
        "max_abs_diff_stdlib_vs_numpy": max_abs_diff,
        "passed": bool(max_abs_diff < 1e-5),
        "samples": samples,
    }


class AnthroSportsEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium floating-base 416-muscle sports environment with SafetyHarnessRig."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        task: str = "soccer_goalie",
        max_episode_steps: int = 320,
        rig_config: shr.SafetyHarnessConfig | None = None,
        randomize_shots: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if task not in SUPPORTED_SPORTS_TASKS:
            raise ValueError(
                f"Unsupported sports task {task!r}; expected one of {SUPPORTED_SPORTS_TASKS!r}"
            )
        self.task = str(task)
        self.max_episode_steps = int(max_episode_steps)
        self.randomize_shots = bool(randomize_shots)
        self._rng = np.random.default_rng(seed)

        if self.task == "soccer_goalie":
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
            spec, self.rig_meta = sg.build_soccer_goalie_scene_spec(
                rig_config=self.rig_config, lod="lod0"
            )
            self.frame_skip = 5
            self._ball_body_name = sg.BALL_BODY_NAME
            self._ball_geom_name = sg.BALL_GEOM_NAME
            self._ball_joint_name = "soccer_ball_freejoint"
        else:
            self.rig_config = (
                rig_config
                if rig_config is not None
                else shr.SafetyHarnessConfig(
                    enable_tether=True,
                    tether_slack_m=0.28,
                    enable_racket_anchor=True,
                    racket_weld_enabled=True,
                    court_protection=True,
                    court_covering="elastomer_rubber",
                )
            )
            spec, self.rig_meta = tr.build_tennis_rally_scene_spec(
                rig_config=self.rig_config, lod="lod0"
            )
            self.frame_skip = tr.TENNIS_FRAME_SKIP
            self._ball_body_name = tr.TENNIS_BALL_BODY_NAME
            self._ball_geom_name = tr.TENNIS_BALL_GEOM_NAME
            self._ball_joint_name = "tennis_ball_freejoint"

        self.model = spec.compile()
        shr.apply_safety_rig_runtime(self.model, self.rig_config)
        self.data = mujoco.MjData(self.model)
        self.monitor = shr.SafetyRigMonitor(self.model, self.rig_config)

        self.pelvis_id = int(self.model.body("pelvis").id)
        self.ball_bid = int(self.model.body(self._ball_body_name).id)
        self.ball_gid = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self._ball_geom_name)
        )
        ball_jid = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self._ball_joint_name)
        )
        self._ball_qadr = int(self.model.jnt_qposadr[ball_jid])
        self._ball_vadr = int(self.model.jnt_dofadr[ball_jid])
        self._humanoid_bodies = frozenset(range(1, min(104, int(self.model.nbody))))
        self._racket_gids = self.monitor.racket_geom_ids
        self._net_gid = (
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_NET_GEOM_NAME))
            if self.task == "tennis_rally"
            else -1
        )
        self._floor_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))

        self.observation_space = spaces.Box(
            low=-OBS_BOUND,
            high=OBS_BOUND,
            shape=(SPORTS_OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

        self._step_count = 0
        self._launch_step = 55
        self._launch_pos = np.array([0.0, -4.8, 0.25], dtype=np.float64)
        self._launch_vel = np.array([0.0, 9.0, 4.0], dtype=np.float64)
        self._ball_launched = False
        self._ball_contacted = False
        self._goal_conceded = False
        self._cleared_net = False
        self._hit_net = False
        self._landed_in_bounds = False

    def _sample_shot(self, options: dict[str, Any] | None = None) -> None:
        opts = options or {}
        if self.task == "soccer_goalie":
            if "shot_spec" in opts and opts["shot_spec"] is not None:
                shot = opts["shot_spec"]
                self._launch_pos = np.asarray(shot.start_pos_m, dtype=np.float64)
                self._launch_vel = np.asarray(shot.launch_vel_mps, dtype=np.float64)
                self._launch_step = int(
                    round(float(shot.launch_time_s) / (float(self.model.opt.timestep) * self.frame_skip))
                )
                return
            if self.randomize_shots:
                tx = float(self._rng.uniform(-0.30, 0.28))
                tz = float(self._rng.uniform(0.74, 1.44))
                t_flight = float(self._rng.uniform(0.43, 0.58))
                sx = float(self._rng.uniform(-0.15, 0.15))
                start = (sx, -4.82, 0.25)
                vel = sg._solve_launch_vel(start, (tx, sg.INTERCEPT_PLANE_Y_M, tz), t_flight)
                self._launch_pos = np.asarray(start, dtype=np.float64)
                self._launch_vel = np.asarray(vel, dtype=np.float64)
                self._launch_step = 55
            else:
                shot = sg.build_default_soccer_shots()[0]
                self._launch_pos = np.asarray(shot.start_pos_m, dtype=np.float64)
                self._launch_vel = np.asarray(shot.launch_vel_mps, dtype=np.float64)
                self._launch_step = 55
        else:
            if "feed_spec" in opts and opts["feed_spec"] is not None:
                feed = opts["feed_spec"]
                self._launch_pos = np.asarray(feed.start_pos_m, dtype=np.float64)
                self._launch_vel = np.asarray(feed.launch_vel_mps, dtype=np.float64)
                self._launch_step = int(
                    round(float(feed.launch_time_s) / (float(self.model.opt.timestep) * self.frame_skip))
                )
                return
            trials = tr.build_default_tennis_trials()
            idx = int(self._rng.integers(0, 3)) if self.randomize_shots else 0
            feed = trials[idx].feeds[0]
            self._launch_pos = np.asarray(feed.start_pos_m, dtype=np.float64)
            self._launch_vel = np.asarray(feed.launch_vel_mps, dtype=np.float64)
            self._launch_step = int(
                round(float(feed.launch_time_s) / (float(self.model.opt.timestep) * self.frame_skip))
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
        self._sample_shot(options)
        self.data.qpos[self._ball_qadr : self._ball_qadr + 3] = self._launch_pos
        self.data.qpos[self._ball_qadr + 3 : self._ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._ball_vadr : self._ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.monitor.reset()
        self.monitor.sample_substep(self.model, self.data)
        self._step_count = 0
        self._ball_launched = False
        self._ball_contacted = False
        self._goal_conceded = False
        self._cleared_net = False
        self._hit_net = False
        self._landed_in_bounds = False

        obs = extract_sports_obs(
            self.model,
            self.data,
            task=self.task,
            ball_bid=self.ball_bid,
            monitor=self.monitor,
            phase_code=0.0,
        )
        return obs, {"task": self.task, "rig_meta": self.rig_meta}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if act.shape != (ACTION_DIM,):
            raise ValueError(f"Expected action shape ({ACTION_DIM},), got {act.shape}")

        if not self._ball_launched:
            if self._step_count == self._launch_step:
                self.data.qpos[self._ball_qadr : self._ball_qadr + 3] = self._launch_pos
                self.data.qpos[self._ball_qadr + 3 : self._ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[self._ball_vadr : self._ball_vadr + 3] = self._launch_vel
                self.data.qvel[self._ball_vadr + 3 : self._ball_vadr + 6] = 0.0
                mujoco.mj_forward(self.model, self.data)
                self._ball_launched = True
            else:
                self.data.qpos[self._ball_qadr : self._ball_qadr + 3] = self._launch_pos
                self.data.qpos[self._ball_qadr + 3 : self._ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[self._ball_vadr : self._ball_vadr + 6] = 0.0

        self.data.ctrl[: wqp.ANTHRO_NU] = act
        new_contact = False
        new_clear = False
        new_in_bounds = False
        aborted = False

        for _ in range(self.frame_skip):
            prev_by = float(self.data.body(self.ball_bid).xpos[1])
            prev_bz = float(self.data.body(self.ball_bid).xpos[2])
            mujoco.mj_step(self.model, self.data)
            snap = self.monitor.sample_substep(self.model, self.data)
            if not snap["nan_free"]:
                aborted = True
                break
            if self._ball_launched:
                bp = self.data.body(self.ball_bid).xpos
                bx, by, bz = float(bp[0]), float(bp[1]), float(bp[2])
                for cid in range(int(self.data.ncon)):
                    con = self.data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != self.ball_gid and g2 != self.ball_gid:
                        continue
                    og = g2 if g1 == self.ball_gid else g1
                    ob = int(self.model.geom_bodyid[og])
                    if self.task == "soccer_goalie":
                        if ob in self._humanoid_bodies and not self._ball_contacted:
                            self._ball_contacted = True
                            new_contact = True
                    else:
                        if og in self._racket_gids and not self._ball_contacted:
                            self._ball_contacted = True
                            new_contact = True
                        elif og == self._net_gid and self._ball_contacted:
                            self._hit_net = True
                        elif (
                            og == self._floor_gid
                            and self._ball_contacted
                            and not self._landed_in_bounds
                            and by < tr.TENNIS_NET_Y_M
                        ):
                            if (
                                tr.OPPONENT_BOX_X_MIN <= bx <= tr.OPPONENT_BOX_X_MAX
                                and tr.OPPONENT_BOX_Y_MIN <= by <= tr.OPPONENT_BOX_Y_MAX
                            ):
                                self._landed_in_bounds = True
                                new_in_bounds = True

                if self.task == "soccer_goalie":
                    if (
                        by >= sg.GOAL_LINE_Y_M
                        and abs(bx - sg.GOAL_CENTER_X_M) <= sg.GOAL_HALF_WIDTH_M
                        and 0.0 <= bz <= sg.GOAL_HEIGHT_M
                    ):
                        self._goal_conceded = True
                elif (
                    self._ball_contacted
                    and not self._cleared_net
                    and prev_by > tr.TENNIS_NET_Y_M >= by
                ):
                    denom = max(prev_by - by, 1e-9)
                    frac = min(1.0, max(0.0, (prev_by - tr.TENNIS_NET_Y_M) / denom))
                    z_cross = prev_bz + frac * (bz - prev_bz)
                    if z_cross >= tr.TENNIS_NET_HEIGHT_M and not self._hit_net:
                        self._cleared_net = True
                        new_clear = True

        self._step_count += 1
        pel_z = float(self.data.body(self.pelvis_id).xpos[2])
        tilt_deg = sbq.compute_pelvis_tilt_deg(self.data, self.pelvis_id)
        rig_step = self.monitor.last_step

        # Shaped floating-base sports reward with zero-tether & court-protection incentives.
        reward = 0.25 * math.exp(-((pel_z - 0.94) / 0.12) ** 2)
        reward += 0.20 * math.exp(-((tilt_deg / 15.0) ** 2))
        reward -= 0.02 * float(np.mean(act * act))
        if float(rig_step.get("tether_tension_n", 0.0)) > 1.0:
            reward -= 0.5
        if int(rig_step.get("non_rubber_floor_contacts", 0)) > 0:
            reward -= 1.0
        if new_contact:
            reward += 5.0
        if self.task == "soccer_goalie" and self._goal_conceded:
            reward -= 2.0
        if self.task == "tennis_rally":
            if new_clear:
                reward += 8.0
            if new_in_bounds:
                reward += 10.0

        terminated = bool(aborted or pel_z < 0.55)
        truncated = bool((not terminated) and self._step_count >= self.max_episode_steps)
        phase_code = 1.0 if self._ball_contacted else (0.5 if self._ball_launched else 0.0)
        obs = extract_sports_obs(
            self.model,
            self.data,
            task=self.task,
            ball_bid=self.ball_bid,
            monitor=self.monitor,
            phase_code=phase_code,
        )
        info: dict[str, Any] = {
            "task": self.task,
            "pelvis_z_m": round(pel_z, 5),
            "pelvis_tilt_deg": round(tilt_deg, 3),
            "ball_contacted": bool(self._ball_contacted),
            "goal_conceded": bool(self._goal_conceded),
            "saved": bool(self._ball_contacted and not self._goal_conceded),
            "cleared_net": bool(self._cleared_net),
            "landed_in_bounds": bool(self._landed_in_bounds),
            "rig_step": dict(rig_step),
            "rig_summary": self.monitor.summary(),
        }
        return obs, float(reward), terminated, truncated, info
