#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "mujoco-warp>=4.1.0",
#   "warp-lang>=1.20.0",
#   "numpy>=2.0,<3",
#   "torch>=2.3",
# ]
# ///
"""GPU-batched MJWarp vectorized RL environment for Anthro-01 (Milestone 20 Track C).

Provides a zero-copy ``wp.to_torch`` vectorized simulation wrapper over
``mujoco_warp 4.1.0`` on ``robots/anthro-01/model/anthro01_physics.xml`` (416
Hill-type muscles, 424 tendons, 51 polynomial equality couplings) with:

- Exact 1515-dim observation parity against ``rl/anthro_env.py`` and
  ``rl/export_policy.py`` (explicitly invoking ``mjw.subtree_vel(m, d)`` every
  control step so ``d.subtree_linvel`` matches CPU ``mj_subtreeVel``).
- Pre-baked coupled GPU reset-state pool preserving all 51 active polynomial
  equality couplings for fast CUDA-graph-compatible auto-resets via
  ``mjw.reset_data(m, d, reset=mask)``.
- Optional GPU-resident 360-degree horizontal torso impulse perturbations and
  non-biological covering / Earth-Mars-Moon gravity overlays.

All runs are strictly simulation-only (``simulation_only: true``).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    CONTACT_THRESHOLD_N,
    DEFAULT_PHYSICS_XML_PATH,
    OBS_DIM,
)
from rl.parity_mjwarp import check_overflow, resolve_device  # noqa: E402
from rl.reference_gait import (  # noqa: E402
    DEFAULT_RIG_MANIFEST_PATH,
    apply_equality_couplings,
    build_standing_qpos,
    load_rig_manifest,
)
from tools.anthro import env_covering_suite as ecs  # noqa: E402

ANTHRO_NQ = 129
ANTHRO_NV = 128
OBS_BOUND = 1e6
COLLAPSE_PELVIS_Z = 0.45
SUPPORTED_MJWARP_TASKS: tuple[str, ...] = (
    "stand_balance",
    "track_reference_gait",
    "bipedal_step",
)


class AnthroMJWarpVecEnv:
    """Zero-copy PyTorch / MJWarp GPU-batched environment for Anthro-01."""

    def __init__(
        self,
        *,
        n_envs: int = 64,
        task: str = "stand_balance",
        device: str = "auto",
        frame_skip: int = 5,
        max_episode_steps: int = 1000,
        reset_noise_scale: float = 0.006,
        reset_pool_size: int = 512,
        effort_weight: float = 0.05,
        smooth_weight: float = 0.02,
        alive_bonus: float = 0.35,
        gait_period_s: float = 3.4,
        target_fwd_speed_mps: float = 0.14,
        push_max_n: float = 0.0,
        push_interval_steps: int = 250,
        push_duration_steps: int = 15,
        gravity_g: float = 1.0,
        covering: str = "none",
        nconmax: int = 64,
        njmax: int = 512,
        use_cuda_graph: bool = True,
        seed: int = 42,
        physics_xml_path: Path | str = DEFAULT_PHYSICS_XML_PATH,
        rig_manifest_path: Path | str = DEFAULT_RIG_MANIFEST_PATH,
    ) -> None:
        if task not in SUPPORTED_MJWARP_TASKS:
            raise ValueError(
                f"Unsupported task {task!r}; expected one of {SUPPORTED_MJWARP_TASKS!r}"
            )
        if n_envs < 1:
            raise ValueError("n_envs must be >= 1")
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be >= 1")
        if not math.isfinite(gravity_g) or float(gravity_g) <= 0.0:
            raise ValueError("gravity_g must be positive and finite")

        self.n_envs = int(n_envs)
        self.task = str(task)
        self.warp_device = resolve_device(device)
        self.torch_device = torch.device(
            "cuda" if self.warp_device.startswith("cuda") else "cpu"
        )
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.reset_noise_scale = float(reset_noise_scale)
        self.effort_weight = float(effort_weight)
        self.smooth_weight = float(smooth_weight)
        self.alive_bonus = float(alive_bonus)
        self.gait_period_s = float(gait_period_s)
        self.target_fwd_speed_mps = float(target_fwd_speed_mps)
        self.push_max_n = float(push_max_n)
        self.push_interval_steps = max(20, int(push_interval_steps))
        self.push_duration_steps = max(1, int(push_duration_steps))
        self.gravity_g = float(gravity_g)
        self.covering = str(covering)
        self.seed = int(seed)
        self.obs_dim = OBS_DIM
        self.action_dim = ACTION_DIM

        self.physics_xml_path = Path(physics_xml_path)
        self.rig_manifest = load_rig_manifest(rig_manifest_path)
        self.mjm = mujoco.MjModel.from_xml_path(str(self.physics_xml_path))
        if self.covering != "none" or abs(self.gravity_g - 1.0) > 1e-12:
            self.covering_meta: dict[str, Any] | None = (
                ecs.apply_non_bio_covering_and_gravity(
                    self.mjm,
                    covering=self.covering,
                    gravity_g=self.gravity_g,
                )
            )
        else:
            self.covering_meta = None

        if self.mjm.nq < ANTHRO_NQ or self.mjm.nv < ANTHRO_NV or self.mjm.nu < ACTION_DIM:
            raise ValueError(
                f"Unexpected Anthro-01 dimensions: nq={self.mjm.nq}, nv={self.mjm.nv}, nu={self.mjm.nu}"
            )

        self.dt_s = float(self.mjm.opt.timestep)
        self.dt_ctrl = self.dt_s * self.frame_skip

        self.full_body_id = int(self.mjm.body("Full Body").id)
        self.pelvis_id = int(self.mjm.body("pelvis").id)
        self.torso_id = int(self.mjm.body("torso").id)
        self.calcn_r_id = int(self.mjm.body("calcn_r").id)
        self.calcn_l_id = int(self.mjm.body("calcn_l").id)
        self.toes_r_id = int(self.mjm.body("toes_r").id)
        self.toes_l_id = int(self.mjm.body("toes_l").id)
        self.r_foot_adr = int(self.mjm.sensor("r_foot").adr[0])
        self.r_toes_adr = int(self.mjm.sensor("r_toes").adr[0])
        self.l_foot_adr = int(self.mjm.sensor("l_foot").adr[0])
        self.l_toes_adr = int(self.mjm.sensor("l_toes").adr[0])

        standing_qpos = np.asarray(build_standing_qpos(self.rig_manifest), dtype=np.float64)
        self.target_pelvis_z = float(standing_qpos[2])

        # Pre-bake coupled reset state pool on CPU (preserves all 51 polynomial couplings).
        pool_n = max(int(reset_pool_size), self.n_envs)
        rng = np.random.default_rng(self.seed)
        driven_adrs = {
            int(eq["driven_qposadr"])
            for eq in self.rig_manifest["equality_couplings"]
            if eq.get("active", True)
        }
        indep_adrs = [
            int(j["qposadr"])
            for j in self.rig_manifest["joints"]
            if j["type"] != "free" and int(j["qposadr"]) not in driven_adrs
        ]
        pool_qpos = np.empty((pool_n, self.mjm.nq), dtype=np.float32)
        pool_qvel = np.zeros((pool_n, self.mjm.nv), dtype=np.float32)
        for i in range(pool_n):
            qp = standing_qpos.copy()
            if self.reset_noise_scale > 0.0:
                for adr in indep_adrs:
                    qp[adr] += float(rng.normal(0.0, self.reset_noise_scale))
                qp = np.asarray(
                    apply_equality_couplings(
                        self.rig_manifest, qp.tolist(), clamp_limits=True
                    ),
                    dtype=np.float64,
                )
                pool_qvel[i, :ANTHRO_NV] = rng.normal(
                    0.0, self.reset_noise_scale, size=ANTHRO_NV
                ).astype(np.float32)
            pool_qpos[i, :ANTHRO_NQ] = qp.astype(np.float32)

        self._pool_size = pool_n
        self._pool_qpos = torch.from_numpy(pool_qpos).to(self.torch_device)
        self._pool_qvel = torch.from_numpy(pool_qvel).to(self.torch_device)
        self._torch_gen = torch.Generator(device=self.torch_device)
        self._torch_gen.manual_seed(self.seed + 1337)

        # Initialize MJWarp model & batched data on target device.
        mjd0 = mujoco.MjData(self.mjm)
        mjd0.qpos[:ANTHRO_NQ] = standing_qpos
        mjd0.qvel[:] = 0.0
        mjd0.act[:ACTION_DIM] = 0.05
        mjd0.ctrl[:ACTION_DIM] = 0.05
        mujoco.mj_forward(self.mjm, mjd0)

        with wp.ScopedDevice(self.warp_device):
            self.m = mjw.put_model(self.mjm)
            self.d = mjw.put_data(
                self.mjm,
                mjd0,
                nworld=self.n_envs,
                nconmax=int(nconmax),
                njmax=int(njmax),
            )
            mjw.forward(self.m, self.d)
            mjw.subtree_vel(self.m, self.d)

        # Zero-copy PyTorch tensor views into MJWarp GPU/CPU buffers.
        self._qpos_t = wp.to_torch(self.d.qpos)
        self._qvel_t = wp.to_torch(self.d.qvel)
        self._act_t = wp.to_torch(self.d.act)
        self._ctrl_t = wp.to_torch(self.d.ctrl)
        self._act_len_t = wp.to_torch(self.d.actuator_length)
        self._act_vel_t = wp.to_torch(self.d.actuator_velocity)
        self._xpos_t = wp.to_torch(self.d.xpos)
        self._xquat_t = wp.to_torch(self.d.xquat)
        self._subtree_com_t = wp.to_torch(self.d.subtree_com)
        self._subtree_linvel_t = wp.to_torch(self.d.subtree_linvel)
        self._sensordata_t = wp.to_torch(self.d.sensordata)
        self._xfrc_t = wp.to_torch(self.d.xfrc_applied)
        self._reset_mask_wp = wp.zeros(self.n_envs, dtype=bool, device=self.warp_device)
        self._reset_mask_t = wp.to_torch(self._reset_mask_wp)

        # Optional CUDA graph capture for the inner physics substep + subtree_vel block.
        self.use_cuda_graph = bool(use_cuda_graph and self.warp_device.startswith("cuda"))
        self._step_graph: Any = None
        if self.use_cuda_graph:
            with wp.ScopedDevice(self.warp_device):
                for _ in range(2):
                    mjw.step(self.m, self.d)
                mjw.subtree_vel(self.m, self.d)
                wp.synchronize()
                with wp.ScopedCapture() as capture:
                    for _ in range(self.frame_skip):
                        mjw.step(self.m, self.d)
                    mjw.subtree_vel(self.m, self.d)
                self._step_graph = capture.graph
                wp.synchronize()

        self.step_counts = torch.zeros(self.n_envs, dtype=torch.int64, device=self.torch_device)
        self.phase_offsets = torch.zeros(self.n_envs, dtype=torch.float32, device=self.torch_device)
        self.prev_action = torch.full(
            (self.n_envs, ACTION_DIM), 0.05, dtype=torch.float32, device=self.torch_device
        )
        self._prev_pelvis_y = torch.zeros(self.n_envs, dtype=torch.float32, device=self.torch_device)
        self._push_rem = torch.zeros(self.n_envs, dtype=torch.int64, device=self.torch_device)
        self._push_vec = torch.zeros((self.n_envs, 3), dtype=torch.float32, device=self.torch_device)
        self._push_cooldown = torch.randint(
            40,
            max(41, self.push_interval_steps),
            (self.n_envs,),
            generator=self._torch_gen,
            device=self.torch_device,
            dtype=torch.int64,
        )

    def _reset_indices(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._reset_mask_t.zero_()
        self._reset_mask_t[env_ids] = True
        with wp.ScopedDevice(self.warp_device):
            mjw.reset_data(self.m, self.d, reset=self._reset_mask_wp)

        n_res = int(env_ids.numel())
        picks = torch.randint(
            0,
            self._pool_size,
            (n_res,),
            generator=self._torch_gen,
            device=self.torch_device,
        )
        self._qpos_t[env_ids] = self._pool_qpos[picks]
        self._qvel_t[env_ids] = self._pool_qvel[picks]
        self._act_t[env_ids, :ACTION_DIM] = 0.05
        self._ctrl_t[env_ids, :ACTION_DIM] = 0.05
        self._xfrc_t[env_ids] = 0.0

        with wp.ScopedDevice(self.warp_device):
            mjw.forward(self.m, self.d)
            mjw.subtree_vel(self.m, self.d)

        self.step_counts[env_ids] = 0
        if self.task == "stand_balance":
            self.phase_offsets[env_ids] = 0.0
        else:
            self.phase_offsets[env_ids] = torch.rand(
                (n_res,), generator=self._torch_gen, device=self.torch_device
            )
        self.prev_action[env_ids] = 0.05
        self._prev_pelvis_y[env_ids] = self._xpos_t[env_ids, self.pelvis_id, 1]
        self._push_rem[env_ids] = 0
        self._push_vec[env_ids] = 0.0
        self._push_cooldown[env_ids] = torch.randint(
            40,
            max(41, self.push_interval_steps),
            (n_res,),
            generator=self._torch_gen,
            device=self.torch_device,
            dtype=torch.int64,
        )

    def _current_phases(self) -> torch.Tensor:
        if self.task == "stand_balance":
            return torch.zeros(self.n_envs, dtype=torch.float32, device=self.torch_device)
        elapsed = self.step_counts.to(torch.float32) * float(self.dt_ctrl)
        return torch.remainder(self.phase_offsets + elapsed / float(self.gait_period_s), 1.0)

    def get_observations(self) -> torch.Tensor:
        """Return exact ``(n_envs, 1515)`` float32 observation tensor on target device."""
        com_z = self._subtree_com_t[:, self.full_body_id, 2:3]
        com_vel = self._subtree_linvel_t[:, self.full_body_id, :3]

        r_foot_z = self._xpos_t[:, self.calcn_r_id, 2:3]
        l_foot_z = self._xpos_t[:, self.calcn_l_id, 2:3]
        r_toes_z = self._xpos_t[:, self.toes_r_id, 2:3]
        l_toes_z = self._xpos_t[:, self.toes_l_id, 2:3]

        r_touch = (
            self._sensordata_t[:, self.r_foot_adr]
            + self._sensordata_t[:, self.r_toes_adr]
        )
        l_touch = (
            self._sensordata_t[:, self.l_foot_adr]
            + self._sensordata_t[:, self.l_toes_adr]
        )
        r_con = (r_touch > float(CONTACT_THRESHOLD_N)).to(torch.float32).unsqueeze(1)
        l_con = (l_touch > float(CONTACT_THRESHOLD_N)).to(torch.float32).unsqueeze(1)

        angles = (2.0 * math.pi) * self._current_phases()
        phase_feats = torch.stack((torch.sin(angles), torch.cos(angles)), dim=1)

        obs = torch.cat(
            (
                self._qpos_t[:, 2:ANTHRO_NQ],
                self._qvel_t[:, :ANTHRO_NV],
                self._act_len_t[:, :ACTION_DIM],
                self._act_vel_t[:, :ACTION_DIM],
                self._act_t[:, :ACTION_DIM],
                com_z,
                com_vel,
                r_foot_z,
                l_foot_z,
                r_toes_z,
                l_toes_z,
                r_con,
                l_con,
                phase_feats,
            ),
            dim=1,
        )
        obs = torch.nan_to_num(obs, nan=0.0, posinf=OBS_BOUND, neginf=-OBS_BOUND)
        return torch.clamp(obs, -OBS_BOUND, OBS_BOUND)

    def reset(self) -> torch.Tensor:
        """Reset all worlds from the coupled reset pool and return observations."""
        all_ids = torch.arange(self.n_envs, dtype=torch.int64, device=self.torch_device)
        self._reset_indices(all_ids)
        return self.get_observations()

    def _update_random_pushes(self) -> None:
        if self.push_max_n <= 0.0:
            return
        self._xfrc_t[:, self.torso_id, :3] = 0.0
        # Decrement cooldowns and trigger new 360-deg horizontal torso pushes.
        idle = self._push_rem <= 0
        self._push_cooldown = torch.where(
            idle, self._push_cooldown - 1, self._push_cooldown
        )
        trigger = idle & (self._push_cooldown <= 0)
        if bool(torch.any(trigger)):
            idx = torch.nonzero(trigger, as_tuple=False).squeeze(-1)
            k = int(idx.numel())
            ang = (2.0 * math.pi) * torch.rand(
                (k,), generator=self._torch_gen, device=self.torch_device
            )
            mag = (
                self.push_max_n
                * float(self.gravity_g)
                * (
                    0.35
                    + 0.65
                    * torch.rand(
                        (k,), generator=self._torch_gen, device=self.torch_device
                    )
                )
            )
            self._push_vec[idx, 0] = mag * torch.cos(ang)
            self._push_vec[idx, 1] = mag * torch.sin(ang)
            self._push_vec[idx, 2] = 0.0
            self._push_rem[idx] = int(self.push_duration_steps)
            self._push_cooldown[idx] = torch.randint(
                max(25, self.push_interval_steps // 2),
                max(26, self.push_interval_steps),
                (k,),
                generator=self._torch_gen,
                device=self.torch_device,
                dtype=torch.int64,
            )
        active_push = self._push_rem > 0
        if bool(torch.any(active_push)):
            self._xfrc_t[active_push, self.torso_id, :3] = self._push_vec[active_push]
            self._push_rem = torch.where(
                active_push, self._push_rem - 1, self._push_rem
            )

    def _compute_rewards_and_dones(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        # Local +Y (rotation matrix column 1, z component) aligns with world +Z in Anthro-01.
        # For scalar-first quaternion (w, x, y, z): R[2, 1] = 2 * (y * z + w * x).
        pq = self._xquat_t[:, self.pelvis_id, :]
        tq = self._xquat_t[:, self.torso_id, :]
        pelvis_up = torch.clamp(2.0 * (pq[:, 2] * pq[:, 3] + pq[:, 0] * pq[:, 1]), min=0.0)
        torso_up = torch.clamp(2.0 * (tq[:, 2] * tq[:, 3] + tq[:, 0] * tq[:, 1]), min=0.0)
        pelvis_z = self._xpos_t[:, self.pelvis_id, 2]
        height_score = torch.exp(-8.0 * (pelvis_z - self.target_pelvis_z) ** 2)
        r_upright = 0.5 * (pelvis_up * pelvis_up + torso_up * torso_up) * height_score

        support_xy = 0.25 * (
            self._xpos_t[:, self.calcn_r_id, :2]
            + self._xpos_t[:, self.calcn_l_id, :2]
            + self._xpos_t[:, self.toes_r_id, :2]
            + self._xpos_t[:, self.toes_l_id, :2]
        )
        com_xy = self._subtree_com_t[:, self.full_body_id, :2]
        com_dist_sq = torch.sum((com_xy - support_xy) ** 2, dim=1)
        r_com_support = torch.exp(-12.0 * com_dist_sq)

        com_vel = self._subtree_linvel_t[:, self.full_body_id, :3]
        act_cur = self._act_t[:, :ACTION_DIM]
        effort_mean = torch.mean(actions * actions + act_cur * act_cur, dim=1)
        smooth_mean = torch.mean((actions - self.prev_action) ** 2, dim=1)
        r_effort = -self.effort_weight * effort_mean - self.smooth_weight * smooth_mean

        if self.task == "stand_balance":
            com_speed_sq = torch.sum(com_vel * com_vel, dim=1)
            r_still = 0.35 * torch.exp(-6.0 * com_speed_sq)
            r_touch = self._sensordata_t[:, self.r_foot_adr] + self._sensordata_t[:, self.r_toes_adr]
            l_touch = self._sensordata_t[:, self.l_foot_adr] + self._sensordata_t[:, self.l_toes_adr]
            bilat = ((r_touch > float(CONTACT_THRESHOLD_N)) & (l_touch > float(CONTACT_THRESHOLD_N))).to(torch.float32)
            rewards = (
                self.alive_bonus
                + 1.2 * r_upright
                + 0.6 * r_com_support
                + r_still
                + 0.25 * bilat
                + r_effort
            )
        else:
            # Bipedal stepping / forward locomotion along -Y.
            pel_y = self._xpos_t[:, self.pelvis_id, 1]
            fwd_vel = (self._prev_pelvis_y - pel_y) / float(self.dt_ctrl)
            self._prev_pelvis_y = pel_y.clone()
            r_fwd = torch.exp(
                -10.0 * (torch.clamp(fwd_vel, -0.3, 0.5) - self.target_fwd_speed_mps) ** 2
            )
            lat_vel_sq = com_vel[:, 0] * com_vel[:, 0]
            r_lat = 0.2 * torch.exp(-8.0 * lat_vel_sq)
            rewards = (
                self.alive_bonus
                + 1.0 * r_upright
                + 0.4 * r_com_support
                + 1.0 * r_fwd
                + r_lat
                + r_effort
            )

        finite_mask = (
            torch.isfinite(self._qpos_t).all(dim=1)
            & torch.isfinite(self._qvel_t).all(dim=1)
            & torch.isfinite(self._act_t).all(dim=1)
            & torch.isfinite(rewards)
        )
        collapsed = (pelvis_z < COLLAPSE_PELVIS_Z) | (pelvis_up < 0.70)
        terminated = (~finite_mask) | collapsed
        truncated = (~terminated) & (self.step_counts >= self.max_episode_steps)
        rewards = torch.where(finite_mask, rewards, torch.zeros_like(rewards))
        rewards = torch.where(collapsed, rewards - 1.0, rewards)

        metrics = {
            "mean_pelvis_z": float(torch.mean(torch.where(finite_mask, pelvis_z, torch.zeros_like(pelvis_z))).item()),
            "mean_pelvis_up": float(torch.mean(pelvis_up).item()),
            "collapsed_frac": float(torch.mean(collapsed.to(torch.float32)).item()),
            "nonfinite_count": int(torch.sum(~finite_mask).item()),
        }
        return rewards, terminated, truncated, metrics

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Advance all ``n_envs`` worlds by ``frame_skip`` physics substeps."""
        act_clamped = torch.clamp(actions.to(device=self.torch_device, dtype=torch.float32), 0.0, 1.0)
        self._ctrl_t[:, :ACTION_DIM] = act_clamped
        self._update_random_pushes()

        with wp.ScopedDevice(self.warp_device):
            if self._step_graph is not None:
                wp.capture_launch(self._step_graph)
            else:
                for _ in range(self.frame_skip):
                    mjw.step(self.m, self.d)
                mjw.subtree_vel(self.m, self.d)
            if self.warp_device.startswith("cuda"):
                wp.synchronize()

        self.step_counts += 1
        rewards, terminated, truncated, metrics = self._compute_rewards_and_dones(act_clamped)
        self.prev_action.copy_(act_clamped)

        dones = terminated | truncated
        if bool(torch.any(dones)):
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self._reset_indices(done_ids)

        obs = self.get_observations()
        return obs, rewards, terminated, truncated, metrics

    def check_overflow(self) -> dict[str, Any]:
        """Return MJWarp contact/constraint/buffer overflow status."""
        return check_overflow(self.d)

    def close(self) -> None:
        self._step_graph = None
