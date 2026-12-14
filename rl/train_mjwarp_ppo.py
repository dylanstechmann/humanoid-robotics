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
"""Zero-copy GPU PPO trainer on ``AnthroMJWarpVecEnv`` (Milestone 20 Track C).

Trains 416-muscle policies for Anthro-01 directly on ``mujoco_warp 4.1.0``
batched GPU tensors (``wp.to_torch``) with optional warm-start from any
``humanoid-robotics/anthro-policy/1`` JSON policy (e.g. DAgger-distilled QP
standing or stepping policies), critic warmup updates, optional action-anchor
regularization, wall-clock checkpointing for Colab sessions, and direct export
to pure-ASCII ``humanoid-robotics/anthro-policy/1`` JSON + 3-case parity
fixtures.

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

import numpy as np
import torch
from torch.distributions import Normal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import decoupled_actor as da  # noqa: E402
from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    DEFAULT_PHYSICS_XML_PATH,
    OBS_CLIP_DEFAULT,
    OBS_DIM,
    OBS_STD_FLOOR,
    build_parity_fixture,
    build_policy_dict,
    compute_file_sha256,
    encode_f32_b64,
    infer_policy_numpy,
    infer_policy_stdlib,
    validate_policy_dict,
    write_json_ascii,
)
from rl.mjwarp_vec_env import (  # noqa: E402
    AnthroMJWarpVecEnv,
    SUPPORTED_MJWARP_TASKS,
)


class RunningObsNorm:
    """Device-resident running observation normalizer matching VecNormalize."""

    def __init__(
        self,
        obs_dim: int,
        *,
        device: torch.device,
        clip_obs: float = OBS_CLIP_DEFAULT,
        epsilon: float = 1e-8,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.device = device
        self.clip_obs = float(clip_obs)
        self.epsilon = float(epsilon)
        self.mean = torch.zeros(self.obs_dim, dtype=torch.float64, device=device)
        self.var = torch.ones(self.obs_dim, dtype=torch.float64, device=device)
        self.count: float = 1e-4

    def load_from_policy(self, policy_dict: dict[str, Any]) -> None:
        mean_np = np.asarray(policy_dict["obs_mean"], dtype=np.float64)
        std_np = np.maximum(
            np.asarray(policy_dict["obs_std"], dtype=np.float64),
            float(OBS_STD_FLOOR),
        )
        self.mean = torch.from_numpy(mean_np).to(device=self.device, dtype=torch.float64)
        self.var = torch.from_numpy(
            np.maximum(std_np * std_np - self.epsilon, 1e-12)
        ).to(device=self.device, dtype=torch.float64)
        self.count = 1e4
        self.clip_obs = float(policy_dict["obs_clip"])

    def update(self, batch: torch.Tensor) -> None:
        x = batch.to(dtype=torch.float64)
        batch_count = float(x.shape[0])
        if batch_count <= 0:
            return
        batch_mean = torch.mean(x, dim=0)
        batch_var = torch.var(x, dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = torch.clamp(m2 / tot_count, min=1e-12)
        self.count = tot_count

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        mean_f = self.mean.to(dtype=torch.float32)
        std_f = torch.clamp(
            torch.sqrt(self.var + self.epsilon).to(dtype=torch.float32),
            min=float(OBS_STD_FLOOR),
        )
        return torch.clamp((obs - mean_f) / std_f, -self.clip_obs, self.clip_obs)

    def export_stats(self) -> tuple[list[float], list[float]]:
        mean_list = self.mean.detach().cpu().to(torch.float32).tolist()
        std_t = torch.clamp(
            torch.sqrt(self.var + self.epsilon).to(torch.float32),
            min=float(OBS_STD_FLOOR),
        )
        return mean_list, std_t.detach().cpu().tolist()


class AnthroActorCritic(torch.nn.Module):
    """Tanh/ReLU MLP Actor-Critic matching ``humanoid-robotics/anthro-policy/1``."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        *,
        activation: str = "tanh",
        init_log_std: float = -1.5,
        arch: str = "mlp",
        physics_xml_path: Path = DEFAULT_PHYSICS_XML_PATH,
    ) -> None:
        super().__init__()
        if activation not in ("tanh", "relu"):
            raise ValueError(f"Unsupported activation {activation!r}")
        if arch not in ("mlp", "decoupled"):
            raise ValueError(f"Unsupported arch {arch!r}")
        self.activation_name = activation
        self.arch = str(arch)
        act_cls = torch.nn.Tanh if activation == "tanh" else torch.nn.ReLU

        def _build_mlp(out_dim: int, out_gain: float, out_bias: float) -> torch.nn.Sequential:
            mods: list[torch.nn.Module] = []
            prev = obs_dim
            for h in hidden_dims:
                lin = torch.nn.Linear(prev, h)
                torch.nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
                torch.nn.init.zeros_(lin.bias)
                mods.append(lin)
                mods.append(act_cls())
                prev = h
            head = torch.nn.Linear(prev, out_dim)
            torch.nn.init.orthogonal_(head.weight, gain=out_gain)
            torch.nn.init.constant_(head.bias, out_bias)
            mods.append(head)
            return torch.nn.Sequential(*mods)

        if self.arch == "decoupled":
            h0 = int(hidden_dims[0]) // 2 if len(hidden_dims) >= 1 and int(hidden_dims[0]) >= 64 else 160
            h1 = int(hidden_dims[1]) // 2 if len(hidden_dims) >= 2 and int(hidden_dims[1]) >= 64 else h0
            self.actor: torch.nn.Module = da.build_torch_decoupled_actor(
                obs_dim,
                bal_hidden=(h0, h1),
                man_hidden=(h0, h1),
                activation=activation,
                physics_xml_path=physics_xml_path,
            )
        else:
            self.actor = _build_mlp(action_dim, 0.05, 0.05)
        self.critic = _build_mlp(1, 1.0, 0.0)
        self.log_std = torch.nn.Parameter(
            torch.full((action_dim,), float(init_log_std), dtype=torch.float32)
        )

    def actor_mean(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.actor(obs_norm)

    def value(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_norm).squeeze(-1)

    def get_action_and_value(
        self, obs_norm: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs_norm)
        std = torch.exp(torch.clamp(self.log_std, -5.0, 1.0)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.critic(obs_norm).squeeze(-1)
        return action, log_prob, entropy, val, mean

    def load_actor_from_policy(
        self, policy_dict: dict[str, Any], *, init_log_std: float
    ) -> None:
        layers = policy_dict["layers"]
        if self.arch == "decoupled":
            self.actor.load_from_policy_layers(layers)  # type: ignore[operator]
            with torch.no_grad():
                self.log_std.data.fill_(float(init_log_std))
            return
        linears = [m for m in self.actor if isinstance(m, torch.nn.Linear)]
        if len(linears) != len(layers):
            raise ValueError(
                f"Actor linear count ({len(linears)}) != policy JSON layers ({len(layers)})"
            )
        device = next(self.parameters()).device
        with torch.no_grad():
            for lin, spec in zip(linears, layers, strict=True):
                in_dim = int(spec["in_dim"])
                out_dim = int(spec["out_dim"])
                w_raw = base64.b64decode(spec["weight_f32_b64"].encode("ascii"), validate=True)
                b_raw = base64.b64decode(spec["bias_f32_b64"].encode("ascii"), validate=True)
                w_arr = np.frombuffer(w_raw, dtype="<f4").reshape(out_dim, in_dim).copy()
                b_arr = np.frombuffer(b_raw, dtype="<f4").reshape(out_dim).copy()
                if tuple(lin.weight.shape) != (out_dim, in_dim):
                    raise ValueError(
                        f"Layer shape mismatch: expected {tuple(lin.weight.shape)}, got {(out_dim, in_dim)}"
                    )
                lin.weight.copy_(torch.from_numpy(w_arr).to(device=device, dtype=lin.weight.dtype))
                lin.bias.copy_(torch.from_numpy(b_arr).to(device=device, dtype=lin.bias.dtype))
            self.log_std.data.fill_(float(init_log_std))

    def to_policy_layers(self) -> list[dict[str, Any]]:
        if self.arch == "decoupled":
            return list(self.actor.to_policy_layers())  # type: ignore[operator]
        linears = [m for m in self.actor if isinstance(m, torch.nn.Linear)]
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
                    "activation": "linear" if is_last else self.activation_name,
                    "weight_f32_b64": encode_f32_b64(w.reshape(-1).tolist()),
                    "bias_f32_b64": encode_f32_b64(b.reshape(-1).tolist()),
                }
            )
        return layers


def _infer_arch_from_policy(policy_dict: dict[str, Any]) -> tuple[list[int], str]:
    layers = policy_dict["layers"]
    if len(layers) < 2:
        raise ValueError("Policy must have at least one hidden layer and output layer")
    widths = [int(layer["out_dim"]) for layer in layers[:-1]]
    acts = {str(layer["activation"]) for layer in layers[:-1]}
    if len(acts) != 1:
        raise ValueError(f"Expected uniform hidden activation, got {sorted(acts)!r}")
    return widths, next(iter(acts))


def _export_actor_policy(
    agent: AnthroActorCritic,
    obs_norm: RunningObsNorm,
    *,
    task: str,
    quality: str,
    training_steps: int,
    seed: int,
    physics_xml_path: Path,
    out_policy_path: Path,
    out_parity_fixture_path: Path | None = None,
) -> tuple[dict[str, Any], float]:
    obs_mean, obs_std = obs_norm.export_stats()
    export_task = "stand_balance" if task == "stand_balance" else "track_reference_gait"
    policy_dict = build_policy_dict(
        layers=agent.to_policy_layers(),
        obs_mean=obs_mean,
        obs_std=obs_std,
        task=export_task,
        quality=quality,
        training_steps=training_steps,
        seed=seed,
        physics_xml_sha256=compute_file_sha256(physics_xml_path),
        obs_clip=obs_norm.clip_obs,
    )
    write_json_ascii(out_policy_path, policy_dict)
    max_err = 0.0
    if out_parity_fixture_path is not None:
        fixture = build_parity_fixture(
            policy_dict,
            policy_file=out_policy_path.name,
            seed=seed,
        )
        for case in fixture["cases"]:
            s_out = np.asarray(infer_policy_stdlib(policy_dict, case["obs"]), dtype=np.float64)
            n_out = infer_policy_numpy(policy_dict, case["obs"]).astype(np.float64)
            max_err = max(max_err, float(np.max(np.abs(s_out - n_out))))
        if max_err > 1e-5:
            raise RuntimeError(f"Policy stdlib vs numpy parity error too large: {max_err:.3e}")
        write_json_ascii(out_parity_fixture_path, fixture)
    return policy_dict, max_err


def train_mjwarp_ppo(
    *,
    task: str = "stand_balance",
    n_envs: int = 64,
    total_timesteps: int = 262144,
    rollout_steps: int = 32,
    num_minibatches: int = 8,
    update_epochs: int = 4,
    learning_rate: float = 1e-4,
    lr_end: float = 2e-5,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.15,
    vf_coef: float = 0.5,
    ent_coef: float = 1e-4,
    max_grad_norm: float = 1.0,
    anchor_coef: float = 0.0,
    target_kl: float | None = 0.5,
    net_arch: list[int] | None = None,
    arch: str = "mlp",
    init_from_policy: Path | None = None,
    init_log_std: float = -2.5,
    critic_warmup_updates: int | None = None,
    freeze_obs_norm: bool = False,
    frame_skip: int = 5,
    max_episode_steps: int = 1000,
    reset_noise_scale: float = 0.006,
    effort_weight: float = 0.05,
    smooth_weight: float = 0.02,
    push_max_n: float = 0.0,
    gravity_g: float = 1.0,
    covering: str = "none",
    gait_period_s: float = 3.4,
    target_fwd_speed_mps: float = 0.14,
    nconmax: int = 64,
    njmax: int = 512,
    use_cuda_graph: bool = True,
    device: str = "auto",
    seed: int = 42,
    quality_label: str = "trained_colab_cuda",
    max_wall_minutes: float = 42.0,
    checkpoint_dir: Path | None = None,
    checkpoint_every_updates: int = 25,
    physics_xml_path: Path = DEFAULT_PHYSICS_XML_PATH,
    export_policy_path: Path | None = None,
    export_parity_fixture_path: Path | None = None,
    out_metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Run zero-copy GPU PPO training on ``AnthroMJWarpVecEnv``."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    init_policy_dict: dict[str, Any] | None = None
    activation = "tanh"
    if init_from_policy is not None:
        init_policy_dict = json.loads(Path(init_from_policy).read_text(encoding="utf-8"))
        validate_policy_dict(init_policy_dict)
        inferred_arch, activation = _infer_arch_from_policy(init_policy_dict)
        if net_arch is not None and list(net_arch) != inferred_arch:
            raise ValueError(
                f"--net-arch {net_arch} does not match --init-from-policy widths {inferred_arch}"
            )
        resolved_arch = inferred_arch
        warmup_updates = 5 if critic_warmup_updates is None else int(critic_warmup_updates)
    else:
        resolved_arch = list(net_arch) if net_arch is not None else [128, 128]
        warmup_updates = 0 if critic_warmup_updates is None else int(critic_warmup_updates)

    env = AnthroMJWarpVecEnv(
        n_envs=n_envs,
        task=task,
        device=device,
        frame_skip=frame_skip,
        max_episode_steps=max_episode_steps,
        reset_noise_scale=reset_noise_scale,
        effort_weight=effort_weight,
        smooth_weight=smooth_weight,
        gait_period_s=gait_period_s,
        target_fwd_speed_mps=target_fwd_speed_mps,
        push_max_n=push_max_n,
        gravity_g=gravity_g,
        covering=covering,
        nconmax=nconmax,
        njmax=njmax,
        use_cuda_graph=use_cuda_graph,
        seed=seed,
        physics_xml_path=physics_xml_path,
    )
    t_dev = env.torch_device

    obs_norm = RunningObsNorm(OBS_DIM, device=t_dev)
    agent = AnthroActorCritic(
        OBS_DIM,
        ACTION_DIM,
        resolved_arch,
        activation=activation,
        init_log_std=init_log_std,
        arch=arch,
        physics_xml_path=physics_xml_path,
    ).to(t_dev)

    anchor_actor: AnthroActorCritic | None = None
    if init_policy_dict is not None:
        obs_norm.load_from_policy(init_policy_dict)
        agent.load_actor_from_policy(init_policy_dict, init_log_std=init_log_std)
        if anchor_coef > 0.0:
            anchor_actor = AnthroActorCritic(
                OBS_DIM,
                ACTION_DIM,
                resolved_arch,
                activation=activation,
                init_log_std=init_log_std,
                arch=arch,
                physics_xml_path=physics_xml_path,
            ).to(t_dev)
            anchor_actor.load_actor_from_policy(init_policy_dict, init_log_std=init_log_std)
            for p in anchor_actor.parameters():
                p.requires_grad_(False)
            anchor_actor.eval()

    actor_params = list(agent.actor.parameters()) + [agent.log_std]
    critic_params = list(agent.critic.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": actor_params, "lr": float(learning_rate)},
            {"params": critic_params, "lr": float(learning_rate) * 3.0},
        ],
        eps=1e-5,
    )

    batch_size = int(n_envs) * int(rollout_steps)
    num_updates = max(1, int(math.ceil(float(total_timesteps) / float(batch_size))))
    mb_size = max(1, batch_size // max(1, int(num_minibatches)))

    obs_buf = torch.zeros((rollout_steps, n_envs, OBS_DIM), dtype=torch.float32, device=t_dev)
    act_buf = torch.zeros((rollout_steps, n_envs, ACTION_DIM), dtype=torch.float32, device=t_dev)
    logp_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=t_dev)
    rew_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=t_dev)
    term_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=t_dev)
    done_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=t_dev)
    val_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=t_dev)

    next_obs = env.reset()
    if init_policy_dict is None and not freeze_obs_norm:
        obs_norm.update(next_obs)

    global_step = 0
    t_start = time.perf_counter()
    wall_limit_s = max(10.0, float(max_wall_minutes) * 60.0)
    history: list[dict[str, Any]] = []
    best_reward_mean = -1e18
    best_actor_state: dict[str, torch.Tensor] | None = None

    try:
        for upd in range(1, num_updates + 1):
            frac = float(upd - 1) / float(max(1, num_updates))
            cur_lr = float(learning_rate) + frac * (float(lr_end) - float(learning_rate))
            is_critic_warmup = upd <= warmup_updates
            optimizer.param_groups[0]["lr"] = 0.0 if is_critic_warmup else cur_lr
            optimizer.param_groups[1]["lr"] = cur_lr * 3.0

            t_u0 = time.perf_counter()
            ep_collapses = 0.0
            ep_pelvis_z = 0.0

            with torch.no_grad():
                for step_t in range(rollout_steps):
                    obs_n = obs_norm.normalize(next_obs)
                    obs_buf[step_t] = obs_n
                    action, logp, _, val, _ = agent.get_action_and_value(obs_n)
                    act_buf[step_t] = action
                    logp_buf[step_t] = logp
                    val_buf[step_t] = val

                    next_obs, rewards, terminated, truncated, step_metrics = env.step(action)
                    if not freeze_obs_norm:
                        obs_norm.update(next_obs)
                    rew_buf[step_t] = rewards
                    term_buf[step_t] = terminated.to(torch.float32)
                    done_buf[step_t] = (terminated | truncated).to(torch.float32)
                    ep_collapses += float(step_metrics["collapsed_frac"])
                    ep_pelvis_z += float(step_metrics["mean_pelvis_z"])
                    global_step += n_envs

                next_val = agent.value(obs_norm.normalize(next_obs))
                advantages = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(n_envs, dtype=torch.float32, device=t_dev)
                for step_t in reversed(range(rollout_steps)):
                    if step_t == rollout_steps - 1:
                        next_nonterminal = 1.0 - term_buf[step_t]
                        next_continue = 1.0 - done_buf[step_t]
                        next_values = next_val
                    else:
                        next_nonterminal = 1.0 - term_buf[step_t]
                        next_continue = 1.0 - done_buf[step_t]
                        next_values = val_buf[step_t + 1]
                    delta = (
                        rew_buf[step_t]
                        + gamma * next_values * next_nonterminal
                        - val_buf[step_t]
                    )
                    last_gae = delta + gamma * gae_lambda * next_continue * last_gae
                    advantages[step_t] = last_gae
                returns = advantages + val_buf

            b_obs = obs_buf.reshape(-1, OBS_DIM)
            b_act = act_buf.reshape(-1, ACTION_DIM)
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            last_pg = 0.0
            last_vf = 0.0
            last_kl = 0.0
            kl_stopped = False
            for _ in range(int(update_epochs)):
                if kl_stopped:
                    break
                perm = torch.randperm(batch_size, device=t_dev)
                for start in range(0, batch_size, mb_size):
                    mb_idx = perm[start : start + mb_size]
                    _, new_logp, ent, new_val, new_mean = agent.get_action_and_value(
                        b_obs[mb_idx], b_act[mb_idx]
                    )
                    log_ratio = torch.clamp(new_logp - b_logp[mb_idx], -20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = float(torch.mean((ratio - 1.0) - log_ratio).item())
                        last_kl = approx_kl
                    if (
                        (not is_critic_warmup)
                        and target_kl is not None
                        and float(target_kl) > 0.0
                        and approx_kl > 1.5 * float(target_kl)
                    ):
                        kl_stopped = True
                        break

                    mb_adv = b_adv[mb_idx]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    vf_loss = 0.5 * torch.mean((new_val - b_ret[mb_idx]) ** 2)
                    ent_loss = ent.mean()

                    if is_critic_warmup:
                        loss = vf_loss
                    else:
                        loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_loss
                        if anchor_actor is not None and anchor_coef > 0.0:
                            with torch.no_grad():
                                ref_mean = anchor_actor.actor_mean(b_obs[mb_idx])
                            loss = loss + float(anchor_coef) * torch.mean(
                                (new_mean - ref_mean) ** 2
                            )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()
                    last_pg = float(pg_loss.detach().cpu().item())
                    last_vf = float(vf_loss.detach().cpu().item())

            upd_s = max(time.perf_counter() - t_u0, 1e-9)
            rew_mean = float(rew_buf.mean().item())
            mean_z = ep_pelvis_z / float(rollout_steps)
            col_frac = ep_collapses / float(rollout_steps)
            env_sps = float(batch_size) / upd_s
            phys_sps = env_sps * float(frame_skip)

            if (not is_critic_warmup) and rew_mean >= best_reward_mean:
                best_reward_mean = rew_mean
                best_actor_state = {
                    k: v.detach().cpu().clone() for k, v in agent.state_dict().items()
                }

            row = {
                "update": int(upd),
                "global_step": int(global_step),
                "mean_step_reward": round(rew_mean, 4),
                "mean_pelvis_z_m": round(mean_z, 4),
                "collapsed_frac": round(col_frac, 4),
                "pg_loss": round(last_pg, 5),
                "vf_loss": round(last_vf, 5),
                "approx_kl": round(last_kl, 5),
                "std_mean": round(float(torch.exp(agent.log_std).mean().item()), 4),
                "control_sps": round(env_sps, 1),
                "physics_sps": round(phys_sps, 1),
                "critic_warmup": bool(is_critic_warmup),
            }
            history.append(row)
            if upd == 1 or upd % max(1, num_updates // 20) == 0 or upd == num_updates:
                print(
                    f"[MJWarp PPO {upd:4d}/{num_updates}] steps={global_step:8d} "
                    f"rew={rew_mean:+.3f} pel_z={mean_z:.3f}m col={col_frac:.3f} "
                    f"vf={last_vf:.3f} kl={last_kl:.4f} std={row['std_mean']:.3f} "
                    f"sps={env_sps:.0f} ctrl/s ({phys_sps:.0f} phys/s)",
                    flush=True,
                )

            if (
                checkpoint_dir is not None
                and checkpoint_every_updates > 0
                and upd % int(checkpoint_every_updates) == 0
            ):
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                ckpt_policy = checkpoint_dir / f"ckpt_{global_step}_steps.json"
                _export_actor_policy(
                    agent,
                    obs_norm,
                    task=task,
                    quality=quality_label,
                    training_steps=global_step,
                    seed=seed,
                    physics_xml_path=physics_xml_path,
                    out_policy_path=ckpt_policy,
                )

            if (time.perf_counter() - t_start) >= wall_limit_s:
                print(
                    f"Reached wall-clock budget ({max_wall_minutes:.1f} min) cleanly at update {upd}.",
                    flush=True,
                )
                break

        overflow = env.check_overflow()
        if best_actor_state is not None:
            agent.load_state_dict(
                {k: v.to(t_dev) for k, v in best_actor_state.items()}
            )

        max_parity_err = 0.0
        if export_policy_path is not None:
            _, max_parity_err = _export_actor_policy(
                agent,
                obs_norm,
                task=task,
                quality=quality_label,
                training_steps=global_step,
                seed=seed,
                physics_xml_path=physics_xml_path,
                out_policy_path=export_policy_path,
                out_parity_fixture_path=export_parity_fixture_path,
            )

        elapsed_s = max(time.perf_counter() - t_start, 1e-9)
        report = {
            "schema": "humanoid-robotics/anthro-mjwarp-ppo/1",
            "simulation_only": True,
            "physical_operation_authorized": False,
            "manufacturing_release": False,
            "task": task,
            "device": env.warp_device,
            "use_cuda_graph": bool(env.use_cuda_graph),
            "n_envs": int(n_envs),
            "rollout_steps": int(rollout_steps),
            "global_steps": int(global_step),
            "net_arch": resolved_arch,
            "quality": quality_label,
            "gravity_g": float(gravity_g),
            "covering": str(covering),
            "push_max_n": float(push_max_n),
            "elapsed_s": round(elapsed_s, 2),
            "mean_control_sps": round(float(global_step) / elapsed_s, 1),
            "mean_physics_sps": round(float(global_step * frame_skip) / elapsed_s, 1),
            "best_mean_step_reward": round(
                float(best_reward_mean if best_actor_state is not None else history[-1]["mean_step_reward"]),
                4,
            ),
            "overflow": overflow,
            "max_stdlib_vs_numpy_err": float(max_parity_err),
            "history_tail": history[-10:],
        }
        if out_metrics_path is not None:
            write_json_ascii(out_metrics_path, report)
        return report
    finally:
        env.close()


def _parse_net_arch(spec: str) -> list[int]:
    widths = [int(p.strip()) for p in spec.split(",") if p.strip()]
    if not widths or any(w <= 0 for w in widths):
        raise argparse.ArgumentTypeError("--net-arch must be positive comma-separated integers")
    return widths


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SUPPORTED_MJWARP_TASKS, default="stand_balance")
    parser.add_argument("--n-envs", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=262144)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-end", type=float, default=2e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.15)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=1e-4)
    parser.add_argument("--anchor-coef", type=float, default=0.0)
    parser.add_argument("--target-kl", type=float, default=0.5)
    parser.add_argument("--net-arch", type=_parse_net_arch, default=None)
    parser.add_argument("--init-from-policy", type=Path, default=None)
    parser.add_argument("--init-log-std", type=float, default=-2.5)
    parser.add_argument("--critic-warmup-updates", type=int, default=None)
    parser.add_argument("--freeze-obs-norm", action="store_true")
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--reset-noise-scale", type=float, default=0.006)
    parser.add_argument("--effort-weight", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.02)
    parser.add_argument("--push-max-n", type=float, default=0.0)
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--covering", type=str, default="none")
    parser.add_argument("--gait-period-s", type=float, default=3.4)
    parser.add_argument("--target-fwd-speed-mps", type=float, default=0.14)
    parser.add_argument("--nconmax", type=int, default=64)
    parser.add_argument("--njmax", type=int, default=512)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--arch", choices=("mlp", "decoupled"), default="mlp")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quality-label", type=str, default="trained_colab_cuda")
    parser.add_argument("--max-wall-minutes", type=float, default=42.0)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-every-updates", type=int, default=25)
    parser.add_argument("--physics-xml", type=Path, default=DEFAULT_PHYSICS_XML_PATH)
    parser.add_argument("--export-policy", type=Path, default=None)
    parser.add_argument("--export-parity-fixture", type=Path, default=None)
    parser.add_argument("--out-metrics", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = train_mjwarp_ppo(
        task=args.task,
        n_envs=args.n_envs,
        total_timesteps=args.timesteps,
        rollout_steps=args.rollout_steps,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        learning_rate=args.learning_rate,
        lr_end=args.lr_end,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        anchor_coef=args.anchor_coef,
        target_kl=args.target_kl if args.target_kl > 0.0 else None,
        net_arch=args.net_arch,
        arch=args.arch,
        init_from_policy=args.init_from_policy,
        init_log_std=args.init_log_std,
        critic_warmup_updates=args.critic_warmup_updates,
        freeze_obs_norm=args.freeze_obs_norm,
        frame_skip=args.frame_skip,
        max_episode_steps=args.max_episode_steps,
        reset_noise_scale=args.reset_noise_scale,
        effort_weight=args.effort_weight,
        smooth_weight=args.smooth_weight,
        push_max_n=args.push_max_n,
        gravity_g=args.gravity_g,
        covering=args.covering,
        gait_period_s=args.gait_period_s,
        target_fwd_speed_mps=args.target_fwd_speed_mps,
        nconmax=args.nconmax,
        njmax=args.njmax,
        use_cuda_graph=not args.no_cuda_graph,
        device=args.device,
        seed=args.seed,
        quality_label=args.quality_label,
        max_wall_minutes=args.max_wall_minutes,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every_updates=args.checkpoint_every_updates,
        physics_xml_path=args.physics_xml,
        export_policy_path=args.export_policy,
        export_parity_fixture_path=args.export_parity_fixture,
        out_metrics_path=args.out_metrics,
    )
    print(
        json.dumps(
            {
                "schema": report["schema"],
                "task": report["task"],
                "device": report["device"],
                "global_steps": report["global_steps"],
                "mean_control_sps": report["mean_control_sps"],
                "mean_physics_sps": report["mean_physics_sps"],
                "best_mean_step_reward": report["best_mean_step_reward"],
                "overflow_bits": report["overflow"]["overflow_bits"],
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
