# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "stable-baselines3>=2.4,<3",
#   "numpy>=2.0,<3",
#   "torch>=2.3",
# ]
# ///
"""PEP 723 Stable-Baselines3 PPO training script for Anthro-01.

Runs cleanly on CPU (for short smoke checks) or CUDA GPUs (e.g., an RTX 3080
Laptop 16 GB VRAM workstation with ``--n-envs 8 --device cuda``). Tracks running
observation normalization via ``VecNormalize`` and exports self-contained
``humanoid-robotics/anthro-policy/1`` JSON policies plus deterministic 3-case
inference parity fixtures.

Example 2,000-step CPU smoke run::

    uv run --no-project rl/train_ppo.py \\
      --task stand_balance --timesteps 2000 --n-envs 1 --device cpu \\
      --seed 42 --net-arch 64,64 \\
      --export-policy robots/anthro-01/policies/smoke_untrained.json \\
      --export-parity-fixture robots/anthro-01/policies/smoke_untrained_parity_fixture.json \\
      --quality-label smoke_untrained
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.anthro_env import AnthroEnv, SUPPORTED_TASKS  # noqa: E402
from rl.export_policy import (  # noqa: E402
    DEFAULT_PHYSICS_XML_PATH,
    OBS_CLIP_DEFAULT,
    OBS_STD_FLOOR,
    build_parity_fixture,
    export_sb3_ppo_policy,
    infer_policy_numpy,
    infer_policy_stdlib,
    write_json_ascii,
)


class _EnvFactory:
    """Picklable environment factory for cross-platform ``SubprocVecEnv``."""

    def __init__(
        self,
        *,
        task: str,
        rank: int,
        seed: int,
        frame_skip: int,
        max_episode_steps: int,
        pelvis_weld_stand: bool,
        physics_xml_path: str,
    ) -> None:
        self.task = task
        self.rank = rank
        self.seed = seed
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.pelvis_weld_stand = pelvis_weld_stand
        self.physics_xml_path = physics_xml_path

    def __call__(self) -> Monitor:
        env = AnthroEnv(
            task=self.task,
            frame_skip=self.frame_skip,
            max_episode_steps=self.max_episode_steps,
            pelvis_weld_stand=self.pelvis_weld_stand,
            physics_xml_path=self.physics_xml_path,
        )
        env.reset(seed=self.seed + self.rank)
        return Monitor(env)


def _parse_net_arch(spec: str) -> list[int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--net-arch must list at least one hidden width")
    widths = [int(p) for p in parts]
    if any(w <= 0 for w in widths):
        raise argparse.ArgumentTypeError("--net-arch widths must be positive integers")
    return widths


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _choose_batch_size(rollout_buffer_size: int, requested: int) -> int:
    target = min(max(1, int(requested)), rollout_buffer_size)
    for candidate in range(target, 0, -1):
        if rollout_buffer_size % candidate == 0:
            return candidate
    return target


def _choose_n_steps(timesteps: int, n_envs: int, explicit_n_steps: int | None) -> int:
    if explicit_n_steps is not None:
        return max(16, int(explicit_n_steps))
    per_env = max(16, timesteps // max(1, n_envs))
    if per_env >= 2048:
        return 2048
    if per_env >= 500:
        return 500
    return per_env


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Anthro-01 musculoskeletal policy with PPO (Stable-Baselines3)."
    )
    parser.add_argument(
        "--task",
        choices=SUPPORTED_TASKS,
        default="stand_balance",
        help="RL task to train (default: stand_balance).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=2000,
        help="Total environment timesteps to train (default: 2000).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of parallel environments; uses SubprocVecEnv when > 1 (default: 1).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="PyTorch compute device (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master deterministic PRNG seed (default: 42).",
    )
    parser.add_argument(
        "--net-arch",
        type=_parse_net_arch,
        default=[64, 64],
        help="Comma-separated MLP hidden layer widths (default: 64,64).",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Rollout steps per env per PPO update (default: auto from timesteps/n-envs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="PPO minibatch size (default: 64).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="PPO Adam learning rate (default: 3e-4).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=5,
        help="MuJoCo physics substeps per control step (default: 5 -> dt_ctrl=0.01s).",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=500,
        help="Maximum control steps per episode before truncation (default: 500).",
    )
    parser.add_argument(
        "--pelvis-weld-stand",
        action="store_true",
        help="Weld pelvis to world at standing pose for rapid upper-body/bench tests.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for periodic SB3 checkpoints and VecNormalize stats.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=50000,
        help="Total timesteps between periodic checkpoints (default: 50000).",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Optional path to save final SB3 .zip model and sibling .vecnorm.pkl.",
    )
    parser.add_argument(
        "--export-policy",
        type=Path,
        default=None,
        help="Optional path to export humanoid-robotics/anthro-policy/1 JSON.",
    )
    parser.add_argument(
        "--export-parity-fixture",
        type=Path,
        default=None,
        help="Optional path to export 3-case deterministic parity fixture JSON.",
    )
    parser.add_argument(
        "--quality-label",
        type=str,
        default="smoke_untrained",
        help="Quality label recorded in exported JSON (default: smoke_untrained).",
    )
    parser.add_argument(
        "--physics-xml",
        type=Path,
        default=DEFAULT_PHYSICS_XML_PATH,
        help="Path to robots/anthro-01/model/anthro01_physics.xml.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.timesteps < 1:
        raise ValueError("--timesteps must be >= 1")
    if args.n_envs < 1:
        raise ValueError("--n-envs must be >= 1")
    if args.export_parity_fixture is not None and args.export_policy is None:
        raise ValueError("--export-parity-fixture requires --export-policy")

    _seed_everything(args.seed)
    if args.device == "cpu" and args.n_envs == 1:
        torch.set_num_threads(1)

    physics_xml_str = str(args.physics_xml.resolve())
    factories = [
        _EnvFactory(
            task=args.task,
            rank=rank,
            seed=args.seed,
            frame_skip=args.frame_skip,
            max_episode_steps=args.max_episode_steps,
            pelvis_weld_stand=args.pelvis_weld_stand,
            physics_xml_path=physics_xml_str,
        )
        for rank in range(args.n_envs)
    ]

    if args.n_envs > 1:
        raw_vec = SubprocVecEnv(factories, start_method="spawn")
    else:
        raw_vec = DummyVecEnv(factories)

    vec_env = VecNormalize(
        raw_vec,
        norm_obs=True,
        norm_reward=True,
        clip_obs=OBS_CLIP_DEFAULT,
        epsilon=1e-8,
    )

    n_steps = _choose_n_steps(args.timesteps, args.n_envs, args.n_steps)
    rollout_buffer_size = n_steps * args.n_envs
    batch_size = _choose_batch_size(rollout_buffer_size, args.batch_size)

    policy_kwargs: dict[str, Any] = {
        "net_arch": {"pi": list(args.net_arch), "vf": list(args.net_arch)},
        "activation_fn": torch.nn.Tanh,
    }

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=args.learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    callbacks = []
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        save_freq = max(1, int(args.checkpoint_freq) // args.n_envs)
        callbacks.append(
            CheckpointCallback(
                save_freq=save_freq,
                save_path=str(args.checkpoint_dir),
                name_prefix=f"anthro01_{args.task}",
                save_vecnormalize=True,
            )
        )

    t0 = time.perf_counter()
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks if callbacks else None,
        progress_bar=False,
    )
    elapsed = time.perf_counter() - t0
    actual_steps = int(model.num_timesteps)

    if args.save_model is not None:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.save_model))
        vecnorm_path = args.save_model.with_suffix(".vecnorm.pkl")
        vec_env.save(str(vecnorm_path))
        print(f"Saved SB3 model to {args.save_model} and VecNormalize to {vecnorm_path}")

    if args.export_policy is not None:
        obs_mean = vec_env.obs_rms.mean.astype(np.float32).tolist()
        obs_std = np.maximum(
            np.sqrt(vec_env.obs_rms.var + vec_env.epsilon),
            OBS_STD_FLOOR,
        ).astype(np.float32).tolist()

        policy_dict = export_sb3_ppo_policy(
            model,
            obs_mean=obs_mean,
            obs_std=obs_std,
            task=args.task,
            quality=args.quality_label,
            training_steps=actual_steps,
            seed=args.seed,
            physics_xml_path=args.physics_xml,
            obs_clip=float(vec_env.clip_obs),
            output_path=args.export_policy,
        )
        policy_bytes = args.export_policy.stat().st_size
        print(
            f"Exported policy JSON: {args.export_policy} "
            f"({policy_bytes} bytes, quality={policy_dict['quality']}, "
            f"training_steps={actual_steps})"
        )

        if args.export_parity_fixture is not None:
            fixture = build_parity_fixture(
                policy_dict,
                policy_file=args.export_policy.name,
                seed=args.seed,
            )
            # Cross-verify stdlib vs numpy parity on all 3 fixture cases.
            max_np_err = 0.0
            for case in fixture["cases"]:
                stdlib_out = infer_policy_stdlib(policy_dict, case["obs"])
                numpy_out = infer_policy_numpy(policy_dict, case["obs"])
                err = float(
                    np.max(
                        np.abs(
                            np.asarray(stdlib_out, dtype=np.float64)
                            - numpy_out.astype(np.float64)
                        )
                    )
                )
                max_np_err = max(max_np_err, err)
            if max_np_err > 1e-5:
                raise RuntimeError(
                    f"Parity fixture stdlib vs numpy error too large: {max_np_err:.3e}"
                )
            write_json_ascii(args.export_parity_fixture, fixture)
            print(
                f"Exported parity fixture: {args.export_parity_fixture} "
                f"({args.export_parity_fixture.stat().st_size} bytes, "
                f"max_stdlib_vs_numpy_err={max_np_err:.3e})"
            )

    sps = actual_steps / max(elapsed, 1e-6)
    print(
        f"Training complete: task={args.task}, timesteps={actual_steps}, "
        f"device={model.device}, elapsed={elapsed:.2f}s ({sps:.1f} steps/s)"
    )
    vec_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
