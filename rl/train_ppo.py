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
import base64
import json
import math
from pathlib import Path
import random
import re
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

from rl.anthro_env import (  # noqa: E402
    AnthroEnv,
    SUPPORTED_TASKS,
    parse_imitation_weights_spec,
)
from rl.export_policy import (  # noqa: E402
    DEFAULT_PHYSICS_XML_PATH,
    OBS_CLIP_DEFAULT,
    OBS_STD_FLOOR,
    build_parity_fixture,
    export_sb3_ppo_policy,
    infer_policy_numpy,
    infer_policy_stdlib,
    validate_policy_dict,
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
        imitation_group_weights: dict[str, float] | None = None,
    ) -> None:
        self.task = task
        self.rank = rank
        self.seed = seed
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.pelvis_weld_stand = pelvis_weld_stand
        self.physics_xml_path = physics_xml_path
        self.imitation_group_weights = imitation_group_weights

    def __call__(self) -> Monitor:
        env = AnthroEnv(
            task=self.task,
            frame_skip=self.frame_skip,
            max_episode_steps=self.max_episode_steps,
            pelvis_weld_stand=self.pelvis_weld_stand,
            imitation_group_weights=self.imitation_group_weights,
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


_CHECKPOINT_STEPS_RE = re.compile(r"^(?P<prefix>.+)_(?P<steps>\d+_steps)$")
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_BATCH_SIZE = 64


def find_paired_vecnorm(resume_model: Path) -> Path | None:
    """Locate a paired VecNormalize ``.pkl`` file next to ``resume_model``.

    Supports both ``--save-model`` siblings (``<stem>.vecnorm.pkl``) and SB3
    ``CheckpointCallback(save_vecnormalize=True)`` naming
    (``<prefix>_vecnormalize_<N>_steps.pkl``).
    """
    sibling_vn = resume_model.with_suffix(".vecnorm.pkl")
    if sibling_vn.is_file():
        return sibling_vn
    match = _CHECKPOINT_STEPS_RE.match(resume_model.stem)
    if match is not None:
        ckpt_vn = (
            resume_model.parent
            / f"{match.group('prefix')}_vecnormalize_{match.group('steps')}.pkl"
        )
        if ckpt_vn.is_file():
            return ckpt_vn
    return None


def _infer_policy_arch_and_activation(
    policy_dict: dict[str, Any],
) -> tuple[list[int], type[torch.nn.Module]]:
    """Infer hidden layer widths and PyTorch activation class from a policy JSON."""
    layers = policy_dict["layers"]
    if len(layers) < 2:
        raise ValueError("Warm-start policy must have at least one hidden layer and action_out")
    if str(layers[-1]["activation"]) != "linear":
        raise ValueError(
            f"Warm-start policy final layer must use linear activation, got {layers[-1]['activation']!r}"
        )
    hidden_layers = layers[:-1]
    widths: list[int] = []
    act_names: set[str] = set()
    for layer in hidden_layers:
        widths.append(int(layer["out_dim"]))
        act_names.add(str(layer["activation"]))
    if len(act_names) != 1:
        raise ValueError(
            f"SB3 MlpPolicy requires a uniform hidden activation, got {sorted(act_names)!r}"
        )
    act_name = next(iter(act_names))
    if act_name == "tanh":
        act_cls: type[torch.nn.Module] = torch.nn.Tanh
    elif act_name == "relu":
        act_cls = torch.nn.ReLU
    else:
        raise ValueError(
            f"Unsupported hidden activation {act_name!r} for SB3 warm-start"
        )
    return widths, act_cls


def _load_policy_weights_into_sb3(
    sb3_model: PPO,
    vec_env: VecNormalize,
    policy_dict: dict[str, Any],
    *,
    init_log_std: float,
) -> None:
    """Warm-start SB3 PPO actor weights, VecNormalize obs_rms, and log_std from JSON."""
    obs_mean = np.asarray(policy_dict["obs_mean"], dtype=np.float64)
    obs_std = np.maximum(
        np.asarray(policy_dict["obs_std"], dtype=np.float64),
        float(OBS_STD_FLOOR),
    )
    vec_env.obs_rms.mean[:] = obs_mean
    vec_env.obs_rms.var[:] = np.maximum(obs_std * obs_std - float(vec_env.epsilon), 1e-12)
    vec_env.obs_rms.count = 1e4
    vec_env.clip_obs = float(policy_dict["obs_clip"])

    layers = policy_dict["layers"]
    hidden_linears = [
        mod
        for mod in sb3_model.policy.mlp_extractor.policy_net
        if isinstance(mod, torch.nn.Linear)
    ]
    if len(hidden_linears) != len(layers) - 1:
        raise ValueError(
            f"Policy hidden layer count mismatch: SB3 has {len(hidden_linears)}, "
            f"JSON has {len(layers) - 1}"
        )

    device = sb3_model.device
    with torch.no_grad():
        for lin_mod, layer_spec in zip(hidden_linears, layers[:-1], strict=True):
            in_dim = int(layer_spec["in_dim"])
            out_dim = int(layer_spec["out_dim"])
            w_raw = base64.b64decode(layer_spec["weight_f32_b64"].encode("ascii"), validate=True)
            b_raw = base64.b64decode(layer_spec["bias_f32_b64"].encode("ascii"), validate=True)
            w_arr = np.frombuffer(w_raw, dtype="<f4").reshape(out_dim, in_dim).copy()
            b_arr = np.frombuffer(b_raw, dtype="<f4").reshape(out_dim).copy()
            if tuple(lin_mod.weight.shape) != (out_dim, in_dim):
                raise ValueError(
                    f"Weight shape mismatch on {layer_spec['name']}: "
                    f"expected {tuple(lin_mod.weight.shape)}, got {(out_dim, in_dim)}"
                )
            lin_mod.weight.copy_(torch.from_numpy(w_arr).to(device=device, dtype=lin_mod.weight.dtype))
            lin_mod.bias.copy_(torch.from_numpy(b_arr).to(device=device, dtype=lin_mod.bias.dtype))

        out_spec = layers[-1]
        a_in = int(out_spec["in_dim"])
        a_out = int(out_spec["out_dim"])
        aw_raw = base64.b64decode(out_spec["weight_f32_b64"].encode("ascii"), validate=True)
        ab_raw = base64.b64decode(out_spec["bias_f32_b64"].encode("ascii"), validate=True)
        aw_arr = np.frombuffer(aw_raw, dtype="<f4").reshape(a_out, a_in).copy()
        ab_arr = np.frombuffer(ab_raw, dtype="<f4").reshape(a_out).copy()
        action_net = sb3_model.policy.action_net
        if not isinstance(action_net, torch.nn.Linear) or tuple(action_net.weight.shape) != (a_out, a_in):
            raise ValueError("SB3 action_net shape mismatch with warm-start JSON policy")
        action_net.weight.copy_(torch.from_numpy(aw_arr).to(device=device, dtype=action_net.weight.dtype))
        action_net.bias.copy_(torch.from_numpy(ab_arr).to(device=device, dtype=action_net.bias.dtype))

        if hasattr(sb3_model.policy, "log_std") and sb3_model.policy.log_std is not None:
            sb3_model.policy.log_std.data.fill_(float(init_log_std))


def _choose_n_steps(timesteps: int, n_envs: int, explicit_n_steps: int | None) -> int:
    if explicit_n_steps is not None:
        return max(1, int(explicit_n_steps))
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
        default=None,
        help="Comma-separated MLP hidden layer widths (default: 64,64; inferred when --init-from-policy is set).",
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
        default=None,
        help="PPO minibatch size (default: 64; preserves checkpoint value on --resume-model when omitted).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="PPO Adam learning rate (default: 3e-4; preserves checkpoint value on --resume-model when omitted).",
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
        "--imitation-weights",
        type=str,
        default="default",
        help=(
            "Joint-group imitation MSE weights for track_reference_gait: "
            "'default' (legs=4,trunk=2,arms=1,hands=0.1), 'uniform', or "
            "comma-separated group=val overrides."
        ),
    )
    parser.add_argument(
        "--resume-model",
        type=Path,
        default=None,
        help="Optional saved SB3 PPO .zip checkpoint path to resume training from.",
    )
    parser.add_argument(
        "--resume-vecnorm",
        type=Path,
        default=None,
        help=(
            "Optional saved VecNormalize .pkl path paired with --resume-model "
            "(defaults to sibling <resume-model>.vecnorm.pkl when present)."
        ),
    )
    parser.add_argument(
        "--init-from-policy",
        type=Path,
        default=None,
        help=(
            "Optional humanoid-robotics/anthro-policy/1 JSON path to warm-start actor weights "
            "and VecNormalize obs_rms (mutually exclusive with --resume-model)."
        ),
    )
    parser.add_argument(
        "--init-log-std",
        type=float,
        default=-2.5,
        help=(
            "Initial action log_std when warm-starting via --init-from-policy "
            "(default: -2.5 -> std ~= 0.082 so [0, 1] standing behavior is preserved)."
        ),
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
    if args.frame_skip < 1:
        raise ValueError("--frame-skip must be >= 1")
    if args.max_episode_steps < 1:
        raise ValueError("--max-episode-steps must be >= 1")
    if args.checkpoint_freq < 1:
        raise ValueError("--checkpoint-freq must be >= 1")
    if args.n_steps is not None and args.n_steps < 1:
        raise ValueError("--n-steps must be >= 1")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.learning_rate is not None and (
        not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0
    ):
        raise ValueError("--learning-rate must be finite and > 0")
    if args.export_parity_fixture is not None and args.export_policy is None:
        raise ValueError("--export-parity-fixture requires --export-policy")
    if args.resume_vecnorm is not None and args.resume_model is None:
        raise ValueError("--resume-vecnorm requires --resume-model")
    if args.init_from_policy is not None and args.resume_model is not None:
        raise ValueError("--init-from-policy and --resume-model are mutually exclusive")
    if not math.isfinite(args.init_log_std):
        raise ValueError("--init-log-std must be finite")
    if args.resume_model is not None and not args.resume_model.is_file():
        raise FileNotFoundError(f"Resume model checkpoint not found: {args.resume_model}")
    if args.resume_vecnorm is not None and not args.resume_vecnorm.is_file():
        raise FileNotFoundError(f"Resume VecNormalize stats not found: {args.resume_vecnorm}")
    if args.init_from_policy is not None and not args.init_from_policy.is_file():
        raise FileNotFoundError(
            f"Warm-start policy JSON not found: {args.init_from_policy}"
        )

    init_policy_dict: dict[str, Any] | None = None
    inferred_arch: list[int] | None = None
    inferred_act_cls: type[torch.nn.Module] = torch.nn.Tanh
    if args.init_from_policy is not None:
        init_policy_dict = json.loads(args.init_from_policy.read_text(encoding="utf-8"))
        validate_policy_dict(init_policy_dict)
        inferred_arch, inferred_act_cls = _infer_policy_arch_and_activation(init_policy_dict)
        if args.net_arch is not None and list(args.net_arch) != inferred_arch:
            raise ValueError(
                f"--net-arch {args.net_arch} does not match --init-from-policy "
                f"hidden layer widths {inferred_arch}"
            )

    imitation_weights = parse_imitation_weights_spec(args.imitation_weights)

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
            imitation_group_weights=imitation_weights,
        )
        for rank in range(args.n_envs)
    ]

    if args.n_envs > 1:
        raw_vec = SubprocVecEnv(factories, start_method="spawn")
    else:
        raw_vec = DummyVecEnv(factories)

    vec_env: VecNormalize | None = None
    try:
        resuming = args.resume_model is not None
        if resuming:
            assert args.resume_model is not None
            vecnorm_src: Path | None = args.resume_vecnorm
            if vecnorm_src is None:
                vecnorm_src = find_paired_vecnorm(args.resume_model)
            if vecnorm_src is not None:
                vec_env = VecNormalize.load(str(vecnorm_src), raw_vec)
                vec_env.training = True
                vec_env.norm_reward = True
                print(f"Resumed VecNormalize stats from {vecnorm_src}")
            else:
                vec_env = VecNormalize(
                    raw_vec,
                    norm_obs=True,
                    norm_reward=True,
                    clip_obs=OBS_CLIP_DEFAULT,
                    epsilon=1e-8,
                )
                print(
                    "Warning: --resume-model supplied without VecNormalize stats; "
                    "starting fresh VecNormalize."
                )

            custom_objects: dict[str, Any] = {}
            if args.learning_rate is not None:
                custom_objects["learning_rate"] = float(args.learning_rate)
            if args.n_steps is not None:
                custom_objects["n_steps"] = int(args.n_steps)
            if args.batch_size is not None:
                custom_objects["batch_size"] = int(args.batch_size)

            model = PPO.load(
                str(args.resume_model),
                env=vec_env,
                device=args.device,
                custom_objects=custom_objects or None,
            )
            rollout_buffer_size = int(model.n_steps) * int(args.n_envs)
            if args.batch_size is not None or int(model.batch_size) > rollout_buffer_size:
                model.batch_size = _choose_batch_size(
                    rollout_buffer_size, int(model.batch_size)
                )
            print(
                f"Resumed SB3 PPO model from {args.resume_model} "
                f"(prior num_timesteps={int(model.num_timesteps)}, "
                f"n_steps={int(model.n_steps)}, batch_size={int(model.batch_size)}, "
                f"lr={float(model.lr_schedule(1.0)):.3e})"
            )
        else:
            vec_env = VecNormalize(
                raw_vec,
                norm_obs=True,
                norm_reward=True,
                clip_obs=OBS_CLIP_DEFAULT,
                epsilon=1e-8,
            )

            effective_lr = (
                DEFAULT_LEARNING_RATE
                if args.learning_rate is None
                else float(args.learning_rate)
            )
            effective_batch_req = (
                DEFAULT_BATCH_SIZE if args.batch_size is None else int(args.batch_size)
            )
            n_steps = _choose_n_steps(args.timesteps, args.n_envs, args.n_steps)
            rollout_buffer_size = n_steps * args.n_envs
            batch_size = _choose_batch_size(rollout_buffer_size, effective_batch_req)

            effective_net_arch = (
                inferred_arch
                if inferred_arch is not None
                else (list(args.net_arch) if args.net_arch is not None else [64, 64])
            )
            policy_kwargs: dict[str, Any] = {
                "net_arch": {"pi": list(effective_net_arch), "vf": list(effective_net_arch)},
                "activation_fn": inferred_act_cls,
            }

            model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=effective_lr,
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
            if init_policy_dict is not None:
                _load_policy_weights_into_sb3(
                    model,
                    vec_env,
                    init_policy_dict,
                    init_log_std=float(args.init_log_std),
                )
                print(
                    f"Warm-started SB3 PPO policy from {args.init_from_policy} "
                    f"(net_arch={effective_net_arch}, init_log_std={float(args.init_log_std):.3f}, "
                    f"obs_rms.count={vec_env.obs_rms.count:.0f})"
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

        start_steps = int(model.num_timesteps)
        t0 = time.perf_counter()
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks if callbacks else None,
            reset_num_timesteps=not resuming,
            progress_bar=False,
        )
        elapsed = time.perf_counter() - t0
        actual_steps = int(model.num_timesteps)
        run_steps = max(actual_steps - start_steps, 0)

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

        sps = run_steps / max(elapsed, 1e-6)
        print(
            f"Training complete: task={args.task}, timesteps={actual_steps} "
            f"(+{run_steps} this run), device={model.device}, "
            f"elapsed={elapsed:.2f}s ({sps:.1f} steps/s)"
        )
    finally:
        if vec_env is not None:
            vec_env.close()
        else:
            raw_vec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
