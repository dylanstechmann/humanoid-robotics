"""Deterministic JSON MLP policy exporter and pure-Python/NumPy reference inference.

This module has zero required third-party dependencies at import time so that
stdlib-only unit tests (``PYTHONPATH=src python3 -m unittest discover -s tests``)
can load, validate, and execute ``humanoid-robotics/anthro-policy/1`` JSON
policies directly via ``infer_policy_stdlib``.

NumPy reference inference (``infer_policy_numpy``) and Stable-Baselines3 PPO
export (``export_sb3_ppo_policy``) import ``numpy`` / ``torch`` lazily only when
invoked.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import random
import struct
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PHYSICS_XML_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "model" / "anthro01_physics.xml"
)

POLICY_SCHEMA = "humanoid-robotics/anthro-policy/1"
PARITY_FIXTURE_SCHEMA = "humanoid-robotics/anthro-policy-parity/1"
ROBOT_ID = "anthro-01"

OBS_DIM = 1515
ACTION_DIM = 416
OBS_CLIP_DEFAULT = 10.0
OBS_STD_FLOOR = 1e-6
CONTACT_THRESHOLD_N = 1.0

# Exact ordered observation vector specification shared by rl/anthro_env.py,
# exported policy JSON files, and downstream browser WASM workers.
OBS_LAYOUT: list[dict[str, Any]] = [
    {
        "name": "qpos_no_root_xy",
        "offset": 0,
        "length": 127,
        "source": "data.qpos[2:129]",
        "description": (
            "Root height z, root scalar-first quaternion (w,x,y,z), and all "
            "122 internal joint coordinates (omits horizontal root x, y)."
        ),
    },
    {
        "name": "qvel",
        "offset": 127,
        "length": 128,
        "source": "data.qvel[0:128]",
        "description": "All 128 generalized velocities.",
    },
    {
        "name": "actuator_length",
        "offset": 255,
        "length": 416,
        "source": "data.actuator_length[0:416]",
        "description": "Musculotendon lengths for all 416 actuators.",
    },
    {
        "name": "actuator_velocity",
        "offset": 671,
        "length": 416,
        "source": "data.actuator_velocity[0:416]",
        "description": "Musculotendon lengthening velocities for all 416 actuators.",
    },
    {
        "name": "act",
        "offset": 1087,
        "length": 416,
        "source": "data.act[0:416]",
        "description": "Hill-type muscle activation states for all 416 actuators.",
    },
    {
        "name": "com_state",
        "offset": 1503,
        "length": 4,
        "source": (
            "[data.subtree_com[1][2], data.subtree_linvel[1][0], "
            "data.subtree_linvel[1][1], data.subtree_linvel[1][2]]"
        ),
        "body_name": "Full Body",
        "body_id": 1,
        "components": ["com_z", "com_vx", "com_vy", "com_vz"],
        "description": (
            "Whole-body COM height and linear velocity from mj_subtreeVel "
            "(identical to mass-weighted average (sum divided by "
            "model.body_subtreemass[1]) of cvel_lin + cross(cvel_ang, "
            "xipos - subtree_com[1]) over bodies 1..103)."
        ),
    },
    {
        "name": "feet_state",
        "offset": 1507,
        "length": 6,
        "source": (
            "[xpos(calcn_r).z, xpos(calcn_l).z, xpos(toes_r).z, xpos(toes_l).z, "
            "float(touch(r_foot)+touch(r_toes)>1.0), "
            "float(touch(l_foot)+touch(l_toes)>1.0)]"
        ),
        "body_ids": {
            "calcn_r": 95,
            "calcn_l": 101,
            "toes_r": 96,
            "toes_l": 102,
        },
        "sensor_indices": {
            "r_foot": 318,
            "r_toes": 319,
            "l_foot": 320,
            "l_toes": 321,
        },
        "contact_threshold_n": CONTACT_THRESHOLD_N,
        "components": [
            "r_foot_z",
            "l_foot_z",
            "r_toes_z",
            "l_toes_z",
            "r_contact",
            "l_contact",
        ],
        "description": (
            "Bilateral calcaneus/toe heights and binary declarative touch-sensor "
            "contact flags (> 1.0 N sum of foot + toes touch sensors)."
        ),
    },
    {
        "name": "phase_sincos",
        "offset": 1513,
        "length": 2,
        "source": "[sin(2*pi*phase), cos(2*pi*phase)]",
        "components": ["sin_phase", "cos_phase"],
        "description": (
            "Periodic gait phase encoding; fixed at phase=0.0 ([0.0, 1.0]) for "
            "stand_balance."
        ),
    },
]

_VALID_ACTIVATIONS = {"tanh", "relu", "linear"}
_VALID_SQUASH = {"clip_0_1"}


def compute_file_sha256(path: Path | str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_f32_b64(values: Sequence[float]) -> str:
    """Pack a flat sequence of floats as little-endian IEEE-754 float32 base64."""
    n = len(values)
    raw = struct.pack(f"<{n}f", *(float(v) for v in values))
    return base64.b64encode(raw).decode("ascii")


def decode_f32_b64(b64_text: str, expected_count: int) -> tuple[float, ...]:
    """Decode little-endian IEEE-754 float32 base64 and verify exact element count."""
    raw = base64.b64decode(b64_text.encode("ascii"), validate=True)
    expected_bytes = expected_count * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Decoded float32 buffer length mismatch: got {len(raw)} bytes, "
            f"expected {expected_bytes} ({expected_count} float32 values)."
        )
    return struct.unpack(f"<{expected_count}f", raw)


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _float32_roundtrip(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def default_disclaimer(quality: str) -> str:
    """Return an honest simulation-only disclaimer tailored to policy quality."""
    if quality == "smoke_untrained":
        return (
            "SMOKE-TEST ONLY (UNTRAINED): Exported from a short 2,000-step CPU "
            "pipeline smoke run to verify training, serialization, and inference "
            "parity. This policy does NOT stand or walk stably and is strictly "
            "for simulation-only pipeline verification of the digital concept "
            "Anthro-01."
        )
    return (
        "SIMULATION ONLY: Experimental research policy for the Anthro-01 digital "
        "concept. Not qualified for physical robot operation, protective "
        "functions, or manufacturing release."
    )


def validate_policy_dict(policy_dict: dict[str, Any]) -> None:
    """Validate structure, dimensions, finiteness, and byte lengths of a policy."""
    if policy_dict.get("schema") != POLICY_SCHEMA:
        raise ValueError(
            f"Unsupported policy schema: {policy_dict.get('schema')!r} "
            f"(expected {POLICY_SCHEMA!r})"
        )
    if policy_dict.get("robot_id") != ROBOT_ID:
        raise ValueError(f"Unexpected robot_id: {policy_dict.get('robot_id')!r}")

    obs_dim = int(policy_dict["obs_dim"])
    action_dim = int(policy_dict["action_dim"])
    if obs_dim != OBS_DIM:
        raise ValueError(f"Expected obs_dim={OBS_DIM}, got {obs_dim}")
    if action_dim != ACTION_DIM:
        raise ValueError(f"Expected action_dim={ACTION_DIM}, got {action_dim}")

    layout = policy_dict.get("obs_layout")
    if not isinstance(layout, list) or not layout:
        raise ValueError("obs_layout must be a non-empty list")
    cursor = 0
    for item in layout:
        offset = int(item["offset"])
        length = int(item["length"])
        if offset != cursor or length <= 0:
            raise ValueError(
                f"obs_layout entry {item.get('name')!r} has invalid span "
                f"offset={offset}, length={length} (expected offset={cursor})"
            )
        cursor += length
    if cursor != obs_dim:
        raise ValueError(f"obs_layout total length {cursor} != obs_dim {obs_dim}")

    obs_mean = policy_dict["obs_mean"]
    obs_std = policy_dict["obs_std"]
    obs_clip = float(policy_dict["obs_clip"])
    if len(obs_mean) != obs_dim or len(obs_std) != obs_dim:
        raise ValueError("obs_mean and obs_std lengths must match obs_dim")
    if not math.isfinite(obs_clip) or obs_clip <= 0.0:
        raise ValueError(f"Invalid obs_clip: {obs_clip!r}")
    for idx, (m, s) in enumerate(zip(obs_mean, obs_std)):
        if not math.isfinite(float(m)) or not math.isfinite(float(s)):
            raise ValueError(f"Non-finite normalization stats at index {idx}")
        if float(s) < OBS_STD_FLOOR * 0.999999:
            raise ValueError(f"obs_std[{idx}]={s} below floor {OBS_STD_FLOOR}")

    layers = policy_dict.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Policy must contain at least one MLP layer")

    prev_dim = obs_dim
    for idx, layer in enumerate(layers):
        in_dim = int(layer["in_dim"])
        out_dim = int(layer["out_dim"])
        activation = str(layer["activation"])
        if in_dim != prev_dim or out_dim <= 0:
            raise ValueError(
                f"Layer {idx} ({layer.get('name')!r}) shape mismatch: "
                f"in_dim={in_dim}, expected {prev_dim}, out_dim={out_dim}"
            )
        if activation not in _VALID_ACTIVATIONS:
            raise ValueError(
                f"Layer {idx} unsupported activation {activation!r}"
            )
        weights = decode_f32_b64(layer["weight_f32_b64"], out_dim * in_dim)
        biases = decode_f32_b64(layer["bias_f32_b64"], out_dim)
        if not all(math.isfinite(v) for v in weights):
            raise ValueError(f"Layer {idx} contains non-finite weights")
        if not all(math.isfinite(v) for v in biases):
            raise ValueError(f"Layer {idx} contains non-finite biases")
        prev_dim = out_dim

    if prev_dim != action_dim:
        raise ValueError(
            f"Final layer out_dim={prev_dim} does not match action_dim={action_dim}"
        )

    if policy_dict.get("action_squash") not in _VALID_SQUASH:
        raise ValueError(
            f"Unsupported action_squash: {policy_dict.get('action_squash')!r}"
        )
    if not isinstance(policy_dict.get("disclaimer"), str) or not policy_dict["disclaimer"].strip():
        raise ValueError("Policy must include a non-empty disclaimer string")


def infer_policy_stdlib(
    policy_dict: dict[str, Any],
    obs: Sequence[float],
) -> list[float]:
    """Pure-stdlib deterministic MLP forward pass for Anthro-01 policies.

    Normalization:
        ``x[i] = clip((obs[i] - obs_mean[i]) / max(obs_std[i], 1e-6), -obs_clip, obs_clip)``
    Layers:
        Row-major ``[out_dim, in_dim]`` little-endian float32 matrix multiply
        plus bias, followed by ``tanh``, ``relu``, or ``linear``.
    Action squash:
        ``clip_0_1`` -> ``min(1.0, max(0.0, y))``.
    """
    obs_dim = int(policy_dict["obs_dim"])
    if len(obs) != obs_dim:
        raise ValueError(f"Expected obs length {obs_dim}, got {len(obs)}")

    obs_mean = policy_dict["obs_mean"]
    obs_std = policy_dict["obs_std"]
    obs_clip = float(policy_dict["obs_clip"])

    vec: list[float] = []
    for raw_v, mean_v, std_v in zip(obs, obs_mean, obs_std):
        denom = float(std_v)
        if denom < OBS_STD_FLOOR:
            denom = OBS_STD_FLOOR
        normed = (float(raw_v) - float(mean_v)) / denom
        vec.append(_clamp(normed, -obs_clip, obs_clip))

    for layer in policy_dict["layers"]:
        in_dim = int(layer["in_dim"])
        out_dim = int(layer["out_dim"])
        activation = str(layer["activation"])
        weights = decode_f32_b64(layer["weight_f32_b64"], out_dim * in_dim)
        biases = decode_f32_b64(layer["bias_f32_b64"], out_dim)

        next_vec: list[float] = [0.0] * out_dim
        for row in range(out_dim):
            row_start = row * in_dim
            acc = biases[row]
            for col in range(in_dim):
                acc += weights[row_start + col] * vec[col]
            if activation == "tanh":
                acc = math.tanh(acc)
            elif activation == "relu":
                if acc < 0.0:
                    acc = 0.0
            elif activation != "linear":
                raise ValueError(f"Unsupported activation {activation!r}")
            next_vec[row] = acc
        vec = next_vec

    squash = str(policy_dict["action_squash"])
    if squash == "clip_0_1":
        return [_clamp(v, 0.0, 1.0) for v in vec]
    raise ValueError(f"Unsupported action_squash {squash!r}")


def compile_policy_numpy(policy_dict: dict[str, Any]) -> dict[str, Any]:
    """Pre-decode policy normalization stats and float32 MLP weights once."""
    import numpy as np  # lazy optional import

    obs_dim = int(policy_dict["obs_dim"])
    obs_mean = np.array(policy_dict["obs_mean"], dtype=np.float32, copy=True)
    obs_std = np.maximum(
        np.asarray(policy_dict["obs_std"], dtype=np.float32),
        np.float32(OBS_STD_FLOOR),
    )
    obs_mean.setflags(write=False)
    obs_std.setflags(write=False)
    obs_clip = np.float32(policy_dict["obs_clip"])

    compiled_layers: list[tuple[Any, Any, str]] = []
    for layer in policy_dict["layers"]:
        in_dim = int(layer["in_dim"])
        out_dim = int(layer["out_dim"])
        activation = str(layer["activation"])
        w_raw = base64.b64decode(layer["weight_f32_b64"].encode("ascii"), validate=True)
        b_raw = base64.b64decode(layer["bias_f32_b64"].encode("ascii"), validate=True)
        weight = np.frombuffer(w_raw, dtype="<f4").reshape(out_dim, in_dim).astype(
            np.float32, copy=True
        )
        bias = np.frombuffer(b_raw, dtype="<f4").reshape(out_dim).astype(
            np.float32, copy=True
        )
        weight.setflags(write=False)
        bias.setflags(write=False)
        compiled_layers.append((weight, bias, activation))

    return {
        "obs_dim": obs_dim,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "obs_clip": obs_clip,
        "layers": tuple(compiled_layers),
        "action_squash": str(policy_dict["action_squash"]),
    }


def infer_compiled_policy_numpy(compiled_policy: dict[str, Any], obs: Any) -> Any:
    """NumPy float32 MLP forward pass using pre-compiled weights from ``compile_policy_numpy``."""
    import numpy as np  # lazy optional import

    obs_dim = int(compiled_policy["obs_dim"])
    x = np.asarray(obs, dtype=np.float32).reshape(-1)
    if x.shape[0] != obs_dim:
        raise ValueError(f"Expected obs length {obs_dim}, got {x.shape[0]}")

    obs_clip = compiled_policy["obs_clip"]
    x = np.clip(
        (x - compiled_policy["obs_mean"]) / compiled_policy["obs_std"],
        -obs_clip,
        obs_clip,
    )

    for weight, bias, activation in compiled_policy["layers"]:
        x = weight @ x + bias
        if activation == "tanh":
            x = np.tanh(x)
        elif activation == "relu":
            x = np.maximum(x, np.float32(0.0))
        elif activation != "linear":
            raise ValueError(f"Unsupported activation {activation!r}")

    squash = str(compiled_policy["action_squash"])
    if squash == "clip_0_1":
        return np.clip(x, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    raise ValueError(f"Unsupported action_squash {squash!r}")


def infer_policy_numpy(policy_dict: dict[str, Any], obs: Any) -> Any:
    """NumPy float32 reference MLP forward pass matching ``infer_policy_stdlib``."""
    return infer_compiled_policy_numpy(compile_policy_numpy(policy_dict), obs)


def build_policy_dict(
    *,
    layers: list[dict[str, Any]],
    obs_mean: Sequence[float],
    obs_std: Sequence[float],
    task: str,
    quality: str,
    training_steps: int,
    seed: int,
    physics_xml_sha256: str,
    obs_clip: float = OBS_CLIP_DEFAULT,
    action_squash: str = "clip_0_1",
    disclaimer: str | None = None,
) -> dict[str, Any]:
    """Assemble and validate a ``humanoid-robotics/anthro-policy/1`` dictionary."""
    clean_mean = [round(_float32_roundtrip(v), 7) for v in obs_mean]
    clean_std = [
        round(max(_float32_roundtrip(v), OBS_STD_FLOOR), 7) for v in obs_std
    ]
    policy_dict: dict[str, Any] = {
        "schema": POLICY_SCHEMA,
        "robot_id": ROBOT_ID,
        "physics_xml_sha256": str(physics_xml_sha256),
        "task": str(task),
        "quality": str(quality),
        "training_steps": int(training_steps),
        "seed": int(seed),
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "obs_layout": OBS_LAYOUT,
        "obs_mean": clean_mean,
        "obs_std": clean_std,
        "obs_clip": float(obs_clip),
        "layers": layers,
        "action_squash": str(action_squash),
        "disclaimer": disclaimer if disclaimer is not None else default_disclaimer(quality),
    }
    validate_policy_dict(policy_dict)
    return policy_dict


def _activation_name_for_module(module: Any) -> str:
    cls_name = type(module).__name__.lower()
    if cls_name == "tanh":
        return "tanh"
    if cls_name == "relu":
        return "relu"
    raise ValueError(
        f"Unsupported PyTorch activation module {type(module).__name__!r}; "
        "only Tanh and ReLU are supported by anthro-policy/1."
    )


def export_sb3_ppo_policy(
    sb3_model: Any,
    *,
    obs_mean: Sequence[float],
    obs_std: Sequence[float],
    task: str,
    quality: str,
    training_steps: int,
    seed: int,
    physics_xml_path: Path | str = DEFAULT_PHYSICS_XML_PATH,
    obs_clip: float = OBS_CLIP_DEFAULT,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Extract MLP weights from a Stable-Baselines3 PPO model to policy JSON."""
    import numpy as np  # lazy optional import
    import torch  # lazy optional import

    policy = sb3_model.policy
    policy_net = list(policy.mlp_extractor.policy_net)
    layers: list[dict[str, Any]] = []

    idx = 0
    layer_num = 0
    while idx < len(policy_net):
        mod = policy_net[idx]
        if not isinstance(mod, torch.nn.Linear):
            raise ValueError(
                f"Unexpected module in policy_net[{idx}]: {type(mod).__name__}"
            )
        activation = "linear"
        if idx + 1 < len(policy_net) and not isinstance(
            policy_net[idx + 1], torch.nn.Linear
        ):
            activation = _activation_name_for_module(policy_net[idx + 1])
            idx += 2
        else:
            idx += 1

        weight = mod.weight.detach().cpu().to(torch.float32).contiguous().numpy()
        bias = mod.bias.detach().cpu().to(torch.float32).contiguous().numpy()
        out_dim, in_dim = weight.shape
        layers.append(
            {
                "name": f"policy_hidden_{layer_num}",
                "in_dim": int(in_dim),
                "out_dim": int(out_dim),
                "activation": activation,
                "weight_f32_b64": encode_f32_b64(weight.reshape(-1).tolist()),
                "bias_f32_b64": encode_f32_b64(bias.reshape(-1).tolist()),
            }
        )
        layer_num += 1

    action_net = policy.action_net
    if not isinstance(action_net, torch.nn.Linear):
        raise ValueError(
            f"Expected Linear action_net, got {type(action_net).__name__}"
        )
    a_weight = action_net.weight.detach().cpu().to(torch.float32).contiguous().numpy()
    a_bias = action_net.bias.detach().cpu().to(torch.float32).contiguous().numpy()
    a_out, a_in = a_weight.shape
    layers.append(
        {
            "name": "action_out",
            "in_dim": int(a_in),
            "out_dim": int(a_out),
            "activation": "linear",
            "weight_f32_b64": encode_f32_b64(a_weight.reshape(-1).tolist()),
            "bias_f32_b64": encode_f32_b64(a_bias.reshape(-1).tolist()),
        }
    )

    physics_sha256 = compute_file_sha256(physics_xml_path)
    policy_dict = build_policy_dict(
        layers=layers,
        obs_mean=obs_mean,
        obs_std=obs_std,
        task=task,
        quality=quality,
        training_steps=training_steps,
        seed=seed,
        physics_xml_sha256=physics_sha256,
        obs_clip=obs_clip,
    )

    # Cross-check exported JSON inference against live SB3 deterministic predict.
    rng = np.random.default_rng(seed)
    probe_raw = rng.standard_normal(OBS_DIM).astype(np.float32)
    mean_arr = np.asarray(policy_dict["obs_mean"], dtype=np.float32)
    std_arr = np.maximum(
        np.asarray(policy_dict["obs_std"], dtype=np.float32),
        np.float32(OBS_STD_FLOOR),
    )
    probe_norm = np.clip((probe_raw - mean_arr) / std_arr, -obs_clip, obs_clip).astype(
        np.float32
    )
    sb3_act, _ = sb3_model.predict(probe_norm, deterministic=True)
    sb3_act = np.clip(np.asarray(sb3_act, dtype=np.float32), 0.0, 1.0)
    np_act = infer_policy_numpy(policy_dict, probe_raw)
    max_err = float(np.max(np.abs(sb3_act - np_act)))
    if max_err > 1e-5:
        raise RuntimeError(
            f"Exported policy diverged from SB3 predict: max_err={max_err:.3e}"
        )

    if output_path is not None:
        write_json_ascii(output_path, policy_dict)

    return policy_dict


def build_parity_fixture(
    policy_dict: dict[str, Any],
    *,
    policy_file: str = "smoke_untrained.json",
    seed: int = 42,
) -> dict[str, Any]:
    """Create a 3-case deterministic observation/action parity fixture.

    Covers:
    1. ``zeros``: all-zero observation vector.
    2. ``seeded_normal``: seeded Gaussian-like observations around ``obs_mean``.
    3. ``extreme_clipped``: large +/- values exercising ``obs_clip`` and ``[0, 1]`` squash.
    """
    validate_policy_dict(policy_dict)
    obs_dim = int(policy_dict["obs_dim"])
    obs_mean = policy_dict["obs_mean"]
    obs_std = policy_dict["obs_std"]

    rng = random.Random(int(seed) + 1009)
    zeros_obs = [0.0] * obs_dim
    normal_obs = [
        round(float(obs_mean[i]) + float(obs_std[i]) * rng.gauss(0.0, 1.25), 6)
        for i in range(obs_dim)
    ]
    extreme_obs = [
        round(
            float(obs_mean[i])
            + (1.0 if (i % 2 == 0) else -1.0)
            * (25.0 * float(obs_std[i]) + 15.0),
            6,
        )
        for i in range(obs_dim)
    ]

    cases: list[dict[str, Any]] = []
    for name, obs_vec in (
        ("zeros", zeros_obs),
        ("seeded_normal", normal_obs),
        ("extreme_clipped", extreme_obs),
    ):
        expected = [round(v, 7) for v in infer_policy_stdlib(policy_dict, obs_vec)]
        cases.append(
            {
                "name": name,
                "obs": obs_vec,
                "expected_action": expected,
            }
        )

    return {
        "schema": PARITY_FIXTURE_SCHEMA,
        "robot_id": ROBOT_ID,
        "policy_file": str(policy_file),
        "physics_xml_sha256": str(policy_dict["physics_xml_sha256"]),
        "task": str(policy_dict["task"]),
        "quality": str(policy_dict["quality"]),
        "seed": int(seed),
        "obs_dim": obs_dim,
        "action_dim": int(policy_dict["action_dim"]),
        "tolerance_hint": 1e-4,
        "cases": cases,
    }


def write_json_ascii(path: Path | str, payload: dict[str, Any]) -> Path:
    """Serialize dictionary as deterministic pure-ASCII JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    out.write_text(text, encoding="ascii")
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an exported Anthro-01 JSON policy or emit a parity fixture "
            "(or re-export an SB3 PPO .zip + VecNormalize .pkl checkpoint)."
        )
    )
    parser.add_argument(
        "--sb3-model",
        type=Path,
        default=None,
        help="Optional saved Stable-Baselines3 PPO .zip path to export.",
    )
    parser.add_argument(
        "--vecnorm",
        type=Path,
        default=None,
        help="Optional saved VecNormalize .pkl path paired with --sb3-model.",
    )
    parser.add_argument(
        "--policy-json",
        type=Path,
        required=True,
        help="Output policy JSON path (with --sb3-model) or existing policy JSON to verify.",
    )
    parser.add_argument(
        "--export-parity-fixture",
        type=Path,
        default=None,
        help="Optional output path for 3-case deterministic parity fixture JSON.",
    )
    parser.add_argument(
        "--task",
        choices=("stand_balance", "track_reference_gait"),
        default="stand_balance",
        help="Task label when exporting from --sb3-model.",
    )
    parser.add_argument(
        "--quality-label",
        type=str,
        default="trained_candidate",
        help="Quality label when exporting from --sb3-model.",
    )
    parser.add_argument(
        "--training-steps",
        type=int,
        default=None,
        help="Override training_steps recorded in exported JSON.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--physics-xml",
        type=Path,
        default=DEFAULT_PHYSICS_XML_PATH,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.sb3_model is not None:
        import numpy as np
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        import sys

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from rl.anthro_env import AnthroEnv

        sb3_model = PPO.load(str(args.sb3_model), device="cpu")
        if args.vecnorm is not None:
            dummy = DummyVecEnv(
                [lambda: AnthroEnv(task=args.task, physics_xml_path=args.physics_xml)]
            )
            vn = VecNormalize.load(str(args.vecnorm), dummy)
            obs_mean = vn.obs_rms.mean.astype(np.float32).tolist()
            obs_std = np.maximum(
                np.sqrt(vn.obs_rms.var + vn.epsilon),
                OBS_STD_FLOOR,
            ).astype(np.float32).tolist()
            obs_clip = float(vn.clip_obs)
            dummy.close()
        else:
            obs_mean = [0.0] * OBS_DIM
            obs_std = [1.0] * OBS_DIM
            obs_clip = OBS_CLIP_DEFAULT

        steps = (
            int(args.training_steps)
            if args.training_steps is not None
            else int(getattr(sb3_model, "num_timesteps", 0))
        )
        policy_dict = export_sb3_ppo_policy(
            sb3_model,
            obs_mean=obs_mean,
            obs_std=obs_std,
            task=args.task,
            quality=args.quality_label,
            training_steps=steps,
            seed=args.seed,
            physics_xml_path=args.physics_xml,
            obs_clip=obs_clip,
            output_path=args.policy_json,
        )
        print(
            f"Exported policy JSON to {args.policy_json} "
            f"({args.policy_json.stat().st_size} bytes, quality={policy_dict['quality']})"
        )
    else:
        policy_dict = json.loads(args.policy_json.read_text(encoding="utf-8"))
        validate_policy_dict(policy_dict)
        print(
            f"Validated {args.policy_json}: obs_dim={policy_dict['obs_dim']}, "
            f"action_dim={policy_dict['action_dim']}, quality={policy_dict['quality']}"
        )

    if args.export_parity_fixture is not None:
        fixture = build_parity_fixture(
            policy_dict,
            policy_file=args.policy_json.name,
            seed=int(policy_dict["seed"]),
        )
        write_json_ascii(args.export_parity_fixture, fixture)
        print(
            f"Wrote parity fixture ({len(fixture['cases'])} cases) to "
            f"{args.export_parity_fixture}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
