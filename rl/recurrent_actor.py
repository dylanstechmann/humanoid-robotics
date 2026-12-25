#!/usr/bin/env python3
"""Recurrent block-diagonal decoupled actor (DecoupledAnthroGRU) for 416-muscle Anthro-01.

Extends Milestone 23's ``DecoupledAnthroMLP`` (``290`` Leg+Trunk balance muscles +
``126`` Arm+Hand manipulation muscles) with per-branch Gated Recurrent Units
(``GRU``) so long-horizon floating-base policies (``7-18 s``, ``720-1,860`` steps)
maintain continuous temporal memory of tactile contact integrals, momentum,
phase transitions, and action smoothing without expanding ``OBS_DIM``:

  Balance branch (290 outputs):
    obs_norm (D) -> Linear(D -> H_b) + Tanh -> GRUCell(H_b -> H_b) -> Linear(H_b -> 290)
  Manipulation branch (126 outputs):
    obs_norm (D) -> Linear(D -> H_m) + Tanh -> GRUCell(H_m -> H_m) -> Linear(H_m -> 126)

Both branches condition on the full normalized single-frame observation ``obs_t``
(preserving canonical ``OBS_DIM = 1515`` for locomotion/balance and
``1531`` for domestic/assembly tasks), train with zero inter-branch gradient
cross-talk via full-episode carried-state truncated BPTT, and serialize into a
self-contained pure-ASCII ``humanoid-robotics/anthro-recurrent-policy/1`` JSON
artifact with exact pure-stdlib, NumPy, and PyTorch inference parity
(``< 1e-5`` max abs diff over a 16-step sequential unroll).

Pure-stdlib importable (``numpy`` / ``torch`` imported lazily only when invoked).
Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
import random
import struct
from typing import Any, Sequence

from rl import decoupled_actor as da
from rl.export_policy import (
    ACTION_DIM,
    DEFAULT_PHYSICS_XML_PATH,
    OBS_CLIP_DEFAULT,
    OBS_DIM,
    OBS_STD_FLOOR,
    compute_file_sha256,
    decode_f32_b64,
    encode_f32_b64,
)

RECURRENT_POLICY_SCHEMA = "humanoid-robotics/anthro-recurrent-policy/1"
RECURRENT_PARITY_FIXTURE_SCHEMA = "humanoid-robotics/anthro-recurrent-policy-parity/1"
HIERARCHICAL_RECURRENT_POLICY_SCHEMA = "humanoid-robotics/anthro-hierarchical-recurrent-policy/1"
HIERARCHICAL_RECURRENT_PARITY_FIXTURE_SCHEMA = (
    "humanoid-robotics/anthro-hierarchical-recurrent-policy-parity/1"
)
ROBOT_ID = "anthro-01"


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _matvec_add_stdlib(
    w_flat: Sequence[float],
    b: Sequence[float],
    x: Sequence[float],
    out_dim: int,
    in_dim: int,
) -> list[float]:
    out = [0.0] * out_dim
    for r in range(out_dim):
        off = r * in_dim
        acc = float(b[r])
        for c in range(in_dim):
            acc += float(w_flat[off + c]) * float(x[c])
        out[r] = acc
    return out


def validate_recurrent_policy_dict(policy: dict[str, Any]) -> None:
    """Validate structure, dimensions, finiteness, and safety flags (pure stdlib)."""
    if policy.get("schema") == HIERARCHICAL_RECURRENT_POLICY_SCHEMA:
        validate_hierarchical_recurrent_policy_dict(policy)
        return
    if policy.get("schema") != RECURRENT_POLICY_SCHEMA:
        raise ValueError(
            f"Unsupported recurrent policy schema {policy.get('schema')!r} "
            f"(expected {RECURRENT_POLICY_SCHEMA!r})"
        )
    if policy.get("robot_id") != ROBOT_ID:
        raise ValueError(f"Unexpected robot_id {policy.get('robot_id')!r}")
    if policy.get("simulation_only") is not True:
        raise ValueError("Recurrent policy must set simulation_only=True")
    if policy.get("physical_operation_authorized") is not False:
        raise ValueError("Recurrent policy must set physical_operation_authorized=False")
    if policy.get("manufacturing_release") is not False:
        raise ValueError("Recurrent policy must set manufacturing_release=False")
    if policy.get("protective_functions_qualified") is not False:
        raise ValueError("Recurrent policy must set protective_functions_qualified=False")

    obs_dim = int(policy["obs_dim"])
    action_dim = int(policy["action_dim"])
    if obs_dim not in (OBS_DIM, OBS_DIM + 16):
        raise ValueError(f"Unexpected obs_dim {obs_dim}; expected {OBS_DIM} or {OBS_DIM + 16}")
    if action_dim != ACTION_DIM:
        raise ValueError(f"Expected action_dim={ACTION_DIM}, got {action_dim}")

    obs_mean = policy["obs_mean"]
    obs_std = policy["obs_std"]
    obs_clip = float(policy["obs_clip"])
    if len(obs_mean) != obs_dim or len(obs_std) != obs_dim:
        raise ValueError("obs_mean / obs_std length mismatch with obs_dim")
    if not math.isfinite(obs_clip) or obs_clip <= 0.0:
        raise ValueError(f"Invalid obs_clip {obs_clip!r}")
    for i, (m, s) in enumerate(zip(obs_mean, obs_std, strict=True)):
        if not math.isfinite(float(m)) or not math.isfinite(float(s)):
            raise ValueError(f"Non-finite normalization stats at {i}")
        if float(s) < OBS_STD_FLOOR * 0.999999:
            raise ValueError(f"obs_std[{i}]={s} below floor {OBS_STD_FLOOR}")

    branches = policy.get("branches")
    if not isinstance(branches, dict) or set(branches.keys()) != {"balance", "manip"}:
        raise ValueError("Recurrent policy must define exact 'balance' and 'manip' branches")

    seen_indices: set[int] = set()
    for bname, expected_out in (
        ("balance", da.BALANCE_MUSCLE_COUNT),
        ("manip", da.MANIP_MUSCLE_COUNT),
    ):
        br = branches[bname]
        idx = [int(i) for i in br["actuator_indices"]]
        if len(idx) != expected_out:
            raise ValueError(
                f"Branch {bname!r} actuator_indices len {len(idx)} != {expected_out}"
            )
        if any(i < 0 or i >= ACTION_DIM for i in idx):
            raise ValueError(f"Branch {bname!r} actuator index out of [0, {ACTION_DIM})")
        seen_indices.update(idx)

        enc_dim = int(br["enc_dim"])
        h_dim = int(br["hidden_dim"])
        if enc_dim <= 0 or h_dim <= 0:
            raise ValueError(f"Branch {bname!r} dims must be > 0")
        if bool(br.get("residual_skip", False)) and enc_dim != h_dim:
            raise ValueError(
                f"Branch {bname!r} residual_skip requires enc_dim == hidden_dim ({enc_dim} != {h_dim})"
            )

        for field, count in (
            ("enc_w_f32_b64", enc_dim * obs_dim),
            ("enc_b_f32_b64", enc_dim),
            ("gru_w_ih_f32_b64", 3 * h_dim * enc_dim),
            ("gru_b_ih_f32_b64", 3 * h_dim),
            ("gru_w_hh_f32_b64", 3 * h_dim * h_dim),
            ("gru_b_hh_f32_b64", 3 * h_dim),
            ("head_w_f32_b64", expected_out * h_dim),
            ("head_b_f32_b64", expected_out),
        ):
            vals = decode_f32_b64(br[field], count)
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"Branch {bname!r} field {field!r} contains non-finite values")

    if len(seen_indices) != ACTION_DIM:
        raise ValueError("Balance and manip actuator_indices must form a disjoint partition of 416")


def init_recurrent_hidden_stdlib(policy: dict[str, Any]) -> dict[str, list[float]]:
    """Return fresh zero-initialized hidden states for both branches (pure stdlib)."""
    branches = policy["branches"]
    return {
        "balance": [0.0] * int(branches["balance"]["hidden_dim"]),
        "manip": [0.0] * int(branches["manip"]["hidden_dim"]),
    }


def _step_gru_branch_stdlib(
    br: dict[str, Any],
    x_norm: Sequence[float],
    h_prev: Sequence[float],
    obs_dim: int,
) -> tuple[list[float], list[float]]:
    enc_dim = int(br["enc_dim"])
    h_dim = int(br["hidden_dim"])
    out_dim = len(br["actuator_indices"])

    enc_w = decode_f32_b64(br["enc_w_f32_b64"], enc_dim * obs_dim)
    enc_b = decode_f32_b64(br["enc_b_f32_b64"], enc_dim)
    e_pre = _matvec_add_stdlib(enc_w, enc_b, x_norm, enc_dim, obs_dim)
    e = [math.tanh(v) for v in e_pre]

    w_ih = decode_f32_b64(br["gru_w_ih_f32_b64"], 3 * h_dim * enc_dim)
    b_ih = decode_f32_b64(br["gru_b_ih_f32_b64"], 3 * h_dim)
    w_hh = decode_f32_b64(br["gru_w_hh_f32_b64"], 3 * h_dim * h_dim)
    b_hh = decode_f32_b64(br["gru_b_hh_f32_b64"], 3 * h_dim)

    gi = _matvec_add_stdlib(w_ih, b_ih, e, 3 * h_dim, enc_dim)
    gh = _matvec_add_stdlib(w_hh, b_hh, h_prev, 3 * h_dim, h_dim)

    h_new = [0.0] * h_dim
    for i in range(h_dim):
        r_t = _sigmoid(gi[i] + gh[i])
        z_t = _sigmoid(gi[h_dim + i] + gh[h_dim + i])
        n_t = math.tanh(gi[2 * h_dim + i] + r_t * gh[2 * h_dim + i])
        h_new[i] = (1.0 - z_t) * n_t + z_t * float(h_prev[i])

    head_w = decode_f32_b64(br["head_w_f32_b64"], out_dim * h_dim)
    head_b = decode_f32_b64(br["head_b_f32_b64"], out_dim)
    feat = [e[i] + h_new[i] for i in range(h_dim)] if bool(br.get("residual_skip", False)) else h_new
    y = _matvec_add_stdlib(head_w, head_b, feat, out_dim, h_dim)
    return y, h_new


def infer_recurrent_step_stdlib(
    policy: dict[str, Any],
    obs: Sequence[float],
    hidden: dict[str, list[float]] | None = None,
) -> tuple[list[float], dict[str, list[float]]]:
    """Run one deterministic recurrent step in pure stdlib Python."""
    obs_dim = int(policy["obs_dim"])
    if len(obs) != obs_dim:
        raise ValueError(f"Expected obs len {obs_dim}, got {len(obs)}")
    state = init_recurrent_hidden_stdlib(policy) if hidden is None else hidden

    obs_mean = policy["obs_mean"]
    obs_std = policy["obs_std"]
    obs_clip = float(policy["obs_clip"])
    x_norm = [
        _clamp(
            (float(v) - float(m)) / max(float(s), OBS_STD_FLOOR),
            -obs_clip,
            obs_clip,
        )
        for v, m, s in zip(obs, obs_mean, obs_std, strict=True)
    ]

    branches = policy["branches"]
    yb, hb_new = _step_gru_branch_stdlib(
        branches["balance"], x_norm, state["balance"], obs_dim
    )
    ym, hm_new = _step_gru_branch_stdlib(
        branches["manip"], x_norm, state["manip"], obs_dim
    )

    action = [0.0] * ACTION_DIM
    for pos, act_idx in enumerate(branches["balance"]["actuator_indices"]):
        action[int(act_idx)] = _clamp(yb[pos], 0.0, 1.0)
    for pos, act_idx in enumerate(branches["manip"]["actuator_indices"]):
        action[int(act_idx)] = _clamp(ym[pos], 0.0, 1.0)
    return action, {"balance": hb_new, "manip": hm_new}


class CompiledRecurrentPolicyNumpy:
    """Fast pre-decoded NumPy float32 runtime for ``DecoupledAnthroGRU`` policies."""

    def __init__(self, policy: dict[str, Any]) -> None:
        import numpy as np

        validate_recurrent_policy_dict(policy)
        self._np = np
        self.obs_dim = int(policy["obs_dim"])
        self.action_dim = int(policy["action_dim"])
        self.obs_mean = np.asarray(policy["obs_mean"], dtype=np.float32)
        self.obs_std = np.maximum(
            np.asarray(policy["obs_std"], dtype=np.float32),
            np.float32(OBS_STD_FLOOR),
        )
        self.obs_clip = np.float32(policy["obs_clip"])

        def _dec(b64: str, shape: tuple[int, ...]) -> Any:
            raw = base64.b64decode(b64.encode("ascii"), validate=True)
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()

        self._br: dict[str, dict[str, Any]] = {}
        for bname in ("balance", "manip"):
            br = policy["branches"][bname]
            enc_d = int(br["enc_dim"])
            h_d = int(br["hidden_dim"])
            idx = np.asarray(br["actuator_indices"], dtype=np.int64)
            out_d = int(idx.shape[0])
            self._br[bname] = {
                "enc_dim": enc_d,
                "hidden_dim": h_d,
                "residual_skip": bool(br.get("residual_skip", False)),
                "idx": idx,
                "enc_w": _dec(br["enc_w_f32_b64"], (enc_d, self.obs_dim)),
                "enc_b": _dec(br["enc_b_f32_b64"], (enc_d,)),
                "w_ih": _dec(br["gru_w_ih_f32_b64"], (3 * h_d, enc_d)),
                "b_ih": _dec(br["gru_b_ih_f32_b64"], (3 * h_d,)),
                "w_hh": _dec(br["gru_w_hh_f32_b64"], (3 * h_d, h_d)),
                "b_hh": _dec(br["gru_b_hh_f32_b64"], (3 * h_d,)),
                "head_w": _dec(br["head_w_f32_b64"], (out_d, h_d)),
                "head_b": _dec(br["head_b_f32_b64"], (out_d,)),
            }

        self.h_bal = np.zeros((self._br["balance"]["hidden_dim"],), dtype=np.float32)
        self.h_man = np.zeros((self._br["manip"]["hidden_dim"],), dtype=np.float32)

    def reset(self) -> None:
        self.h_bal.fill(0.0)
        self.h_man.fill(0.0)

    def capture_state(self) -> tuple[Any, Any]:
        return self.h_bal.copy(), self.h_man.copy()

    def restore_state(self, state: tuple[Any, Any]) -> None:
        self.h_bal[:] = state[0]
        self.h_man[:] = state[1]

    def _step_branch(self, bname: str, x_norm: Any, h_prev: Any) -> tuple[Any, Any]:
        np = self._np
        b = self._br[bname]
        h_d = b["hidden_dim"]
        e = np.tanh(b["enc_w"] @ x_norm + b["enc_b"])
        gi = b["w_ih"] @ e + b["b_ih"]
        gh = b["w_hh"] @ h_prev + b["b_hh"]
        r_pre = np.clip(gi[:h_d] + gh[:h_d], -60.0, 60.0)
        z_pre = np.clip(gi[h_d : 2 * h_d] + gh[h_d : 2 * h_d], -60.0, 60.0)
        r_t = np.float32(1.0) / (np.float32(1.0) + np.exp(-r_pre))
        z_t = np.float32(1.0) / (np.float32(1.0) + np.exp(-z_pre))
        n_t = np.tanh(gi[2 * h_d :] + r_t * gh[2 * h_d :])
        h_new = (np.float32(1.0) - z_t) * n_t + z_t * h_prev
        feat = (e + h_new) if b["residual_skip"] else h_new
        y = b["head_w"] @ feat + b["head_b"]
        return y, h_new

    def step(self, obs: Any) -> Any:
        np = self._np
        x = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        x_norm = np.clip((x - self.obs_mean) / self.obs_std, -self.obs_clip, self.obs_clip)
        yb, self.h_bal = self._step_branch("balance", x_norm, self.h_bal)
        ym, self.h_man = self._step_branch("manip", x_norm, self.h_man)
        out = np.empty((ACTION_DIM,), dtype=np.float32)
        out[self._br["balance"]["idx"]] = yb
        out[self._br["manip"]["idx"]] = ym
        return np.clip(out, np.float32(0.0), np.float32(1.0))


def is_hierarchical_recurrent_policy(policy: dict[str, Any] | None) -> bool:
    """Return True if ``policy`` uses ``humanoid-robotics/anthro-hierarchical-recurrent-policy/1``."""
    return (
        isinstance(policy, dict)
        and policy.get("schema") == HIERARCHICAL_RECURRENT_POLICY_SCHEMA
    )


def validate_hierarchical_recurrent_policy_dict(policy: dict[str, Any]) -> None:
    """Validate a 2-skill hierarchical recurrent policy dict (pure stdlib)."""
    if policy.get("schema") != HIERARCHICAL_RECURRENT_POLICY_SCHEMA:
        raise ValueError(
            f"Unsupported hierarchical recurrent policy schema {policy.get('schema')!r} "
            f"(expected {HIERARCHICAL_RECURRENT_POLICY_SCHEMA!r})"
        )
    if policy.get("robot_id") != ROBOT_ID:
        raise ValueError(f"Unexpected robot_id {policy.get('robot_id')!r}")
    if policy.get("simulation_only") is not True:
        raise ValueError("Hierarchical recurrent policy must set simulation_only=True")
    if policy.get("physical_operation_authorized") is not False:
        raise ValueError("Hierarchical recurrent policy must set physical_operation_authorized=False")
    if policy.get("manufacturing_release") is not False:
        raise ValueError("Hierarchical recurrent policy must set manufacturing_release=False")
    if policy.get("protective_functions_qualified") is not False:
        raise ValueError("Hierarchical recurrent policy must set protective_functions_qualified=False")

    obs_dim = int(policy["obs_dim"])
    action_dim = int(policy["action_dim"])
    if obs_dim not in (OBS_DIM, OBS_DIM + 16):
        raise ValueError(f"Unexpected obs_dim {obs_dim}; expected {OBS_DIM} or {OBS_DIM + 16}")
    if action_dim != ACTION_DIM:
        raise ValueError(f"Expected action_dim={ACTION_DIM}, got {action_dim}")

    handoff_step = int(policy["handoff_step"])
    if handoff_step < 1:
        raise ValueError(f"handoff_step must be >= 1, got {handoff_step}")

    skills = policy.get("skills")
    if not isinstance(skills, dict) or set(skills.keys()) != {"stage1", "stage2"}:
        raise ValueError("Hierarchical recurrent policy must define exact 'stage1' and 'stage2' skills")
    for sname in ("stage1", "stage2"):
        sk = skills[sname]
        if not isinstance(sk, dict) or sk.get("schema") != RECURRENT_POLICY_SCHEMA:
            raise ValueError(f"Skill {sname!r} must use {RECURRENT_POLICY_SCHEMA!r}")
        validate_recurrent_policy_dict(sk)
        if int(sk["obs_dim"]) != obs_dim or int(sk["action_dim"]) != action_dim:
            raise ValueError(
                f"Skill {sname!r} dims ({sk['obs_dim']}, {sk['action_dim']}) "
                f"mismatch outer ({obs_dim}, {action_dim})"
            )


def init_hierarchical_recurrent_state_stdlib(
    policy: dict[str, Any],
    *,
    start_step: int = 0,
) -> dict[str, Any]:
    """Return fresh zero-initialized hidden states + step counter for 2-skill policy."""
    skills = policy["skills"]
    return {
        "step_idx": int(start_step),
        "stage1": init_recurrent_hidden_stdlib(skills["stage1"]),
        "stage2": init_recurrent_hidden_stdlib(skills["stage2"]),
    }


def infer_hierarchical_recurrent_step_stdlib(
    policy: dict[str, Any],
    obs: Sequence[float],
    state: dict[str, Any] | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Run one deterministic 2-skill hierarchical recurrent step in pure stdlib Python."""
    cur = init_hierarchical_recurrent_state_stdlib(policy) if state is None else state
    step_idx = int(cur["step_idx"])
    handoff_step = int(policy["handoff_step"])
    skills = policy["skills"]
    if step_idx < handoff_step:
        act, h1 = infer_recurrent_step_stdlib(skills["stage1"], obs, cur["stage1"])
        nxt = {
            "step_idx": step_idx + 1,
            "stage1": h1,
            "stage2": {
                "balance": list(cur["stage2"]["balance"]),
                "manip": list(cur["stage2"]["manip"]),
            },
        }
    else:
        act, h2 = infer_recurrent_step_stdlib(skills["stage2"], obs, cur["stage2"])
        nxt = {
            "step_idx": step_idx + 1,
            "stage1": {
                "balance": list(cur["stage1"]["balance"]),
                "manip": list(cur["stage1"]["manip"]),
            },
            "stage2": h2,
        }
    return act, nxt


class CompiledHierarchicalRecurrentPolicyNumpy:
    """Fast NumPy float32 runtime for 2-skill hierarchical ``DecoupledAnthroGRU`` policies."""

    def __init__(self, policy: dict[str, Any]) -> None:
        validate_hierarchical_recurrent_policy_dict(policy)
        self.obs_dim = int(policy["obs_dim"])
        self.action_dim = int(policy["action_dim"])
        self.handoff_step = int(policy["handoff_step"])
        self.stage1 = CompiledRecurrentPolicyNumpy(policy["skills"]["stage1"])
        self.stage2 = CompiledRecurrentPolicyNumpy(policy["skills"]["stage2"])
        self.step_idx: int = 0

    @property
    def active_skill(self) -> str:
        return "stage1" if self.step_idx < self.handoff_step else "stage2"

    def reset(self, start_step: int = 0) -> None:
        self.stage1.reset()
        self.stage2.reset()
        self.step_idx = int(start_step)

    def capture_state(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "stage1": self.stage1.capture_state(),
            "stage2": self.stage2.capture_state(),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.step_idx = int(state["step_idx"])
        self.stage1.restore_state(state["stage1"])
        self.stage2.restore_state(state["stage2"])

    def step(self, obs: Any) -> Any:
        if self.step_idx < self.handoff_step:
            act = self.stage1.step(obs)
        else:
            act = self.stage2.step(obs)
        self.step_idx += 1
        return act


def compile_hierarchical_recurrent_policy_numpy(
    policy: dict[str, Any],
) -> CompiledHierarchicalRecurrentPolicyNumpy:
    """Compile a ``humanoid-robotics/anthro-hierarchical-recurrent-policy/1`` JSON dict."""
    return CompiledHierarchicalRecurrentPolicyNumpy(policy)


def compile_recurrent_policy_numpy(policy: dict[str, Any]) -> CompiledRecurrentPolicyNumpy:
    """Compile a ``humanoid-robotics/anthro-recurrent-policy/1`` JSON dict for fast rollout."""
    return CompiledRecurrentPolicyNumpy(policy)


def is_recurrent_policy(policy: dict[str, Any] | None) -> bool:
    """Return True if ``policy`` uses single-skill or hierarchical recurrent GRU schema."""
    return isinstance(policy, dict) and policy.get("schema") in (
        RECURRENT_POLICY_SCHEMA,
        HIERARCHICAL_RECURRENT_POLICY_SCHEMA,
    )


def compile_any_policy_numpy(policy: dict[str, Any]) -> Any:
    """Compile a stateless MLP, single recurrent GRU, or hierarchical 2-skill GRU policy."""
    if is_hierarchical_recurrent_policy(policy):
        return compile_hierarchical_recurrent_policy_numpy(policy)
    if is_recurrent_policy(policy):
        return compile_recurrent_policy_numpy(policy)
    from rl.export_policy import compile_policy_numpy

    return compile_policy_numpy(policy)


def reset_any_policy_numpy(compiled: Any) -> None:
    """Reset recurrent hidden state if ``compiled`` is stateful; no-op for stateless MLP."""
    if compiled is not None and hasattr(compiled, "reset"):
        compiled.reset()


def step_any_policy_numpy(compiled: Any, obs: Any) -> Any:
    """Run one inference step for either a compiled recurrent or stateless MLP policy."""
    if hasattr(compiled, "step"):
        return compiled.step(obs)
    from rl.export_policy import infer_compiled_policy_numpy

    return infer_compiled_policy_numpy(compiled, obs)


def build_recurrent_policy_dict(
    *,
    task: str,
    task_family: str,
    obs_dim: int,
    branches: dict[str, dict[str, Any]],
    obs_mean: Sequence[float] | Any,
    obs_std: Sequence[float] | Any,
    obs_clip: float = OBS_CLIP_DEFAULT,
    policy_quality: str = "distilled_qp_decoupled_gru",
    physics_xml_path: Path = DEFAULT_PHYSICS_XML_PATH,
    training_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and validate a pure-ASCII ``anthro-recurrent-policy/1`` JSON dict."""
    mean_list = [float(v) for v in (obs_mean.tolist() if hasattr(obs_mean, "tolist") else obs_mean)]
    std_list = [float(v) for v in (obs_std.tolist() if hasattr(obs_std, "tolist") else obs_std)]
    payload: dict[str, Any] = {
        "schema": RECURRENT_POLICY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": False,
        "bioprinted_skin_used": False,
        "robot_id": ROBOT_ID,
        "physics_xml_sha256": compute_file_sha256(physics_xml_path),
        "task_family": str(task_family),
        "task": str(task),
        "policy_quality": str(policy_quality),
        "obs_dim": int(obs_dim),
        "base_obs_dim": OBS_DIM,
        "extra_obs_dim": int(obs_dim) - OBS_DIM,
        "action_dim": ACTION_DIM,
        "action_range": [0.0, 1.0],
        "action_squash": "clip_0_1",
        "obs_mean": mean_list,
        "obs_std": std_list,
        "obs_clip": float(obs_clip),
        "branches": branches,
        "training_metadata": dict(training_metadata) if training_metadata else {},
        "disclaimer": (
            "SIMULATION ONLY: Experimental recurrent decoupled policy for the Anthro-01 "
            "digital concept. Not qualified for physical robot operation, protective "
            "functions, or manufacturing release."
        ),
    }
    validate_recurrent_policy_dict(payload)
    return payload


def build_hierarchical_recurrent_policy_dict(
    *,
    task: str,
    task_family: str,
    handoff_step: int,
    stage1_policy: dict[str, Any],
    stage2_policy: dict[str, Any],
    policy_quality: str = "distilled_qp_hierarchical_gru",
    physics_xml_path: Path = DEFAULT_PHYSICS_XML_PATH,
    training_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and validate a pure-ASCII 2-skill ``anthro-hierarchical-recurrent-policy/1`` dict."""
    validate_recurrent_policy_dict(stage1_policy)
    validate_recurrent_policy_dict(stage2_policy)
    obs_dim = int(stage1_policy["obs_dim"])
    if int(stage2_policy["obs_dim"]) != obs_dim:
        raise ValueError(
            f"Stage-1 obs_dim {obs_dim} != Stage-2 obs_dim {stage2_policy['obs_dim']}"
        )
    payload: dict[str, Any] = {
        "schema": HIERARCHICAL_RECURRENT_POLICY_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": False,
        "bioprinted_skin_used": False,
        "robot_id": ROBOT_ID,
        "physics_xml_sha256": compute_file_sha256(physics_xml_path),
        "task_family": str(task_family),
        "task": str(task),
        "policy_quality": str(policy_quality),
        "obs_dim": obs_dim,
        "base_obs_dim": OBS_DIM,
        "extra_obs_dim": obs_dim - OBS_DIM,
        "action_dim": ACTION_DIM,
        "action_range": [0.0, 1.0],
        "action_squash": "clip_0_1",
        "handoff_step": int(handoff_step),
        "skills": {
            "stage1": stage1_policy,
            "stage2": stage2_policy,
        },
        "training_metadata": dict(training_metadata) if training_metadata else {},
        "disclaimer": (
            "SIMULATION ONLY: Experimental hierarchical 2-skill recurrent decoupled policy for the "
            "Anthro-01 digital concept. Not qualified for physical robot operation, protective "
            "functions, or manufacturing release."
        ),
    }
    validate_hierarchical_recurrent_policy_dict(payload)
    return payload


def verify_hierarchical_recurrent_policy_parity(
    policy: dict[str, Any],
    *,
    seq_steps: int = 16,
    seed: int = 27,
) -> dict[str, Any]:
    """Verify 16-step stdlib-vs-NumPy float32 parity spanning the Stage-1 -> Stage-2 handoff."""
    import numpy as np

    validate_hierarchical_recurrent_policy_dict(policy)
    obs_dim = int(policy["obs_dim"])
    handoff_step = int(policy["handoff_step"])
    n_steps = max(2, int(seq_steps))
    start_step = max(0, handoff_step - (n_steps // 2))

    compiled = compile_hierarchical_recurrent_policy_numpy(policy)
    compiled.reset(start_step=start_step)
    state_std = init_hierarchical_recurrent_state_stdlib(policy, start_step=start_step)

    rng = np.random.default_rng(int(seed))
    max_abs_diff = 0.0
    step_records: list[dict[str, Any]] = []
    for t in range(n_steps):
        cur_step = start_step + t
        active_skill = "stage1" if cur_step < handoff_step else "stage2"
        obs = rng.normal(0.0, 0.5, size=(obs_dim,)).astype(np.float32)
        act_np = compiled.step(obs)
        act_std_list, state_std = infer_hierarchical_recurrent_step_stdlib(
            policy, obs.tolist(), state_std
        )
        act_std = np.asarray(act_std_list, dtype=np.float32)
        diff = float(np.max(np.abs(act_np - act_std)))
        max_abs_diff = max(max_abs_diff, diff)
        step_records.append(
            {
                "step": int(cur_step),
                "active_skill": active_skill,
                "obs_f32_b64": encode_f32_b64(obs.tolist()),
                "action_f32_b64": encode_f32_b64(act_np.tolist()),
                "max_abs_diff_stdlib_vs_numpy": diff,
            }
        )

    return {
        "schema": HIERARCHICAL_RECURRENT_PARITY_FIXTURE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "task": str(policy.get("task", "")),
        "obs_dim": obs_dim,
        "action_dim": ACTION_DIM,
        "handoff_step": handoff_step,
        "start_step": int(start_step),
        "seq_steps": int(n_steps),
        "max_abs_diff_stdlib_vs_numpy": float(max_abs_diff),
        "passed": bool(max_abs_diff < 1e-5),
        "steps": step_records,
    }


def verify_hierarchical_recurrent_parity_fixture_stdlib(
    policy: dict[str, Any],
    fixture: dict[str, Any],
) -> float:
    """Re-execute a saved cross-handoff hierarchical parity fixture in pure stdlib Python."""
    validate_hierarchical_recurrent_policy_dict(policy)
    obs_dim = int(policy["obs_dim"])
    start_step = int(fixture.get("start_step", 0))
    state = init_hierarchical_recurrent_state_stdlib(policy, start_step=start_step)
    max_err = 0.0
    for rec in fixture["steps"]:
        obs = decode_f32_b64(rec["obs_f32_b64"], obs_dim)
        expected = decode_f32_b64(rec["action_f32_b64"], ACTION_DIM)
        out, state = infer_hierarchical_recurrent_step_stdlib(policy, obs, state)
        for a, b in zip(out, expected, strict=True):
            if not (math.isfinite(a) and 0.0 <= a <= 1.0):
                raise ValueError(f"Non-finite or out-of-range action {a}")
            err = abs(a - float(b))
            if err > max_err:
                max_err = err
    return float(max_err)


def verify_recurrent_policy_parity(
    policy: dict[str, Any],
    *,
    seq_steps: int = 16,
    seed: int = 24,
) -> dict[str, Any]:
    """Verify sequential multi-step float32 stdlib-vs-NumPy parity over ``seq_steps``."""
    if is_hierarchical_recurrent_policy(policy):
        return verify_hierarchical_recurrent_policy_parity(
            policy, seq_steps=seq_steps, seed=seed
        )
    import numpy as np

    validate_recurrent_policy_dict(policy)
    obs_dim = int(policy["obs_dim"])
    compiled = compile_recurrent_policy_numpy(policy)
    compiled.reset()
    state_std = init_recurrent_hidden_stdlib(policy)

    rng = np.random.default_rng(int(seed))
    max_abs_diff = 0.0
    step_records: list[dict[str, Any]] = []
    for t in range(int(seq_steps)):
        obs = rng.normal(0.0, 0.5, size=(obs_dim,)).astype(np.float32)
        act_np = compiled.step(obs)
        act_std_list, state_std = infer_recurrent_step_stdlib(policy, obs.tolist(), state_std)
        act_std = np.asarray(act_std_list, dtype=np.float32)
        diff = float(np.max(np.abs(act_np - act_std)))
        max_abs_diff = max(max_abs_diff, diff)
        step_records.append(
            {
                "step": int(t),
                "obs_f32_b64": encode_f32_b64(obs.tolist()),
                "action_f32_b64": encode_f32_b64(act_np.tolist()),
                "max_abs_diff_stdlib_vs_numpy": diff,
            }
        )

    return {
        "schema": RECURRENT_PARITY_FIXTURE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "task": str(policy.get("task", "")),
        "obs_dim": obs_dim,
        "action_dim": ACTION_DIM,
        "seq_steps": int(seq_steps),
        "max_abs_diff_stdlib_vs_numpy": float(max_abs_diff),
        "passed": bool(max_abs_diff < 1e-5),
        "steps": step_records,
    }


def verify_recurrent_parity_fixture_stdlib(
    policy: dict[str, Any],
    fixture: dict[str, Any],
) -> float:
    """Re-execute a saved multi-step parity fixture in pure stdlib Python (zero deps)."""
    if is_hierarchical_recurrent_policy(policy):
        return verify_hierarchical_recurrent_parity_fixture_stdlib(policy, fixture)
    validate_recurrent_policy_dict(policy)
    obs_dim = int(policy["obs_dim"])
    state = init_recurrent_hidden_stdlib(policy)
    max_err = 0.0
    for rec in fixture["steps"]:
        obs = decode_f32_b64(rec["obs_f32_b64"], obs_dim)
        expected = decode_f32_b64(rec["action_f32_b64"], ACTION_DIM)
        out, state = infer_recurrent_step_stdlib(policy, obs, state)
        for a, b in zip(out, expected, strict=True):
            if not (math.isfinite(a) and 0.0 <= a <= 1.0):
                raise ValueError(f"Non-finite or out-of-range action {a}")
            err = abs(a - float(b))
            if err > max_err:
                max_err = err
    return float(max_err)


def build_torch_decoupled_gru(
    obs_dim: int,
    *,
    bal_dim: int = 128,
    man_dim: int = 128,
    residual_skip: bool = True,
    physics_xml_path: Path | str = DEFAULT_PHYSICS_XML_PATH,
) -> Any:
    """Build PyTorch ``DecoupledAnthroGRU`` supporting full-episode truncated BPTT."""
    import torch

    bal_idx, man_idx = da.load_muscle_branch_partition(physics_xml_path)

    class _GRUBranch(torch.nn.Module):
        def __init__(self, in_d: int, hidden_d: int, out_d: int, use_skip: bool) -> None:
            super().__init__()
            self.enc_dim = int(hidden_d)
            self.hidden_dim = int(hidden_d)
            self.out_dim = int(out_d)
            self.residual_skip = bool(use_skip)
            self.enc = torch.nn.Linear(int(in_d), self.enc_dim)
            self.gru = torch.nn.GRU(
                input_size=self.enc_dim,
                hidden_size=self.hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.head = torch.nn.Linear(self.hidden_dim, self.out_dim)
            torch.nn.init.orthogonal_(self.enc.weight, gain=math.sqrt(2.0))
            torch.nn.init.zeros_(self.enc.bias)
            g_scale = 0.35 if self.residual_skip else 1.0
            for name, param in self.gru.named_parameters():
                if "weight_ih" in name:
                    torch.nn.init.xavier_uniform_(param, gain=g_scale)
                elif "weight_hh" in name:
                    torch.nn.init.orthogonal_(param, gain=g_scale)
                elif "bias" in name:
                    torch.nn.init.zeros_(param)
            torch.nn.init.orthogonal_(self.head.weight, gain=0.05)
            torch.nn.init.constant_(self.head.bias, 0.05)

        def forward(
            self, x_seq: torch.Tensor, h0: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            e = torch.tanh(self.enc(x_seq))
            g_out, h_n = self.gru(e, h0)
            feat = (e + g_out) if self.residual_skip else g_out
            return self.head(feat), h_n

        def export_branch_dict(self, actuator_indices: Sequence[int]) -> dict[str, Any]:
            def _enc_t(t: torch.Tensor) -> str:
                arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
                return encode_f32_b64(arr.reshape(-1).tolist())

            return {
                "enc_dim": self.enc_dim,
                "hidden_dim": self.hidden_dim,
                "residual_skip": self.residual_skip,
                "actuator_indices": [int(i) for i in actuator_indices],
                "enc_w_f32_b64": _enc_t(self.enc.weight),
                "enc_b_f32_b64": _enc_t(self.enc.bias),
                "gru_w_ih_f32_b64": _enc_t(self.gru.weight_ih_l0),
                "gru_b_ih_f32_b64": _enc_t(self.gru.bias_ih_l0),
                "gru_w_hh_f32_b64": _enc_t(self.gru.weight_hh_l0),
                "gru_b_hh_f32_b64": _enc_t(self.gru.bias_hh_l0),
                "head_w_f32_b64": _enc_t(self.head.weight),
                "head_b_f32_b64": _enc_t(self.head.bias),
            }

    class DecoupledAnthroGRU(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.bal_dim = int(bal_dim)
            self.man_dim = int(man_dim)
            self.residual_skip = bool(residual_skip)
            self.bal_indices = bal_idx
            self.man_indices = man_idx
            self.register_buffer("bal_idx_t", torch.tensor(bal_idx, dtype=torch.long))
            self.register_buffer("man_idx_t", torch.tensor(man_idx, dtype=torch.long))
            self.bal_branch = _GRUBranch(
                self.obs_dim, self.bal_dim, len(bal_idx), self.residual_skip
            )
            self.man_branch = _GRUBranch(
                self.obs_dim, self.man_dim, len(man_idx), self.residual_skip
            )

        def forward_branches(
            self,
            x_seq: torch.Tensor,
            h_bal: torch.Tensor | None = None,
            h_man: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            yb, hb_n = self.bal_branch(x_seq, h_bal)
            ym, hm_n = self.man_branch(x_seq, h_man)
            return yb, ym, hb_n, hm_n

        def forward(
            self,
            x_seq: torch.Tensor,
            h_bal: torch.Tensor | None = None,
            h_man: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            yb, ym, hb_n, hm_n = self.forward_branches(x_seq, h_bal, h_man)
            out = torch.empty(
                (x_seq.shape[0], x_seq.shape[1], ACTION_DIM),
                dtype=yb.dtype,
                device=x_seq.device,
            )
            out.index_copy_(2, self.bal_idx_t, yb)
            out.index_copy_(2, self.man_idx_t, ym)
            return out, hb_n, hm_n

        def export_branches(self) -> dict[str, dict[str, Any]]:
            return {
                "balance": self.bal_branch.export_branch_dict(self.bal_indices),
                "manip": self.man_branch.export_branch_dict(self.man_indices),
            }

    return DecoupledAnthroGRU()


class DecoupledGRUSequenceTrainer:
    """Carried-state truncated-BPTT GPU/CPU trainer for ``DecoupledAnthroGRU``.

    Accepts a list of contiguous episodes ``[(obs_norm_ep, act_ep), ...]`` so
    each branch's GRU hidden state carries continuously from ``t = 0`` through
    the full episode horizon (``chunk_len = 128`` truncated BPTT chunks),
    preventing hidden-state mismatch between training and closed-loop rollouts.
    """

    def __init__(
        self,
        obs_dim: int,
        *,
        bal_dim: int = 128,
        man_dim: int = 128,
        residual_skip: bool = True,
        seed: int = 24,
        device: str = "auto",
        weight_decay: float = 1e-5,
    ) -> None:
        import torch

        torch.manual_seed(int(seed))
        if (device == "cuda" or device == "auto") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        self._torch = torch
        self.device = torch.device(
            "cuda"
            if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        self.model = build_torch_decoupled_gru(
            obs_dim, bal_dim=bal_dim, man_dim=man_dim, residual_skip=residual_skip
        ).to(self.device)
        self._weight_decay = float(weight_decay)

    def train_episodes(
        self,
        ep_obs_norm: Sequence[Any],
        ep_act: Sequence[Any],
        f0_weights: Any,
        *,
        epochs: int = 90,
        ep_batch_size: int = 16,
        chunk_len: int = 128,
        lr: float = 1.5e-3,
        transition_weight: float = 0.0,
        ep_step_weights: Sequence[Any] | None = None,
        ep_bal_step_weights: Sequence[Any] | None = None,
        ep_man_step_weights: Sequence[Any] | None = None,
        torque_ops: dict[str, Any] | None = None,
        torque_loss_weight: float = 0.0,
        man_weight_cap: float = 1.8,
        rng: Any = None,
    ) -> tuple[float, float]:
        import numpy as np

        torch = self._torch
        n_eps = len(ep_obs_norm)
        if n_eps == 0:
            return 0.0, 0.0

        opt_bal = torch.optim.AdamW(
            self.model.bal_branch.parameters(), lr=float(lr), weight_decay=self._weight_decay
        )
        opt_man = torch.optim.AdamW(
            self.model.man_branch.parameters(), lr=float(lr) * 1.15, weight_decay=self._weight_decay
        )
        sched_bal = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_bal, T_max=max(1, int(epochs)), eta_min=max(2e-5, float(lr) * 0.03)
        )
        sched_man = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_man, T_max=max(1, int(epochs)), eta_min=max(2e-5, float(lr) * 0.03)
        )

        bal_idx = self.model.bal_idx_t
        man_idx = self.model.man_idx_t
        w_all = torch.from_numpy(np.asarray(f0_weights, dtype=np.float32)).to(self.device)
        w_bal = torch.clamp(w_all.index_select(0, bal_idx), 0.6, 2.5).reshape(1, 1, -1)
        w_bal = w_bal / torch.mean(w_bal)
        w_man = torch.clamp(
            w_all.index_select(0, man_idx), 0.8, max(1.8, float(man_weight_cap))
        ).reshape(1, 1, -1)
        w_man = w_man / torch.mean(w_man)

        t_w = max(0.0, float(torque_loss_weight))
        bal_op_t: Any = None
        man_op_t: Any = None
        if t_w > 0.0 and torque_ops is not None:
            bal_op_t = torch.from_numpy(
                np.asarray(torque_ops["bal_op"], dtype=np.float32)
            ).to(self.device)
            man_op_t = torch.from_numpy(
                np.asarray(torque_ops["man_op"], dtype=np.float32)
            ).to(self.device)

        # Pre-pad all episodes into contiguous GPU tensors + branch-split validity masks once.
        lengths = [int(o.shape[0]) for o in ep_obs_norm]
        max_len = max(lengths)
        obs_dim = int(ep_obs_norm[0].shape[1])
        x_pad = np.zeros((n_eps, max_len, obs_dim), dtype=np.float32)
        y_pad = np.zeros((n_eps, max_len, ACTION_DIM), dtype=np.float32)
        m_bal_pad = np.zeros((n_eps, max_len, 1), dtype=np.float32)
        m_man_pad = np.zeros((n_eps, max_len, 1), dtype=np.float32)
        for w_name, w_seq in (
            ("ep_step_weights", ep_step_weights),
            ("ep_bal_step_weights", ep_bal_step_weights),
            ("ep_man_step_weights", ep_man_step_weights),
        ):
            if w_seq is not None and len(w_seq) != n_eps:
                raise ValueError(f"{w_name} len {len(w_seq)} != n_eps {n_eps}")
        tw = max(0.0, float(transition_weight))
        for i, (o_ep, a_ep) in enumerate(zip(ep_obs_norm, ep_act, strict=True)):
            t_len = int(o_ep.shape[0])
            x_pad[i, :t_len] = o_ep
            y_pad[i, :t_len] = a_ep
            if tw > 0.0 and t_len > 1:
                da = np.zeros((t_len,), dtype=np.float32)
                da[1:] = np.linalg.norm(
                    np.asarray(a_ep[1:], dtype=np.float32)
                    - np.asarray(a_ep[:-1], dtype=np.float32),
                    axis=1,
                )
                med = float(np.median(da[1:]))
                scale = max(1e-4, med)
                w_base = (1.0 + tw * np.clip(da / scale, 0.0, 4.0)).astype(np.float32, copy=False)
            else:
                w_base = np.ones((t_len,), dtype=np.float32)
            m_bal_pad[i, :t_len, 0] = w_base
            m_man_pad[i, :t_len, 0] = w_base
            if ep_step_weights is not None:
                sw = np.asarray(ep_step_weights[i], dtype=np.float32).reshape(-1)
                if int(sw.shape[0]) != t_len:
                    raise ValueError(
                        f"ep_step_weights[{i}] len {sw.shape[0]} != episode len {t_len}"
                    )
                sw_pos = np.maximum(sw, np.float32(0.0))
                m_bal_pad[i, :t_len, 0] *= sw_pos
                m_man_pad[i, :t_len, 0] *= sw_pos
            if ep_bal_step_weights is not None:
                sw_b = np.asarray(ep_bal_step_weights[i], dtype=np.float32).reshape(-1)
                if int(sw_b.shape[0]) != t_len:
                    raise ValueError(
                        f"ep_bal_step_weights[{i}] len {sw_b.shape[0]} != episode len {t_len}"
                    )
                m_bal_pad[i, :t_len, 0] *= np.maximum(sw_b, np.float32(0.0))
            if ep_man_step_weights is not None:
                sw_m = np.asarray(ep_man_step_weights[i], dtype=np.float32).reshape(-1)
                if int(sw_m.shape[0]) != t_len:
                    raise ValueError(
                        f"ep_man_step_weights[{i}] len {sw_m.shape[0]} != episode len {t_len}"
                    )
                m_man_pad[i, :t_len, 0] *= np.maximum(sw_m, np.float32(0.0))

        x_t = torch.from_numpy(x_pad).to(self.device)
        y_t = torch.from_numpy(y_pad).to(self.device)
        mb_all_t = torch.from_numpy(m_bal_pad).to(self.device)
        mm_all_t = torch.from_numpy(m_man_pad).to(self.device)
        yb_t = y_t.index_select(2, bal_idx)
        ym_t = y_t.index_select(2, man_idx)

        self.model.train()
        last_b = 0.0
        last_m = 0.0
        bsize = max(1, min(int(ep_batch_size), n_eps))
        clen = max(16, int(chunk_len))

        for _ in range(int(epochs)):
            if rng is not None:
                order = rng.permutation(n_eps).tolist()
            else:
                order = list(range(n_eps))
                random.shuffle(order)

            eb = 0.0
            em = 0.0
            nc = 0
            for b0 in range(0, n_eps, bsize):
                b_idx = torch.tensor(order[b0 : b0 + bsize], dtype=torch.long, device=self.device)
                xb = x_t.index_select(0, b_idx)
                ybb = yb_t.index_select(0, b_idx)
                ymb = ym_t.index_select(0, b_idx)
                mb_b = mb_all_t.index_select(0, b_idx)
                mb_m = mm_all_t.index_select(0, b_idx)
                b_max_t = max(lengths[i] for i in order[b0 : b0 + bsize])

                h_bal: Any = None
                h_man: Any = None
                for t0 in range(0, b_max_t, clen):
                    t1 = min(b_max_t, t0 + clen)
                    mc_b = mb_b[:, t0:t1, :]
                    mc_m = mb_m[:, t0:t1, :]
                    denom_b = torch.clamp(mc_b.sum(), min=1.0)
                    denom_m = torch.clamp(mc_m.sum(), min=1.0)
                    pb, pm, h_bal, h_man = self.model.forward_branches(
                        xb[:, t0:t1, :], h_bal, h_man
                    )
                    err_b = pb - ybb[:, t0:t1, :]
                    err_m = pm - ymb[:, t0:t1, :]
                    lb = (mc_b * w_bal * (err_b**2)).sum() / (
                        denom_b * float(yb_t.shape[2])
                    )
                    lm = (mc_m * w_man * (err_m**2)).sum() / (
                        denom_m * float(ym_t.shape[2])
                    )
                    if bal_op_t is not None and man_op_t is not None:
                        tau_err_b = torch.matmul(err_b, bal_op_t)
                        tau_err_m = torch.matmul(err_m, man_op_t)
                        lb = lb + t_w * (mc_b * (tau_err_b**2)).sum() / (
                            denom_b * float(bal_op_t.shape[1])
                        )
                        lm = lm + t_w * (mc_m * (tau_err_m**2)).sum() / (
                            denom_m * float(man_op_t.shape[1])
                        )
                    opt_bal.zero_grad(set_to_none=True)
                    opt_man.zero_grad(set_to_none=True)
                    lb.backward()
                    lm.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.bal_branch.parameters(), 2.0)
                    torch.nn.utils.clip_grad_norm_(self.model.man_branch.parameters(), 2.0)
                    opt_bal.step()
                    opt_man.step()
                    # Detach hidden states across truncated BPTT chunks while preserving continuity!
                    h_bal = h_bal.detach()
                    h_man = h_man.detach()
                    eb += float(lb.detach().cpu().item())
                    em += float(lm.detach().cpu().item())
                    nc += 1

            sched_bal.step()
            sched_man.step()
            last_b = eb / max(1, nc)
            last_m = em / max(1, nc)
        return float(last_b), float(last_m)

    def export_branches(self) -> dict[str, dict[str, Any]]:
        return self.model.export_branches()

    def load_branches_from_policy(self, policy: dict[str, Any]) -> None:
        """Warm-start ``bal_branch`` and ``man_branch`` weights from a validated GRU policy dict."""
        import numpy as np

        validate_recurrent_policy_dict(policy)
        if int(policy["obs_dim"]) != int(self.model.obs_dim):
            raise ValueError(
                f"Policy obs_dim {policy['obs_dim']} != trainer obs_dim {self.model.obs_dim}"
            )
        torch = self._torch
        branches = policy["branches"]
        with torch.no_grad():
            for bname, mod in (
                ("balance", self.model.bal_branch),
                ("manip", self.model.man_branch),
            ):
                br = branches[bname]
                enc_d = int(br["enc_dim"])
                h_d = int(br["hidden_dim"])
                out_d = len(br["actuator_indices"])
                if enc_d != int(mod.enc_dim) or h_d != int(mod.hidden_dim) or out_d != int(mod.out_dim):
                    raise ValueError(
                        f"Branch {bname!r} dims ({enc_d}, {h_d}, {out_d}) != "
                        f"trainer ({mod.enc_dim}, {mod.hidden_dim}, {mod.out_dim})"
                    )
                if bool(br.get("residual_skip", False)) != bool(mod.residual_skip):
                    raise ValueError(
                        f"Branch {bname!r} residual_skip mismatch: "
                        f"{br.get('residual_skip')} != {mod.residual_skip}"
                    )

                def _dec_t(field: str, shape: tuple[int, ...]) -> Any:
                    raw = base64.b64decode(br[field].encode("ascii"), validate=True)
                    arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
                    return torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)

                mod.enc.weight.copy_(_dec_t("enc_w_f32_b64", (enc_d, self.model.obs_dim)))
                mod.enc.bias.copy_(_dec_t("enc_b_f32_b64", (enc_d,)))
                mod.gru.weight_ih_l0.copy_(_dec_t("gru_w_ih_f32_b64", (3 * h_d, enc_d)))
                mod.gru.bias_ih_l0.copy_(_dec_t("gru_b_ih_f32_b64", (3 * h_d,)))
                mod.gru.weight_hh_l0.copy_(_dec_t("gru_w_hh_f32_b64", (3 * h_d, h_d)))
                mod.gru.bias_hh_l0.copy_(_dec_t("gru_b_hh_f32_b64", (3 * h_d,)))
                mod.head.weight.copy_(_dec_t("head_w_f32_b64", (out_d, h_d)))
                mod.head.bias.copy_(_dec_t("head_b_f32_b64", (out_d,)))


def make_synthetic_recurrent_policy_stdlib(
    *,
    obs_dim: int = OBS_DIM,
    bal_dim: int = 16,
    man_dim: int = 16,
    seed: int = 24,
) -> dict[str, Any]:
    """Create a small deterministic pure-stdlib recurrent policy for unit tests."""
    bal_idx, man_idx = da.load_muscle_branch_partition()
    prng = random.Random(int(seed))

    def _rand_b64(n: int, scale: float) -> str:
        vals = [prng.uniform(-scale, scale) for _ in range(n)]
        raw = struct.pack(f"<{n}f", *vals)
        return base64.b64encode(raw).decode("ascii")

    def _branch(idx: Sequence[int], h_d: int) -> dict[str, Any]:
        out_d = len(idx)
        return {
            "enc_dim": int(h_d),
            "hidden_dim": int(h_d),
            "residual_skip": True,
            "actuator_indices": [int(i) for i in idx],
            "enc_w_f32_b64": _rand_b64(h_d * obs_dim, 0.04),
            "enc_b_f32_b64": _rand_b64(h_d, 0.05),
            "gru_w_ih_f32_b64": _rand_b64(3 * h_d * h_d, 0.12),
            "gru_b_ih_f32_b64": _rand_b64(3 * h_d, 0.05),
            "gru_w_hh_f32_b64": _rand_b64(3 * h_d * h_d, 0.12),
            "gru_b_hh_f32_b64": _rand_b64(3 * h_d, 0.05),
            "head_w_f32_b64": _rand_b64(out_d * h_d, 0.12),
            "head_b_f32_b64": _rand_b64(out_d, 0.15),
        }

    return build_recurrent_policy_dict(
        task="stand_balance" if obs_dim == OBS_DIM else "modular_plastic_assembly",
        task_family="locomotion" if obs_dim == OBS_DIM else "assembly",
        obs_dim=obs_dim,
        branches={
            "balance": _branch(bal_idx, bal_dim),
            "manip": _branch(man_idx, man_dim),
        },
        obs_mean=[0.0] * obs_dim,
        obs_std=[1.0] * obs_dim,
        policy_quality="unit_test_recurrent",
    )


def make_synthetic_hierarchical_recurrent_policy_stdlib(
    *,
    obs_dim: int = OBS_DIM + 16,
    handoff_step: int = 1070,
    bal_dim: int = 16,
    man_dim: int = 16,
    task: str = "fruit_juicing",
    task_family: str = "domestic",
    seed: int = 27,
) -> dict[str, Any]:
    """Create a small deterministic pure-stdlib 2-skill hierarchical recurrent policy."""
    s1 = make_synthetic_recurrent_policy_stdlib(
        obs_dim=obs_dim, bal_dim=bal_dim, man_dim=man_dim, seed=int(seed)
    )
    s2 = make_synthetic_recurrent_policy_stdlib(
        obs_dim=obs_dim, bal_dim=bal_dim, man_dim=man_dim, seed=int(seed) + 101
    )
    s1["task"] = str(task)
    s1["task_family"] = str(task_family)
    s2["task"] = str(task)
    s2["task_family"] = str(task_family)
    return build_hierarchical_recurrent_policy_dict(
        task=task,
        task_family=task_family,
        handoff_step=int(handoff_step),
        stage1_policy=s1,
        stage2_policy=s2,
        policy_quality="unit_test_hierarchical_recurrent",
    )
