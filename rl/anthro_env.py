# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Gymnasium RL environment for Anthro-01 on ``anthro01_physics.xml``.

Supports two tasks over the 416 Hill-type musculotendon actuators:

- ``stand_balance``: upright standing posture and COM-over-support balance
- ``track_reference_gait``: periodic normative gait tracking backed by
  ``rl/reference_gait.py``

Uses MuJoCo 4.1.0 named access (``data.body(...)``, ``data.sensor(...)``) and
declarative foot touch sensors (``r_foot``, ``r_toes``, ``l_foot``, ``l_toes``).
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

from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    CONTACT_THRESHOLD_N,
    DEFAULT_PHYSICS_XML_PATH,
    OBS_DIM,
    OBS_LAYOUT,
)
from rl.reference_gait import (  # noqa: E402
    DEFAULT_RIG_MANIFEST_PATH,
    apply_equality_couplings,
    build_standing_qpos,
    load_rig_manifest,
    sample_reference_qpos,
)

SUPPORTED_TASKS: tuple[str, ...] = ("stand_balance", "track_reference_gait")
OBS_BOUND = 1e6
COLLAPSE_PELVIS_Z = 0.45
ANTHRO_NQ = 129
ANTHRO_NV = 128
ANTHRO_NBODY = 104

JOINT_GROUP_NAMES: tuple[str, ...] = ("legs", "trunk", "arms", "hands")
DEFAULT_IMITATION_GROUP_WEIGHTS: dict[str, float] = {
    "legs": 4.0,
    "trunk": 2.0,
    "arms": 1.0,
    "hands": 0.1,
}
UNIFORM_IMITATION_GROUP_WEIGHTS: dict[str, float] = {
    "legs": 1.0,
    "trunk": 1.0,
    "arms": 1.0,
    "hands": 1.0,
}

_LEG_BODY_PREFIXES: tuple[str, ...] = (
    "femur_",
    "tibia_",
    "talus_",
    "calcn_",
    "toes_",
    "patella_",
)
_HAND_BODY_PREFIXES: tuple[str, ...] = (
    "lunate_",
    "firstmc_",
    "proximal_thumb_",
    "distal_thumb_",
    "2proxph_",
    "3proxph_",
    "4proxph_",
    "5proxph_",
    "midph",
    "distph",
)
_ARM_BODY_PREFIXES: tuple[str, ...] = (
    "clavicle_",
    "clavphant_",
    "scapula_",
    "scapphant_",
    "humphant",
    "humerus_",
    "ulna_",
    "radius_",
)


def classify_joint_group(joint_meta: dict[str, Any]) -> str:
    """Map an internal Anthro-01 joint from ``rig-manifest.json`` to an anatomical group."""
    body = str(joint_meta["body"])
    if body.startswith(_LEG_BODY_PREFIXES):
        return "legs"
    if body.startswith("lumbar") or body == "Abdomen":
        return "trunk"
    if body.startswith(_HAND_BODY_PREFIXES):
        return "hands"
    if body.startswith(_ARM_BODY_PREFIXES):
        return "arms"
    raise ValueError(
        f"Unclassified Anthro-01 joint body {body!r} for joint {joint_meta.get('name')!r}"
    )


def parse_imitation_weights_spec(spec: str) -> dict[str, float]:
    """Parse ``default`` / ``uniform`` or ``group=val,...`` imitation group weights."""
    cleaned = spec.strip().lower()
    if cleaned in ("", "default", "locomotion"):
        return dict(DEFAULT_IMITATION_GROUP_WEIGHTS)
    if cleaned == "uniform":
        return dict(UNIFORM_IMITATION_GROUP_WEIGHTS)
    resolved = dict(DEFAULT_IMITATION_GROUP_WEIGHTS)
    for item in cleaned.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"Invalid imitation weight token {part!r}; expected group=value "
                f"(valid groups: {', '.join(JOINT_GROUP_NAMES)})"
            )
        key, raw_val = part.split("=", 1)
        key = key.strip()
        if key not in JOINT_GROUP_NAMES:
            raise ValueError(
                f"Unknown imitation joint group {key!r}; expected one of: {', '.join(JOINT_GROUP_NAMES)}"
            )
        val = float(raw_val.strip())
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Imitation weight for {key!r} must be finite and >= 0, got {val!r}")
        resolved[key] = val
    if sum(resolved.values()) <= 0.0:
        raise ValueError("At least one imitation group weight must be positive")
    return resolved


def build_imitation_weight_vector(
    rig_manifest: dict[str, Any],
    group_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, list[int]]]:
    """Build normalized per-DOF imitation MSE weights for ``qpos[7:129]``."""
    resolved = dict(DEFAULT_IMITATION_GROUP_WEIGHTS)
    if group_weights is not None:
        for key, raw_val in group_weights.items():
            if key not in JOINT_GROUP_NAMES:
                raise ValueError(
                    f"Unknown imitation joint group {key!r}; "
                    f"expected one of: {', '.join(JOINT_GROUP_NAMES)}"
                )
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"Imitation weight for {key!r} must be finite and >= 0, got {val!r}"
                )
            resolved[key] = val

    nq_internal = int(rig_manifest["model_summary"]["nq"]) - 7
    raw_weights = np.zeros(nq_internal, dtype=np.float64)
    group_indices: dict[str, list[int]] = {name: [] for name in JOINT_GROUP_NAMES}

    for joint in rig_manifest["joints"]:
        if joint["type"] == "free":
            continue
        idx = int(joint["qposadr"]) - 7
        if idx < 0 or idx >= nq_internal:
            raise ValueError(
                f"Unexpected internal joint qposadr {joint['qposadr']} for {joint['name']!r}"
            )
        group = classify_joint_group(joint)
        group_indices[group].append(idx)
        raw_weights[idx] = resolved[group]

    total = float(np.sum(raw_weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Imitation weight vector must have strictly positive total weight")
    return raw_weights / total, resolved, group_indices


class AnthroEnv(gym.Env):
    """Whole-body musculoskeletal Gymnasium environment for Anthro-01."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 100}

    def __init__(
        self,
        task: str = "stand_balance",
        *,
        frame_skip: int = 5,
        max_episode_steps: int = 500,
        pelvis_weld_stand: bool = False,
        effort_weight: float = 0.05,
        gait_period_s: float = 1.2,
        reset_noise_scale: float = 0.005,
        imitation_group_weights: dict[str, float] | None = None,
        gravity_g: float = 1.0,
        covering: str = "none",
        physics_xml_path: Path | str | None = None,
        rig_manifest_path: Path | str | None = None,
        render_mode: str | None = None,
        render_width: int = 640,
        render_height: int = 480,
        render_camera: str | int = -1,
    ) -> None:
        super().__init__()
        if task not in SUPPORTED_TASKS:
            valid = ", ".join(SUPPORTED_TASKS)
            raise ValueError(f"Unsupported task {task!r}; expected one of: {valid}")
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be >= 1")
        if gait_period_s <= 0.0:
            raise ValueError("gait_period_s must be positive")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            valid_modes = ", ".join(self.metadata["render_modes"])
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected None or one of: {valid_modes}"
            )
        if render_width < 1 or render_height < 1:
            raise ValueError("render_width and render_height must be >= 1")
        if not math.isfinite(gravity_g) or float(gravity_g) <= 0.0:
            raise ValueError("gravity_g must be positive and finite")

        self.task = task
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.pelvis_weld_stand = bool(pelvis_weld_stand)
        self.effort_weight = float(effort_weight)
        self.gait_period_s = float(gait_period_s)
        self.reset_noise_scale = float(reset_noise_scale)
        self.gravity_g = float(gravity_g)
        self.covering = str(covering)
        self.covering_overlay_meta: dict[str, Any] | None = None
        self.render_mode = render_mode
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.render_camera = render_camera
        self._renderer: mujoco.Renderer | None = None
        self.obs_layout = OBS_LAYOUT

        self.physics_xml_path = (
            Path(physics_xml_path)
            if physics_xml_path is not None
            else DEFAULT_PHYSICS_XML_PATH
        )
        self.rig_manifest = load_rig_manifest(
            rig_manifest_path if rig_manifest_path is not None else DEFAULT_RIG_MANIFEST_PATH
        )
        self._standing_qpos = np.asarray(
            build_standing_qpos(self.rig_manifest), dtype=np.float64
        )
        self._driven_qpos_indices = {
            int(eq["driven_qposadr"])
            for eq in self.rig_manifest["equality_couplings"]
            if eq.get("active", True)
        }
        self._independent_joint_meta = [
            j
            for j in self.rig_manifest["joints"]
            if j["type"] != "free" and int(j["qposadr"]) not in self._driven_qpos_indices
        ]
        (
            self._imitation_weights,
            self.imitation_group_weights,
            self.joint_group_indices,
        ) = build_imitation_weight_vector(
            self.rig_manifest, imitation_group_weights
        )

        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)

        if self.model.nq < ANTHRO_NQ or self.model.nv < ANTHRO_NV or self.model.nu < ACTION_DIM:
            raise ValueError(
                f"Unexpected Anthro-01 dimensions: nq={self.model.nq}, "
                f"nv={self.model.nv}, nu={self.model.nu}"
            )

        self.dt_ctrl = float(self.model.opt.timestep) * self.frame_skip

        self.observation_space = spaces.Box(
            low=-OBS_BOUND,
            high=OBS_BOUND,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

        self._step_count = 0
        self._phase_offset = 0.0
        self._phase = 0.0

    def _build_model(self) -> mujoco.MjModel:
        if not self.pelvis_weld_stand:
            model = mujoco.MjModel.from_xml_path(str(self.physics_xml_path))
        else:
            # Load mutable MjSpec and weld pelvis to world at the standing pose.
            spec = mujoco.MjSpec.from_file(str(self.physics_xml_path))
            base_model = spec.compile()
            base_data = mujoco.MjData(base_model)
            base_data.qpos[:ANTHRO_NQ] = self._standing_qpos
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

        if self.covering != "none" or abs(self.gravity_g - 1.0) > 1e-12:
            from tools.anthro.env_covering_suite import (
                apply_non_bio_covering_and_gravity,
            )

            self.covering_overlay_meta = apply_non_bio_covering_and_gravity(
                model,
                covering=self.covering,
                gravity_g=self.gravity_g,
            )
        return model

    def _current_phase(self) -> float:
        if self.task == "stand_balance":
            return 0.0
        elapsed_s = self._step_count * self.dt_ctrl
        return (self._phase_offset + elapsed_s / self.gait_period_s) % 1.0

    def _reference_qpos(self, phase: float) -> np.ndarray:
        if self.task == "stand_balance":
            return self._standing_qpos
        return np.asarray(
            sample_reference_qpos(
                self.rig_manifest,
                "walk",
                phase,
                hand_posture="open",
            ),
            dtype=np.float64,
        )

    def _state_is_finite(self) -> bool:
        return bool(
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
            and np.all(np.isfinite(self.data.act))
            and np.all(np.isfinite(self.data.actuator_length))
            and np.all(np.isfinite(self.data.actuator_velocity))
        )

    def _get_obs(self) -> np.ndarray:
        mujoco.mj_subtreeVel(self.model, self.data)

        com_pos = self.data.body("Full Body").subtree_com
        com_vel = self.data.subtree_linvel[self.model.body("Full Body").id]

        r_foot_z = float(self.data.body("calcn_r").xpos[2])
        l_foot_z = float(self.data.body("calcn_l").xpos[2])
        r_toes_z = float(self.data.body("toes_r").xpos[2])
        l_toes_z = float(self.data.body("toes_l").xpos[2])

        r_touch = (
            float(self.data.sensor("r_foot").data[0])
            + float(self.data.sensor("r_toes").data[0])
        )
        l_touch = (
            float(self.data.sensor("l_foot").data[0])
            + float(self.data.sensor("l_toes").data[0])
        )
        r_contact = 1.0 if r_touch > CONTACT_THRESHOLD_N else 0.0
        l_contact = 1.0 if l_touch > CONTACT_THRESHOLD_N else 0.0

        angle = 2.0 * math.pi * self._phase
        phase_feats = np.array(
            [math.sin(angle), math.cos(angle)], dtype=np.float64
        )
        com_feats = np.array(
            [float(com_pos[2]), float(com_vel[0]), float(com_vel[1]), float(com_vel[2])],
            dtype=np.float64,
        )
        feet_feats = np.array(
            [r_foot_z, l_foot_z, r_toes_z, l_toes_z, r_contact, l_contact],
            dtype=np.float64,
        )

        obs = np.concatenate(
            (
                self.data.qpos[2:ANTHRO_NQ],
                self.data.qvel[:ANTHRO_NV],
                self.data.actuator_length[:ACTION_DIM],
                self.data.actuator_velocity[:ACTION_DIM],
                self.data.act[:ACTION_DIM],
                com_feats,
                feet_feats,
                phase_feats,
            )
        )
        obs = np.nan_to_num(obs, nan=0.0, posinf=OBS_BOUND, neginf=-OBS_BOUND)
        obs = np.clip(obs, -OBS_BOUND, OBS_BOUND)
        return obs.astype(np.float32, copy=False)

    def _compute_reward(
        self, action: np.ndarray, target_qpos: np.ndarray
    ) -> tuple[float, dict[str, float]]:
        # In Anthro-01 local frames, local +Y (xmat column 1) aligns with world +Z.
        pelvis_xmat = self.data.body("pelvis").xmat.reshape(3, 3)
        torso_xmat = self.data.body("torso").xmat.reshape(3, 3)
        pelvis_up = max(0.0, float(pelvis_xmat[2, 1]))
        torso_up = max(0.0, float(torso_xmat[2, 1]))

        pelvis_z = float(self.data.body("pelvis").xpos[2])
        target_z = float(target_qpos[2])
        height_score = math.exp(-8.0 * (pelvis_z - target_z) ** 2)
        r_upright = 0.5 * (pelvis_up * pelvis_up + torso_up * torso_up) * height_score

        support_xy = 0.25 * (
            self.data.body("calcn_r").xpos[:2]
            + self.data.body("calcn_l").xpos[:2]
            + self.data.body("toes_r").xpos[:2]
            + self.data.body("toes_l").xpos[:2]
        )
        com_xy = self.data.body("Full Body").subtree_com[:2]
        com_dist_sq = float(np.sum((com_xy - support_xy) ** 2))
        r_com_support = math.exp(-12.0 * com_dist_sq)

        if self.task == "track_reference_gait":
            joint_err = self.data.qpos[7:ANTHRO_NQ] - target_qpos[7:ANTHRO_NQ]
            weighted_sq_err = float(
                np.dot(self._imitation_weights, joint_err * joint_err)
            )
            r_imitation = math.exp(-10.0 * weighted_sq_err)
        else:
            weighted_sq_err = 0.0
            r_imitation = 0.0

        act_arr = np.asarray(self.data.act[:ACTION_DIM], dtype=np.float64)
        effort_mean = float(np.mean(action * action + act_arr * act_arr))
        r_effort = -self.effort_weight * effort_mean

        if self.task == "stand_balance":
            total_reward = 1.0 * r_upright + 0.5 * r_com_support + r_effort
        else:
            total_reward = (
                0.6 * r_upright
                + 0.3 * r_com_support
                + 1.0 * r_imitation
                + r_effort
            )

        terms = {
            "r_upright": float(r_upright),
            "r_com_support": float(r_com_support),
            "r_imitation": float(r_imitation),
            "imitation_weighted_mse": float(weighted_sq_err),
            "r_effort": float(r_effort),
            "effort_mean": float(effort_mean),
            "pelvis_z": float(pelvis_z),
            "pelvis_up": float(pelvis_up),
            "torso_up": float(torso_up),
        }
        return float(total_reward), terms

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self._step_count = 0
        if self.task == "track_reference_gait":
            if options and "phase" in options:
                self._phase_offset = float(options["phase"]) % 1.0
            else:
                self._phase_offset = float(self.np_random.uniform(0.0, 1.0))
        else:
            self._phase_offset = 0.0
        self._phase = self._current_phase()

        qpos_init = self._standing_qpos.copy()
        if self.reset_noise_scale > 0.0:
            for joint in self._independent_joint_meta:
                adr = int(joint["qposadr"])
                jitter = float(self.np_random.normal(0.0, self.reset_noise_scale))
                qpos_init[adr] += jitter
            qpos_init = np.asarray(
                apply_equality_couplings(
                    self.rig_manifest, qpos_init.tolist(), clamp_limits=True
                ),
                dtype=np.float64,
            )

        self.data.qpos[:ANTHRO_NQ] = qpos_init
        if self.reset_noise_scale > 0.0:
            self.data.qvel[:ANTHRO_NV] = self.np_random.normal(
                0.0, self.reset_noise_scale, size=ANTHRO_NV
            )
        else:
            self.data.qvel[:ANTHRO_NV] = 0.0
        self.data.act[:ACTION_DIM] = 0.05
        self.data.ctrl[:ACTION_DIM] = 0.05

        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        info = {
            "task": self.task,
            "phase": float(self._phase),
            "pelvis_z": float(self.data.body("pelvis").xpos[2]),
            "pelvis_weld_stand": self.pelvis_weld_stand,
            "gravity_g": self.gravity_g,
            "covering": self.covering,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_clipped = np.clip(
            np.asarray(action, dtype=np.float64).reshape(ACTION_DIM),
            0.0,
            1.0,
        )
        self.data.ctrl[:ACTION_DIM] = act_clipped

        non_finite = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if not self._state_is_finite():
                non_finite = True
                break

        self._step_count += 1
        self._phase = self._current_phase()
        target_qpos = self._reference_qpos(self._phase)

        if non_finite:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            terms = {
                "r_upright": 0.0,
                "r_com_support": 0.0,
                "r_imitation": 0.0,
                "imitation_weighted_mse": 0.0,
                "r_effort": 0.0,
                "effort_mean": 0.0,
                "pelvis_z": 0.0,
                "pelvis_up": 0.0,
                "torso_up": 0.0,
            }
            reward = 0.0
            collapsed = False
            terminated = True
        else:
            obs = self._get_obs()
            reward, terms = self._compute_reward(act_clipped, target_qpos)
            collapsed = bool(terms["pelvis_z"] < COLLAPSE_PELVIS_Z)
            terminated = collapsed

        truncated = (not terminated) and (self._step_count >= self.max_episode_steps)
        info: dict[str, Any] = {
            "task": self.task,
            "step": self._step_count,
            "phase": float(self._phase),
            "non_finite": non_finite,
            "collapsed": False if non_finite else collapsed,
            "r_upright": terms["r_upright"],
            "r_com_support": terms["r_com_support"],
            "r_imitation": terms["r_imitation"],
            "r_effort": terms["r_effort"],
            "reward_terms": terms,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Render the current simulation state as an RGB array when enabled."""
        if self.render_mode is None:
            return None
        if self.render_mode != "rgb_array":
            raise ValueError(f"Unsupported render_mode {self.render_mode!r}")
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.render_height,
                width=self.render_width,
            )
        self._renderer.update_scene(self.data, camera=self.render_camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        """Release any lazily allocated offscreen MuJoCo renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()


def main() -> int:
    """Quick CLI smoke run verifying environment reset and 10 steps."""
    for task_name in SUPPORTED_TASKS:
        env = AnthroEnv(task=task_name)
        obs, _ = env.reset(seed=42)
        total_r = 0.0
        for _ in range(10):
            action = np.full(ACTION_DIM, 0.05, dtype=np.float32)
            obs, reward, terminated, truncated, step_info = env.step(action)
            total_r += reward
            if terminated or truncated:
                break
        print(
            f"AnthroEnv({task_name}): obs={obs.shape} {obs.dtype}, "
            f"10-step return={total_r:.4f}, pelvis_z={step_info['reward_terms']['pelvis_z']:.4f}"
        )
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
