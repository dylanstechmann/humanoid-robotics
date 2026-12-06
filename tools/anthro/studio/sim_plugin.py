"""Simulation-side MuJoCo Studio plugin for Anthro-01 (hot-reloaded on save)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

REPO_ROOT = _STUDIO_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import messages as user_messages  # noqa: E402
from rl import export_policy  # noqa: E402
from rl import reference_gait  # noqa: E402
from tools.anthro import compose_anthro_scene  # noqa: E402

DEFAULT_SMOKE_POLICY_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "policies" / "smoke_untrained.json"
)


class AnthroSimPlugin(plugin.SimPlugin):
    """Drives the Anthro-01 MjSpec scene, kinematic clips, and physics smoke policy."""

    clip: str = "stand_neutral"
    phase: float = 0.0
    hand_posture: str = "open"
    covering: str = "none"
    include_tote: bool = True
    play_mode: str = "kinematic_play"
    lod: str = "lod1"
    tonic_level: float = 0.05

    _rig_manifest: dict[str, Any] | None = None
    _policy_dict: dict[str, Any] | None = None
    _last_snapshot: user_messages.PlaybackStateSnapshot | None = None
    _last_wall_time: float | None = None
    _actuator_names: tuple[str, ...] = ()

    def _ensure_rig_manifest(self) -> dict[str, Any]:
        if self._rig_manifest is None:
            self._rig_manifest = reference_gait.load_rig_manifest()
        return self._rig_manifest

    def _ensure_policy(self) -> dict[str, Any]:
        if self._policy_dict is None:
            raw = json.loads(DEFAULT_SMOKE_POLICY_PATH.read_text(encoding="utf-8"))
            export_policy.validate_policy_dict(raw)
            self._policy_dict = raw
        return self._policy_dict

    def _watched_files(self) -> list[Path]:
        watched = [
            compose_anthro_scene.DEFAULT_PHYSICS_XML,
            compose_anthro_scene.DEFAULT_RIG_MANIFEST,
        ]
        if self.include_tote and compose_anthro_scene.DEFAULT_TOTE_XML.is_file():
            watched.append(compose_anthro_scene.DEFAULT_TOTE_XML)
        return watched

    def _build_spec(self) -> mujoco.MjSpec:
        return compose_anthro_scene.build_anthro_visual_spec(
            lod=self.lod,
            covering=self.covering,
            include_tote=self.include_tote,
            pelvis_weld_stand=False,
            strip_freejoint=False,
            include_floor=True,
        )

    def _apply_kinematic_pose(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        rig = self._ensure_rig_manifest()
        qpos = reference_gait.sample_reference_qpos(
            rig,
            self.clip,
            self.phase,
            hand_posture=self.hand_posture,
        )
        if len(qpos) != model.nq:
            return
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        data.act[:] = 0.0
        data.sensordata[:] = 0.0
        mujoco.mj_fwdPosition(model, data)

    def _compute_obs_for_policy(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> np.ndarray:
        mujoco.mj_subtreeVel(model, data)
        com_pos = data.body("Full Body").subtree_com
        com_vel = data.subtree_linvel[model.body("Full Body").id]

        r_foot_z = float(data.body("calcn_r").xpos[2])
        l_foot_z = float(data.body("calcn_l").xpos[2])
        r_toes_z = float(data.body("toes_r").xpos[2])
        l_toes_z = float(data.body("toes_l").xpos[2])

        r_touch = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_touch = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
        r_contact = 1.0 if r_touch > export_policy.CONTACT_THRESHOLD_N else 0.0
        l_contact = 1.0 if l_touch > export_policy.CONTACT_THRESHOLD_N else 0.0

        angle = 2.0 * math.pi * self.phase
        com_feats = np.array(
            [float(com_pos[2]), float(com_vel[0]), float(com_vel[1]), float(com_vel[2])],
            dtype=np.float64,
        )
        feet_feats = np.array(
            [r_foot_z, l_foot_z, r_toes_z, l_toes_z, r_contact, l_contact],
            dtype=np.float64,
        )
        phase_feats = np.array([math.sin(angle), math.cos(angle)], dtype=np.float64)

        obs = np.concatenate(
            (
                data.qpos[2:],
                data.qvel,
                data.actuator_length,
                data.actuator_velocity,
                data.act,
                com_feats,
                feet_feats,
                phase_feats,
            )
        )
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6).astype(
            np.float32, copy=False
        )

    def send_if_changes(
        self, snapshot: user_messages.PlaybackStateSnapshot
    ) -> None:
        if snapshot != self._last_snapshot:
            self._last_snapshot = snapshot
            self.handle.send_to_viewer(snapshot)

    def _build_snapshot(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> user_messages.PlaybackStateSnapshot:
        if not self._actuator_names or len(self._actuator_names) != model.nu:
            self._actuator_names = tuple(
                mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), i)
                or f"act_{i}"
                for i in range(model.nu)
            )
        com_z = float(data.body("Full Body").subtree_com[2])
        r_force = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_force = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
        peak_act = float(np.max(np.abs(data.act))) if data.act.size else 0.0
        rows = tuple(
            (
                self._actuator_names[i],
                round(float(data.act[i]), 4),
                round(float(data.actuator_length[i]), 4),
            )
            for i in range(model.nu)
        )
        return user_messages.PlaybackStateSnapshot(
            clip=self.clip,
            phase=round(float(self.phase), 4),
            hand_posture=self.hand_posture,
            covering=self.covering,
            include_tote=bool(self.include_tote),
            play_mode=self.play_mode,
            com_z=round(com_z, 4),
            r_foot_force_n=round(r_force, 2),
            l_foot_force_n=round(l_force, 2),
            peak_act=round(peak_act, 4),
            sim_time=round(float(data.time), 4),
            muscle_preview_rows=rows,
        )

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        spec = self._build_spec()
        self.handle.set_model(spec, watch=self._watched_files())
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._actuator_names = tuple(
            mujoco.mj_id2name(event.model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), i)
            or f"act_{i}"
            for i in range(event.model.nu)
        )
        self._last_wall_time = None
        self._last_snapshot = None
        if (
            self.play_mode in ("kinematic_play", "kinematic_scrub")
            or float(event.data.time) == 0.0
        ):
            self._apply_kinematic_pose(event.model, event.data)
        self.send_if_changes(self._build_snapshot(event.model, event.data))

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_set_clip(self, event: user_messages.SetClipEvent) -> None:
        if event.clip in user_messages.CLIP_NAMES:
            self.clip = event.clip
            self.phase = 0.0
            self._last_wall_time = None

    @messages.handler
    def on_set_phase(self, event: user_messages.SetPhaseEvent) -> None:
        if math.isfinite(event.phase):
            self.phase = float(event.phase) % 1.0

    @messages.handler
    def on_set_hand_posture(
        self, event: user_messages.SetHandPostureEvent
    ) -> None:
        if event.hand_posture in user_messages.HAND_POSTURES:
            self.hand_posture = event.hand_posture

    @messages.handler
    def on_set_scene_options(
        self, event: user_messages.SetSceneOptionsEvent
    ) -> None:
        if event.covering not in user_messages.COVERING_MODES:
            return
        new_tote = bool(event.include_tote)
        if event.covering != self.covering or new_tote != self.include_tote:
            self.covering = event.covering
            self.include_tote = new_tote
            self.handle.reload()

    @messages.handler
    def on_set_play_mode(self, event: user_messages.SetPlayModeEvent) -> None:
        if event.play_mode in user_messages.PLAY_MODES:
            self.play_mode = event.play_mode
            self._last_wall_time = None

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        self.phase = 0.0
        self._last_wall_time = None
        if self.handle.model is not None and self.handle.data is not None:
            self._apply_kinematic_pose(self.handle.model, self.handle.data)

    @messages.handler
    def on_reset_pose(self, event: user_messages.ResetPoseEvent) -> None:
        del event
        self.phase = 0.0
        self._last_wall_time = None
        if self.handle.model is not None and self.handle.data is not None:
            mujoco.mj_resetData(self.handle.model, self.handle.data)
            self._apply_kinematic_pose(self.handle.model, self.handle.data)

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        now = time.monotonic()
        if self.play_mode == "kinematic_play":
            if self._last_wall_time is not None:
                dt = max(0.0, min(0.1, now - self._last_wall_time))
                cycle_s = float(
                    reference_gait.CLIP_METADATA[self.clip]["cycle_seconds"]
                )
                if cycle_s > 0.0:
                    self.phase = (self.phase + dt / cycle_s) % 1.0
            self._last_wall_time = now
            self._apply_kinematic_pose(event.model, event.data)
        elif self.play_mode == "kinematic_scrub":
            self._last_wall_time = now
            self._apply_kinematic_pose(event.model, event.data)
        elif self.play_mode == "physics_tonic":
            self._last_wall_time = now
            event.data.ctrl[:] = self.tonic_level
        elif self.play_mode == "physics_smoke_untrained":
            self._last_wall_time = now
            obs = self._compute_obs_for_policy(event.model, event.data)
            ctrl = export_policy.infer_policy_numpy(self._ensure_policy(), obs)
            event.data.ctrl[:] = ctrl

    @messages.handler(priority=messages.Priority.USER)
    def on_step(self, event: messages.StepEvent) -> bool:
        del event
        if self.play_mode in ("kinematic_play", "kinematic_scrub"):
            time.sleep(0.016)
            return True
        return False

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        self.send_if_changes(self._build_snapshot(event.model, event.data))
