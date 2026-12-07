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
from mujoco.studio import sim as studio_sim
from mujoco.studio import sim_history as studio_sim_history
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
    policy_frame_skip: int = 5
    kinematic_step_sleep_s: float = 0.016

    _rig_manifest: dict[str, Any] | None = None
    _policy_dict: dict[str, Any] | None = None
    _compiled_policy: dict[str, Any] | None = None
    _last_snapshot: user_messages.PlaybackStateSnapshot | None = None
    _last_snapshot_time: float | None = None
    _last_wall_time: float | None = None
    _actuator_names: tuple[str, ...] = ()
    _seen_model_path: str | None = None
    _paused: bool = False
    _speed_percent: float = 100.0
    _single_step_pending: bool = False
    _history_scrubbed: bool = False
    _history_ready: bool = False
    _kinematic_dirty: bool = True
    _applied_kinematic_key: tuple[str, float, str] | None = None
    _pending_physics_init: bool = False
    _snapshot_dirty: bool = True
    _stepped_this_tick: bool = False
    _last_policy_ctrl: np.ndarray | None = None
    _last_policy_ctrl_time: float | None = None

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

    def _ensure_compiled_policy(self) -> dict[str, Any]:
        if self._compiled_policy is None:
            self._compiled_policy = export_policy.compile_policy_numpy(
                self._ensure_policy()
            )
        return self._compiled_policy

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
        self._applied_kinematic_key = (self.clip, self.phase, self.hand_posture)
        self._kinematic_dirty = False
        self._snapshot_dirty = True

    def _init_physics_state(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Initialize Hill-type muscle activation and control to tonic_level."""
        data.qvel[:] = 0.0
        data.act[:] = self.tonic_level
        data.ctrl[:] = self.tonic_level
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        mujoco.mj_forward(model, data)
        self._snapshot_dirty = True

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

    def _publish_snapshot(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        self._snapshot_dirty = False
        self._last_snapshot_time = float(data.time)
        self.send_if_changes(self._build_snapshot(model, data))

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
        event_path = getattr(event, "path", "")
        same_scene = event_path == self._seen_model_path
        self._seen_model_path = event_path
        if not same_scene:
            self._paused = False
            self._speed_percent = 100.0
        self._single_step_pending = False
        self._history_scrubbed = False
        self._history_ready = False
        self._last_wall_time = None
        self._last_snapshot = None
        self._last_snapshot_time = None
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._snapshot_dirty = True
        self._stepped_this_tick = False

        is_kinematic = self.play_mode in ("kinematic_play", "kinematic_scrub")
        if is_kinematic:
            self._pending_physics_init = False
            self._apply_kinematic_pose(event.model, event.data)
        elif float(event.data.time) == 0.0:
            self._pending_physics_init = False
            self._apply_kinematic_pose(event.model, event.data)
            self._init_physics_state(event.model, event.data)
        elif self._pending_physics_init:
            self._pending_physics_init = False
            self._init_physics_state(event.model, event.data)
        self._publish_snapshot(event.model, event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_step_control(self, event: messages.StepControlSnapshot) -> bool:
        was_paused = self._paused
        self._paused = event.pause_state != studio_sim.PauseState.UNPAUSED
        self._speed_percent = max(0.0, float(event.speed))
        if not self._paused:
            self._history_scrubbed = False
            if was_paused:
                self._last_wall_time = None
        else:
            self._last_wall_time = None
        return False

    @messages.handler
    def on_pause(self, event: messages.RequestPauseEvent) -> bool:
        was_paused = self._paused
        self._paused = event.pause_state != studio_sim.PauseState.UNPAUSED
        if not self._paused:
            self._history_scrubbed = False
            if was_paused:
                self._last_wall_time = None
        else:
            self._last_wall_time = None
        return False

    @messages.handler
    def on_single_step(self, event: messages.SingleStepEvent) -> bool:
        del event
        self._single_step_pending = True
        self._history_scrubbed = False
        self._snapshot_dirty = True
        if self.play_mode in ("kinematic_play", "kinematic_scrub"):
            return True
        return False

    @messages.handler
    def on_sim_history_scrub(
        self, event: studio_sim_history.SimHistorySnapshot
    ) -> bool:
        del event
        if not self._history_ready:
            return False
        self._history_scrubbed = True
        self._paused = True
        self._kinematic_dirty = False
        self._last_wall_time = None
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._snapshot_dirty = True
        return False

    @messages.handler
    def on_state_event(self, event: messages.StateEvent) -> bool:
        del event
        self._snapshot_dirty = True
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        return False

    @messages.handler
    def on_set_clip(self, event: user_messages.SetClipEvent) -> None:
        if event.clip in user_messages.CLIP_NAMES:
            self.clip = event.clip
            self.phase = 0.0
            self._last_wall_time = None
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._snapshot_dirty = True

    @messages.handler
    def on_set_phase(self, event: user_messages.SetPhaseEvent) -> None:
        if math.isfinite(event.phase):
            self.phase = float(event.phase) % 1.0
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._snapshot_dirty = True

    @messages.handler
    def on_set_hand_posture(
        self, event: user_messages.SetHandPostureEvent
    ) -> None:
        if event.hand_posture in user_messages.HAND_POSTURES:
            self.hand_posture = event.hand_posture
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._snapshot_dirty = True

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
        if event.play_mode not in user_messages.PLAY_MODES:
            return
        prev_mode = self.play_mode
        new_mode = event.play_mode
        self.play_mode = new_mode
        self._last_wall_time = None
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._snapshot_dirty = True

        was_kinematic = prev_mode in ("kinematic_play", "kinematic_scrub")
        is_kinematic = new_mode in ("kinematic_play", "kinematic_scrub")
        if is_kinematic:
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._applied_kinematic_key = None
            self._pending_physics_init = False
        elif was_kinematic:
            self._history_scrubbed = False
            handle = getattr(self, "handle", None)
            if (
                handle is not None
                and handle.model is not None
                and handle.data is not None
            ):
                self._pending_physics_init = False
                self._init_physics_state(handle.model, handle.data)
            else:
                self._pending_physics_init = True

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        self.phase = 0.0
        self._last_wall_time = None
        self._history_scrubbed = False
        self._history_ready = False
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._pending_physics_init = False
        self._snapshot_dirty = True
        if self.handle.model is not None and self.handle.data is not None:
            self._apply_kinematic_pose(self.handle.model, self.handle.data)
            if self.play_mode in ("physics_tonic", "physics_smoke_untrained"):
                self._init_physics_state(self.handle.model, self.handle.data)

    @messages.handler
    def on_reset_pose(self, event: user_messages.ResetPoseEvent) -> None:
        del event
        handle = getattr(self, "handle", None)
        if handle is not None and callable(getattr(handle, "dispatch", None)):
            handle.dispatch(messages.ResetEvent())
            return
        self.phase = 0.0
        self._last_wall_time = None
        self._history_scrubbed = False
        self._history_ready = False
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._pending_physics_init = False
        self._snapshot_dirty = True
        if handle is not None and handle.model is not None and handle.data is not None:
            mujoco.mj_resetData(handle.model, handle.data)
            self._apply_kinematic_pose(handle.model, handle.data)
            if self.play_mode in ("physics_tonic", "physics_smoke_untrained"):
                self._init_physics_state(handle.model, handle.data)

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        now = time.monotonic()
        self._stepped_this_tick = False
        step_allowed = (not self._paused) or self._single_step_pending

        if self.play_mode == "kinematic_play":
            if self._history_scrubbed and not step_allowed:
                self._last_wall_time = None
                return
            if step_allowed:
                self._history_scrubbed = False
                cycle_s = float(
                    reference_gait.CLIP_METADATA[self.clip]["cycle_seconds"]
                )
                speed_scale = self._speed_percent / 100.0
                if self._single_step_pending and self._paused:
                    dt = (
                        max(
                            float(event.model.opt.timestep)
                            * max(1, int(self.policy_frame_skip)),
                            1.0 / 60.0,
                        )
                        * speed_scale
                    )
                    self._last_wall_time = None
                elif self._last_wall_time is not None:
                    dt = max(0.0, min(0.1, now - self._last_wall_time)) * speed_scale
                    self._last_wall_time = now
                else:
                    dt = 0.0
                    self._last_wall_time = now
                if cycle_s > 0.0 and dt > 0.0:
                    self.phase = (self.phase + dt / cycle_s) % 1.0
                self._apply_kinematic_pose(event.model, event.data)
                self._stepped_this_tick = True
            else:
                self._last_wall_time = None
                if self._kinematic_dirty:
                    self._apply_kinematic_pose(event.model, event.data)
            return

        if self.play_mode == "kinematic_scrub":
            self._last_wall_time = None
            if self._history_scrubbed:
                return
            key = (self.clip, self.phase, self.hand_posture)
            if self._kinematic_dirty or self._applied_kinematic_key != key:
                self._apply_kinematic_pose(event.model, event.data)
            return

        # Physics modes: physics_tonic and physics_smoke_untrained.
        self._last_wall_time = None
        if self._pending_physics_init:
            self._pending_physics_init = False
            self._init_physics_state(event.model, event.data)

        if not step_allowed:
            return

        self._history_scrubbed = False
        self._stepped_this_tick = True

        if self.play_mode == "physics_tonic":
            event.data.ctrl[:] = self.tonic_level
        elif self.play_mode == "physics_smoke_untrained":
            sim_time = float(event.data.time)
            dt_ctrl = float(event.model.opt.timestep) * max(
                1, int(self.policy_frame_skip)
            )
            need_ctrl = (
                self._last_policy_ctrl is None
                or self._last_policy_ctrl_time is None
                or sim_time < self._last_policy_ctrl_time
                or (sim_time - self._last_policy_ctrl_time) >= (dt_ctrl - 1e-9)
            )
            if need_ctrl:
                obs = self._compute_obs_for_policy(event.model, event.data)
                ctrl = export_policy.infer_compiled_policy_numpy(
                    self._ensure_compiled_policy(), obs
                )
                self._last_policy_ctrl = ctrl
                self._last_policy_ctrl_time = sim_time
            assert self._last_policy_ctrl is not None
            event.data.ctrl[:] = self._last_policy_ctrl

    @messages.handler(priority=messages.Priority.USER)
    def on_step(self, event: messages.StepEvent) -> bool:
        del event
        if self.play_mode in ("kinematic_play", "kinematic_scrub"):
            if self.kinematic_step_sleep_s > 0.0:
                time.sleep(self.kinematic_step_sleep_s)
            return True
        return False

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        self._history_ready = True
        single_stepped = self._single_step_pending
        self._single_step_pending = False

        if self.play_mode in ("kinematic_play", "kinematic_scrub"):
            if (
                not self._snapshot_dirty
                and not self._stepped_this_tick
                and not single_stepped
            ):
                return
            self._publish_snapshot(event.model, event.data)
            return

        sim_time = float(event.data.time)
        time_changed = (
            self._last_snapshot_time is None
            or sim_time != self._last_snapshot_time
        )
        if not self._snapshot_dirty and not time_changed:
            return
        self._publish_snapshot(event.model, event.data)
