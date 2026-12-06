"""Shared MuJoCo Studio messages for Anthro-01 simulation and viewer plugins."""

from __future__ import annotations

import dataclasses

from mujoco.studio import messages

CLIP_NAMES: tuple[str, ...] = (
    "stand_neutral",
    "idle_breathing",
    "walk",
    "work_reach",
)

HAND_POSTURES: tuple[str, ...] = (
    "open",
    "power_grasp",
    "pinch",
    "point",
)

COVERING_MODES: tuple[str, ...] = (
    "none",
    "printed_polymer",
)

PLAY_MODES: tuple[str, ...] = (
    "kinematic_play",
    "kinematic_scrub",
    "physics_tonic",
    "physics_smoke_untrained",
)


@dataclasses.dataclass(frozen=True)
class PlaybackStateSnapshot(messages.Snapshot):
    """Sim -> UI latest-wins snapshot of Anthro-01 playback, scene, and telemetry."""

    clip: str = "stand_neutral"
    phase: float = 0.0
    hand_posture: str = "open"
    covering: str = "none"
    include_tote: bool = True
    play_mode: str = "kinematic_play"
    com_z: float = 0.0
    r_foot_force_n: float = 0.0
    l_foot_force_n: float = 0.0
    peak_act: float = 0.0
    sim_time: float = 0.0
    muscle_preview_rows: tuple[tuple[str, float, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class SetClipEvent(messages.Event):
    """UI -> Sim: select a normative reference motion clip."""

    clip: str = "stand_neutral"


@dataclasses.dataclass(frozen=True)
class SetPhaseEvent(messages.Event):
    """UI -> Sim: scrub normalized clip phase in [0, 1)."""

    phase: float = 0.0


@dataclasses.dataclass(frozen=True)
class SetHandPostureEvent(messages.Event):
    """UI -> Sim: select hand posture preset."""

    hand_posture: str = "open"


@dataclasses.dataclass(frozen=True)
class SetSceneOptionsEvent(messages.Event):
    """UI -> Sim: update MjSpec scene options (covering, calibration_tote) and reload."""

    covering: str = "none"
    include_tote: bool = True


@dataclasses.dataclass(frozen=True)
class SetPlayModeEvent(messages.Event):
    """UI -> Sim: switch between kinematic playback/scrub and physics policy modes."""

    play_mode: str = "kinematic_play"


@dataclasses.dataclass(frozen=True)
class ResetPoseEvent(messages.Event):
    """UI -> Sim: reset phase, simulation state, and pose."""
