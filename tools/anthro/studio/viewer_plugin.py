"""Viewer-side Dear ImGui Studio plugin for Anthro-01 (hot-reloaded on save)."""

from __future__ import annotations

from pathlib import Path
import sys

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

import messages as user_messages  # noqa: E402
from mujoco.studio import messages  # noqa: E402
from mujoco.studio import plugin  # noqa: E402
from mujoco.studio.app import plugins as app_plugins  # noqa: E402

imgui = app_plugins.imgui

EDITABLE_FILES: tuple[str, ...] = (
    "messages.py",
    "sim_plugin.py",
    "viewer_plugin.py",
)


def _short_path(path: Path) -> str:
    home = Path.home()
    if path.is_relative_to(home):
        return "~/" + str(path.relative_to(home))
    return str(path)


class AnthroViewerPlugin(plugin.ViewerPlugin):
    """Dear ImGui panel for Anthro-01 motion clips, scene options, and muscle telemetry."""

    clip_idx: int = 0
    phase: float = 0.0
    hand_idx: int = 0
    covering_idx: int = 0
    include_tote: bool = True
    play_mode_idx: int = 0
    window_open: bool = True
    state: user_messages.PlaybackStateSnapshot = user_messages.PlaybackStateSnapshot()

    @messages.handler
    def on_state_snapshot(
        self, snapshot: user_messages.PlaybackStateSnapshot
    ) -> None:
        self.state = snapshot
        if snapshot.clip in user_messages.CLIP_NAMES:
            self.clip_idx = user_messages.CLIP_NAMES.index(snapshot.clip)
        if snapshot.hand_posture in user_messages.HAND_POSTURES:
            self.hand_idx = user_messages.HAND_POSTURES.index(snapshot.hand_posture)
        if snapshot.covering in user_messages.COVERING_MODES:
            self.covering_idx = user_messages.COVERING_MODES.index(snapshot.covering)
        if snapshot.play_mode in user_messages.PLAY_MODES:
            self.play_mode_idx = user_messages.PLAY_MODES.index(snapshot.play_mode)
        self.include_tote = bool(snapshot.include_tote)
        self.phase = float(snapshot.phase)

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        self.build_gui()

    def build_gui(self) -> None:
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "Anthro-01 Studio###AnthroStudioWindow", self.window_open
        )
        try:
            if not expanded:
                return
            self.build_header_gui()
            imgui.Separator()
            self.build_controls_gui()
            imgui.Separator()
            self.build_telemetry_gui()
            imgui.Separator()
            self.build_muscle_table_gui()
        finally:
            imgui.End()

    def build_header_gui(self) -> None:
        imgui.TextUnformatted("Status: SIMULATION ONLY / smoke_untrained")
        imgui.SetItemTooltip(
            "Digital concept verification only.\n"
            "smoke_untrained policy is untrained\n"
            "and not for physical operation."
        )
        imgui.TextUnformatted(f"Workspace: {_short_path(_STUDIO_DIR)}")
        imgui.SetItemTooltip(
            "Hot-reloaded files (workspace)\n"
            + "\n".join(f"  {name}" for name in EDITABLE_FILES)
        )

    def build_controls_gui(self) -> None:
        layout_flags = int(imgui.TableFlags.SizingStretchProp) | int(
            imgui.TableFlags.NoPadOuterX
        )
        if imgui.BeginTable("##anthro_controls_table", 2, layout_flags):
            try:
                imgui.TableSetupColumn(
                    "Label", int(imgui.TableColumnFlags.WidthFixed)
                )
                imgui.TableSetupColumn(
                    "Control", int(imgui.TableColumnFlags.WidthStretch), 1.0
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Play Mode:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                mode_changed, new_mode_idx = imgui.Combo(
                    "##play_mode",
                    self.play_mode_idx,
                    list(user_messages.PLAY_MODES),
                )
                if mode_changed:
                    self.play_mode_idx = new_mode_idx
                    self.viewer.send_to_sim(
                        user_messages.SetPlayModeEvent(
                            play_mode=user_messages.PLAY_MODES[new_mode_idx]
                        )
                    )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Clip:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                clip_changed, new_clip_idx = imgui.Combo(
                    "##clip",
                    self.clip_idx,
                    list(user_messages.CLIP_NAMES),
                )
                if clip_changed:
                    self.clip_idx = new_clip_idx
                    self.viewer.send_to_sim(
                        user_messages.SetClipEvent(
                            clip=user_messages.CLIP_NAMES[new_clip_idx]
                        )
                    )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Phase:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                phase_changed, new_phase = imgui.SliderFloat(
                    "##phase", self.phase, 0.0, 0.999, "%.3f"
                )
                if phase_changed:
                    self.phase = float(new_phase)
                    scrub_idx = user_messages.PLAY_MODES.index("kinematic_scrub")
                    if self.play_mode_idx != scrub_idx:
                        self.play_mode_idx = scrub_idx
                        self.viewer.send_to_sim(
                            user_messages.SetPlayModeEvent(
                                play_mode="kinematic_scrub"
                            )
                        )
                    self.viewer.send_to_sim(
                        user_messages.SetPhaseEvent(phase=self.phase)
                    )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Hand Posture:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                hand_changed, new_hand_idx = imgui.Combo(
                    "##hand_posture",
                    self.hand_idx,
                    list(user_messages.HAND_POSTURES),
                )
                if hand_changed:
                    self.hand_idx = new_hand_idx
                    self.viewer.send_to_sim(
                        user_messages.SetHandPostureEvent(
                            hand_posture=user_messages.HAND_POSTURES[new_hand_idx]
                        )
                    )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Covering:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                cov_changed, new_cov_idx = imgui.Combo(
                    "##covering",
                    self.covering_idx,
                    list(user_messages.COVERING_MODES),
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Calibration Tote:")
                imgui.TableNextColumn()
                tote_changed, new_tote = imgui.Checkbox(
                    "##include_tote", self.include_tote
                )

                if cov_changed or tote_changed:
                    self.covering_idx = new_cov_idx
                    self.include_tote = bool(new_tote)
                    self.viewer.send_to_sim(
                        user_messages.SetSceneOptionsEvent(
                            covering=user_messages.COVERING_MODES[self.covering_idx],
                            include_tote=self.include_tote,
                        )
                    )
            finally:
                imgui.EndTable()

        if imgui.Button("Reset Pose###ResetPoseBtn"):
            self.viewer.send_to_sim(user_messages.ResetPoseEvent())
        imgui.SetItemTooltip(
            "Reset phase to 0.0 and\nrestore the initial clip pose."
        )

    def build_telemetry_gui(self) -> None:
        s = self.state
        flags = (
            int(imgui.TableFlags.BordersInnerH)
            | int(imgui.TableFlags.RowBg)
            | int(imgui.TableFlags.SizingStretchProp)
        )
        if imgui.BeginTable("##anthro_telemetry_table", 2, flags):
            try:
                imgui.TableSetupColumn(
                    "Metric", int(imgui.TableColumnFlags.WidthStretch), 1.2
                )
                imgui.TableSetupColumn(
                    "Value", int(imgui.TableColumnFlags.WidthStretch), 1.0
                )
                for label, val in (
                    ("COM Height (z)", f"{s.com_z:.4f} m"),
                    ("Right Foot Force", f"{s.r_foot_force_n:.2f} N"),
                    ("Left Foot Force", f"{s.l_foot_force_n:.2f} N"),
                    ("Peak Muscle Act", f"{s.peak_act:.4f}"),
                    ("Sim Time", f"{s.sim_time:.4f} s"),
                ):
                    imgui.TableNextRow()
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(label)
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(val)
            finally:
                imgui.EndTable()

    def build_muscle_table_gui(self) -> None:
        rows = self.state.muscle_preview_rows
        imgui.TextUnformatted(f"Actuators ({len(rows)})")
        table_flags = (
            int(imgui.TableFlags.Borders)
            | int(imgui.TableFlags.RowBg)
            | int(imgui.TableFlags.ScrollY)
            | int(imgui.TableFlags.SizingStretchProp)
        )
        if imgui.BeginTable(
            "ActuatorsTable###AnthroActuatorsTable",
            3,
            table_flags,
            imgui.Vec2(0.0, 180.0),
        ):
            try:
                imgui.TableSetupScrollFreeze(0, 1)
                imgui.TableSetupColumn(
                    "Actuator", int(imgui.TableColumnFlags.WidthStretch), 1.8
                )
                imgui.TableSetupColumn(
                    "Act", int(imgui.TableColumnFlags.WidthStretch), 0.8
                )
                imgui.TableSetupColumn(
                    "Length (m)", int(imgui.TableColumnFlags.WidthStretch), 0.9
                )
                imgui.TableHeadersRow()

                clipper = imgui.ListClipper()
                clipper.Begin(len(rows))
                while clipper.Step():
                    for idx in range(clipper.DisplayStart, clipper.DisplayEnd):
                        name, act_val, length_val = rows[idx]
                        imgui.TableNextRow()
                        imgui.TableNextColumn()
                        imgui.TextUnformatted(f"{name}")
                        imgui.TableNextColumn()
                        imgui.TextUnformatted(f"{act_val:.4f}")
                        imgui.TableNextColumn()
                        imgui.TextUnformatted(f"{length_val:.4f}")
            finally:
                imgui.EndTable()
