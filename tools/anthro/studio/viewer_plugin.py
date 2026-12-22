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
from mujoco.studio.implot import implot  # noqa: E402

imgui = app_plugins.imgui

EDITABLE_FILES: tuple[str, ...] = (
    "messages.py",
    "sim_plugin.py",
    "viewer_plugin.py",
)


def _short_path(path: Path) -> str:
    repo_root = _STUDIO_DIR.parents[2]
    if path.is_relative_to(repo_root):
        return path.relative_to(repo_root).as_posix()
    return path.name


class AnthroViewerPlugin(plugin.ViewerPlugin):
    """Dear ImGui & ImPlot panel for Anthro-01 clips, coverings, policies, and telemetry."""

    clip_idx: int = 0
    phase: float = 0.0
    hand_idx: int = 0
    covering_idx: int = 0
    hair_idx: int = 0
    iris_idx: int = 0
    include_tote: bool = True
    include_workbench: bool = False
    include_prop: bool = False
    pelvis_weld_stand: bool = False
    dynamic_props: bool = False
    play_mode_idx: int = 0
    policy_idx: int = 0
    muscle_group_idx: int = 0
    muscle_search: str = ""
    window_open: bool = True
    max_trace_samples: int = 240
    state: user_messages.PlaybackStateSnapshot = user_messages.PlaybackStateSnapshot()

    _trace_x: list[float] | None = None
    _trace_com_z: list[float] | None = None
    _trace_pelvis_tilt: list[float] | None = None
    _trace_r_force: list[float] | None = None
    _trace_l_force: list[float] | None = None
    _trace_swing_clr: list[float] | None = None
    _trace_yaw_deg: list[float] | None = None
    _trace_stance_w: list[float] | None = None
    _trace_tether_n: list[float] | None = None
    _trace_court_shear_n: list[float] | None = None
    _trace_domestic_primary: list[float] | None = None
    _trace_mode: str = ""
    _trace_sample_idx: int = 0

    def _ensure_trace_buffers(
        self,
    ) -> tuple[
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
    ]:
        if (
            self._trace_x is None
            or self._trace_com_z is None
            or self._trace_pelvis_tilt is None
            or self._trace_r_force is None
            or self._trace_l_force is None
            or self._trace_swing_clr is None
            or self._trace_yaw_deg is None
            or self._trace_stance_w is None
            or self._trace_tether_n is None
            or self._trace_court_shear_n is None
            or self._trace_domestic_primary is None
        ):
            self._trace_x = []
            self._trace_com_z = []
            self._trace_pelvis_tilt = []
            self._trace_r_force = []
            self._trace_l_force = []
            self._trace_swing_clr = []
            self._trace_yaw_deg = []
            self._trace_stance_w = []
            self._trace_tether_n = []
            self._trace_court_shear_n = []
            self._trace_domestic_primary = []
        return (
            self._trace_x,
            self._trace_com_z,
            self._trace_pelvis_tilt,
            self._trace_r_force,
            self._trace_l_force,
            self._trace_swing_clr,
        )

    def _clear_traces(self) -> None:
        xs, coms, tilts, rfs, lfs, sws = self._ensure_trace_buffers()
        xs.clear()
        coms.clear()
        tilts.clear()
        rfs.clear()
        lfs.clear()
        sws.clear()
        if self._trace_yaw_deg is not None:
            self._trace_yaw_deg.clear()
        if self._trace_stance_w is not None:
            self._trace_stance_w.clear()
        if self._trace_tether_n is not None:
            self._trace_tether_n.clear()
        if self._trace_court_shear_n is not None:
            self._trace_court_shear_n.clear()
        if self._trace_domestic_primary is not None:
            self._trace_domestic_primary.clear()
        self._trace_sample_idx = 0

    def _append_trace_sample(self, snapshot: user_messages.PlaybackStateSnapshot) -> None:
        xs, coms, tilts, rfs, lfs, sws = self._ensure_trace_buffers()
        assert self._trace_yaw_deg is not None and self._trace_stance_w is not None
        assert self._trace_tether_n is not None and self._trace_court_shear_n is not None
        assert self._trace_domestic_primary is not None
        yaws = self._trace_yaw_deg
        widths = self._trace_stance_w
        tethers = self._trace_tether_n
        shears = self._trace_court_shear_n
        dom_prim = self._trace_domestic_primary
        mode = snapshot.play_mode
        is_physics = mode in (
            "physics_tonic",
            "physics_smoke_untrained",
            "physics_policy",
            "physics_workbench_qp",
            "physics_pick_place_qp",
            "physics_vial_to_tote_qp",
            "physics_bimanual_tote_qp",
            "physics_stand_balance_qp",
            "physics_tactile_bimanual_tote_qp",
            "physics_unwelded_pick_place_qp",
            "physics_unwelded_vial_to_tote_qp",
            "physics_unwelded_bimanual_tote_qp",
            "physics_unwelded_chained_workflow_qp",
            "physics_unwelded_bipedal_step_qp",
            "physics_unwelded_bipedal_step_neural",
            "physics_unwelded_yaw_turn_qp",
            "physics_unwelded_loco_manip_qp",
            "physics_unwelded_lunar_step_qp",
            "physics_unwelded_lunar_step_neural",
            "physics_unwelded_martian_step_neural",
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_tennis_rally_qp",
            "physics_unwelded_tennis_rally_neural",
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
            "physics_unwelded_laundry_handling_qp",
            "physics_unwelded_laundry_handling_neural",
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_sapling_planting_qp",
        )
        if mode != self._trace_mode:
            self._clear_traces()
            self._trace_mode = mode

        tilt_val = float(getattr(snapshot, "pelvis_tilt_deg", 0.0))
        sw_raw = getattr(snapshot, "step_swing_foot_clearance_mm", None)
        sw_val = 0.0 if sw_raw is None else float(sw_raw)
        yaw_val = float(getattr(snapshot, "pelvis_yaw_deg", 0.0))
        w_raw = getattr(snapshot, "stance_width_mm", None)
        w_val = 0.0 if w_raw is None else float(w_raw)
        is_dom_mode = mode in (
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
            "physics_unwelded_laundry_handling_qp",
            "physics_unwelded_laundry_handling_neural",
        )
        is_asm_mode = mode in (
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_sapling_planting_qp",
        )
        tet_val = float(
            getattr(snapshot, "assembly_tether_tension_n", 0.0)
            if is_asm_mode
            else (
                getattr(snapshot, "domestic_tether_tension_n", 0.0)
                if is_dom_mode
                else getattr(snapshot, "sports_tether_tension_n", 0.0)
            )
        )
        shr_val = float(getattr(snapshot, "sports_court_shear_n", 0.0))
        dom_p_val = float(
            getattr(snapshot, "assembly_primary_metric", 0.0)
            if is_asm_mode
            else getattr(snapshot, "domestic_primary_metric", 0.0)
        )
        if is_physics:
            x_val = float(snapshot.sim_time)
            if xs and x_val < xs[-1]:
                self._clear_traces()
            if xs and abs(x_val - xs[-1]) < 1e-9:
                coms[-1] = float(snapshot.com_z)
                tilts[-1] = tilt_val
                rfs[-1] = float(snapshot.r_foot_force_n)
                lfs[-1] = float(snapshot.l_foot_force_n)
                sws[-1] = sw_val
                yaws[-1] = yaw_val
                widths[-1] = w_val
                tethers[-1] = tet_val
                shears[-1] = shr_val
                dom_prim[-1] = dom_p_val
                return
        else:
            x_val = float(self._trace_sample_idx)
            self._trace_sample_idx += 1

        xs.append(x_val)
        coms.append(float(snapshot.com_z))
        tilts.append(tilt_val)
        rfs.append(float(snapshot.r_foot_force_n))
        lfs.append(float(snapshot.l_foot_force_n))
        sws.append(sw_val)
        yaws.append(yaw_val)
        widths.append(w_val)
        tethers.append(tet_val)
        shears.append(shr_val)
        dom_prim.append(dom_p_val)

        limit = max(16, int(self.max_trace_samples))
        if len(xs) > limit:
            overflow = len(xs) - limit
            del xs[:overflow]
            del coms[:overflow]
            del tilts[:overflow]
            del rfs[:overflow]
            del lfs[:overflow]
            del sws[:overflow]
            del yaws[:overflow]
            del widths[:overflow]
            del tethers[:overflow]
            del shears[:overflow]
            del dom_prim[:overflow]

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
        hair_pigment = getattr(snapshot, "hair_pigment", "obsidian_black")
        if hair_pigment in user_messages.HAIR_PIGMENTS:
            self.hair_idx = user_messages.HAIR_PIGMENTS.index(hair_pigment)
        iris_pigment = getattr(snapshot, "iris_pigment", "cyan_sensor")
        if iris_pigment in user_messages.IRIS_PIGMENTS:
            self.iris_idx = user_messages.IRIS_PIGMENTS.index(iris_pigment)
        if snapshot.play_mode in user_messages.PLAY_MODES:
            self.play_mode_idx = user_messages.PLAY_MODES.index(snapshot.play_mode)
        self.include_tote = bool(snapshot.include_tote)
        self.include_workbench = bool(getattr(snapshot, "include_workbench", False))
        self.include_prop = bool(getattr(snapshot, "include_prop", False))
        self.pelvis_weld_stand = bool(getattr(snapshot, "pelvis_weld_stand", False))
        self.dynamic_props = bool(getattr(snapshot, "dynamic_props", False))
        self.phase = float(snapshot.phase)

        policies = getattr(
            snapshot, "available_policies", (user_messages.DEFAULT_POLICY_REL,)
        )
        selected = getattr(
            snapshot, "selected_policy", user_messages.DEFAULT_POLICY_REL
        )
        if selected in policies:
            self.policy_idx = policies.index(selected)
        else:
            self.policy_idx = 0

        self._append_trace_sample(snapshot)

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
            self.build_presets_gui()
            imgui.Separator()
            self.build_controls_gui()
            imgui.Separator()
            self.build_telemetry_gui()
            imgui.Separator()
            self.build_traces_gui()
            imgui.Separator()
            self.build_muscle_table_gui()
        finally:
            imgui.End()

    def build_header_gui(self) -> None:
        quality = str(getattr(self.state, "policy_quality", "smoke_untrained"))
        ctrl_kind = str(getattr(self.state, "controller_kind", "qp"))
        if ctrl_kind == "neural_gru":
            imgui.TextUnformatted("Status: SIMULATION ONLY / NEURAL GRU (zero-QP)")
        elif quality == "smoke_untrained":
            imgui.TextUnformatted("Status: SIMULATION ONLY / smoke_untrained")
        else:
            imgui.TextUnformatted(f"Status: SIMULATION ONLY / {quality}")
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

    def build_presets_gui(self) -> None:
        active_preset = str(getattr(self.state, "active_preset", "") or "custom")
        imgui.TextUnformatted(f"Workbench Presets (Active: {active_preset})")
        preset_flags = int(imgui.TableFlags.SizingStretchSame) | int(
            imgui.TableFlags.NoPadOuterX
        )
        preset_buttons = (
            (
                "kinematic_stand",
                "Kinematic Stand###PresetKinematicStandBtn",
                "Standing kinematic clip with tote.\nNo workbench or pelvis weld.",
            ),
            (
                "workbench_reach_qp",
                "Workbench Reach QP###PresetWorkbenchReachBtn",
                "One-click workbench + dynamic props\n+ pelvis weld + 71-DOF QP reach.",
            ),
            (
                "pick_place_tabletop",
                "Tabletop Pick & Place###PresetPickPlaceTabletopBtn",
                "One-click dynamic tabletop vial\npick-and-place rollout (M14/M15).",
            ),
            (
                "pick_place_vial_to_tote",
                "Vial-Into-Tote QP###PresetVialToToteBtn",
                "One-click dynamic vial-into-tote\ninsertion rollout over tote rim.",
            ),
            (
                "bimanual_tote_lift",
                "Bimanual Tote Lift###PresetBimanualToteBtn",
                "One-click bimanual 1.2 kg dynamic\ncalibration_tote handle lift & shift.",
            ),
            (
                "unwelded_stand_balance",
                "Unwelded Stand Balance###PresetUnweldedBalanceBtn",
                "One-click floating-base unwelded\n416-muscle standing balance QP.",
            ),
            (
                "tactile_bimanual_tote",
                "Tactile Bimanual Tote###PresetTactileBimanualBtn",
                "One-click tactile-centered bimanual\n1.2 kg tote lift & force compliance.",
            ),
            (
                "unwelded_pick_place",
                "Unwelded Pick & Place###PresetUnweldedPickPlaceBtn",
                "One-click unwelded standing\ntabletop vial pick-and-place QP.",
            ),
            (
                "unwelded_vial_to_tote",
                "Unwelded Vial-to-Tote###PresetUnweldedVialToToteBtn",
                "One-click unwelded standing\nvial-into-tote insertion QP.",
            ),
            (
                "unwelded_bimanual_tote",
                "Unwelded Bimanual Tote###PresetUnweldedBimanualBtn",
                "One-click unwelded standing\nbimanual calibration_tote lift QP.",
            ),
            (
                "unwelded_chained_workflow",
                "Unwelded Chained Workflow###PresetUnweldedChainedBtn",
                "One-click unwelded 2-stage workflow --\nvial->tote then 1.42 kg loaded tote shift.",
            ),
            (
                "unwelded_bipedal_step",
                "Unwelded Bipedal Stepping###PresetUnweldedBipedalStepBtn",
                "One-click unwelded 416-muscle dynamic\nalternating 4-step forward walk & recovery.",
            ),
            (
                "unwelded_bipedal_step_neural",
                "Bipedal Step 7.2s (Neural GRU)###PresetUnweldedBipedalNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU 7.2s bipedal walk (12/12 held-out).",
            ),
            (
                "unwelded_yaw_turn",
                "Unwelded Yaw Turn (-25 deg)###PresetUnweldedYawTurnBtn",
                "One-click unwelded 6-step progressive\n-25 deg yaw turn with stance-width preservation.",
            ),
            (
                "unwelded_walk_and_pick",
                "Unwelded Walk & Pick###PresetUnweldedWalkPickBtn",
                "One-click zero-reset walk-to-workbench\nfollowed by tabletop vial pick-and-place.",
            ),
            (
                "unwelded_lunar_step",
                "Unwelded Lunar Step (0.165 g)###PresetUnweldedLunarStepBtn",
                "One-click Moon gravity (0.165 g)\nelastomer-rubber 4-step bipedal walk.",
            ),
            (
                "unwelded_lunar_step_neural",
                "Lunar Step 7.2s (0.165 g Neural GRU)###PresetUnweldedLunarNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU 7.2s Moon (0.165 g) walk (10/12 held-out).",
            ),
            (
                "unwelded_martian_step_neural",
                "Martian Step 7.2s (0.378 g Neural GRU)###PresetUnweldedMartianNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU 7.2s Mars (0.378 g) walk (9/12 held-out).",
            ),
            (
                "unwelded_soccer_goalie",
                "Unwelded Soccer Goalie###PresetUnweldedSoccerGoalieBtn",
                "One-click floating-base soccer goalie\nwith SafetyHarnessRig & elastomer soles.",
            ),
            (
                "unwelded_tennis_rally",
                "Unwelded Tennis Rally###PresetUnweldedTennisRallyBtn",
                "One-click floating-base tennis rally\nwith anchored racket & court protection.",
            ),
            (
                "unwelded_tennis_rally_neural",
                "Tennis Rally (Neural GRU)###PresetUnweldedTennisNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU tennis rally (9/12 held-out, 0 scrapes).",
            ),
            (
                "unwelded_fruit_juicing",
                "Unwelded Fruit Juicing###PresetUnweldedFruitJuicingBtn",
                "One-click floating-base whole-citrus\npick-to-press & bimanual juicing QP.",
            ),
            (
                "unwelded_pancake_cooking",
                "Unwelded Pancake Cooking###PresetUnweldedPancakeCookingBtn",
                "One-click floating-base ladle pour &\nbeveled-spatula pancake flip QP.",
            ),
            (
                "unwelded_pancake_cooking_neural",
                "Pancake Cooking (Neural GRU)###PresetUnweldedPancakeNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU pancake scoop & 180-deg flip (9/12 held-out).",
            ),
            (
                "unwelded_laundry_handling",
                "Unwelded Laundry Handling###PresetUnweldedLaundryHandlingBtn",
                "One-click floating-base bare-hand 3-wing\nlaundry folding & basket transfer QP.",
            ),
            (
                "unwelded_laundry_handling_neural",
                "Laundry Handling (Neural GRU)###PresetUnweldedLaundryNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU laundry folding & deposit.",
            ),
            (
                "unwelded_modular_assembly",
                "Unwelded Modular Assembly###PresetUnweldedModularAssemblyBtn",
                "One-click floating-base printable polymer\nwall panel + elastomer dock + metal pin QP (zero wood).",
            ),
            (
                "unwelded_modular_assembly_neural",
                "Modular Assembly (Neural GRU)###PresetUnweldedAssemblyNeuralBtn",
                "One-click zero-QP promoted Residual-Skip\nDecoupledAnthroGRU polymer panel dock (Stage 1, zero wood).",
            ),
            (
                "unwelded_sapling_planting",
                "Unwelded Sapling Planting###PresetUnweldedSaplingPlantingBtn",
                "One-click floating-base non-destructive\nsapling pickup, seating, crouch tamp & recovery QP.",
            ),
        )
        if imgui.BeginTable("##anthro_presets_table", 2, preset_flags):
            try:
                for idx, (preset_key, label, tooltip) in enumerate(preset_buttons):
                    if idx % 2 == 0:
                        imgui.TableNextRow()
                    imgui.TableNextColumn()
                    if imgui.Button(label, imgui.Vec2(-1.0, 0.0)):
                        self._clear_traces()
                        self.viewer.send_to_sim(
                            user_messages.ApplyPresetEvent(preset=preset_key)
                        )
                    imgui.SetItemTooltip(tooltip)
            finally:
                imgui.EndTable()

        if imgui.Button(
            "Replay Pick/Place###ReplayPickPlaceBtn", imgui.Vec2(-1.0, 0.0)
        ):
            self._clear_traces()
            self.viewer.send_to_sim(user_messages.ReplayPickPlaceEvent())
        imgui.SetItemTooltip(
            "Reset to t = 0 and replay the active\n"
            "pick/place, bimanual tote, or balance mode."
        )

    def build_controls_gui(self) -> None:
        layout_flags = int(imgui.TableFlags.SizingStretchProp) | int(
            imgui.TableFlags.NoPadOuterX
        )
        available_policies = list(
            getattr(
                self.state,
                "available_policies",
                (user_messages.DEFAULT_POLICY_REL,),
            )
        )
        if not available_policies:
            available_policies = [user_messages.DEFAULT_POLICY_REL]
        if self.policy_idx >= len(available_policies):
            self.policy_idx = 0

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
                imgui.SetItemTooltip(
                    "Select kinematic replay, physics policy,\n"
                    "FISTA QP manipulation (Pelvis Weld on),\n"
                    "or unwelded 416-muscle stand balance."
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Policy:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                pol_changed, new_pol_idx = imgui.Combo(
                    "##policy_selector",
                    self.policy_idx,
                    available_policies,
                )
                if pol_changed and 0 <= new_pol_idx < len(available_policies):
                    self.policy_idx = new_pol_idx
                    self.viewer.send_to_sim(
                        user_messages.SetPolicyEvent(
                            policy_path=available_policies[new_pol_idx]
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

                hair_changed = False
                new_hair_idx = self.hair_idx
                iris_changed = False
                new_iris_idx = self.iris_idx
                active_covering = user_messages.COVERING_MODES[new_cov_idx]
                if active_covering == "bioprinted_skin":
                    imgui.TableNextRow()
                    imgui.TableNextColumn()
                    imgui.AlignTextToFramePadding()
                    imgui.TextUnformatted("Hair Pigment:")
                    imgui.TableNextColumn()
                    imgui.SetNextItemWidth(-1)
                    hair_changed, new_hair_idx = imgui.Combo(
                        "##hair_pigment",
                        self.hair_idx,
                        list(user_messages.HAIR_PIGMENTS),
                    )

                    imgui.TableNextRow()
                    imgui.TableNextColumn()
                    imgui.AlignTextToFramePadding()
                    imgui.TextUnformatted("Iris Pigment:")
                    imgui.TableNextColumn()
                    imgui.SetNextItemWidth(-1)
                    iris_changed, new_iris_idx = imgui.Combo(
                        "##iris_pigment",
                        self.iris_idx,
                        list(user_messages.IRIS_PIGMENTS),
                    )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Workbench Table:")
                imgui.TableNextColumn()
                wb_changed, new_wb = imgui.Checkbox(
                    "##include_workbench", self.include_workbench
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Calibration Tote:")
                imgui.TableNextColumn()
                tote_changed, new_tote = imgui.Checkbox(
                    "##include_tote", self.include_tote
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Calibration Vial:")
                imgui.TableNextColumn()
                prop_changed, new_prop = imgui.Checkbox(
                    "##include_prop", self.include_prop
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Pelvis Weld Stand:")
                imgui.TableNextColumn()
                weld_changed, new_weld = imgui.Checkbox(
                    "##pelvis_weld_stand", self.pelvis_weld_stand
                )
                imgui.SetItemTooltip(
                    "Weld pelvis to standing height for\n"
                    "upper-body / workbench QP inspection\n"
                    "without balance collapse."
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Dynamic Props:")
                imgui.TableNextColumn()
                dyn_changed, new_dyn = imgui.Checkbox(
                    "##dynamic_props", self.dynamic_props
                )
                imgui.SetItemTooltip(
                    "Attach 6-DOF freejoints to Tote and\n"
                    "Vial props while keeping Anthro-01\n"
                    "policy OBS_DIM=1515 invariant."
                )

                if (
                    cov_changed
                    or hair_changed
                    or iris_changed
                    or wb_changed
                    or tote_changed
                    or prop_changed
                    or weld_changed
                    or dyn_changed
                ):
                    self.covering_idx = new_cov_idx
                    self.hair_idx = new_hair_idx
                    self.iris_idx = new_iris_idx
                    self.include_workbench = bool(new_wb)
                    self.include_tote = bool(new_tote)
                    self.include_prop = bool(new_prop)
                    self.pelvis_weld_stand = bool(new_weld)
                    self.dynamic_props = bool(new_dyn)
                    self.viewer.send_to_sim(
                        user_messages.SetSceneOptionsEvent(
                            covering=user_messages.COVERING_MODES[self.covering_idx],
                            include_tote=self.include_tote,
                            include_workbench=self.include_workbench,
                            include_prop=self.include_prop,
                            pelvis_weld_stand=self.pelvis_weld_stand,
                            dynamic_props=self.dynamic_props,
                            hair_pigment=user_messages.HAIR_PIGMENTS[self.hair_idx],
                            iris_pigment=user_messages.IRIS_PIGMENTS[self.iris_idx],
                        )
                    )
            finally:
                imgui.EndTable()

        if imgui.Button("Reset Pose###ResetPoseBtn"):
            self._clear_traces()
            self.viewer.send_to_sim(user_messages.ResetPoseEvent())
        imgui.SetItemTooltip(
            "Reset phase to 0.0 and\nrestore the initial clip pose."
        )
        imgui.SameLine()
        if imgui.Button("Refresh Policies###RefreshPoliciesBtn"):
            self.viewer.send_to_sim(user_messages.RefreshPoliciesEvent())
        imgui.SetItemTooltip(
            "Rescan robots/anthro-01/policies/\nand rl/runs/ for JSON policies."
        )
        imgui.SameLine()
        if imgui.Button("Clear Traces###ClearTracesBtn"):
            self._clear_traces()
        imgui.SetItemTooltip("Clear live COM-Z and\nfoot-contact force plots.")

    def build_telemetry_gui(self) -> None:
        s = self.state
        policy_quality = str(getattr(s, "policy_quality", "smoke_untrained"))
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
                ctrl_kind = str(getattr(s, "controller_kind", "qp"))
                telemetry_rows = [
                    ("COM Height (z)", f"{s.com_z:.4f} m"),
                    ("Right Foot Force", f"{s.r_foot_force_n:.2f} N"),
                    ("Left Foot Force", f"{s.l_foot_force_n:.2f} N"),
                    ("Peak Muscle Act", f"{s.peak_act:.4f}"),
                    ("Sim Time", f"{s.sim_time:.4f} s"),
                    (
                        "Controller",
                        "NEURAL GRU (zero-QP)" if ctrl_kind == "neural_gru" else ctrl_kind,
                    ),
                    ("Policy Quality", policy_quality),
                ]
                if s.play_mode in (
                    "physics_workbench_qp",
                    "physics_pick_place_qp",
                    "physics_vial_to_tote_qp",
                    "physics_bimanual_tote_qp",
                    "physics_tactile_bimanual_tote_qp",
                    "physics_unwelded_pick_place_qp",
                    "physics_unwelded_vial_to_tote_qp",
                    "physics_unwelded_bimanual_tote_qp",
                ):
                    telemetry_rows.append(
                        (
                            "QP Wrist Error",
                            f"{float(getattr(s, 'qp_wrist_error_mm', 0.0)):.2f} mm",
                        )
                    )
                if s.play_mode in (
                    "physics_pick_place_qp",
                    "physics_vial_to_tote_qp",
                    "physics_unwelded_pick_place_qp",
                    "physics_unwelded_vial_to_tote_qp",
                ):
                    telemetry_rows.append(
                        (
                            "Pick/Place Phase",
                            str(getattr(s, "pick_place_phase", "") or "-"),
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Grasp Retained",
                            "yes"
                            if bool(getattr(s, "pick_place_grasp_retained", False))
                            else "no",
                        )
                    )
                    live_slip = getattr(s, "pick_place_wrist_local_slip_mm", None)
                    peak_slip = getattr(s, "pick_place_peak_wrist_local_slip_mm", None)
                    telemetry_rows.append(
                        (
                            "Wrist-Local Slip",
                            f"{float(live_slip):.2f} mm"
                            if live_slip is not None
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Peak Wrist Slip",
                            f"{float(peak_slip):.2f} mm"
                            if peak_slip is not None
                            else "-",
                        )
                    )
                    thumb_f = getattr(s, "pick_place_thumb_force_n", None)
                    index_f = getattr(s, "pick_place_index_force_n", None)
                    shear_r = getattr(s, "pick_place_max_shear_ratio", None)
                    sq_boost = getattr(s, "pick_place_reactive_squeeze_boost_n", None)
                    r_active = bool(getattr(s, "pick_place_reactive_active", False))
                    telemetry_rows.append(
                        (
                            "Thumb Contact",
                            f"{float(thumb_f):.2f} N"
                            if thumb_f is not None
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Index Contact",
                            f"{float(index_f):.2f} N"
                            if index_f is not None
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Peak Shear Ratio",
                            f"{float(shear_r):.3f}"
                            if shear_r is not None
                            else "-",
                        )
                    )
                    if r_active and sq_boost is not None:
                        if float(sq_boost) > 0.005:
                            reactive_label = f"active (+{float(sq_boost):.2f} N)"
                        else:
                            reactive_label = "active (thumb opp.)"
                    elif sq_boost is not None:
                        reactive_label = "standby"
                    else:
                        reactive_label = "-"
                    telemetry_rows.append(("Reactive Grasp", reactive_label))
                if s.play_mode in (
                    "physics_bimanual_tote_qp",
                    "physics_tactile_bimanual_tote_qp",
                    "physics_unwelded_bimanual_tote_qp",
                ):
                    bm_r = getattr(s, "bimanual_right_force_n", None)
                    bm_l = getattr(s, "bimanual_left_force_n", None)
                    bm_lift = getattr(s, "bimanual_tote_lift_mm", None)
                    bm_shift = getattr(s, "bimanual_tote_shift_mm", None)
                    bm_xc = getattr(s, "bimanual_tactile_xc_mm", None)
                    bm_yc = getattr(s, "bimanual_tactile_yc_mm", None)
                    bm_dwr = getattr(s, "bimanual_tactile_dw_r_mm", None)
                    bm_dwl = getattr(s, "bimanual_tactile_dw_l_mm", None)
                    bm_dzs = getattr(s, "bimanual_tactile_dz_sag_mm", None)
                    bm_dzd = getattr(s, "bimanual_tactile_dz_diff_mm", None)
                    bm_rtip = getattr(s, "bimanual_right_tip_load_n", None)
                    bm_ltip = getattr(s, "bimanual_left_tip_load_n", None)
                    bm_seated = bool(getattr(s, "bimanual_both_seated", False))
                    telemetry_rows.append(
                        (
                            "Bimanual Phase",
                            str(getattr(s, "bimanual_phase", "") or "-"),
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Bilateral Grasp",
                            "yes"
                            if bool(getattr(s, "bimanual_grasp_retained", False))
                            else "no",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Hands Seated",
                            "yes" if bm_seated else "no",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Right Hand Force",
                            f"{float(bm_r):.2f} N" if bm_r is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Left Hand Force",
                            f"{float(bm_l):.2f} N" if bm_l is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tip Load R / L",
                            f"{float(bm_rtip):.1f} / {float(bm_ltip):.1f} N"
                            if (bm_rtip is not None and bm_ltip is not None)
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tactile Center X/Y",
                            f"{float(bm_xc):+.2f} / {float(bm_yc):+.2f} mm"
                            if (bm_xc is not None and bm_yc is not None)
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Width Adj R / L",
                            f"{float(bm_dwr):+.2f} / {float(bm_dwl):+.2f} mm"
                            if (bm_dwr is not None and bm_dwl is not None)
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Compl. Sag / Diff",
                            f"{float(bm_dzs):+.2f} / {float(bm_dzd):+.2f} mm"
                            if (bm_dzs is not None and bm_dzd is not None)
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tote Lift",
                            f"{float(bm_lift):.2f} mm" if bm_lift is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tote Shift X",
                            f"{float(bm_shift):.2f} mm"
                            if bm_shift is not None
                            else "-",
                        )
                    )
                if s.play_mode == "physics_unwelded_chained_workflow_qp":
                    ch_stage = int(getattr(s, "chained_stage", 0))
                    stage_lbl = (
                        "1: Vial -> Tote"
                        if ch_stage == 1
                        else ("2: Loaded Tote Shift" if ch_stage == 2 else "-")
                    )
                    ch_v_up = getattr(s, "chained_vial_upright_cos", None)
                    ch_t_up = getattr(s, "chained_tote_upright_cos", None)
                    ch_lift = getattr(s, "chained_tote_lift_mm", None)
                    ch_shift = getattr(s, "chained_tote_shift_mm", None)
                    ch_th = getattr(s, "chained_thumb_force_n", None)
                    ch_ix = getattr(s, "chained_index_force_n", None)
                    ch_rh = getattr(s, "chained_right_hand_force_n", None)
                    ch_lh = getattr(s, "chained_left_hand_force_n", None)
                    ch_rtip = getattr(s, "chained_right_tip_load_n", None)
                    ch_ltip = getattr(s, "chained_left_tip_load_n", None)
                    telemetry_rows.append(("Workflow Stage", stage_lbl))
                    telemetry_rows.append(
                        (
                            "Workflow Phase",
                            str(getattr(s, "chained_phase", "") or "-"),
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Grasp Retained",
                            "yes"
                            if bool(getattr(s, "chained_grasp_retained", False))
                            else "no",
                        )
                    )
                    if ch_stage == 1:
                        telemetry_rows.append(
                            (
                                "Thumb / Index Force",
                                f"{float(ch_th):.2f} / {float(ch_ix):.2f} N"
                                if (ch_th is not None and ch_ix is not None)
                                else "-",
                            )
                        )
                    elif ch_stage == 2:
                        telemetry_rows.append(
                            (
                                "Hand Force R / L",
                                f"{float(ch_rh):.2f} / {float(ch_lh):.2f} N"
                                if (ch_rh is not None and ch_lh is not None)
                                else "-",
                            )
                        )
                        telemetry_rows.append(
                            (
                                "Tip Load R / L",
                                f"{float(ch_rtip):.1f} / {float(ch_ltip):.1f} N"
                                if (ch_rtip is not None and ch_ltip is not None)
                                else "-",
                            )
                        )
                    telemetry_rows.append(
                        (
                            "Vial In Cavity",
                            "yes"
                            if bool(getattr(s, "chained_vial_inside_cavity", False))
                            else "no",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Vial Upright",
                            f"{float(ch_v_up):.4f}" if ch_v_up is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tote Upright",
                            f"{float(ch_t_up):.4f}" if ch_t_up is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tote Airborne",
                            "yes"
                            if bool(getattr(s, "chained_tote_airborne", False))
                            else "no",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tote Lift",
                            f"{float(ch_lift):.2f} mm" if ch_lift is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tote Shift X",
                            f"{float(ch_shift):.2f} mm" if ch_shift is not None else "-",
                        )
                    )
                if s.play_mode in (
                    "physics_unwelded_bipedal_step_qp",
                    "physics_unwelded_bipedal_step_neural",
                    "physics_unwelded_yaw_turn_qp",
                    "physics_unwelded_lunar_step_qp",
                    "physics_unwelded_lunar_step_neural",
                    "physics_unwelded_martian_step_neural",
                ):
                    st_r_clr = getattr(s, "step_r_foot_clearance_mm", None)
                    st_l_clr = getattr(s, "step_l_foot_clearance_mm", None)
                    st_sw_clr = getattr(s, "step_swing_foot_clearance_mm", None)
                    st_fwd = getattr(s, "step_forward_progress_m", None)
                    st_cfwd = getattr(s, "step_com_forward_progress_m", None)
                    st_yaw = float(getattr(s, "pelvis_yaw_deg", 0.0))
                    st_width = getattr(s, "stance_width_mm", None)
                    telemetry_rows.append(
                        (
                            "Step Phase",
                            str(getattr(s, "step_phase", "") or "-"),
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Completed Steps",
                            f"{int(getattr(s, 'step_completed_steps', 0))} "
                            f"(active #{int(getattr(s, 'step_index', 0))})",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Support / Swing Leg",
                            f"{str(getattr(s, 'step_support_leg', '') or '-')} / "
                            f"{str(getattr(s, 'step_swing_leg', '') or '-')}",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Foot Clearance R / L",
                            f"{float(st_r_clr):.1f} / {float(st_l_clr):.1f} mm"
                            if (st_r_clr is not None and st_l_clr is not None)
                            else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Swing Clearance",
                            f"{float(st_sw_clr):.2f} mm" if st_sw_clr is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Forward Progress",
                            f"{float(st_fwd):+.4f} m" if st_fwd is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "COM Progress",
                            f"{float(st_cfwd):+.4f} m" if st_cfwd is not None else "-",
                        )
                    )
                    telemetry_rows.append(("Pelvis Yaw", f"{st_yaw:+.2f} deg"))
                    telemetry_rows.append(
                        (
                            "Stance Width",
                            f"{float(st_width):.1f} mm" if st_width is not None else "-",
                        )
                    )
                if s.play_mode == "physics_unwelded_loco_manip_qp":
                    lm_stage = int(getattr(s, "loco_manip_stage", 0))
                    lm_lbl = (
                        "1: Approach Walk"
                        if lm_stage == 1
                        else ("2: Workbench Pick & Place" if lm_stage == 2 else "-")
                    )
                    lm_gerr = getattr(s, "loco_manip_goal_xy_err_mm", None)
                    lm_w = getattr(s, "stance_width_mm", None)
                    telemetry_rows.append(("Loco-Manip Stage", lm_lbl))
                    telemetry_rows.append(
                        ("Loco-Manip Phase", str(getattr(s, "loco_manip_phase", "") or "-"))
                    )
                    telemetry_rows.append(
                        (
                            "Grasp Retained",
                            "yes"
                            if bool(getattr(s, "loco_manip_grasp_retained", False))
                            else "no",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Goal XY Error",
                            f"{float(lm_gerr):.1f} mm" if lm_gerr is not None else "-",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Stance Width",
                            f"{float(lm_w):.1f} mm" if lm_w is not None else "-",
                        )
                    )
                if s.play_mode in (
                    "physics_unwelded_soccer_goalie_qp",
                    "physics_unwelded_tennis_rally_qp",
                    "physics_unwelded_tennis_rally_neural",
                ):
                    telemetry_rows.append(
                        ("Sports Phase", str(getattr(s, "sports_phase", "") or "-"))
                    )
                    telemetry_rows.append(
                        (
                            "Tether Tension",
                            f"{float(getattr(s, 'sports_tether_tension_n', 0.0)):.2f} N",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Court Shear",
                            f"{float(getattr(s, 'sports_court_shear_n', 0.0)):.2f} N",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Non-Rubber Contacts",
                            f"{int(getattr(s, 'sports_non_rubber_contacts', 0))}",
                        )
                    )
                    r_clr = getattr(s, "sports_racket_clearance_mm", None)
                    if r_clr is not None:
                        telemetry_rows.append(
                            ("Racket Clearance", f"{float(r_clr):.1f} mm")
                        )
                        telemetry_rows.append(
                            (
                                "Racket Released",
                                "YES"
                                if bool(getattr(s, "sports_racket_released", False))
                                else "no",
                            )
                        )
                    telemetry_rows.append(
                        (
                            "Ball Contact / Outcome",
                            f"{'yes' if bool(getattr(s, 'sports_ball_contacted', False)) else 'no'} / "
                            f"{str(getattr(s, 'sports_shot_outcome', '') or '-')}",
                        )
                    )
                if s.play_mode in (
                    "physics_unwelded_fruit_juicing_qp",
                    "physics_unwelded_pancake_cooking_qp",
                    "physics_unwelded_laundry_handling_qp",
                    "physics_unwelded_laundry_handling_neural",
                ):
                    telemetry_rows.append(
                        ("Domestic Phase", str(getattr(s, "domestic_phase", "") or "-"))
                    )
                    telemetry_rows.append(
                        (
                            "Primary / Secondary",
                            f"{float(getattr(s, 'domestic_primary_metric', 0.0)):.3f} / "
                            f"{float(getattr(s, 'domestic_secondary_metric', 0.0)):.3f}",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Domestic Status",
                            str(getattr(s, "domestic_status", "") or "-"),
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tether Tension",
                            f"{float(getattr(s, 'domestic_tether_tension_n', 0.0)):.2f} N",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Hazards / Non-Rubber",
                            f"{int(getattr(s, 'domestic_hazard_count', 0))} / "
                            f"{int(getattr(s, 'domestic_non_rubber_contacts', 0))}",
                        )
                    )
                if s.play_mode in (
                    "physics_unwelded_modular_assembly_qp",
                    "physics_unwelded_modular_assembly_neural",
                    "physics_unwelded_sapling_planting_qp",
                ):
                    telemetry_rows.append(
                        ("Assembly Phase", str(getattr(s, "assembly_phase", "") or "-"))
                    )
                    telemetry_rows.append(
                        (
                            "XY Error / Upright",
                            f"{float(getattr(s, 'assembly_primary_metric', 0.0)):.2f} mm / "
                            f"{float(getattr(s, 'assembly_secondary_metric', 0.0)):.4f}",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Assembly Status",
                            str(getattr(s, "assembly_status", "") or "-"),
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Tether / Non-Rubber",
                            f"{float(getattr(s, 'assembly_tether_tension_n', 0.0)):.2f} N / "
                            f"{int(getattr(s, 'assembly_non_rubber_contacts', 0))}",
                        )
                    )
                grav_g = float(getattr(s, "gravity_g", 1.0))
                phys_cov = str(getattr(s, "physical_covering", "none"))
                if abs(grav_g - 1.0) > 1e-4 or phys_cov != "none":
                    telemetry_rows.append(("Gravity", f"{grav_g:.3f} g"))
                    telemetry_rows.append(("Physical Covering", phys_cov))
                if s.play_mode in (
                    "physics_stand_balance_qp",
                    "physics_unwelded_pick_place_qp",
                    "physics_unwelded_vial_to_tote_qp",
                    "physics_unwelded_bimanual_tote_qp",
                    "physics_unwelded_chained_workflow_qp",
                    "physics_unwelded_bipedal_step_qp",
                    "physics_unwelded_bipedal_step_neural",
                    "physics_unwelded_yaw_turn_qp",
                    "physics_unwelded_loco_manip_qp",
                    "physics_unwelded_lunar_step_qp",
                    "physics_unwelded_lunar_step_neural",
                    "physics_unwelded_soccer_goalie_qp",
                    "physics_unwelded_tennis_rally_qp",
                    "physics_unwelded_fruit_juicing_qp",
                    "physics_unwelded_pancake_cooking_qp",
                    "physics_unwelded_laundry_handling_qp",
                    "physics_unwelded_laundry_handling_neural",
                    "physics_unwelded_modular_assembly_qp",
                    "physics_unwelded_modular_assembly_neural",
                    "physics_unwelded_sapling_planting_qp",
                ):
                    telemetry_rows.append(
                        (
                            "Pelvis Tilt",
                            f"{float(getattr(s, 'pelvis_tilt_deg', 0.0)):.2f} deg",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Balance Upright",
                            "yes"
                            if bool(getattr(s, "balance_upright", False))
                            else "no",
                        )
                    )
                    telemetry_rows.append(
                        (
                            "Bilateral Support",
                            "yes"
                            if bool(getattr(s, "balance_bilateral_support", False))
                            else "no",
                        )
                    )
                for label, val in telemetry_rows:
                    imgui.TableNextRow()
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(label)
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(val)
            finally:
                imgui.EndTable()

    def build_traces_gui(self) -> None:
        if not imgui.CollapsingHeader(
            "Live Telemetry Traces###AnthroTracesHeader",
            int(imgui.TreeNodeFlags.DefaultOpen),
        ):
            return
        xs, coms, tilts, rfs, lfs, sws = self._ensure_trace_buffers()
        is_physics = self.state.play_mode in (
            "physics_tonic",
            "physics_smoke_untrained",
            "physics_policy",
            "physics_workbench_qp",
            "physics_pick_place_qp",
            "physics_vial_to_tote_qp",
            "physics_bimanual_tote_qp",
            "physics_stand_balance_qp",
            "physics_tactile_bimanual_tote_qp",
            "physics_unwelded_pick_place_qp",
            "physics_unwelded_vial_to_tote_qp",
            "physics_unwelded_bimanual_tote_qp",
            "physics_unwelded_chained_workflow_qp",
            "physics_unwelded_bipedal_step_qp",
            "physics_unwelded_bipedal_step_neural",
            "physics_unwelded_yaw_turn_qp",
            "physics_unwelded_loco_manip_qp",
            "physics_unwelded_lunar_step_qp",
            "physics_unwelded_lunar_step_neural",
            "physics_unwelded_martian_step_neural",
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_tennis_rally_qp",
            "physics_unwelded_tennis_rally_neural",
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
            "physics_unwelded_laundry_handling_qp",
            "physics_unwelded_laundry_handling_neural",
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_sapling_planting_qp",
        )
        x_label = "Sim Time (s)" if is_physics else "Sample"
        axis_flags = int(implot.AxisFlags.AutoFit)

        if implot.BeginPlot(
            "COM Height (z)##AnthroComZPlot", imgui.Vec2(-1.0, 110.0)
        ):
            try:
                implot.SetupAxes(x_label, "m", axis_flags, axis_flags)
                if xs:
                    implot.PlotLine("COM z", xs, coms)
            finally:
                implot.EndPlot()

        if self.state.play_mode in (
            "physics_stand_balance_qp",
            "physics_unwelded_pick_place_qp",
            "physics_unwelded_vial_to_tote_qp",
            "physics_unwelded_bimanual_tote_qp",
            "physics_unwelded_chained_workflow_qp",
            "physics_unwelded_bipedal_step_qp",
            "physics_unwelded_bipedal_step_neural",
            "physics_unwelded_yaw_turn_qp",
            "physics_unwelded_loco_manip_qp",
            "physics_unwelded_lunar_step_qp",
            "physics_unwelded_lunar_step_neural",
            "physics_unwelded_martian_step_neural",
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_tennis_rally_qp",
            "physics_unwelded_tennis_rally_neural",
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
            "physics_unwelded_laundry_handling_qp",
            "physics_unwelded_laundry_handling_neural",
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_sapling_planting_qp",
        ):
            if implot.BeginPlot(
                "Pelvis Tilt##AnthroPelvisTiltPlot", imgui.Vec2(-1.0, 110.0)
            ):
                try:
                    implot.SetupAxes(x_label, "deg", axis_flags, axis_flags)
                    if xs:
                        implot.PlotLine("Pelvis tilt (deg)", xs, tilts)
                finally:
                    implot.EndPlot()

        if self.state.play_mode in (
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
            "physics_unwelded_laundry_handling_qp",
            "physics_unwelded_laundry_handling_neural",
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_sapling_planting_qp",
        ):
            assert self._trace_domestic_primary is not None and self._trace_tether_n is not None
            plot_title = (
                "Assembly XY Error & Tether##AnthroAssemblyPlot"
                if self.state.play_mode
                in (
                    "physics_unwelded_modular_assembly_qp",
                    "physics_unwelded_modular_assembly_neural",
                    "physics_unwelded_sapling_planting_qp",
                )
                else "Domestic Metric & Tether##AnthroDomesticPlot"
            )
            if implot.BeginPlot(
                plot_title,
                imgui.Vec2(-1.0, 110.0),
            ):
                try:
                    implot.SetupAxes(x_label, "metric / N", axis_flags, axis_flags)
                    if xs:
                        implot.PlotLine("Primary metric", xs, self._trace_domestic_primary)
                        implot.PlotLine("Tether (N)", xs, self._trace_tether_n)
                finally:
                    implot.EndPlot()

        if self.state.play_mode in (
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_tennis_rally_qp",
            "physics_unwelded_tennis_rally_neural",
        ):
            assert self._trace_tether_n is not None and self._trace_court_shear_n is not None
            if implot.BeginPlot(
                "Safety Harness & Court Shear##AnthroSportsSafetyPlot",
                imgui.Vec2(-1.0, 110.0),
            ):
                try:
                    implot.SetupAxes(x_label, "N", axis_flags, axis_flags)
                    if xs:
                        implot.PlotLine("Tether (N)", xs, self._trace_tether_n)
                        implot.PlotLine("Court shear (N)", xs, self._trace_court_shear_n)
                finally:
                    implot.EndPlot()

        if self.state.play_mode in (
            "physics_unwelded_bipedal_step_qp",
            "physics_unwelded_bipedal_step_neural",
            "physics_unwelded_yaw_turn_qp",
            "physics_unwelded_lunar_step_qp",
            "physics_unwelded_lunar_step_neural",
            "physics_unwelded_martian_step_neural",
        ):
            if implot.BeginPlot(
                "Swing Foot Clearance##AnthroSwingClearancePlot",
                imgui.Vec2(-1.0, 110.0),
            ):
                try:
                    implot.SetupAxes(x_label, "mm", axis_flags, axis_flags)
                    if xs:
                        implot.PlotLine("Swing clr (mm)", xs, sws)
                finally:
                    implot.EndPlot()

        if self.state.play_mode in (
            "physics_unwelded_yaw_turn_qp",
            "physics_unwelded_loco_manip_qp",
            "physics_unwelded_lunar_step_qp",
            "physics_unwelded_lunar_step_neural",
            "physics_unwelded_martian_step_neural",
        ):
            assert self._trace_yaw_deg is not None and self._trace_stance_w is not None
            if implot.BeginPlot(
                "Pelvis Yaw & Stance Width##AnthroYawWidthPlot",
                imgui.Vec2(-1.0, 110.0),
            ):
                try:
                    implot.SetupAxes(x_label, "deg / mm", axis_flags, axis_flags)
                    if xs:
                        implot.PlotLine("Yaw (deg)", xs, self._trace_yaw_deg)
                        implot.PlotLine("Width (mm)", xs, self._trace_stance_w)
                finally:
                    implot.EndPlot()

        if implot.BeginPlot(
            "Foot Contact Forces##AnthroFootForcePlot", imgui.Vec2(-1.0, 110.0)
        ):
            try:
                implot.SetupAxes(x_label, "N", axis_flags, axis_flags)
                if xs:
                    implot.PlotLine("R foot (N)", xs, rfs)
                    implot.PlotLine("L foot (N)", xs, lfs)
            finally:
                implot.EndPlot()

    def _filtered_muscle_rows(self) -> list[tuple[str, float, float]]:
        rows = self.state.muscle_preview_rows
        groups = getattr(user_messages, "MUSCLE_GROUPS", ("All", "Hand", "Arm", "Trunk", "Leg"))
        if self.muscle_group_idx < 0 or self.muscle_group_idx >= len(groups):
            self.muscle_group_idx = 0
        group_name = groups[self.muscle_group_idx]
        query = str(self.muscle_search).strip().lower()
        classifier = getattr(user_messages, "classify_muscle_group", None)

        filtered: list[tuple[str, float, float]] = []
        for row in rows:
            name = row[0]
            if group_name != "All" and classifier is not None:
                if classifier(name) != group_name:
                    continue
            if query and query not in name.lower():
                continue
            filtered.append(row)
        return filtered

    def build_muscle_table_gui(self) -> None:
        total_rows = self.state.muscle_preview_rows
        groups = list(
            getattr(user_messages, "MUSCLE_GROUPS", ("All", "Hand", "Arm", "Trunk", "Leg"))
        )
        filter_flags = int(imgui.TableFlags.SizingStretchProp) | int(
            imgui.TableFlags.NoPadOuterX
        )
        if imgui.BeginTable("##anthro_muscle_filter_bar", 2, filter_flags):
            try:
                imgui.TableSetupColumn(
                    "FilterLabel", int(imgui.TableColumnFlags.WidthFixed)
                )
                imgui.TableSetupColumn(
                    "FilterControl", int(imgui.TableColumnFlags.WidthStretch), 1.0
                )

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Muscle Group:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                grp_changed, new_grp_idx = imgui.Combo(
                    "##muscle_group_filter", self.muscle_group_idx, groups
                )
                if grp_changed and 0 <= new_grp_idx < len(groups):
                    self.muscle_group_idx = new_grp_idx

                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted("Search:")
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1)
                srch_changed, new_srch = imgui.InputText(
                    "##muscle_search", str(self.muscle_search)
                )
                if srch_changed:
                    self.muscle_search = str(new_srch)
            finally:
                imgui.EndTable()

        rows = self._filtered_muscle_rows()
        imgui.TextUnformatted(f"Actuators ({len(rows)} / {len(total_rows)})")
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
