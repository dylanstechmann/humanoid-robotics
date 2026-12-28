# Anthro-01 MuJoCo Studio Workspace

Interactive MuJoCo Studio Web + Dear ImGui + ImPlot inspection workspace for Anthro-01.

**Safety & Policy Scope:** `SIMULATION ONLY / smoke_untrained`. Checked-in
`robots/anthro-01/policies/smoke_untrained.json` is an untrained pipeline
smoke-test policy (`quality: smoke_untrained`) and is not qualified for physical
operation (`physical_operation_authorized: false`, `manufacturing_release: false`).

## Architecture

- `messages.py` -- Shared `@dataclass(frozen=True)` `PlaybackStateSnapshot` and
  control events (`SetClipEvent`, `SetPhaseEvent`, `SetHandPostureEvent`,
  `SetSceneOptionsEvent`, `SetPlayModeEvent`, `SetPolicyEvent`,
  `RefreshPoliciesEvent`, `ResetPoseEvent`, `ApplyPresetEvent`,
  `ReplayPickPlaceEvent`), the five covering modes
  (`none`, `legacy_printed_shell`, `printed_polymer`, `printed_metal`,
  `bioprinted_skin`), hair/iris pigment tables, thirty-three one-click `WORKBENCH_PRESETS`
  (`kinematic_stand`, `workbench_reach_qp`, `pick_place_tabletop`,
  `pick_place_vial_to_tote`, `bimanual_tote_lift`, `unwelded_stand_balance`,
  `tactile_bimanual_tote`, `unwelded_pick_place`, `unwelded_vial_to_tote`,
  `unwelded_bimanual_tote`, `unwelded_chained_workflow`, `unwelded_bipedal_step`,
  `unwelded_bipedal_step_neural`, `unwelded_yaw_turn`, `unwelded_walk_and_pick`,
  `unwelded_martian_step_neural`, `unwelded_lunar_step`, `unwelded_lunar_step_neural`,
  `unwelded_soccer_goalie`, `unwelded_soccer_goalie_neural`, `unwelded_tennis_rally`,
  `unwelded_tennis_rally_neural`, `unwelded_fruit_juicing`,
  `unwelded_fruit_juicing_neural`, `unwelded_pancake_cooking`,
  `unwelded_pancake_cooking_neural`, `unwelded_laundry_handling`,
  `unwelded_laundry_handling_neural`, `unwelded_modular_assembly`,
  `unwelded_modular_assembly_neural`, `unwelded_modular_assembly_mars_neural`,
  `unwelded_sapling_planting`, `unwelded_sapling_planting_neural`),
  `physics_workbench_qp`, `physics_pick_place_qp`, `physics_vial_to_tote_qp`,
  `physics_bimanual_tote_qp`, and `physics_stand_balance_qp` modes (with
  `active_preset`, `pick_place_phase`, `pick_place_grasp_retained`,
  `pick_place_wrist_local_slip_mm`, `pick_place_peak_wrist_local_slip_mm`,
  `pick_place_thumb_force_n`, `pick_place_index_force_n`,
  `pick_place_max_shear_ratio`, `pick_place_reactive_squeeze_boost_n`,
  `pick_place_reactive_active`, `bimanual_phase`, `bimanual_grasp_retained`,
  `bimanual_right_force_n`, `bimanual_left_force_n`, `bimanual_tote_lift_mm`,
  `bimanual_tote_shift_mm`, `pelvis_tilt_deg`, `balance_upright`, and
  `balance_bilateral_support` telemetry fields), and the 416-muscle
  anatomical group classifier (`All`, `Hand`, `Arm`, `Trunk`, `Leg`).
- `sim_plugin.py` -- `AnthroSimPlugin` running on the simulation thread. Builds
  the non-mutating visual `MjSpec` scene via `tools/anthro/compose_anthro_scene.py`
  (supporting all five coverings from `robots/anthro-01/coverings.json` with
  hands unobscured, optional `workbench_table`, handle-aligned
  `calibration_tote`, `calibration_vial`, `Pelvis Weld Stand`, and
  `Dynamic Props` with Anthro-01 DOF slicing keeping `OBS_DIM=1515` invariant),
  applies one-click workbench presets in a single scene reload (`ApplyPresetEvent`)
  and clean `t = 0` restarts (`ReplayPickPlaceEvent`),
  handles kinematic clip playback/scrubbing via `rl/reference_gait.py`
  (`StepEvent` at `Priority.USER` consumes stepping in kinematic modes and
  honors `StepControl.set_paused(...)` + `SimHistory`), runs tonic or compiled
  JSON policies (`robots/anthro-01/policies/*.json` and `rl/runs/**/*.json`,
  exposed as repo-relative POSIX labels with zero host path leaks), drives
  live 71-DOF FISTA Hill-muscle QP workbench tracking via
  `tools/anthro/workbench_reach_qp.py` in `physics_workbench_qp` mode as well
  as the 7-phase dynamic tabletop and vial-into-tote steppers
  (`WorkbenchPickPlaceStepper` / `WorkbenchPickPlaceStepper.for_vial_to_tote`)
  in opt-in `physics_pick_place_qp` and `physics_vial_to_tote_qp` modes,
  drives dynamic bimanual `calibration_tote` handle lift-and-shift via
  `tools/anthro/bimanual_tote_qp.py` (`BimanualToteStepper`) in
  `physics_bimanual_tote_qp` mode, and drives floating-base unwelded
  `pelvis_weld_stand=False` 416-muscle standing balance via
  `tools/anthro/stand_balance_qp.py` (`UnweldedStandBalanceController`) in
  `physics_stand_balance_qp` mode.
- `viewer_plugin.py` -- `AnthroViewerPlugin` running on the viewer thread.
  Renders the Dear ImGui control panel using the Tables API, one-click
  Workbench Presets (`Kinematic Stand`, `Workbench Reach QP`,
  `Tabletop Pick & Place`, `Vial-Into-Tote QP`, `Bimanual Tote Lift`,
  `Unwelded Stand Balance`) plus a `Replay Pick/Place`
  trigger, `ListClipper` with muscle-group (`All`, `Hand`, `Arm`, `Trunk`,
  `Leg`) and substring search filtering for the 416-actuator telemetry view,
  policy selector (`SetPolicyEvent` / `RefreshPoliciesEvent`),
  covering/pigment/workbench/weld/dynamic-prop scene controls, QP wrist error,
  pick-and-place phase, grasp-retention, live/peak wrist-local slip, thumb and
  index contact force, peak shear ratio, reactive grasp status, bimanual
  phase / bilateral force / tote lift / lateral shift telemetry, unwelded
  pelvis tilt / upright / bilateral foot support telemetry,
  and live ImPlot telemetry traces for COM-Z height (`m`), pelvis tilt (`deg`
  in `physics_stand_balance_qp`), and bilateral foot contact forces (`N`),
  decoupled from physics execution.

## Launch

Run `studiod.py` from `<repo_root>` with a Python environment providing
`mujoco==4.1.0`:

```sh
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 <skill_dir>/mujoco-studio-sidecar/scripts/studiod.py \
  --workspace_dir=tools/anthro/studio
```

Open `[MuJoCo Studio](sidecar://robotics/mujoco_studio/)` in the IDE sidecar
pane (or `http://127.0.0.1:<http_port>` locally) once ready.

## Headless Verification

```sh
# Repo-local Studio plugin, ImGui/ImPlot build_gui(), and offscreen RGB+depth smoke tests
ANTHRO_REQUIRE_RENDER=1 MUJOCO_GL=osmesa \
  uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 -B -m unittest tests.test_anthro_studio_and_render -v

# Optional sidecar daemon headless step check
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 <skill_dir>/mujoco-studio-sidecar/scripts/studiod.py \
  --workspace_dir=tools/anthro/studio \
  --headless_test_steps=3 \
  --session_file=<runtime_dir>/session.json \
  --runtime_dir=<runtime_dir>
```

Check `<runtime_dir>/status.json` for `"ok": true` across `scene`, `messages`,
`sim_plugin`, and `viewer_plugin`.

## Milestone 18 Presets, Play Modes & Tactile / Unwelded Telemetry

Four one-click Milestone 18 presets and play modes extend the studio workspace
while keeping the six M14-M17 presets, ten earlier play modes, and `OBS_DIM=1515`
policy observation shape unchanged:

- `tactile_bimanual_tote` -> `physics_tactile_bimanual_tote_qp`: tactile
  handle-centering and force-compliant bimanual `calibration_tote` lift & shift.
- `unwelded_pick_place` -> `physics_unwelded_pick_place_qp`: unwelded floating-base
  (`pelvis_weld_stand=False`, `416` Hill muscles, zero external root wrenches)
  tabletop vial pick-and-place with live balance & grip telemetry.
- `unwelded_vial_to_tote` -> `physics_unwelded_vial_to_tote_qp`: unwelded
  floating-base vial-into-tote cavity insertion with live balance & grip telemetry.
- `unwelded_bimanual_tote` -> `physics_unwelded_bimanual_tote_qp`: stretch-goal
  unwelded floating-base bimanual `calibration_tote` manipulation.

`PlaybackStateSnapshot` exposes live tactile handle-centering fields
(`bimanual_tactile_xc_mm`, `bimanual_tactile_yc_mm`, `bimanual_tactile_dw_r_mm`,
`bimanual_tactile_dw_l_mm`, `bimanual_tactile_dz_sag_mm`,
`bimanual_tactile_dz_diff_mm`, `bimanual_right_tip_load_n`,
`bimanual_left_tip_load_n`, `bimanual_both_seated`) and unwelded balance
telemetry (`pelvis_tilt_deg`, `balance_upright`, `balance_bilateral_support`,
plus live `Pelvis Tilt (deg)` ImPlot trace), synchronized across pause, replay,
and backward/forward or mid-interval `SimHistory` scrub and resume.

## Milestone 19 Presets, Play Modes & Chained / Stepping Telemetry

Two one-click Milestone 19 presets and play modes extend the studio workspace
strictly under floating-base `pelvis_weld_stand=False` physics while keeping all
ten M14-M18 presets, fourteen earlier play modes, and `OBS_DIM=1515` invariant:

- `unwelded_chained_workflow` -> `physics_unwelded_chained_workflow_qp`: single
  unbroken unwelded two-stage workflow (`UnweldedChainedWorkflowStepper`) that
  inserts the dynamic `0.22 kg` `calibration_vial` into the `calibration_tote`
  (mounted at `tote_pos=(-0.025, -0.480, 0.800)`) and smoothly transitions into
  bilateral tactile handle lifting and lateral shifting of the now-loaded
  `1.42 kg` tote without resetting simulation state.
- `unwelded_bipedal_step` -> `physics_unwelded_bipedal_step_qp`: unwelded
  floating-base `416`-muscle dynamic bipedal stepping and quiet-standing recovery
  (`UnweldedBipedalStepController`) with zero pelvis weld and zero external
  stabilizing wrenches.

`PlaybackStateSnapshot` exposes live chained-workflow fields (`chained_stage`,
`chained_phase`, `chained_vial_inside_cavity`, `chained_vial_upright_cos`,
`chained_tote_upright_cos`, `chained_tote_airborne`, `chained_tote_lift_mm`,
`chained_tote_shift_mm`, `chained_grasp_retained`, `chained_thumb_force_n`,
`chained_index_force_n`, `chained_right_hand_force_n`,
`chained_left_hand_force_n`, `chained_right_tip_load_n`,
`chained_left_tip_load_n`) and dynamic bipedal stepping fields (`step_phase`,
`step_index`, `step_completed_steps`, `step_support_leg`, `step_swing_leg`,
`step_r_foot_clearance_mm`, `step_l_foot_clearance_mm`,
`step_swing_foot_clearance_mm`, `step_forward_progress_m`,
`step_com_forward_progress_m`), plus a live `Swing Foot Clearance (mm)` ImPlot
trace in `physics_unwelded_bipedal_step_qp` mode, synchronized across pause,
replay (`ReplayPickPlaceEvent`), and backward/forward or mid-interval
`SimHistory` scrubbing and resume (`<= 1e-12` `qpos` parity).

## Milestone 20 Presets, Play Modes & Locomotion v2 / Loco-Manipulation / Lunar Telemetry

Three one-click Milestone 20 presets and play modes extend the studio workspace
strictly under floating-base `pelvis_weld_stand=False` physics while keeping all
twelve M14-M19 presets, sixteen earlier play modes, `OBS_DIM=1515`, and
`smoke_untrained.json` index-0 discovery order invariant:

- `unwelded_yaw_turn` -> `physics_unwelded_yaw_turn_qp`: 6-step heading-frame
  progressive `-25 deg` yaw turn with dual-phase double-support anti-slip
  stance-width preservation and quiet-standing recovery.
- `unwelded_walk_and_pick` -> `physics_unwelded_loco_manip_qp`: zero-reset
  continuous approach walk to the workbench (`workbench_pos=(-0.025, -0.925, 0.0)`)
  followed seamlessly by unwelded tabletop vial pick-and-place
  (`UnweldedLocoManipStepper`, zero simulation reset between stages).
- `unwelded_lunar_step` -> `physics_unwelded_lunar_step_qp`: Moon gravity
  (`0.165 g`) dynamic 4-step bipedal walk with the additive simulation-only
  `elastomer_rubber` physical covering overlay (`geom_priority=1`,
  `hands_unobscured: true`, `bioprinted_skin` deferred).

`PlaybackStateSnapshot` exposes live `gravity_g`, `physical_covering`,
`pelvis_yaw_deg`, `stance_width_mm`, `loco_manip_stage`, `loco_manip_phase`,
`loco_manip_grasp_retained`, and `loco_manip_goal_xy_err_mm` telemetry plus a
live `Pelvis Yaw & Stance Width (deg / mm)` ImPlot trace, synchronized across
exact `t = 0` harness parity and `<= 1e-12` `SimHistory` backward-scrub and
resume parity.

## Milestone 21 Presets, Play Modes & Sports Safety Harness Telemetry

Two one-click Milestone 21 floating-base (`pelvis_weld_stand=False`) sports
pilot presets extend the studio workspace to `17` presets while preserving all
`15` M14-M20 presets, `OBS_DIM=1515`, and `smoke_untrained.json` index-0
policy discovery order invariant:

- `unwelded_soccer_goalie` -> `physics_unwelded_soccer_goalie_qp`: floating-base
  `416`-muscle soccer goalie (`tools/anthro/soccer_goalie_qp.py`) with the
  shared `SafetyHarnessRig` (slack overhead fall-arrest tether, exact `0.0 N`
  tension during upright saves, `elastomer_rubber` non-marking court protection)
  and dynamic `0.43 kg` soccer ball in front of the `2.4 m x 1.8 m` goal frame.
- `unwelded_tennis_rally` -> `physics_unwelded_tennis_rally_qp`: floating-base
  `416`-muscle tennis groundstroke rally (`tools/anthro/tennis_rally_qp.py`,
  `dt = 0.001 s` anti-tunneling substep, `100 Hz` control) with the `0.30 kg`
  palm + `radius_r` forearm-cuff anchored racket, ITF-calibrated `0.058 kg`
  tennis ball (`e ~= 0.75`), and regulation `0.914 m` net.

`PlaybackStateSnapshot` exposes live `sports_scene`, `sports_phase`,
`sports_tether_tension_n`, `sports_court_shear_n`, `sports_non_rubber_contacts`,
`sports_racket_clearance_mm`, `sports_racket_released`, `sports_ball_contacted`,
and `sports_shot_outcome` telemetry plus a live `Safety Harness & Court Shear (N)`
ImPlot trace, synchronized across exact `t = 0` harness parity and `<= 1e-12`
`SimHistory` backward-scrub and resume parity (`SIMULATION ONLY / smoke_untrained`).

## Milestone 22 Presets, Play Modes & Domestic Kitchen / Laundry Telemetry

Three one-click Milestone 22 floating-base (`pelvis_weld_stand=False`) domestic
task presets extend the studio workspace to `20` presets while preserving all
`17` M14-M21 presets, `OBS_DIM=1515`, and `smoke_untrained.json` index-0
policy discovery order invariant:

- `unwelded_fruit_juicing` -> `physics_unwelded_fruit_juicing_qp`: floating-base
  `416`-muscle whole-citrus fruit juicing (`tools/anthro/fruit_juicing_qp.py`)
  with the shared `SafetyHarnessRig`, Stage-1 zero-oracle tactile citrus pick
  into the press cup, and zero-reset Stage-2 bimanual base stabilization +
  toggle-cam rack-and-pinion press stroke.
- `unwelded_pancake_cooking` -> `physics_unwelded_pancake_cooking_qp`:
  floating-base `416`-muscle pancake cooking (`tools/anthro/pancake_cooking_qp.py`)
  with the pivoted benchtop batter ladle, elevated `z = 0.885 m` electric
  griddle with hot-zone hand-contact monitoring, `0.12 kg` forearm/palm-cuff
  beveled nylon spatula, and adjacent ceramic `serving_plate`.
- `unwelded_laundry_handling` -> `physics_unwelded_laundry_handling_qp`:
  floating-base `416`-muscle bare-hand laundry folding and basket transfer
  (`tools/anthro/laundry_handling_qp.py`) driving a 3D-printable passive 3-wing
  geared hinged folding board (zero motors, zero wrist welds, zero garment welds)
  beside a recessed open `laundry_basket`.

`PlaybackStateSnapshot` exposes live `domestic_scene`, `domestic_phase`,
`domestic_primary_metric`, `domestic_secondary_metric`, `domestic_hazard_count`,
`domestic_tether_tension_n`, `domestic_non_rubber_contacts`, and
`domestic_status` telemetry plus a live `Domestic Metric & Tether` ImPlot
trace, synchronized across exact `t = 0` harness parity and `<= 1e-12`
`SimHistory` backward-scrub and resume parity (`SIMULATION ONLY / smoke_untrained`).

## Milestone 23 Presets, Play Modes & Modular Assembly / Sapling Planting Telemetry

Two one-click Milestone 23 floating-base (`pelvis_weld_stand=False`) printable-material
assembly and non-destructive stewardship presets extend the studio workspace to `22`
presets while preserving all `20` M14-M22 presets, `OBS_DIM=1515`, and
`smoke_untrained.json` index-0 policy discovery order invariant:

- `unwelded_modular_assembly` -> `physics_unwelded_modular_assembly_qp`:
  floating-base `416`-muscle printable-material modular habitat assembly
  (`tools/anthro/modular_plastic_assembly_qp.py`, zero wood) with the shared
  `SafetyHarnessRig`, Stage 1 tactile 5-finger insertion of the low-CoM
  steel-base `metal_alignment_pin` into the `polymer_wall_panel` central locking
  bore, and zero-reset Stage 2 bimanual carry and compliant elastomer-gasket
  receiver dock seating (`<= 8.0 mm` XY tolerance).
- `unwelded_sapling_planting` -> `physics_unwelded_sapling_planting_qp`:
  floating-base `416`-muscle non-destructive sapling planting
  (`tools/anthro/sapling_planting_qp.py`, zero tree cutting/sawing) with
  Stage 1 tactile pickup and upright seating of the potted nursery sapling plug
  into the compliant soil planter box, followed by zero-reset Stage 2 controlled
  knee-flexion crouch, gentle bilateral soil-collar tamping, and upright recovery.

`PlaybackStateSnapshot` exposes live `assembly_scene`, `assembly_phase`,
`assembly_primary_metric`, `assembly_secondary_metric`,
`assembly_tether_tension_n`, `assembly_non_rubber_contacts`, and
`assembly_status` telemetry plus a live `Assembly XY Error & Tether` ImPlot
trace, synchronized across exact `t = 0` harness parity and `<= 1e-12`
`SimHistory` backward-scrub and resume parity (`SIMULATION ONLY / smoke_untrained`).

## Milestone 25 Presets: Zero-QP Recurrent GRU Playback (`25` Total Presets)

Three one-click Milestone 25 floating-base (`pelvis_weld_stand=False`) zero-QP
recurrent neural presets extend the studio workspace to `25` presets via
`tools/anthro/studio/neural_task_controller.py` (`NeuralTaskController`) and
the shared runtime observation builders in `rl/neural_obs.py`, preserving all
`22` M14-M23 presets, `OBS_DIM=1515`, `SIMULATION ONLY / smoke_untrained` status
clarity, and `smoke_untrained.json` index-0 policy discovery order:

- `unwelded_bipedal_step_neural` -> `physics_unwelded_bipedal_step_neural`:
  zero-QP promoted `256+256` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/trained_bipedal_step_gru_colab.json`) executing a
  full `7.2 s` floating-base 416-muscle bipedal gait cycle (`12/12` unseen
  `seed=9001` held-out pass).
- `unwelded_laundry_handling_neural` -> `physics_unwelded_laundry_handling_neural`:
  zero-QP promoted `224+224` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`,
  upgraded in M29 from M24's `192+192` `1/12` policy to `12/12` `100%` unseen
  `seed=9001` and `38/38` `100%` across 4 seeds) executing bare-hand 3-wing
  garment folding and `100%` basket deposit (`0.0 N` tether, `<= 1e-12`
  on-grid and mid-hold `SimHistory` scrub/resume parity).
- `unwelded_modular_assembly_neural` -> `physics_unwelded_modular_assembly_neural`:
  zero-QP promoted `192+192` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`,
  upgraded in M30 via bilateral-SVD closed-loop ES from M24's `4/12` to `9/12`
  `75.0%` unseen `seed=9001`, `3/3` canonical `3.95-4.69 mm` XY, `12/12` flat
  `0.99999`, `0.0 N` tether) executing Stage-1 printable-polymer wall panel
  carry and closed-loop XY dock seating (`assembly_include_pin_stage=False`,
  zero wood, `<= 1e-12` on-grid and mid-hold `SimHistory` scrub/resume parity).

`PlaybackStateSnapshot.controller_kind` (`"qp"` vs `"neural_gru"`) drives a live
`NEURAL GRU (zero-QP)` badge in `viewer_plugin.py`, and `NeuralTaskController`
captures/restores `(h_bal, h_man, obs_state, last_info)` alongside
`SafetyRigMonitor` history so all neural presets achieve `0.000e+00`
(`<= 1e-12`) on-grid and mid-hold `SimHistory` scrub/resume parity.

## Milestone 26 Preset: Zero-QP Lunar (0.165 g) Recurrent GRU Playback (`26` Total Presets)

One additional Milestone 26 floating-base (`pelvis_weld_stand=False`) zero-QP
planetary recurrent preset extends the studio workspace to `26` presets while
preserving all `25` M14-M25 presets, `OBS_DIM=1515`, `SIMULATION ONLY / smoke_untrained`
status clarity, and `smoke_untrained.json` index-0 policy discovery order:

- `unwelded_lunar_step_neural` -> `physics_unwelded_lunar_step_neural`:
  zero-QP promoted `256+256` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json`)
  executing a full `7.2 s` floating-base 416-muscle Moon (`0.165 g`) bipedal
  gait cycle (`3/3` canonical `9.71 deg` tilt, `10/12` strict upright unseen
  `seed=9001` held-out pass, `min_pz = 0.9192 m`, `max_tilt = 11.58 deg`,
  `fwd = +0.1204 m`, `0.000e+00` on-grid and mid-hold `SimHistory` scrub/resume
  parity).

## Milestone 27 Preset: Zero-QP Martian (0.378 g) Recurrent GRU Playback (`27` Total Presets)

One additional Milestone 27 floating-base (`pelvis_weld_stand=False`) zero-QP
planetary recurrent preset extends the studio workspace to `27` presets,
completing the Earth (`1.000 g`) / Mars (`0.378 g`) / Moon (`0.165 g`) zero-QP
neural bipedal walking triad while preserving all `26` M14-M26 presets,
`OBS_DIM=1515`, `SIMULATION ONLY / smoke_untrained` status clarity, and
`smoke_untrained.json` index-0 policy discovery order:

- `unwelded_martian_step_neural` -> `physics_unwelded_martian_step_neural`:
  zero-QP promoted `256+256` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json`)
  executing a full `7.2 s` floating-base 416-muscle Mars (`0.378 g`) bipedal
  gait cycle (`3/3` canonical `5.48 deg` tilt, `9/12` strict upright unseen
  `seed=9001` held-out pass, Studio `min_pz = 0.9328 m`, `max_tilt = 5.31 deg`,
  `fwd = +0.355 m`, `0.000e+00` on-grid and mid-hold `SimHistory` scrub/resume
  parity). `NeuralTaskController` also supports hierarchical 2-skill
  `humanoid-robotics/anthro-hierarchical-recurrent-policy/1` policies with
  `active_skill` / `handoff_step` telemetry and cross-handoff
  `capture_state`/`restore_state` parity.

## Milestone 28 Preset: Zero-QP Tennis Rally Recurrent GRU Playback (`28` Total Presets)

One additional Milestone 28 floating-base (`pelvis_weld_stand=False`) zero-QP
sports recurrent preset extends the studio workspace to `28` presets while
preserving all `27` M14-M27 presets, `OBS_DIM=1515`, `SIMULATION ONLY / smoke_untrained`
status clarity, and `smoke_untrained.json` index-0 policy discovery order:

- `unwelded_tennis_rally_neural` -> `physics_unwelded_tennis_rally_neural`:
  zero-QP promoted `192+192` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json`)
  executing floating-base 416-muscle forehand tennis return with anchored racket
  and court protection (`3/3` canonical, `9/12` unseen `seed=9001` held-out,
  Studio `3.50 s` rollout `net_cross_z = 1.629 m`, `landed = [1.658, -4.658]`,
  `0.0 N` tether, `0` scrapes, live `forehand_struck` telemetry, and
  `0.000e+00` pre-launch, launch-step, post-launch on-grid, and mid-hold
  `SimHistory` scrub/resume parity).

## Milestone 31 Preset: Zero-QP Pancake Cooking Recurrent GRU Playback (`29` Total Presets)

One additional Milestone 31 floating-base (`pelvis_weld_stand=False`) zero-QP
domestic recurrent preset extends the studio workspace to `29` presets while
preserving all `28` M14-M28 presets, `OBS_DIM=1515`, `SIMULATION ONLY / smoke_untrained`
status clarity, and `smoke_untrained.json` index-0 policy discovery order:

- `unwelded_pancake_cooking_neural` -> `physics_unwelded_pancake_cooking_neural`:
  zero-QP promoted `224+224` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json`,
  promoted in M31 via two-round ultra-gentle `504`-dim full-horizon ES with
  `3/3` canonical and `9/12` `75.0%` unseen `seed=9001` held-out, `11/12` plate
  landings, `12/12` `0.0 N` tether, `0` hot-zone hand contacts, `0` drops)
  executing floating-base `416`-muscle pancake cooking, beveled-spatula scoop,
  and 180-deg inverted plate landing (`11.50 s` rollout, live `NEURAL GRU (zero-QP)`
  and `inverted` domestic telemetry, `0.0 N` tether, and `<= 1e-12` on-grid and
  mid-hold `SimHistory` scrub/resume parity).

## Milestone 32 Preset: Zero-QP Hierarchical 2-Skill Fruit Juicing GRU Playback (`30` Total Presets)

One additional Milestone 32 floating-base (`pelvis_weld_stand=False`) zero-QP
domestic hierarchical 2-skill preset extends the studio workspace to `30`
presets while preserving all `29` M14-M31 presets, `OBS_DIM=1515`,
`SIMULATION ONLY / smoke_untrained` status clarity, and `smoke_untrained.json`
index-0 policy discovery order:

- `unwelded_fruit_juicing_neural` -> `physics_unwelded_fruit_juicing_neural`:
  zero-QP promoted 2-skill hierarchical `224+224` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json`,
  `handoff_step=1070`, promoted in M32 via strict `in_cup_end` Stage-1 ES +
  full-body Balance+Manip Stage-2 bilateral-SVD ES with `3/3` canonical and
  `9/12` `75.0%` unseen `seed=9001` held-out, `12/12` loaded & juiced `85.0 mL`,
  `12/12` `0.0 N` tether, `27/27` upright across 3 seeds) executing floating-base
  `416`-muscle Stage-1 5-finger citrus pinch-and-load followed by Stage-2
  overhead lever crush (`18.60 s` rollout, live `NEURAL HIER GRU (zero-QP)`
  header/telemetry badge, exact `stage1 -> stage2` skill transition at `k=1070`,
  `85.0 mL` juice yield, `0.0 N` tether, `0` finger pinches, and `0.000e+00 <= 1e-12`
  on-grid and mid-hold cross-handoff `SimHistory` scrub/resume parity).

## Milestone 33 Honest Fail-Closed Hold-Back (`30` Total Presets Preserved)

Milestone 33 delivered opt-in `sapling_planting` teacher, clean-seating distiller,
and force-margin ES infrastructure (`tools/anthro/sapling_planting_qp.py`,
`rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`) and verified that
no zero-QP recurrent `sapling_planting` candidate cleared the unmodified promotion
gate (`3/3` canonical + `>= 9/12` `seed=9001` + `<= 85.0 N` rootball force +
`< 1e-5` parity) across 2-finger pinch, 4/5-finger power grasp, and bimanual
vertical-palm grasp studies. Per the repository's fail-closed promotion policy,
**no unpromoted Preset #31 was added**: MuJoCo Studio remains cleanly at **`30`
one-click presets** (`8` neural task modes + `22` QP/kinematic presets), keeping
`unwelded_sapling_planting` on its verified floating-base QP reference and
preserving `OBS_DIM=1515`, `SIMULATION ONLY / smoke_untrained` status clarity,
and `smoke_untrained.json` index-0 discovery order.

## Milestone 34 Ergonomic Layout Study & Honest Hold-Back (`30` Total Presets Preserved)

Milestone 34 added opt-in `sapling_planting` scene layouts (`16` declared
layouts with bit-exact `v1` default), pot-geom crush accounting, and the
pre-registered local float64 CPU QP-teacher sweep (`tools/anthro/sapling_layout_sweep.py`,
`0.00` Colab CU). Because no layout cleared the pre-registered `>= 42/48`
teacher robustness gate (`v1` led at `21/48`, `ergo_t0_cylinder_funnel` at
`19/48`), no training or promotion was performed and **no Preset #31 was added**:
MuJoCo Studio remained at **`30` one-click presets** (`8` neural task modes +
`22` QP/kinematic presets) with `unwelded_sapling_planting` on its verified `v1`
floating-base QP reference.

## Milestone 35 Preset #31: Zero-QP Hierarchical 2-Skill Sapling Planting GRU (`31` Total Presets, `9/9` Neural Task Modes)

One additional Milestone 35 floating-base (`pelvis_weld_stand=False`) zero-QP
stewardship hierarchical 2-skill preset extends the studio workspace to **`31`
one-click presets** (`9/9` promoted neural task modes + `22` QP/kinematic
presets) while preserving all `30` M14-M32 presets (including
`unwelded_sapling_planting` on its bit-exact `v1` QP reference), `OBS_DIM=1515`,
`SIMULATION ONLY / smoke_untrained` status clarity, and `smoke_untrained.json`
index-0 policy discovery order:

- `unwelded_sapling_planting_neural` -> `physics_unwelded_sapling_planting_neural`:
  zero-QP promoted 2-skill hierarchical `224+224` Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json`,
  `handoff_step=1070`, `sapling_scene_layout="ergo_t0_pinch24_well"`, promoted in
  M35 with `3/3` canonical, `10/12` `83.3%` unseen `seed=9001`, `9/12` `75.0%`
  secondary `seed=7777`, and `2.51e-6` cross-handoff stdlib parity) executing
  floating-base `416`-muscle Stage-1 PETG pinch-neck pickup and tapered-well
  seating followed by Stage-2 knee-flex bilateral soil tamping and upright
  recovery (`16.50 s` rollout, live `NEURAL HIER GRU (zero-QP)` badge,
  `Sapling Layout: ergo_t0_pinch24_well`, exact `stage1 -> stage2` skill
  transition at `k=1070`, automatic `scene_changed` reload when switching from
  `v1` QP, and `<= 1e-12` cross-handoff `SimHistory` scrub/resume parity).

## Milestone 36 Preset #32: Off-World Mars `0.378 g` Zero-QP Modular Assembly GRU (`32` Total Presets, `10` Neural Task Modes)

One additional Milestone 36 floating-base (`pelvis_weld_stand=False`) off-world
zero-QP manipulation preset extends the studio workspace to **`32` one-click
presets** (`10` promoted neural task modes across Earth/Mars/Moon + `22`
QP/kinematic presets) while preserving all `31` M14-M35 presets, `OBS_DIM=1515`,
`SIMULATION ONLY / smoke_untrained` status clarity, and `smoke_untrained.json`
index-0 policy discovery order:

- `unwelded_modular_assembly_mars_neural` ->
  `physics_unwelded_modular_assembly_mars_neural`: zero-QP promoted `192+192`
  Residual-Skip `DecoupledAnthroGRU`
  (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json`,
  `gravity_g=0.378`, `physical_covering="printed_polymer"`,
  `assembly_include_pin_stage=False`, promoted in M36 with `3/3` canonical,
  `11/12` `91.7%` unseen `seed=9001`, `11/12` `91.7%` anti-lucky-seed
  `seed=7777`, and `9.54e-6` 16-step stdlib parity) executing floating-base
  `416`-muscle Stage-1 Martian bimanual polymer panel docking (`17.53 s`
  rollout, live `NEURAL GRU (zero-QP)` badge, automatic Earth `<->` Mars
  `gravity_g`/`physical_covering` reload in `on_set_play_mode`, and `<= 1e-12`
  `SimHistory` scrub/resume parity).

## Milestone 37 Preset #33: Zero-QP Soccer Goalie Neural MLP (`33` Total Presets, `11/11` Neural Task Modes)

One additional Milestone 37 floating-base (`pelvis_weld_stand=False`) zero-QP
sports preset extends the studio workspace to **`33` one-click presets** (`11/11`
promoted zero-QP policies across Earth, Mars, and Moon live in Studio + `22`
QP/kinematic presets) while preserving all `32` M14-M36 presets, `OBS_DIM=1515`,
`SIMULATION ONLY / smoke_untrained` status clarity, and `smoke_untrained.json`
index-0 policy discovery order:

- `unwelded_soccer_goalie_neural` -> `physics_unwelded_soccer_goalie_neural`:
  zero-QP promoted M21 `128x128` tanh MLP
  (`robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`,
  `SoccerGoalieObsBuilder` in `rl/neural_obs.py`, verified in M37 at `11/12`
  `91.7%` unseen `seed=9001` and `9/12` `75.0%` unseen `seed=7777`, `0.0 N`
  tether and `0` non-rubber floor contacts across all `24` shots) executing
  floating-base `416`-muscle goalkeeper lateral shuffle and bimanual parry/block
  in front of the `2.4 m x 1.8 m` goal frame (`3.20 s` rollout, live
  `NEURAL MLP (zero-QP)` badge, `saved_contact` telemetry, `0.0 N` tether, and
  `0.000e+00 <= 1e-12` pre-launch/launch/post-launch/mid-hold `SimHistory`
  scrub/resume parity).
