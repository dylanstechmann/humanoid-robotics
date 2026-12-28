# Anthro-01 Compact Showcase Motion Clips (`motion-clips.json`)

> **Scope & Safety Notice:** This repository is a personal hobby and learning
> project developed with AI assistance. All clips in this directory are strictly
> **simulation-only** (`simulation_only: true`,
> `physical_operation_authorized: false`, `manufacturing_release: false`,
> `protective_functions_qualified: false`) with all physical hardware build
> gates (`BG-001..015`) remaining `UNRESOLVED`. Zero wood, zero tree cutting,
> zero lumber (`wood_used: false`), and biological skin remains deferred
> (`bioprinted_skin_used: false`).

## Overview

[`motion-clips.json`](motion-clips.json) packages seventeen verified floating-base
(`pelvis_weld_stand=False`, 416-muscle) Milestone 21-36 rollouts (`11` promoted
zero-QP neural policies -- `10` promoted recurrent GRUs across Earth/Mars/Moon
plus the M21 `soccer_goalie` MLP -- + `6` deterministic QP reference scenes,
adding the first off-world manipulation clip `modular_plastic_assembly_mars_gru`
on Mars `0.378 g` `printed_polymer`) into a single pure-ASCII JSON bundle
strictly under the **`<= 250 KiB` (`256,000` bytes)** budget (`242,135` bytes /
`236.46 KiB`, `13,865` bytes headroom, `34` frames/clip) for offline playback
and `living-settlement-sim` Integration Pulse previews:

| Clip ID | Milestone | Controller | Venue Tag | Props Tracked (7D Pose) |
| :--- | :--- | :--- | :--- | :--- |
| `bipedal_step_gru` | M25 | Promoted Recurrent GRU (`trained_bipedal_step_gru_colab.json`) | `flat_walkway` | none (floating-base `7.2 s` Earth `1.000 g` gait) |
| `bipedal_step_mars_gru` | M27 | Promoted Recurrent GRU (`trained_bipedal_step_mars_gru_colab.json`) | `martian_regolith_walkway` | none (floating-base `7.2 s` Mars `0.378 g` gait) |
| `bipedal_step_moon_gru` | M26 | Promoted Recurrent GRU (`trained_bipedal_step_moon_gru_colab.json`) | `lunar_regolith_walkway` | none (floating-base `7.2 s` Moon `0.165 g` gait) |
| `soccer_goalie_save` | M21 | Promoted Neural MLP (`trained_soccer_goalie_colab.json`) | `recreation_pitch` | `soccer_ball` |
| `tennis_rally_return` | M21 | QP Reference | `recreation_court` | `safety_tennis_racket`, `tennis_ball` |
| `tennis_rally_gru` | M28 | Promoted Recurrent GRU (`trained_tennis_rally_gru_colab.json`) | `recreation_court` | `safety_tennis_racket`, `tennis_ball` |
| `fruit_juicing_press` | M22 | QP Reference | `habitat_kitchen` | `citrus_fruit`, `juicer_lever`, `juicer_plunger_body` |
| `fruit_juicing_gru` | M32 | Promoted Hierarchical 2-Skill GRU (`trained_fruit_juicing_gru_colab.json`, `224+224` x2, `9/12` `75%` `seed=9001`, `18.6 s`) | `habitat_kitchen` | `citrus_fruit`, `juicer_lever`, `juicer_plunger_body` |
| `pancake_cooking_flip` | M22 | QP Reference | `habitat_kitchen` | `pancake_disc`, `batter_ladle`, `kitchen_spatula` |
| `pancake_cooking_gru` | M31 | Promoted ES-Tuned Recurrent GRU (`trained_pancake_cooking_gru_colab.json`, `224+224`, `9/12` `75%` `seed=9001`) | `habitat_kitchen` | `pancake_disc`, `batter_ladle`, `kitchen_spatula` |
| `laundry_handling_fold` | M22 | QP Reference (`6x6 <flexcomp>` cloth) | `habitat_utility` | `board_left_wing`, `board_front_right_wing`, 4 corners of `6x6` `<flexcomp>` cloth |
| `laundry_handling_gru` | M29 | Upgraded Promoted Recurrent GRU (`trained_laundry_handling_gru_colab.json`, `224+224`, `38/38` `100%`) | `habitat_utility` | `board_left_wing`, `board_front_right_wing`, `garment_center` |
| `modular_plastic_assembly` | M23 | QP Reference (Pin + Panel) | `habitat_fab_bay` | `polymer_wall_panel`, `metal_alignment_pin` |
| `modular_plastic_assembly_gru` | M30 | Upgraded ES-Tuned Recurrent GRU (`trained_modular_plastic_assembly_gru_colab.json`, `192+192`, `9/12` `75%` `seed=9001`) | `habitat_fab_bay` | `polymer_wall_panel` |
| `modular_plastic_assembly_mars_gru` | M36 | Promoted Mars `0.378 g` Recurrent GRU (`trained_modular_plastic_assembly_mars_gru_colab.json`, `192+192`, `printed_polymer`, `11/12` `seed=9001` + `11/12` `seed=7777`, `17.53 s`) | `martian_fab_bay` | `polymer_wall_panel` |
| `sapling_planting_tamp` | M23 | QP Reference (`v1` layout) | `habitat_greenhouse` | `potted_sapling` |
| `sapling_planting_gru` | M35 | Promoted Hierarchical 2-Skill GRU (`trained_sapling_planting_gru_colab.json`, `224+224` x2, `ergo_t0_pinch24_well`, `10/12` `seed=9001` + `9/12` `seed=7777`, `16.5 s`) | `habitat_greenhouse` | `potted_sapling` |

## Encoding & Reconstruction Accuracy

- Schema: `humanoid-robotics/anthro-showcase-clips/1`
- Humanoid pose stream: `qpos_i16_b64` packs `num_frames x 129` canonical
  Anthro-01 `qpos` values as little-endian signed `int16` scaled by
  `qpos_scale`, preserving **`<= 2e-4` rad/m** max quantization error (measured
  `<= 3.469e-5` rad/m across all 17 clips).
- Prop pose stream: `prop_pos_i16_b64` (`[x, y, z]`) and `prop_quat_i16_b64`
  (`[qw, qx, qy, qz]` unit quaternions scaled by `1 / 32760`) decode with zero
  third-party dependencies via `tools.anthro.export_showcase_clips.decode_clip_frames_stdlib`.

## Regeneration & Pure-Stdlib Validation

```bash
# Pure-stdlib validation (zero MuJoCo/NumPy dependencies)
python3 tools/anthro/export_showcase_clips.py validate

# Deterministic MuJoCo 4.1.0 re-export (auto-uses promoted neural policies when present)
uv run --no-project --with mujoco==4.1.0 --with gymnasium --with numpy \
  python3 tools/anthro/export_showcase_clips.py export
```

## Credits & Provenance

Anthro-01 musculoskeletal geometry builds on `MyoHub/myo_sim` (`0.2.5`,
Apache-2.0) simulated on MuJoCo `4.1.0` (Apache-2.0).
