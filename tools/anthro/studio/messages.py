"""Shared MuJoCo Studio messages for Anthro-01 simulation and viewer plugins."""

from __future__ import annotations

import dataclasses

from mujoco.studio import messages

DEFAULT_POLICY_REL = "robots/anthro-01/policies/smoke_untrained.json"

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
    "legacy_printed_shell",
    "printed_polymer",
    "printed_metal",
    "bioprinted_skin",
)

HAIR_PIGMENTS: tuple[str, ...] = (
    "obsidian_black",
    "chestnut_brown",
    "auburn_copper",
    "golden_blonde",
    "silver_platinum",
)

IRIS_PIGMENTS: tuple[str, ...] = (
    "cyan_sensor",
    "amber_hazel",
    "emerald_green",
    "sapphire_blue",
    "warm_brown",
)

PLAY_MODES: tuple[str, ...] = (
    "kinematic_play",
    "kinematic_scrub",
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
    "physics_unwelded_soccer_goalie_neural",
    "physics_unwelded_tennis_rally_qp",
    "physics_unwelded_tennis_rally_neural",
    "physics_unwelded_fruit_juicing_qp",
    "physics_unwelded_fruit_juicing_neural",
    "physics_unwelded_pancake_cooking_qp",
    "physics_unwelded_pancake_cooking_neural",
    "physics_unwelded_laundry_handling_qp",
    "physics_unwelded_laundry_handling_neural",
    "physics_unwelded_modular_assembly_qp",
    "physics_unwelded_modular_assembly_neural",
    "physics_unwelded_modular_assembly_mars_neural",
    "physics_unwelded_sapling_planting_qp",
    "physics_unwelded_sapling_planting_neural",
)

KINEMATIC_MODES: tuple[str, ...] = (
    "kinematic_play",
    "kinematic_scrub",
)

POLICY_MODES: tuple[str, ...] = (
    "physics_smoke_untrained",
    "physics_policy",
)

UNWELDED_PICK_PLACE_MODES: tuple[str, ...] = (
    "physics_unwelded_pick_place_qp",
    "physics_unwelded_vial_to_tote_qp",
)

PICK_PLACE_MODES: tuple[str, ...] = (
    "physics_pick_place_qp",
    "physics_vial_to_tote_qp",
    "physics_unwelded_pick_place_qp",
    "physics_unwelded_vial_to_tote_qp",
)

BIMANUAL_MODES: tuple[str, ...] = (
    "physics_bimanual_tote_qp",
    "physics_tactile_bimanual_tote_qp",
    "physics_unwelded_bimanual_tote_qp",
)

BIPEDAL_STEP_MODES: tuple[str, ...] = (
    "physics_unwelded_bipedal_step_qp",
    "physics_unwelded_bipedal_step_neural",
    "physics_unwelded_yaw_turn_qp",
    "physics_unwelded_lunar_step_qp",
    "physics_unwelded_lunar_step_neural",
    "physics_unwelded_martian_step_neural",
)

YAW_WIDTH_TRACE_MODES: tuple[str, ...] = (
    "physics_unwelded_yaw_turn_qp",
    "physics_unwelded_loco_manip_qp",
    "physics_unwelded_lunar_step_qp",
    "physics_unwelded_lunar_step_neural",
    "physics_unwelded_martian_step_neural",
)

SPORTS_MODES: tuple[str, ...] = (
    "physics_unwelded_soccer_goalie_qp",
    "physics_unwelded_soccer_goalie_neural",
    "physics_unwelded_tennis_rally_qp",
    "physics_unwelded_tennis_rally_neural",
)

NEURAL_TASK_MODES: tuple[str, ...] = (
    "physics_unwelded_bipedal_step_neural",
    "physics_unwelded_lunar_step_neural",
    "physics_unwelded_martian_step_neural",
    "physics_unwelded_soccer_goalie_neural",
    "physics_unwelded_tennis_rally_neural",
    "physics_unwelded_fruit_juicing_neural",
    "physics_unwelded_pancake_cooking_neural",
    "physics_unwelded_laundry_handling_neural",
    "physics_unwelded_modular_assembly_neural",
    "physics_unwelded_modular_assembly_mars_neural",
    "physics_unwelded_sapling_planting_neural",
)

DOMESTIC_MODES: tuple[str, ...] = (
    "physics_unwelded_fruit_juicing_qp",
    "physics_unwelded_fruit_juicing_neural",
    "physics_unwelded_pancake_cooking_qp",
    "physics_unwelded_pancake_cooking_neural",
    "physics_unwelded_laundry_handling_qp",
    "physics_unwelded_laundry_handling_neural",
)

ASSEMBLY_MODES: tuple[str, ...] = (
    "physics_unwelded_modular_assembly_qp",
    "physics_unwelded_modular_assembly_neural",
    "physics_unwelded_modular_assembly_mars_neural",
    "physics_unwelded_sapling_planting_qp",
    "physics_unwelded_sapling_planting_neural",
)

BALANCE_MODES: tuple[str, ...] = (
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
    "physics_unwelded_soccer_goalie_neural",
    "physics_unwelded_tennis_rally_qp",
    "physics_unwelded_tennis_rally_neural",
    "physics_unwelded_fruit_juicing_qp",
    "physics_unwelded_fruit_juicing_neural",
    "physics_unwelded_pancake_cooking_qp",
    "physics_unwelded_pancake_cooking_neural",
    "physics_unwelded_laundry_handling_qp",
    "physics_unwelded_laundry_handling_neural",
    "physics_unwelded_modular_assembly_qp",
    "physics_unwelded_modular_assembly_neural",
    "physics_unwelded_modular_assembly_mars_neural",
    "physics_unwelded_sapling_planting_qp",
    "physics_unwelded_sapling_planting_neural",
)

PHYSICS_MODES: tuple[str, ...] = (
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
    "physics_unwelded_soccer_goalie_neural",
    "physics_unwelded_tennis_rally_qp",
    "physics_unwelded_tennis_rally_neural",
    "physics_unwelded_fruit_juicing_qp",
    "physics_unwelded_fruit_juicing_neural",
    "physics_unwelded_pancake_cooking_qp",
    "physics_unwelded_pancake_cooking_neural",
    "physics_unwelded_laundry_handling_qp",
    "physics_unwelded_laundry_handling_neural",
    "physics_unwelded_modular_assembly_qp",
    "physics_unwelded_modular_assembly_neural",
    "physics_unwelded_modular_assembly_mars_neural",
    "physics_unwelded_sapling_planting_qp",
    "physics_unwelded_sapling_planting_neural",
)


def is_kinematic_mode(mode: str) -> bool:
    return mode in KINEMATIC_MODES


def is_policy_mode(mode: str) -> bool:
    return mode in POLICY_MODES


def is_workbench_qp_mode(mode: str) -> bool:
    return mode == "physics_workbench_qp"


def is_unwelded_pick_place_mode(mode: str) -> bool:
    return mode in UNWELDED_PICK_PLACE_MODES


def is_pick_place_mode(mode: str) -> bool:
    return mode in PICK_PLACE_MODES


def is_unwelded_bimanual_mode(mode: str) -> bool:
    return mode == "physics_unwelded_bimanual_tote_qp"


def is_bimanual_mode(mode: str) -> bool:
    return mode in BIMANUAL_MODES


def is_chained_mode(mode: str) -> bool:
    return mode == "physics_unwelded_chained_workflow_qp"


def is_bipedal_step_mode(mode: str) -> bool:
    return mode in BIPEDAL_STEP_MODES


def is_loco_manip_mode(mode: str) -> bool:
    return mode == "physics_unwelded_loco_manip_qp"


def is_yaw_width_trace_mode(mode: str) -> bool:
    return mode in YAW_WIDTH_TRACE_MODES


def is_sports_mode(mode: str) -> bool:
    return mode in SPORTS_MODES


def is_neural_task_mode(mode: str) -> bool:
    return mode in NEURAL_TASK_MODES


def is_domestic_mode(mode: str) -> bool:
    return mode in DOMESTIC_MODES


def is_assembly_mode(mode: str) -> bool:
    return mode in ASSEMBLY_MODES


def is_balance_mode(mode: str) -> bool:
    return mode in BALANCE_MODES


def is_physics_mode(mode: str) -> bool:
    return mode in PHYSICS_MODES

WORKBENCH_PRESETS: tuple[str, ...] = (
    "kinematic_stand",
    "workbench_reach_qp",
    "pick_place_tabletop",
    "pick_place_vial_to_tote",
    "bimanual_tote_lift",
    "unwelded_stand_balance",
    "tactile_bimanual_tote",
    "unwelded_pick_place",
    "unwelded_vial_to_tote",
    "unwelded_bimanual_tote",
    "unwelded_chained_workflow",
    "unwelded_bipedal_step",
    "unwelded_bipedal_step_neural",
    "unwelded_yaw_turn",
    "unwelded_walk_and_pick",
    "unwelded_lunar_step",
    "unwelded_lunar_step_neural",
    "unwelded_martian_step_neural",
    "unwelded_soccer_goalie",
    "unwelded_soccer_goalie_neural",
    "unwelded_tennis_rally",
    "unwelded_tennis_rally_neural",
    "unwelded_fruit_juicing",
    "unwelded_fruit_juicing_neural",
    "unwelded_pancake_cooking",
    "unwelded_pancake_cooking_neural",
    "unwelded_laundry_handling",
    "unwelded_laundry_handling_neural",
    "unwelded_modular_assembly",
    "unwelded_modular_assembly_neural",
    "unwelded_modular_assembly_mars_neural",
    "unwelded_sapling_planting",
    "unwelded_sapling_planting_neural",
)

WORKBENCH_PRESET_SPECS: dict[str, dict[str, object]] = {
    "kinematic_stand": {
        "label": "Kinematic Stand",
        "include_workbench": False,
        "include_tote": True,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "play_mode": "kinematic_play",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "workbench_reach_qp": {
        "label": "Workbench Reach QP",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "pelvis_weld_stand": True,
        "dynamic_props": True,
        "play_mode": "physics_workbench_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "pick_place_tabletop": {
        "label": "Tabletop Pick & Place",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "pelvis_weld_stand": True,
        "dynamic_props": True,
        "play_mode": "physics_pick_place_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "pick_place_vial_to_tote": {
        "label": "Vial-Into-Tote QP",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "pelvis_weld_stand": True,
        "dynamic_props": True,
        "play_mode": "physics_vial_to_tote_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "bimanual_tote_lift": {
        "label": "Bimanual Tote Lift",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": False,
        "pelvis_weld_stand": True,
        "dynamic_props": True,
        "play_mode": "physics_bimanual_tote_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_stand_balance": {
        "label": "Unwelded Stand Balance",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "play_mode": "physics_stand_balance_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "tactile_bimanual_tote": {
        "label": "Tactile Bimanual Tote",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": False,
        "pelvis_weld_stand": True,
        "dynamic_props": True,
        "play_mode": "physics_tactile_bimanual_tote_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_pick_place": {
        "label": "Unwelded Pick & Place",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "play_mode": "physics_unwelded_pick_place_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_vial_to_tote": {
        "label": "Unwelded Vial-to-Tote",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "play_mode": "physics_unwelded_vial_to_tote_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_bimanual_tote": {
        "label": "Unwelded Bimanual Tote",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "play_mode": "physics_unwelded_bimanual_tote_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_chained_workflow": {
        "label": "Unwelded Chained Workflow",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "tote_pos": (-0.025, -0.480, 0.800),
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "play_mode": "physics_unwelded_chained_workflow_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_bipedal_step": {
        "label": "Unwelded Bipedal Stepping",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "play_mode": "physics_unwelded_bipedal_step_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_bipedal_step_neural": {
        "label": "Unwelded Bipedal Step 7.2s (Neural GRU)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "gravity_g": 1.0,
        "physical_covering": "none",
        "play_mode": "physics_unwelded_bipedal_step_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json"
        ),
    },
    "unwelded_yaw_turn": {
        "label": "Unwelded Yaw Turn (-25 deg)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "gravity_g": 1.0,
        "play_mode": "physics_unwelded_yaw_turn_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_walk_and_pick": {
        "label": "Unwelded Walk & Pick",
        "include_workbench": True,
        "include_tote": True,
        "include_prop": True,
        "workbench_pos": (-0.025, -0.925, 0.0),
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "gravity_g": 1.0,
        "play_mode": "physics_unwelded_loco_manip_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_lunar_step": {
        "label": "Unwelded Lunar Step (0.165 g)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "covering": "printed_polymer",
        "physical_covering": "elastomer_rubber",
        "gravity_g": 0.165,
        "play_mode": "physics_unwelded_lunar_step_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_lunar_step_neural": {
        "label": "Lunar Step 7.2s (0.165 g Neural GRU)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "gravity_g": 0.165,
        "physical_covering": "none",
        "play_mode": "physics_unwelded_lunar_step_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json"
        ),
    },
    "unwelded_martian_step_neural": {
        "label": "Martian Step 7.2s (0.378 g Neural GRU)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "gravity_g": 0.378,
        "physical_covering": "none",
        "play_mode": "physics_unwelded_martian_step_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json"
        ),
    },
    "unwelded_soccer_goalie": {
        "label": "Unwelded Soccer Goalie",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "sports_scene": "soccer_goalie",
        "play_mode": "physics_unwelded_soccer_goalie_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_soccer_goalie_neural": {
        "label": "Unwelded Soccer Goalie (Neural MLP)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "sports_scene": "soccer_goalie",
        "play_mode": "physics_unwelded_soccer_goalie_neural",
        "policy_relpath": (
            "robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json"
        ),
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_tennis_rally": {
        "label": "Unwelded Tennis Rally",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "sports_scene": "tennis_rally",
        "play_mode": "physics_unwelded_tennis_rally_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_tennis_rally_neural": {
        "label": "Unwelded Tennis Rally (Neural GRU)",
        "include_workbench": False,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": False,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "sports_scene": "tennis_rally",
        "play_mode": "physics_unwelded_tennis_rally_neural",
        "policy_relpath": "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_fruit_juicing": {
        "label": "Unwelded Fruit Juicing",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "domestic_scene": "fruit_juicing",
        "play_mode": "physics_unwelded_fruit_juicing_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_fruit_juicing_neural": {
        "label": "Unwelded Fruit Juicing (Neural Hier GRU)",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "domestic_scene": "fruit_juicing",
        "play_mode": "physics_unwelded_fruit_juicing_neural",
        "policy_relpath": (
            "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json"
        ),
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_pancake_cooking": {
        "label": "Unwelded Pancake Cooking",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "domestic_scene": "pancake_cooking",
        "play_mode": "physics_unwelded_pancake_cooking_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_pancake_cooking_neural": {
        "label": "Unwelded Pancake Cooking (Neural GRU)",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "domestic_scene": "pancake_cooking",
        "play_mode": "physics_unwelded_pancake_cooking_neural",
        "policy_relpath": (
            "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json"
        ),
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_laundry_handling": {
        "label": "Unwelded Laundry Handling",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "domestic_scene": "laundry_handling",
        "play_mode": "physics_unwelded_laundry_handling_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_laundry_handling_neural": {
        "label": "Unwelded Laundry Handling (Neural GRU)",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "domestic_scene": "laundry_handling",
        "play_mode": "physics_unwelded_laundry_handling_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json"
        ),
    },
    "unwelded_modular_assembly": {
        "label": "Unwelded Modular Assembly",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "assembly_scene": "modular_plastic_assembly",
        "assembly_include_pin_stage": True,
        "play_mode": "physics_unwelded_modular_assembly_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_modular_assembly_neural": {
        "label": "Unwelded Modular Assembly (Neural GRU)",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "assembly_scene": "modular_plastic_assembly",
        "assembly_include_pin_stage": False,
        "play_mode": "physics_unwelded_modular_assembly_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json"
        ),
    },
    "unwelded_modular_assembly_mars_neural": {
        "label": "Modular Assembly Mars 0.378 g (Neural GRU)",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "printed_polymer",
        "gravity_g": 0.378,
        "assembly_scene": "modular_plastic_assembly",
        "assembly_include_pin_stage": False,
        "play_mode": "physics_unwelded_modular_assembly_mars_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json"
        ),
    },
    "unwelded_sapling_planting": {
        "label": "Unwelded Sapling Planting",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "assembly_scene": "sapling_planting",
        "sapling_scene_layout": "v1",
        "play_mode": "physics_unwelded_sapling_planting_qp",
        "clip": "stand_neutral",
        "hand_posture": "open",
    },
    "unwelded_sapling_planting_neural": {
        "label": "Unwelded Sapling Planting (Neural GRU)",
        "include_workbench": True,
        "include_tote": False,
        "include_prop": False,
        "pelvis_weld_stand": False,
        "dynamic_props": True,
        "physical_covering": "elastomer_rubber",
        "gravity_g": 1.0,
        "assembly_scene": "sapling_planting",
        "sapling_scene_layout": "ergo_t0_pinch24_well",
        "play_mode": "physics_unwelded_sapling_planting_neural",
        "clip": "stand_neutral",
        "hand_posture": "open",
        "policy_relpath": (
            "robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json"
        ),
    },
}

MUSCLE_GROUPS: tuple[str, ...] = (
    "All",
    "Hand",
    "Arm",
    "Trunk",
    "Leg",
)

_HAND_MUSCLE_BASES: frozenset[str] = frozenset((
    "ECRL",
    "ECRB",
    "ECU",
    "FCR",
    "FCU",
    "PL",
    "FDS5",
    "FDS4",
    "FDS3",
    "FDS2",
    "FDP5",
    "FDP4",
    "FDP3",
    "FDP2",
    "EDC5",
    "EDC4",
    "EDC3",
    "EDC2",
    "EDM",
    "EIP",
    "EPL",
    "EPB",
    "FPL",
    "APL",
    "OP",
    "RI2",
    "LU_RB2",
    "UI_UB2",
    "RI3",
    "LU_RB3",
    "UI_UB3",
    "RI4",
    "LU_RB4",
    "UI_UB4",
    "RI5",
    "LU_RB5",
    "UI_UB5",
))

_ARM_MUSCLE_BASES: frozenset[str] = frozenset((
    "DELT1",
    "DELT2",
    "DELT3",
    "SUPSP",
    "INFSP",
    "SUBSC",
    "TMIN",
    "TMAJ",
    "PECM1",
    "PECM2",
    "PECM3",
    "LAT1",
    "LAT2",
    "LAT3",
    "CORB",
    "TRIlong",
    "TRIlat",
    "TRImed",
    "ANC",
    "SUP",
    "BIClong",
    "BICshort",
    "BRA",
    "BRD",
    "PT",
    "PQ",
))

_LEG_MUSCLE_BASES: frozenset[str] = frozenset((
    "addbrev",
    "addlong",
    "addmagDist",
    "addmagIsch",
    "addmagMid",
    "addmagProx",
    "bflh",
    "bfsh",
    "edl",
    "ehl",
    "fdl",
    "fhl",
    "gaslat",
    "gasmed",
    "glmax1",
    "glmax2",
    "glmax3",
    "glmed1",
    "glmed2",
    "glmed3",
    "glmin1",
    "glmin2",
    "glmin3",
    "grac",
    "iliacus",
    "perbrev",
    "perlong",
    "piri",
    "psoas",
    "recfem",
    "sart",
    "semimem",
    "semiten",
    "soleus",
    "tfl",
    "tibant",
    "tibpost",
    "vasint",
    "vaslat",
    "vasmed",
))

_TRUNK_MUSCLE_PREFIXES: tuple[str, ...] = (
    "Ps_",
    "rect_abd",
    "IL_",
    "LTpT_",
    "LTpL_",
    "QL_",
    "MF_",
    "EO",
    "IO",
)


def classify_muscle_group(actuator_name: str) -> str:
    """Map an Anthro-01 actuator name into ``Hand``, ``Arm``, ``Trunk``, or ``Leg``."""
    base = actuator_name
    if base.endswith("_l") or base.endswith("_r"):
        base = base[:-2]
    if base in _HAND_MUSCLE_BASES:
        return "Hand"
    if base in _ARM_MUSCLE_BASES:
        return "Arm"
    if base in _LEG_MUSCLE_BASES:
        return "Leg"
    if actuator_name.startswith(_TRUNK_MUSCLE_PREFIXES):
        return "Trunk"
    return "Other"


@dataclasses.dataclass(frozen=True)
class PlaybackStateSnapshot(messages.Snapshot):
    """Sim -> UI latest-wins snapshot of Anthro-01 playback, scene, and telemetry."""

    clip: str = "stand_neutral"
    phase: float = 0.0
    hand_posture: str = "open"
    covering: str = "none"
    include_tote: bool = True
    include_workbench: bool = False
    include_prop: bool = False
    pelvis_weld_stand: bool = False
    dynamic_props: bool = False
    hair_pigment: str = "obsidian_black"
    iris_pigment: str = "cyan_sensor"
    gravity_g: float | None = None
    physical_covering: str | None = None
    play_mode: str = "kinematic_play"
    selected_policy: str = DEFAULT_POLICY_REL
    policy_quality: str = "smoke_untrained"
    available_policies: tuple[str, ...] = (DEFAULT_POLICY_REL,)
    com_z: float = 0.0
    r_foot_force_n: float = 0.0
    l_foot_force_n: float = 0.0
    peak_act: float = 0.0
    sim_time: float = 0.0
    qp_wrist_error_mm: float = 0.0
    muscle_preview_rows: tuple[tuple[str, float, float], ...] = ()
    pick_place_phase: str = ""
    pick_place_grasp_retained: bool = False
    active_preset: str = ""
    pick_place_wrist_local_slip_mm: float | None = None
    pick_place_peak_wrist_local_slip_mm: float | None = None
    pick_place_thumb_force_n: float | None = None
    pick_place_index_force_n: float | None = None
    pick_place_max_shear_ratio: float | None = None
    pick_place_reactive_squeeze_boost_n: float | None = None
    pick_place_reactive_active: bool = False
    bimanual_phase: str = ""
    bimanual_grasp_retained: bool = False
    bimanual_right_force_n: float | None = None
    bimanual_left_force_n: float | None = None
    bimanual_tote_lift_mm: float | None = None
    bimanual_tote_shift_mm: float | None = None
    pelvis_tilt_deg: float = 0.0
    balance_upright: bool = True
    balance_bilateral_support: bool = False
    bimanual_tactile_xc_mm: float | None = None
    bimanual_tactile_yc_mm: float | None = None
    bimanual_tactile_dw_r_mm: float | None = None
    bimanual_tactile_dw_l_mm: float | None = None
    bimanual_tactile_dz_sag_mm: float | None = None
    bimanual_tactile_dz_diff_mm: float | None = None
    bimanual_right_tip_load_n: float | None = None
    bimanual_left_tip_load_n: float | None = None
    bimanual_both_seated: bool = False
    chained_stage: int = 0
    chained_phase: str = ""
    chained_vial_inside_cavity: bool = False
    chained_vial_upright_cos: float | None = None
    chained_tote_upright_cos: float | None = None
    chained_tote_airborne: bool = False
    chained_tote_lift_mm: float | None = None
    chained_tote_shift_mm: float | None = None
    chained_grasp_retained: bool = False
    chained_thumb_force_n: float | None = None
    chained_index_force_n: float | None = None
    chained_right_hand_force_n: float | None = None
    chained_left_hand_force_n: float | None = None
    chained_right_tip_load_n: float | None = None
    chained_left_tip_load_n: float | None = None
    step_phase: str = ""
    step_index: int = 0
    step_completed_steps: int = 0
    step_support_leg: str = ""
    step_swing_leg: str = ""
    step_r_foot_clearance_mm: float | None = None
    step_l_foot_clearance_mm: float | None = None
    step_swing_foot_clearance_mm: float | None = None
    step_forward_progress_m: float | None = None
    step_com_forward_progress_m: float | None = None
    gravity_g: float = 1.0
    physical_covering: str = "none"
    pelvis_yaw_deg: float = 0.0
    stance_width_mm: float | None = None
    loco_manip_stage: int = 0
    loco_manip_phase: str = ""
    loco_manip_grasp_retained: bool = False
    loco_manip_goal_xy_err_mm: float | None = None
    sports_scene: str = ""
    sports_phase: str = ""
    sports_tether_tension_n: float = 0.0
    sports_court_shear_n: float = 0.0
    sports_non_rubber_contacts: int = 0
    sports_racket_clearance_mm: float | None = None
    sports_racket_released: bool = False
    sports_ball_contacted: bool = False
    sports_shot_outcome: str = ""
    domestic_scene: str = ""
    domestic_phase: str = ""
    domestic_primary_metric: float = 0.0
    domestic_secondary_metric: float = 0.0
    domestic_hazard_count: int = 0
    domestic_tether_tension_n: float = 0.0
    domestic_non_rubber_contacts: int = 0
    domestic_status: str = ""
    assembly_scene: str = ""
    assembly_phase: str = ""
    assembly_primary_metric: float = 0.0
    assembly_secondary_metric: float = 0.0
    assembly_tether_tension_n: float = 0.0
    assembly_non_rubber_contacts: int = 0
    assembly_status: str = ""
    sapling_scene_layout: str = "v1"
    controller_kind: str = "qp"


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
    """UI -> Sim: update MjSpec scene options (covering, workbench, tote, prop, weld, dynamics)."""

    covering: str = "none"
    include_tote: bool = True
    include_workbench: bool = False
    include_prop: bool = False
    pelvis_weld_stand: bool = False
    dynamic_props: bool = False
    hair_pigment: str = "obsidian_black"
    iris_pigment: str = "cyan_sensor"
    gravity_g: float | None = None
    physical_covering: str | None = None


@dataclasses.dataclass(frozen=True)
class SetPlayModeEvent(messages.Event):
    """UI -> Sim: switch between kinematic playback/scrub and physics/QP modes."""

    play_mode: str = "kinematic_play"


@dataclasses.dataclass(frozen=True)
class SetPolicyEvent(messages.Event):
    """UI -> Sim: select a repo-relative policy JSON from policies/ or rl/runs/."""

    policy_path: str = DEFAULT_POLICY_REL


@dataclasses.dataclass(frozen=True)
class RefreshPoliciesEvent(messages.Event):
    """UI -> Sim: rescan robots/anthro-01/policies/ and rl/runs/ for policy JSONs."""


@dataclasses.dataclass(frozen=True)
class ResetPoseEvent(messages.Event):
    """UI -> Sim: reset phase, simulation state, and pose."""


@dataclasses.dataclass(frozen=True)
class ApplyPresetEvent(messages.Event):
    """UI -> Sim: apply a one-click workbench scene and play-mode preset."""

    preset: str = "kinematic_stand"


@dataclasses.dataclass(frozen=True)
class ReplayPickPlaceEvent(messages.Event):
    """UI -> Sim: reset and replay the active pick-and-place rollout from t = 0."""
