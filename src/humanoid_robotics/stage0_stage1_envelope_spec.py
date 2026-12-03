"""Settlement-007 Phase 4.3 CAP-INC Stage-0 -> Stage-1 GD&T, R0 kinematic envelope & metrology spec.

AI-assisted personal hobby and learning prototype (agent-run analysis pending
owner review). Consumes the vendored Hub Phase-3 ``settlement-007`` allocation
CSVs copied byte-identically from ``habitat-resource-sandbox`` (commit
``40d18eaeb1788e1d1f865927a2727a3983df0671``, ``allocation.json`` ``1728183`` B,
SHA-256 ``976fc241f35805bfacd279aae05e3f08320effa78396085ef3cec16edd633e7f``):

- ``examples/settlement-007/hub/counterfactual-cap-inc.csv``
- ``examples/settlement-007/hub/humanoid-skill-gaps.csv``

and cross-references frozen read-only artifacts inside ``humanoid-robotics``:

- ``examples/settlement-007/scenario.json``
- ``src/humanoid_robotics/settlement_007_contract.py``
- ``examples/settlement-007/operations-contribution.json`` (frozen Phase-2 pin, untouched)
- ``examples/settlement-003/capability-roadmap.json`` (``CAP-INC-01/02/03/05`` 10-part definitions)
- ``examples/settlement-006/matched-payback-burst-thermal-and-readiness.json`` (R0 readiness baseline)
- ``robots/pocket-pal/profile.json``
- ``examples/pocket-pal-readiness-check.json``
- ``examples/inert-transfer-sweep-report.json``

Emits canonical ``examples/settlement-007/cap-inc-stage0-stage1-spec.json``
(``schema: "humanoid-settlement-007-cap-inc-stage0-stage1-spec/1"``) containing:

1. **Hub Phase-3 allocation anchor & least-displacement invariants:**
   Verifies ``prefer_non_humanoid_stationary_first``, ``0`` h/wk
   ``fabrication_bay -> humanoid`` displacement (``fabrication_bay`` invariant
   at ``80.652354`` h/wk), ``humanoid = 295.5`` h/wk under targeted and full
   relief, ``65 / 0 / 6 / 102`` kWh/wk Pocket Pal charging savings vs legacy
   ``standard``, ``0`` crew loss, and the 4 ranked humanoid skill gaps mapped
   to ``CAP-INC-01``, ``CAP-INC-02``, ``CAP-INC-03``, and ``CAP-INC-05``.
2. **Stage-0 10-part parametric datum & GD&T concept specification:**
   Defines ASME Y14.5-2018 analytical ``R0`` datum A/B/C reference frames,
   critical-to-function feature tolerances, fastener/interface clearance bands,
   and material class constraints across all 4 active ``CAP-INC`` groups and
   all 10 parts (``CAP01-PART-01..03``, ``CAP02-PART-01..03``,
   ``CAP03-PART-01..02``, ``CAP05-PART-01..02``) with ``part_mass_kg: null``
   on every single part.
3. **Analytical ``R0`` kinematic workstation target envelope:**
   Defines Pocket Pal's nominal-CAD reach box, 4 workstation approach corridors,
   5 fixture clearance zones, and payload/torque class bounds alongside explicit
   honest ``R0`` limits (``readiness_level: "R0"``, ``checked_poses: 0``,
   ``part_mass_kg: null``, ``sterile_fluid_path: false``,
   ``physical_fabrication_authorized: false``,
   ``clinical_or_live_tissue_authorized: false``).
4. **Stage-1 inert bench-fixture metrology test matrix:**
   Defines 20 repeatable dimensional, load, torque, fitment, and inert
   containment checks (``MET-01``..``MET-20``, 2 per part across all 10 parts)
   required on inert test articles before any Stage-2 whole-body URDF/IK
   simulation or ``R1`` progression review.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import io
from pathlib import Path
import sys
from typing import Any

from .capability_roadmap import (
    DEFAULT_CAPABILITY_ROADMAP_RELPATH,
    validate_capability_roadmap,
)
from .operating_cycles import CANONICAL_GATE_IDS
from .settlement import (
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _load_json_object,
    check_safe_output_path,
    write_canonical_json,
)
from .settlement_003 import (
    DEFAULT_PROFILE_RELPATH,
    HUMANOID_READINESS,
    _validate_pocket_pal_profile,
)
from .settlement_006_audit import (
    ACTIVE_CAP_INC_IDS,
    COUNTERFACTUAL_V6_CSV_COLUMNS,
    COUNTERFACTUAL_V6_SCENARIO_ORDER,
    DEFAULT_SETTLEMENT_006_AUDIT_RELPATH,
    EXPECTED_ACTIVE_PART_COUNT,
    EXPECTED_CHARGING_SAVED_SEQUENCE,
    EXPECTED_DEEP_SPACE_KIT_FAB_HOURS,
    EXPECTED_FAB_BAY_INVARIANT_HOURS,
    EXPECTED_FULL_8_SITE_FAB_HOURS,
    EXPECTED_HUMANOID_TARGETED_FULL_HOURS,
    EXPECTED_OCE_7_SITE_FAB_HOURS,
    OCE_SUPPORTED_7_SITES,
    PINNED_AUDIT_V6_BYTES,
    PINNED_AUDIT_V6_SHA256,
    RETIRED_CAP_INC_IDS,
)
from .settlement_007 import (
    DEFAULT_CONTRACT_V7_RELPATH,
    DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH,
    DEFAULT_SCENARIO_V7_RELPATH,
    PINNED_CONTRACT_V7_BYTES,
    PINNED_CONTRACT_V7_SHA256,
    PINNED_CONTRIBUTION_V7_BYTES,
    PINNED_CONTRIBUTION_V7_SHA256,
    PINNED_SCENARIO_V7_BYTES,
    PINNED_SCENARIO_V7_SHA256,
    verify_vendored_contract_v7,
    verify_vendored_scenario_v7,
)
from .settlement_007_contract import (
    ContractError,
    LEGACY_COMPARISON_TIE_BREAK_MODE,
    PRIMARY_TIE_BREAK_MODE,
    SCENARIO_ID as EXPECTED_SCENARIO_V7_ID,
    SCENARIO_SCHEMA as SCENARIO_V7_SCHEMA,
    canonical_json_bytes,
    fmt_decimal,
    load_strict_json,
    parse_nonneg_decimal_str,
    parse_signed_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .task import TaskContractError

STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA = (
    "humanoid-settlement-007-cap-inc-stage0-stage1-spec/1"
)

HUB_REPO = "habitat-resource-sandbox"
HUB_PHASE3_V7_COMMIT = "40d18eaeb1788e1d1f865927a2727a3983df0671"
HUB_PHASE3_ALLOCATION_V7_SCHEMA = "settlement-operations-allocation/5"
HUB_PHASE3_ALLOCATION_V7_RELPATH = "examples/settlement-007/allocation/allocation.json"
HUB_PHASE3_ALLOCATION_V7_REF = f"{HUB_REPO}:{HUB_PHASE3_ALLOCATION_V7_RELPATH}"
PINNED_HUB_ALLOCATION_V7_JSON_BYTES = 1728183
PINNED_HUB_ALLOCATION_V7_JSON_SHA256 = (
    "976fc241f35805bfacd279aae05e3f08320effa78396085ef3cec16edd633e7f"
)

HUB_COUNTERFACTUAL_V7_RELPATH = (
    "examples/settlement-007/allocation/counterfactual-cap-inc.csv"
)
HUB_COUNTERFACTUAL_V7_REF = f"{HUB_REPO}:{HUB_COUNTERFACTUAL_V7_RELPATH}"
HUB_SKILL_GAPS_V7_RELPATH = "examples/settlement-007/allocation/humanoid-skill-gaps.csv"
HUB_SKILL_GAPS_V7_REF = f"{HUB_REPO}:{HUB_SKILL_GAPS_V7_RELPATH}"

DEFAULT_COUNTERFACTUAL_V7_CSV_RELPATH = (
    "examples/settlement-007/hub/counterfactual-cap-inc.csv"
)
DEFAULT_SKILL_GAPS_V7_CSV_RELPATH = (
    "examples/settlement-007/hub/humanoid-skill-gaps.csv"
)
DEFAULT_READINESS_CHECK_RELPATH = "examples/pocket-pal-readiness-check.json"
DEFAULT_SWEEP_REPORT_RELPATH = "examples/inert-transfer-sweep-report.json"
DEFAULT_STAGE0_STAGE1_SPEC_RELPATH = (
    "examples/settlement-007/cap-inc-stage0-stage1-spec.json"
)
DEFAULT_GENERATED_BY_STAGE0_STAGE1 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics.stage0_stage1_envelope_spec emit "
    "--out examples/settlement-007/cap-inc-stage0-stage1-spec.json"
)

# Exact byte-length and SHA-256 pins for vendored Hub Phase-3 settlement-007 CSVs.
PINNED_COUNTERFACTUAL_V7_CSV_BYTES = 11704
PINNED_COUNTERFACTUAL_V7_CSV_SHA256 = (
    "bc39b6f51908caf6dbcbe7c8473b204e8fa582f126d1e1a22d8274f9923d794f"
)
PINNED_SKILL_GAPS_V7_CSV_BYTES = 1972
PINNED_SKILL_GAPS_V7_CSV_SHA256 = (
    "9b7fb1d1f3ff490c8da1d4c50ba555e72c2c9fb7c65058e142b2d1213d8d1019"
)

# Read-only portable pins matching examples/pocket-pal-readiness-check.json.
EXTERNAL_CAD_REPO = "machine-cad-agent"
PINNED_POCKET_PAL_CONFIG_RELPATH = "configs/pocket_pal.json"
PINNED_POCKET_PAL_CONFIG_SHA256 = (
    "9823e7208c01e831d9792b1005614dce90d960b28d7627dd8aad990602d3aeeb"
)
PINNED_HARDWARE_REFERENCE_RELPATH = "configs/hardware_reference.json"
PINNED_HARDWARE_REFERENCE_SHA256 = (
    "531ed0c63f7e2f8185f4e4377c10a43ec9e86670d1d0763c5167df54252e89d4"
)

# Pinned canonical Phase 4.3 specification snapshot.
PINNED_STAGE0_STAGE1_SPEC_BYTES = 120545
PINNED_STAGE0_STAGE1_SPEC_SHA256 = (
    "11e202944b1236cc0f75dfb76895b50fed4bf3a255db234251880ef444b52767"
)

SKILL_GAPS_V7_CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "skill_id",
    "crew_and_unallocated_hours_per_week",
    "site_count",
    "sites",
    "task_count",
    "task_ids",
    "longevity_linked_task_count",
    "longevity_linked_task_ids",
)

SKILL_TO_CAP_INC: dict[str, str] = {
    "instrument_operation": "CAP-INC-01",
    "liquid_handling": "CAP-INC-02",
    "planting_harvesting": "CAP-INC-03",
    "irrigation_maintenance": "CAP-INC-05",
}

EXPECTED_PART_IDS: tuple[str, ...] = (
    "CAP01-PART-01",
    "CAP01-PART-02",
    "CAP01-PART-03",
    "CAP02-PART-01",
    "CAP02-PART-02",
    "CAP02-PART-03",
    "CAP03-PART-01",
    "CAP03-PART-02",
    "CAP05-PART-01",
    "CAP05-PART-02",
)
EXPECTED_FEATURE_TOLERANCE_COUNT = 30
EXPECTED_APPROACH_CORRIDOR_COUNT = 4
EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT = 5
EXPECTED_METROLOGY_TEST_COUNT = 20

ZERO = Decimal("0")
MILLION = Decimal("1000000")
EXPECTED_NON_DISJOINT_GAP_SUM_HOURS = Decimal("221.5")
EXPECTED_UNIQUE_S2_GAP_CEILING_HOURS = Decimal("219.5")
EXPECTED_TARGETED_VS_FULL_CAP_CHARGING_SAVED_KWH = Decimal("378")

# Nominal Pocket Pal CAD concept constants from machine-cad-agent:configs/pocket_pal.json
# (explicitly nominal_cad_concept_not_measured_hardware; zero IK poses verified).
POCKET_PAL_NOMINAL_MM: dict[str, Decimal] = {
    "body_width_mm": Decimal("190"),
    "body_depth_mm": Decimal("75"),
    "body_height_mm": Decimal("210"),
    "shell_wall_mm": Decimal("3"),
    "hip_height_mm": Decimal("180"),
    "leg_upper_mm": Decimal("90"),
    "leg_lower_mm": Decimal("90"),
    "arm_upper_mm": Decimal("180"),
    "arm_lower_mm": Decimal("180"),
    "shoulder_span_mm": Decimal("220"),
    "shoulder_forward_mm": Decimal("95"),
    "shoulder_height_mm": Decimal("330"),
    "tool_offset_mm": Decimal("75"),
    "gripper_max_opening_mm": Decimal("130"),
    "hand_palm_width_mm": Decimal("84"),
    "hand_palm_depth_mm": Decimal("24"),
    "hand_palm_length_mm": Decimal("46"),
    "finger_phalanx_length_mm": Decimal("28"),
    "bench_height_mm": Decimal("180"),
}
POCKET_PAL_NOMINAL_TORQUE_NM: dict[str, Decimal] = {
    "cap_seat_min_nm": Decimal("0.2"),
    "cap_target_torque_nm": Decimal("0.45"),
    "cap_stop_torque_nm": Decimal("0.7"),
    "cap_reopen_limit_nm": Decimal("0.8"),
    "cap_damage_limit_nm": Decimal("1"),
}

# Analytical R0 workstation target reach box (base frame, mm; checked_poses == 0).
R0_REACH_BOX_MM: dict[str, Decimal] = {
    "x_forward_min_mm": Decimal("160"),
    "x_forward_max_mm": Decimal("410"),
    "y_lateral_min_mm": Decimal("-260"),
    "y_lateral_max_mm": Decimal("260"),
    "z_vertical_min_mm": Decimal("180"),
    "z_vertical_max_mm": Decimal("540"),
}

# Forbidden host-path substrings assembled without embedding literal host paths.
_FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/" + "workspace/",
    "/" + "home/" + "vscode/",
    "file://" + "/",
    "C:\\",
)


def _part_gdt_specs() -> dict[str, dict[str, Any]]:
    """Return analytical R0 Stage-0 parametric GD&T specifications for all 10 CAP-INC parts."""
    return {
        "CAP01-PART-01": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Wrist-side planar kinematic seating flange face",
                    "form_tolerance_mm": "0.025",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Central pilot spigot / centering bore axis (nominal 31.5 mm ISO-class interface)",
                    "orientation_tolerance_mm": "0.03",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Anti-rotation radial dowel-pin clocking slot axis",
                    "position_tolerance_mm": "0.05",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP01-P01-F1",
                    "feature_name": "Wrist kinematic seating flange flatness",
                    "characteristic": "flatness",
                    "datum_ref": "A",
                    "nominal_target_mm": "56",
                    "tolerance_band": "0.025",
                    "units": "mm",
                    "surface_finish_ra_um_max": "1.6",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP01-P01-F2",
                    "feature_name": "Central pilot bore diameter & H7/g6 slip alignment class",
                    "characteristic": "bore_diameter_fit",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "31.5",
                    "tolerance_band": "0.025",
                    "units": "mm",
                    "surface_finish_ra_um_max": "1.6",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP01-P01-F3",
                    "feature_name": "4x M4 captive mounting bolt-circle true position & probe-collar runout",
                    "characteristic": "position_true_diameter",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "42",
                    "tolerance_band": "0.08",
                    "units": "mm",
                    "surface_finish_ra_um_max": "3.2",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Pocket Pal conceptual ISO-31.5-class wrist flange to diagnostic/calibration probe collar",
                "fastener_family": "4x M4x0.7 captive stainless SHCS (ISO 4762) + 2x 4 mm dowel pins (ISO 2338)",
                "radial_clearance_min_mm": "0.015",
                "radial_clearance_max_mm": "0.065",
                "axial_endplay_max_mm": "0.05",
                "angular_alignment_tolerance_deg": "0.25",
                "retention_and_fod_constraint": "Captive quarter-turn lock collar with lanyard eye; zero loose fasteners permitted in microgravity.",
            },
            "material_class_constraints": {
                "process_route": "machining_welding",
                "candidate_material_classes": [
                    "anodized_6061_T6_or_7075_T6_aluminum_class",
                    "passivated_316L_stainless_insert_class",
                ],
                "prohibited_materials_and_conditions": [
                    "uncoated_galvanic_couples",
                    "cadmium_or_pure_tin_whisker_platings",
                    "non_captive_loose_fasteners",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "45"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-01", "MET-02"],
        },
        "CAP01-PART-02": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Microscope stage-base bottom resting plane",
                    "form_tolerance_mm": "0.15",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Longitudinal brightfield cassette registration rail wall",
                    "orientation_tolerance_mm": "0.15",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "End-stop cassette indexing shoulder face",
                    "position_tolerance_mm": "0.2",
                    "characteristic": "perpendicularity_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP01-P02-F1",
                    "feature_name": "Stage-base bottom plane flatness",
                    "characteristic": "flatness",
                    "datum_ref": "A",
                    "nominal_target_mm": "110",
                    "tolerance_band": "0.15",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP01-P02-F2",
                    "feature_name": "Cassette pocket slot width & parallelism to rail wall",
                    "characteristic": "parallelism",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "76",
                    "tolerance_band": "0.2",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP01-P02-F3",
                    "feature_name": "Optical aperture window profile clearance around stage light path",
                    "characteristic": "profile_of_surface",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "40",
                    "tolerance_band": "0.3",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Benchtop brightfield microscope stage clips and inert slide cassette frame",
                "fastener_family": "2x M4 captive thumb-clamps + heat-set brass threaded inserts",
                "radial_clearance_min_mm": "0.15",
                "radial_clearance_max_mm": "0.45",
                "axial_endplay_max_mm": "0.25",
                "angular_alignment_tolerance_deg": "0.5",
                "retention_and_fod_constraint": "Compliant elastomer edge-retention tabs preventing glass surrogate contact with hard polymer corners.",
            },
            "material_class_constraints": {
                "process_route": "additive_fabrication",
                "candidate_material_classes": [
                    "matte_black_carbon_filled_PETG_or_PA12_polymer_class",
                    "ESD_dissipative_ABS_or_PEEK_class",
                ],
                "prohibited_materials_and_conditions": [
                    "high_gloss_stray_light_reflective_filaments",
                    "shedding_unsealed_brittle_resins",
                    "any_sterile_or_wet_lab_contact_claim",
                ],
                "thermal_operating_band_c": {"min_c": "10", "max_c": "40"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-03", "MET-04"],
        },
        "CAP01-PART-03": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Dock shroud rear mounting flange plane",
                    "form_tolerance_mm": "0.2",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Primary leak-wand / thermal-probe cylindrical receiver bore axis",
                    "orientation_tolerance_mm": "0.2",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Probe cable-relief keyway alignment slot",
                    "position_tolerance_mm": "0.25",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP01-P03-F1",
                    "feature_name": "Dock rear mounting flange flatness",
                    "characteristic": "flatness",
                    "datum_ref": "A",
                    "nominal_target_mm": "70",
                    "tolerance_band": "0.2",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP01-P03-F2",
                    "feature_name": "Probe receiver bore diameter & lead-in chamfer coaxiality",
                    "characteristic": "bore_diameter_fit",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "28",
                    "tolerance_band": "0.25",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP01-P03-F3",
                    "feature_name": "Airframe sensor calibration-port shroud profile envelope",
                    "characteristic": "profile_of_surface",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "95",
                    "tolerance_band": "0.35",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "CAP01-PART-01 wrist adapter bracket and inert leak-detector/thermal probe housings",
                "fastener_family": "4x M4 captive screws into heat-set inserts + spring-ball retention detent",
                "radial_clearance_min_mm": "0.2",
                "radial_clearance_max_mm": "0.55",
                "axial_endplay_max_mm": "0.3",
                "angular_alignment_tolerance_deg": "1",
                "retention_and_fod_constraint": "Positive mechanical detent plus secondary tether clip for inverted/microgravity retention.",
            },
            "material_class_constraints": {
                "process_route": "additive_fabrication",
                "candidate_material_classes": [
                    "ESD_safe_PETG_or_PC_ABS_polymer_class",
                    "flame_retardant_ULTEM_or_PA12_candidate_class",
                ],
                "prohibited_materials_and_conditions": [
                    "static_generating_unfilled_polymers_near_airframe_sensors",
                    "low_hdT_PLA_near_thermal_loop_probes",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "60"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-05", "MET-06"],
        },
        "CAP02-PART-01": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Manifold block base seating face against wrist/bench bracket",
                    "form_tolerance_mm": "0.03",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Dripless quick-disconnect receiver bore axis",
                    "orientation_tolerance_mm": "0.04",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Peristaltic pump-head keyway alignment slot",
                    "position_tolerance_mm": "0.06",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP02-P01-F1",
                    "feature_name": "Quick-disconnect O-ring seal gland bore diameter & surface finish",
                    "characteristic": "bore_diameter_fit",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "16",
                    "tolerance_band": "0.04",
                    "units": "mm",
                    "surface_finish_ra_um_max": "0.8",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP02-P01-F2",
                    "feature_name": "Coupler seating face flatness & seal face perpendicularity",
                    "characteristic": "flatness",
                    "datum_ref": "A",
                    "nominal_target_mm": "64",
                    "tolerance_band": "0.03",
                    "units": "mm",
                    "surface_finish_ra_um_max": "1.6",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP02-P01-F3",
                    "feature_name": "Peristaltic pump-head drive-boss concentricity & mounting bolt circle",
                    "characteristic": "position_true_diameter",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "48",
                    "tolerance_band": "0.08",
                    "units": "mm",
                    "surface_finish_ra_um_max": "3.2",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Dripless inert-water quick-disconnect plug and compact peristaltic pump-head housing",
                "fastener_family": "4x M4 captive 316L stainless SHCS + EPDM/FKM inert bench O-ring class (non-sterile)",
                "radial_clearance_min_mm": "0.025",
                "radial_clearance_max_mm": "0.085",
                "axial_endplay_max_mm": "0.08",
                "angular_alignment_tolerance_deg": "0.3",
                "retention_and_fod_constraint": "Positive collar lock with visual seated-ring indicator; strictly inert fluid bench tests only (sterile_fluid_path=false).",
            },
            "material_class_constraints": {
                "process_route": "machining_welding",
                "candidate_material_classes": [
                    "passivated_316L_stainless_steel_class",
                    "hard_anodized_6061_T6_aluminum_non_wetted_body_class",
                ],
                "prohibited_materials_and_conditions": [
                    "uncoated_carbon_steel_in_wetted_path",
                    "copper_or_leaded_brass_in_water_loop",
                    "any_claim_of_sterile_or_potable_certification_at_R0",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "45"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-07", "MET-08"],
        },
        "CAP02-PART-02": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Dosing carriage rear spine mounting plane",
                    "form_tolerance_mm": "0.18",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Motorized pipette/syringe linear leadscrew guide axis",
                    "orientation_tolerance_mm": "0.15",
                    "characteristic": "parallelism_to_A",
                },
                "datum_C": {
                    "feature": "Syringe barrel collar cradle registration notch",
                    "position_tolerance_mm": "0.2",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP02-P02-F1",
                    "feature_name": "Linear guide-rod bore pair parallelism across carriage stroke",
                    "characteristic": "parallelism",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "90",
                    "tolerance_band": "0.15",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP02-P02-F2",
                    "feature_name": "Syringe/pipette plunger saddle concentricity to actuator axis",
                    "characteristic": "concentricity_runout",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "22",
                    "tolerance_band": "0.2",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP02-P02-F3",
                    "feature_name": "Actuator gearbox & manifold mounting hole pattern position",
                    "characteristic": "position_true_diameter",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "36",
                    "tolerance_band": "0.25",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "CAP02-PART-01 manifold coupler mount and inert bench syringe/pipette cartridge",
                "fastener_family": "4x M3/M4 captive screws in stainless inserts + splash-shielded actuator shroud",
                "radial_clearance_min_mm": "0.1",
                "radial_clearance_max_mm": "0.35",
                "axial_endplay_max_mm": "0.2",
                "angular_alignment_tolerance_deg": "0.5",
                "retention_and_fod_constraint": "Mechanical hard-stop limits on linear travel; non-wetted electrical housing isolated from inert fluid path.",
            },
            "material_class_constraints": {
                "process_route": "additive_fabrication",
                "candidate_material_classes": [
                    "chemical_resistant_PETG_or_PP_polymer_class",
                    "glass_filled_PA12_or_PEEK_structural_housing_class",
                ],
                "prohibited_materials_and_conditions": [
                    "moisture_swelling_unsealed_nylon_near_guide_bushings",
                    "any_aseptic_or_clinical_dosing_claim",
                ],
                "thermal_operating_band_c": {"min_c": "10", "max_c": "45"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-09", "MET-10"],
        },
        "CAP02-PART-03": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Spill-containment drip-tray flat underside seating plane",
                    "form_tolerance_mm": "0.3",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Calibration-beaker circular locating well axis",
                    "orientation_tolerance_mm": "0.25",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Rear tubing strain-relief clip manifold edge",
                    "position_tolerance_mm": "0.35",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP02-P03-F1",
                    "feature_name": "Drip-tray underside plane flatness & anti-tip seating stability",
                    "characteristic": "flatness",
                    "datum_ref": "A",
                    "nominal_target_mm": "180",
                    "tolerance_band": "0.3",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP02-P03-F2",
                    "feature_name": "Calibration-beaker nest bore clearance diameter",
                    "characteristic": "bore_diameter_fit",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "68",
                    "tolerance_band": "0.4",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP02-P03-F3",
                    "feature_name": "Tubing strain-relief clip snap-slot width for 6-8 mm OD inert tubing",
                    "characteristic": "profile_of_surface",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "7.5",
                    "tolerance_band": "0.25",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Benchtop staging pad, inert calibration beaker, and flexible tubing harness",
                "fastener_family": "Toolless keyed bench-anchor tabs + integral snap-retention tubing clips",
                "radial_clearance_min_mm": "0.3",
                "radial_clearance_max_mm": "0.9",
                "axial_endplay_max_mm": "0.5",
                "angular_alignment_tolerance_deg": "1.5",
                "retention_and_fod_constraint": "1g bench drip tray only; microgravity sites require separate Stage-4 capillary containment review.",
            },
            "material_class_constraints": {
                "process_route": "additive_fabrication",
                "candidate_material_classes": [
                    "watertight_annealed_PETG_or_PP_polymer_class",
                    "sealed_HDPE_compatible_thermoplastic_class",
                ],
                "prohibited_materials_and_conditions": [
                    "unsealed_porous_FDM_walls_without_leak_check",
                    "solvent_sensitive_polymers",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "45"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-11", "MET-12"],
        },
        "CAP03-PART-01": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Finger-pad backing dovetail / jaw mounting plane",
                    "form_tolerance_mm": "0.15",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Mold cavity split-register alignment pin axis",
                    "orientation_tolerance_mm": "0.15",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Longitudinal fingertip centerline rib plane",
                    "position_tolerance_mm": "0.2",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP03-P01-F1",
                    "feature_name": "Two-part finger mold cavity parting-line step & registration alignment",
                    "characteristic": "profile_of_surface",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "46",
                    "tolerance_band": "0.2",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP03-P01-F2",
                    "feature_name": "Replaceable gripper pad dovetail mounting slot clearance",
                    "characteristic": "parallelism",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "18",
                    "tolerance_band": "0.2",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP03-P01-F3",
                    "feature_name": "Cured compliant elastomer contact pad target hardness band (Shore A)",
                    "characteristic": "durometer_hardness",
                    "datum_ref": "none",
                    "nominal_target_mm": None,
                    "tolerance_band": "5",
                    "units": "Shore_A",
                    "nominal_target_value": "40",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Pocket Pal conceptual parallel jaw fingers (max opening 130 mm, palm length 46 mm)",
                "fastener_family": "Keyed dovetail slide + 2x M3 captive stainless retaining pins per pad",
                "radial_clearance_min_mm": "0.1",
                "radial_clearance_max_mm": "0.35",
                "axial_endplay_max_mm": "0.25",
                "angular_alignment_tolerance_deg": "1",
                "retention_and_fod_constraint": "Captive pad retention pin prevents elastomer pad shedding into CEA trays.",
            },
            "material_class_constraints": {
                "process_route": "additive_fabrication",
                "candidate_material_classes": [
                    "rigid_PETG_or_PA12_mold_shell_class",
                    "platinum_cure_silicone_elastomer_Shore_35A_45A_candidate_class_unqualified",
                ],
                "prohibited_materials_and_conditions": [
                    "tin_cure_silicone_or_plasticizer_leaching_elastomers",
                    "any_food_contact_or_live_crop_claim_at_R0",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "45"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-13", "MET-14"],
        },
        "CAP03-PART-02": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Wrist carrier mounting flange seating plane",
                    "form_tolerance_mm": "0.05",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Guarded shear-blade pivot pin bore axis",
                    "orientation_tolerance_mm": "0.05",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "CEA grow-tray indexing rail guide channel plane",
                    "position_tolerance_mm": "0.1",
                    "characteristic": "parallelism_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP03-P02-F1",
                    "feature_name": "Shear pivot bore diameter & concentricity for guarded blade carrier",
                    "characteristic": "bore_diameter_fit",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "8",
                    "tolerance_band": "0.03",
                    "units": "mm",
                    "surface_finish_ra_um_max": "1.6",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP03-P02-F2",
                    "feature_name": "Blade-guard shroud slot clearance & anti-exposure margin",
                    "characteristic": "parallelism",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "6",
                    "tolerance_band": "0.12",
                    "units": "mm",
                    "surface_finish_ra_um_max": "3.2",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP03-P02-F3",
                    "feature_name": "CEA grow-tray indexing rail guide channel width & parallelism",
                    "characteristic": "parallelism",
                    "datum_ref": "A|C",
                    "nominal_target_mm": "20",
                    "tolerance_band": "0.15",
                    "units": "mm",
                    "surface_finish_ra_um_max": "3.2",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Pocket Pal wrist quick-change collar and CEA grow-tray aluminum/polymer indexing rail",
                "fastener_family": "4x M4 captive stainless SHCS + shoulder pivot bolt with locking nut + spring blade guard",
                "radial_clearance_min_mm": "0.02",
                "radial_clearance_max_mm": "0.08",
                "axial_endplay_max_mm": "0.1",
                "angular_alignment_tolerance_deg": "0.4",
                "retention_and_fod_constraint": "Spring-closed blade guard mandatory; no energized blade actuation authorized until Stage-3 safety interlock.",
            },
            "material_class_constraints": {
                "process_route": "machining_welding",
                "candidate_material_classes": [
                    "anodized_6061_T6_aluminum_carrier_class",
                    "passivated_440C_or_316L_stainless_pivot_and_guard_class",
                ],
                "prohibited_materials_and_conditions": [
                    "unshielded_exposed_cutting_edges",
                    "corroding_unplated_tool_steels_in_humid_CEA",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "45"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-15", "MET-16"],
        },
        "CAP05-PART-01": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Tool-head wrist flange mounting plane",
                    "form_tolerance_mm": "0.04",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Quarter-turn drip-emitter / valve-collar drive axis",
                    "orientation_tolerance_mm": "0.05",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Valve-collar hex/lug indexing flat plane",
                    "position_tolerance_mm": "0.08",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP05-P01-F1",
                    "feature_name": "Emitter wrench & valve-collar engagement socket across-flats width",
                    "characteristic": "parallelism",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "22",
                    "tolerance_band": "0.1",
                    "units": "mm",
                    "surface_finish_ra_um_max": "3.2",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP05-P01-F2",
                    "feature_name": "Drive-socket concentricity to wrist mounting axis",
                    "characteristic": "concentricity_runout",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "31.5",
                    "tolerance_band": "0.08",
                    "units": "mm",
                    "surface_finish_ra_um_max": "1.6",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP05-P01-F3",
                    "feature_name": "Wrist mounting bolt-circle true position",
                    "characteristic": "position_true_diameter",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "42",
                    "tolerance_band": "0.1",
                    "units": "mm",
                    "surface_finish_ra_um_max": "3.2",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Pocket Pal wrist quick-change collar to drip-emitter hex flats and quarter-turn irrigation valve collar",
                "fastener_family": "4x M4 captive stainless SHCS + integral shear-pin / torque-limiting collar seat",
                "radial_clearance_min_mm": "0.1",
                "radial_clearance_max_mm": "0.35",
                "axial_endplay_max_mm": "0.15",
                "angular_alignment_tolerance_deg": "1",
                "retention_and_fod_constraint": "Lead-in chamfered socket jaws prevent cross-threading; wet-environment electrical isolation deferred to Stage-3.",
            },
            "material_class_constraints": {
                "process_route": "machining_welding",
                "candidate_material_classes": [
                    "anodized_6061_T6_aluminum_body_class",
                    "passivated_316L_stainless_drive_jaws_class",
                ],
                "prohibited_materials_and_conditions": [
                    "uncoated_rust_prone_steels_in_irrigation_spray",
                    "sharp_burred_jaws_damaging_polymer_valve_collars",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "50"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-17", "MET-18"],
        },
        "CAP05-PART-02": {
            "datum_reference_frame": {
                "standard": "ASME Y14.5-2018 (analytical R0 concept callouts; unreleased)",
                "datum_precedence": "A | B | C",
                "datum_A": {
                    "feature": "Flush-coupler sealing shoulder plane",
                    "form_tolerance_mm": "0.15",
                    "characteristic": "flatness",
                },
                "datum_B": {
                    "feature": "Tubing flush-coupler coaxial barb/port bore axis",
                    "orientation_tolerance_mm": "0.18",
                    "characteristic": "perpendicularity_to_A",
                },
                "datum_C": {
                    "feature": "Manifold line-retention clip rail registration edge",
                    "position_tolerance_mm": "0.25",
                    "characteristic": "position_to_A_B",
                },
            },
            "feature_tolerances": [
                {
                    "feature_id": "CAP05-P02-F1",
                    "feature_name": "Flush-coupler port outer diameter & O-ring seat concentricity",
                    "characteristic": "concentricity_runout",
                    "datum_ref": "A|B",
                    "nominal_target_mm": "12",
                    "tolerance_band": "0.18",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP05-P02-F2",
                    "feature_name": "Coupler sealing shoulder flatness for inert bench gasket",
                    "characteristic": "flatness",
                    "datum_ref": "A",
                    "nominal_target_mm": "26",
                    "tolerance_band": "0.15",
                    "units": "mm",
                    "surface_finish_ra_um_max": "6.3",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
                {
                    "feature_id": "CAP05-P02-F3",
                    "feature_name": "Manifold line-retention clip slot clearance for 12-16 mm irrigation line",
                    "characteristic": "profile_of_surface",
                    "datum_ref": "A|B|C",
                    "nominal_target_mm": "14",
                    "tolerance_band": "0.25",
                    "units": "mm",
                    "surface_finish_ra_um_max": "12.5",
                    "spec_status": "analytical_r0_target_unmeasured",
                },
            ],
            "interface_and_fastener_clearances": {
                "mating_interface": "Irrigation manifold flush port and 12-16 mm OD polymer irrigation distribution tubing",
                "fastener_family": "Quarter-turn bayonet lock collar + compliant clip-rail snaps (toolless inert bench fit)",
                "radial_clearance_min_mm": "0.12",
                "radial_clearance_max_mm": "0.4",
                "axial_endplay_max_mm": "0.25",
                "angular_alignment_tolerance_deg": "1.5",
                "retention_and_fod_constraint": "Positive snap-over clip detents prevent tubing pop-out under inert cold-water bench flush pressure.",
            },
            "material_class_constraints": {
                "process_route": "additive_fabrication",
                "candidate_material_classes": [
                    "UV_stabilized_ASA_or_PETG_polymer_class",
                    "chemical_resistant_PA12_or_PP_class",
                ],
                "prohibited_materials_and_conditions": [
                    "UV_degrading_PLA_for_terrestrial_rural_florida_field_use",
                    "unverified_pressure_vessel_claims",
                ],
                "thermal_operating_band_c": {"min_c": "5", "max_c": "50"},
                "sterile_or_food_contact_qualification_status": "unqualified_inert_only",
                "feedstock_mass_status": "part_mass_kg_null_pending_stage0_cad_release",
            },
            "stage1_test_ids": ["MET-19", "MET-20"],
        },
    }


def _stage1_metrology_test_cases() -> list[dict[str, Any]]:
    """Return the 20-case Stage-1 inert bench-fixture metrology test matrix (MET-01..MET-20)."""
    specs: list[tuple[str, str, str, str, str, str, list[str], list[str], list[str], str]] = [
        (
            "MET-01",
            "CAP-INC-01",
            "CAP01-PART-01",
            "instrument_operation",
            "dimensional_gdt",
            "Wrist kinematic mount Datum A/B/C & bolt-circle dimensional metrology",
            [
                "Grade-A granite surface plate",
                "Calibrated CMM or 0.002 mm test indicator with height stand",
                "Calibrated pin & plug gauge set (31.5 mm class, 4 mm dowel)",
                "Surface roughness profilometer (Ra)",
            ],
            [
                "Datum A flange flatness (mm)",
                "Datum B pilot bore diameter & perpendicularity to A (mm)",
                "4x M4 bolt-circle true position & Datum C slot offset (mm)",
                "Flange surface roughness Ra (um) and coupon dry mass (kg)",
            ],
            [
                "Datum A flatness <= 0.025 mm",
                "Datum B bore 31.5 +/- 0.025 mm and perpendicularity <= 0.03 mm",
                "Bolt-circle true position <= 0.08 mm and Ra <= 1.6 um on seating face",
                "Measured part_mass_kg logged on calibrated balance (replaces null)",
            ],
            "n>=2 inert machined coupons, 3 repeat measurements per feature",
        ),
        (
            "MET-02",
            "CAP-INC-01",
            "CAP01-PART-01",
            "instrument_operation",
            "interface_repeatability_and_load",
            "Quick-change wrist collar 100-cycle coupling repeatability & static proof load",
            [
                "Rigid bench wrist-flange master fixture",
                "Dual dial test indicators (radial & axial runout, 0.002 mm res.)",
                "Calibrated bench force gauge (0-50 N) & torque driver (0-3 Nm)",
            ],
            [
                "Post-cycle radial & axial runout repeatability (mm)",
                "Static axial retention deflection under 20 N proof load (mm)",
                "Static torsional proof deflection under 1.5 Nm (deg)",
                "Captive fastener retention check after 100 cycles",
            ],
            [
                "Radial and axial repeatability <= 0.05 mm across all 100 couple/decouple cycles",
                "Zero permanent deformation or slip under 20 N axial / 1.5 Nm torsional proof",
                "Zero loose fasteners or galling on dowel pins",
            ],
            "n>=2 inert coupons, 100 manual/bench-actuated coupling cycles",
        ),
        (
            "MET-03",
            "CAP-INC-01",
            "CAP01-PART-02",
            "instrument_operation",
            "dimensional_gdt",
            "Optical stage-indexing cradle Datum A/B/C & cassette pocket metrology",
            [
                "Granite surface plate & calibrated height gauge",
                "Calibrated digital calipers & bore/feeler gauges",
                "Reference dummy brightfield slide cassette (inert glass/acrylic)",
            ],
            [
                "Stage-base bottom flatness (mm)",
                "Cassette pocket width & rail parallelism (mm)",
                "Optical aperture profile clearance (mm) and coupon dry mass (kg)",
            ],
            [
                "Datum A flatness <= 0.15 mm",
                "Cassette pocket width 76 +/- 0.20 mm with parallelism <= 0.20 mm",
                "Aperture clearance within +/- 0.30 mm and zero stray burr intrusion",
                "Measured part_mass_kg logged on calibrated balance",
            ],
            "n>=2 inert additive coupons, 3 repeat measurements per feature",
        ),
        (
            "MET-04",
            "CAP-INC-01",
            "CAP01-PART-02",
            "instrument_operation",
            "interface_repeatability_and_load",
            "Dummy slide cassette 50-cycle registration repeatability & low-force seating check",
            [
                "Mock microscope bench stage fixture with optical fiducial reticle",
                "Inert dummy glass/acrylic slide cassette",
                "Calibrated push-pull force gauge (0-20 N)",
            ],
            [
                "X/Y fiducial registration drift across 50 insertions (mm)",
                "Peak cassette insertion/seating force (N)",
                "Visual edge inspection of inert glass surrogate after 50 cycles",
            ],
            [
                "X/Y registration repeatability <= 0.15 mm across 50 insertions",
                "Peak seating force <= 5 N with zero binding",
                "Zero chipping, scratching, or retention-tab fracture on inert surrogate",
            ],
            "n>=2 inert coupons, 50 dummy-cassette seating cycles",
        ),
        (
            "MET-05",
            "CAP-INC-01",
            "CAP01-PART-03",
            "instrument_operation",
            "dimensional_gdt",
            "Probe & airframe calibration dock shroud bore & mounting flange metrology",
            [
                "Granite surface plate & height gauge",
                "Go/no-go cylindrical plug gauges (28 mm nominal class)",
                "Calibrated calipers & radius/chamfer gauges",
            ],
            [
                "Rear mounting flange flatness (mm)",
                "Probe receiver bore diameter & perpendicularity to A (mm)",
                "Shroud outer profile clearance (mm) and coupon dry mass (kg)",
            ],
            [
                "Flange flatness <= 0.20 mm",
                "Receiver bore 28 +/- 0.25 mm; go gauge seats cleanly, no-go rejected",
                "Profile envelope within +/- 0.35 mm and keyway slot aligns within +/- 0.25 mm",
                "Measured part_mass_kg logged on calibrated balance",
            ],
            "n>=2 inert additive coupons, 3 repeat measurements per feature",
        ),
        (
            "MET-06",
            "CAP-INC-01",
            "CAP01-PART-03",
            "instrument_operation",
            "interface_repeatability_and_load",
            "Dummy leak-wand / thermal-probe 50-cycle docking force & inverted retention test",
            [
                "Bench wall-mount bracket rotatable 0-180 deg (inverted 1g microgravity surrogate)",
                "Inert weighted dummy probe cylinder",
                "Calibrated push-pull force gauge (0-50 N)",
            ],
            [
                "Docking insertion & extraction force band across 50 cycles (N)",
                "Inverted retention hold duration under 1g with secondary tether check",
                "Detent wear delta between cycle 1 and cycle 50 (%)",
            ],
            [
                "Insertion/extraction force stays within 8 N to 18 N across all 50 cycles",
                "Zero unintended probe release during 10-minute inverted hold",
                "Retention force degradation <= 15% over 50 cycles",
            ],
            "n>=2 inert coupons, 50 docking cycles + inverted hold",
        ),
        (
            "MET-07",
            "CAP-INC-02",
            "CAP02-PART-01",
            "liquid_handling",
            "dimensional_gdt",
            "Machined peristaltic coupler & dripless receiver gland dimensional metrology",
            [
                "Granite surface plate & CMM / optical comparator",
                "Three-point internal bore micrometer (16 mm class)",
                "O-ring groove depth micrometer & surface profilometer (Ra)",
            ],
            [
                "Datum A seating face flatness (mm)",
                "Quick-disconnect seal bore diameter & Ra finish (mm, um)",
                "Pump-head mounting bolt-circle true position (mm) and dry mass (kg)",
            ],
            [
                "Datum A flatness <= 0.03 mm",
                "Seal gland bore 16 +/- 0.04 mm with Ra <= 0.8 um (zero tool chatter)",
                "Bolt-circle true position <= 0.08 mm; perpendicularity <= 0.04 mm",
                "Measured part_mass_kg logged on calibrated balance",
            ],
            "n>=2 inert machined coupons, 3 repeat measurements per feature",
        ),
        (
            "MET-08",
            "CAP-INC-02",
            "CAP02-PART-01",
            "liquid_handling",
            "inert_fluid_interface_and_pressure",
            "50-cycle dripless quick-disconnect & 150 kPa inert dyed-water pressure hold",
            [
                "Inert deionized-water / food-dye bench loop with calibrated 0-300 kPa gauge",
                "Blotting paper & calibrated analytical balance (0.01 g res.)",
                "Bench mate/unmate fixture with push-pull force gauge",
            ],
            [
                "Hydrostatic pressure drop over 30-min hold at 150 kPa gauge (kPa)",
                "Disconnect weep volume per unmate across 50 cycles (mL)",
                "Coupler mating force & visual lock-indicator verification (N)",
            ],
            [
                "Zero visible leak and <= 2 kPa pressure drop over 30 min at 150 kPa gauge",
                "Mean disconnect weep <= 0.05 mL across 50 inert water/dye cycles",
                "Strictly inert fluid only (sterile_fluid_path=false; no biological media)",
            ],
            "n>=2 inert couplers, 50 disconnect cycles + 30-min hydrostatic hold",
        ),
        (
            "MET-09",
            "CAP-INC-02",
            "CAP02-PART-02",
            "liquid_handling",
            "dimensional_gdt",
            "Dosing manifold carriage guide-rail parallelism & saddle concentricity metrology",
            [
                "Granite surface plate & calibrated height gauge",
                "Precision alignment shafts & pin gauges",
                "Digital calipers & feeler gauges",
            ],
            [
                "Rear spine Datum A flatness (mm)",
                "Dual guide-rod bore parallelism across 90 mm stroke (mm)",
                "Plunger saddle concentricity (mm) and coupon dry mass (kg)",
            ],
            [
                "Datum A flatness <= 0.18 mm",
                "Guide-rod bore parallelism <= 0.15 mm across full 90 mm travel",
                "Plunger saddle concentricity <= 0.20 mm; zero guide binding by hand",
                "Measured part_mass_kg logged on calibrated balance",
            ],
            "n>=2 inert additive housings, 3 repeat measurements per feature",
        ),
        (
            "MET-10",
            "CAP-INC-02",
            "CAP02-PART-02",
            "liquid_handling",
            "inert_volumetric_and_stall_check",
            "Inert water gravimetric dosing repeatability & mechanical hard-stop stall check",
            [
                "Benchtop motor controller (manual E-stop) driving inert syringe test rig",
                "Calibrated analytical balance (0.001 g res.) with inert water catch beaker",
                "Inline bench load cell (0-50 N) at hard-stop travel end",
            ],
            [
                "Delivered inert-water mass repeatability across 30 nominal doses (%)",
                "Hard-stop mechanical stall force and carriage deflection (N, mm)",
                "Electrical enclosure splash-separation dry-tissue check",
            ],
            [
                "Gravimetric repeatability within +/- 2.0% of mean across 30 inert water cycles",
                "Mechanical hard-stop arrests carriage cleanly at <= 25 N with zero cracking",
                "Zero moisture ingress into actuator housing (sterile_fluid_path=false)",
            ],
            "n>=2 inert rigs, 30 inert gravimetric dispense cycles + 5 stall checks",
        ),
        (
            "MET-11",
            "CAP-INC-02",
            "CAP02-PART-03",
            "liquid_handling",
            "dimensional_gdt",
            "Spill-containment drip tray, beaker nest & tubing clip dimensional inspection",
            [
                "Granite surface plate & calibrated feeler gauges",
                "Digital calipers & pin/slot gauges (7.5 mm nominal)",
                "Reference inert 250 mL calibration beaker",
            ],
            [
                "Tray underside flatness & corner rock clearance (mm)",
                "Beaker nest inner bore diameter clearance (mm)",
                "Tubing clip snap-slot width (mm) and coupon dry mass (kg)",
            ],
            [
                "Tray underside flatness <= 0.30 mm with zero rocking on surface plate",
                "Beaker nest 68 +/- 0.40 mm with 0.30-0.90 mm radial clearance to reference beaker",
                "Clip slot 7.5 +/- 0.25 mm; measured part_mass_kg logged",
            ],
            "n>=2 inert additive trays & clip sets, 3 repeat measurements",
        ),
        (
            "MET-12",
            "CAP-INC-02",
            "CAP02-PART-03",
            "liquid_handling",
            "inert_containment_and_retention",
            "250 mL inert dyed-water spill-capture hold & 15 N tubing clip retention check",
            [
                "Graduated cylinder (500 mL) with inert dyed water",
                "White absorbent blotter sheet under tray",
                "Calibrated pull-force gauge (0-50 N) & 7 mm OD inert silicone tubing",
            ],
            [
                "Static 250 mL dyed-water containment seepage over 60 min (pass/fail)",
                "Tubing strain-relief clip axial pull-retention force across 25 cycles (N)",
                "Visual clip-prong stress-whitening or crack inspection",
            ],
            [
                "Zero dye seepage onto blotter sheet over 60-min 250 mL hold",
                "Tubing clip retains >= 15 N pull force across all 25 snap/unsnap cycles",
                "Zero visible cracking or permanent clip spread > 0.3 mm",
            ],
            "n>=2 inert trays, 60-min static hold + 25 clip-retention cycles",
        ),
        (
            "MET-13",
            "CAP-INC-03",
            "CAP03-PART-01",
            "planting_harvesting",
            "dimensional_and_elastomer_metrology",
            "Soft-jaw mold cavity parting-line metrology & cured silicone Shore A durometer check",
            [
                "Calibrated digital calipers & optical magnifier / feeler gauges",
                "Calibrated Shore A durometer (ASTM D2240 bench stand)",
                "Calibrated laboratory balance",
            ],
            [
                "Mold parting-line step/mismatch & dovetail slot width (mm)",
                "Cured inert elastomer pad hardness across 5 sample points (Shore A)",
                "Dry mass of mold and cured pad logged separately (kg)",
            ],
            [
                "Mold parting-line mismatch <= 0.20 mm; dovetail clearance within 0.10-0.35 mm",
                "Cured elastomer pad durometer within 40 +/- 5 Shore A at all 5 points",
                "Measured part_mass_kg logged; zero food-contact or live-crop claim",
            ],
            "n>=4 cured inert pads from >=2 molds, 5 durometer readings per pad",
        ),
        (
            "MET-14",
            "CAP-INC-03",
            "CAP03-PART-01",
            "planting_harvesting",
            "compliant_grasp_and_fatigue",
            "200-cycle compliant jaw closure on inert foam crop surrogate & pinch-force ceiling",
            [
                "Benchtop parallel-jaw test vise with calibrated load cell (0-50 N)",
                "Inert open-cell foam & polymer-stem crop surrogates (no live tissue)",
                "Calibrated calipers for post-fatigue pad thickness check",
            ],
            [
                "Peak pinch force at nominal closure on inert foam surrogate (N)",
                "Pad tear/delamination & permanent compression set after 200 cycles (%)",
                "Dovetail & captive pin retention after 200 cycles",
            ],
            [
                "Peak pinch force <= 12 N on inert soft-crop surrogate without crushing",
                "Zero pad tearing, delamination, or pin loosening across 200 cycles",
                "Permanent compression set <= 5%; strictly inert surrogates only",
            ],
            "n>=4 inert pads, 200 cyclic grasp closures on inert surrogates",
        ),
        (
            "MET-15",
            "CAP-INC-03",
            "CAP03-PART-02",
            "planting_harvesting",
            "dimensional_gdt",
            "Shear-blade wrist carrier & CEA tray-rail guide channel GD&T metrology",
            [
                "Granite surface plate & calibrated height gauge / CMM",
                "Calibrated pin gauges (8 mm pivot class) & feeler gauges",
                "Surface roughness profilometer (Ra)",
            ],
            [
                "Datum A wrist flange flatness (mm)",
                "Shear pivot bore diameter & perpendicularity to A (mm)",
                "Blade-guard slot clearance & tray-rail channel parallelism (mm) and dry mass (kg)",
            ],
            [
                "Datum A flatness <= 0.05 mm; pivot bore 8 +/- 0.03 mm (Ra <= 1.6 um)",
                "Blade-guard slot 6 +/- 0.12 mm with complete static edge enclosure",
                "Tray-rail channel 20 +/- 0.15 mm parallel within 0.15 mm; mass logged",
            ],
            "n>=2 inert machined carriers, 3 repeat measurements per feature",
        ),
        (
            "MET-16",
            "CAP-INC-03",
            "CAP03-PART-02",
            "planting_harvesting",
            "interface_friction_and_guard_check",
            "Inert stem-surrogate shear alignment & 300 mm CEA rail-guide sliding friction check",
            [
                "300 mm reference aluminum/polymer CEA grow-tray rail bench jig",
                "Calibrated push-pull force gauge (0-50 N)",
                "Inert 4 mm balsa/polymer stem surrogates (manual bench actuation only)",
            ],
            [
                "Sliding push/pull force along 300 mm reference tray rail (N)",
                "Spring blade-guard return closure verification across 50 cycles",
                "Clean shear alignment on 50 inert stem surrogates without guard rub",
            ],
            [
                "Rail-guide sliding force <= 8 N across full 300 mm travel with zero binding",
                "Blade guard snaps fully closed after 50/50 manual bench cycles",
                "Zero blade-to-guard contact or carrier loosening",
            ],
            "n>=2 inert carriers, 50 manual bench cycles + 10 rail traverses",
        ),
        (
            "MET-17",
            "CAP-INC-05",
            "CAP05-PART-01",
            "irrigation_maintenance",
            "dimensional_gdt",
            "Emitter wrench & valve-collar drive socket flats and wrist-flange metrology",
            [
                "Granite surface plate & optical comparator / CMM",
                "Calibrated gauge blocks & pin gauges (22 mm flats, 31.5 mm datum)",
                "Surface profilometer (Ra)",
            ],
            [
                "Datum A wrist flange flatness (mm)",
                "Wrench engagement socket across-flats width & parallelism (mm)",
                "Drive-socket concentricity & bolt-circle true position (mm) and dry mass (kg)",
            ],
            [
                "Datum A flatness <= 0.04 mm",
                "Engagement socket flats 22 +/- 0.10 mm with lead-in chamfer burr-free",
                "Socket concentricity <= 0.08 mm; bolt-circle true position <= 0.10 mm; mass logged",
            ],
            "n>=2 inert machined tool heads, 3 repeat measurements per feature",
        ),
        (
            "MET-18",
            "CAP-INC-05",
            "CAP05-PART-01",
            "irrigation_maintenance",
            "torque_and_wear_proof",
            "100-cycle quarter-turn valve-collar torque window & 1.50 Nm static proof check",
            [
                "Benchtop quarter-turn inert irrigation valve & drip-emitter fixture",
                "Calibrated digital torque transducer (0-5 Nm, 0.01 Nm res.)",
                "Visual optical magnifier for polymer collar wear check",
            ],
            [
                "Measured actuation torque window across 100 quarter-turn cycles (Nm)",
                "Static proof torque integrity at 1.50 Nm (zero slip/yield)",
                "Polymer valve-collar hex-corner rounding inspection after 100 cycles",
            ],
            [
                "Nominal valve actuation completes smoothly within 0.20 to 1.00 Nm window",
                "Withstands 1.50 Nm static proof load with zero permanent deformation",
                "Zero cam-out or polymer valve-collar stripping across 100 bench cycles",
            ],
            "n>=2 inert tool heads, 100 bench quarter-turn cycles + 3 static proofs",
        ),
        (
            "MET-19",
            "CAP-INC-05",
            "CAP05-PART-02",
            "irrigation_maintenance",
            "dimensional_gdt",
            "Flush-coupler port concentricity, sealing shoulder & retention clip slot metrology",
            [
                "Granite surface plate & calibrated micrometer / digital calipers",
                "Go/no-go ring & plug gauges (12 mm port, 14 mm clip class)",
                "Visual thread/bayonet lug inspection gauge",
            ],
            [
                "Sealing shoulder Datum A flatness (mm)",
                "Flush-coupler outer diameter & coaxiality (mm)",
                "Line-retention clip slot clearance (mm) and coupon dry mass (kg)",
            ],
            [
                "Sealing shoulder flatness <= 0.15 mm",
                "Coupler port OD 12 +/- 0.18 mm; bayonet lugs engage master receiver smoothly",
                "Retention clip slot 14 +/- 0.25 mm; measured part_mass_kg logged",
            ],
            "n>=3 inert additive couplers & clips, 3 repeat measurements per feature",
        ),
        (
            "MET-20",
            "CAP-INC-05",
            "CAP05-PART-02",
            "irrigation_maintenance",
            "inert_pressure_and_pull_retention",
            "200 kPa inert cold-water line-flush pressure hold & 20 N clip pull-out check",
            [
                "Inert cold-water bench flush manifold with calibrated 0-300 kPa gauge",
                "14 mm OD polymer irrigation tubing bench sample",
                "Calibrated axial pull-force gauge (0-50 N)",
            ],
            [
                "Inert water pressure stability at 200 kPa gauge over 15 min (kPa)",
                "Manifold line-retention clip axial pull-out resistance across 25 cycles (N)",
                "Bayonet collar seating security under cyclic water pulse",
            ],
            [
                "Zero visible drip/spray and <= 3 kPa drop over 15 min at 200 kPa gauge",
                "Retention clips sustain >= 20 N axial pull without tubing pop-out across 25 cycles",
                "Strictly inert cold water on test bench (sterile_fluid_path=false)",
            ],
            "n>=3 inert couplers & clips, 15-min hydrostatic hold + 25 retention cycles",
        ),
    ]

    result: list[dict[str, Any]] = []
    for (
        test_id,
        inc_id,
        part_id,
        skill_id,
        category,
        title,
        fixtures,
        params,
        criteria,
        sampling,
    ) in specs:
        result.append(
            {
                "test_id": test_id,
                "increment_id": inc_id,
                "part_id": part_id,
                "target_skill_id": skill_id,
                "category": category,
                "title": title,
                "test_article_scope": "inert_bench_coupon_only",
                "fixture_and_gauges": fixtures,
                "measured_parameters": params,
                "acceptance_criteria": criteria,
                "required_sample_size_and_cycles": sampling,
                "required_mass_recording": True,
                "execution_status": "not_executed_blocked_pending_stage0_release",
                "passed": False,
                "sterile_or_live_tissue_involved": False,
                "progression_gate_target": (
                    "Required pass on inert test article before Stage-2 whole-body "
                    "URDF/IK simulation & R1 progression review"
                ),
            }
        )
    return result


def _parse_nonneg_csv(raw: str, field: str) -> Decimal:
    text = raw.strip()
    if not text:
        raise TaskContractError(f"empty decimal value for {field}")
    try:
        return parse_nonneg_decimal_str(text)
    except ValueError as exc:
        raise TaskContractError(f"invalid non-negative decimal for {field}: {raw!r}") from exc


def _parse_signed_csv(raw: str, field: str) -> Decimal:
    text = raw.strip()
    if not text:
        raise TaskContractError(f"empty signed decimal value for {field}")
    try:
        return parse_signed_decimal_str(text)
    except ValueError as exc:
        raise TaskContractError(f"invalid signed decimal for {field}: {raw!r}") from exc


def _parse_bool_csv(raw: str, field: str) -> bool:
    text = raw.strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise TaskContractError(f"expected boolean true/false for {field}, got {raw!r}")


def _verify_file_pin(
    path: Path,
    label: str,
    expected_bytes: int | None,
    expected_sha256: str | None,
    *,
    verify_pin: bool = True,
) -> tuple[bytes, str]:
    if not path.is_file():
        raise TaskContractError(f"missing {label}: {path}")
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    if verify_pin:
        if expected_bytes is not None and len(raw) != expected_bytes:
            raise TaskContractError(
                f"{label} byte-size mismatch: expected {expected_bytes}, got {len(raw)}"
            )
        if expected_sha256 is not None and digest != expected_sha256:
            raise TaskContractError(
                f"{label} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
            )
    return raw, digest


def verify_vendored_hub_phase3_v7_csvs(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    counterfactual_csv_path: Path | None = None,
    skill_gaps_csv_path: Path | None = None,
    verify_pin: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify byte sizes and SHA-256 digests of vendored Hub Phase-3 settlement-007 CSVs."""
    root = Path(repo_root).resolve()
    specs = (
        (
            "counterfactual_cap_inc_csv",
            counterfactual_csv_path or (root / DEFAULT_COUNTERFACTUAL_V7_CSV_RELPATH),
            DEFAULT_COUNTERFACTUAL_V7_CSV_RELPATH,
            PINNED_COUNTERFACTUAL_V7_CSV_BYTES,
            PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
        ),
        (
            "humanoid_skill_gaps_csv",
            skill_gaps_csv_path or (root / DEFAULT_SKILL_GAPS_V7_CSV_RELPATH),
            DEFAULT_SKILL_GAPS_V7_CSV_RELPATH,
            PINNED_SKILL_GAPS_V7_CSV_BYTES,
            PINNED_SKILL_GAPS_V7_CSV_SHA256,
        ),
    )
    out: dict[str, dict[str, Any]] = {}
    for key, path, relpath, exp_bytes, exp_sha in specs:
        raw, digest = _verify_file_pin(
            Path(path),
            f"vendored Hub Phase-3 {relpath}",
            exp_bytes,
            exp_sha,
            verify_pin=verify_pin,
        )
        out[key] = {
            "relpath": relpath,
            "bytes": len(raw),
            "sha256": digest,
        }
    return out


def _parse_counterfactual_v7(
    path: Path,
    declared_sites: list[str],
    *,
    verify_pin: bool = True,
) -> tuple[dict[str, dict[str, dict[str, Any]]], bytes, str]:
    raw, digest = _verify_file_pin(
        path,
        "counterfactual-cap-inc.csv",
        PINNED_COUNTERFACTUAL_V7_CSV_BYTES,
        PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
        verify_pin=verify_pin,
    )
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if tuple(reader.fieldnames or ()) != COUNTERFACTUAL_V6_CSV_COLUMNS:
        raise TaskContractError(
            "counterfactual-cap-inc.csv columns mismatch expected settlement-007 header"
        )
    by_scenario: dict[str, dict[str, dict[str, Any]]] = {}
    expected_keys = set(declared_sites) | {"PORTFOLIO_TOTAL"}
    for row in reader:
        sc = row["scenario_name"].strip()
        sid = row["site_id"].strip()
        if sc not in COUNTERFACTUAL_V6_SCENARIO_ORDER:
            raise TaskContractError(f"unexpected counterfactual scenario {sc!r}")
        if sid not in expected_keys:
            raise TaskContractError(f"unexpected counterfactual site_id {sid!r}")
        if row["primary_tie_break_mode"].strip() != PRIMARY_TIE_BREAK_MODE:
            raise TaskContractError(
                f"counterfactual {sc}/{sid}: primary_tie_break_mode must be "
                f"{PRIMARY_TIE_BREAK_MODE!r}"
            )
        if not _parse_bool_csv(row["counterfactual_simulation_only"], "counterfactual_simulation_only"):
            raise TaskContractError(f"counterfactual {sc}/{sid}: counterfactual_simulation_only must be true")
        if row["readiness"].strip() != HUMANOID_READINESS:
            raise TaskContractError(f"counterfactual {sc}/{sid}: readiness must be 'R0'")
        if _parse_bool_csv(row["physical_operation_authorized"], "physical_operation_authorized"):
            raise TaskContractError(f"counterfactual {sc}/{sid}: physical_operation_authorized must be false")
        if _parse_bool_csv(row["sterile_fluid_path"], "sterile_fluid_path"):
            raise TaskContractError(f"counterfactual {sc}/{sid}: sterile_fluid_path must be false")
        if row["gates_status"].strip() != "BG-001..015 UNRESOLVED":
            raise TaskContractError(f"counterfactual {sc}/{sid}: gates_status must be 'BG-001..015 UNRESOLVED'")

        sat_raw = row["humanoid_saturated"].strip()
        sat_val: bool | int = int(sat_raw) if sid == "PORTFOLIO_TOTAL" else _parse_bool_csv(sat_raw, "humanoid_saturated")

        parsed = {
            "scenario_name": sc,
            "site_id": sid,
            "tier": row["tier"].strip(),
            "total_demand_hours": _parse_nonneg_csv(row["total_demand_hours"], f"{sc}.{sid}.total_demand_hours"),
            "automated_hours": _parse_nonneg_csv(row["automated_hours"], f"{sc}.{sid}.automated_hours"),
            "crew_hours": _parse_nonneg_csv(row["crew_hours"], f"{sc}.{sid}.crew_hours"),
            "unallocated_hours": _parse_nonneg_csv(row["unallocated_hours"], f"{sc}.{sid}.unallocated_hours"),
            "s2_or_lower_crew_and_unallocated_hours": _parse_nonneg_csv(
                row["s2_or_lower_crew_and_unallocated_hours"], f"{sc}.{sid}.s2_or_lower"
            ),
            "s3_crew_hours": _parse_nonneg_csv(row["s3_crew_hours"], f"{sc}.{sid}.s3_crew_hours"),
            "automation_fraction": _parse_nonneg_csv(row["automation_fraction"], f"{sc}.{sid}.automation_fraction"),
            "humanoid_capacity_hours": _parse_nonneg_csv(row["humanoid_capacity_hours"], f"{sc}.{sid}.humanoid_cap"),
            "humanoid_added_capacity_hours_vs_baseline": _parse_nonneg_csv(
                row["humanoid_added_capacity_hours_vs_baseline"], f"{sc}.{sid}.humanoid_added"
            ),
            "humanoid_allocated_hours": _parse_nonneg_csv(
                row["humanoid_allocated_hours"], f"{sc}.{sid}.humanoid_alloc"
            ),
            "humanoid_remaining_hours": _parse_nonneg_csv(
                row["humanoid_remaining_hours"], f"{sc}.{sid}.humanoid_rem"
            ),
            "humanoid_saturated": sat_val,
            "fabrication_bay_allocated_hours": _parse_nonneg_csv(
                row["fabrication_bay_allocated_hours"], f"{sc}.{sid}.fab_bay_alloc"
            ),
            "pocket_pal_capacity_charging_kwh_per_week": _parse_nonneg_csv(
                row["pocket_pal_capacity_charging_kwh_per_week"], f"{sc}.{sid}.pp_cap_kwh"
            ),
            "pocket_pal_allocated_charging_kwh_per_week": _parse_nonneg_csv(
                row["pocket_pal_allocated_charging_kwh_per_week"], f"{sc}.{sid}.pp_alloc_kwh"
            ),
            "crew_hours_freed_vs_baseline": _parse_nonneg_csv(
                row["crew_hours_freed_vs_baseline"], f"{sc}.{sid}.crew_freed"
            ),
            "legacy_standard_humanoid_allocated_hours": _parse_nonneg_csv(
                row["legacy_standard_humanoid_allocated_hours"], f"{sc}.{sid}.legacy_hum"
            ),
            "legacy_standard_fabrication_bay_allocated_hours": _parse_nonneg_csv(
                row["legacy_standard_fabrication_bay_allocated_hours"], f"{sc}.{sid}.legacy_fab"
            ),
            "legacy_standard_pocket_pal_allocated_charging_kwh_per_week": _parse_nonneg_csv(
                row["legacy_standard_pocket_pal_allocated_charging_kwh_per_week"],
                f"{sc}.{sid}.legacy_pp_kwh",
            ),
            "charging_saved_vs_legacy_standard_kwh_per_week": _parse_signed_csv(
                row["charging_saved_vs_legacy_standard_kwh_per_week"],
                f"{sc}.{sid}.charging_saved",
            ),
            "crew_delta_vs_legacy_standard_hours": _parse_signed_csv(
                row["crew_delta_vs_legacy_standard_hours"], f"{sc}.{sid}.crew_delta"
            ),
        }
        sc_bucket = by_scenario.setdefault(sc, {})
        if sid in sc_bucket:
            raise TaskContractError(f"duplicate counterfactual row {sc}/{sid}")
        sc_bucket[sid] = parsed

    if set(by_scenario) != set(COUNTERFACTUAL_V6_SCENARIO_ORDER):
        raise TaskContractError("counterfactual-cap-inc.csv missing required scenario set")
    for sc in COUNTERFACTUAL_V6_SCENARIO_ORDER:
        if set(by_scenario[sc]) != expected_keys:
            raise TaskContractError(f"counterfactual scenario {sc} site set mismatch")
    return by_scenario, raw, digest


def _parse_skill_gaps_v7(
    path: Path,
    *,
    verify_pin: bool = True,
) -> tuple[list[dict[str, Any]], bytes, str]:
    raw, digest = _verify_file_pin(
        path,
        "humanoid-skill-gaps.csv",
        PINNED_SKILL_GAPS_V7_CSV_BYTES,
        PINNED_SKILL_GAPS_V7_CSV_SHA256,
        verify_pin=verify_pin,
    )
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if tuple(reader.fieldnames or ()) != SKILL_GAPS_V7_CSV_COLUMNS:
        raise TaskContractError("humanoid-skill-gaps.csv columns mismatch expected header")
    rows: list[dict[str, Any]] = []
    for row in reader:
        rank = int(row["rank"].strip())
        skill_id = row["skill_id"].strip()
        if skill_id not in SKILL_TO_CAP_INC:
            raise TaskContractError(f"unexpected humanoid skill gap {skill_id!r}")
        hours = _parse_nonneg_csv(
            row["crew_and_unallocated_hours_per_week"], f"skill_gap.{skill_id}.hours"
        )
        sites = [s.strip() for s in row["sites"].split(";") if s.strip()]
        task_ids = [t.strip() for t in row["task_ids"].split(";") if t.strip()]
        longevity_ids = [t.strip() for t in row["longevity_linked_task_ids"].split(";") if t.strip()]
        site_count = int(row["site_count"].strip())
        task_count = int(row["task_count"].strip())
        longevity_count = int(row["longevity_linked_task_count"].strip())
        if len(sites) != site_count or len(task_ids) != task_count or len(longevity_ids) != longevity_count:
            raise TaskContractError(f"skill gap count mismatch for {skill_id}")
        rows.append(
            {
                "rank": rank,
                "skill_id": skill_id,
                "mapped_increment_id": SKILL_TO_CAP_INC[skill_id],
                "crew_and_unallocated_hours_per_week": fmt_decimal(hours),
                "site_count": site_count,
                "sites": sites,
                "task_count": task_count,
                "task_ids": task_ids,
                "longevity_linked_task_count": longevity_count,
                "longevity_linked_task_ids": longevity_ids,
            }
        )
    if len(rows) != len(SKILL_TO_CAP_INC):
        raise TaskContractError(f"expected {len(SKILL_TO_CAP_INC)} skill gap rows, got {len(rows)}")
    if [r["rank"] for r in rows] != [1, 2, 3, 4]:
        raise TaskContractError("humanoid-skill-gaps.csv ranks must be 1..4")
    return rows, raw, digest


def _scan_forbidden_host_paths(obj: Any, path_prefix: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        for forbidden in _FORBIDDEN_HOST_SUBSTRINGS:
            if forbidden in obj:
                hits.append(f"{path_prefix} contains forbidden host path substring")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_scan_forbidden_host_paths(k, f"{path_prefix}.{k}"))
            hits.extend(_scan_forbidden_host_paths(v, f"{path_prefix}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_scan_forbidden_host_paths(item, f"{path_prefix}[{idx}]"))
    return hits


def build_stage0_stage1_envelope_spec(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    counterfactual_csv_path: Path | None = None,
    skill_gaps_csv_path: Path | None = None,
    scenario_path: Path | None = None,
    contribution_path: Path | None = None,
    capability_roadmap_path: Path | None = None,
    settlement_006_audit_path: Path | None = None,
    profile_path: Path | None = None,
    readiness_check_path: Path | None = None,
    sweep_report_path: Path | None = None,
    verify_pins: bool = True,
) -> dict[str, Any]:
    """Build and validate the canonical settlement-007 Phase 4.3 Stage-0 -> Stage-1 spec."""
    root = Path(repo_root).resolve()
    cf_path = Path(counterfactual_csv_path) if counterfactual_csv_path is not None else root / DEFAULT_COUNTERFACTUAL_V7_CSV_RELPATH
    gaps_path = Path(skill_gaps_csv_path) if skill_gaps_csv_path is not None else root / DEFAULT_SKILL_GAPS_V7_CSV_RELPATH
    scen_path = Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_V7_RELPATH
    contrib_path = Path(contribution_path) if contribution_path is not None else root / DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH
    roadmap_path = Path(capability_roadmap_path) if capability_roadmap_path is not None else root / DEFAULT_CAPABILITY_ROADMAP_RELPATH
    audit6_path = Path(settlement_006_audit_path) if settlement_006_audit_path is not None else root / DEFAULT_SETTLEMENT_006_AUDIT_RELPATH
    prof_path = Path(profile_path) if profile_path is not None else root / DEFAULT_PROFILE_RELPATH
    ready_path = Path(readiness_check_path) if readiness_check_path is not None else root / DEFAULT_READINESS_CHECK_RELPATH
    sweep_path = Path(sweep_report_path) if sweep_report_path is not None else root / DEFAULT_SWEEP_REPORT_RELPATH

    # 1. Verify frozen settlement-007 contract, scenario, and Phase-2 contribution.
    contract_bytes, contract_sha = verify_vendored_contract_v7(
        repo_root=root, verify_pin=verify_pins
    )
    scenario, scenario_bytes, scenario_sha = verify_vendored_scenario_v7(
        repo_root=root, scenario_path=scen_path, verify_pin=verify_pins
    )
    if (
        scenario.get("schema") != SCENARIO_V7_SCHEMA
        or scenario.get("scenario_id") != EXPECTED_SCENARIO_V7_ID
    ):
        raise TaskContractError(f"invalid settlement-007 scenario at {scen_path}")

    contrib_raw, contrib_sha = _verify_file_pin(
        contrib_path,
        DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH,
        PINNED_CONTRIBUTION_V7_BYTES,
        PINNED_CONTRIBUTION_V7_SHA256,
        verify_pin=verify_pins,
    )
    contrib_obj, _ = load_strict_json(contrib_path)
    contrib_errors = validate_contribution(
        contrib_obj, scenario, scenario_sha, repo_root=root, raise_on_error=False
    )
    if contrib_errors:
        raise TaskContractError(
            "invalid frozen Phase-2 operations-contribution.json: " + "; ".join(contrib_errors)
        )

    # 2. Load and validate local frozen references (capability roadmap, s6 audit, profile, readiness, sweep).
    roadmap, roadmap_sha = _load_json_object(roadmap_path, "settlement-003 capability roadmap")
    roadmap_bytes = len(roadmap_path.read_bytes())
    roadmap_errors = validate_capability_roadmap(roadmap)
    if roadmap_errors:
        raise TaskContractError("invalid capability-roadmap.json: " + "; ".join(roadmap_errors))

    audit6_raw, audit6_sha = _verify_file_pin(
        audit6_path,
        DEFAULT_SETTLEMENT_006_AUDIT_RELPATH,
        PINNED_AUDIT_V6_BYTES,
        PINNED_AUDIT_V6_SHA256,
        verify_pin=verify_pins,
    )
    audit6_obj, _ = load_strict_json(audit6_path)
    if audit6_obj.get("cap_inc_r0_readiness_checklist", {}).get("active_part_count") != EXPECTED_ACTIVE_PART_COUNT:
        raise TaskContractError("settlement-006 audit checklist active_part_count mismatch")

    profile, profile_sha = _load_json_object(prof_path, "Pocket Pal robot profile")
    profile_bytes = len(prof_path.read_bytes())
    _validate_pocket_pal_profile(profile)

    readiness_check, readiness_sha = _load_json_object(ready_path, "Pocket Pal readiness check")
    readiness_bytes = len(ready_path.read_bytes())
    ev_pins = readiness_check.get("evidence", {})
    if ev_pins.get("pocket_pal_config", {}).get("sha256") != PINNED_POCKET_PAL_CONFIG_SHA256:
        raise TaskContractError("pocket-pal-readiness-check.json pocket_pal_config pin mismatch")
    if ev_pins.get("hardware_reference", {}).get("sha256") != PINNED_HARDWARE_REFERENCE_SHA256:
        raise TaskContractError("pocket-pal-readiness-check.json hardware_reference pin mismatch")

    sweep_report, sweep_sha = _load_json_object(sweep_path, "inert transfer sweep report")
    sweep_bytes = len(sweep_path.read_bytes())
    if sweep_report.get("checked_poses") != 0:
        raise TaskContractError("inert-transfer-sweep-report.json checked_poses must be 0")
    sweep_grid = sweep_report.get("grid", {})
    sweep_reaches = [fmt_decimal(Decimal(str(v))) for v in sweep_grid.get("reach_m", [])]
    sweep_payloads = [fmt_decimal(Decimal(str(v))) for v in sweep_grid.get("payload_kg", [])]

    declared_sites = [site["site_id"] for site in scenario["sites"]]

    # 3. Parse and cross-verify vendored Hub Phase-3 settlement-007 CSVs.
    counterfactual, cf_raw, cf_sha = _parse_counterfactual_v7(
        cf_path, declared_sites, verify_pin=verify_pins
    )
    skill_gaps, gaps_raw, gaps_sha = _parse_skill_gaps_v7(
        gaps_path, verify_pin=verify_pins
    )

    non_disjoint_gap_sum = sum(
        (parse_nonneg_decimal_str(g["crew_and_unallocated_hours_per_week"]) for g in skill_gaps),
        ZERO,
    )
    if non_disjoint_gap_sum != EXPECTED_NON_DISJOINT_GAP_SUM_HOURS:
        raise TaskContractError(
            f"expected non-disjoint skill gap sum {EXPECTED_NON_DISJOINT_GAP_SUM_HOURS}, "
            f"got {non_disjoint_gap_sum}"
        )

    cf_base = counterfactual["baseline_r0"]
    cf_targ = counterfactual["post_cap_inc_targeted_fleet_relief"]
    cf_full = counterfactual["post_cap_inc_full_fleet_relief"]

    unique_s2_ceiling = cf_base["PORTFOLIO_TOTAL"]["s2_or_lower_crew_and_unallocated_hours"]
    if unique_s2_ceiling != EXPECTED_UNIQUE_S2_GAP_CEILING_HOURS:
        raise TaskContractError(
            f"expected unique <=S2 gap ceiling {EXPECTED_UNIQUE_S2_GAP_CEILING_HOURS}, "
            f"got {unique_s2_ceiling}"
        )

    baseline_fab_invariant = cf_base["PORTFOLIO_TOTAL"]["fabrication_bay_allocated_hours"]
    if baseline_fab_invariant != EXPECTED_FAB_BAY_INVARIANT_HOURS:
        raise TaskContractError(
            f"expected baseline fabrication_bay {EXPECTED_FAB_BAY_INVARIANT_HOURS}, "
            f"got {baseline_fab_invariant}"
        )

    counterfactual_summary_rows: list[dict[str, Any]] = []
    charging_saved_seq: list[Decimal] = []
    for sc_name in COUNTERFACTUAL_V6_SCENARIO_ORDER:
        sc_rows = counterfactual[sc_name]
        tot = sc_rows["PORTFOLIO_TOTAL"]
        for site_id in declared_sites:
            if sc_rows[site_id]["crew_delta_vs_legacy_standard_hours"] != ZERO:
                raise TaskContractError(f"{sc_name}/{site_id}: crew_delta_vs_legacy_standard != 0")
            if (
                sc_rows[site_id]["fabrication_bay_allocated_hours"]
                != cf_base[site_id]["fabrication_bay_allocated_hours"]
            ):
                raise TaskContractError(f"{sc_name}/{site_id}: primary fabrication_bay displaced")
        if tot["crew_delta_vs_legacy_standard_hours"] != ZERO:
            raise TaskContractError(f"{sc_name}/PORTFOLIO_TOTAL: crew_delta_vs_legacy_standard != 0")
        if tot["fabrication_bay_allocated_hours"] != baseline_fab_invariant:
            raise TaskContractError(f"{sc_name}/PORTFOLIO_TOTAL: fabrication_bay displaced")

        saved_kwh = tot["charging_saved_vs_legacy_standard_kwh_per_week"]
        expected_saved = (
            tot["legacy_standard_pocket_pal_allocated_charging_kwh_per_week"]
            - tot["pocket_pal_allocated_charging_kwh_per_week"]
        )
        if saved_kwh != expected_saved:
            raise TaskContractError(f"{sc_name}: charging_saved mismatch ({saved_kwh} != {expected_saved})")
        charging_saved_seq.append(saved_kwh)

        counterfactual_summary_rows.append(
            {
                "scenario_name": sc_name,
                "primary_tie_break_mode": PRIMARY_TIE_BREAK_MODE,
                "total_demand_hours": fmt_decimal(tot["total_demand_hours"]),
                "automated_hours": fmt_decimal(tot["automated_hours"]),
                "crew_hours": fmt_decimal(tot["crew_hours"]),
                "s2_or_lower_residual_hours": fmt_decimal(tot["s2_or_lower_crew_and_unallocated_hours"]),
                "s3_crew_hours": fmt_decimal(tot["s3_crew_hours"]),
                "humanoid_capacity_hours": fmt_decimal(tot["humanoid_capacity_hours"]),
                "humanoid_allocated_hours": fmt_decimal(tot["humanoid_allocated_hours"]),
                "fabrication_bay_allocated_hours": fmt_decimal(tot["fabrication_bay_allocated_hours"]),
                "fabrication_bay_to_humanoid_displacement_hours": "0",
                "pocket_pal_capacity_charging_kwh_per_week": fmt_decimal(
                    tot["pocket_pal_capacity_charging_kwh_per_week"]
                ),
                "pocket_pal_allocated_charging_kwh_per_week": fmt_decimal(
                    tot["pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "legacy_standard_humanoid_allocated_hours": fmt_decimal(
                    tot["legacy_standard_humanoid_allocated_hours"]
                ),
                "legacy_standard_fabrication_bay_allocated_hours": fmt_decimal(
                    tot["legacy_standard_fabrication_bay_allocated_hours"]
                ),
                "legacy_standard_pocket_pal_allocated_charging_kwh_per_week": fmt_decimal(
                    tot["legacy_standard_pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "charging_saved_vs_legacy_standard_kwh_per_week": fmt_decimal(saved_kwh),
                "crew_delta_vs_legacy_standard_hours": fmt_decimal(tot["crew_delta_vs_legacy_standard_hours"]),
                "saturated_site_count": int(tot["humanoid_saturated"]),
            }
        )

    if tuple(charging_saved_seq) != EXPECTED_CHARGING_SAVED_SEQUENCE:
        raise TaskContractError(
            f"expected charging saved sequence {EXPECTED_CHARGING_SAVED_SEQUENCE!r}, "
            f"got {charging_saved_seq!r}"
        )
    if (
        cf_targ["PORTFOLIO_TOTAL"]["humanoid_allocated_hours"] != EXPECTED_HUMANOID_TARGETED_FULL_HOURS
        or cf_full["PORTFOLIO_TOTAL"]["humanoid_allocated_hours"] != EXPECTED_HUMANOID_TARGETED_FULL_HOURS
    ):
        raise TaskContractError("targeted and full relief humanoid allocated hours must both be 295.5")

    targeted_vs_full_cap_saved = (
        cf_full["PORTFOLIO_TOTAL"]["pocket_pal_capacity_charging_kwh_per_week"]
        - cf_targ["PORTFOLIO_TOTAL"]["pocket_pal_capacity_charging_kwh_per_week"]
    )
    if targeted_vs_full_cap_saved != EXPECTED_TARGETED_VS_FULL_CAP_CHARGING_SAVED_KWH:
        raise TaskContractError(
            f"expected targeted-vs-full capacity charging savings "
            f"{EXPECTED_TARGETED_VS_FULL_CAP_CHARGING_SAVED_KWH}, got {targeted_vs_full_cap_saved}"
        )

    # 4. Build 4 CAP-INC group summaries and 10-part Stage-0 parametric GD&T specifications.
    roadmap_inc_by_id = {inc["increment_id"]: inc for inc in roadmap["capability_increments"]}
    gap_by_inc = {g["mapped_increment_id"]: g for g in skill_gaps}
    gdt_by_part = _part_gdt_specs()
    metrology_tests = _stage1_metrology_test_cases()
    tests_by_part: dict[str, list[str]] = {}
    for tc in metrology_tests:
        tests_by_part.setdefault(tc["part_id"], []).append(tc["test_id"])

    cap_inc_groups: list[dict[str, Any]] = []
    part_specs: list[dict[str, Any]] = []
    oce_7_fab_total = ZERO
    deep_space_kit_total = ZERO
    total_feature_tolerances = 0

    for inc_id in ACTIVE_CAP_INC_IDS:
        inc = roadmap_inc_by_id[inc_id]
        inc_skill = inc["target_skills"][0]
        inc_sites = list(inc["sites"])
        inc_h_per_site = parse_nonneg_decimal_str(inc["fabrication_bay_hours_per_site"])
        inc_total_h = parse_nonneg_decimal_str(inc["total_fabrication_bay_hours"])
        if inc_h_per_site * Decimal(len(inc_sites)) != inc_total_h:
            raise TaskContractError(f"{inc_id} fabrication hour total mismatch")
        if not set(inc_sites).issubset(set(OCE_SUPPORTED_7_SITES)):
            raise TaskContractError(f"{inc_id} sites outside OCE_SUPPORTED_7_SITES")
        oce_7_fab_total += inc_total_h
        deep_space_kit_total += inc_h_per_site

        inc_parts = list(inc["required_fabricated_parts"])
        gap_info = gap_by_inc[inc_id]
        group_part_ids: list[str] = []
        group_test_ids: list[str] = []

        for part in inc_parts:
            part_id = part["part_id"]
            if part_id not in gdt_by_part:
                raise TaskContractError(f"missing Stage-0 GD&T specification for {part_id}")
            if part.get("part_mass_kg") is not None:
                raise TaskContractError(f"{part_id}: part_mass_kg in capability-roadmap must be null")
            gdt = gdt_by_part[part_id]
            if gdt["material_class_constraints"]["process_route"] != part["process"]:
                raise TaskContractError(f"{part_id}: process_route mismatch with capability-roadmap")
            if gdt["stage1_test_ids"] != tests_by_part.get(part_id, []):
                raise TaskContractError(f"{part_id}: stage1_test_ids mismatch with metrology matrix")

            h_unit = parse_nonneg_decimal_str(part["fabrication_bay_hours_per_unit"])
            u_site = int(part["units_per_site"])
            h_site = h_unit * Decimal(u_site)
            total_feature_tolerances += len(gdt["feature_tolerances"])
            group_part_ids.append(part_id)
            group_test_ids.extend(gdt["stage1_test_ids"])

            part_specs.append(
                {
                    "part_id": part_id,
                    "increment_id": inc_id,
                    "target_skill_id": inc_skill,
                    "description": part["description"],
                    "process": part["process"],
                    "oce_fab_schedule_slot_category": part["oce_fab_schedule_slot_category"],
                    "units_per_site": u_site,
                    "fabrication_bay_hours_per_unit": fmt_decimal(h_unit),
                    "fabrication_bay_hours_per_site": fmt_decimal(h_site),
                    "oce_7_site_count": len(inc_sites),
                    "oce_7_site_total_fab_hours": fmt_decimal(h_site * Decimal(len(inc_sites))),
                    "deep_space_kit_fab_hours": fmt_decimal(h_site),
                    "part_mass_kg": None,
                    "part_mass_status": "not_assessed_pending_released_cad_and_scale_weighing",
                    "readiness_level": HUMANOID_READINESS,
                    "checked_poses": 0,
                    "sterile_fluid_path": False,
                    "physical_fabrication_authorized": False,
                    "physical_operation_authorized": False,
                    "clinical_or_live_tissue_authorized": False,
                    "manufacturing_release": False,
                    "fabrication_release": False,
                    "eligible_for_fabrication": False,
                    "simulation_only": True,
                    "human_review_required": True,
                    "stage_0_status": "parametric_concept_spec_unreleased",
                    "stage_0_passed": False,
                    "stage_1_status": "blocked_pending_stage0_signoff_and_inert_coupon",
                    "stage_1_passed": False,
                    "datum_reference_frame": gdt["datum_reference_frame"],
                    "feature_tolerances": gdt["feature_tolerances"],
                    "interface_and_fastener_clearances": gdt["interface_and_fastener_clearances"],
                    "material_class_constraints": gdt["material_class_constraints"],
                    "stage1_test_ids": list(gdt["stage1_test_ids"]),
                }
            )

        cap_inc_groups.append(
            {
                "increment_id": inc_id,
                "target_skill_id": inc_skill,
                "title": inc["title"],
                "settlement_007_gap_rank": gap_info["rank"],
                "settlement_007_gap_hours_per_week": gap_info["crew_and_unallocated_hours_per_week"],
                "settlement_007_gap_site_count": gap_info["site_count"],
                "settlement_007_gap_task_ids": list(gap_info["task_ids"]),
                "oce_target_sites": inc_sites,
                "oce_target_site_count": len(inc_sites),
                "fab_hours_per_site": fmt_decimal(inc_h_per_site),
                "oce_7_site_total_fab_hours": fmt_decimal(inc_total_h),
                "deep_space_kit_fab_hours": fmt_decimal(inc_h_per_site),
                "full_8_site_total_fab_hours": fmt_decimal(inc_total_h + inc_h_per_site),
                "part_count": len(group_part_ids),
                "part_ids": group_part_ids,
                "stage1_test_count": len(group_test_ids),
                "stage1_test_ids": group_test_ids,
                "readiness_level": HUMANOID_READINESS,
                "checked_poses": 0,
                "all_part_masses_null": True,
                "sterile_fluid_path": False,
                "physical_fabrication_authorized": False,
                "physical_operation_authorized": False,
                "clinical_or_live_tissue_authorized": False,
            }
        )

    if len(part_specs) != EXPECTED_ACTIVE_PART_COUNT:
        raise TaskContractError(f"expected {EXPECTED_ACTIVE_PART_COUNT} parts, got {len(part_specs)}")
    if tuple(p["part_id"] for p in part_specs) != EXPECTED_PART_IDS:
        raise TaskContractError("part_specs ordering/IDs do not match canonical 10-part set")
    if oce_7_fab_total != EXPECTED_OCE_7_SITE_FAB_HOURS:
        raise TaskContractError(f"expected 7-site OCE fab total {EXPECTED_OCE_7_SITE_FAB_HOURS}, got {oce_7_fab_total}")
    if deep_space_kit_total != EXPECTED_DEEP_SPACE_KIT_FAB_HOURS:
        raise TaskContractError(f"expected deep-space kit fab total {EXPECTED_DEEP_SPACE_KIT_FAB_HOURS}, got {deep_space_kit_total}")
    if oce_7_fab_total + deep_space_kit_total != EXPECTED_FULL_8_SITE_FAB_HOURS:
        raise TaskContractError("8-site fab total mismatch")

    # 5. Compute analytical R0 kinematic workstation target envelope from nominal Pocket Pal dimensions.
    arm_link_sum_mm = POCKET_PAL_NOMINAL_MM["arm_upper_mm"] + POCKET_PAL_NOMINAL_MM["arm_lower_mm"]
    max_straight_arm_reach_mm = arm_link_sum_mm + POCKET_PAL_NOMINAL_MM["tool_offset_mm"]
    reach_dx = R0_REACH_BOX_MM["x_forward_max_mm"] - R0_REACH_BOX_MM["x_forward_min_mm"]
    reach_dy = R0_REACH_BOX_MM["y_lateral_max_mm"] - R0_REACH_BOX_MM["y_lateral_min_mm"]
    reach_dz = R0_REACH_BOX_MM["z_vertical_max_mm"] - R0_REACH_BOX_MM["z_vertical_min_mm"]
    reach_box_volume_liters = (reach_dx * reach_dy * reach_dz) / MILLION

    approach_corridors = [
        {
            "corridor_id": "CORR-CAP01-OPTICAL",
            "increment_id": "CAP-INC-01",
            "target_skill_id": "instrument_operation",
            "applicable_part_ids": ["CAP01-PART-01", "CAP01-PART-02", "CAP01-PART-03"],
            "approach_vector_frame": "+X front bench entry (160..390 mm) transitioning to -Z top-down cassette seating (Z=260..195 mm)",
            "entry_aperture_width_mm": "220",
            "entry_aperture_height_mm": "180",
            "approach_stroke_mm": "120",
            "minimum_obstacle_clearance_mm": "30",
            "tether_and_microgravity_anchoring_clearance_mm": "50",
            "ik_verified": False,
            "checked_poses": 0,
        },
        {
            "corridor_id": "CORR-CAP02-FLUID-INERT",
            "increment_id": "CAP-INC-02",
            "target_skill_id": "liquid_handling",
            "applicable_part_ids": ["CAP02-PART-01", "CAP02-PART-02", "CAP02-PART-03"],
            "approach_vector_frame": "+X axial manifold engagement over spill drip tray (X=180..400 mm, Z=200..420 mm)",
            "entry_aperture_width_mm": "240",
            "entry_aperture_height_mm": "220",
            "approach_stroke_mm": "140",
            "minimum_obstacle_clearance_mm": "35",
            "tether_and_microgravity_anchoring_clearance_mm": "50",
            "ik_verified": False,
            "checked_poses": 0,
        },
        {
            "corridor_id": "CORR-CAP03-CEA-TRAY",
            "increment_id": "CAP-INC-03",
            "target_skill_id": "planting_harvesting",
            "applicable_part_ids": ["CAP03-PART-01", "CAP03-PART-02"],
            "approach_vector_frame": "+X / +/-Y sweeping corridor along CEA grow-tray indexing rail (X=170..410 mm, Y=-240..+240 mm, Z=210..480 mm)",
            "entry_aperture_width_mm": "320",
            "entry_aperture_height_mm": "200",
            "approach_stroke_mm": "160",
            "minimum_obstacle_clearance_mm": "25",
            "tether_and_microgravity_anchoring_clearance_mm": "50",
            "ik_verified": False,
            "checked_poses": 0,
        },
        {
            "corridor_id": "CORR-CAP05-IRRIG-VALVE",
            "increment_id": "CAP-INC-05",
            "target_skill_id": "irrigation_maintenance",
            "applicable_part_ids": ["CAP05-PART-01", "CAP05-PART-02"],
            "approach_vector_frame": "+X constrained irrigation manifold aisle access with +/-90 deg wrist roll for quarter-turn valve collars (X=165..395 mm, Z=190..460 mm)",
            "entry_aperture_width_mm": "200",
            "entry_aperture_height_mm": "190",
            "approach_stroke_mm": "130",
            "minimum_obstacle_clearance_mm": "30",
            "tether_and_microgravity_anchoring_clearance_mm": "50",
            "ik_verified": False,
            "checked_poses": 0,
        },
    ]

    fixture_clearance_zones = [
        {
            "zone_id": "ZONE-WRIST-QUICKCHANGE",
            "purpose": "Radial swing and axial lock-collar envelope around conceptual ISO-31.5-class wrist interface",
            "applicable_part_ids": ["CAP01-PART-01", "CAP02-PART-01", "CAP03-PART-02", "CAP05-PART-01"],
            "clearance_radius_mm": "65",
            "axial_engagement_stroke_mm": "25",
            "static_keepout_margin_mm": "20",
            "verification_status": "analytical_r0_unverified",
        },
        {
            "zone_id": "ZONE-OPTICAL-STAGE-KEEP-OUT",
            "purpose": "Optical microscope objective turret and fragile slide-stage collision keep-out envelope",
            "applicable_part_ids": ["CAP01-PART-02", "CAP01-PART-03"],
            "vertical_clearance_min_mm": "30",
            "lateral_keepout_mm": "25",
            "static_keepout_margin_mm": "25",
            "verification_status": "analytical_r0_unverified",
        },
        {
            "zone_id": "ZONE-INERT-SPILL-CONTAINMENT",
            "purpose": "Secondary drip-tray catch perimeter and splash-isolation zone beneath inert water/dye manifold",
            "applicable_part_ids": ["CAP02-PART-01", "CAP02-PART-02", "CAP02-PART-03"],
            "catch_perimeter_margin_mm": "35",
            "vertical_splash_shield_mm": "80",
            "static_keepout_margin_mm": "35",
            "sterile_fluid_path": False,
            "verification_status": "analytical_r0_unverified",
        },
        {
            "zone_id": "ZONE-CEA-TRAY-AND-SHEAR-GUARD",
            "purpose": "CEA grow-tray rail clearance and spring-closed shear-blade guard keep-out zone",
            "applicable_part_ids": ["CAP03-PART-01", "CAP03-PART-02"],
            "rail_clearance_mm": "15",
            "pinch_and_guard_keepout_mm": "30",
            "static_keepout_margin_mm": "25",
            "verification_status": "analytical_r0_unverified",
        },
        {
            "zone_id": "ZONE-MICROGRAVITY-ANCHOR-AND-TETHER",
            "purpose": "Foot-restraint anchoring plate and safety-tether sweep clearance for orbital-station and deep-space-ship",
            "applicable_part_ids": list(EXPECTED_PART_IDS),
            "anchor_footprint_x_mm": "220",
            "anchor_footprint_y_mm": "260",
            "tether_sweep_clearance_mm": "50",
            "static_keepout_margin_mm": "50",
            "verification_status": "analytical_r0_unverified",
        },
    ]

    payload_class_bounds = {
        "compact_r0_end_effector_target_classes": [
            {
                "class_id": "CLASS-A-LIGHT-INSTRUMENT",
                "increment_id": "CAP-INC-01",
                "target_combined_tool_and_inert_payload_max_kg": "0.5",
                "measured_part_mass_kg": None,
                "payload_verified": False,
                "notes": "Target mass budget class for probe collar, optical cassette, and sensor shroud; actual masses remain null pending CAD/scale weighing.",
            },
            {
                "class_id": "CLASS-B-INERT-MANIFOLD",
                "increment_id": "CAP-INC-02",
                "target_combined_tool_and_inert_payload_max_kg": "1.2",
                "measured_part_mass_kg": None,
                "payload_verified": False,
                "notes": "Target mass budget class for machined coupler, dosing carriage, and inert water fill; sterile_fluid_path=false.",
            },
            {
                "class_id": "CLASS-C-COMPLIANT-HARVEST",
                "increment_id": "CAP-INC-03",
                "target_combined_tool_and_inert_payload_max_kg": "0.8",
                "measured_part_mass_kg": None,
                "payload_verified": False,
                "notes": "Target mass budget class for elastomer pads, guarded shear carrier, and inert crop surrogate.",
            },
            {
                "class_id": "CLASS-D-VALVE-WRENCH",
                "increment_id": "CAP-INC-05",
                "target_combined_tool_and_inert_payload_max_kg": "1",
                "measured_part_mass_kg": None,
                "payload_verified": False,
                "notes": "Target mass budget class for emitter wrench, valve-collar tool head, and flush-coupler adapter.",
            },
        ],
        "wrist_torque_envelope_nm": {
            "source_reference": f"{EXTERNAL_CAD_REPO}:{PINNED_POCKET_PAL_CONFIG_RELPATH}",
            "cap_seat_min_nm": fmt_decimal(POCKET_PAL_NOMINAL_TORQUE_NM["cap_seat_min_nm"]),
            "cap_target_torque_nm": fmt_decimal(POCKET_PAL_NOMINAL_TORQUE_NM["cap_target_torque_nm"]),
            "cap_stop_torque_nm": fmt_decimal(POCKET_PAL_NOMINAL_TORQUE_NM["cap_stop_torque_nm"]),
            "cap_reopen_limit_nm": fmt_decimal(POCKET_PAL_NOMINAL_TORQUE_NM["cap_reopen_limit_nm"]),
            "cap_damage_limit_nm": fmt_decimal(POCKET_PAL_NOMINAL_TORQUE_NM["cap_damage_limit_nm"]),
            "stage1_bench_wrench_static_proof_nm": "1.5",
            "torque_limiting_interlock_verified": False,
        },
        "symbolic_fleet_sweep_reference_only": {
            "source_artifact": DEFAULT_SWEEP_REPORT_RELPATH,
            "source_sha256": sweep_sha,
            "sweep_payload_kg_grid": sweep_payloads,
            "sweep_reach_m_grid": sweep_reaches,
            "scale_reconciliation_note": (
                "The symbolic fleet inert-transfer sweep spans 2-8 kg payloads and 0.4-0.8 m reaches. "
                "Compact Pocket Pal's nominal CAD geometry (360 mm arm link sum + 75 mm tool offset = 435 mm "
                "straight-arm maximum) covers only the 0.4 m reach cell from a single stance; 0.6-0.8 m racks "
                "and >1.2 kg payloads require base/rail repositioning or an updated Stage-2 full-scale URDF."
            ),
        },
    }

    document: dict[str, Any] = {
        "schema": STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "primary_tie_break_mode": PRIMARY_TIE_BREAK_MODE,
        "legacy_comparison_tie_break_mode": LEGACY_COMPARISON_TIE_BREAK_MODE,
        "generated_by": DEFAULT_GENERATED_BY_STAGE0_STAGE1,
        "disclaimer": (
            "AI-assisted personal hobby and learning Phase 4.3 engineering concept specification for "
            "humanoid-robotics (settlement-007; agent-run analysis pending owner review). Anchored to "
            "Hub Phase-3 allocation.json (976fc241f35805bfacd279aae05e3f08320effa78396085ef3cec16edd633e7f) "
            "and counterfactual-cap-inc.csv under primary stationary-first tie-break policy "
            "prefer_non_humanoid_stationary_first (0 h/wk fabrication_bay -> humanoid displacement, "
            "humanoid=295.5 h/wk across targeted/full relief, 65 / 0 / 6 / 102 kWh/wk Pocket Pal charging "
            "saved vs legacy standard). Specifies strictly analytical R0 Stage-0 parametric GD&T callouts "
            "for all 10 CAP-INC-01/02/03/05 parts, an analytical R0 kinematic workstation target envelope, "
            "and a 20-case Stage-1 inert bench-fixture metrology test matrix (MET-01..MET-20). Every "
            "increment and part remains locked at readiness_level=R0, checked_poses=0 (zero URDF/IK solver "
            "poses executed), part_mass_kg=null (zero fabricated CAD masses), sterile_fluid_path=false, "
            "physical_fabrication_authorized=false, physical_operation_authorized=false, "
            "clinical_or_live_tissue_authorized=false, manufacturing_release=false, "
            "fabrication_release=false, eligible_for_fabrication=false, simulation_only=true, "
            "human_review_required=true, physical_flight_ready=false, habitability_assessed=false, "
            "sustainability=not_assessed, and BG-001..015 UNRESOLVED. No physical robot, flight, "
            "fabrication, clinical, wet-lab, live-tissue, agronomic, habitation, or construction "
            "readiness is claimed."
        ),
        "boundaries": {
            "readiness_level": HUMANOID_READINESS,
            "current_readiness": HUMANOID_READINESS,
            "readiness": HUMANOID_READINESS,
            "checked_poses": 0,
            "ik_solver_executed": False,
            "urdf_poses_verified": False,
            "part_mass_kg_imputed": False,
            "all_part_masses_null": True,
            "sterile_fluid_path": False,
            "physical_fabrication_authorized": False,
            "physical_operation_authorized": False,
            "clinical_or_live_tissue_authorized": False,
            "manufacturing_release": False,
            "fabrication_release": False,
            "eligible_for_fabrication": False,
            "simulation_only": True,
            "analytical_concept_spec_only": True,
            "human_review_required": True,
            "physical_flight_ready": False,
            "habitability_assessed": False,
            "sustainability": "not_assessed",
            "bg_gates_status": "BG-001..015 UNRESOLVED",
            "gates_unresolved": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
            "synthetic": True,
        },
        "source_inputs": {
            "hub_phase3_reference": {
                "repo": HUB_REPO,
                "hub_commit": HUB_PHASE3_V7_COMMIT,
                "allocation_schema": HUB_PHASE3_ALLOCATION_V7_SCHEMA,
                "allocation_json_ref": HUB_PHASE3_ALLOCATION_V7_REF,
                "allocation_json_relpath": HUB_PHASE3_ALLOCATION_V7_RELPATH,
                "allocation_json_bytes": PINNED_HUB_ALLOCATION_V7_JSON_BYTES,
                "allocation_json_sha256": PINNED_HUB_ALLOCATION_V7_JSON_SHA256,
                "counterfactual_cap_inc_csv_ref": HUB_COUNTERFACTUAL_V7_REF,
                "counterfactual_cap_inc_csv_bytes": PINNED_COUNTERFACTUAL_V7_CSV_BYTES,
                "counterfactual_cap_inc_csv_sha256": PINNED_COUNTERFACTUAL_V7_CSV_SHA256,
                "humanoid_skill_gaps_csv_ref": HUB_SKILL_GAPS_V7_REF,
                "humanoid_skill_gaps_csv_bytes": PINNED_SKILL_GAPS_V7_CSV_BYTES,
                "humanoid_skill_gaps_csv_sha256": PINNED_SKILL_GAPS_V7_CSV_SHA256,
            },
            "vendored_hub_phase3_csvs": {
                "counterfactual_cap_inc_csv": {
                    "relpath": DEFAULT_COUNTERFACTUAL_V7_CSV_RELPATH,
                    "bytes": len(cf_raw),
                    "sha256": cf_sha,
                },
                "humanoid_skill_gaps_csv": {
                    "relpath": DEFAULT_SKILL_GAPS_V7_CSV_RELPATH,
                    "bytes": len(gaps_raw),
                    "sha256": gaps_sha,
                },
            },
            "local_frozen_inputs": {
                "scenario_v7": {
                    "relpath": DEFAULT_SCENARIO_V7_RELPATH,
                    "bytes": scenario_bytes,
                    "sha256": scenario_sha,
                },
                "contract_v7": {
                    "relpath": DEFAULT_CONTRACT_V7_RELPATH,
                    "bytes": contract_bytes,
                    "sha256": contract_sha,
                },
                "operations_contribution_v7": {
                    "relpath": DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH,
                    "bytes": len(contrib_raw),
                    "sha256": contrib_sha,
                    "frozen_phase2_untouched": True,
                },
                "capability_roadmap_v3": {
                    "relpath": DEFAULT_CAPABILITY_ROADMAP_RELPATH,
                    "bytes": roadmap_bytes,
                    "sha256": roadmap_sha,
                },
                "settlement_006_audit": {
                    "relpath": DEFAULT_SETTLEMENT_006_AUDIT_RELPATH,
                    "bytes": len(audit6_raw),
                    "sha256": audit6_sha,
                },
                "pocket_pal_profile": {
                    "relpath": DEFAULT_PROFILE_RELPATH,
                    "bytes": profile_bytes,
                    "sha256": profile_sha,
                },
                "pocket_pal_readiness_check": {
                    "relpath": DEFAULT_READINESS_CHECK_RELPATH,
                    "bytes": readiness_bytes,
                    "sha256": readiness_sha,
                },
                "inert_transfer_sweep_report": {
                    "relpath": DEFAULT_SWEEP_REPORT_RELPATH,
                    "bytes": sweep_bytes,
                    "sha256": sweep_sha,
                },
            },
            "external_cad_reference_pins": {
                "pocket_pal_config": {
                    "repo": EXTERNAL_CAD_REPO,
                    "relpath": PINNED_POCKET_PAL_CONFIG_RELPATH,
                    "ref": f"{EXTERNAL_CAD_REPO}:{PINNED_POCKET_PAL_CONFIG_RELPATH}",
                    "sha256": PINNED_POCKET_PAL_CONFIG_SHA256,
                    "status": "nominal_cad_concept_not_measured_hardware",
                },
                "hardware_reference": {
                    "repo": EXTERNAL_CAD_REPO,
                    "relpath": PINNED_HARDWARE_REFERENCE_RELPATH,
                    "ref": f"{EXTERNAL_CAD_REPO}:{PINNED_HARDWARE_REFERENCE_RELPATH}",
                    "sha256": PINNED_HARDWARE_REFERENCE_SHA256,
                    "status": "reference_only_unmeasured",
                },
            },
        },
        "hub_phase3_allocation_anchor": {
            "allocation_json_ref": HUB_PHASE3_ALLOCATION_V7_REF,
            "allocation_json_sha256": PINNED_HUB_ALLOCATION_V7_JSON_SHA256,
            "counterfactual_cap_inc_csv_ref": HUB_COUNTERFACTUAL_V7_REF,
            "counterfactual_cap_inc_csv_sha256": cf_sha,
            "humanoid_skill_gaps_csv_ref": HUB_SKILL_GAPS_V7_REF,
            "humanoid_skill_gaps_csv_sha256": gaps_sha,
            "primary_tie_break_mode": PRIMARY_TIE_BREAK_MODE,
            "legacy_comparison_tie_break_mode": LEGACY_COMPARISON_TIE_BREAK_MODE,
            "invariants": {
                "fabrication_bay_to_humanoid_displacement_hours_per_week": "0",
                "fabrication_bay_invariant_hours_per_week": fmt_decimal(baseline_fab_invariant),
                "humanoid_allocated_targeted_and_full_hours_per_week": fmt_decimal(
                    EXPECTED_HUMANOID_TARGETED_FULL_HOURS
                ),
                "pocket_pal_allocated_charging_targeted_and_full_kwh_per_week": fmt_decimal(
                    cf_targ["PORTFOLIO_TOTAL"]["pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "charging_saved_vs_legacy_standard_sequence_kwh_per_week": [
                    fmt_decimal(v) for v in charging_saved_seq
                ],
                "zero_crew_loss_vs_legacy_standard": True,
                "targeted_vs_full_capacity_charging_saved_kwh_per_week": fmt_decimal(
                    targeted_vs_full_cap_saved
                ),
                "unique_s2_and_below_gap_ceiling_hours_per_week": fmt_decimal(unique_s2_ceiling),
                "non_disjoint_gap_sum_hours_per_week": fmt_decimal(non_disjoint_gap_sum),
                "multi_skill_overlap_hours_per_week": fmt_decimal(
                    non_disjoint_gap_sum - unique_s2_ceiling
                ),
            },
            "counterfactual_scenarios": counterfactual_summary_rows,
            "ranked_skill_gaps": skill_gaps,
        },
        "stage0_parametric_gdt_specification": {
            "spec_scope": "strictly_analytical_r0_concept_specification_unreleased",
            "gdt_standard_reference": "ASME Y14.5-2018 / ISO 1101 analytical concept callouts",
            "active_increment_ids": list(ACTIVE_CAP_INC_IDS),
            "retired_increment_ids": list(RETIRED_CAP_INC_IDS),
            "active_increment_count": len(ACTIVE_CAP_INC_IDS),
            "part_count": len(part_specs),
            "total_feature_tolerances": total_feature_tolerances,
            "oce_7_site_total_fab_hours": fmt_decimal(oce_7_fab_total),
            "deep_space_kit_fab_hours": fmt_decimal(deep_space_kit_total),
            "full_8_site_total_fab_hours": fmt_decimal(oce_7_fab_total + deep_space_kit_total),
            "shared_wrist_datum_interface": {
                "interface_class": "ISO 9409-1-31.5-4-M5 inspired conceptual wrist quick-change coupling",
                "pilot_bore_nominal_mm": "31.5",
                "bolt_circle_nominal_mm": "42",
                "nominal_tool_offset_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["tool_offset_mm"]),
                "wrist_mounted_part_ids": [
                    "CAP01-PART-01",
                    "CAP02-PART-01",
                    "CAP03-PART-02",
                    "CAP05-PART-01",
                ],
                "datum_precedence": "A | B | C",
                "cad_release_status": "concept_only_unreleased_in_machine_cad_agent",
            },
            "increment_groups": cap_inc_groups,
            "parts": part_specs,
        },
        "r0_kinematic_workstation_envelope": {
            "coordinate_frame": {
                "frame_id": "pocket_pal_base_workstation_frame",
                "origin": "Floor/anchoring-plate center directly beneath pelvis center",
                "axes": "+X forward toward workstation bench, +Y left, +Z vertical up",
                "units": "mm",
            },
            "pocket_pal_nominal_cad_reference": {
                "source_ref": f"{EXTERNAL_CAD_REPO}:{PINNED_POCKET_PAL_CONFIG_RELPATH}",
                "source_sha256": PINNED_POCKET_PAL_CONFIG_SHA256,
                "status": "nominal_cad_concept_not_measured_hardware",
                "shoulder_height_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["shoulder_height_mm"]),
                "shoulder_span_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["shoulder_span_mm"]),
                "shoulder_forward_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["shoulder_forward_mm"]),
                "arm_upper_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["arm_upper_mm"]),
                "arm_lower_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["arm_lower_mm"]),
                "arm_link_sum_mm": fmt_decimal(arm_link_sum_mm),
                "tool_offset_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["tool_offset_mm"]),
                "theoretical_max_shoulder_reach_mm": fmt_decimal(max_straight_arm_reach_mm),
                "nominal_bench_height_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["bench_height_mm"]),
                "hand_palm_width_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["hand_palm_width_mm"]),
                "gripper_max_opening_mm": fmt_decimal(POCKET_PAL_NOMINAL_MM["gripper_max_opening_mm"]),
            },
            "target_reach_box_mm": {
                "x_forward_min_mm": fmt_decimal(R0_REACH_BOX_MM["x_forward_min_mm"]),
                "x_forward_max_mm": fmt_decimal(R0_REACH_BOX_MM["x_forward_max_mm"]),
                "y_lateral_min_mm": fmt_decimal(R0_REACH_BOX_MM["y_lateral_min_mm"]),
                "y_lateral_max_mm": fmt_decimal(R0_REACH_BOX_MM["y_lateral_max_mm"]),
                "z_vertical_min_mm": fmt_decimal(R0_REACH_BOX_MM["z_vertical_min_mm"]),
                "z_vertical_max_mm": fmt_decimal(R0_REACH_BOX_MM["z_vertical_max_mm"]),
                "bimanual_overlap_y_min_mm": "-110",
                "bimanual_overlap_y_max_mm": "110",
                "box_dx_mm": fmt_decimal(reach_dx),
                "box_dy_mm": fmt_decimal(reach_dy),
                "box_dz_mm": fmt_decimal(reach_dz),
                "reach_box_volume_liters": fmt_decimal(reach_box_volume_liters),
                "singularity_derating_note": (
                    "Conservative analytical R0 target box bounded inside Pocket Pal's 435 mm "
                    "straight-arm theoretical limit from shoulder; zero IK poses solved."
                ),
            },
            "approach_corridors": approach_corridors,
            "fixture_clearance_zones": fixture_clearance_zones,
            "payload_class_bounds": payload_class_bounds,
            "honest_r0_limits": {
                "readiness_level": HUMANOID_READINESS,
                "checked_poses": 0,
                "part_mass_kg_all_null": True,
                "sterile_fluid_path": False,
                "physical_fabrication_authorized": False,
                "physical_operation_authorized": False,
                "clinical_or_live_tissue_authorized": False,
                "urdf_loaded": False,
                "ik_solver_executed": False,
                "collision_mesh_checked": False,
                "whole_body_balance_simulated": False,
                "microgravity_reaction_loads_simulated": False,
                "platform_evidence_snapshot": {
                    "platform_id": profile["id"],
                    "stage": profile["stage"],
                    "evidence": dict(profile["evidence"]),
                },
                "stage2_progression_gate": (
                    "Zero URDF/IK poses have been evaluated (checked_poses=0). Advancing beyond R0 "
                    "into Stage-2 whole-body simulation requires released Stage-0 CAD with measured "
                    "part_mass_kg, 20/20 passing Stage-1 inert bench metrology tests, and human review."
                ),
            },
        },
        "stage1_bench_fixture_metrology_matrix": {
            "matrix_scope": "inert_bench_test_articles_only_prior_to_stage2_r1_progression",
            "test_case_count": len(metrology_tests),
            "covered_part_count": len(part_specs),
            "tests_per_part": 2,
            "tests_executed": 0,
            "tests_passed": 0,
            "all_tests_inert_only": True,
            "sterile_fluid_path": False,
            "physical_fabrication_authorized": False,
            "clinical_or_live_tissue_authorized": False,
            "stage_transition_gates": {
                "stage0_to_stage1_coupon_fabrication_gate": {
                    "status": "blocked",
                    "authorized": False,
                    "prerequisites": [
                        "Released parametric CAD drawings and BOM in machine-cad-agent for all 10 CAP-INC parts",
                        "Signed GD&T tolerance stackup and preliminary structural/fastener FEA review",
                        "Explicit human-authority Stage-0 sign-off authorizing inert bench test coupons only",
                    ],
                },
                "stage1_to_stage2_r1_progression_gate": {
                    "status": "blocked",
                    "authorized": False,
                    "prerequisites": [
                        "20/20 MET-01..MET-20 inert bench-fixture metrology tests executed and passed",
                        "Calibrated scale-measured part_mass_kg recorded for all 10/10 parts (replacing null)",
                        "Zero open dimensional, fitment, torque, or inert-containment non-conformances",
                        "Whole-body URDF/IK pose verification (checked_poses > 0) queued for Stage-2",
                        "Owner review sign-off; BG-001..015 remain mandatory before any site operation",
                    ],
                },
            },
            "test_cases": metrology_tests,
        },
        "summary_counts": {
            "active_increment_count": len(ACTIVE_CAP_INC_IDS),
            "retired_increment_count": len(RETIRED_CAP_INC_IDS),
            "part_count": len(part_specs),
            "total_feature_tolerances": total_feature_tolerances,
            "approach_corridor_count": len(approach_corridors),
            "fixture_clearance_zone_count": len(fixture_clearance_zones),
            "metrology_test_case_count": len(metrology_tests),
            "metrology_tests_executed": 0,
            "metrology_tests_passed": 0,
            "parts_at_r0": len(part_specs),
            "parts_with_null_mass": len(part_specs),
            "parts_with_measured_mass": 0,
            "checked_poses": 0,
            "parts_authorized_for_physical_fabrication": 0,
            "parts_authorized_for_physical_operation": 0,
            "parts_authorized_for_clinical_or_live_tissue": 0,
        },
    }

    errors = validate_stage0_stage1_envelope_spec(document)
    if errors:
        raise TaskContractError(
            "built invalid settlement-007 Phase 4.3 Stage-0->Stage-1 spec: " + "; ".join(errors)
        )
    return document


def validate_stage0_stage1_envelope_spec(document: dict[str, Any]) -> list[str]:
    """Fail-closed semantic, GD&T, kinematic-envelope, metrology, and governance validator."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["spec document must be a JSON object"]

    if document.get("schema") != STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA:
        errors.append(f"schema must be {STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA!r}")
    if document.get("scenario_id") != EXPECTED_SCENARIO_V7_ID:
        errors.append(f"scenario_id must be {EXPECTED_SCENARIO_V7_ID!r}")
    if document.get("scenario_sha256") != PINNED_SCENARIO_V7_SHA256:
        errors.append("scenario_sha256 mismatch with pinned settlement-007 scenario")
    if document.get("repo") != REPO_NAME:
        errors.append(f"repo must be {REPO_NAME!r}")
    if document.get("zone_id") != ZONE_ID:
        errors.append(f"zone_id must be {ZONE_ID!r}")
    if document.get("primary_tie_break_mode") != PRIMARY_TIE_BREAK_MODE:
        errors.append(f"primary_tie_break_mode must be {PRIMARY_TIE_BREAK_MODE!r}")
    if document.get("legacy_comparison_tie_break_mode") != LEGACY_COMPARISON_TIE_BREAK_MODE:
        errors.append(f"legacy_comparison_tie_break_mode must be {LEGACY_COMPARISON_TIE_BREAK_MODE!r}")

    errors.extend(_scan_forbidden_host_paths(document))

    # 1. Top-level governance boundaries.
    b = document.get("boundaries")
    if not isinstance(b, dict):
        errors.append("boundaries must be an object")
    else:
        for key in ("readiness_level", "current_readiness", "readiness"):
            if b.get(key) != HUMANOID_READINESS:
                errors.append(f"boundaries.{key} must be 'R0'")
        if b.get("checked_poses") != 0 or isinstance(b.get("checked_poses"), bool):
            errors.append("boundaries.checked_poses must be integer 0")
        for false_flag in (
            "ik_solver_executed",
            "urdf_poses_verified",
            "part_mass_kg_imputed",
            "sterile_fluid_path",
            "physical_fabrication_authorized",
            "physical_operation_authorized",
            "clinical_or_live_tissue_authorized",
            "manufacturing_release",
            "fabrication_release",
            "eligible_for_fabrication",
            "physical_flight_ready",
            "habitability_assessed",
        ):
            if b.get(false_flag) is not False:
                errors.append(f"boundaries.{false_flag} must be false")
        for true_flag in (
            "all_part_masses_null",
            "simulation_only",
            "analytical_concept_spec_only",
            "human_review_required",
            "gates_unresolved",
            "synthetic",
        ):
            if b.get(true_flag) is not True:
                errors.append(f"boundaries.{true_flag} must be true")
        if b.get("sustainability") != "not_assessed":
            errors.append("boundaries.sustainability must be 'not_assessed'")
        if b.get("bg_gates_status") != "BG-001..015 UNRESOLVED":
            errors.append("boundaries.bg_gates_status must be 'BG-001..015 UNRESOLVED'")
        if b.get("unresolved_gate_ids") != list(CANONICAL_GATE_IDS):
            errors.append("boundaries.unresolved_gate_ids must list BG-001..BG-015")

    # 2. Source pins & Hub Phase-3 allocation anchor.
    src = document.get("source_inputs")
    if not isinstance(src, dict):
        errors.append("source_inputs must be an object")
    else:
        hub_ref = src.get("hub_phase3_reference")
        if not isinstance(hub_ref, dict):
            errors.append("source_inputs.hub_phase3_reference must be an object")
        else:
            if hub_ref.get("allocation_json_sha256") != PINNED_HUB_ALLOCATION_V7_JSON_SHA256:
                errors.append("hub_phase3_reference.allocation_json_sha256 pin mismatch")
            if hub_ref.get("allocation_json_bytes") != PINNED_HUB_ALLOCATION_V7_JSON_BYTES:
                errors.append("hub_phase3_reference.allocation_json_bytes pin mismatch")
            if hub_ref.get("counterfactual_cap_inc_csv_sha256") != PINNED_COUNTERFACTUAL_V7_CSV_SHA256:
                errors.append("hub_phase3_reference.counterfactual_cap_inc_csv_sha256 pin mismatch")
            if hub_ref.get("humanoid_skill_gaps_csv_sha256") != PINNED_SKILL_GAPS_V7_CSV_SHA256:
                errors.append("hub_phase3_reference.humanoid_skill_gaps_csv_sha256 pin mismatch")

    anchor = document.get("hub_phase3_allocation_anchor")
    if not isinstance(anchor, dict):
        errors.append("hub_phase3_allocation_anchor must be an object")
    else:
        if anchor.get("allocation_json_sha256") != PINNED_HUB_ALLOCATION_V7_JSON_SHA256:
            errors.append("hub_phase3_allocation_anchor.allocation_json_sha256 mismatch")
        if anchor.get("counterfactual_cap_inc_csv_sha256") != PINNED_COUNTERFACTUAL_V7_CSV_SHA256:
            errors.append("hub_phase3_allocation_anchor.counterfactual_cap_inc_csv_sha256 mismatch")
        inv = anchor.get("invariants")
        if not isinstance(inv, dict):
            errors.append("hub_phase3_allocation_anchor.invariants must be an object")
        else:
            if inv.get("fabrication_bay_to_humanoid_displacement_hours_per_week") != "0":
                errors.append("fabrication_bay_to_humanoid_displacement_hours_per_week must be '0'")
            if inv.get("fabrication_bay_invariant_hours_per_week") != "80.652354":
                errors.append("fabrication_bay_invariant_hours_per_week must be '80.652354'")
            if inv.get("humanoid_allocated_targeted_and_full_hours_per_week") != "295.5":
                errors.append("humanoid_allocated_targeted_and_full_hours_per_week must be '295.5'")
            if inv.get("charging_saved_vs_legacy_standard_sequence_kwh_per_week") != ["65", "0", "6", "102"]:
                errors.append("charging_saved_vs_legacy_standard_sequence must be ['65', '0', '6', '102']")
            if inv.get("zero_crew_loss_vs_legacy_standard") is not True:
                errors.append("zero_crew_loss_vs_legacy_standard must be true")
        if not isinstance(anchor.get("counterfactual_scenarios"), list) or len(anchor["counterfactual_scenarios"]) != 4:
            errors.append("hub_phase3_allocation_anchor.counterfactual_scenarios must have 4 rows")
        if not isinstance(anchor.get("ranked_skill_gaps"), list) or len(anchor["ranked_skill_gaps"]) != 4:
            errors.append("hub_phase3_allocation_anchor.ranked_skill_gaps must have 4 rows")

    # 3. Stage-0 10-part parametric GD&T specification.
    gdt_sec = document.get("stage0_parametric_gdt_specification")
    part_ids_seen: list[str] = []
    part_test_links: dict[str, list[str]] = {}
    if not isinstance(gdt_sec, dict):
        errors.append("stage0_parametric_gdt_specification must be an object")
    else:
        if gdt_sec.get("active_increment_ids") != list(ACTIVE_CAP_INC_IDS):
            errors.append("active_increment_ids must be CAP-INC-01/02/03/05")
        if gdt_sec.get("retired_increment_ids") != list(RETIRED_CAP_INC_IDS):
            errors.append("retired_increment_ids must be CAP-INC-04/06")
        if gdt_sec.get("part_count") != EXPECTED_ACTIVE_PART_COUNT:
            errors.append(f"stage0 part_count must be {EXPECTED_ACTIVE_PART_COUNT}")
        if gdt_sec.get("total_feature_tolerances") != EXPECTED_FEATURE_TOLERANCE_COUNT:
            errors.append(f"stage0 total_feature_tolerances must be {EXPECTED_FEATURE_TOLERANCE_COUNT}")

        groups = gdt_sec.get("increment_groups")
        if not isinstance(groups, list) or [g.get("increment_id") for g in groups] != list(ACTIVE_CAP_INC_IDS):
            errors.append("increment_groups must match CAP-INC-01/02/03/05 in order")
        else:
            for g in groups:
                gid = g.get("increment_id")
                if g.get("readiness_level") != HUMANOID_READINESS:
                    errors.append(f"{gid}: readiness_level must be 'R0'")
                if g.get("checked_poses") != 0 or isinstance(g.get("checked_poses"), bool):
                    errors.append(f"{gid}: checked_poses must be 0")
                if g.get("all_part_masses_null") is not True:
                    errors.append(f"{gid}: all_part_masses_null must be true")
                for fl in ("sterile_fluid_path", "physical_fabrication_authorized", "physical_operation_authorized", "clinical_or_live_tissue_authorized"):
                    if g.get(fl) is not False:
                        errors.append(f"{gid}.{fl} must be false")

        parts = gdt_sec.get("parts")
        if not isinstance(parts, list) or len(parts) != EXPECTED_ACTIVE_PART_COUNT:
            errors.append(f"stage0 parts must contain exactly {EXPECTED_ACTIVE_PART_COUNT} items")
        else:
            feat_total = 0
            for p in parts:
                pid = p.get("part_id")
                part_ids_seen.append(pid)
                if p.get("increment_id") not in ACTIVE_CAP_INC_IDS:
                    errors.append(f"{pid}: increment_id not in active CAP-INC set")
                if p.get("part_mass_kg") is not None:
                    errors.append(f"{pid}: part_mass_kg must be null")
                if p.get("readiness_level") != HUMANOID_READINESS:
                    errors.append(f"{pid}: readiness_level must be 'R0'")
                if p.get("checked_poses") != 0 or isinstance(p.get("checked_poses"), bool):
                    errors.append(f"{pid}: checked_poses must be integer 0")
                for fl in (
                    "sterile_fluid_path",
                    "physical_fabrication_authorized",
                    "physical_operation_authorized",
                    "clinical_or_live_tissue_authorized",
                    "manufacturing_release",
                    "fabrication_release",
                    "eligible_for_fabrication",
                    "stage_0_passed",
                    "stage_1_passed",
                ):
                    if p.get(fl) is not False:
                        errors.append(f"{pid}.{fl} must be false")
                for fl in ("simulation_only", "human_review_required"):
                    if p.get(fl) is not True:
                        errors.append(f"{pid}.{fl} must be true")

                drf = p.get("datum_reference_frame")
                if not isinstance(drf, dict) or drf.get("datum_precedence") != "A | B | C":
                    errors.append(f"{pid}: datum_reference_frame must define A | B | C")
                else:
                    for dk in ("datum_A", "datum_B", "datum_C"):
                        if not isinstance(drf.get(dk), dict) or not str(drf[dk].get("feature", "")).strip():
                            errors.append(f"{pid}: missing {dk}")

                feats = p.get("feature_tolerances")
                if not isinstance(feats, list) or len(feats) < 3:
                    errors.append(f"{pid}: must define >=3 feature_tolerances")
                else:
                    feat_total += len(feats)
                    for ft in feats:
                        try:
                            tol = parse_nonneg_decimal_str(ft["tolerance_band"])
                        except (KeyError, ValueError):
                            errors.append(f"{pid}/{ft.get('feature_id')}: invalid tolerance_band")
                        else:
                            if tol <= ZERO:
                                errors.append(f"{pid}/{ft.get('feature_id')}: tolerance_band must be > 0")
                        if ft.get("spec_status") != "analytical_r0_target_unmeasured":
                            errors.append(f"{pid}/{ft.get('feature_id')}: spec_status must be analytical_r0_target_unmeasured")

                clr = p.get("interface_and_fastener_clearances")
                if not isinstance(clr, dict):
                    errors.append(f"{pid}: missing interface_and_fastener_clearances")
                else:
                    try:
                        rmin = parse_nonneg_decimal_str(clr["radial_clearance_min_mm"])
                        rmax = parse_nonneg_decimal_str(clr["radial_clearance_max_mm"])
                        aend = parse_nonneg_decimal_str(clr["axial_endplay_max_mm"])
                        ang = parse_nonneg_decimal_str(clr["angular_alignment_tolerance_deg"])
                    except (KeyError, ValueError):
                        errors.append(f"{pid}: invalid clearance decimal")
                    else:
                        if not (ZERO < rmin < rmax):
                            errors.append(f"{pid}: must satisfy 0 < radial_clearance_min_mm < radial_clearance_max_mm")
                        if aend <= ZERO or ang <= ZERO:
                            errors.append(f"{pid}: axial_endplay and angular_alignment must be > 0")

                mat = p.get("material_class_constraints")
                if not isinstance(mat, dict):
                    errors.append(f"{pid}: missing material_class_constraints")
                else:
                    if mat.get("process_route") != p.get("process"):
                        errors.append(f"{pid}: material process_route mismatch")
                    if mat.get("sterile_or_food_contact_qualification_status") != "unqualified_inert_only":
                        errors.append(f"{pid}: material sterile_or_food_contact_qualification_status must be unqualified_inert_only")

                tids = p.get("stage1_test_ids")
                if not isinstance(tids, list) or len(tids) < 2:
                    errors.append(f"{pid}: must link >=2 stage1_test_ids")
                else:
                    part_test_links[pid] = list(tids)

            if tuple(part_ids_seen) != EXPECTED_PART_IDS:
                errors.append("stage0 parts IDs/order mismatch canonical 10-part set")
            if feat_total != EXPECTED_FEATURE_TOLERANCE_COUNT:
                errors.append(f"total feature tolerances expected {EXPECTED_FEATURE_TOLERANCE_COUNT}, got {feat_total}")

    # 4. Analytical R0 kinematic workstation target envelope.
    env = document.get("r0_kinematic_workstation_envelope")
    if not isinstance(env, dict):
        errors.append("r0_kinematic_workstation_envelope must be an object")
    else:
        rb = env.get("target_reach_box_mm")
        if not isinstance(rb, dict):
            errors.append("target_reach_box_mm must be an object")
        else:
            try:
                xmin = parse_signed_decimal_str(rb["x_forward_min_mm"])
                xmax = parse_signed_decimal_str(rb["x_forward_max_mm"])
                ymin = parse_signed_decimal_str(rb["y_lateral_min_mm"])
                ymax = parse_signed_decimal_str(rb["y_lateral_max_mm"])
                zmin = parse_signed_decimal_str(rb["z_vertical_min_mm"])
                zmax = parse_signed_decimal_str(rb["z_vertical_max_mm"])
            except (KeyError, ValueError):
                errors.append("target_reach_box_mm bounds invalid")
            else:
                if not (xmin < xmax and ymin < ymax and zmin < zmax):
                    errors.append("target_reach_box_mm min bounds must be < max bounds")
                exp_vol = ((xmax - xmin) * (ymax - ymin) * (zmax - zmin)) / MILLION
                if rb.get("reach_box_volume_liters") != fmt_decimal(exp_vol):
                    errors.append("target_reach_box_mm.reach_box_volume_liters arithmetic mismatch")

        corrs = env.get("approach_corridors")
        if not isinstance(corrs, list) or len(corrs) != EXPECTED_APPROACH_CORRIDOR_COUNT:
            errors.append(f"approach_corridors must have {EXPECTED_APPROACH_CORRIDOR_COUNT} entries")
        else:
            for c in corrs:
                if c.get("ik_verified") is not False:
                    errors.append(f"corridor {c.get('corridor_id')}: ik_verified must be false")
                if c.get("checked_poses") != 0 or isinstance(c.get("checked_poses"), bool):
                    errors.append(f"corridor {c.get('corridor_id')}: checked_poses must be 0")

        zones = env.get("fixture_clearance_zones")
        if not isinstance(zones, list) or len(zones) != EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT:
            errors.append(f"fixture_clearance_zones must have {EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT} entries")

        pb = env.get("payload_class_bounds")
        if not isinstance(pb, dict):
            errors.append("payload_class_bounds must be an object")
        else:
            classes = pb.get("compact_r0_end_effector_target_classes")
            if not isinstance(classes, list) or len(classes) != len(ACTIVE_CAP_INC_IDS):
                errors.append("payload_class_bounds must define 4 increment payload classes")
            else:
                for cl in classes:
                    if cl.get("measured_part_mass_kg") is not None:
                        errors.append(f"payload class {cl.get('class_id')}: measured_part_mass_kg must be null")
                    if cl.get("payload_verified") is not False:
                        errors.append(f"payload class {cl.get('class_id')}: payload_verified must be false")

        lim = env.get("honest_r0_limits")
        if not isinstance(lim, dict):
            errors.append("honest_r0_limits must be an object")
        else:
            if lim.get("readiness_level") != HUMANOID_READINESS:
                errors.append("honest_r0_limits.readiness_level must be 'R0'")
            if lim.get("checked_poses") != 0 or isinstance(lim.get("checked_poses"), bool):
                errors.append("honest_r0_limits.checked_poses must be integer 0")
            if lim.get("part_mass_kg_all_null") is not True:
                errors.append("honest_r0_limits.part_mass_kg_all_null must be true")
            for fl in (
                "sterile_fluid_path",
                "physical_fabrication_authorized",
                "physical_operation_authorized",
                "clinical_or_live_tissue_authorized",
                "urdf_loaded",
                "ik_solver_executed",
                "collision_mesh_checked",
                "whole_body_balance_simulated",
                "microgravity_reaction_loads_simulated",
            ):
                if lim.get(fl) is not False:
                    errors.append(f"honest_r0_limits.{fl} must be false")

    # 5. Stage-1 inert bench-fixture metrology test matrix.
    mat_sec = document.get("stage1_bench_fixture_metrology_matrix")
    if not isinstance(mat_sec, dict):
        errors.append("stage1_bench_fixture_metrology_matrix must be an object")
    else:
        if mat_sec.get("test_case_count") != EXPECTED_METROLOGY_TEST_COUNT:
            errors.append(f"metrology test_case_count must be {EXPECTED_METROLOGY_TEST_COUNT}")
        if mat_sec.get("tests_executed") != 0 or mat_sec.get("tests_passed") != 0:
            errors.append("metrology tests_executed and tests_passed must be 0")
        for fl in ("sterile_fluid_path", "physical_fabrication_authorized", "clinical_or_live_tissue_authorized"):
            if mat_sec.get(fl) is not False:
                errors.append(f"metrology.{fl} must be false")
        if mat_sec.get("all_tests_inert_only") is not True:
            errors.append("metrology.all_tests_inert_only must be true")

        gates = mat_sec.get("stage_transition_gates")
        if not isinstance(gates, dict):
            errors.append("metrology.stage_transition_gates must be an object")
        else:
            for gk in ("stage0_to_stage1_coupon_fabrication_gate", "stage1_to_stage2_r1_progression_gate"):
                gobj = gates.get(gk)
                if not isinstance(gobj, dict) or gobj.get("status") != "blocked" or gobj.get("authorized") is not False:
                    errors.append(f"stage_transition_gates.{gk} must remain blocked/unauthorized")

        tcs = mat_sec.get("test_cases")
        if not isinstance(tcs, list) or len(tcs) != EXPECTED_METROLOGY_TEST_COUNT:
            errors.append(f"metrology test_cases must contain exactly {EXPECTED_METROLOGY_TEST_COUNT} items")
        else:
            seen_tids: set[str] = set()
            matrix_links: dict[str, list[str]] = {}
            for tc in tcs:
                tid = tc.get("test_id")
                pid = tc.get("part_id")
                if tid in seen_tids:
                    errors.append(f"duplicate metrology test_id {tid!r}")
                seen_tids.add(tid)
                if pid not in EXPECTED_PART_IDS:
                    errors.append(f"{tid}: unexpected part_id {pid!r}")
                matrix_links.setdefault(pid, []).append(tid)
                if tc.get("test_article_scope") != "inert_bench_coupon_only":
                    errors.append(f"{tid}: test_article_scope must be 'inert_bench_coupon_only'")
                if tc.get("passed") is not False:
                    errors.append(f"{tid}: passed must be false")
                if tc.get("sterile_or_live_tissue_involved") is not False:
                    errors.append(f"{tid}: sterile_or_live_tissue_involved must be false")
                if tc.get("required_mass_recording") is not True:
                    errors.append(f"{tid}: required_mass_recording must be true")
                if not tc.get("fixture_and_gauges") or not tc.get("acceptance_criteria"):
                    errors.append(f"{tid}: must define non-empty fixture_and_gauges and acceptance_criteria")
            if part_test_links and matrix_links != part_test_links:
                errors.append("metrology matrix test_id-to-part mapping disagrees with stage0 part stage1_test_ids")

    # 6. Summary counts cross-check.
    sc = document.get("summary_counts")
    if not isinstance(sc, dict):
        errors.append("summary_counts must be an object")
    else:
        expected_sc = {
            "active_increment_count": 4,
            "retired_increment_count": 2,
            "part_count": EXPECTED_ACTIVE_PART_COUNT,
            "total_feature_tolerances": EXPECTED_FEATURE_TOLERANCE_COUNT,
            "approach_corridor_count": EXPECTED_APPROACH_CORRIDOR_COUNT,
            "fixture_clearance_zone_count": EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT,
            "metrology_test_case_count": EXPECTED_METROLOGY_TEST_COUNT,
            "metrology_tests_executed": 0,
            "metrology_tests_passed": 0,
            "parts_at_r0": EXPECTED_ACTIVE_PART_COUNT,
            "parts_with_null_mass": EXPECTED_ACTIVE_PART_COUNT,
            "parts_with_measured_mass": 0,
            "checked_poses": 0,
            "parts_authorized_for_physical_fabrication": 0,
            "parts_authorized_for_physical_operation": 0,
            "parts_authorized_for_clinical_or_live_tissue": 0,
        }
        for k, exp_v in expected_sc.items():
            if sc.get(k) != exp_v or isinstance(sc.get(k), bool):
                errors.append(f"summary_counts.{k} must equal {exp_v}")

    return errors


def _display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _cmd_emit(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    out_path = Path(args.out) if args.out is not None else None
    try:
        spec = build_stage0_stage1_envelope_spec(
            repo_root=root,
            counterfactual_csv_path=args.counterfactual_csv,
            skill_gaps_csv_path=args.skill_gaps_csv,
            scenario_path=args.scenario,
            contribution_path=args.contribution,
            capability_roadmap_path=args.capability_roadmap,
            settlement_006_audit_path=args.settlement_006_audit,
            profile_path=args.profile,
            readiness_check_path=args.readiness_check,
            sweep_report_path=args.sweep_report,
            verify_pins=not args.no_pin,
        )
        payload = canonical_json_bytes(spec)
        if args.check:
            target = out_path if out_path is not None else root / DEFAULT_STAGE0_STAGE1_SPEC_RELPATH
            if not target.is_file():
                print(
                    f"ERROR: missing spec file: {_display_path(target, root)}",
                    file=sys.stderr,
                )
                return 2
            existing = target.read_bytes()
            if existing != payload:
                print(
                    f"DRIFT: {_display_path(target, root)} does not match freshly emitted "
                    f"canonical bytes (existing={sha256_bytes(existing)[:12]}, "
                    f"expected={sha256_bytes(payload)[:12]})",
                    file=sys.stderr,
                )
                return 2
            print(
                f"OK: {_display_path(target, root)} matches canonical output "
                f"({len(payload)} bytes, sha256={sha256_bytes(payload)})"
            )
            return 0

        if out_path is None:
            print(payload.decode("utf-8"), end="")
            return 0

        check_safe_output_path(out_path, force=args.force)
        written, digest = write_canonical_json(spec, out_path, force=args.force)
    except (OSError, TaskContractError, ContractError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {_display_path(out_path, root)} ({len(written)} bytes, sha256={digest})")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    spec_path = (
        Path(args.spec)
        if args.spec is not None
        else root / DEFAULT_STAGE0_STAGE1_SPEC_RELPATH
    )
    verify_pin = not args.no_pin
    try:
        verify_vendored_contract_v7(repo_root=root, verify_pin=verify_pin)
        verify_vendored_scenario_v7(repo_root=root, verify_pin=verify_pin)
        _verify_file_pin(
            root / DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH,
            DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH,
            PINNED_CONTRIBUTION_V7_BYTES,
            PINNED_CONTRIBUTION_V7_SHA256,
            verify_pin=verify_pin,
        )
        hub_pins = verify_vendored_hub_phase3_v7_csvs(
            repo_root=root,
            counterfactual_csv_path=args.counterfactual_csv,
            skill_gaps_csv_path=args.skill_gaps_csv,
            verify_pin=verify_pin,
        )
        if args.hub_allocation_json is not None:
            _verify_file_pin(
                Path(args.hub_allocation_json),
                HUB_PHASE3_ALLOCATION_V7_REF,
                PINNED_HUB_ALLOCATION_V7_JSON_BYTES,
                PINNED_HUB_ALLOCATION_V7_JSON_SHA256,
                verify_pin=True,
            )

        if not spec_path.is_file():
            print(
                f"ERROR: missing spec file: {_display_path(spec_path, root)}",
                file=sys.stderr,
            )
            return 2

        committed_obj, committed_raw = load_strict_json(spec_path)
        errors = validate_stage0_stage1_envelope_spec(committed_obj)
        if errors:
            print(
                f"ERROR: spec failed validation: {'; '.join(errors)}",
                file=sys.stderr,
            )
            return 2

        rebuilt_1 = canonical_json_bytes(
            build_stage0_stage1_envelope_spec(
                repo_root=root,
                counterfactual_csv_path=args.counterfactual_csv,
                skill_gaps_csv_path=args.skill_gaps_csv,
                verify_pins=verify_pin,
            )
        )
        rebuilt_2 = canonical_json_bytes(
            build_stage0_stage1_envelope_spec(
                repo_root=root,
                counterfactual_csv_path=args.counterfactual_csv,
                skill_gaps_csv_path=args.skill_gaps_csv,
                verify_pins=verify_pin,
            )
        )
        if rebuilt_1 != rebuilt_2:
            print(
                "ERROR: settlement-007 Stage-0->Stage-1 spec emission is non-deterministic",
                file=sys.stderr,
            )
            return 2
        if committed_raw != rebuilt_1:
            print(
                f"DRIFT: {_display_path(spec_path, root)} differs from re-emitted "
                f"canonical bytes (committed={sha256_bytes(committed_raw)}, "
                f"rebuilt={sha256_bytes(rebuilt_1)})",
                file=sys.stderr,
            )
            return 2

        committed_sha = sha256_bytes(committed_raw)
        if (
            verify_pin
            and PINNED_STAGE0_STAGE1_SPEC_SHA256 is not None
            and PINNED_STAGE0_STAGE1_SPEC_BYTES is not None
            and (
                committed_sha != PINNED_STAGE0_STAGE1_SPEC_SHA256
                or len(committed_raw) != PINNED_STAGE0_STAGE1_SPEC_BYTES
            )
        ):
            print(
                f"ERROR: spec pin mismatch for {_display_path(spec_path, root)} "
                f"(got {len(committed_raw)} bytes / {committed_sha}, expected "
                f"{PINNED_STAGE0_STAGE1_SPEC_BYTES} bytes / {PINNED_STAGE0_STAGE1_SPEC_SHA256})",
                file=sys.stderr,
            )
            return 2
    except (OSError, TaskContractError, ContractError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    sc = committed_obj["summary_counts"]
    b = committed_obj["boundaries"]
    print(
        f"OK: {_display_path(spec_path, root)} valid ({len(committed_raw)} bytes, "
        f"sha256={committed_sha}); hub_alloc={PINNED_HUB_ALLOCATION_V7_JSON_SHA256[:12]}; "
        f"hub_csvs={len(hub_pins)}; groups={sc['active_increment_count']}, "
        f"parts={sc['part_count']}, features={sc['total_feature_tolerances']}, "
        f"metrology_tests={sc['metrology_test_case_count']}; "
        f"readiness={b['readiness_level']}, checked_poses={b['checked_poses']}, "
        f"parts_with_null_mass={sc['parts_with_null_mass']}/{sc['part_count']}, "
        f"sterile_fluid_path={str(b['sterile_fluid_path']).lower()}, "
        f"physical_fabrication_authorized={str(b['physical_fabrication_authorized']).lower()}, "
        f"clinical_or_live_tissue_authorized={str(b['clinical_or_live_tissue_authorized']).lower()}"
    )
    return 0


def _add_emit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--counterfactual-csv", type=Path, default=None)
    parser.add_argument("--skill-gaps-csv", type=Path, default=None)
    parser.add_argument("--scenario", type=Path, default=None)
    parser.add_argument("--contribution", type=Path, default=None)
    parser.add_argument("--capability-roadmap", type=Path, default=None)
    parser.add_argument("--settlement-006-audit", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--readiness-check", type=Path, default=None)
    parser.add_argument("--sweep-report", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for cap-inc-stage0-stage1-spec.json (defaults to stdout unless --check).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail non-zero if --out does not match freshly emitted canonical bytes.",
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        help="Skip pinned SHA-256 verification on inputs.",
    )
    parser.set_defaults(func=_cmd_emit)


def build_parser() -> argparse.ArgumentParser:
    """Build the settlement-007 Phase 4.3 Stage-0->Stage-1 specification CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Emit and verify humanoid-robotics' settlement-007 Phase 4.3 CAP-INC "
            "Stage-0 -> Stage-1 parametric GD&T, R0 kinematic envelope, and "
            "inert bench-fixture metrology test matrix."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_emit = sub.add_parser(
        "emit",
        help="Emit canonical settlement-007 CAP-INC Stage-0->Stage-1 specification JSON.",
    )
    _add_emit_args(p_emit)

    p_emit_alias = sub.add_parser(
        "emit-stage0-stage1-spec",
        help="Alias for emit.",
    )
    _add_emit_args(p_emit_alias)

    p_check = sub.add_parser(
        "check",
        help=(
            "Verify frozen Phase-2 inputs, vendored Hub Phase-3 CSV pins, "
            "Stage-0->Stage-1 schema/R0 invariants, and byte-exact determinism."
        ),
    )
    p_check.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    p_check.add_argument("--spec", type=Path, default=None)
    p_check.add_argument("--counterfactual-csv", type=Path, default=None)
    p_check.add_argument("--skill-gaps-csv", type=Path, default=None)
    p_check.add_argument(
        "--hub-allocation-json",
        type=Path,
        default=None,
        help="Optional local path to Hub settlement-007 allocation.json for live SHA-256 verification.",
    )
    p_check.add_argument(
        "--no-pin",
        action="store_true",
        help="Skip pinned SHA-256 verification.",
    )
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python3 -m humanoid_robotics.stage0_stage1_envelope_spec``."""
    args = build_parser().parse_args(argv)
    return args.func(args)


__all__ = [
    "DEFAULT_COUNTERFACTUAL_V7_CSV_RELPATH",
    "DEFAULT_GENERATED_BY_STAGE0_STAGE1",
    "DEFAULT_READINESS_CHECK_RELPATH",
    "DEFAULT_SKILL_GAPS_V7_CSV_RELPATH",
    "DEFAULT_STAGE0_STAGE1_SPEC_RELPATH",
    "DEFAULT_SWEEP_REPORT_RELPATH",
    "EXPECTED_APPROACH_CORRIDOR_COUNT",
    "EXPECTED_FEATURE_TOLERANCE_COUNT",
    "EXPECTED_FIXTURE_CLEARANCE_ZONE_COUNT",
    "EXPECTED_METROLOGY_TEST_COUNT",
    "EXPECTED_PART_IDS",
    "HUB_COUNTERFACTUAL_V7_REF",
    "HUB_PHASE3_ALLOCATION_V7_REF",
    "HUB_PHASE3_V7_COMMIT",
    "HUB_SKILL_GAPS_V7_REF",
    "PINNED_COUNTERFACTUAL_V7_CSV_BYTES",
    "PINNED_COUNTERFACTUAL_V7_CSV_SHA256",
    "PINNED_HARDWARE_REFERENCE_SHA256",
    "PINNED_HUB_ALLOCATION_V7_JSON_BYTES",
    "PINNED_HUB_ALLOCATION_V7_JSON_SHA256",
    "PINNED_POCKET_PAL_CONFIG_SHA256",
    "PINNED_SKILL_GAPS_V7_CSV_BYTES",
    "PINNED_SKILL_GAPS_V7_CSV_SHA256",
    "PINNED_STAGE0_STAGE1_SPEC_BYTES",
    "PINNED_STAGE0_STAGE1_SPEC_SHA256",
    "POCKET_PAL_NOMINAL_MM",
    "POCKET_PAL_NOMINAL_TORQUE_NM",
    "R0_REACH_BOX_MM",
    "SKILL_GAPS_V7_CSV_COLUMNS",
    "SKILL_TO_CAP_INC",
    "STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA",
    "build_parser",
    "build_stage0_stage1_envelope_spec",
    "main",
    "validate_stage0_stage1_envelope_spec",
    "verify_vendored_hub_phase3_v7_csvs",
]

if __name__ == "__main__":
    raise SystemExit(main())
