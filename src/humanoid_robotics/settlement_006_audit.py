"""Settlement-006 Phase 4.2 matched-payback, burst-thermal & R0 readiness audit.

AI-assisted personal hobby and learning prototype. Consumes the four frozen
Phase 3 ``settlement-006`` allocation CSV exports vendored byte-identically
from ``habitat-resource-sandbox`` (commit
``24eaaff2254468354c211d31197bbb95903a2768``, ``allocation.json`` ``1591911`` B,
SHA-256 ``11127cd0a0a0f653bbcb14db79ed32e3640648114fc91735d5bfc87c67a21d4e``):

- ``examples/settlement-006/hub/site-summary.csv``
- ``examples/settlement-006/hub/counterfactual-cap-inc.csv``
- ``examples/settlement-006/hub/energy-thermal-overlay.csv``
- ``examples/settlement-006/hub/closure-trade-summary.csv``

and cross-references frozen read-only artifacts inside ``humanoid-robotics``:

- ``examples/settlement-006/scenario.json``
- ``examples/settlement-006/operations-contribution.json`` (Phase-2 pin, untouched)
- ``src/humanoid_robotics/settlement_006_contract.py``
- ``examples/settlement-003/capability-roadmap.json``
- ``examples/settlement-004/fleet-relief-analysis.json``
- ``robots/pocket-pal/profile.json``

Emits canonical
``examples/settlement-006/matched-payback-burst-thermal-and-readiness.json``
(``schema: "humanoid-settlement-006-matched-payback-burst-thermal-readiness/1"``)
reconciling three Phase 4.2 engineering audits in exact ``Decimal``
(``ROUND_HALF_EVEN``):

1. **Site-matched payback reconciliation & least-displacement confirmation:**
   - Explicitly separates **7-site OCE-supported scope** (``301`` fab hours /
     ``204.5`` h/wk crew freed targeted = ``1.471883`` wk; same-fleet
     ``301 / 180.680007`` = ``1.665929`` wk) from **8-site full scope including
     ``deep-space-ship``** (``346`` fab hours / ``219.5`` h/wk crew freed
     targeted = ``1.57631`` wk; same-fleet ``346 / 195.680007`` =
     ``1.768193`` wk), eliminating the ``settlement-005`` cross-scope
     numerator/denominator mismatch.
   - Verifies ``prefer_non_humanoid_stationary_first`` least-displacement
     savings from ``counterfactual-cap-inc.csv`` (``65 / 0 / 6 / 102`` kWh/wk
     Pocket Pal charging saved vs legacy ``standard``, ``0``
     ``fabrication_bay -> humanoid`` displacement with ``fabrication_bay``
     invariant at ``80.652354`` h/wk, ``humanoid`` invariant at ``295.5`` h/wk
     across targeted/full relief, ``0`` crew loss across every site/scenario).
2. **Staggered vs simultaneous burst-thermal radiator smoothing
   (``deep-space-ship``):**
   - Compares simultaneous 2-unit charging/operation burst (``4.0`` kW) against
     staggered 1-unit non-overlapping shifts (``2.0`` kW, exact ``2x`` peak
     reduction) using CODATA 2018 ``sigma = 5.670374419e-8 W/(m^2 K^4)``,
     ``emissivity = 0.85``, ``T_rad = 290 K`` across ``50 K`` / ``200 K`` /
     ``240 K`` sink temperatures, saving ``5.872071`` / ``7.58209`` /
     ``11.050543`` m^2 (``5.87 / 7.58 / 11.05`` m^2) of passive radiator area
     relative to ``closure-trade-summary.csv``.
3. **``CAP-INC-01/02/03/05`` (``10`` parts) Stage-0 -> Stage-4 ``R0`` Readiness
   Checklist:**
   - Explicit fail-closed engineering gate checklist (Stage 0 CAD/tolerance ->
     Stage 1 bench fixture -> Stage 2 reachability/IK poses -> Stage 3
     safety-rated force/torque & interlock -> Stage 4 sterile/orbital
     qualification) with ``current_readiness: "R0"``, ``checked_poses: 0``,
     ``sterile_fluid_path: false``, ``physical_operation_authorized: false``,
     ``simulation_only: true``, ``manufacturing_release: false``,
     ``fabrication_release: false``, ``eligible_for_fabrication: false``,
     ``physical_flight_ready: false``, ``habitability_assessed: false``,
     ``sustainability: "not_assessed"``, and ``BG-001..015`` UNRESOLVED.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_EVEN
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
from .settlement_004 import (
    DEFAULT_FLEET_RELIEF_RELPATH,
    POCKET_PAL_KWH_PER_ROBOT_HOUR,
    validate_fleet_relief_analysis,
)
from .settlement_006 import (
    DEFAULT_CONTRACT_V6_RELPATH,
    DEFAULT_OPERATIONS_CONTRIBUTION_V6_RELPATH,
    DEFAULT_SCENARIO_V6_RELPATH,
    PINNED_CONTRACT_V6_BYTES,
    PINNED_CONTRACT_V6_SHA256,
    PINNED_CONTRIBUTION_V6_BYTES,
    PINNED_CONTRIBUTION_V6_SHA256,
    PINNED_SCENARIO_V6_BYTES,
    PINNED_SCENARIO_V6_SHA256,
    verify_vendored_contract_v6,
    verify_vendored_scenario_v6,
)
from .settlement_006_contract import (
    ContractError,
    LEGACY_COMPARISON_TIE_BREAK_MODE,
    PRIMARY_TIE_BREAK_MODE,
    SCENARIO_ID as EXPECTED_SCENARIO_V6_ID,
    SCENARIO_SCHEMA as SCENARIO_V6_SCHEMA,
    canonical_json_bytes,
    fmt_decimal,
    load_scenario,
    load_strict_json,
    parse_nonneg_decimal_str,
    parse_signed_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .settlement_multisite import SEVEN
from .task import TaskContractError

SETTLEMENT_006_AUDIT_SCHEMA = (
    "humanoid-settlement-006-matched-payback-burst-thermal-readiness/1"
)

HUB_REPO = "habitat-resource-sandbox"
HUB_PHASE3_COMMIT = "24eaaff2254468354c211d31197bbb95903a2768"
HUB_PHASE3_ALLOCATION_JSON_RELPATH = "examples/settlement-006/allocation/allocation.json"
PINNED_HUB_ALLOCATION_V6_JSON_BYTES = 1591911
PINNED_HUB_ALLOCATION_V6_JSON_SHA256 = (
    "11127cd0a0a0f653bbcb14db79ed32e3640648114fc91735d5bfc87c67a21d4e"
)
HUB_DEEP_SPACE_CLOSURE_JSON_RELPATH = (
    "examples/settlement-006/deep-space-radiator-o2-closure.json"
)
PINNED_DEEP_SPACE_CLOSURE_JSON_BYTES = 109654
PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256 = (
    "bfd65fa627f9440fd93b25c0c1b16a320d761a887ff66b205de53f9768a3e05a"
)
HUB_HABITAT_BUS_CLOSURE_JSON_RELPATH = (
    "examples/settlement-006/habitat-bus-closure-study.json"
)
PINNED_HABITAT_BUS_CLOSURE_JSON_BYTES = 34864
PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256 = (
    "b1039c2b9e65f28e9544276b361db0068c20bb4bb0194b033d1381d20702b29b"
)

DEFAULT_SITE_SUMMARY_V6_CSV_RELPATH = "examples/settlement-006/hub/site-summary.csv"
DEFAULT_COUNTERFACTUAL_V6_CSV_RELPATH = (
    "examples/settlement-006/hub/counterfactual-cap-inc.csv"
)
DEFAULT_ENERGY_THERMAL_V6_CSV_RELPATH = (
    "examples/settlement-006/hub/energy-thermal-overlay.csv"
)
DEFAULT_CLOSURE_TRADE_V6_CSV_RELPATH = (
    "examples/settlement-006/hub/closure-trade-summary.csv"
)
DEFAULT_SETTLEMENT_006_AUDIT_RELPATH = (
    "examples/settlement-006/matched-payback-burst-thermal-and-readiness.json"
)

DEFAULT_GENERATED_BY_AUDIT_V6 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-006-audit "
    "--out examples/settlement-006/matched-payback-burst-thermal-and-readiness.json"
)

# Exact byte-length and SHA-256 pins for the four vendored Hub Phase 3 CSVs.
PINNED_SITE_SUMMARY_V6_CSV_BYTES = 2203
PINNED_SITE_SUMMARY_V6_CSV_SHA256 = (
    "1b05b34a101a60f4ce982014cd9f19d3675774213e8256dca9b7b25a39923a34"
)
PINNED_COUNTERFACTUAL_V6_CSV_BYTES = 11704
PINNED_COUNTERFACTUAL_V6_CSV_SHA256 = (
    "bc39b6f51908caf6dbcbe7c8473b204e8fa582f126d1e1a22d8274f9923d794f"
)
PINNED_ENERGY_THERMAL_V6_CSV_BYTES = 5981
PINNED_ENERGY_THERMAL_V6_CSV_SHA256 = (
    "91258a6c29a733860122159c8f7932dad87f58c2677cd7331429af1a7cfe512c"
)
PINNED_CLOSURE_TRADE_V6_CSV_BYTES = 8409
PINNED_CLOSURE_TRADE_V6_CSV_SHA256 = (
    "0b562438bdac10ac58d888ea01ce88505e09c6579d34cb06c0c38150851853be"
)

# Pinned Phase 4.2 canonical audit artifact snapshot.
PINNED_AUDIT_V6_BYTES = 93533
PINNED_AUDIT_V6_SHA256 = (
    "f206c61badef6b79a1b4ec51f82ebeda66d43ffb1578c7ab90da3d6265cac410"
)

SITE_SUMMARY_V6_CSV_COLUMNS: tuple[str, ...] = (
    "site_id",
    "tier",
    "primary_tie_break_mode",
    "task_unit_count",
    "total_demand_hours",
    "automated_hours",
    "crew_hours",
    "unallocated_hours",
    "s2_or_lower_crew_and_unallocated_hours",
    "s3_crew_hours",
    "automation_fraction",
    "crew_class_hours",
    "humanoid_hours",
    "drone_hours",
    "construction_equipment_hours",
    "fabrication_bay_hours",
    "software_agent_hours",
    "settlement_002_frozen_crosscheck_status",
    "settlement_002_adjusted_14_repo_status",
)

COUNTERFACTUAL_V6_CSV_COLUMNS: tuple[str, ...] = (
    "scenario_name",
    "site_id",
    "tier",
    "primary_tie_break_mode",
    "total_demand_hours",
    "automated_hours",
    "crew_hours",
    "unallocated_hours",
    "s2_or_lower_crew_and_unallocated_hours",
    "s3_crew_hours",
    "automation_fraction",
    "humanoid_capacity_hours",
    "humanoid_added_capacity_hours_vs_baseline",
    "humanoid_allocated_hours",
    "humanoid_remaining_hours",
    "humanoid_saturated",
    "fabrication_bay_allocated_hours",
    "pocket_pal_capacity_charging_kwh_per_week",
    "pocket_pal_allocated_charging_kwh_per_week",
    "crew_hours_freed_vs_baseline",
    "legacy_standard_humanoid_allocated_hours",
    "legacy_standard_fabrication_bay_allocated_hours",
    "legacy_standard_pocket_pal_allocated_charging_kwh_per_week",
    "charging_saved_vs_legacy_standard_kwh_per_week",
    "crew_delta_vs_legacy_standard_hours",
    "unique_longevity_demand_hours",
    "unique_longevity_automated_hours",
    "unique_longevity_crew_hours",
    "unique_longevity_automation_fraction",
    "counterfactual_simulation_only",
    "readiness",
    "physical_operation_authorized",
    "sterile_fluid_path",
    "gates_status",
)

ENERGY_THERMAL_V6_CSV_COLUMNS: tuple[str, ...] = (
    "site_id",
    "tier",
    "settlement_002_elec_supply_kwh_d",
    "settlement_002_elec_demand_kwh_d",
    "settlement_002_elec_net_kwh_d",
    "pruned_retired_elec_demand_kwh_d",
    "adjusted_14_repo_elec_demand_kwh_d",
    "adjusted_14_repo_elec_net_kwh_d",
    "bus_coupled_demand_kwh_d",
    "bus_coupled_deficit_kwh_d",
    "bus_thermal_overhead_kwh_d",
    "bus_coupled_incremental_kwe",
    "bus_post_led_4p0_incremental_kwe",
    "bus_led_4p0_deficit_closed_pct",
    "bus_cea_dehum_share_of_demand_pct",
    "bus_dark_period_li_ion_mass_kg",
    "bus_primary_generation_architecture",
    "oce_workshop_ref_kwh_d",
    "florida_solar_baseline_kwh_d",
    "florida_solar_wet_kwh_d",
    "florida_solar_dry_kwh_d",
    "florida_curtailed_baseline_kwh_d",
    "florida_curtailed_wet_kwh_d",
    "florida_curtailed_dry_kwh_d",
    "florida_compound_midday_base_kwh_d",
    "florida_compound_midday_plus1_kwh_d",
    "pocket_pal_cap_kwh_wk_baseline",
    "pocket_pal_cap_kwh_wk_same_fleet",
    "pocket_pal_cap_kwh_wk_targeted",
    "pocket_pal_cap_kwh_wk_full",
    "pocket_pal_alloc_kwh_wk_baseline",
    "pocket_pal_alloc_kwh_wk_same_fleet",
    "pocket_pal_alloc_kwh_wk_targeted",
    "pocket_pal_alloc_kwh_wk_full",
    "pocket_pal_targeted_vs_full_cap_savings_kwh_wk",
    "pocket_pal_targeted_vs_full_alloc_savings_kwh_wk",
    "charging_saved_vs_legacy_std_baseline_kwh_wk",
    "charging_saved_vs_legacy_std_targeted_kwh_wk",
    "charging_saved_vs_legacy_std_full_kwh_wk",
    "deep_space_primary_heat_kw_14_repo",
    "deep_space_aug_heat_kw_14_repo",
    "deep_space_water_l_d_14_repo",
    "deep_space_margin_50k_aug_kw_14_repo",
    "deep_space_margin_200k_aug_kw_14_repo",
    "deep_space_margin_240k_aug_kw_14_repo",
    "deep_space_passive_290k_area_200k_m2",
    "deep_space_passive_290k_area_240k_m2",
    "deep_space_o2_water_matched_breakeven_pct",
    "deep_space_o2_co2_stoichiometric_ceiling_pct",
    "overlay_note",
)

CLOSURE_TRADE_V6_CSV_COLUMNS: tuple[str, ...] = (
    "study_id",
    "category",
    "site_or_case_id",
    "primary_metric_label",
    "primary_metric_value",
    "secondary_metric_label",
    "secondary_metric_value",
    "tertiary_metric_label",
    "tertiary_metric_value",
    "boundary_or_conclusion",
    "source_sha256",
    "physical_flight_ready",
    "habitability_assessed",
    "sustainability",
    "gates_status",
)

COUNTERFACTUAL_V6_SCENARIO_ORDER: tuple[str, ...] = (
    "baseline_r0",
    "post_cap_inc_same_fleet",
    "post_cap_inc_targeted_fleet_relief",
    "post_cap_inc_full_fleet_relief",
)

OCE_SUPPORTED_7_SITES: tuple[str, ...] = (
    "earth-subsurface",
    "moon-subsurface",
    "mars-subsurface",
    "earth-underwater",
    "orbital-station",
    "sky-island",
    "earth-surface-rural-florida",
)
FULL_8_CREWED_SITES: tuple[str, ...] = OCE_SUPPORTED_7_SITES + ("deep-space-ship",)

ACTIVE_CAP_INC_IDS: tuple[str, ...] = (
    "CAP-INC-01",
    "CAP-INC-02",
    "CAP-INC-03",
    "CAP-INC-05",
)
RETIRED_CAP_INC_IDS: tuple[str, ...] = (
    "CAP-INC-04",
    "CAP-INC-06",
)
EXPECTED_ACTIVE_PART_COUNT = 10

ZERO = Decimal("0")
TWO = Decimal("2")
FOUR = Decimal("4")
HUNDRED = Decimal("100")
TWENTY_FOUR = Decimal("24")
THOUSAND = Decimal("1000")
QUANT_2 = Decimal("0.01")

# Expected site-matched payback & least-displacement invariants.
EXPECTED_OCE_7_SITE_FAB_HOURS = Decimal("301")
EXPECTED_DEEP_SPACE_KIT_FAB_HOURS = Decimal("45")
EXPECTED_FULL_8_SITE_FAB_HOURS = Decimal("346")
EXPECTED_FAB_BAY_INVARIANT_HOURS = Decimal("80.652354")
EXPECTED_HUMANOID_TARGETED_FULL_HOURS = Decimal("295.5")
EXPECTED_CHARGING_SAVED_SEQUENCE: tuple[Decimal, ...] = (
    Decimal("65"),
    Decimal("0"),
    Decimal("6"),
    Decimal("102"),
)

# CODATA 2018 Stefan-Boltzmann & passive 290 K radiator constants matching
# closure-trade-summary.csv and deep-space-radiator-o2-closure.json.
STEFAN_BOLTZMANN_SIGMA = Decimal("5.670374419e-8")
PASSIVE_RADIATOR_EMISSIVITY = Decimal("0.85")
PASSIVE_RADIATOR_TEMP_K = Decimal("290")
NOMINAL_RADIATOR_AREA_M2 = Decimal("50")
DEEP_SPACE_SINK_CASES: tuple[tuple[str, Decimal], ...] = (
    ("deep_space_cruise_nominal_50K", Decimal("50")),
    ("sunlit_near_planet_conservative_200K", Decimal("200")),
    ("warm_planetary_high_beta_stress_240K", Decimal("240")),
)
RADIATOR_AREAL_MASS_SWEEP_KG_M2: tuple[Decimal, ...] = (
    Decimal("5"),
    Decimal("8"),
    Decimal("10"),
    Decimal("12"),
)

# Pocket Pal deep-space-ship instantaneous burst parameters.
POCKET_PAL_UNIT_BURST_KW = POCKET_PAL_KWH_PER_ROBOT_HOUR  # 2.0 kW per active unit
SIMULTANEOUS_TWO_UNIT_BURST_KW = POCKET_PAL_UNIT_BURST_KW * TWO  # 4.0 kW
STAGGERED_ONE_UNIT_BURST_KW = POCKET_PAL_UNIT_BURST_KW  # 2.0 kW
PEAK_BURST_SAVED_KW = SIMULTANEOUS_TWO_UNIT_BURST_KW - STAGGERED_ONE_UNIT_BURST_KW  # 2.0 kW
DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY = Decimal("3")
DEEP_SPACE_TWO_UNIT_DAILY_AVG_KW = Decimal("0.5")  # 12 kWh/d / 24 h
DEEP_SPACE_ONE_UNIT_DAILY_AVG_KW = Decimal("0.25")  # 6 kWh/d / 24 h

# Canonical Stage-0 -> Stage-4 engineering gate sequence (strictly fail-closed).
STAGE_GATE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "stage_id": "STAGE-0",
        "stage_code": "cad_and_tolerance_specification",
        "title": "Stage 0: CAD, Tolerance Stackup & Material Specification",
        "description": (
            "Parametric CAD geometry, GD&T tolerance stackup, material and mass BOM, "
            "and versioned engineering drawings matching measured hardware references."
        ),
        "required_evidence": [
            "Versioned CAD geometry in machine-cad-agent with measured mating dimensions",
            "GD&T tolerance stackup and structural/fastener FEA review",
            "Released BOM with measured part_mass_kg and feedstock specification (currently null)",
        ],
        "fail_closed_block_rule": (
            "Blocked at concept_only_unreleased while part_mass_kg is null, hardware "
            "references remain unmeasured, and manufacturing_release/fabrication_release=false."
        ),
        "default_status": "concept_only_unreleased",
    },
    {
        "stage_id": "STAGE-1",
        "stage_code": "bench_fixture_verification",
        "title": "Stage 1: Bench Fixture & Prototype Verification",
        "description": (
            "Physical bench test fixture fabrication, coupon dimensional metrology, "
            "mechanical/coupler fitment, and repeatable inert bench cycle verification."
        ),
        "required_evidence": [
            "Stage 0 sign-off and fabrication_release=true for inert bench test coupon",
            "Dimensional metrology report and bench fixture fitment inspection",
            "Inert bench durability, wear, and leak/containment test logs",
        ],
        "fail_closed_block_rule": (
            "Blocked until Stage 0 passes and verified bench fixture metrology exists "
            "(eligible_for_fabrication=false)."
        ),
        "default_status": "blocked",
    },
    {
        "stage_id": "STAGE-2",
        "stage_code": "reachability_and_ik_poses",
        "title": "Stage 2: Whole-Body Reachability, IK Poses & Contact Simulation",
        "description": (
            "Whole-body inverse kinematics pose coverage (checked_poses > 0), collision "
            "and spill-envelope margins, and dynamic balance/anchoring contact simulation."
        ),
        "required_evidence": [
            "Whole-body kinematic and contact simulation across target workstation poses (checked_poses > 0)",
            "Verified balance/anchoring reaction loads for terrestrial and microgravity mounts",
            "Collision, tether, and spill-envelope clearance verification across site racks/benches",
        ],
        "fail_closed_block_rule": (
            "Blocked while checked_poses == 0 and robots/pocket-pal/profile.json records "
            "whole_body_simulation='missing' and balance_and_contact='missing'."
        ),
        "default_status": "blocked",
    },
    {
        "stage_id": "STAGE-3",
        "stage_code": "safety_rated_force_torque_and_interlock",
        "title": "Stage 3: Safety-Rated Force/Torque Limiting & Interlock Qualification",
        "description": (
            "Calibrated wrist force/torque limiting, measured emergency stopping time and "
            "distance, protective functions, and electrical/fluid hardware interlock verification."
        ),
        "required_evidence": [
            "Measured stopping performance under worst-case end-effector payload and inertia",
            "Safety-rated wrist force/torque and pinch-force limiting certification",
            "Hardware E-stop, wet/electrical isolation, and S2_human_in_loop interlock test records",
        ],
        "fail_closed_block_rule": (
            "Blocked while robots/pocket-pal/profile.json records measured_stopping='missing' "
            "and protective_functions='missing'."
        ),
        "default_status": "blocked",
    },
    {
        "stage_id": "STAGE-4",
        "stage_code": "sterile_and_orbital_qualification",
        "title": "Stage 4: Sterile, Bio-Containment, Orbital/Microgravity & Site-Authority Qualification",
        "description": (
            "Independent sterile fluid-path or bio-containment qualification (where applicable), "
            "orbital/microgravity anchoring and thermal-vacuum qualification, and formal "
            "human-authority sign-off on BG-001..015."
        ),
        "required_evidence": [
            "Independent sterile/cleanability validation if any non-inert fluid path is sought (sterile_fluid_path=false)",
            "Microgravity/orbital anchoring, thermal rejection, and zero-ISRU spares qualification for space sites",
            "Formal human-authority acceptance across all 15 BG-001..015 gates and owner review sign-off",
        ],
        "fail_closed_block_rule": (
            "Blocked while sterile_fluid_path=false, physical_flight_ready=false, "
            "habitability_assessed=false, physical_operation_authorized=false, and "
            "BG-001..015 remain UNRESOLVED."
        ),
        "default_status": "blocked",
    },
)

STAGE_IDS: tuple[str, ...] = tuple(stage["stage_id"] for stage in STAGE_GATE_DEFINITIONS)

# Part-specific verification notes mapped by CAP-INC part_id (10 active parts).
PART_SPECIFIC_VERIFICATION: dict[str, dict[str, str]] = {
    "CAP01-PART-01": {
        "STAGE-0": "Quick-change wrist kinematic mount datum tolerances, fastener preload, and alloy spec unreleased.",
        "STAGE-1": "Bench coupling repeatability and radial/axial runout fixture test not performed.",
        "STAGE-2": "Wrist collar mass/inertia and diagnostic rack IK pose reachability unverified (checked_poses=0).",
        "STAGE-3": "Breakaway torque limit and wrist F/T overload interlock unmeasured.",
        "STAGE-4": "Microgravity latch retention and BG-001..015 site authority sign-off unresolved.",
    },
    "CAP01-PART-02": {
        "STAGE-0": "Optical stage-indexing cradle and brightfield cassette datum drawings unreleased.",
        "STAGE-1": "Optical bench registration repeatability and vibration-damping coupon test not performed.",
        "STAGE-2": "Microscope bench approach and optical collision-envelope IK sweep unverified (checked_poses=0).",
        "STAGE-3": "Contact force ceiling against optical stage glass and E-stop recovery unmeasured.",
        "STAGE-4": "Bio-lab inert-handoff boundary audit (sterile_fluid_path=false) and orbital qualification unresolved.",
    },
    "CAP01-PART-03": {
        "STAGE-0": "Leak-detector wand, thermal probe, and airframe dock shroud CAD/thermal tolerances unreleased.",
        "STAGE-1": "Bench probe retention and calibration-dock seating verification not performed.",
        "STAGE-2": "Habitat bulkhead/thermal-loop inspection IK poses unverified (checked_poses=0).",
        "STAGE-3": "Probe contact-force limit and live electrical/thermal loop interlock unmeasured.",
        "STAGE-4": "Orbital/deep-space cabin sensor calibration protocol and BG-001..015 authority unresolved.",
    },
    "CAP02-PART-01": {
        "STAGE-0": "Peristaltic pump-head coupler and dripless quick-disconnect manifold GD&T drawings unreleased.",
        "STAGE-1": "Inert water/dye pressure-cycle, seal-wear, and zero-drip bench fixture test not performed.",
        "STAGE-2": "Water-loop rack clearance and spill-envelope IK poses unverified (checked_poses=0).",
        "STAGE-3": "Coupler mating-force limit, pressure-relief interlock, and wet electrical isolation unmeasured.",
        "STAGE-4": "Potable/wet-lab material compatibility (sterile_fluid_path=false) and microgravity fluid containment unresolved.",
    },
    "CAP02-PART-02": {
        "STAGE-0": "Closed inert-fluid dosing manifold carriage and syringe actuator housing CAD/BOM unreleased.",
        "STAGE-1": "Inert volumetric dosing accuracy and stall-detection bench fixture test not performed.",
        "STAGE-2": "Benchtop dosing reach and spill-clearance IK poses unverified (checked_poses=0).",
        "STAGE-3": "Actuator pinch-force limit, over-pressure cutoff, and E-stop safe-state unmeasured.",
        "STAGE-4": "Independent sterile fluid-path boundary (sterile_fluid_path=false) and orbital containment unresolved.",
    },
    "CAP02-PART-03": {
        "STAGE-0": "Spill-containment drip tray, tubing clips, and calibration-beaker nest CAD/material spec unreleased.",
        "STAGE-1": "Inert spill-capture volume and clip retention bench test not performed.",
        "STAGE-2": "Tray placement and tubing-snag avoidance IK poses unverified (checked_poses=0).",
        "STAGE-3": "Slip/tip force margin and wet-surface isolation interlock unmeasured.",
        "STAGE-4": "Microgravity capillary-containment substitute qualification (sterile_fluid_path=false) unresolved.",
    },
    "CAP03-PART-01": {
        "STAGE-0": "Compliant soft-jaw elastomer finger molds and gripper pad durometer/CAD spec unreleased.",
        "STAGE-1": "Elastomer cure repeatability, cyclic fatigue, and inert crop-surrogate bench test not performed.",
        "STAGE-2": "CEA grow-tray and rural parcel harvesting IK reachability unverified (checked_poses=0).",
        "STAGE-3": "Pinch-force ceiling, compliant slip recovery, and food-contact safety review unmeasured.",
        "STAGE-4": "Earth terrestrial parcel trial, CEA hygiene boundary, and orbital crop-tray qualification unresolved.",
    },
    "CAP03-PART-02": {
        "STAGE-0": "Lightweight shear-blade wrist carrier and CEA grow-tray indexing rail guide CAD/BOM unreleased.",
        "STAGE-1": "Shear alignment, blade-guard retention, and tray-rail friction bench test not performed.",
        "STAGE-2": "Tray-indexing and guarded-shear clearance IK poses unverified (checked_poses=0).",
        "STAGE-3": "Guarded shear-blade safety interlock, force cutoff, and measured stopping unmeasured.",
        "STAGE-4": "Terrestrial field trial, crew shared-workspace safety approval, and orbital debris/FOD qualification unresolved.",
    },
    "CAP05-PART-01": {
        "STAGE-0": "Quick-disconnect drip-emitter wrench and irrigation valve-collar tool CAD/torque spec unreleased.",
        "STAGE-1": "Bench valve-collar engagement, torque repeatability, and wear coupon test not performed.",
        "STAGE-2": "Dense irrigation manifold reach and obstructed-aisle IK poses unverified (checked_poses=0).",
        "STAGE-3": "Torque-limited valve actuation ceiling and wet-environment electrical isolation unmeasured.",
        "STAGE-4": "Earth parcel irrigation trial, habitat water-loop isolation sign-off, and orbital capillary qualification unresolved.",
    },
    "CAP05-PART-02": {
        "STAGE-0": "Irrigation tubing flush-coupler adapter and manifold line-retention clip CAD/material spec unreleased.",
        "STAGE-1": "Bench flush-coupler sealing under inert pressure and clip pull-out test not performed.",
        "STAGE-2": "Tubing routing and manifold clip seating IK poses unverified (checked_poses=0).",
        "STAGE-3": "Insertion-force limiting, leak-shutoff interlock, and E-stop depressurization unmeasured.",
        "STAGE-4": "Microgravity capillary-hydroponics servicing qualification and BG-001..015 authority unresolved.",
    },
}

REQUIRED_TRUE_BOUNDARY_FLAGS: tuple[str, ...] = (
    "counterfactual_simulation_only",
    "gates_unresolved",
    "human_review_required",
    "simulation_only",
    "synthetic",
)
REQUIRED_FALSE_BOUNDARY_FLAGS: tuple[str, ...] = (
    "consumable_mass_kg_imputed",
    "eligible_for_fabrication",
    "fabrication_release",
    "habitability_assessed",
    "hardware_readiness_claimed",
    "manufacturing_release",
    "part_mass_kg_imputed",
    "physical_flight_ready",
    "physical_operation_authorized",
    "sterile_fluid_path",
)


def _fmt_2dp(value: Decimal) -> str:
    """Format a finite Decimal rounded to exactly 2 decimal places (ROUND_HALF_EVEN)."""
    return format(value.quantize(QUANT_2, rounding=ROUND_HALF_EVEN), "f")


def _parse_bool_csv(raw: str, field: str) -> bool:
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise TaskContractError(f"{field} must be 'true' or 'false', got {raw!r}")


def _parse_int_csv(raw: str, field: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise TaskContractError(f"{field} must be an integer, got {raw!r}") from exc
    if value < 0:
        raise TaskContractError(f"{field} must be non-negative, got {value}")
    return value


def _parse_nonneg_csv(raw: str, field: str) -> Decimal:
    try:
        return parse_nonneg_decimal_str(raw)
    except ValueError as exc:
        raise TaskContractError(f"{field}: {exc}") from exc


def _parse_signed_csv(raw: str, field: str) -> Decimal:
    try:
        return parse_signed_decimal_str(raw)
    except ValueError as exc:
        raise TaskContractError(f"{field}: {exc}") from exc


def _read_csv_with_header(
    path: Path,
    expected_columns: tuple[str, ...],
    label: str,
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    verify_pin: bool = False,
) -> tuple[list[dict[str, str]], bytes, str]:
    """Read a UTF-8 CSV, validate exact header columns, and optionally verify pins."""
    if not path.is_file():
        raise TaskContractError(f"missing {label}: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read {label} {path}: {exc}") from exc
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
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"{label} {path} is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != expected_columns:
        raise TaskContractError(
            f"{label} header mismatch at {path}: expected {list(expected_columns)!r}, "
            f"got {reader.fieldnames!r}"
        )
    rows: list[dict[str, str]] = []
    for idx, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(f"{label} malformed row {idx} at {path}")
        rows.append(dict(row))
    return rows, raw, digest


def _parse_site_summary_v6(
    path: Path,
    declared_sites: list[str],
    *,
    verify_pin: bool = False,
) -> tuple[dict[str, dict[str, Any]], bytes, str]:
    rows, raw, digest = _read_csv_with_header(
        path,
        SITE_SUMMARY_V6_CSV_COLUMNS,
        "settlement-006 site-summary.csv",
        expected_bytes=PINNED_SITE_SUMMARY_V6_CSV_BYTES,
        expected_sha256=PINNED_SITE_SUMMARY_V6_CSV_SHA256,
        verify_pin=verify_pin,
    )
    by_site: dict[str, dict[str, Any]] = {}
    for row in rows:
        site_id = row["site_id"]
        if site_id in by_site:
            raise TaskContractError(f"duplicate site_id in site-summary.csv: {site_id!r}")
        if row["primary_tie_break_mode"] != PRIMARY_TIE_BREAK_MODE:
            raise TaskContractError(
                f"site-summary.csv {site_id} primary_tie_break_mode must be "
                f"{PRIMARY_TIE_BREAK_MODE!r}, got {row['primary_tie_break_mode']!r}"
            )
        by_site[site_id] = {
            "site_id": site_id,
            "tier": row["tier"],
            "primary_tie_break_mode": row["primary_tie_break_mode"],
            "task_unit_count": _parse_int_csv(row["task_unit_count"], f"{site_id}.task_unit_count"),
            "total_demand_hours": _parse_nonneg_csv(row["total_demand_hours"], f"{site_id}.total_demand_hours"),
            "automated_hours": _parse_nonneg_csv(row["automated_hours"], f"{site_id}.automated_hours"),
            "crew_hours": _parse_nonneg_csv(row["crew_hours"], f"{site_id}.crew_hours"),
            "unallocated_hours": _parse_nonneg_csv(row["unallocated_hours"], f"{site_id}.unallocated_hours"),
            "s2_or_lower_crew_and_unallocated_hours": _parse_nonneg_csv(
                row["s2_or_lower_crew_and_unallocated_hours"], f"{site_id}.s2_or_lower"
            ),
            "s3_crew_hours": _parse_nonneg_csv(row["s3_crew_hours"], f"{site_id}.s3_crew_hours"),
            "automation_fraction": _parse_nonneg_csv(row["automation_fraction"], f"{site_id}.automation_fraction"),
            "humanoid_hours": _parse_nonneg_csv(row["humanoid_hours"], f"{site_id}.humanoid_hours"),
            "fabrication_bay_hours": _parse_nonneg_csv(
                row["fabrication_bay_hours"], f"{site_id}.fabrication_bay_hours"
            ),
            "settlement_002_frozen_crosscheck_status": row["settlement_002_frozen_crosscheck_status"],
            "settlement_002_adjusted_14_repo_status": row["settlement_002_adjusted_14_repo_status"],
        }
    if list(by_site.keys()) != declared_sites:
        raise TaskContractError(
            f"site-summary.csv site order mismatch: expected {declared_sites!r}, "
            f"got {list(by_site.keys())!r}"
        )
    return by_site, raw, digest


def _parse_counterfactual_v6(
    path: Path,
    declared_sites: list[str],
    *,
    verify_pin: bool = False,
) -> tuple[dict[str, dict[str, dict[str, Any]]], bytes, str]:
    rows, raw, digest = _read_csv_with_header(
        path,
        COUNTERFACTUAL_V6_CSV_COLUMNS,
        "settlement-006 counterfactual-cap-inc.csv",
        expected_bytes=PINNED_COUNTERFACTUAL_V6_CSV_BYTES,
        expected_sha256=PINNED_COUNTERFACTUAL_V6_CSV_SHA256,
        verify_pin=verify_pin,
    )
    by_scenario: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        sc = row["scenario_name"]
        site_id = row["site_id"]
        if sc not in COUNTERFACTUAL_V6_SCENARIO_ORDER:
            raise TaskContractError(f"unexpected counterfactual scenario_name: {sc!r}")
        if row["primary_tie_break_mode"] != PRIMARY_TIE_BREAK_MODE:
            raise TaskContractError(
                f"counterfactual {sc}/{site_id} primary_tie_break_mode must be "
                f"{PRIMARY_TIE_BREAK_MODE!r}"
            )
        if not _parse_bool_csv(row["counterfactual_simulation_only"], f"{sc}/{site_id}.counterfactual_simulation_only"):
            raise TaskContractError(f"{sc}/{site_id}: counterfactual_simulation_only must be true")
        if row["readiness"] != HUMANOID_READINESS:
            raise TaskContractError(f"{sc}/{site_id}: readiness must be {HUMANOID_READINESS!r}")
        if _parse_bool_csv(row["physical_operation_authorized"], f"{sc}/{site_id}.physical_operation_authorized"):
            raise TaskContractError(f"{sc}/{site_id}: physical_operation_authorized must be false")
        if _parse_bool_csv(row["sterile_fluid_path"], f"{sc}/{site_id}.sterile_fluid_path"):
            raise TaskContractError(f"{sc}/{site_id}: sterile_fluid_path must be false")
        if row["gates_status"] != "BG-001..015 UNRESOLVED":
            raise TaskContractError(f"{sc}/{site_id}: gates_status must be 'BG-001..015 UNRESOLVED'")

        if site_id == "PORTFOLIO_TOTAL":
            sat_val: bool | int = _parse_int_csv(row["humanoid_saturated"], f"{sc}/PORTFOLIO_TOTAL.humanoid_saturated")
        else:
            sat_val = _parse_bool_csv(row["humanoid_saturated"], f"{sc}/{site_id}.humanoid_saturated")

        parsed = {
            "scenario_name": sc,
            "site_id": site_id,
            "tier": row["tier"],
            "total_demand_hours": _parse_nonneg_csv(row["total_demand_hours"], f"{sc}/{site_id}.total_demand_hours"),
            "automated_hours": _parse_nonneg_csv(row["automated_hours"], f"{sc}/{site_id}.automated_hours"),
            "crew_hours": _parse_nonneg_csv(row["crew_hours"], f"{sc}/{site_id}.crew_hours"),
            "unallocated_hours": _parse_nonneg_csv(row["unallocated_hours"], f"{sc}/{site_id}.unallocated_hours"),
            "s2_or_lower_crew_and_unallocated_hours": _parse_nonneg_csv(
                row["s2_or_lower_crew_and_unallocated_hours"], f"{sc}/{site_id}.s2_or_lower"
            ),
            "s3_crew_hours": _parse_nonneg_csv(row["s3_crew_hours"], f"{sc}/{site_id}.s3_crew_hours"),
            "automation_fraction": _parse_nonneg_csv(row["automation_fraction"], f"{sc}/{site_id}.automation_fraction"),
            "humanoid_capacity_hours": _parse_nonneg_csv(
                row["humanoid_capacity_hours"], f"{sc}/{site_id}.humanoid_capacity_hours"
            ),
            "humanoid_added_capacity_hours_vs_baseline": _parse_nonneg_csv(
                row["humanoid_added_capacity_hours_vs_baseline"], f"{sc}/{site_id}.added_cap"
            ),
            "humanoid_allocated_hours": _parse_nonneg_csv(
                row["humanoid_allocated_hours"], f"{sc}/{site_id}.humanoid_allocated_hours"
            ),
            "humanoid_remaining_hours": _parse_nonneg_csv(
                row["humanoid_remaining_hours"], f"{sc}/{site_id}.humanoid_remaining_hours"
            ),
            "humanoid_saturated": sat_val,
            "fabrication_bay_allocated_hours": _parse_nonneg_csv(
                row["fabrication_bay_allocated_hours"], f"{sc}/{site_id}.fabrication_bay_allocated_hours"
            ),
            "pocket_pal_capacity_charging_kwh_per_week": _parse_nonneg_csv(
                row["pocket_pal_capacity_charging_kwh_per_week"], f"{sc}/{site_id}.pp_cap_kwh"
            ),
            "pocket_pal_allocated_charging_kwh_per_week": _parse_nonneg_csv(
                row["pocket_pal_allocated_charging_kwh_per_week"], f"{sc}/{site_id}.pp_alloc_kwh"
            ),
            "crew_hours_freed_vs_baseline": _parse_nonneg_csv(
                row["crew_hours_freed_vs_baseline"], f"{sc}/{site_id}.crew_freed"
            ),
            "legacy_standard_humanoid_allocated_hours": _parse_nonneg_csv(
                row["legacy_standard_humanoid_allocated_hours"], f"{sc}/{site_id}.std_hum_alloc"
            ),
            "legacy_standard_fabrication_bay_allocated_hours": _parse_nonneg_csv(
                row["legacy_standard_fabrication_bay_allocated_hours"], f"{sc}/{site_id}.std_fab_alloc"
            ),
            "legacy_standard_pocket_pal_allocated_charging_kwh_per_week": _parse_nonneg_csv(
                row["legacy_standard_pocket_pal_allocated_charging_kwh_per_week"], f"{sc}/{site_id}.std_pp_kwh"
            ),
            "charging_saved_vs_legacy_standard_kwh_per_week": _parse_signed_csv(
                row["charging_saved_vs_legacy_standard_kwh_per_week"], f"{sc}/{site_id}.saved_kwh"
            ),
            "crew_delta_vs_legacy_standard_hours": _parse_signed_csv(
                row["crew_delta_vs_legacy_standard_hours"], f"{sc}/{site_id}.crew_delta"
            ),
        }
        sc_map = by_scenario.setdefault(sc, {})
        if site_id in sc_map:
            raise TaskContractError(f"duplicate counterfactual row for {sc}/{site_id}")
        sc_map[site_id] = parsed

    if tuple(by_scenario.keys()) != COUNTERFACTUAL_V6_SCENARIO_ORDER:
        raise TaskContractError(
            f"counterfactual scenario order mismatch: expected "
            f"{list(COUNTERFACTUAL_V6_SCENARIO_ORDER)!r}, got {list(by_scenario.keys())!r}"
        )
    expected_keys = list(declared_sites) + ["PORTFOLIO_TOTAL"]
    for sc, sc_map in by_scenario.items():
        if list(sc_map.keys()) != expected_keys:
            raise TaskContractError(
                f"counterfactual {sc} site rows mismatch: expected {expected_keys!r}, "
                f"got {list(sc_map.keys())!r}"
            )
    return by_scenario, raw, digest


def _parse_energy_thermal_v6(
    path: Path,
    declared_sites: list[str],
    *,
    verify_pin: bool = False,
) -> tuple[dict[str, dict[str, str]], bytes, str]:
    rows, raw, digest = _read_csv_with_header(
        path,
        ENERGY_THERMAL_V6_CSV_COLUMNS,
        "settlement-006 energy-thermal-overlay.csv",
        expected_bytes=PINNED_ENERGY_THERMAL_V6_CSV_BYTES,
        expected_sha256=PINNED_ENERGY_THERMAL_V6_CSV_SHA256,
        verify_pin=verify_pin,
    )
    by_site: dict[str, dict[str, str]] = {}
    for row in rows:
        site_id = row["site_id"]
        if site_id in by_site:
            raise TaskContractError(f"duplicate site_id in energy-thermal-overlay.csv: {site_id!r}")
        by_site[site_id] = row
    expected_keys = list(declared_sites) + ["PORTFOLIO_TOTAL"]
    if list(by_site.keys()) != expected_keys:
        raise TaskContractError(
            f"energy-thermal-overlay.csv site order mismatch: expected {expected_keys!r}, "
            f"got {list(by_site.keys())!r}"
        )
    return by_site, raw, digest


def _parse_closure_trade_v6(
    path: Path,
    *,
    verify_pin: bool = False,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], bytes, str]:
    rows, raw, digest = _read_csv_with_header(
        path,
        CLOSURE_TRADE_V6_CSV_COLUMNS,
        "settlement-006 closure-trade-summary.csv",
        expected_bytes=PINNED_CLOSURE_TRADE_V6_CSV_BYTES,
        expected_sha256=PINNED_CLOSURE_TRADE_V6_CSV_SHA256,
        verify_pin=verify_pin,
    )
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["study_id"], row["category"], row["site_or_case_id"])
        if key in index:
            raise TaskContractError(f"duplicate row in closure-trade-summary.csv: {key!r}")
        if _parse_bool_csv(row["physical_flight_ready"], f"{key}.physical_flight_ready"):
            raise TaskContractError(f"{key}: physical_flight_ready must be false")
        if _parse_bool_csv(row["habitability_assessed"], f"{key}.habitability_assessed"):
            raise TaskContractError(f"{key}: habitability_assessed must be false")
        if row["sustainability"] != "not_assessed":
            raise TaskContractError(f"{key}: sustainability must be 'not_assessed'")
        if row["gates_status"] != "BG-001..015 UNRESOLVED":
            raise TaskContractError(f"{key}: gates_status must be 'BG-001..015 UNRESOLVED'")
        index[key] = row
    return index, raw, digest


def verify_vendored_hub_phase3_csvs(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    site_summary_csv_path: Path | None = None,
    counterfactual_csv_path: Path | None = None,
    energy_thermal_csv_path: Path | None = None,
    closure_trade_csv_path: Path | None = None,
    verify_pin: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify byte counts and SHA-256 pins of all four vendored Hub Phase-3 CSVs."""
    root = Path(repo_root).resolve()
    specs = (
        (
            "site_summary_csv",
            DEFAULT_SITE_SUMMARY_V6_CSV_RELPATH,
            site_summary_csv_path,
            PINNED_SITE_SUMMARY_V6_CSV_BYTES,
            PINNED_SITE_SUMMARY_V6_CSV_SHA256,
        ),
        (
            "counterfactual_cap_inc_csv",
            DEFAULT_COUNTERFACTUAL_V6_CSV_RELPATH,
            counterfactual_csv_path,
            PINNED_COUNTERFACTUAL_V6_CSV_BYTES,
            PINNED_COUNTERFACTUAL_V6_CSV_SHA256,
        ),
        (
            "energy_thermal_overlay_csv",
            DEFAULT_ENERGY_THERMAL_V6_CSV_RELPATH,
            energy_thermal_csv_path,
            PINNED_ENERGY_THERMAL_V6_CSV_BYTES,
            PINNED_ENERGY_THERMAL_V6_CSV_SHA256,
        ),
        (
            "closure_trade_summary_csv",
            DEFAULT_CLOSURE_TRADE_V6_CSV_RELPATH,
            closure_trade_csv_path,
            PINNED_CLOSURE_TRADE_V6_CSV_BYTES,
            PINNED_CLOSURE_TRADE_V6_CSV_SHA256,
        ),
    )
    out: dict[str, dict[str, Any]] = {}
    for key, relpath, override, exp_bytes, exp_sha in specs:
        path = Path(override) if override is not None else root / relpath
        if not path.is_file():
            raise TaskContractError(f"missing vendored Hub Phase-3 CSV: {relpath}")
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if verify_pin:
            if len(raw) != exp_bytes:
                raise TaskContractError(
                    f"vendored {relpath} byte-size mismatch: expected {exp_bytes}, got {len(raw)}"
                )
            if digest != exp_sha:
                raise TaskContractError(
                    f"vendored {relpath} SHA-256 mismatch: expected {exp_sha}, got {digest}"
                )
        out[key] = {
            "path": relpath,
            "bytes": len(raw),
            "sha256": digest,
        }
    return out


def _radiative_net_flux_w_per_m2(t_sink_k: Decimal) -> Decimal:
    """Compute exact net radiative flux W/m^2 = eps * sigma * (T_rad^4 - T_sink^4)."""
    return (
        PASSIVE_RADIATOR_EMISSIVITY
        * STEFAN_BOLTZMANN_SIGMA
        * (PASSIVE_RADIATOR_TEMP_K**4 - t_sink_k**4)
    )


def _check_no_host_workspace_paths(obj: Any, prefix: str, errors: list[str]) -> None:
    forbidden = "/" + "workspace/"
    if isinstance(obj, str):
        if forbidden in obj:
            errors.append(f"{prefix}: contains forbidden host path prefix {forbidden!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and forbidden in k:
                errors.append(f"{prefix}.{k}: key contains forbidden host path prefix")
            _check_no_host_workspace_paths(v, f"{prefix}.{k}", errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_host_workspace_paths(item, f"{prefix}[{idx}]", errors)


def build_settlement_006_audit(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    site_summary_csv_path: Path | None = None,
    counterfactual_csv_path: Path | None = None,
    energy_thermal_csv_path: Path | None = None,
    closure_trade_csv_path: Path | None = None,
    scenario_path: Path | None = None,
    contribution_path: Path | None = None,
    capability_roadmap_path: Path | None = None,
    fleet_relief_path: Path | None = None,
    profile_path: Path | None = None,
    verify_pins: bool = False,
) -> dict[str, Any]:
    """Build and validate the canonical settlement-006 Phase 4.2 audit artifact."""
    root = Path(repo_root).resolve()

    ss_path = (
        Path(site_summary_csv_path)
        if site_summary_csv_path is not None
        else root / DEFAULT_SITE_SUMMARY_V6_CSV_RELPATH
    )
    cf_path = (
        Path(counterfactual_csv_path)
        if counterfactual_csv_path is not None
        else root / DEFAULT_COUNTERFACTUAL_V6_CSV_RELPATH
    )
    et_path = (
        Path(energy_thermal_csv_path)
        if energy_thermal_csv_path is not None
        else root / DEFAULT_ENERGY_THERMAL_V6_CSV_RELPATH
    )
    ct_path = (
        Path(closure_trade_csv_path)
        if closure_trade_csv_path is not None
        else root / DEFAULT_CLOSURE_TRADE_V6_CSV_RELPATH
    )
    scen_path = (
        Path(scenario_path)
        if scenario_path is not None
        else root / DEFAULT_SCENARIO_V6_RELPATH
    )
    contrib_path = (
        Path(contribution_path)
        if contribution_path is not None
        else root / DEFAULT_OPERATIONS_CONTRIBUTION_V6_RELPATH
    )
    roadmap_path = (
        Path(capability_roadmap_path)
        if capability_roadmap_path is not None
        else root / DEFAULT_CAPABILITY_ROADMAP_RELPATH
    )
    relief_path = (
        Path(fleet_relief_path)
        if fleet_relief_path is not None
        else root / DEFAULT_FLEET_RELIEF_RELPATH
    )
    prof_path = (
        Path(profile_path)
        if profile_path is not None
        else root / DEFAULT_PROFILE_RELPATH
    )

    # 1. Load & verify scenario, contract, frozen Phase-2 contribution, roadmap, fleet-relief, profile.
    contract_bytes, contract_sha = verify_vendored_contract_v6(
        repo_root=root, verify_pin=verify_pins
    )
    try:
        scenario, scenario_sha = load_scenario(scen_path)
        scenario_raw = scen_path.read_bytes()
    except (OSError, ContractError) as exc:
        raise TaskContractError(f"invalid settlement-006 scenario {scen_path}: {exc}") from exc

    if (
        scenario.get("schema") != SCENARIO_V6_SCHEMA
        or scenario.get("scenario_id") != EXPECTED_SCENARIO_V6_ID
    ):
        raise TaskContractError(
            f"expected {SCENARIO_V6_SCHEMA} / {EXPECTED_SCENARIO_V6_ID} at {scen_path}"
        )
    if verify_pins:
        if len(scenario_raw) != PINNED_SCENARIO_V6_BYTES or scenario_sha != PINNED_SCENARIO_V6_SHA256:
            raise TaskContractError("vendored settlement-006 scenario pin mismatch")

    try:
        contrib, contrib_raw = load_strict_json(contrib_path)
    except (OSError, ContractError) as exc:
        raise TaskContractError(
            f"cannot read settlement-006 operations-contribution.json: {exc}"
        ) from exc
    contrib_sha = sha256_bytes(contrib_raw)
    if verify_pins:
        if len(contrib_raw) != PINNED_CONTRIBUTION_V6_BYTES or contrib_sha != PINNED_CONTRIBUTION_V6_SHA256:
            raise TaskContractError(
                "frozen Phase-2 operations-contribution.json pin mismatch"
            )
    contrib_errors = validate_contribution(
        contrib, scenario, scenario_sha, repo_root=root, raise_on_error=False
    )
    if contrib_errors:
        raise TaskContractError(
            "invalid settlement-006 operations-contribution.json: " + "; ".join(contrib_errors)
        )

    roadmap, roadmap_sha = _load_json_object(roadmap_path, "settlement-003 capability roadmap")
    roadmap_bytes = roadmap_path.read_bytes()
    roadmap_errors = validate_capability_roadmap(roadmap)
    if roadmap_errors:
        raise TaskContractError(
            "invalid settlement-003 capability-roadmap.json: " + "; ".join(roadmap_errors)
        )

    fleet_relief, relief_sha = _load_json_object(
        relief_path, "settlement-004 fleet-relief analysis"
    )
    relief_bytes = relief_path.read_bytes()
    relief_errors = validate_fleet_relief_analysis(fleet_relief)
    if relief_errors:
        raise TaskContractError(
            "invalid settlement-004 fleet-relief-analysis.json: " + "; ".join(relief_errors)
        )

    profile, profile_sha = _load_json_object(prof_path, "Pocket Pal robot profile")
    profile_bytes = prof_path.read_bytes()
    _validate_pocket_pal_profile(profile)

    declared_sites = [site["site_id"] for site in scenario["sites"]]
    site_tiers = {site["site_id"]: site["tier"] for site in scenario["sites"]}

    # 2. Parse & cross-validate all 4 vendored Hub Phase-3 CSVs.
    site_summary, ss_raw, ss_sha = _parse_site_summary_v6(
        ss_path, declared_sites, verify_pin=verify_pins
    )
    counterfactual, cf_raw, cf_sha = _parse_counterfactual_v6(
        cf_path, declared_sites, verify_pin=verify_pins
    )
    energy_thermal, et_raw, et_sha = _parse_energy_thermal_v6(
        et_path, declared_sites, verify_pin=verify_pins
    )
    closure_trade, ct_raw, ct_sha = _parse_closure_trade_v6(
        ct_path, verify_pin=verify_pins
    )

    # Cross-check baseline counterfactual vs site-summary CSV.
    cf_base = counterfactual["baseline_r0"]
    for site_id in declared_sites:
        ss_row = site_summary[site_id]
        cf_row = cf_base[site_id]
        for field_ss, field_cf in (
            ("total_demand_hours", "total_demand_hours"),
            ("automated_hours", "automated_hours"),
            ("crew_hours", "crew_hours"),
            ("s2_or_lower_crew_and_unallocated_hours", "s2_or_lower_crew_and_unallocated_hours"),
            ("s3_crew_hours", "s3_crew_hours"),
            ("humanoid_hours", "humanoid_allocated_hours"),
            ("fabrication_bay_hours", "fabrication_bay_allocated_hours"),
        ):
            if ss_row[field_ss] != cf_row[field_cf]:
                raise TaskContractError(
                    f"baseline mismatch between site-summary.csv and counterfactual-cap-inc.csv "
                    f"at {site_id}.{field_ss}: {ss_row[field_ss]} != {cf_row[field_cf]}"
                )

    # 3. Extract active CAP-INC-01/02/03/05 increments & 10 parts from capability-roadmap.json.
    roadmap_inc_by_id = {
        inc["increment_id"]: inc for inc in roadmap["capability_increments"]
    }
    for req_id in ACTIVE_CAP_INC_IDS + RETIRED_CAP_INC_IDS:
        if req_id not in roadmap_inc_by_id:
            raise TaskContractError(f"capability-roadmap.json missing {req_id}")

    per_site_fab_hours: dict[str, Decimal] = {site_id: ZERO for site_id in declared_sites}
    oce_7_additive = ZERO
    oce_7_machining = ZERO
    ship_kit_additive = ZERO
    ship_kit_machining = ZERO
    active_increments_summary: list[dict[str, Any]] = []
    active_parts_checklist: list[dict[str, Any]] = []

    for inc_id in ACTIVE_CAP_INC_IDS:
        inc = roadmap_inc_by_id[inc_id]
        inc_sites = list(inc["sites"])
        inc_h_per_site = parse_nonneg_decimal_str(inc["fabrication_bay_hours_per_site"])
        inc_total_h = parse_nonneg_decimal_str(inc["total_fabrication_bay_hours"])
        if inc_h_per_site * Decimal(len(inc_sites)) != inc_total_h:
            raise TaskContractError(
                f"{inc_id} fab hours mismatch: {inc_h_per_site} * {len(inc_sites)} != {inc_total_h}"
            )
        for site_id in inc_sites:
            if site_id not in OCE_SUPPORTED_7_SITES:
                raise TaskContractError(
                    f"{inc_id} references non-OCE-7-site {site_id!r}"
                )
            per_site_fab_hours[site_id] += inc_h_per_site

        inc_parts = list(inc["required_fabricated_parts"])
        inc_skill = inc["target_skills"][0]
        sum_parts_per_site = ZERO
        for part in inc_parts:
            part_id = part["part_id"]
            if part_id not in PART_SPECIFIC_VERIFICATION:
                raise TaskContractError(f"unexpected active part_id: {part_id!r}")
            h_unit = parse_nonneg_decimal_str(part["fabrication_bay_hours_per_unit"])
            u_site = int(part["units_per_site"])
            h_site = h_unit * Decimal(u_site)
            sum_parts_per_site += h_site
            process = part["process"]
            if process == "additive_fabrication":
                oce_7_additive += h_site * Decimal(len(inc_sites))
                ship_kit_additive += h_site
            elif process == "machining_welding":
                oce_7_machining += h_site * Decimal(len(inc_sites))
                ship_kit_machining += h_site
            else:
                raise TaskContractError(f"active hardware part {part_id} unexpected process {process!r}")

            if part.get("part_mass_kg") is not None:
                raise TaskContractError(f"{part_id}: part_mass_kg must remain null (not_assessed)")

            part_stage_gates: list[dict[str, Any]] = []
            for stage_def in STAGE_GATE_DEFINITIONS:
                sid = stage_def["stage_id"]
                part_stage_gates.append(
                    {
                        "stage_id": sid,
                        "stage_code": stage_def["stage_code"],
                        "title": stage_def["title"],
                        "status": stage_def["default_status"],
                        "gate_passed": False,
                        "part_specific_blocker": PART_SPECIFIC_VERIFICATION[part_id][sid],
                        "required_evidence": list(stage_def["required_evidence"]),
                    }
                )

            active_parts_checklist.append(
                {
                    "part_id": part_id,
                    "increment_id": inc_id,
                    "target_skill_id": inc_skill,
                    "description": part["description"],
                    "process": process,
                    "oce_fab_schedule_slot_category": part["oce_fab_schedule_slot_category"],
                    "fabrication_bay_hours_per_unit": fmt_decimal(h_unit),
                    "units_per_site": u_site,
                    "fabrication_bay_hours_per_site": fmt_decimal(h_site),
                    "oce_7_site_count": len(inc_sites),
                    "oce_7_site_total_fab_hours": fmt_decimal(h_site * Decimal(len(inc_sites))),
                    "deep_space_kit_applicable": True,
                    "deep_space_kit_fab_hours": fmt_decimal(h_site),
                    "part_mass_kg": None,
                    "part_mass_status": "not_assessed",
                    "current_readiness": HUMANOID_READINESS,
                    "highest_passed_stage": None,
                    "checked_poses": 0,
                    "sterile_fluid_path": False,
                    "physical_operation_authorized": False,
                    "simulation_only": True,
                    "manufacturing_release": False,
                    "fabrication_release": False,
                    "eligible_for_fabrication": False,
                    "human_review_required": True,
                    "bg_gates_status": "BG-001..015 UNRESOLVED",
                    "stage_gates": part_stage_gates,
                }
            )

        if sum_parts_per_site != inc_h_per_site:
            raise TaskContractError(
                f"{inc_id} part fab hours sum mismatch: {sum_parts_per_site} != {inc_h_per_site}"
            )

        active_increments_summary.append(
            {
                "increment_id": inc_id,
                "target_skill_id": inc_skill,
                "title": inc["title"],
                "part_count": len(inc_parts),
                "part_ids": [p["part_id"] for p in inc_parts],
                "oce_target_sites": inc_sites,
                "oce_target_site_count": len(inc_sites),
                "fab_hours_per_site": fmt_decimal(inc_h_per_site),
                "oce_7_site_total_fab_hours": fmt_decimal(inc_total_h),
                "deep_space_kit_fab_hours": fmt_decimal(inc_h_per_site),
                "full_8_site_total_fab_hours": fmt_decimal(inc_total_h + inc_h_per_site),
                "current_readiness": HUMANOID_READINESS,
                "checked_poses": 0,
                "sterile_fluid_path": False,
                "physical_operation_authorized": False,
                "simulation_only": True,
                "manufacturing_release": False,
                "fabrication_release": False,
                "eligible_for_fabrication": False,
            }
        )

    if len(active_parts_checklist) != EXPECTED_ACTIVE_PART_COUNT:
        raise TaskContractError(
            f"expected {EXPECTED_ACTIVE_PART_COUNT} active CAP-INC parts, got {len(active_parts_checklist)}"
        )

    # Optional deep-space-ship kit = 1 enclosed-site kit across CAP-INC-01/02/03/05 (45 h).
    ship_kit_fab_hours = ship_kit_additive + ship_kit_machining
    oce_7_fab_hours = sum((per_site_fab_hours[s] for s in OCE_SUPPORTED_7_SITES), ZERO)
    per_site_fab_hours["deep-space-ship"] = ship_kit_fab_hours
    full_8_fab_hours = oce_7_fab_hours + ship_kit_fab_hours

    if oce_7_fab_hours != EXPECTED_OCE_7_SITE_FAB_HOURS:
        raise TaskContractError(
            f"expected 7-site OCE fab hours {EXPECTED_OCE_7_SITE_FAB_HOURS}, got {oce_7_fab_hours}"
        )
    if ship_kit_fab_hours != EXPECTED_DEEP_SPACE_KIT_FAB_HOURS:
        raise TaskContractError(
            f"expected deep-space-ship kit fab hours {EXPECTED_DEEP_SPACE_KIT_FAB_HOURS}, "
            f"got {ship_kit_fab_hours}"
        )
    if full_8_fab_hours != EXPECTED_FULL_8_SITE_FAB_HOURS:
        raise TaskContractError(
            f"expected 8-site full fab hours {EXPECTED_FULL_8_SITE_FAB_HOURS}, got {full_8_fab_hours}"
        )

    # 4. Pillar 1: Site-matched payback reconciliation & least-displacement verification.
    cf_same = counterfactual["post_cap_inc_same_fleet"]
    cf_targ = counterfactual["post_cap_inc_targeted_fleet_relief"]
    cf_full = counterfactual["post_cap_inc_full_fleet_relief"]

    crew_freed_7_same = sum(
        (cf_same[s]["crew_hours_freed_vs_baseline"] for s in OCE_SUPPORTED_7_SITES), ZERO
    )
    crew_freed_7_targ = sum(
        (cf_targ[s]["crew_hours_freed_vs_baseline"] for s in OCE_SUPPORTED_7_SITES), ZERO
    )
    crew_freed_7_full = sum(
        (cf_full[s]["crew_hours_freed_vs_baseline"] for s in OCE_SUPPORTED_7_SITES), ZERO
    )
    crew_freed_ship_same = cf_same["deep-space-ship"]["crew_hours_freed_vs_baseline"]
    crew_freed_ship_targ = cf_targ["deep-space-ship"]["crew_hours_freed_vs_baseline"]
    crew_freed_ship_full = cf_full["deep-space-ship"]["crew_hours_freed_vs_baseline"]

    crew_freed_8_same = crew_freed_7_same + crew_freed_ship_same
    crew_freed_8_targ = crew_freed_7_targ + crew_freed_ship_targ
    crew_freed_8_full = crew_freed_7_full + crew_freed_ship_full

    if crew_freed_8_same != cf_same["PORTFOLIO_TOTAL"]["crew_hours_freed_vs_baseline"]:
        raise TaskContractError("8-site same_fleet crew freed does not match PORTFOLIO_TOTAL")
    if crew_freed_8_targ != cf_targ["PORTFOLIO_TOTAL"]["crew_hours_freed_vs_baseline"]:
        raise TaskContractError("8-site targeted crew freed does not match PORTFOLIO_TOTAL")
    if crew_freed_8_full != cf_full["PORTFOLIO_TOTAL"]["crew_hours_freed_vs_baseline"]:
        raise TaskContractError("8-site full crew freed does not match PORTFOLIO_TOTAL")
    if cf_targ["satellite-platform"]["crew_hours_freed_vs_baseline"] != ZERO:
        raise TaskContractError("satellite-platform must have 0 crew_hours_freed_vs_baseline")

    payback_7_targ = oce_7_fab_hours / crew_freed_7_targ
    payback_7_full = oce_7_fab_hours / crew_freed_7_full
    payback_7_same = oce_7_fab_hours / crew_freed_7_same
    payback_8_targ = full_8_fab_hours / crew_freed_8_targ
    payback_8_full = full_8_fab_hours / crew_freed_8_full
    payback_8_same = full_8_fab_hours / crew_freed_8_same
    payback_ship_targ = ship_kit_fab_hours / crew_freed_ship_targ
    payback_ship_same = ship_kit_fab_hours / crew_freed_ship_same

    legacy_mismatched_7_targ = oce_7_fab_hours / crew_freed_8_targ
    legacy_mismatched_7_same = oce_7_fab_hours / crew_freed_8_same
    understatement_targ_wk = payback_7_targ - legacy_mismatched_7_targ
    understatement_targ_pct = (understatement_targ_wk / legacy_mismatched_7_targ) * HUNDRED
    understatement_same_wk = payback_7_same - legacy_mismatched_7_same
    understatement_same_pct = (understatement_same_wk / legacy_mismatched_7_same) * HUNDRED

    per_site_payback: list[dict[str, Any]] = []
    for site_id in declared_sites:
        fab_h = per_site_fab_hours[site_id]
        freed_s = cf_same[site_id]["crew_hours_freed_vs_baseline"]
        freed_t = cf_targ[site_id]["crew_hours_freed_vs_baseline"]
        per_site_payback.append(
            {
                "site_id": site_id,
                "tier": site_tiers[site_id],
                "in_7_site_oce_scope": site_id in OCE_SUPPORTED_7_SITES,
                "in_8_site_full_scope": site_id in FULL_8_CREWED_SITES,
                "one_time_fab_hours": fmt_decimal(fab_h),
                "crew_hours_freed_per_week_same_fleet": fmt_decimal(freed_s),
                "crew_hours_freed_per_week_targeted_fleet_relief": fmt_decimal(freed_t),
                "simulated_payback_weeks_same_fleet": (
                    fmt_decimal(fab_h / freed_s) if freed_s > ZERO else None
                ),
                "simulated_payback_weeks_targeted_fleet_relief": (
                    fmt_decimal(fab_h / freed_t) if freed_t > ZERO else None
                ),
                "same_fleet_saturated": bool(cf_same[site_id]["humanoid_saturated"]),
                "same_fleet_residual_s2_hours": fmt_decimal(
                    cf_same[site_id]["s2_or_lower_crew_and_unallocated_hours"]
                ),
                "payback_scope_note": (
                    "uncrewed_zero_s2_gap_not_applicable"
                    if site_id == "satellite-platform"
                    else (
                        "optional_onboard_or_tanked_kit_excluded_from_7_site_oce_scope"
                        if site_id == "deep-space-ship"
                        else "included_in_both_7_site_oce_and_8_site_full_scopes"
                    )
                ),
            }
        )

    # Verify least-displacement invariants across all 4 counterfactual scenarios & all sites.
    least_displacement_scenarios: list[dict[str, Any]] = []
    saved_seq: list[Decimal] = []
    zero_crew_loss_all = True
    zero_fab_displacement_primary = True
    baseline_fab_invariant = cf_base["PORTFOLIO_TOTAL"]["fabrication_bay_allocated_hours"]
    if baseline_fab_invariant != EXPECTED_FAB_BAY_INVARIANT_HOURS:
        raise TaskContractError(
            f"expected baseline fabrication_bay {EXPECTED_FAB_BAY_INVARIANT_HOURS}, "
            f"got {baseline_fab_invariant}"
        )

    for sc_name in COUNTERFACTUAL_V6_SCENARIO_ORDER:
        sc_rows = counterfactual[sc_name]
        tot = sc_rows["PORTFOLIO_TOTAL"]
        for site_id in declared_sites:
            if sc_rows[site_id]["crew_delta_vs_legacy_standard_hours"] != ZERO:
                zero_crew_loss_all = False
            if (
                sc_rows[site_id]["fabrication_bay_allocated_hours"]
                != cf_base[site_id]["fabrication_bay_allocated_hours"]
            ):
                zero_fab_displacement_primary = False
        if tot["crew_delta_vs_legacy_standard_hours"] != ZERO:
            zero_crew_loss_all = False
        if tot["fabrication_bay_allocated_hours"] != baseline_fab_invariant:
            zero_fab_displacement_primary = False

        saved_kwh = tot["charging_saved_vs_legacy_standard_kwh_per_week"]
        expected_saved = (
            tot["legacy_standard_pocket_pal_allocated_charging_kwh_per_week"]
            - tot["pocket_pal_allocated_charging_kwh_per_week"]
        )
        if saved_kwh != expected_saved:
            raise TaskContractError(
                f"{sc_name}: charging_saved_vs_legacy_standard mismatch: "
                f"{saved_kwh} != {expected_saved}"
            )
        saved_seq.append(saved_kwh)
        legacy_fab_shift_vs_stationary = (
            baseline_fab_invariant - tot["legacy_standard_fabrication_bay_allocated_hours"]
        )
        least_displacement_scenarios.append(
            {
                "scenario_name": sc_name,
                "total_demand_hours": fmt_decimal(tot["total_demand_hours"]),
                "automated_hours": fmt_decimal(tot["automated_hours"]),
                "crew_hours": fmt_decimal(tot["crew_hours"]),
                "s2_or_lower_residual_hours": fmt_decimal(
                    tot["s2_or_lower_crew_and_unallocated_hours"]
                ),
                "s3_crew_hours": fmt_decimal(tot["s3_crew_hours"]),
                "automation_fraction": fmt_decimal(tot["automation_fraction"]),
                "humanoid_capacity_hours": fmt_decimal(tot["humanoid_capacity_hours"]),
                "humanoid_allocated_hours": fmt_decimal(tot["humanoid_allocated_hours"]),
                "fabrication_bay_allocated_hours": fmt_decimal(
                    tot["fabrication_bay_allocated_hours"]
                ),
                "pocket_pal_capacity_charging_kwh_per_week": fmt_decimal(
                    tot["pocket_pal_capacity_charging_kwh_per_week"]
                ),
                "pocket_pal_allocated_charging_kwh_per_week": fmt_decimal(
                    tot["pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "crew_hours_freed_vs_baseline": fmt_decimal(tot["crew_hours_freed_vs_baseline"]),
                "saturated_site_count": int(tot["humanoid_saturated"]),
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
                "crew_delta_vs_legacy_standard_hours": fmt_decimal(
                    tot["crew_delta_vs_legacy_standard_hours"]
                ),
                "fabrication_bay_to_humanoid_displacement_hours_primary": "0",
                "legacy_standard_fab_bay_shift_vs_stationary_first_hours": fmt_decimal(
                    legacy_fab_shift_vs_stationary
                ),
            }
        )

    if tuple(saved_seq) != EXPECTED_CHARGING_SAVED_SEQUENCE:
        raise TaskContractError(
            f"unexpected charging_saved_vs_legacy_standard sequence: {saved_seq!r}"
        )
    if not zero_crew_loss_all:
        raise TaskContractError("crew_delta_vs_legacy_standard_hours must be 0 across all sites/scenarios")
    if not zero_fab_displacement_primary:
        raise TaskContractError("primary stationary-first policy must have 0 fabrication_bay displacement")
    if (
        cf_targ["PORTFOLIO_TOTAL"]["humanoid_allocated_hours"] != EXPECTED_HUMANOID_TARGETED_FULL_HOURS
        or cf_full["PORTFOLIO_TOTAL"]["humanoid_allocated_hours"] != EXPECTED_HUMANOID_TARGETED_FULL_HOURS
    ):
        raise TaskContractError(
            f"humanoid must stay invariant at {EXPECTED_HUMANOID_TARGETED_FULL_HOURS} h/wk "
            "across targeted and full relief"
        )

    # Cross-check energy-thermal-overlay.csv PORTFOLIO_TOTAL row.
    et_tot = energy_thermal["PORTFOLIO_TOTAL"]
    et_saved_base = _parse_nonneg_csv(
        et_tot["charging_saved_vs_legacy_std_baseline_kwh_wk"], "et.saved_base"
    )
    et_saved_targ = _parse_nonneg_csv(
        et_tot["charging_saved_vs_legacy_std_targeted_kwh_wk"], "et.saved_targ"
    )
    et_saved_full = _parse_nonneg_csv(
        et_tot["charging_saved_vs_legacy_std_full_kwh_wk"], "et.saved_full"
    )
    et_cap_savings = _parse_nonneg_csv(
        et_tot["pocket_pal_targeted_vs_full_cap_savings_kwh_wk"], "et.cap_savings"
    )
    et_alloc_savings = _parse_nonneg_csv(
        et_tot["pocket_pal_targeted_vs_full_alloc_savings_kwh_wk"], "et.alloc_savings"
    )
    if (et_saved_base, et_saved_targ, et_saved_full) != (
        saved_seq[0],
        saved_seq[2],
        saved_seq[3],
    ):
        raise TaskContractError(
            "energy-thermal-overlay.csv charging savings disagree with counterfactual-cap-inc.csv"
        )
    if et_alloc_savings != ZERO:
        raise TaskContractError(
            f"expected 0 targeted-vs-full allocated charging delta under stationary-first, got {et_alloc_savings}"
        )

    # 5. Pillar 2: Staggered vs simultaneous burst-thermal radiator smoothing on deep-space-ship.
    et_ship = energy_thermal["deep-space-ship"]
    ship_primary_heat_kw = _parse_nonneg_csv(
        et_ship["deep_space_primary_heat_kw_14_repo"], "deep_space_primary_heat_kw_14_repo"
    )
    ship_aug_heat_kw = _parse_nonneg_csv(
        et_ship["deep_space_aug_heat_kw_14_repo"], "deep_space_aug_heat_kw_14_repo"
    )

    sink_case_rows: list[dict[str, Any]] = []
    for case_id, t_sink_k in DEEP_SPACE_SINK_CASES:
        ct_key = ("deep_space_radiator_o2_closure", "passive_radiator_290k", case_id)
        if ct_key not in closure_trade:
            raise TaskContractError(
                f"closure-trade-summary.csv missing passive_radiator_290k case {case_id!r}"
            )
        ct_row = closure_trade[ct_key]
        if ct_row["source_sha256"] != PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256:
            raise TaskContractError(
                f"closure-trade-summary.csv {case_id} source_sha256 mismatch: "
                f"{ct_row['source_sha256']} != {PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256}"
            )
        base_aug_area_m2 = _parse_nonneg_csv(
            ct_row["primary_metric_value"], f"{case_id}.augmented_required_area_m2"
        )
        base_aug_delta_mass_10_kg = _parse_nonneg_csv(
            ct_row["secondary_metric_value"], f"{case_id}.augmented_delta_dry_mass_10kg_m2_kg"
        )
        base_aug_margin_50m2_kw = _parse_signed_csv(
            ct_row["tertiary_metric_value"], f"{case_id}.augmented_margin_at_50m2_kw"
        )

        # Cross-verify energy-thermal-overlay.csv margin and area columns for deep-space-ship.
        et_margin_col = f"deep_space_margin_{int(t_sink_k)}k_aug_kw_14_repo"
        if _parse_signed_csv(et_ship[et_margin_col], et_margin_col) != base_aug_margin_50m2_kw:
            raise TaskContractError(
                f"deep-space-ship {et_margin_col} disagrees with closure-trade-summary.csv"
            )
        et_area_col = f"deep_space_passive_290k_area_{int(t_sink_k)}k_m2"
        if et_area_col in et_ship and et_ship[et_area_col]:
            if _parse_nonneg_csv(et_ship[et_area_col], et_area_col) != base_aug_area_m2:
                raise TaskContractError(
                    f"deep-space-ship {et_area_col} disagrees with closure-trade-summary.csv"
                )

        q_net_w_m2 = _radiative_net_flux_w_per_m2(t_sink_k)
        # Sanity-check exact Stefan-Boltzmann flux reproduces closure-trade-summary.csv's
        # nominal 50 m^2 rejection & margin within 1e-5 kW (input heat rounded to 6 dp).
        nom_50m2_rej_kw = (NOMINAL_RADIATOR_AREA_M2 * q_net_w_m2) / THOUSAND
        if abs((nom_50m2_rej_kw - ship_aug_heat_kw) - base_aug_margin_50m2_kw) > Decimal("0.00001"):
            raise TaskContractError(
                f"{case_id}: Stefan-Boltzmann 50 m^2 margin inconsistent with closure-trade-summary.csv"
            )

        sim_burst_area_m2 = (SIMULTANEOUS_TWO_UNIT_BURST_KW * THOUSAND) / q_net_w_m2
        stag_burst_area_m2 = (STAGGERED_ONE_UNIT_BURST_KW * THOUSAND) / q_net_w_m2
        saved_area_m2 = (PEAK_BURST_SAVED_KW * THOUSAND) / q_net_w_m2
        daily_avg_2u_area_m2 = (DEEP_SPACE_TWO_UNIT_DAILY_AVG_KW * THOUSAND) / q_net_w_m2
        daily_avg_1u_area_m2 = (DEEP_SPACE_ONE_UNIT_DAILY_AVG_KW * THOUSAND) / q_net_w_m2

        areal_mass_rows: list[dict[str, Any]] = []
        for kg_per_m2 in RADIATOR_AREAL_MASS_SWEEP_KG_M2:
            areal_mass_rows.append(
                {
                    "areal_mass_kg_per_m2": fmt_decimal(kg_per_m2),
                    "simultaneous_2_unit_burst_mass_kg": fmt_decimal(sim_burst_area_m2 * kg_per_m2),
                    "staggered_1_unit_burst_mass_kg": fmt_decimal(stag_burst_area_m2 * kg_per_m2),
                    "dry_mass_saved_by_staggering_kg": fmt_decimal(saved_area_m2 * kg_per_m2),
                }
            )

        sink_case_rows.append(
            {
                "case_id": case_id,
                "sink_temperature_k": fmt_decimal(t_sink_k),
                "net_radiative_flux_w_per_m2": fmt_decimal(q_net_w_m2),
                "nominal_50m2_rejected_kw": fmt_decimal(nom_50m2_rej_kw),
                "baseline_augmented_required_area_m2": fmt_decimal(base_aug_area_m2),
                "baseline_augmented_delta_dry_mass_10kg_m2_kg": fmt_decimal(
                    base_aug_delta_mass_10_kg
                ),
                "baseline_augmented_margin_at_50m2_kw": fmt_decimal(base_aug_margin_50m2_kw),
                "simultaneous_2_unit_burst_area_m2": fmt_decimal(sim_burst_area_m2),
                "staggered_1_unit_burst_area_m2": fmt_decimal(stag_burst_area_m2),
                "radiator_area_saved_by_staggering_m2": fmt_decimal(saved_area_m2),
                "radiator_area_saved_rounded_2dp_m2": _fmt_2dp(saved_area_m2),
                "peak_combined_required_area_simultaneous_m2": fmt_decimal(
                    base_aug_area_m2 + sim_burst_area_m2
                ),
                "peak_combined_required_area_staggered_m2": fmt_decimal(
                    base_aug_area_m2 + stag_burst_area_m2
                ),
                "peak_margin_at_50m2_simultaneous_kw": fmt_decimal(
                    base_aug_margin_50m2_kw - SIMULTANEOUS_TWO_UNIT_BURST_KW
                ),
                "peak_margin_at_50m2_staggered_kw": fmt_decimal(
                    base_aug_margin_50m2_kw - STAGGERED_ONE_UNIT_BURST_KW
                ),
                "daily_avg_0p5kw_two_unit_area_m2": fmt_decimal(daily_avg_2u_area_m2),
                "daily_avg_0p25kw_one_unit_area_m2": fmt_decimal(daily_avg_1u_area_m2),
                "burst_radiator_dry_mass_saved_by_areal_mass": areal_mass_rows,
            }
        )

    ship_alloc_post_cap_inc_kwh_wk = cf_targ["deep-space-ship"][
        "pocket_pal_allocated_charging_kwh_per_week"
    ]

    # 6. Assemble canonical document.
    document: dict[str, Any] = {
        "schema": SETTLEMENT_006_AUDIT_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "primary_tie_break_mode": PRIMARY_TIE_BREAK_MODE,
        "legacy_comparison_tie_break_mode": LEGACY_COMPARISON_TIE_BREAK_MODE,
        "generated_by": DEFAULT_GENERATED_BY_AUDIT_V6,
        "disclaimer": (
            "AI-assisted personal hobby and learning Phase 4.2 audit for humanoid-robotics "
            "(settlement-006; agent-run analysis; owner review pending). Reconciles "
            "site-matched CAP-INC fabrication payback across the 7-site OCE-supported scope "
            "(301 h / 204.5 h/wk = 1.471883 wk targeted; 301 / 180.680007 = 1.665929 wk "
            "same-fleet) versus the 8-site full scope including deep-space-ship "
            "(346 h / 219.5 h/wk = 1.57631 wk targeted; 346 / 195.680007 = 1.768193 wk "
            "same-fleet), verifies Hub Phase-3 prefer_non_humanoid_stationary_first "
            "least-displacement savings (65 / 0 / 6 / 102 kWh/wk saved vs legacy standard; "
            "0 fabrication_bay -> humanoid displacement; 0 crew loss), quantifies "
            "deep-space-ship staggered 1-unit (2.0 kW) vs simultaneous 2-unit (4.0 kW) "
            "passive 290 K burst radiator smoothing (saving 5.872071 / 7.58209 / 11.050543 "
            "m^2 across 50 / 200 / 240 K sinks), and records the fail-closed Stage-0 to "
            "Stage-4 R0 readiness checklist for all 10 CAP-INC-01/02/03/05 parts. All "
            "figures are synthetic and illustrative; current_readiness=R0, checked_poses=0, "
            "simulation_only=true, counterfactual_simulation_only=true, "
            "sterile_fluid_path=false, physical_operation_authorized=false, "
            "manufacturing_release=false, fabrication_release=false, "
            "eligible_for_fabrication=false, human_review_required=true, "
            "physical_flight_ready=false, habitability_assessed=false, "
            "sustainability=not_assessed, and BG-001..015 remain UNRESOLVED. No flight, "
            "physical robot, fabrication, clinical, wet-lab, habitation, life-support, "
            "agronomic, or construction readiness is claimed."
        ),
        "boundaries": {
            "bg_gates_status": "BG-001..015 UNRESOLVED",
            "checked_poses": 0,
            "consumable_mass_kg_imputed": False,
            "counterfactual_simulation_only": True,
            "current_readiness": HUMANOID_READINESS,
            "eligible_for_fabrication": False,
            "fabrication_release": False,
            "gates_unresolved": True,
            "habitability_assessed": False,
            "hardware_readiness_claimed": False,
            "human_review_required": True,
            "manufacturing_release": False,
            "part_mass_kg_imputed": False,
            "physical_flight_ready": False,
            "physical_operation_authorized": False,
            "readiness": HUMANOID_READINESS,
            "scope": "simulation_only",
            "simulation_only": True,
            "sterile_fluid_path": False,
            "sustainability": "not_assessed",
            "synthetic": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
        },
        "source_inputs": {
            "hub_phase3_reference": {
                "hub_repo": HUB_REPO,
                "hub_commit": HUB_PHASE3_COMMIT,
                "allocation_json_relpath": HUB_PHASE3_ALLOCATION_JSON_RELPATH,
                "allocation_json_bytes": PINNED_HUB_ALLOCATION_V6_JSON_BYTES,
                "allocation_json_sha256": PINNED_HUB_ALLOCATION_V6_JSON_SHA256,
                "deep_space_closure_json_relpath": HUB_DEEP_SPACE_CLOSURE_JSON_RELPATH,
                "deep_space_closure_json_bytes": PINNED_DEEP_SPACE_CLOSURE_JSON_BYTES,
                "deep_space_closure_json_sha256": PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256,
                "habitat_bus_closure_json_relpath": HUB_HABITAT_BUS_CLOSURE_JSON_RELPATH,
                "habitat_bus_closure_json_bytes": PINNED_HABITAT_BUS_CLOSURE_JSON_BYTES,
                "habitat_bus_closure_json_sha256": PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256,
            },
            "vendored_hub_phase3_csvs": {
                "site_summary_csv": {
                    "path": DEFAULT_SITE_SUMMARY_V6_CSV_RELPATH,
                    "bytes": len(ss_raw),
                    "sha256": ss_sha,
                },
                "counterfactual_cap_inc_csv": {
                    "path": DEFAULT_COUNTERFACTUAL_V6_CSV_RELPATH,
                    "bytes": len(cf_raw),
                    "sha256": cf_sha,
                },
                "energy_thermal_overlay_csv": {
                    "path": DEFAULT_ENERGY_THERMAL_V6_CSV_RELPATH,
                    "bytes": len(et_raw),
                    "sha256": et_sha,
                },
                "closure_trade_summary_csv": {
                    "path": DEFAULT_CLOSURE_TRADE_V6_CSV_RELPATH,
                    "bytes": len(ct_raw),
                    "sha256": ct_sha,
                },
            },
            "local_frozen_inputs": {
                "scenario_json": {
                    "path": DEFAULT_SCENARIO_V6_RELPATH,
                    "bytes": len(scenario_raw),
                    "sha256": scenario_sha,
                },
                "operations_contribution_json": {
                    "path": DEFAULT_OPERATIONS_CONTRIBUTION_V6_RELPATH,
                    "bytes": len(contrib_raw),
                    "sha256": contrib_sha,
                },
                "settlement_006_contract_py": {
                    "path": DEFAULT_CONTRACT_V6_RELPATH,
                    "bytes": contract_bytes,
                    "sha256": contract_sha,
                },
                "capability_roadmap_json": {
                    "path": DEFAULT_CAPABILITY_ROADMAP_RELPATH,
                    "bytes": len(roadmap_bytes),
                    "sha256": roadmap_sha,
                },
                "fleet_relief_analysis_json": {
                    "path": DEFAULT_FLEET_RELIEF_RELPATH,
                    "bytes": len(relief_bytes),
                    "sha256": relief_sha,
                },
                "pocket_pal_profile_json": {
                    "path": DEFAULT_PROFILE_RELPATH,
                    "bytes": len(profile_bytes),
                    "sha256": profile_sha,
                },
            },
        },
        "site_matched_payback_reconciliation": {
            "arithmetic_method": "Decimal (ROUND_HALF_EVEN, <=6 dp)",
            "active_hardware_increment_ids": list(ACTIVE_CAP_INC_IDS),
            "retired_increment_ids": list(RETIRED_CAP_INC_IDS),
            "active_part_count": len(active_parts_checklist),
            "cross_scope_mismatch_eliminated": {
                "settlement_005_mismatched_targeted_weeks": fmt_decimal(legacy_mismatched_7_targ),
                "settlement_005_mismatched_same_fleet_weeks": fmt_decimal(legacy_mismatched_7_same),
                "reconciled_7_site_oce_targeted_weeks": fmt_decimal(payback_7_targ),
                "reconciled_7_site_oce_same_fleet_weeks": fmt_decimal(payback_7_same),
                "targeted_understatement_corrected_weeks": fmt_decimal(understatement_targ_wk),
                "targeted_understatement_corrected_pct": fmt_decimal(understatement_targ_pct),
                "same_fleet_understatement_corrected_weeks": fmt_decimal(understatement_same_wk),
                "same_fleet_understatement_corrected_pct": fmt_decimal(understatement_same_pct),
                "explanation": (
                    "settlement-005 divided 7-site OCE fab hours (301 h) by 8-site portfolio "
                    "crew hours freed (219.5 h/wk targeted; 195.680007 h/wk same-fleet), which "
                    "included deep-space-ship's 15 h/wk crew freed without its 45 h kit in the "
                    "numerator. Matching numerator and denominator strictly by site scope yields "
                    "301 / 204.5 = 1.471883 wk (same-fleet 301 / 180.680007 = 1.665929 wk) on "
                    "the 7 OCE-supported sites and 346 / 219.5 = 1.57631 wk (same-fleet "
                    "346 / 195.680007 = 1.768193 wk) on the full 8 crewed sites."
                ),
            },
            "scopes": {
                "oce_supported_7_site_scope": {
                    "site_ids": list(OCE_SUPPORTED_7_SITES),
                    "site_count": len(OCE_SUPPORTED_7_SITES),
                    "excluded_sites": {
                        "deep-space-ship": (
                            "Excluded from 7-site OCE-supported scope; accounted separately "
                            "with its 45 h kit in full_8_site_scope_including_deep_space_ship."
                        ),
                        "satellite-platform": (
                            "Uncrewed comparative site with 0 <= S2 crew gap and 0 CAP-INC fab hours."
                        ),
                    },
                    "one_time_fab_hours": fmt_decimal(oce_7_fab_hours),
                    "additive_fabrication_hours": fmt_decimal(oce_7_additive),
                    "machining_welding_hours": fmt_decimal(oce_7_machining),
                    "crew_hours_freed_per_week_same_fleet": fmt_decimal(crew_freed_7_same),
                    "crew_hours_freed_per_week_targeted_fleet_relief": fmt_decimal(crew_freed_7_targ),
                    "crew_hours_freed_per_week_full_fleet_relief": fmt_decimal(crew_freed_7_full),
                    "simulated_payback_weeks_same_fleet": fmt_decimal(payback_7_same),
                    "simulated_payback_weeks_targeted_fleet_relief": fmt_decimal(payback_7_targ),
                    "simulated_payback_weeks_full_fleet_relief": fmt_decimal(payback_7_full),
                },
                "full_8_site_scope_including_deep_space_ship": {
                    "site_ids": list(FULL_8_CREWED_SITES),
                    "site_count": len(FULL_8_CREWED_SITES),
                    "excluded_sites": {
                        "satellite-platform": (
                            "Uncrewed comparative site with 0 <= S2 crew gap and 0 CAP-INC fab hours."
                        ),
                    },
                    "one_time_fab_hours": fmt_decimal(full_8_fab_hours),
                    "oce_7_site_fab_hours": fmt_decimal(oce_7_fab_hours),
                    "deep_space_ship_kit_fab_hours": fmt_decimal(ship_kit_fab_hours),
                    "additive_fabrication_hours": fmt_decimal(oce_7_additive + ship_kit_additive),
                    "machining_welding_hours": fmt_decimal(oce_7_machining + ship_kit_machining),
                    "crew_hours_freed_per_week_same_fleet": fmt_decimal(crew_freed_8_same),
                    "crew_hours_freed_per_week_targeted_fleet_relief": fmt_decimal(crew_freed_8_targ),
                    "crew_hours_freed_per_week_full_fleet_relief": fmt_decimal(crew_freed_8_full),
                    "simulated_payback_weeks_same_fleet": fmt_decimal(payback_8_same),
                    "simulated_payback_weeks_targeted_fleet_relief": fmt_decimal(payback_8_targ),
                    "simulated_payback_weeks_full_fleet_relief": fmt_decimal(payback_8_full),
                },
                "deep_space_ship_standalone_kit_scope": {
                    "site_ids": ["deep-space-ship"],
                    "site_count": 1,
                    "one_time_fab_hours": fmt_decimal(ship_kit_fab_hours),
                    "additive_fabrication_hours": fmt_decimal(ship_kit_additive),
                    "machining_welding_hours": fmt_decimal(ship_kit_machining),
                    "crew_hours_freed_per_week_same_fleet": fmt_decimal(crew_freed_ship_same),
                    "crew_hours_freed_per_week_targeted_fleet_relief": fmt_decimal(crew_freed_ship_targ),
                    "simulated_payback_weeks_same_fleet": fmt_decimal(payback_ship_same),
                    "simulated_payback_weeks_targeted_fleet_relief": fmt_decimal(payback_ship_targ),
                },
            },
            "per_site_breakdown": per_site_payback,
            "least_displacement_policy_verification": {
                "primary_tie_break_mode": PRIMARY_TIE_BREAK_MODE,
                "legacy_comparison_tie_break_mode": LEGACY_COMPARISON_TIE_BREAK_MODE,
                "scenarios": least_displacement_scenarios,
                "invariants": {
                    "charging_saved_vs_legacy_standard_sequence_kwh_per_week": [
                        fmt_decimal(v) for v in saved_seq
                    ],
                    "fabrication_bay_invariant_hours_per_week": fmt_decimal(baseline_fab_invariant),
                    "zero_fabrication_bay_to_humanoid_displacement": True,
                    "humanoid_invariant_targeted_and_full_hours_per_week": fmt_decimal(
                        EXPECTED_HUMANOID_TARGETED_FULL_HOURS
                    ),
                    "pocket_pal_alloc_invariant_targeted_and_full_kwh_per_week": fmt_decimal(
                        cf_targ["PORTFOLIO_TOTAL"]["pocket_pal_allocated_charging_kwh_per_week"]
                    ),
                    "zero_crew_loss_all_sites_and_scenarios": True,
                    "targeted_vs_full_capacity_charging_saved_kwh_per_week": fmt_decimal(
                        et_cap_savings
                    ),
                    "targeted_vs_full_allocated_charging_delta_kwh_per_week": fmt_decimal(
                        et_alloc_savings
                    ),
                    "energy_thermal_overlay_crosscheck_matched": True,
                    "site_summary_baseline_crosscheck_matched": True,
                },
            },
            "caveats": [
                "Strictly synthetic R0 bookkeeping; assumes CAP-INC-01/02/03/05 end-effectors are already designed, fabricated, and verified through Stage 0-4 gates.",
                "Excludes R1-R5 engineering, metrology, whole-body IK/contact validation (checked_poses == 0), and safety-rated stopping/interlock testing effort.",
                "Excludes unassessed part/feedstock masses (part_mass_kg=null), shared electrical bus generation expansion, and recurring wear-part spares fabrication.",
                "sterile_fluid_path remains false, physical_operation_authorized remains false, and BG-001..015 remain UNRESOLVED.",
            ],
        },
        "deep_space_burst_thermal_radiator_smoothing": {
            "site_id": "deep-space-ship",
            "tier": "comparative_transit_ledger",
            "unit_power_model": {
                "platform_id": "pocket-pal",
                "charging_or_active_power_per_unit_kw": fmt_decimal(POCKET_PAL_UNIT_BURST_KW),
                "charging_or_active_power_per_unit_w": fmt_decimal(POCKET_PAL_UNIT_BURST_KW * THOUSAND),
                "anchored_unit_duty_hours_per_day": fmt_decimal(DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY),
                "anchored_unit_duty_hours_per_week": fmt_decimal(
                    DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY * SEVEN
                ),
                "two_unit_combined_duty_hours_per_day": fmt_decimal(
                    DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY * TWO
                ),
                "two_unit_combined_duty_hours_per_week": fmt_decimal(
                    DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY * TWO * SEVEN
                ),
                "simultaneous_2_unit_burst_kw": fmt_decimal(SIMULTANEOUS_TWO_UNIT_BURST_KW),
                "simultaneous_2_unit_burst_w": fmt_decimal(SIMULTANEOUS_TWO_UNIT_BURST_KW * THOUSAND),
                "staggered_1_unit_burst_kw": fmt_decimal(STAGGERED_ONE_UNIT_BURST_KW),
                "staggered_1_unit_burst_w": fmt_decimal(STAGGERED_ONE_UNIT_BURST_KW * THOUSAND),
                "peak_power_reduction_kw": fmt_decimal(PEAK_BURST_SAVED_KW),
                "peak_power_reduction_w": fmt_decimal(PEAK_BURST_SAVED_KW * THOUSAND),
                "peak_power_reduction_factor": fmt_decimal(
                    SIMULTANEOUS_TWO_UNIT_BURST_KW / STAGGERED_ONE_UNIT_BURST_KW
                ),
                "peak_power_reduction_pct": fmt_decimal(
                    (PEAK_BURST_SAVED_KW / SIMULTANEOUS_TWO_UNIT_BURST_KW) * HUNDRED
                ),
                "two_unit_daily_avg_power_kw": fmt_decimal(DEEP_SPACE_TWO_UNIT_DAILY_AVG_KW),
                "one_unit_daily_avg_power_kw": fmt_decimal(DEEP_SPACE_ONE_UNIT_DAILY_AVG_KW),
                "staggered_schedule_feasibility": {
                    "non_overlapping_1_unit_shifts_per_day": 2,
                    "shift_duration_hours_each": fmt_decimal(DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY),
                    "total_active_hours_per_day": fmt_decimal(
                        DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY * TWO
                    ),
                    "idle_thermal_recovery_hours_per_day": fmt_decimal(
                        TWENTY_FOUR - DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY * TWO
                    ),
                    "two_unit_capacity_energy_preserved_kwh_per_day": fmt_decimal(
                        DEEP_SPACE_UNIT_SHIFT_HOURS_PER_DAY * TWO * POCKET_PAL_UNIT_BURST_KW
                    ),
                    "post_cap_inc_allocated_energy_kwh_per_week": fmt_decimal(
                        ship_alloc_post_cap_inc_kwh_wk
                    ),
                    "post_cap_inc_allocated_energy_kwh_per_day": fmt_decimal(
                        ship_alloc_post_cap_inc_kwh_wk / SEVEN
                    ),
                    "targeted_fleet_relief_units_on_deep_space_ship": 1,
                    "operational_scheduling_note": (
                        "Under post_cap_inc_targeted_fleet_relief, deep-space-ship remains on 1 "
                        "anchored unit (18/21 h/wk, 3 h/wk spare, 2.0 kW peak). Whenever a 2nd "
                        "unit is carried (full_fleet_relief or redundant transit backup: 42 h/wk, "
                        "84 kWh/wk = 12 kWh/d), staggering the two 3 h/d shifts into disjoint "
                        "1-unit windows (6 h/d active, 18 h/d idle recovery) cuts unbuffered peak "
                        "electrical-to-thermal burst load 2x (4.0 -> 2.0 kW) at zero energy loss."
                    ),
                },
            },
            "radiator_physics_parameters": {
                "formula": "A_m2 = (Q_kw * 1000) / (emissivity * sigma * (T_rad_k^4 - T_sink_k^4))",
                "stefan_boltzmann_sigma_w_m2_k4": str(STEFAN_BOLTZMANN_SIGMA),
                "emissivity": fmt_decimal(PASSIVE_RADIATOR_EMISSIVITY),
                "passive_radiator_temperature_k": fmt_decimal(PASSIVE_RADIATOR_TEMP_K),
                "nominal_radiator_area_m2": fmt_decimal(NOMINAL_RADIATOR_AREA_M2),
                "baseline_primary_heat_load_kw_14_repo": fmt_decimal(ship_primary_heat_kw),
                "baseline_augmented_heat_load_kw_14_repo": fmt_decimal(ship_aug_heat_kw),
                "areal_mass_sweep_kg_per_m2": [
                    fmt_decimal(v) for v in RADIATOR_AREAL_MASS_SWEEP_KG_M2
                ],
                "closure_trade_source_sha256": PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256,
                "closure_trade_csv_relpath": DEFAULT_CLOSURE_TRADE_V6_CSV_RELPATH,
            },
            "sink_temperature_cases": sink_case_rows,
            "governance": {
                "bg_gates_status": "BG-001..015 UNRESOLVED",
                "habitability_assessed": False,
                "physical_flight_ready": False,
                "physical_operation_authorized": False,
                "readiness": HUMANOID_READINESS,
                "simulation_only": True,
                "sustainability": "not_assessed",
            },
        },
        "cap_inc_r0_readiness_checklist": {
            "current_readiness": HUMANOID_READINESS,
            "checked_poses": 0,
            "sterile_fluid_path": False,
            "physical_operation_authorized": False,
            "simulation_only": True,
            "manufacturing_release": False,
            "fabrication_release": False,
            "eligible_for_fabrication": False,
            "human_review_required": True,
            "physical_flight_ready": False,
            "habitability_assessed": False,
            "bg_gates_status": "BG-001..015 UNRESOLVED",
            "fail_closed_policy": (
                "Fail-closed sequential engineering gate policy: every CAP-INC-01/02/03/05 "
                "part (10 parts total) remains locked at current_readiness='R0' with "
                "checked_poses=0, sterile_fluid_path=false, physical_operation_authorized=false, "
                "and simulation_only=true until all five stages (STAGE-0 CAD/tolerance -> "
                "STAGE-1 bench fixture -> STAGE-2 reachability/IK poses -> STAGE-3 safety-rated "
                "force/torque & interlock -> STAGE-4 sterile/orbital qualification) pass in "
                "order with measured hardware evidence and human-authority sign-off."
            ),
            "platform_evidence_snapshot": {
                "platform_id": profile["id"],
                "stage": profile["stage"],
                "evidence": dict(profile["evidence"]),
            },
            "active_increment_ids": list(ACTIVE_CAP_INC_IDS),
            "retired_increment_ids": list(RETIRED_CAP_INC_IDS),
            "active_increment_count": len(active_increments_summary),
            "active_part_count": len(active_parts_checklist),
            "summary_counts": {
                "parts_at_r0": len(active_parts_checklist),
                "parts_passing_stage_0": 0,
                "parts_passing_stage_1": 0,
                "parts_passing_stage_2": 0,
                "parts_passing_stage_3": 0,
                "parts_passing_stage_4": 0,
                "parts_authorized_for_fabrication": 0,
                "parts_authorized_for_physical_operation": 0,
                "parts_with_measured_mass": 0,
            },
            "stage_gate_definitions": [
                {
                    "stage_id": s["stage_id"],
                    "stage_code": s["stage_code"],
                    "title": s["title"],
                    "description": s["description"],
                    "required_evidence": list(s["required_evidence"]),
                    "fail_closed_block_rule": s["fail_closed_block_rule"],
                    "current_portfolio_status": s["default_status"],
                    "gate_passed": False,
                }
                for s in STAGE_GATE_DEFINITIONS
            ],
            "increments": active_increments_summary,
            "parts": active_parts_checklist,
        },
        "gates": [
            "BG-001..015 remain UNRESOLVED (human authority required; construction_authorized=false, physical_operation_authorized=false).",
            "Sustainability remains not_assessed across all 9 settlement-006 sites.",
            "Pocket Pal and all 10 CAP-INC-01/02/03/05 parts remain strictly at current_readiness=R0 with checked_poses=0, simulation_only=true, counterfactual_simulation_only=true, sterile_fluid_path=false, physical_operation_authorized=false, manufacturing_release=false, fabrication_release=false, eligible_for_fabrication=false, human_review_required=true, and Stage 0-4 gates unpassed.",
            "Frozen Phase-2 examples/settlement-006/operations-contribution.json remains byte-untouched (17132 B, SHA-256 279e6b7857cc9a92f2965f5ba5693f741b17430031f57c1fdff7a89581a9cdc3).",
            "deep-space-ship burst-thermal smoothing remains comparative_transit_ledger bookkeeping only with physical_flight_ready=false and habitability_assessed=false.",
            "Owner review and approval of synthetic settlement-006 Phase 4.2 matched-payback, burst-thermal, and R0 readiness audit pending (AI-assisted personal hobby and learning prototype).",
        ],
    }

    errors = validate_settlement_006_audit(document)
    if errors:
        raise TaskContractError(
            "built invalid settlement-006 Phase 4.2 audit: " + "; ".join(errors)
        )
    return document


def validate_settlement_006_audit(document: Any) -> list[str]:
    """Fail-closed semantic, conservation, physics, and R0-readiness validator."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["audit document must be a JSON object"]

    if document.get("schema") != SETTLEMENT_006_AUDIT_SCHEMA:
        errors.append(f"schema must be {SETTLEMENT_006_AUDIT_SCHEMA!r}")
    if document.get("scenario_id") != EXPECTED_SCENARIO_V6_ID:
        errors.append(f"scenario_id must be {EXPECTED_SCENARIO_V6_ID!r}")
    if document.get("repo") != REPO_NAME:
        errors.append(f"repo must be {REPO_NAME!r}")
    if document.get("zone_id") != ZONE_ID:
        errors.append(f"zone_id must be {ZONE_ID!r}")
    if document.get("primary_tie_break_mode") != PRIMARY_TIE_BREAK_MODE:
        errors.append(f"primary_tie_break_mode must be {PRIMARY_TIE_BREAK_MODE!r}")
    if document.get("legacy_comparison_tie_break_mode") != LEGACY_COMPARISON_TIE_BREAK_MODE:
        errors.append(
            f"legacy_comparison_tie_break_mode must be {LEGACY_COMPARISON_TIE_BREAK_MODE!r}"
        )

    _check_no_host_workspace_paths(document, "audit", errors)

    # 1. Boundaries.
    boundaries = document.get("boundaries")
    if not isinstance(boundaries, dict):
        errors.append("boundaries must be an object")
    else:
        for flag in REQUIRED_TRUE_BOUNDARY_FLAGS:
            if boundaries.get(flag) is not True:
                errors.append(f"boundaries.{flag} must be true")
        for flag in REQUIRED_FALSE_BOUNDARY_FLAGS:
            if boundaries.get(flag) is not False:
                errors.append(f"boundaries.{flag} must be false")
        if boundaries.get("current_readiness") != HUMANOID_READINESS:
            errors.append(f"boundaries.current_readiness must be {HUMANOID_READINESS!r}")
        if boundaries.get("readiness") != HUMANOID_READINESS:
            errors.append(f"boundaries.readiness must be {HUMANOID_READINESS!r}")
        if boundaries.get("checked_poses") != 0 or isinstance(boundaries.get("checked_poses"), bool):
            errors.append("boundaries.checked_poses must be integer 0")
        if boundaries.get("sustainability") != "not_assessed":
            errors.append("boundaries.sustainability must be 'not_assessed'")
        if boundaries.get("bg_gates_status") != "BG-001..015 UNRESOLVED":
            errors.append("boundaries.bg_gates_status must be 'BG-001..015 UNRESOLVED'")
        if boundaries.get("unresolved_gate_ids") != list(CANONICAL_GATE_IDS):
            errors.append("boundaries.unresolved_gate_ids must list exact BG-001..BG-015")

    # 2. Site-matched payback & least-displacement verification.
    payback = document.get("site_matched_payback_reconciliation")
    if not isinstance(payback, dict):
        errors.append("site_matched_payback_reconciliation must be an object")
    else:
        if payback.get("active_hardware_increment_ids") != list(ACTIVE_CAP_INC_IDS):
            errors.append("active_hardware_increment_ids must be CAP-INC-01/02/03/05")
        if payback.get("retired_increment_ids") != list(RETIRED_CAP_INC_IDS):
            errors.append("retired_increment_ids must be CAP-INC-04/06")
        if payback.get("active_part_count") != EXPECTED_ACTIVE_PART_COUNT:
            errors.append(f"active_part_count must be {EXPECTED_ACTIVE_PART_COUNT}")

        scopes = payback.get("scopes")
        if not isinstance(scopes, dict):
            errors.append("payback.scopes must be an object")
        else:
            s7 = scopes.get("oce_supported_7_site_scope")
            s8 = scopes.get("full_8_site_scope_including_deep_space_ship")
            s1 = scopes.get("deep_space_ship_standalone_kit_scope")
            if not (isinstance(s7, dict) and isinstance(s8, dict) and isinstance(s1, dict)):
                errors.append("payback.scopes missing required scope entries")
            else:
                try:
                    fab7 = parse_nonneg_decimal_str(s7["one_time_fab_hours"])
                    freed7_t = parse_nonneg_decimal_str(
                        s7["crew_hours_freed_per_week_targeted_fleet_relief"]
                    )
                    freed7_s = parse_nonneg_decimal_str(
                        s7["crew_hours_freed_per_week_same_fleet"]
                    )
                    fab8 = parse_nonneg_decimal_str(s8["one_time_fab_hours"])
                    freed8_t = parse_nonneg_decimal_str(
                        s8["crew_hours_freed_per_week_targeted_fleet_relief"]
                    )
                    freed8_s = parse_nonneg_decimal_str(
                        s8["crew_hours_freed_per_week_same_fleet"]
                    )
                    fab1 = parse_nonneg_decimal_str(s1["one_time_fab_hours"])
                    freed1_t = parse_nonneg_decimal_str(
                        s1["crew_hours_freed_per_week_targeted_fleet_relief"]
                    )
                    freed1_s = parse_nonneg_decimal_str(
                        s1["crew_hours_freed_per_week_same_fleet"]
                    )
                except (KeyError, ValueError) as exc:
                    errors.append(f"payback scope decimal error: {exc}")
                else:
                    if fab7 + fab1 != fab8:
                        errors.append("7-site fab + deep-space kit fab != 8-site fab")
                    if freed7_t + freed1_t != freed8_t:
                        errors.append("7-site targeted crew freed + ship != 8-site targeted")
                    if freed7_s + freed1_s != freed8_s:
                        errors.append("7-site same_fleet crew freed + ship != 8-site same_fleet")
                    if s7.get("simulated_payback_weeks_targeted_fleet_relief") != fmt_decimal(fab7 / freed7_t):
                        errors.append("7-site targeted payback ratio mismatch")
                    if s7.get("simulated_payback_weeks_same_fleet") != fmt_decimal(fab7 / freed7_s):
                        errors.append("7-site same_fleet payback ratio mismatch")
                    if s8.get("simulated_payback_weeks_targeted_fleet_relief") != fmt_decimal(fab8 / freed8_t):
                        errors.append("8-site targeted payback ratio mismatch")
                    if s8.get("simulated_payback_weeks_same_fleet") != fmt_decimal(fab8 / freed8_s):
                        errors.append("8-site same_fleet payback ratio mismatch")
                    if s1.get("simulated_payback_weeks_targeted_fleet_relief") != fmt_decimal(fab1 / freed1_t):
                        errors.append("deep-space standalone payback ratio mismatch")

                    per_site = payback.get("per_site_breakdown")
                    if not isinstance(per_site, list) or len(per_site) != 9:
                        errors.append("payback.per_site_breakdown must have 9 site rows")
                    else:
                        sum_7_fab = ZERO
                        sum_7_targ = ZERO
                        sum_7_same = ZERO
                        sum_8_fab = ZERO
                        sum_8_targ = ZERO
                        sum_8_same = ZERO
                        for row in per_site:
                            rfab = parse_nonneg_decimal_str(row["one_time_fab_hours"])
                            rtarg = parse_nonneg_decimal_str(
                                row["crew_hours_freed_per_week_targeted_fleet_relief"]
                            )
                            rsame = parse_nonneg_decimal_str(
                                row["crew_hours_freed_per_week_same_fleet"]
                            )
                            if row.get("in_7_site_oce_scope"):
                                sum_7_fab += rfab
                                sum_7_targ += rtarg
                                sum_7_same += rsame
                            if row.get("in_8_site_full_scope"):
                                sum_8_fab += rfab
                                sum_8_targ += rtarg
                                sum_8_same += rsame
                        if sum_7_fab != fab7 or sum_7_targ != freed7_t or sum_7_same != freed7_s:
                            errors.append("per_site_breakdown 7-site sums disagree with oce_supported_7_site_scope")
                        if sum_8_fab != fab8 or sum_8_targ != freed8_t or sum_8_same != freed8_s:
                            errors.append("per_site_breakdown 8-site sums disagree with full_8_site_scope")

        ld = payback.get("least_displacement_policy_verification")
        if not isinstance(ld, dict):
            errors.append("least_displacement_policy_verification must be an object")
        else:
            inv = ld.get("invariants")
            if not isinstance(inv, dict):
                errors.append("least_displacement_policy_verification.invariants must be an object")
            else:
                if inv.get("charging_saved_vs_legacy_standard_sequence_kwh_per_week") != [
                    "65",
                    "0",
                    "6",
                    "102",
                ]:
                    errors.append("least-displacement charging savings sequence must be ['65', '0', '6', '102']")
                if inv.get("zero_fabrication_bay_to_humanoid_displacement") is not True:
                    errors.append("zero_fabrication_bay_to_humanoid_displacement must be true")
                if inv.get("zero_crew_loss_all_sites_and_scenarios") is not True:
                    errors.append("zero_crew_loss_all_sites_and_scenarios must be true")
                if inv.get("humanoid_invariant_targeted_and_full_hours_per_week") != "295.5":
                    errors.append("humanoid_invariant_targeted_and_full_hours_per_week must be '295.5'")
                if inv.get("fabrication_bay_invariant_hours_per_week") != "80.652354":
                    errors.append("fabrication_bay_invariant_hours_per_week must be '80.652354'")

    # 3. Deep-space burst-thermal radiator smoothing.
    thermal = document.get("deep_space_burst_thermal_radiator_smoothing")
    if not isinstance(thermal, dict):
        errors.append("deep_space_burst_thermal_radiator_smoothing must be an object")
    else:
        upm = thermal.get("unit_power_model")
        if not isinstance(upm, dict):
            errors.append("thermal.unit_power_model must be an object")
        else:
            if upm.get("simultaneous_2_unit_burst_kw") != "4":
                errors.append("simultaneous_2_unit_burst_kw must be '4'")
            if upm.get("staggered_1_unit_burst_kw") != "2":
                errors.append("staggered_1_unit_burst_kw must be '2'")
            if upm.get("peak_power_reduction_kw") != "2":
                errors.append("peak_power_reduction_kw must be '2'")
            if upm.get("peak_power_reduction_factor") != "2":
                errors.append("peak_power_reduction_factor must be '2'")

        cases = thermal.get("sink_temperature_cases")
        if not isinstance(cases, list) or len(cases) != len(DEEP_SPACE_SINK_CASES):
            errors.append("sink_temperature_cases must contain exactly 3 cases (50/200/240 K)")
        else:
            for row, (exp_cid, exp_tsink) in zip(cases, DEEP_SPACE_SINK_CASES):
                if row.get("case_id") != exp_cid:
                    errors.append(f"sink case_id mismatch: expected {exp_cid!r}, got {row.get('case_id')!r}")
                q_net = _radiative_net_flux_w_per_m2(exp_tsink)
                exp_sim_a = (SIMULTANEOUS_TWO_UNIT_BURST_KW * THOUSAND) / q_net
                exp_stag_a = (STAGGERED_ONE_UNIT_BURST_KW * THOUSAND) / q_net
                exp_saved_a = (PEAK_BURST_SAVED_KW * THOUSAND) / q_net
                if row.get("net_radiative_flux_w_per_m2") != fmt_decimal(q_net):
                    errors.append(f"{exp_cid}: net_radiative_flux_w_per_m2 mismatch")
                if row.get("simultaneous_2_unit_burst_area_m2") != fmt_decimal(exp_sim_a):
                    errors.append(f"{exp_cid}: simultaneous_2_unit_burst_area_m2 mismatch")
                if row.get("staggered_1_unit_burst_area_m2") != fmt_decimal(exp_stag_a):
                    errors.append(f"{exp_cid}: staggered_1_unit_burst_area_m2 mismatch")
                if row.get("radiator_area_saved_by_staggering_m2") != fmt_decimal(exp_saved_a):
                    errors.append(f"{exp_cid}: radiator_area_saved_by_staggering_m2 mismatch")
                if row.get("radiator_area_saved_rounded_2dp_m2") != _fmt_2dp(exp_saved_a):
                    errors.append(f"{exp_cid}: radiator_area_saved_rounded_2dp_m2 mismatch")
                try:
                    base_a = parse_nonneg_decimal_str(row["baseline_augmented_required_area_m2"])
                    base_m = parse_signed_decimal_str(row["baseline_augmented_margin_at_50m2_kw"])
                except (KeyError, ValueError) as exc:
                    errors.append(f"{exp_cid}: baseline decimal error: {exc}")
                else:
                    if row.get("peak_combined_required_area_simultaneous_m2") != fmt_decimal(
                        base_a + exp_sim_a
                    ):
                        errors.append(f"{exp_cid}: peak_combined_required_area_simultaneous_m2 mismatch")
                    if row.get("peak_combined_required_area_staggered_m2") != fmt_decimal(
                        base_a + exp_stag_a
                    ):
                        errors.append(f"{exp_cid}: peak_combined_required_area_staggered_m2 mismatch")
                    if row.get("peak_margin_at_50m2_simultaneous_kw") != fmt_decimal(
                        base_m - SIMULTANEOUS_TWO_UNIT_BURST_KW
                    ):
                        errors.append(f"{exp_cid}: peak_margin_at_50m2_simultaneous_kw mismatch")
                    if row.get("peak_margin_at_50m2_staggered_kw") != fmt_decimal(
                        base_m - STAGGERED_ONE_UNIT_BURST_KW
                    ):
                        errors.append(f"{exp_cid}: peak_margin_at_50m2_staggered_kw mismatch")

        tgov = thermal.get("governance")
        if not isinstance(tgov, dict):
            errors.append("thermal.governance must be an object")
        else:
            if tgov.get("physical_flight_ready") is not False:
                errors.append("thermal.governance.physical_flight_ready must be false")
            if tgov.get("habitability_assessed") is not False:
                errors.append("thermal.governance.habitability_assessed must be false")
            if tgov.get("physical_operation_authorized") is not False:
                errors.append("thermal.governance.physical_operation_authorized must be false")
            if tgov.get("simulation_only") is not True:
                errors.append("thermal.governance.simulation_only must be true")
            if tgov.get("sustainability") != "not_assessed":
                errors.append("thermal.governance.sustainability must be 'not_assessed'")

    # 4. CAP-INC-01/02/03/05 (10 parts) Stage-0 -> Stage-4 R0 Readiness Checklist.
    checklist = document.get("cap_inc_r0_readiness_checklist")
    if not isinstance(checklist, dict):
        errors.append("cap_inc_r0_readiness_checklist must be an object")
    else:
        if checklist.get("current_readiness") != HUMANOID_READINESS:
            errors.append("checklist.current_readiness must be 'R0'")
        if checklist.get("checked_poses") != 0 or isinstance(checklist.get("checked_poses"), bool):
            errors.append("checklist.checked_poses must be integer 0")
        for flag in (
            "sterile_fluid_path",
            "physical_operation_authorized",
            "manufacturing_release",
            "fabrication_release",
            "eligible_for_fabrication",
            "physical_flight_ready",
            "habitability_assessed",
        ):
            if checklist.get(flag) is not False:
                errors.append(f"checklist.{flag} must be false")
        for flag in ("simulation_only", "human_review_required"):
            if checklist.get(flag) is not True:
                errors.append(f"checklist.{flag} must be true")

        counts = checklist.get("summary_counts")
        if not isinstance(counts, dict):
            errors.append("checklist.summary_counts must be an object")
        else:
            if counts.get("parts_at_r0") != EXPECTED_ACTIVE_PART_COUNT:
                errors.append("summary_counts.parts_at_r0 must equal 10")
            for zero_key in (
                "parts_passing_stage_0",
                "parts_passing_stage_1",
                "parts_passing_stage_2",
                "parts_passing_stage_3",
                "parts_passing_stage_4",
                "parts_authorized_for_fabrication",
                "parts_authorized_for_physical_operation",
                "parts_with_measured_mass",
            ):
                if counts.get(zero_key) != 0 or isinstance(counts.get(zero_key), bool):
                    errors.append(f"summary_counts.{zero_key} must be 0")

        stages = checklist.get("stage_gate_definitions")
        if not isinstance(stages, list) or tuple(s.get("stage_id") for s in stages) != STAGE_IDS:
            errors.append(f"stage_gate_definitions must match exact {STAGE_IDS!r}")
        else:
            for st in stages:
                if st.get("gate_passed") is not False:
                    errors.append(f"stage_gate_definitions {st.get('stage_id')} gate_passed must be false")

        parts = checklist.get("parts")
        if not isinstance(parts, list) or len(parts) != EXPECTED_ACTIVE_PART_COUNT:
            errors.append(f"checklist.parts must contain exactly {EXPECTED_ACTIVE_PART_COUNT} parts")
        else:
            seen_parts: set[str] = set()
            for p in parts:
                pid = p.get("part_id")
                if pid in seen_parts:
                    errors.append(f"duplicate checklist part_id {pid!r}")
                seen_parts.add(pid)
                if p.get("increment_id") not in ACTIVE_CAP_INC_IDS:
                    errors.append(f"{pid}: increment_id must be in {ACTIVE_CAP_INC_IDS!r}")
                if p.get("current_readiness") != HUMANOID_READINESS:
                    errors.append(f"{pid}: current_readiness must be 'R0'")
                if p.get("checked_poses") != 0 or isinstance(p.get("checked_poses"), bool):
                    errors.append(f"{pid}: checked_poses must be integer 0")
                if p.get("highest_passed_stage") is not None:
                    errors.append(f"{pid}: highest_passed_stage must be null")
                if p.get("part_mass_kg") is not None:
                    errors.append(f"{pid}: part_mass_kg must be null")
                for flag in (
                    "sterile_fluid_path",
                    "physical_operation_authorized",
                    "manufacturing_release",
                    "fabrication_release",
                    "eligible_for_fabrication",
                ):
                    if p.get(flag) is not False:
                        errors.append(f"{pid}.{flag} must be false")
                for flag in ("simulation_only", "human_review_required"):
                    if p.get(flag) is not True:
                        errors.append(f"{pid}.{flag} must be true")
                p_stages = p.get("stage_gates")
                if not isinstance(p_stages, list) or tuple(s.get("stage_id") for s in p_stages) != STAGE_IDS:
                    errors.append(f"{pid}: stage_gates must match exact {STAGE_IDS!r}")
                else:
                    for ps in p_stages:
                        if ps.get("gate_passed") is not False:
                            errors.append(f"{pid}/{ps.get('stage_id')}: gate_passed must be false")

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
        audit = build_settlement_006_audit(
            repo_root=root,
            site_summary_csv_path=args.site_summary_csv,
            counterfactual_csv_path=args.counterfactual_csv,
            energy_thermal_csv_path=args.energy_thermal_csv,
            closure_trade_csv_path=args.closure_trade_csv,
            scenario_path=args.scenario,
            contribution_path=args.contribution,
            capability_roadmap_path=args.capability_roadmap,
            fleet_relief_path=args.fleet_relief,
            profile_path=args.profile,
        )
        payload = canonical_json_bytes(audit)
        if args.check:
            target = (
                out_path
                if out_path is not None
                else root / DEFAULT_SETTLEMENT_006_AUDIT_RELPATH
            )
            if not target.is_file():
                print(
                    f"ERROR: missing audit file: {_display_path(target, root)}",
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
        written, digest = write_canonical_json(audit, out_path, force=args.force)
    except (OSError, TaskContractError, ContractError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"Wrote {_display_path(out_path, root)} ({len(written)} bytes, sha256={digest})"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    audit_path = (
        Path(args.audit)
        if args.audit is not None
        else root / DEFAULT_SETTLEMENT_006_AUDIT_RELPATH
    )
    verify_pin = not args.no_pin
    try:
        verify_vendored_contract_v6(repo_root=root, verify_pin=verify_pin)
        verify_vendored_scenario_v6(repo_root=root, verify_pin=verify_pin)
        hub_pins = verify_vendored_hub_phase3_csvs(
            repo_root=root,
            site_summary_csv_path=args.site_summary_csv,
            counterfactual_csv_path=args.counterfactual_csv,
            energy_thermal_csv_path=args.energy_thermal_csv,
            closure_trade_csv_path=args.closure_trade_csv,
            verify_pin=verify_pin,
        )
        if not audit_path.is_file():
            print(
                f"ERROR: missing audit file: {_display_path(audit_path, root)}",
                file=sys.stderr,
            )
            return 2

        committed_obj, committed_raw = load_strict_json(audit_path)
        errors = validate_settlement_006_audit(committed_obj)
        if errors:
            print(
                f"ERROR: audit failed validation: {'; '.join(errors)}",
                file=sys.stderr,
            )
            return 2

        rebuilt_1 = canonical_json_bytes(
            build_settlement_006_audit(
                repo_root=root,
                site_summary_csv_path=args.site_summary_csv,
                counterfactual_csv_path=args.counterfactual_csv,
                energy_thermal_csv_path=args.energy_thermal_csv,
                closure_trade_csv_path=args.closure_trade_csv,
                verify_pins=verify_pin,
            )
        )
        rebuilt_2 = canonical_json_bytes(
            build_settlement_006_audit(
                repo_root=root,
                site_summary_csv_path=args.site_summary_csv,
                counterfactual_csv_path=args.counterfactual_csv,
                energy_thermal_csv_path=args.energy_thermal_csv,
                closure_trade_csv_path=args.closure_trade_csv,
                verify_pins=verify_pin,
            )
        )
        if rebuilt_1 != rebuilt_2:
            print(
                "ERROR: settlement-006 Phase 4.2 audit emission is non-deterministic",
                file=sys.stderr,
            )
            return 2
        if committed_raw != rebuilt_1:
            print(
                f"DRIFT: {_display_path(audit_path, root)} differs from re-emitted "
                f"canonical bytes (committed={sha256_bytes(committed_raw)}, "
                f"rebuilt={sha256_bytes(rebuilt_1)})",
                file=sys.stderr,
            )
            return 2

        committed_sha = sha256_bytes(committed_raw)
        if (
            verify_pin
            and PINNED_AUDIT_V6_SHA256 is not None
            and PINNED_AUDIT_V6_BYTES is not None
            and (
                committed_sha != PINNED_AUDIT_V6_SHA256
                or len(committed_raw) != PINNED_AUDIT_V6_BYTES
            )
        ):
            print(
                f"ERROR: audit pin mismatch for {_display_path(audit_path, root)} "
                f"(got {len(committed_raw)} bytes / {committed_sha}, expected "
                f"{PINNED_AUDIT_V6_BYTES} bytes / {PINNED_AUDIT_V6_SHA256})",
                file=sys.stderr,
            )
            return 2
    except (OSError, TaskContractError, ContractError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    scopes = committed_obj["site_matched_payback_reconciliation"]["scopes"]
    s7 = scopes["oce_supported_7_site_scope"]
    s8 = scopes["full_8_site_scope_including_deep_space_ship"]
    rad = committed_obj["deep_space_burst_thermal_radiator_smoothing"]["sink_temperature_cases"]
    rad_saved = "/".join(r["radiator_area_saved_by_staggering_m2"] for r in rad)
    chk = committed_obj["cap_inc_r0_readiness_checklist"]
    print(
        f"OK: {_display_path(audit_path, root)} valid ({len(committed_raw)} bytes, "
        f"sha256={committed_sha}); hub_csvs={len(hub_pins)}; "
        f"payback_7site={s7['simulated_payback_weeks_targeted_fleet_relief']}wk "
        f"(same={s7['simulated_payback_weeks_same_fleet']}wk), "
        f"payback_8site={s8['simulated_payback_weeks_targeted_fleet_relief']}wk "
        f"(same={s8['simulated_payback_weeks_same_fleet']}wk); "
        f"radiator_saved_50_200_240K={rad_saved} m2; "
        f"readiness={chk['current_readiness']} "
        f"(parts={chk['active_part_count']}, checked_poses={chk['checked_poses']}, "
        f"sterile_fluid_path={str(chk['sterile_fluid_path']).lower()}, "
        f"physical_operation_authorized={str(chk['physical_operation_authorized']).lower()})"
    )
    return 0


def _add_emit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--site-summary-csv", type=Path, default=None)
    parser.add_argument("--counterfactual-csv", type=Path, default=None)
    parser.add_argument("--energy-thermal-csv", type=Path, default=None)
    parser.add_argument("--closure-trade-csv", type=Path, default=None)
    parser.add_argument("--scenario", type=Path, default=None)
    parser.add_argument("--contribution", type=Path, default=None)
    parser.add_argument("--capability-roadmap", type=Path, default=None)
    parser.add_argument("--fleet-relief", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for matched-payback-burst-thermal-and-readiness.json (defaults to stdout unless --check).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail non-zero if --out does not match freshly emitted canonical bytes.",
    )
    parser.set_defaults(func=_cmd_emit)


def build_parser() -> argparse.ArgumentParser:
    """Build the settlement-006 Phase 4.2 audit CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Emit and verify humanoid-robotics' settlement-006 Phase 4.2 "
            "site-matched payback, burst-thermal smoothing, and CAP-INC R0 readiness audit."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_emit = sub.add_parser(
        "emit",
        help="Emit canonical settlement-006 matched-payback, burst-thermal & readiness JSON.",
    )
    _add_emit_args(p_emit)

    p_emit_alias = sub.add_parser(
        "emit-settlement-006-audit",
        help="Alias for emit.",
    )
    _add_emit_args(p_emit_alias)

    p_check = sub.add_parser(
        "check",
        help=(
            "Verify vendored Hub Phase-3 CSV pins, frozen Phase-2 inputs, audit schema "
            "and physics/payback invariants, and byte-exact determinism."
        ),
    )
    p_check.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    p_check.add_argument("--audit", type=Path, default=None)
    p_check.add_argument("--site-summary-csv", type=Path, default=None)
    p_check.add_argument("--counterfactual-csv", type=Path, default=None)
    p_check.add_argument("--energy-thermal-csv", type=Path, default=None)
    p_check.add_argument("--closure-trade-csv", type=Path, default=None)
    p_check.add_argument(
        "--no-pin",
        action="store_true",
        help="Skip pinned SHA-256 verification.",
    )
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python3 -m humanoid_robotics.settlement_006_audit``."""
    args = build_parser().parse_args(argv)
    return args.func(args)


__all__ = [
    "ACTIVE_CAP_INC_IDS",
    "CLOSURE_TRADE_V6_CSV_COLUMNS",
    "COUNTERFACTUAL_V6_CSV_COLUMNS",
    "COUNTERFACTUAL_V6_SCENARIO_ORDER",
    "DEEP_SPACE_SINK_CASES",
    "DEFAULT_CLOSURE_TRADE_V6_CSV_RELPATH",
    "DEFAULT_COUNTERFACTUAL_V6_CSV_RELPATH",
    "DEFAULT_ENERGY_THERMAL_V6_CSV_RELPATH",
    "DEFAULT_GENERATED_BY_AUDIT_V6",
    "DEFAULT_SETTLEMENT_006_AUDIT_RELPATH",
    "DEFAULT_SITE_SUMMARY_V6_CSV_RELPATH",
    "ENERGY_THERMAL_V6_CSV_COLUMNS",
    "EXPECTED_ACTIVE_PART_COUNT",
    "EXPECTED_CHARGING_SAVED_SEQUENCE",
    "EXPECTED_DEEP_SPACE_KIT_FAB_HOURS",
    "EXPECTED_FAB_BAY_INVARIANT_HOURS",
    "EXPECTED_FULL_8_SITE_FAB_HOURS",
    "EXPECTED_HUMANOID_TARGETED_FULL_HOURS",
    "EXPECTED_OCE_7_SITE_FAB_HOURS",
    "FULL_8_CREWED_SITES",
    "HUB_PHASE3_COMMIT",
    "OCE_SUPPORTED_7_SITES",
    "PASSIVE_RADIATOR_EMISSIVITY",
    "PASSIVE_RADIATOR_TEMP_K",
    "PEAK_BURST_SAVED_KW",
    "PINNED_AUDIT_V6_BYTES",
    "PINNED_AUDIT_V6_SHA256",
    "PINNED_CLOSURE_TRADE_V6_CSV_BYTES",
    "PINNED_CLOSURE_TRADE_V6_CSV_SHA256",
    "PINNED_COUNTERFACTUAL_V6_CSV_BYTES",
    "PINNED_COUNTERFACTUAL_V6_CSV_SHA256",
    "PINNED_DEEP_SPACE_CLOSURE_JSON_BYTES",
    "PINNED_DEEP_SPACE_CLOSURE_JSON_SHA256",
    "PINNED_ENERGY_THERMAL_V6_CSV_BYTES",
    "PINNED_ENERGY_THERMAL_V6_CSV_SHA256",
    "PINNED_HABITAT_BUS_CLOSURE_JSON_BYTES",
    "PINNED_HABITAT_BUS_CLOSURE_JSON_SHA256",
    "PINNED_HUB_ALLOCATION_V6_JSON_BYTES",
    "PINNED_HUB_ALLOCATION_V6_JSON_SHA256",
    "PINNED_SITE_SUMMARY_V6_CSV_BYTES",
    "PINNED_SITE_SUMMARY_V6_CSV_SHA256",
    "RETIRED_CAP_INC_IDS",
    "SETTLEMENT_006_AUDIT_SCHEMA",
    "SIMULTANEOUS_TWO_UNIT_BURST_KW",
    "SITE_SUMMARY_V6_CSV_COLUMNS",
    "STAGE_GATE_DEFINITIONS",
    "STAGE_IDS",
    "STAGGERED_ONE_UNIT_BURST_KW",
    "STEFAN_BOLTZMANN_SIGMA",
    "build_parser",
    "build_settlement_006_audit",
    "main",
    "validate_settlement_006_audit",
    "verify_vendored_hub_phase3_csvs",
]

if __name__ == "__main__":
    raise SystemExit(main())
