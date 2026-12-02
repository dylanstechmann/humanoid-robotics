"""Settlement-005 Targeted Fleet-Relief, Orbital-Station Closure & Payback emitter.

AI-assisted personal hobby and learning prototype. Consumes the frozen Phase 3
``settlement-005`` allocation CSV exports vendored byte-exact from
``habitat-resource-sandbox`` (commit ``77cce813e8e77cc1556fadc1c169bbdbab8464cf``,
``allocation.json`` SHA-256 ``9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178``):

- ``examples/settlement-005/allocation/counterfactual-cap-inc.csv``
- ``examples/settlement-005/allocation/energy-thermal-overlay.csv``
- ``examples/settlement-005/allocation/site-summary.csv``
- ``examples/settlement-005/allocation/humanoid-skill-gaps.csv``

and cross-references frozen read-only artifacts inside ``humanoid-robotics``:

- ``examples/settlement-005/scenario.json``
- ``examples/settlement-005/operations-contribution.json``
- ``examples/settlement-004/cap-inc-simulation-impact.json``
- ``examples/settlement-004/fleet-relief-analysis.json``
- ``examples/settlement-003/capability-roadmap.json``
- ``examples/settlement-002/spares-requests.json``
- ``robots/pocket-pal/profile.json``

Emits canonical
``examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json``
(``schema: "humanoid-targeted-fleet-relief-and-orbital-closure/1"``) quantifying:

1. 4-way relief comparison across the 14-repo portfolio (``baseline_r0``,
   ``post_cap_inc_same_fleet``, ``post_cap_inc_targeted_fleet_relief`` [+105 h/wk /
   +210 kWh/wk across Moon/Mars/Orbital ONLY -> 0 saturated sites, 0 h/wk overflow,
   exact 151 h/wk S3 floor], analytical ``duty_cycle_extension_bound`` [+23.819993
   h/wk / +47.639986 kWh/wk exact minimum hours on those 3 sites], and
   ``post_cap_inc_full_fleet_relief`` [+294 h/wk / +588 kWh/wk across 8 sites,
   0 extra crew hours freed]).
2. ``orbital-station`` closure analysis documenting the exact 20 -> 14 repo delta
   closing ``settlement-004``'s ``10.3125`` h/wk overflow under 2 anchored units
   (``36.5/42`` h/wk, ``5.5`` h/wk spare — no 3rd orbital unit needed), plus
   charging, Ledger 1 radiator thermal area delta (``+0.734009 m^2`` @ 50 K /
   ``+0.947761 m^2`` @ 200 K for ``+0.25`` kW daily avg), and ``+0.814275`` h/wk
   wear-part spares fabrication load.
3. Cross-class performer displacement (``3`` h/wk ``same -> targeted``, ``48`` h/wk
   ``targeted -> full``, ``+96`` kWh/wk wasted charging under standard tie-breaker)
   and the Phase 3 ``retain_baseline_non_humanoid`` least-displacement check.
4. Updated 4-increment ``CAP-INC`` simulated ``R0`` fab payback (``301`` h across
   7 roadmap sites; ``346`` h including optional ``deep-space-ship`` kit).
5. Dual ``settlement-002`` robot surplus clearance (``7/7`` baseline sites within
   ``active_14_repo_adjusted_surplus``, spotlighting ``earth-subsurface`` and
   ``orbital-station``).

All quantities remain strictly at ``readiness: "R0"``, ``simulation_only: true``,
``counterfactual_simulation_only: true``, ``physical_operation_authorized: false``,
``sterile_fluid_path: false``, ``manufacturing_release: false``,
``fabrication_release: false``, ``eligible_for_fabrication: false``,
``physical_flight_ready: false``, ``habitability_assessed: false``,
``sustainability: "not_assessed"``, and ``BG-001..015`` UNRESOLVED.
"""

from __future__ import annotations

import csv
from decimal import Decimal
import io
from pathlib import Path
from typing import Any

from .cap_inc_impact import (
    DEEP_SPACE_OCE_FAB_CAPACITY_HOURS_PER_WEEK,
    DEFAULT_CAP_INC_IMPACT_RELPATH,
    REQUIRED_FALSE_GOVERNANCE_FLAGS,
    REQUIRED_TRUE_GOVERNANCE_FLAGS,
    _r0_scenario_governance,
    validate_cap_inc_simulation_impact,
)
from .capability_roadmap import (
    CAPABILITY_INCREMENT_SPECS,
    DEFAULT_CAPABILITY_ROADMAP_RELPATH,
    GAPS_CSV_COLUMNS,
    OCE_BAY_FAB_01_WEEKLY_HOURS,
    OCE_WO_ROB_001_WEEKLY_HOURS,
    OCE_WO_ROB_002_WEEKLY_HOURS,
    validate_capability_roadmap,
)
from .operating_cycles import CANONICAL_GATE_IDS
from .settlement import (
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _load_json_object,
)
from .settlement_003 import (
    DEFAULT_PROFILE_RELPATH,
    HUMANOID_READINESS,
    _validate_pocket_pal_profile,
)
from .settlement_004 import (
    DEFAULT_FLEET_RELIEF_RELPATH,
    POCKET_PAL_KWH_PER_ROBOT_HOUR,
    _extract_pocket_pal_unit_profile,
    validate_fleet_relief_analysis,
)
from .settlement_005 import (
    DEFAULT_OPERATIONS_CONTRIBUTION_V5_RELPATH,
    DEFAULT_SCENARIO_V5_RELPATH,
    PINNED_DEEP_SPACE_LEDGERS_SHA256,
)
from .settlement_005_contract import (
    ContractError,
    SCENARIO_ID as EXPECTED_SCENARIO_V5_ID,
    SCENARIO_SCHEMA as SCENARIO_V5_SCHEMA,
    canonical_json,
    fmt_decimal,
    load_scenario,
    parse_nonneg_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .settlement_multisite import DEFAULT_SPARES_LEDGER_RELPATH, SEVEN
from .task import TaskContractError, _list, _object, _text

TARGETED_FLEET_RELIEF_SCHEMA = "humanoid-targeted-fleet-relief-and-orbital-closure/1"
HUB_REPO = "habitat-resource-sandbox"
HUB_ALLOCATION_V5_COMMIT = "77cce813e8e77cc1556fadc1c169bbdbab8464cf"
HUB_ALLOCATION_V5_COMMIT_SHORT = "77cce813"
PINNED_HUB_ALLOCATION_V5_JSON_BYTES = 1468270
PINNED_HUB_ALLOCATION_V5_JSON_SHA256 = (
    "9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178"
)

DEFAULT_COUNTERFACTUAL_V5_CSV_RELPATH = (
    "examples/settlement-005/allocation/counterfactual-cap-inc.csv"
)
DEFAULT_ENERGY_THERMAL_V5_CSV_RELPATH = (
    "examples/settlement-005/allocation/energy-thermal-overlay.csv"
)
DEFAULT_SITE_SUMMARY_V5_CSV_RELPATH = (
    "examples/settlement-005/allocation/site-summary.csv"
)
DEFAULT_HUMANOID_SKILL_GAPS_V5_CSV_RELPATH = (
    "examples/settlement-005/allocation/humanoid-skill-gaps.csv"
)
DEFAULT_TARGETED_FLEET_RELIEF_RELPATH = (
    "examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json"
)

DEFAULT_GENERATED_BY_TARGETED_RELIEF = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-targeted-fleet-relief "
    "--out examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json"
)

# Exact byte-length and SHA-256 pins for the frozen Phase 3 CSVs vendored from
# habitat-resource-sandbox commit 77cce813e8e77cc1556fadc1c169bbdbab8464cf.
PINNED_COUNTERFACTUAL_V5_CSV_BYTES = 9175
PINNED_COUNTERFACTUAL_V5_CSV_SHA256 = (
    "2bdaa2ff855fbb68b980bcdedbb961bbfa1a27d60372391f6ccf218fec711ba4"
)
PINNED_ENERGY_THERMAL_V5_CSV_BYTES = 4311
PINNED_ENERGY_THERMAL_V5_CSV_SHA256 = (
    "ddea3d440b0652ba734f93030590a1f3311d415f5f1f3940abb4d1ea7c190df3"
)
PINNED_SITE_SUMMARY_V5_CSV_BYTES = 1841
PINNED_SITE_SUMMARY_V5_CSV_SHA256 = (
    "e81a89b9531c046f522dccbdb310d5dde5e80d1d0f9692a23ff97f3fc81e0c98"
)
PINNED_HUMANOID_SKILL_GAPS_V5_CSV_BYTES = 1972
PINNED_HUMANOID_SKILL_GAPS_V5_CSV_SHA256 = (
    "9b7fb1d1f3ff490c8da1d4c50ba555e72c2c9fb7c65058e142b2d1213d8d1019"
)

COUNTERFACTUAL_V5_CSV_COLUMNS: tuple[str, ...] = (
    "scenario_name",
    "site_id",
    "tier",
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

SITE_SUMMARY_V5_CSV_COLUMNS: tuple[str, ...] = (
    "site_id",
    "tier",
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

ENERGY_THERMAL_V5_CSV_COLUMNS: tuple[str, ...] = (
    "site_id",
    "tier",
    "settlement_002_elec_supply_kwh_d",
    "settlement_002_elec_demand_kwh_d",
    "settlement_002_elec_net_kwh_d",
    "pruned_retired_elec_demand_kwh_d",
    "adjusted_14_repo_elec_demand_kwh_d",
    "adjusted_14_repo_elec_net_kwh_d",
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
    "deep_space_primary_heat_kw_v2",
    "deep_space_primary_heat_kw_14_repo",
    "deep_space_aug_heat_kw_v2",
    "deep_space_aug_heat_kw_14_repo",
    "deep_space_water_l_d_v2",
    "deep_space_water_l_d_14_repo",
    "deep_space_margin_50k_primary_kw_14_repo",
    "deep_space_margin_50k_aug_kw_14_repo",
    "deep_space_margin_200k_primary_kw_14_repo",
    "deep_space_margin_200k_aug_kw_14_repo",
    "deep_space_margin_240k_primary_kw_14_repo",
    "deep_space_margin_240k_aug_kw_14_repo",
    "overlay_note",
)

COUNTERFACTUAL_V5_SCENARIO_ORDER: tuple[str, ...] = (
    "baseline_r0",
    "post_cap_inc_same_fleet",
    "post_cap_inc_targeted_fleet_relief",
    "post_cap_inc_full_fleet_relief",
)

SCENARIO_V5_DESCRIPTIONS: dict[str, str] = {
    "baseline_r0": (
        "Unmodified 14-active-repo settlement-005 R0 baseline allocation across all 9 "
        "sites (300.38001 h/wk humanoid pool, 219.5 h/wk <= S2 ceiling, 151 h/wk S3 floor)."
    ),
    "post_cap_inc_same_fleet": (
        "Counterfactual R0 simulation unlocking the 4 active hardware CAP-INC skills "
        "(instrument_operation, planting_harvesting, liquid_handling, irrigation_maintenance; "
        "excluding satellite-platform and retired organoid-phenotyping sterile_technique / "
        "CAP-INC-04 mask-QC) on unchanged baseline humanoid capacity (300.38001 h/wk), "
        "saturating ONLY 3 sites (moon-subsurface 5.794997, mars-subsurface 2.524996, "
        "orbital-station 15.5 = 23.819993 h/wk total overflow)."
    ),
    "post_cap_inc_targeted_fleet_relief": (
        "Counterfactual R0 simulation adding +1 Pocket Pal unit ONLY to the 3 sites that "
        "saturated under same_fleet (+42 h/wk moon-subsurface, +42 h/wk mars-subsurface, "
        "+21 h/wk orbital-station = +105 h/wk / +210 kWh/wk total to 405.38001 h/wk), "
        "clearing 100% of <= S2 overflow (0 saturated sites, exact 151 h/wk S3 floor)."
    ),
    "post_cap_inc_full_fleet_relief": (
        "Counterfactual R0 8-site comparison baseline (+42 h/wk on 6 gravity/terrestrial "
        "sites + +21 h/wk on orbital-station and deep-space-ship = +294 h/wk / +588 kWh/wk "
        "to 594.38001 h/wk), yielding 0 extra crew hours freed over targeted relief while "
        "displacing 48 h/wk of fabrication_bay work (+96 kWh/wk allocated charging)."
    ),
}

EXPECTED_V5_SAME_FLEET_SATURATED_SITES: tuple[str, ...] = (
    "moon-subsurface",
    "mars-subsurface",
    "orbital-station",
)

ACTIVE_V5_CAP_INC_SKILLS: tuple[str, ...] = (
    "instrument_operation",
    "planting_harvesting",
    "liquid_handling",
    "irrigation_maintenance",
)
RETIRED_V5_CAP_INC_SKILLS: tuple[str, ...] = (
    "data_review_evidence",
    "sterile_technique",
)

ZERO = Decimal("0")
HUNDRED = Decimal("100")
TWENTY_FOUR = Decimal("24")
THOUSAND = Decimal("1000")

# Exact settlement-005 Phase 3 portfolio invariants (habitat-resource-sandbox 77cce813).
PORTFOLIO_V5_UNIQUE_S2_CEILING_HOURS_PER_WEEK = Decimal("219.5")
PORTFOLIO_V5_S3_FLOOR_HOURS_PER_WEEK = Decimal("151")
PORTFOLIO_V5_ACTIVE_4_INC_7_SITE_FAB_HOURS = Decimal("301")
PORTFOLIO_V5_DEEP_SPACE_KIT_FAB_HOURS = Decimal("45")
PORTFOLIO_V5_EXTENDED_8_SITE_FAB_HOURS = Decimal("346")

# CODATA 2018 Stefan-Boltzmann & Ledger 1 radiator parameters from frozen
# habitat-resource-sandbox/examples/settlement-004/deep-space-ship-ledgers-v2.json
# (SHA-256 a454387f3a9640b0a123eab80d4943db8b4a233a339245838b4953b2645945d9).
STEFAN_BOLTZMANN_SIGMA = Decimal("5.670374419e-8")
LEDGER_1_RADIATOR_EMISSIVITY = Decimal("0.85")
LEDGER_1_RADIATOR_TEMP_K = Decimal("290")
LEDGER_1_SINK_CASES: tuple[tuple[str, Decimal], ...] = (
    ("deep_space_cruise_nominal", Decimal("50")),
    ("sunlit_near_planet_conservative", Decimal("200")),
    ("warm_planetary_high_beta_stress", Decimal("240")),
)

# Multi-skill task remaining in settlement-005 humanoid-skill-gaps.csv
# (reconciles 221.5 - 2 = 219.5 h/wk unique <= S2 ceiling).
SETTLEMENT_005_OVERLAPPING_MULTI_SKILL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "rural-florida-agriculture:deep-space-capillary-hydroponics-irrigation-maintenance",
        "missing_skills": ("liquid_handling", "irrigation_maintenance"),
        "increment_ids": ("CAP-INC-02", "CAP-INC-05"),
        "site_count": 1,
        "overlap_hours_per_week": Decimal("2"),
        "note": (
            "Sole remaining multi-skill gap task in the 14-active-repo portfolio "
            "(2 h/wk on deep-space-ship requiring both CAP-INC-02 liquid_handling "
            "and CAP-INC-05 irrigation_maintenance); retired organoid-oxygen-lab "
            "(24 h/wk) and organoid-phenotyping (21 h/wk) overlaps were removed."
        ),
    },
)

# Exact orbital-station 20 -> 14 repo task delta pinned read-only from frozen
# settlement-004 (2ac77b65...) vs settlement-005 (9fb0aadc...) allocation ledgers.
ORBITAL_STATION_RETIRED_REMOVED_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "open-perfusion-rig:benchtop-carriage-pump-assembly",
        "repo": "open-perfusion-rig",
        "safety_class": "S2_human_in_loop",
        "demand_hours": Decimal("1.5"),
        "settlement_004_post_cap_inc_performer": "humanoid",
        "humanoid_bound_in_settlement_004": True,
        "baseline_humanoid_in_settlement_004": True,
    },
    {
        "task_id": "open-perfusion-rig:flow-rate-pressure-calibration",
        "repo": "open-perfusion-rig",
        "safety_class": "S2_human_in_loop",
        "demand_hours": Decimal("2"),
        "settlement_004_post_cap_inc_performer": "humanoid",
        "humanoid_bound_in_settlement_004": True,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "open-perfusion-rig:print-syringe-carriage",
        "repo": "open-perfusion-rig",
        "safety_class": "S1_supervised_low_risk",
        "demand_hours": Decimal("0.82"),
        "settlement_004_post_cap_inc_performer": "fabrication_bay",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "organoid-oxygen-lab:diffusion-reaction-simulation-runs",
        "repo": "organoid-oxygen-lab",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("3"),
        "settlement_004_post_cap_inc_performer": "software_agent",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "organoid-oxygen-lab:perfusion-oxygen-boundary-setup",
        "repo": "organoid-oxygen-lab",
        "safety_class": "S2_human_in_loop",
        "demand_hours": Decimal("4"),
        "settlement_004_post_cap_inc_performer": "humanoid",
        "humanoid_bound_in_settlement_004": True,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "organoid-phenotyping:brightfield-organoid-imaging-limited-envelope",
        "repo": "organoid-phenotyping",
        "safety_class": "S1_supervised_low_risk",
        "demand_hours": Decimal("4.8125"),
        "settlement_004_post_cap_inc_performer": "humanoid",
        "humanoid_bound_in_settlement_004": True,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "organoid-phenotyping:culture-media-exchange",
        "repo": "organoid-phenotyping",
        "safety_class": "S2_human_in_loop",
        "demand_hours": Decimal("3.5"),
        "settlement_004_post_cap_inc_performer": "humanoid",
        "humanoid_bound_in_settlement_004": True,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "organoid-phenotyping:mask-qc-provenance-audit-limited-envelope",
        "repo": "organoid-phenotyping",
        "safety_class": "S2_human_in_loop",
        "demand_hours": Decimal("5.25"),
        "settlement_004_post_cap_inc_performer": "software_agent_via_cap_inc_04",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "regen-benchmark-kit:fold-grouping-and-non-biological-claim-audit",
        "repo": "regen-benchmark-kit",
        "safety_class": "S3_crew_judgement_only",
        "demand_hours": Decimal("0.5"),
        "settlement_004_post_cap_inc_performer": "crew",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "regen-benchmark-kit:grouped-cv-leakage-and-provenance-verification",
        "repo": "regen-benchmark-kit",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("1.5"),
        "settlement_004_post_cap_inc_performer": "software_agent",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "senescence-module-score:automated-senmayo-sasp-control-bin-scoring",
        "repo": "senescence-module-score",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("2"),
        "settlement_004_post_cap_inc_performer": "software_agent",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "senescence-module-score:human-public-cohort-specificity-and-negative-control-audit",
        "repo": "senescence-module-score",
        "safety_class": "S3_crew_judgement_only",
        "demand_hours": Decimal("1"),
        "settlement_004_post_cap_inc_performer": "crew",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "senolytic-likeness-screen:chemical-triage-boundary-review",
        "repo": "senolytic-likeness-screen",
        "safety_class": "S3_crew_judgement_only",
        "demand_hours": Decimal("0.5"),
        "settlement_004_post_cap_inc_performer": "crew",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
    {
        "task_id": "senolytic-likeness-screen:descriptor-proximity-triage-run",
        "repo": "senolytic-likeness-screen",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("1.5"),
        "settlement_004_post_cap_inc_performer": "software_agent",
        "humanoid_bound_in_settlement_004": False,
        "baseline_humanoid_in_settlement_004": False,
    },
)

ORBITAL_STATION_ACTIVE_ADDED_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "aerial-workload-study:orbital-station-freeflyer-exception-review",
        "repo": "aerial-workload-study",
        "safety_class": "S3_crew_judgement_only",
        "demand_hours": Decimal("0.5"),
        "performer_class": "crew",
    },
    {
        "task_id": "aerial-workload-study:orbital-station-telemetry-and-freeflyer-schedule-audit",
        "repo": "aerial-workload-study",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("1.5"),
        "performer_class": "software_agent",
    },
    {
        "task_id": "artificial-womb-models:microgravity-contention-sensor-failover-observability",
        "repo": "artificial-womb-models",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("1"),
        "performer_class": "software_agent",
    },
    {
        "task_id": "base-editing-evidence:portfolio-denominator-and-receipt-audit",
        "repo": "base-editing-evidence",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("1"),
        "performer_class": "software_agent",
    },
    {
        "task_id": "iris-color-without-contacts:measured-melanin-optics-and-gate-qc",
        "repo": "iris-color-without-contacts",
        "safety_class": "S0_software_only",
        "demand_hours": Decimal("0.5"),
        "performer_class": "software_agent",
    },
)

# Pinned Phase 3 dual settlement-002 net robot & crew surpluses from
# habitat-resource-sandbox/examples/settlement-005/allocation/allocation.json
# (SHA-256 9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178),
# cross-checked against site-summary.csv statuses and fleet-relief-analysis.json.
PINNED_S002_DUAL_ROBOT_SURPLUS_BY_SITE: dict[str, dict[str, Any]] = {
    "earth-subsurface": {
        "frozen_robot_surplus_hours_per_week": Decimal("24.581718"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("9.625"),
        "pruned_s002_robot_repos": ("organoid-phenotyping",),
        "frozen_crew_surplus_hours_per_week": Decimal("653.803332"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("8.75"),
    },
    "moon-subsurface": {
        "frozen_robot_surplus_hours_per_week": Decimal("14.611926"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("4.8125"),
        "pruned_s002_robot_repos": ("organoid-phenotyping",),
        "frozen_crew_surplus_hours_per_week": Decimal("692.431663"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("5.25"),
    },
    "mars-subsurface": {
        "frozen_robot_surplus_hours_per_week": Decimal("20.315533"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("4.8125"),
        "pruned_s002_robot_repos": ("organoid-phenotyping",),
        "frozen_crew_surplus_hours_per_week": Decimal("688.636662"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("5.25"),
    },
    "earth-underwater": {
        "frozen_robot_surplus_hours_per_week": Decimal("27.990186"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("4.8125"),
        "pruned_s002_robot_repos": ("organoid-phenotyping",),
        "frozen_crew_surplus_hours_per_week": Decimal("744.636669"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("5.25"),
    },
    "orbital-station": {
        "frozen_robot_surplus_hours_per_week": Decimal("13.219472"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("4.8125"),
        "pruned_s002_robot_repos": ("organoid-phenotyping",),
        "frozen_crew_surplus_hours_per_week": Decimal("761.086669"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("5.25"),
    },
    "satellite-platform": {
        "frozen_robot_surplus_hours_per_week": Decimal("7"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("0"),
        "pruned_s002_robot_repos": (),
        "frozen_crew_surplus_hours_per_week": Decimal("0"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("0"),
    },
    "sky-island": {
        "frozen_robot_surplus_hours_per_week": Decimal("28.865186"),
        "pruned_s002_robot_demand_hours_per_week": Decimal("4.8125"),
        "pruned_s002_robot_repos": ("organoid-phenotyping",),
        "frozen_crew_surplus_hours_per_week": Decimal("726.436669"),
        "pruned_s002_crew_demand_hours_per_week": Decimal("5.25"),
    },
}

# Pinned Phase 3 least-displacement sensitivity check from allocation.json
# (SHA-256 9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178),
# cross-checked against counterfactual-cap-inc.csv standard totals.
PINNED_LEAST_DISPLACEMENT_RETAIN_BASELINE: dict[str, dict[str, Decimal]] = {
    "baseline_r0": {
        "humanoid_allocated_hours": Decimal("108.5"),
        "fabrication_bay_allocated_hours": Decimal("48.152354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
    "post_cap_inc_same_fleet": {
        "humanoid_allocated_hours": Decimal("271.680007"),
        "fabrication_bay_allocated_hours": Decimal("80.652354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
    "post_cap_inc_targeted_fleet_relief": {
        "humanoid_allocated_hours": Decimal("295.5"),
        "fabrication_bay_allocated_hours": Decimal("80.652354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
    "post_cap_inc_full_fleet_relief": {
        "humanoid_allocated_hours": Decimal("328"),
        "fabrication_bay_allocated_hours": Decimal("48.152354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
}

PINNED_LEAST_DISPLACEMENT_STATIONARY_FIRST: dict[str, dict[str, Decimal]] = {
    "baseline_r0": {
        "humanoid_allocated_hours": Decimal("76"),
        "fabrication_bay_allocated_hours": Decimal("80.652354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
    "post_cap_inc_same_fleet": {
        "humanoid_allocated_hours": Decimal("271.680007"),
        "fabrication_bay_allocated_hours": Decimal("80.652354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
    "post_cap_inc_targeted_fleet_relief": {
        "humanoid_allocated_hours": Decimal("295.5"),
        "fabrication_bay_allocated_hours": Decimal("80.652354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
    "post_cap_inc_full_fleet_relief": {
        "humanoid_allocated_hours": Decimal("295.5"),
        "fabrication_bay_allocated_hours": Decimal("80.652354"),
        "baseline_non_humanoid_to_humanoid_displaced_hours": Decimal("0"),
    },
}


def _parse_signed_decimal_str(raw: str, label: str) -> Decimal:
    """Parse a finite signed decimal string (rejecting empty/NaN/Inf)."""
    text = raw.strip()
    if not text:
        raise TaskContractError(f"empty decimal string for {label}")
    try:
        dec = Decimal(text)
    except Exception as exc:
        raise TaskContractError(f"invalid decimal string for {label}: {raw!r}") from exc
    if not dec.is_finite():
        raise TaskContractError(f"non-finite decimal for {label}: {raw!r}")
    return dec


def _parse_optional_signed_decimal(raw: str, label: str) -> Decimal | None:
    """Parse an optional CSV cell as Decimal or None when blank."""
    if not raw.strip():
        return None
    return _parse_signed_decimal_str(raw, label)


def _parse_counterfactual_v5_csv(
    path: Path,
    declared_sites: list[str],
) -> tuple[dict[str, dict[str, dict[str, Any]]], bytes]:
    """Read and strictly validate examples/settlement-005/allocation/counterfactual-cap-inc.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read counterfactual CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"counterfactual CSV {path} is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != COUNTERFACTUAL_V5_CSV_COLUMNS:
        raise TaskContractError(
            f"counterfactual CSV header mismatch at {path}: expected "
            f"{list(COUNTERFACTUAL_V5_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    expected_site_set = set(declared_sites) | {"PORTFOLIO_TOTAL"}
    by_scenario: dict[str, dict[str, dict[str, Any]]] = {}

    for row_num, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(
                f"counterfactual CSV row {row_num} has malformed column count"
            )
        scenario_name = _text(row["scenario_name"], f"counterfactual row {row_num}.scenario_name")
        if scenario_name not in COUNTERFACTUAL_V5_SCENARIO_ORDER:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} has unknown scenario_name {scenario_name!r}"
            )
        site_id = _text(row["site_id"], f"counterfactual row {row_num}.site_id")
        if site_id not in expected_site_set:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} has undeclared site_id {site_id!r}"
            )
        tier = _text(row["tier"], f"counterfactual row {row_num}.tier")
        if site_id == "PORTFOLIO_TOTAL" and tier != "portfolio_total":
            raise TaskContractError(
                f"counterfactual CSV row {row_num} PORTFOLIO_TOTAL must have tier 'portfolio_total'"
            )

        # Strict R0 counterfactual governance boundary on every row.
        if row["counterfactual_simulation_only"] != "true":
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) must keep "
                f"counterfactual_simulation_only='true', got {row['counterfactual_simulation_only']!r}"
            )
        if row["readiness"] != HUMANOID_READINESS:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) must keep "
                f"readiness='{HUMANOID_READINESS}', got {row['readiness']!r}"
            )
        if row["physical_operation_authorized"] != "false":
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) must keep "
                f"physical_operation_authorized='false', got {row['physical_operation_authorized']!r}"
            )
        if row["sterile_fluid_path"] != "false":
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) must keep "
                f"sterile_fluid_path='false', got {row['sterile_fluid_path']!r}"
            )
        if row["gates_status"] != "BG-001..015 UNRESOLVED":
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) must keep "
                f"gates_status='BG-001..015 UNRESOLVED', got {row['gates_status']!r}"
            )

        try:
            total_demand = parse_nonneg_decimal_str(row["total_demand_hours"])
            automated = parse_nonneg_decimal_str(row["automated_hours"])
            crew = parse_nonneg_decimal_str(row["crew_hours"])
            unallocated = parse_nonneg_decimal_str(row["unallocated_hours"])
            s2_crew_unalloc = parse_nonneg_decimal_str(
                row["s2_or_lower_crew_and_unallocated_hours"]
            )
            s3_crew = parse_nonneg_decimal_str(row["s3_crew_hours"])
            auto_frac = parse_nonneg_decimal_str(row["automation_fraction"])
            hum_cap = parse_nonneg_decimal_str(row["humanoid_capacity_hours"])
            hum_added = parse_nonneg_decimal_str(row["humanoid_added_capacity_hours_vs_baseline"])
            hum_alloc = parse_nonneg_decimal_str(row["humanoid_allocated_hours"])
            hum_rem = parse_nonneg_decimal_str(row["humanoid_remaining_hours"])
            fab_alloc = parse_nonneg_decimal_str(row["fabrication_bay_allocated_hours"])
            pp_cap_kwh = parse_nonneg_decimal_str(row["pocket_pal_capacity_charging_kwh_per_week"])
            pp_alloc_kwh = parse_nonneg_decimal_str(
                row["pocket_pal_allocated_charging_kwh_per_week"]
            )
            crew_freed = parse_nonneg_decimal_str(row["crew_hours_freed_vs_baseline"])
            long_demand = parse_nonneg_decimal_str(row["unique_longevity_demand_hours"])
            long_auto = parse_nonneg_decimal_str(row["unique_longevity_automated_hours"])
            long_crew = parse_nonneg_decimal_str(row["unique_longevity_crew_hours"])
            long_frac = parse_nonneg_decimal_str(row["unique_longevity_automation_fraction"])
        except ValueError as exc:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) invalid decimal: {exc}"
            ) from exc

        # Exact row-level conservation & physics checks.
        if automated + crew + unallocated != total_demand:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"automated ({automated}) + crew ({crew}) + unallocated ({unallocated}) "
                f"!= total_demand ({total_demand})"
            )
        if s2_crew_unalloc + s3_crew != crew + unallocated:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"s2_or_lower ({s2_crew_unalloc}) + s3 ({s3_crew}) != crew+unallocated ({crew + unallocated})"
            )
        if hum_alloc + hum_rem != hum_cap:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"humanoid_allocated ({hum_alloc}) + humanoid_remaining ({hum_rem}) "
                f"!= humanoid_capacity ({hum_cap})"
            )
        if pp_cap_kwh != hum_cap * POCKET_PAL_KWH_PER_ROBOT_HOUR:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"pocket_pal_capacity_charging_kwh_per_week ({pp_cap_kwh}) != 2 * {hum_cap}"
            )
        if pp_alloc_kwh != hum_alloc * POCKET_PAL_KWH_PER_ROBOT_HOUR:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"pocket_pal_allocated_charging_kwh_per_week ({pp_alloc_kwh}) != 2 * {hum_alloc}"
            )
        if long_auto + long_crew != long_demand:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"longevity automated ({long_auto}) + crew ({long_crew}) != demand ({long_demand})"
            )
        expected_af = fmt_decimal(automated / total_demand) if total_demand > ZERO else "0"
        if row["automation_fraction"] != expected_af:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"automation_fraction {row['automation_fraction']!r} != expected {expected_af!r}"
            )
        expected_laf = fmt_decimal(long_auto / long_demand) if long_demand > ZERO else "0"
        if row["unique_longevity_automation_fraction"] != expected_laf:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"unique_longevity_automation_fraction {row['unique_longevity_automation_fraction']!r} "
                f"!= expected {expected_laf!r}"
            )

        sat_raw = row["humanoid_saturated"]
        if site_id == "PORTFOLIO_TOTAL":
            try:
                sat_count: int | None = int(sat_raw)
                if sat_count < 0:
                    raise ValueError("negative saturated count")
            except ValueError as exc:
                raise TaskContractError(
                    f"counterfactual CSV row {row_num} PORTFOLIO_TOTAL invalid humanoid_saturated {sat_raw!r}"
                ) from exc
            sat_val: bool | int = sat_count
        else:
            if sat_raw not in ("true", "false"):
                raise TaskContractError(
                    f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) invalid "
                    f"humanoid_saturated {sat_raw!r}"
                )
            sat_bool = sat_raw == "true"
            if sat_bool != (hum_cap > ZERO and hum_rem == ZERO):
                raise TaskContractError(
                    f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                    f"humanoid_saturated={sat_bool} inconsistent with remaining={hum_rem}"
                )
            sat_val = sat_bool

        sc_map = by_scenario.setdefault(scenario_name, {})
        if site_id in sc_map:
            raise TaskContractError(
                f"duplicate ({scenario_name}, {site_id}) row in counterfactual CSV"
            )
        sc_map[site_id] = {
            "scenario_name": scenario_name,
            "site_id": site_id,
            "tier": tier,
            "total_demand_hours": total_demand,
            "automated_hours": automated,
            "crew_hours": crew,
            "unallocated_hours": unallocated,
            "s2_or_lower_crew_and_unallocated_hours": s2_crew_unalloc,
            "s3_crew_hours": s3_crew,
            "automation_fraction": auto_frac,
            "humanoid_capacity_hours": hum_cap,
            "humanoid_added_capacity_hours_vs_baseline": hum_added,
            "humanoid_allocated_hours": hum_alloc,
            "humanoid_remaining_hours": hum_rem,
            "humanoid_saturated": sat_val,
            "fabrication_bay_allocated_hours": fab_alloc,
            "pocket_pal_capacity_charging_kwh_per_week": pp_cap_kwh,
            "pocket_pal_allocated_charging_kwh_per_week": pp_alloc_kwh,
            "crew_hours_freed_vs_baseline": crew_freed,
            "unique_longevity_demand_hours": long_demand,
            "unique_longevity_automated_hours": long_auto,
            "unique_longevity_crew_hours": long_crew,
            "unique_longevity_automation_fraction": long_frac,
        }

    # Verify all 4 scenarios and all 9 sites + PORTFOLIO_TOTAL exist, and PORTFOLIO_TOTAL sums match.
    for sc_name in COUNTERFACTUAL_V5_SCENARIO_ORDER:
        if sc_name not in by_scenario:
            raise TaskContractError(f"counterfactual CSV missing scenario {sc_name!r}")
        sc_map = by_scenario[sc_name]
        if missing := sorted(expected_site_set - set(sc_map.keys())):
            raise TaskContractError(
                f"counterfactual CSV scenario {sc_name!r} missing rows: {', '.join(missing)}"
            )
        pt = sc_map["PORTFOLIO_TOTAL"]
        for field in (
            "total_demand_hours",
            "automated_hours",
            "crew_hours",
            "unallocated_hours",
            "s2_or_lower_crew_and_unallocated_hours",
            "s3_crew_hours",
            "humanoid_capacity_hours",
            "humanoid_added_capacity_hours_vs_baseline",
            "humanoid_allocated_hours",
            "humanoid_remaining_hours",
            "fabrication_bay_allocated_hours",
            "pocket_pal_capacity_charging_kwh_per_week",
            "pocket_pal_allocated_charging_kwh_per_week",
            "crew_hours_freed_vs_baseline",
            "unique_longevity_demand_hours",
            "unique_longevity_automated_hours",
            "unique_longevity_crew_hours",
        ):
            site_sum = sum((sc_map[sid][field] for sid in declared_sites), ZERO)
            if site_sum != pt[field]:
                raise TaskContractError(
                    f"counterfactual CSV {sc_name} PORTFOLIO_TOTAL.{field} ({pt[field]}) "
                    f"!= sum across sites ({site_sum})"
                )
        sat_site_count = sum(1 for sid in declared_sites if sc_map[sid]["humanoid_saturated"] is True)
        if pt["humanoid_saturated"] != sat_site_count:
            raise TaskContractError(
                f"counterfactual CSV {sc_name} PORTFOLIO_TOTAL.humanoid_saturated ({pt['humanoid_saturated']}) "
                f"!= saturated site count ({sat_site_count})"
            )

    return by_scenario, raw


def _parse_site_summary_v5_csv(
    path: Path,
    declared_sites: list[str],
) -> tuple[dict[str, dict[str, Any]], bytes]:
    """Read and strictly validate examples/settlement-005/allocation/site-summary.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read site-summary CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"site-summary CSV {path} is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != SITE_SUMMARY_V5_CSV_COLUMNS:
        raise TaskContractError(
            f"site-summary CSV header mismatch at {path}: expected "
            f"{list(SITE_SUMMARY_V5_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    rows_by_site: dict[str, dict[str, Any]] = {}
    for row_num, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(f"site-summary CSV row {row_num} has malformed column count")
        site_id = _text(row["site_id"], f"site-summary row {row_num}.site_id")
        if site_id in rows_by_site:
            raise TaskContractError(f"duplicate site_id in site-summary CSV: {site_id!r}")
        try:
            task_unit_count = int(row["task_unit_count"])
            if task_unit_count < 0:
                raise ValueError("negative task_unit_count")
            total_demand = parse_nonneg_decimal_str(row["total_demand_hours"])
            automated = parse_nonneg_decimal_str(row["automated_hours"])
            crew = parse_nonneg_decimal_str(row["crew_hours"])
            unallocated = parse_nonneg_decimal_str(row["unallocated_hours"])
            s2_crew_unalloc = parse_nonneg_decimal_str(
                row["s2_or_lower_crew_and_unallocated_hours"]
            )
            s3_crew = parse_nonneg_decimal_str(row["s3_crew_hours"])
            auto_frac = parse_nonneg_decimal_str(row["automation_fraction"])
            crew_class = parse_nonneg_decimal_str(row["crew_class_hours"])
            humanoid = parse_nonneg_decimal_str(row["humanoid_hours"])
            drone = parse_nonneg_decimal_str(row["drone_hours"])
            ce = parse_nonneg_decimal_str(row["construction_equipment_hours"])
            fab = parse_nonneg_decimal_str(row["fabrication_bay_hours"])
            sw = parse_nonneg_decimal_str(row["software_agent_hours"])
        except ValueError as exc:
            raise TaskContractError(
                f"site-summary CSV row {row_num} ({site_id}) invalid numeric field: {exc}"
            ) from exc

        if automated + crew + unallocated != total_demand:
            raise TaskContractError(
                f"site-summary CSV row {row_num} ({site_id}) demand conservation mismatch"
            )
        if s2_crew_unalloc + s3_crew != crew + unallocated:
            raise TaskContractError(
                f"site-summary CSV row {row_num} ({site_id}) s2+s3 != crew+unallocated"
            )
        if crew_class != crew:
            raise TaskContractError(
                f"site-summary CSV row {row_num} ({site_id}) crew_class_hours != crew_hours"
            )
        if humanoid + drone + ce + fab + sw != automated:
            raise TaskContractError(
                f"site-summary CSV row {row_num} ({site_id}) performer sum != automated_hours"
            )

        rows_by_site[site_id] = {
            "site_id": site_id,
            "tier": _text(row["tier"], f"site-summary row {row_num}.tier"),
            "task_unit_count": task_unit_count,
            "total_demand_hours": total_demand,
            "automated_hours": automated,
            "crew_hours": crew,
            "unallocated_hours": unallocated,
            "s2_or_lower_crew_and_unallocated_hours": s2_crew_unalloc,
            "s3_crew_hours": s3_crew,
            "automation_fraction": auto_frac,
            "humanoid_hours": humanoid,
            "drone_hours": drone,
            "construction_equipment_hours": ce,
            "fabrication_bay_hours": fab,
            "software_agent_hours": sw,
            "settlement_002_frozen_crosscheck_status": _text(
                row["settlement_002_frozen_crosscheck_status"],
                f"site-summary row {row_num}.settlement_002_frozen_crosscheck_status",
            ),
            "settlement_002_adjusted_14_repo_status": _text(
                row["settlement_002_adjusted_14_repo_status"],
                f"site-summary row {row_num}.settlement_002_adjusted_14_repo_status",
            ),
        }

    if missing := sorted(set(declared_sites) - set(rows_by_site.keys())):
        raise TaskContractError("site-summary CSV missing declared sites: " + ", ".join(missing))
    if extra := sorted(set(rows_by_site.keys()) - set(declared_sites)):
        raise TaskContractError("site-summary CSV contains undeclared sites: " + ", ".join(extra))
    return rows_by_site, raw


def _parse_energy_thermal_v5_csv(
    path: Path,
    declared_sites: list[str],
) -> tuple[dict[str, dict[str, Any]], bytes]:
    """Read and strictly validate examples/settlement-005/allocation/energy-thermal-overlay.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read energy-thermal-overlay CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(
            f"energy-thermal-overlay CSV {path} is not valid UTF-8: {exc}"
        ) from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != ENERGY_THERMAL_V5_CSV_COLUMNS:
        raise TaskContractError(
            f"energy-thermal-overlay CSV header mismatch at {path}: expected "
            f"{list(ENERGY_THERMAL_V5_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    expected_site_set = set(declared_sites) | {"PORTFOLIO_TOTAL"}
    rows_by_site: dict[str, dict[str, Any]] = {}
    for row_num, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(
                f"energy-thermal-overlay CSV row {row_num} has malformed column count"
            )
        site_id = _text(row["site_id"], f"energy-thermal row {row_num}.site_id")
        if site_id not in expected_site_set:
            raise TaskContractError(
                f"energy-thermal-overlay CSV row {row_num} undeclared site_id {site_id!r}"
            )
        if site_id in rows_by_site:
            raise TaskContractError(f"duplicate site_id in energy-thermal-overlay CSV: {site_id!r}")

        parsed: dict[str, Any] = {
            "site_id": site_id,
            "tier": _text(row["tier"], f"energy-thermal row {row_num}.tier"),
            "overlay_note": _text(row["overlay_note"], f"energy-thermal row {row_num}.overlay_note"),
        }
        for col in ENERGY_THERMAL_V5_CSV_COLUMNS[2:-1]:
            parsed[col] = _parse_optional_signed_decimal(row[col], f"{site_id}.{col}")

        # Verify Pocket Pal charging columns are always present and consistent.
        for col in (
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
        ):
            if parsed[col] is None:
                raise TaskContractError(
                    f"energy-thermal-overlay CSV row {row_num} ({site_id}) missing {col}"
                )
        if (
            parsed["pocket_pal_cap_kwh_wk_full"] - parsed["pocket_pal_cap_kwh_wk_targeted"]
            != parsed["pocket_pal_targeted_vs_full_cap_savings_kwh_wk"]
        ):
            raise TaskContractError(
                f"energy-thermal-overlay CSV ({site_id}) capacity charging savings mismatch"
            )
        if (
            parsed["pocket_pal_alloc_kwh_wk_full"] - parsed["pocket_pal_alloc_kwh_wk_targeted"]
            != parsed["pocket_pal_targeted_vs_full_alloc_savings_kwh_wk"]
        ):
            raise TaskContractError(
                f"energy-thermal-overlay CSV ({site_id}) allocated charging savings mismatch"
            )

        # Verify settlement-002 electrical balance identity when present.
        if parsed["settlement_002_elec_supply_kwh_d"] is not None:
            if (
                parsed["settlement_002_elec_supply_kwh_d"]
                - parsed["settlement_002_elec_demand_kwh_d"]
                != parsed["settlement_002_elec_net_kwh_d"]
            ):
                raise TaskContractError(
                    f"energy-thermal-overlay CSV ({site_id}) frozen electrical net mismatch"
                )
            if (
                parsed["settlement_002_elec_demand_kwh_d"]
                - parsed["pruned_retired_elec_demand_kwh_d"]
                != parsed["adjusted_14_repo_elec_demand_kwh_d"]
            ):
                raise TaskContractError(
                    f"energy-thermal-overlay CSV ({site_id}) adjusted 14-repo demand mismatch"
                )
            if (
                parsed["settlement_002_elec_supply_kwh_d"]
                - parsed["adjusted_14_repo_elec_demand_kwh_d"]
                != parsed["adjusted_14_repo_elec_net_kwh_d"]
            ):
                raise TaskContractError(
                    f"energy-thermal-overlay CSV ({site_id}) adjusted 14-repo net mismatch"
                )

        rows_by_site[site_id] = parsed

    if missing := sorted(expected_site_set - set(rows_by_site.keys())):
        raise TaskContractError(
            "energy-thermal-overlay CSV missing rows: " + ", ".join(missing)
        )

    pt = rows_by_site["PORTFOLIO_TOTAL"]
    for col in (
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
    ):
        site_sum = sum((rows_by_site[sid][col] for sid in declared_sites), ZERO)
        if site_sum != pt[col]:
            raise TaskContractError(
                f"energy-thermal-overlay CSV PORTFOLIO_TOTAL.{col} ({pt[col]}) != sum ({site_sum})"
            )

    return rows_by_site, raw


def _parse_humanoid_skill_gaps_v5_csv(
    path: Path,
    declared_sites: set[str],
    declared_skills: set[str],
) -> tuple[list[dict[str, Any]], bytes]:
    """Read and strictly validate examples/settlement-005/allocation/humanoid-skill-gaps.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read humanoid-skill-gaps CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(
            f"humanoid-skill-gaps CSV {path} is not valid UTF-8: {exc}"
        ) from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != GAPS_CSV_COLUMNS:
        raise TaskContractError(
            f"humanoid-skill-gaps CSV header mismatch at {path}: expected "
            f"{list(GAPS_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    rows: list[dict[str, Any]] = []
    seen_skills: set[str] = set()
    prev_hours: Decimal | None = None

    for idx, row in enumerate(reader, start=1):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} has malformed column count"
            )
        try:
            rank = int(row["rank"])
        except ValueError as exc:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} invalid rank {row['rank']!r}"
            ) from exc
        if rank != idx:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} expected sequential rank {idx}, got {rank}"
            )
        skill_id = _text(row["skill_id"], f"humanoid-skill-gaps row {idx + 1}.skill_id")
        if skill_id not in declared_skills:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} undeclared skill_id {skill_id!r}"
            )
        if skill_id in seen_skills:
            raise TaskContractError(f"humanoid-skill-gaps CSV duplicate skill_id {skill_id!r}")
        if skill_id not in CAPABILITY_INCREMENT_SPECS:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV skill_id {skill_id!r} has no matching CAP-INC spec"
            )
        seen_skills.add(skill_id)

        try:
            hours = parse_nonneg_decimal_str(row["crew_and_unallocated_hours_per_week"])
        except ValueError as exc:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} invalid hours: {exc}"
            ) from exc
        if prev_hours is not None and hours > prev_hours:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV rows not sorted descending: {hours} > {prev_hours}"
            )
        prev_hours = hours

        sites = [s for s in row["sites"].split(";") if s]
        task_ids = [t for t in row["task_ids"].split(";") if t]
        longevity_ids = [t for t in row["longevity_linked_task_ids"].split(";") if t]
        try:
            site_count = int(row["site_count"])
            task_count = int(row["task_count"])
            longevity_count = int(row["longevity_linked_task_count"])
        except ValueError as exc:
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} invalid count field: {exc}"
            ) from exc

        if site_count != len(sites):
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} ({skill_id}) site_count mismatch"
            )
        if not set(sites).issubset(declared_sites):
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} ({skill_id}) contains undeclared site"
            )
        if task_count != len(task_ids):
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} ({skill_id}) task_count mismatch"
            )
        if longevity_count != len(longevity_ids):
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} ({skill_id}) longevity count mismatch"
            )
        if not set(longevity_ids).issubset(set(task_ids)):
            raise TaskContractError(
                f"humanoid-skill-gaps CSV row {idx + 1} ({skill_id}) longevity tasks not subset of tasks"
            )

        rows.append(
            {
                "rank": rank,
                "skill_id": skill_id,
                "crew_and_unallocated_hours_per_week": hours,
                "site_count": site_count,
                "sites": sites,
                "task_count": task_count,
                "task_ids": task_ids,
                "longevity_linked_task_count": longevity_count,
                "longevity_linked_task_ids": longevity_ids,
            }
        )

    if seen_skills != set(ACTIVE_V5_CAP_INC_SKILLS):
        raise TaskContractError(
            "humanoid-skill-gaps CSV skill set must match the 4 active CAP-INC skills: "
            f"{sorted(ACTIVE_V5_CAP_INC_SKILLS)!r}, got {sorted(seen_skills)!r}"
        )
    return rows, raw


def _verify_v5_parity_and_monotonicity(
    by_scenario: dict[str, dict[str, dict[str, Any]]],
    site_summary_by_id: dict[str, dict[str, Any]],
    energy_by_site: dict[str, dict[str, Any]],
    humanoid_cap_by_site: dict[str, Decimal],
    declared_sites: list[str],
) -> None:
    """Enforce exact CSV parity across all 3 CSVs, contribution, and 4-scenario monotonicity."""
    base_map = by_scenario["baseline_r0"]
    same_map = by_scenario["post_cap_inc_same_fleet"]
    targ_map = by_scenario["post_cap_inc_targeted_fleet_relief"]
    full_map = by_scenario["post_cap_inc_full_fleet_relief"]

    # 1. Exact parity between baseline_r0 rows, site-summary.csv, and operations-contribution.json
    for sid in declared_sites:
        b = base_map[sid]
        ss = site_summary_by_id[sid]
        if b["tier"] != ss["tier"]:
            raise TaskContractError(f"tier mismatch for {sid!r} between counterfactual and site-summary CSVs")
        for cf_key, ss_key in (
            ("total_demand_hours", "total_demand_hours"),
            ("automated_hours", "automated_hours"),
            ("crew_hours", "crew_hours"),
            ("unallocated_hours", "unallocated_hours"),
            ("s2_or_lower_crew_and_unallocated_hours", "s2_or_lower_crew_and_unallocated_hours"),
            ("s3_crew_hours", "s3_crew_hours"),
            ("automation_fraction", "automation_fraction"),
            ("humanoid_allocated_hours", "humanoid_hours"),
            ("fabrication_bay_allocated_hours", "fabrication_bay_hours"),
        ):
            if b[cf_key] != ss[ss_key]:
                raise TaskContractError(
                    f"baseline_r0.{cf_key} ({b[cf_key]}) != site-summary.{ss_key} ({ss[ss_key]}) "
                    f"for site {sid!r}"
                )
        if b["humanoid_capacity_hours"] != humanoid_cap_by_site[sid]:
            raise TaskContractError(
                f"baseline_r0.humanoid_capacity_hours ({b['humanoid_capacity_hours']}) != "
                f"operations-contribution humanoid capability ({humanoid_cap_by_site[sid]}) "
                f"for site {sid!r}"
            )

    # 2. Exact parity between counterfactual-cap-inc.csv and energy-thermal-overlay.csv charging
    for key in [*declared_sites, "PORTFOLIO_TOTAL"]:
        et = energy_by_site[key]
        for sc_name, cap_col, alloc_col in (
            ("baseline_r0", "pocket_pal_cap_kwh_wk_baseline", "pocket_pal_alloc_kwh_wk_baseline"),
            (
                "post_cap_inc_same_fleet",
                "pocket_pal_cap_kwh_wk_same_fleet",
                "pocket_pal_alloc_kwh_wk_same_fleet",
            ),
            (
                "post_cap_inc_targeted_fleet_relief",
                "pocket_pal_cap_kwh_wk_targeted",
                "pocket_pal_alloc_kwh_wk_targeted",
            ),
            (
                "post_cap_inc_full_fleet_relief",
                "pocket_pal_cap_kwh_wk_full",
                "pocket_pal_alloc_kwh_wk_full",
            ),
        ):
            cf_row = by_scenario[sc_name][key]
            if cf_row["pocket_pal_capacity_charging_kwh_per_week"] != et[cap_col]:
                raise TaskContractError(
                    f"energy-thermal-overlay {key}.{cap_col} ({et[cap_col]}) != "
                    f"counterfactual {sc_name} capacity charging ({cf_row['pocket_pal_capacity_charging_kwh_per_week']})"
                )
            if cf_row["pocket_pal_allocated_charging_kwh_per_week"] != et[alloc_col]:
                raise TaskContractError(
                    f"energy-thermal-overlay {key}.{alloc_col} ({et[alloc_col]}) != "
                    f"counterfactual {sc_name} allocated charging ({cf_row['pocket_pal_allocated_charging_kwh_per_week']})"
                )

    # 3. 4-scenario monotonicity and exact invariants
    for key in [*declared_sites, "PORTFOLIO_TOTAL"]:
        b = base_map[key]
        s = same_map[key]
        t = targ_map[key]
        f = full_map[key]
        if not (
            b["total_demand_hours"]
            == s["total_demand_hours"]
            == t["total_demand_hours"]
            == f["total_demand_hours"]
        ):
            raise TaskContractError(f"total_demand_hours drifted across scenarios for {key!r}")
        if not (b["s3_crew_hours"] == s["s3_crew_hours"] == t["s3_crew_hours"] == f["s3_crew_hours"]):
            raise TaskContractError(f"s3_crew_hours drifted across scenarios for {key!r}")
        if not (
            b["automated_hours"]
            <= s["automated_hours"]
            <= t["automated_hours"]
            <= f["automated_hours"]
        ):
            raise TaskContractError(f"automated_hours not monotonic for {key!r}")
        if not (b["crew_hours"] >= s["crew_hours"] >= t["crew_hours"] >= f["crew_hours"]):
            raise TaskContractError(f"crew_hours not monotonically non-increasing for {key!r}")
        if not (
            b["automation_fraction"]
            <= s["automation_fraction"]
            <= t["automation_fraction"]
            <= f["automation_fraction"]
        ):
            raise TaskContractError(f"automation_fraction not monotonic for {key!r}")
        for row in (b, s, t, f):
            if row["crew_hours_freed_vs_baseline"] != b["crew_hours"] - row["crew_hours"]:
                raise TaskContractError(
                    f"{row['scenario_name']} crew_hours_freed_vs_baseline mismatch for {key!r}"
                )
            if (
                row["humanoid_added_capacity_hours_vs_baseline"]
                != row["humanoid_capacity_hours"] - b["humanoid_capacity_hours"]
            ):
                raise TaskContractError(
                    f"{row['scenario_name']} humanoid_added_capacity_hours_vs_baseline mismatch for {key!r}"
                )
        if not (
            b["humanoid_capacity_hours"]
            == s["humanoid_capacity_hours"]
            <= t["humanoid_capacity_hours"]
            <= f["humanoid_capacity_hours"]
        ):
            raise TaskContractError(f"humanoid_capacity_hours not monotonic for {key!r}")
        if not (
            b["unique_longevity_demand_hours"]
            == s["unique_longevity_demand_hours"]
            == t["unique_longevity_demand_hours"]
            == f["unique_longevity_demand_hours"]
        ):
            raise TaskContractError(f"unique_longevity_demand_hours drifted for {key!r}")
        # Note: on orbital-station under same_fleet, deterministic priority sorting can
        # allocate non-longevity unlocked tasks ahead of a longevity task while still
        # conserving total crew hours freed, then recover under targeted/full relief.
        if key == "PORTFOLIO_TOTAL":
            if not (
                b["unique_longevity_automated_hours"]
                <= s["unique_longevity_automated_hours"]
                <= t["unique_longevity_automated_hours"]
                <= f["unique_longevity_automated_hours"]
            ):
                raise TaskContractError("portfolio unique_longevity_automated_hours not monotonic")


def _scenario_site_snapshot_v5(
    row: dict[str, Any],
    *,
    baseline_row: dict[str, Any],
    prior_freed: Decimal | None = None,
) -> dict[str, Any]:
    """Serialize one settlement-005 scenario slice for a site row."""
    auto_pct = row["automation_fraction"] * HUNDRED
    base_pct = baseline_row["automation_fraction"] * HUNDRED
    out: dict[str, Any] = {
        "automated_hours": fmt_decimal(row["automated_hours"]),
        "automation_fraction": fmt_decimal(row["automation_fraction"]),
        "automation_percent": fmt_decimal(auto_pct),
        "crew_hours": fmt_decimal(row["crew_hours"]),
        "crew_hours_freed_vs_baseline": fmt_decimal(row["crew_hours_freed_vs_baseline"]),
        "fabrication_bay_allocated_hours": fmt_decimal(row["fabrication_bay_allocated_hours"]),
        "humanoid_added_capacity_hours_vs_baseline": fmt_decimal(
            row["humanoid_added_capacity_hours_vs_baseline"]
        ),
        "humanoid_allocated_hours": fmt_decimal(row["humanoid_allocated_hours"]),
        "humanoid_capacity_hours": fmt_decimal(row["humanoid_capacity_hours"]),
        "humanoid_remaining_hours": fmt_decimal(row["humanoid_remaining_hours"]),
        "humanoid_saturated": bool(row["humanoid_saturated"]),
        "pocket_pal_allocated_charging_kwh_per_week": fmt_decimal(
            row["pocket_pal_allocated_charging_kwh_per_week"]
        ),
        "pocket_pal_capacity_charging_kwh_per_week": fmt_decimal(
            row["pocket_pal_capacity_charging_kwh_per_week"]
        ),
        "residual_s2_and_below_crew_hours": fmt_decimal(
            row["s2_or_lower_crew_and_unallocated_hours"]
        ),
        "unallocated_hours": fmt_decimal(row["unallocated_hours"]),
        "unique_longevity_automated_hours": fmt_decimal(row["unique_longevity_automated_hours"]),
        "unique_longevity_automation_fraction": fmt_decimal(
            row["unique_longevity_automation_fraction"]
        ),
        "unique_longevity_crew_hours": fmt_decimal(row["unique_longevity_crew_hours"]),
        "unique_longevity_demand_hours": fmt_decimal(row["unique_longevity_demand_hours"]),
    }
    if row["scenario_name"] != "baseline_r0":
        out["automation_lift_percentage_points_vs_baseline"] = fmt_decimal(auto_pct - base_pct)
    if prior_freed is not None:
        out["incremental_crew_hours_freed_vs_prior_stage"] = fmt_decimal(
            row["crew_hours_freed_vs_baseline"] - prior_freed
        )
    return out


def _site_impact_note_v5(
    site_id: str,
    *,
    same_sat: bool,
    same_overflow: Decimal,
    targ_added: Decimal,
    targ_spare: Decimal,
    full_displaced_fab: Decimal,
    s3_floor: Decimal,
    freed_targ: Decimal,
) -> str:
    """Return a concise factual summary note for one settlement-005 site."""
    if site_id == "satellite-platform":
        return (
            "Already 100% automated at baseline_r0 (4/4 h/wk on tethered humanoid, "
            "3 h/wk remaining); excluded from CAP-INC hardware kits and fleet relief."
        )
    if site_id == "orbital-station":
        return (
            f"Saturates under post_cap_inc_same_fleet (21/21 h/wk, {fmt_decimal(same_overflow)} "
            f"h/wk <= S2 overflow); targeted relief adds +1 anchored microgravity unit (+21 h/wk "
            f"to 42 h/wk), closing settlement-004's 10.3125 h/wk overflow completely at "
            f"36.5/42 h/wk ({fmt_decimal(targ_spare)} h/wk spare, 0 overflow, exact "
            f"{fmt_decimal(s3_floor)} h/wk S3 floor — NO 3rd orbital unit needed)."
        )
    if same_sat:
        return (
            f"Saturates under post_cap_inc_same_fleet ({fmt_decimal(same_overflow)} h/wk <= S2 "
            f"overflow); targeted relief adds +{fmt_decimal(targ_added)} h/wk (+1 Pocket Pal unit), "
            f"clearing saturation to 0 overflow and exact {fmt_decimal(s3_floor)} h/wk S3 floor "
            f"(+{fmt_decimal(freed_targ)} h/wk crew freed, {fmt_decimal(targ_spare)} h/wk humanoid spare)."
        )
    return (
        f"Remains unsaturated under post_cap_inc_same_fleet and reaches its exact "
        f"{fmt_decimal(s3_floor)} h/wk S3 floor immediately (+{fmt_decimal(freed_targ)} h/wk crew freed, "
        f"{fmt_decimal(targ_spare)} h/wk spare); targeted relief adds 0 units whereas full 8-site relief "
        f"would add zero crew benefit while displacing {fmt_decimal(full_displaced_fab)} h/wk from "
        f"fabrication_bay to humanoid."
    )


def validate_targeted_fleet_relief_and_orbital_closure(document: dict[str, Any]) -> list[str]:
    """Validate a humanoid-targeted-fleet-relief-and-orbital-closure/1 document."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document must be a JSON object"]

    if document.get("schema") != TARGETED_FLEET_RELIEF_SCHEMA:
        errors.append(
            f"schema must be {TARGETED_FLEET_RELIEF_SCHEMA!r}, got {document.get('schema')!r}"
        )
    if document.get("scenario_id") != EXPECTED_SCENARIO_V5_ID:
        errors.append(
            f"scenario_id must be {EXPECTED_SCENARIO_V5_ID!r}, got {document.get('scenario_id')!r}"
        )
    if document.get("repo") != REPO_NAME:
        errors.append(f"repo must be {REPO_NAME!r}, got {document.get('repo')!r}")
    if document.get("zone_id") != ZONE_ID:
        errors.append(f"zone_id must be {ZONE_ID!r}, got {document.get('zone_id')!r}")
    if document.get("platform_stage") != "digital_concept":
        errors.append(
            f"platform_stage must be 'digital_concept', got {document.get('platform_stage')!r}"
        )

    # 1. Boundaries & R0 governance checks
    boundaries = document.get("boundaries")
    if not isinstance(boundaries, dict):
        errors.append("boundaries must be an object")
    else:
        if boundaries.get("readiness") != HUMANOID_READINESS:
            errors.append(f"boundaries.readiness must be '{HUMANOID_READINESS}'")
        if boundaries.get("bg_gates_status") != "UNRESOLVED":
            errors.append("boundaries.bg_gates_status must be 'UNRESOLVED'")
        if boundaries.get("unresolved_gate_ids") != list(CANONICAL_GATE_IDS):
            errors.append("boundaries.unresolved_gate_ids must list BG-001..BG-015")
        if boundaries.get("sustainability") != "not_assessed":
            errors.append("boundaries.sustainability must be 'not_assessed'")
        if boundaries.get("checked_poses") != 0:
            errors.append("boundaries.checked_poses must be 0")
        for flag in REQUIRED_TRUE_GOVERNANCE_FLAGS:
            if boundaries.get(flag) is not True:
                errors.append(f"boundaries.{flag} must be true")
        for flag in (
            *REQUIRED_FALSE_GOVERNANCE_FLAGS,
            "sterile_fluid_path_verified",
            "physical_flight_ready",
            "habitability_assessed",
            "hardware_readiness_claimed",
            "part_mass_kg_imputed",
            "consumable_mass_kg_imputed",
        ):
            if boundaries.get(flag) is not False:
                errors.append(f"boundaries.{flag} must be false")

    # 2. Portfolio 4-scenario conservation, monotonicity & targeted vs full relief checks
    comp = document.get("portfolio_relief_comparison")
    if not isinstance(comp, dict):
        errors.append("portfolio_relief_comparison must be an object")
        return errors

    scenarios = comp.get("portfolio_scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != 4:
        errors.append("portfolio_relief_comparison.portfolio_scenarios must contain exactly 4 entries")
        return errors

    names = tuple(sc.get("scenario_name") for sc in scenarios if isinstance(sc, dict))
    if names != COUNTERFACTUAL_V5_SCENARIO_ORDER:
        errors.append(
            f"portfolio_scenarios order must be {list(COUNTERFACTUAL_V5_SCENARIO_ORDER)!r}, got {list(names)!r}"
        )
        return errors

    parsed_sc: list[dict[str, Decimal]] = []
    for sc in scenarios:
        sname = sc["scenario_name"]
        gov = sc.get("governance")
        if not isinstance(gov, dict):
            errors.append(f"{sname}.governance must be an object")
        else:
            if gov.get("readiness") != HUMANOID_READINESS:
                errors.append(f"{sname}.governance.readiness must be '{HUMANOID_READINESS}'")
            if gov.get("bg_gates_status") != "UNRESOLVED":
                errors.append(f"{sname}.governance.bg_gates_status must be 'UNRESOLVED'")
            for flag in REQUIRED_TRUE_GOVERNANCE_FLAGS:
                if gov.get(flag) is not True:
                    errors.append(f"{sname}.governance.{flag} must be true")
            for flag in REQUIRED_FALSE_GOVERNANCE_FLAGS:
                if gov.get(flag) is not False:
                    errors.append(f"{sname}.governance.{flag} must be false")

        try:
            demand = parse_nonneg_decimal_str(sc["total_demand_hours"])
            auto = parse_nonneg_decimal_str(sc["automated_hours"])
            crew = parse_nonneg_decimal_str(sc["crew_hours"])
            unalloc = parse_nonneg_decimal_str(sc["unallocated_hours"])
            af = parse_nonneg_decimal_str(sc["automation_fraction"])
            hum_cap = parse_nonneg_decimal_str(sc["humanoid_capacity_hours"])
            hum_added = parse_nonneg_decimal_str(sc["humanoid_added_capacity_hours_vs_baseline"])
            hum_alloc = parse_nonneg_decimal_str(sc["humanoid_allocated_hours"])
            hum_rem = parse_nonneg_decimal_str(sc["humanoid_remaining_hours"])
            fab_alloc = parse_nonneg_decimal_str(sc["fabrication_bay_allocated_hours"])
            cap_kwh = parse_nonneg_decimal_str(sc["pocket_pal_capacity_charging_kwh_per_week"])
            alloc_kwh = parse_nonneg_decimal_str(sc["pocket_pal_allocated_charging_kwh_per_week"])
            freed = parse_nonneg_decimal_str(sc["crew_hours_freed_vs_baseline"])
            s3_floor = parse_nonneg_decimal_str(sc["s3_crew_floor_hours"])
            res_s2 = parse_nonneg_decimal_str(sc["residual_s2_and_below_crew_hours"])
            long_auto = parse_nonneg_decimal_str(sc["unique_longevity_automated_hours"])
            long_crew = parse_nonneg_decimal_str(sc["unique_longevity_crew_hours"])
            long_dem = parse_nonneg_decimal_str(sc["unique_longevity_demand_hours"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{sname} invalid decimal field: {exc}")
            return errors

        if auto + crew + unalloc != demand:
            errors.append(f"{sname}: automated + crew + unallocated != total_demand_hours")
        if hum_alloc + hum_rem != hum_cap:
            errors.append(f"{sname}: humanoid_allocated + humanoid_remaining != humanoid_capacity")
        if cap_kwh != hum_cap * POCKET_PAL_KWH_PER_ROBOT_HOUR:
            errors.append(f"{sname}: pocket_pal_capacity_charging != 2 * humanoid_capacity")
        if alloc_kwh != hum_alloc * POCKET_PAL_KWH_PER_ROBOT_HOUR:
            errors.append(f"{sname}: pocket_pal_allocated_charging != 2 * humanoid_allocated")
        if s3_floor + res_s2 != crew + unalloc:
            errors.append(f"{sname}: s3_crew_floor_hours + residual_s2 != crew + unallocated")
        if long_auto + long_crew != long_dem:
            errors.append(f"{sname}: longevity automated + crew != demand")
        parsed_sc.append(
            {
                "demand": demand,
                "auto": auto,
                "crew": crew,
                "af": af,
                "hum_cap": hum_cap,
                "hum_added": hum_added,
                "hum_alloc": hum_alloc,
                "fab_alloc": fab_alloc,
                "cap_kwh": cap_kwh,
                "alloc_kwh": alloc_kwh,
                "freed": freed,
                "s3_floor": s3_floor,
                "res_s2": res_s2,
                "long_auto": long_auto,
                "long_crew": long_crew,
            }
        )

    b_sc, s_sc, t_sc, f_sc = parsed_sc
    if not (b_sc["demand"] == s_sc["demand"] == t_sc["demand"] == f_sc["demand"]):
        errors.append("portfolio total_demand_hours must be invariant across all 4 scenarios")
    if not (b_sc["auto"] <= s_sc["auto"] <= t_sc["auto"] <= f_sc["auto"]):
        errors.append("portfolio automated_hours must be monotonically non-decreasing")
    if not (b_sc["crew"] >= s_sc["crew"] >= t_sc["crew"] >= f_sc["crew"]):
        errors.append("portfolio crew_hours must be monotonically non-increasing")
    if not (b_sc["af"] <= s_sc["af"] <= t_sc["af"] <= f_sc["af"]):
        errors.append("portfolio automation_fraction must be monotonically non-decreasing")
    if not (ZERO == b_sc["freed"] <= s_sc["freed"] <= t_sc["freed"] == f_sc["freed"]):
        errors.append("targeted and full relief must free identical crew hours")
    if t_sc["res_s2"] != ZERO or t_sc["crew"] != t_sc["s3_floor"]:
        errors.append("targeted_fleet_relief must reach exact S3 floor with 0 residual <= S2 overflow")
    if scenarios[2].get("saturated_site_count") != 0:
        errors.append("targeted_fleet_relief must have 0 saturated sites")

    # 2b. Verify duty_cycle_extension_bound conservation & governance
    dc = comp.get("duty_cycle_extension_bound")
    if not isinstance(dc, dict):
        errors.append("portfolio_relief_comparison.duty_cycle_extension_bound must be an object")
    else:
        dc_gov = dc.get("governance")
        if not isinstance(dc_gov, dict) or dc_gov.get("readiness") != HUMANOID_READINESS:
            errors.append("duty_cycle_extension_bound.governance must preserve readiness=R0")
        else:
            for flag in REQUIRED_TRUE_GOVERNANCE_FLAGS:
                if dc_gov.get(flag) is not True:
                    errors.append(f"duty_cycle_extension_bound.governance.{flag} must be true")
            for flag in REQUIRED_FALSE_GOVERNANCE_FLAGS:
                if dc_gov.get(flag) is not False:
                    errors.append(f"duty_cycle_extension_bound.governance.{flag} must be false")
        try:
            dc_added = parse_nonneg_decimal_str(dc["added_humanoid_hours_per_week"])
            dc_kwh = parse_nonneg_decimal_str(dc["added_capacity_charging_kwh_per_week"])
            dc_cap = parse_nonneg_decimal_str(dc["total_humanoid_capacity_hours"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"duty_cycle_extension_bound invalid decimal: {exc}")
        else:
            if dc_added != s_sc["res_s2"]:
                errors.append(
                    f"duty_cycle_extension_bound added_hours ({dc_added}) != same_fleet overflow ({s_sc['res_s2']})"
                )
            if dc_kwh != dc_added * POCKET_PAL_KWH_PER_ROBOT_HOUR:
                errors.append("duty_cycle_extension_bound charging != 2 * added_hours")
            if dc_cap != b_sc["hum_cap"] + dc_added:
                errors.append("duty_cycle_extension_bound total_humanoid_capacity_hours mismatch")

    # 3. Per-site conservation against portfolio_scenarios
    site_impacts = document.get("site_impacts")
    if not isinstance(site_impacts, list) or len(site_impacts) != 9:
        errors.append("site_impacts must contain exactly 9 sites")
    else:
        for sc_idx, sc_name in enumerate(COUNTERFACTUAL_V5_SCENARIO_ORDER):
            site_auto_sum = ZERO
            site_crew_sum = ZERO
            site_hum_cap_sum = ZERO
            site_hum_alloc_sum = ZERO
            site_fab_sum = ZERO
            site_freed_sum = ZERO
            sat_sites: list[str] = []
            for entry in site_impacts:
                snap = entry.get(sc_name)
                if not isinstance(snap, dict):
                    errors.append(f"site {entry.get('site_id')!r} missing {sc_name}")
                    continue
                site_auto_sum += Decimal(snap["automated_hours"])
                site_crew_sum += Decimal(snap["crew_hours"])
                site_hum_cap_sum += Decimal(snap["humanoid_capacity_hours"])
                site_hum_alloc_sum += Decimal(snap["humanoid_allocated_hours"])
                site_fab_sum += Decimal(snap["fabrication_bay_allocated_hours"])
                site_freed_sum += Decimal(snap["crew_hours_freed_vs_baseline"])
                if snap.get("humanoid_saturated") is True:
                    sat_sites.append(entry["site_id"])
            sc_num = parsed_sc[sc_idx]
            if site_auto_sum != sc_num["auto"]:
                errors.append(f"{sc_name}: sum(site automated_hours) != portfolio automated_hours")
            if site_crew_sum != sc_num["crew"]:
                errors.append(f"{sc_name}: sum(site crew_hours) != portfolio crew_hours")
            if site_hum_cap_sum != sc_num["hum_cap"]:
                errors.append(f"{sc_name}: sum(site humanoid_capacity) != portfolio capacity")
            if site_hum_alloc_sum != sc_num["hum_alloc"]:
                errors.append(f"{sc_name}: sum(site humanoid_allocated) != portfolio allocated")
            if site_fab_sum != sc_num["fab_alloc"]:
                errors.append(f"{sc_name}: sum(site fab_bay_allocated) != portfolio fab_bay")
            if site_freed_sum != sc_num["freed"]:
                errors.append(f"{sc_name}: sum(site crew_hours_freed) != portfolio crew_hours_freed")
            if scenarios[sc_idx].get("saturated_site_ids") != sat_sites:
                errors.append(f"{sc_name}: saturated_site_ids mismatch vs site_impacts")
            if scenarios[sc_idx].get("saturated_site_count") != len(sat_sites):
                errors.append(f"{sc_name}: saturated_site_count mismatch")

    # 4. Orbital-station closure verification
    orb = document.get("orbital_station_closure_analysis")
    if not isinstance(orb, dict):
        errors.append("orbital_station_closure_analysis must be an object")
    else:
        s5_orb = orb.get("settlement_005_14_repo", {}).get("targeted_fleet_relief_two_anchored_units")
        if not isinstance(s5_orb, dict):
            errors.append("orbital_station_closure_analysis missing targeted_fleet_relief_two_anchored_units")
        else:
            if s5_orb.get("third_orbital_unit_needed") is not False:
                errors.append("orbital_station third_orbital_unit_needed must be false")
            if s5_orb.get("humanoid_saturated") is not False:
                errors.append("orbital_station two-unit humanoid_saturated must be false")
            if s5_orb.get("residual_s2_overflow_hours") != "0":
                errors.append("orbital_station two-unit residual_s2_overflow_hours must be '0'")
            if s5_orb.get("humanoid_remaining_spare_hours") != "5.5":
                errors.append("orbital_station two-unit humanoid_remaining_spare_hours must be '5.5'")

    # 5. Cross-class displacement & least-displacement verification
    disp = document.get("cross_class_displacement_and_least_displacement_check")
    if not isinstance(disp, dict):
        errors.append("cross_class_displacement_and_least_displacement_check must be an object")
    else:
        st = disp.get("same_fleet_to_targeted_relief", {})
        tf = disp.get("targeted_relief_to_full_relief", {})
        if st.get("fabrication_bay_to_humanoid_hours") != fmt_decimal(
            s_sc["fab_alloc"] - t_sc["fab_alloc"]
        ):
            errors.append("same_fleet_to_targeted_relief fab->humanoid displacement mismatch")
        if tf.get("fabrication_bay_to_humanoid_hours") != fmt_decimal(
            t_sc["fab_alloc"] - f_sc["fab_alloc"]
        ):
            errors.append("targeted_relief_to_full_relief fab->humanoid displacement mismatch")
        if tf.get("wasted_charging_kwh_per_week") != fmt_decimal(
            f_sc["alloc_kwh"] - t_sc["alloc_kwh"]
        ):
            errors.append("targeted_relief_to_full_relief wasted charging mismatch")
        rb = disp.get("least_displacement_sensitivity_retain_baseline_non_humanoid", {})
        if rb.get("identical_portfolio_crew_hours_freed_all_scenarios") is not True:
            errors.append("retain_baseline_non_humanoid must confirm identical portfolio crew hours freed")
        if rb.get("identical_per_site_crew_hours_all_scenarios") is not True:
            errors.append("retain_baseline_non_humanoid must confirm identical per-site crew hours")

    # 6. 4-increment CAP-INC payback & OCE fab handoff checks
    payback = document.get("active_4_increment_cap_inc_and_payback")
    if not isinstance(payback, dict):
        errors.append("active_4_increment_cap_inc_and_payback must be an object")
    else:
        try:
            build_7 = parse_nonneg_decimal_str(
                payback["one_time_oce_fab_build_hours_active_4_inc_7_roadmap_sites"]
            )
            build_8 = parse_nonneg_decimal_str(
                payback["extended_8_site_fab_build_hours_with_deep_space_kit"]
            )
            freed_s = parse_nonneg_decimal_str(
                payback["portfolio_crew_hours_freed_per_week_same_fleet"]
            )
            freed_t = parse_nonneg_decimal_str(
                payback["portfolio_crew_hours_freed_per_week_targeted_fleet_relief"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"payback invalid decimal field: {exc}")
        else:
            if freed_s != s_sc["freed"]:
                errors.append("payback freed_same_fleet != portfolio same_fleet freed")
            if freed_t != t_sc["freed"]:
                errors.append("payback freed_targeted != portfolio targeted freed")
            if freed_s > ZERO and payback.get("simulated_payback_weeks_equivalent_same_fleet") != fmt_decimal(build_7 / freed_s):
                errors.append("payback same_fleet ratio mismatch")
            if freed_t > ZERO and payback.get("simulated_payback_weeks_equivalent_targeted_fleet_relief") != fmt_decimal(build_7 / freed_t):
                errors.append("payback targeted_fleet_relief ratio mismatch")
            if freed_t > ZERO and payback.get("simulated_payback_weeks_equivalent_full_fleet_relief") != fmt_decimal(build_7 / freed_t):
                errors.append("payback full_fleet_relief ratio mismatch")
            if freed_t > ZERO and payback.get("simulated_payback_weeks_equivalent_extended_8_site_targeted") != fmt_decimal(build_8 / freed_t):
                errors.append("payback extended_8_site_targeted ratio mismatch")

        handoff = payback.get("oce_fab_handoff")
        if not isinstance(handoff, dict):
            errors.append("oce_fab_handoff must be an object")
        else:
            for flag in (
                "fabrication_release",
                "eligible_for_fabrication",
                "manufacturing_release",
                "physical_operation_authorized",
                "sterile_fluid_path",
            ):
                if handoff.get(flag) is not False:
                    errors.append(f"oce_fab_handoff.{flag} must be false")
            if handoff.get("part_mass_kg") is not None:
                errors.append("oce_fab_handoff.part_mass_kg must be null")
            if handoff.get("consumable_mass_kg") is not None:
                errors.append("oce_fab_handoff.consumable_mass_kg must be null")

        caveats = payback.get("caveats")
        if not isinstance(caveats, list) or len(caveats) < 4:
            errors.append("active_4_increment_cap_inc_and_payback.caveats must list explicit caveats")

    # 7. Dual settlement-002 robot surplus clearance verification
    dual = document.get("dual_settlement_002_robot_surplus_clearance")
    if not isinstance(dual, dict):
        errors.append("dual_settlement_002_robot_surplus_clearance must be an object")
    else:
        if dual.get("adjusted_14_repo_within_count") != 7:
            errors.append("dual_settlement_002 adjusted_14_repo_within_count must be 7")
        if dual.get("adjusted_14_repo_exceeds_count") != 0:
            errors.append("dual_settlement_002 adjusted_14_repo_exceeds_count must be 0")
        if dual.get("all_7_baseline_sites_clear_adjusted_surplus") is not True:
            errors.append("dual_settlement_002 all_7_baseline_sites_clear_adjusted_surplus must be true")

    return errors


def build_targeted_fleet_relief_and_orbital_closure(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    counterfactual_csv_path: Path | None = None,
    energy_thermal_csv_path: Path | None = None,
    site_summary_csv_path: Path | None = None,
    skill_gaps_csv_path: Path | None = None,
    scenario_path: Path | None = None,
    contribution_path: Path | None = None,
    settlement_004_impact_path: Path | None = None,
    fleet_relief_path: Path | None = None,
    capability_roadmap_path: Path | None = None,
    spares_requests_path: Path | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate canonical humanoid-targeted-fleet-relief-and-orbital-closure/1 JSON."""
    root = Path(repo_root).resolve()
    cf_path = (
        Path(counterfactual_csv_path)
        if counterfactual_csv_path is not None
        else root / DEFAULT_COUNTERFACTUAL_V5_CSV_RELPATH
    )
    et_path = (
        Path(energy_thermal_csv_path)
        if energy_thermal_csv_path is not None
        else root / DEFAULT_ENERGY_THERMAL_V5_CSV_RELPATH
    )
    summary_path = (
        Path(site_summary_csv_path)
        if site_summary_csv_path is not None
        else root / DEFAULT_SITE_SUMMARY_V5_CSV_RELPATH
    )
    gaps_path = (
        Path(skill_gaps_csv_path)
        if skill_gaps_csv_path is not None
        else root / DEFAULT_HUMANOID_SKILL_GAPS_V5_CSV_RELPATH
    )
    scen_path = (
        Path(scenario_path)
        if scenario_path is not None
        else root / DEFAULT_SCENARIO_V5_RELPATH
    )
    contrib_path = (
        Path(contribution_path)
        if contribution_path is not None
        else root / DEFAULT_OPERATIONS_CONTRIBUTION_V5_RELPATH
    )
    s4_impact_path = (
        Path(settlement_004_impact_path)
        if settlement_004_impact_path is not None
        else root / DEFAULT_CAP_INC_IMPACT_RELPATH
    )
    relief_path = (
        Path(fleet_relief_path)
        if fleet_relief_path is not None
        else root / DEFAULT_FLEET_RELIEF_RELPATH
    )
    roadmap_path = (
        Path(capability_roadmap_path)
        if capability_roadmap_path is not None
        else root / DEFAULT_CAPABILITY_ROADMAP_RELPATH
    )
    spares_path = (
        Path(spares_requests_path)
        if spares_requests_path is not None
        else root / DEFAULT_SPARES_LEDGER_RELPATH
    )
    prof_path = (
        Path(profile_path)
        if profile_path is not None
        else root / DEFAULT_PROFILE_RELPATH
    )

    # 1. Load & validate settlement-005 scenario, contribution, and Pocket Pal profile
    try:
        scenario, scenario_sha = load_scenario(scen_path)
        scenario_bytes = len(scen_path.read_bytes())
    except (OSError, ContractError) as exc:
        raise TaskContractError(f"invalid settlement-005 scenario {scen_path}: {exc}") from exc
    if (
        scenario.get("schema") != SCENARIO_V5_SCHEMA
        or scenario.get("scenario_id") != EXPECTED_SCENARIO_V5_ID
    ):
        raise TaskContractError(
            f"expected {SCENARIO_V5_SCHEMA} / {EXPECTED_SCENARIO_V5_ID} at {scen_path}"
        )

    declared_sites = [site["site_id"] for site in scenario["sites"]]
    declared_site_set = set(declared_sites)
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}

    profile, _ = _load_json_object(prof_path, "Pocket Pal robot profile")
    _validate_pocket_pal_profile(profile)

    contrib, contrib_sha = _load_json_object(
        contrib_path, "settlement-005 operations contribution"
    )
    contrib_bytes = len(contrib_path.read_bytes())
    contrib_errors = validate_contribution(
        contrib, scenario, scenario_sha, repo_root=root, raise_on_error=False
    )
    if contrib_errors:
        raise TaskContractError(
            "invalid settlement-005 operations contribution: " + "; ".join(contrib_errors)
        )

    humanoid_cap_by_site: dict[str, Decimal] = {}
    for cap in _list(contrib.get("capabilities"), "contribution.capabilities"):
        cap_obj = _object(cap, "capability")
        if cap_obj.get("performer_class") == "humanoid":
            for sid in _list(cap_obj.get("site_ids"), "capability.site_ids"):
                humanoid_cap_by_site[str(sid)] = humanoid_cap_by_site.get(str(sid), ZERO) + Decimal(
                    str(cap_obj["hours_per_week"])
                )

    # 2. Load & validate frozen cross-references (settlement-004 impact, fleet relief,
    #    settlement-003 capability roadmap, settlement-002 spares ledger).
    s4_impact, s4_impact_sha = _load_json_object(
        s4_impact_path, "settlement-004 CAP-INC simulation impact"
    )
    s4_impact_bytes = len(s4_impact_path.read_bytes())
    s4_impact_errors = validate_cap_inc_simulation_impact(s4_impact)
    if s4_impact_errors:
        raise TaskContractError(
            "invalid settlement-004 CAP-INC simulation impact: " + "; ".join(s4_impact_errors)
        )

    fleet_relief, relief_sha = _load_json_object(
        relief_path, "settlement-004 fleet-relief analysis"
    )
    relief_bytes = len(relief_path.read_bytes())
    relief_errors = validate_fleet_relief_analysis(fleet_relief)
    if relief_errors:
        raise TaskContractError(
            "invalid settlement-004 fleet-relief analysis: " + "; ".join(relief_errors)
        )

    roadmap, roadmap_sha = _load_json_object(roadmap_path, "settlement-003 capability roadmap")
    roadmap_bytes = len(roadmap_path.read_bytes())
    roadmap_errors = validate_capability_roadmap(roadmap)
    if roadmap_errors:
        raise TaskContractError(
            "invalid settlement-003 capability roadmap: " + "; ".join(roadmap_errors)
        )

    spares_ledger, spares_sha = _load_json_object(spares_path, "settlement-002 spares ledger")
    spares_bytes = len(spares_path.read_bytes())

    # 3. Parse & cross-validate all 4 frozen Phase 3 settlement-005 CSVs
    by_scenario, cf_raw = _parse_counterfactual_v5_csv(cf_path, declared_sites)
    energy_by_site, et_raw = _parse_energy_thermal_v5_csv(et_path, declared_sites)
    site_summary_by_id, summary_raw = _parse_site_summary_v5_csv(summary_path, declared_sites)
    gap_rows, gaps_raw = _parse_humanoid_skill_gaps_v5_csv(
        gaps_path, declared_site_set, declared_skills
    )

    _verify_v5_parity_and_monotonicity(
        by_scenario, site_summary_by_id, energy_by_site, humanoid_cap_by_site, declared_sites
    )

    cf_sha = sha256_bytes(cf_raw)
    et_sha = sha256_bytes(et_raw)
    summary_sha = sha256_bytes(summary_raw)
    gaps_sha = sha256_bytes(gaps_raw)

    base_pt = by_scenario["baseline_r0"]["PORTFOLIO_TOTAL"]
    same_pt = by_scenario["post_cap_inc_same_fleet"]["PORTFOLIO_TOTAL"]
    targ_pt = by_scenario["post_cap_inc_targeted_fleet_relief"]["PORTFOLIO_TOTAL"]
    full_pt = by_scenario["post_cap_inc_full_fleet_relief"]["PORTFOLIO_TOTAL"]

    # 4. Reconcile active 4-skill gaps, multi-skill overlap, unique <= S2 ceiling & S3 floor
    non_disjoint_gap_sum = sum(
        (r["crew_and_unallocated_hours_per_week"] for r in gap_rows), ZERO
    )
    overlap_total = sum(
        (entry["overlap_hours_per_week"] for entry in SETTLEMENT_005_OVERLAPPING_MULTI_SKILL_TASKS),
        ZERO,
    )
    unique_s2_ceiling = non_disjoint_gap_sum - overlap_total
    if unique_s2_ceiling != PORTFOLIO_V5_UNIQUE_S2_CEILING_HOURS_PER_WEEK:
        raise TaskContractError(
            f"reconciled settlement-005 unique <= S2 ceiling ({unique_s2_ceiling}) != "
            f"expected {PORTFOLIO_V5_UNIQUE_S2_CEILING_HOURS_PER_WEEK}"
        )
    if base_pt["s2_or_lower_crew_and_unallocated_hours"] != unique_s2_ceiling:
        raise TaskContractError(
            "baseline_r0 PORTFOLIO_TOTAL s2_or_lower_crew_and_unallocated_hours != unique <= S2 ceiling"
        )
    portfolio_s3_floor = base_pt["s3_crew_hours"]
    if portfolio_s3_floor != PORTFOLIO_V5_S3_FLOOR_HOURS_PER_WEEK:
        raise TaskContractError(
            f"portfolio S3 floor ({portfolio_s3_floor}) != expected {PORTFOLIO_V5_S3_FLOOR_HOURS_PER_WEEK}"
        )

    # 5. Build 4-scenario portfolio comparison & verify exact 3 saturated sites in same_fleet
    portfolio_scenarios: list[dict[str, Any]] = []
    prior_freed_pt = ZERO
    for sc_name in COUNTERFACTUAL_V5_SCENARIO_ORDER:
        pt = by_scenario[sc_name]["PORTFOLIO_TOTAL"]
        sat_sites = [
            sid
            for sid in declared_sites
            if by_scenario[sc_name][sid]["humanoid_saturated"] is True
        ]
        auto_pct = pt["automation_fraction"] * HUNDRED
        base_pct = base_pt["automation_fraction"] * HUNDRED
        hum_util = (
            pt["humanoid_allocated_hours"] / pt["humanoid_capacity_hours"]
            if pt["humanoid_capacity_hours"] > ZERO
            else ZERO
        )
        s2_capture = (
            pt["crew_hours_freed_vs_baseline"] / unique_s2_ceiling
            if unique_s2_ceiling > ZERO
            else ZERO
        )
        long_freed = base_pt["unique_longevity_crew_hours"] - pt["unique_longevity_crew_hours"]
        inc_freed = pt["crew_hours_freed_vs_baseline"] - prior_freed_pt
        prior_freed_pt = pt["crew_hours_freed_vs_baseline"]

        portfolio_scenarios.append(
            {
                "scenario_name": sc_name,
                "description": SCENARIO_V5_DESCRIPTIONS[sc_name],
                "total_demand_hours": fmt_decimal(pt["total_demand_hours"]),
                "automated_hours": fmt_decimal(pt["automated_hours"]),
                "crew_hours": fmt_decimal(pt["crew_hours"]),
                "unallocated_hours": fmt_decimal(pt["unallocated_hours"]),
                "automation_fraction": fmt_decimal(pt["automation_fraction"]),
                "automation_percent": fmt_decimal(auto_pct),
                "automation_lift_percentage_points_vs_baseline": fmt_decimal(auto_pct - base_pct),
                "humanoid_capacity_hours": fmt_decimal(pt["humanoid_capacity_hours"]),
                "humanoid_added_capacity_hours_vs_baseline": fmt_decimal(
                    pt["humanoid_added_capacity_hours_vs_baseline"]
                ),
                "humanoid_allocated_hours": fmt_decimal(pt["humanoid_allocated_hours"]),
                "humanoid_remaining_hours": fmt_decimal(pt["humanoid_remaining_hours"]),
                "humanoid_utilization_fraction": fmt_decimal(hum_util),
                "fabrication_bay_allocated_hours": fmt_decimal(
                    pt["fabrication_bay_allocated_hours"]
                ),
                "pocket_pal_capacity_charging_kwh_per_week": fmt_decimal(
                    pt["pocket_pal_capacity_charging_kwh_per_week"]
                ),
                "pocket_pal_allocated_charging_kwh_per_week": fmt_decimal(
                    pt["pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "crew_hours_freed_vs_baseline": fmt_decimal(pt["crew_hours_freed_vs_baseline"]),
                "incremental_crew_hours_freed_vs_prior_stage": fmt_decimal(inc_freed),
                "s3_crew_floor_hours": fmt_decimal(pt["s3_crew_hours"]),
                "residual_s2_and_below_crew_hours": fmt_decimal(
                    pt["s2_or_lower_crew_and_unallocated_hours"]
                ),
                "s2_ceiling_capture_fraction": fmt_decimal(s2_capture),
                "saturated_site_count": len(sat_sites),
                "saturated_site_ids": sat_sites,
                "unique_longevity_demand_hours": fmt_decimal(pt["unique_longevity_demand_hours"]),
                "unique_longevity_automated_hours": fmt_decimal(
                    pt["unique_longevity_automated_hours"]
                ),
                "unique_longevity_crew_hours": fmt_decimal(pt["unique_longevity_crew_hours"]),
                "unique_longevity_automation_fraction": fmt_decimal(
                    pt["unique_longevity_automation_fraction"]
                ),
                "unique_longevity_crew_hours_freed_vs_baseline": fmt_decimal(long_freed),
                "governance": _r0_scenario_governance(),
            }
        )

    same_sat_sites = tuple(portfolio_scenarios[1]["saturated_site_ids"])
    if same_sat_sites != EXPECTED_V5_SAME_FLEET_SATURATED_SITES:
        raise TaskContractError(
            f"expected settlement-005 same_fleet saturated sites "
            f"{list(EXPECTED_V5_SAME_FLEET_SATURATED_SITES)!r}, got {list(same_sat_sites)!r}"
        )

    # 6. Targeted vs full relief comparison + analytical duty_cycle_extension_bound
    same_overflow_total = same_pt["s2_or_lower_crew_and_unallocated_hours"]
    targ_added_h = targ_pt["humanoid_added_capacity_hours_vs_baseline"]
    full_added_h = full_pt["humanoid_added_capacity_hours_vs_baseline"]
    cap_hours_saved = full_added_h - targ_added_h
    targ_added_kwh = targ_added_h * POCKET_PAL_KWH_PER_ROBOT_HOUR
    full_added_kwh = full_added_h * POCKET_PAL_KWH_PER_ROBOT_HOUR
    cap_kwh_saved = full_added_kwh - targ_added_kwh
    alloc_kwh_saved = (
        full_pt["pocket_pal_allocated_charging_kwh_per_week"]
        - targ_pt["pocket_pal_allocated_charging_kwh_per_week"]
    )
    cap_savings_frac = cap_kwh_saved / full_added_kwh
    cap_savings_pct = cap_savings_frac * HUNDRED

    # Extract per-site Pocket Pal wear-part spares rates from settlement-002 spares ledger
    # for all 3 saturated sites (Moon, Mars, Orbital).
    spares_profiles: dict[str, dict[str, Any]] = {
        sid: _extract_pocket_pal_unit_profile(spares_ledger, sid)
        for sid in EXPECTED_V5_SAME_FLEET_SATURATED_SITES
    }

    same_saturated_site_rows: list[dict[str, Any]] = []
    duty_cycle_site_rows: list[dict[str, Any]] = []
    targeted_option_b_spares_rows: list[dict[str, Any]] = []

    dc_total_spares_fab_h = ZERO
    for sid in EXPECTED_V5_SAME_FLEET_SATURATED_SITES:
        s_row = by_scenario["post_cap_inc_same_fleet"][sid]
        t_row = by_scenario["post_cap_inc_targeted_fleet_relief"][sid]
        overflow = s_row["s2_or_lower_crew_and_unallocated_hours"]
        base_cap = s_row["humanoid_capacity_hours"]
        targ_add = t_row["humanoid_added_capacity_hours_vs_baseline"]
        prof = spares_profiles[sid]
        spares_rate = prof["spares_fab_hours_per_robot_hour"]
        dc_spares = overflow * spares_rate
        dc_total_spares_fab_h += dc_spares

        same_saturated_site_rows.append(
            {
                "site_id": sid,
                "tier": s_row["tier"],
                "baseline_humanoid_capacity_hours": fmt_decimal(base_cap),
                "same_fleet_humanoid_allocated_hours": fmt_decimal(s_row["humanoid_allocated_hours"]),
                "same_fleet_residual_s2_overflow_hours": fmt_decimal(overflow),
                "targeted_relief_added_hours": fmt_decimal(targ_add),
                "targeted_relief_added_charging_kwh_per_week": fmt_decimal(
                    targ_add * POCKET_PAL_KWH_PER_ROBOT_HOUR
                ),
                "targeted_relief_post_humanoid_allocated_hours": fmt_decimal(
                    t_row["humanoid_allocated_hours"]
                ),
                "targeted_relief_post_humanoid_capacity_hours": fmt_decimal(
                    t_row["humanoid_capacity_hours"]
                ),
                "targeted_relief_spare_hours": fmt_decimal(t_row["humanoid_remaining_hours"]),
                "targeted_relief_residual_s2_overflow_hours": fmt_decimal(
                    t_row["s2_or_lower_crew_and_unallocated_hours"]
                ),
            }
        )

        stretch_pct = (overflow / base_cap) * HUNDRED
        duty_cycle_site_rows.append(
            {
                "site_id": sid,
                "tier": s_row["tier"],
                "baseline_humanoid_capacity_hours": fmt_decimal(base_cap),
                "minimum_added_hours_per_week": fmt_decimal(overflow),
                "minimum_added_hours_per_day_avg": fmt_decimal(overflow / SEVEN),
                "duty_cycle_stretch_percent_vs_baseline": fmt_decimal(stretch_pct),
                "post_extension_humanoid_capacity_hours": fmt_decimal(base_cap + overflow),
                "post_extension_spare_margin_hours_per_week": "0",
                "additional_charging_kwh_per_week": fmt_decimal(
                    overflow * POCKET_PAL_KWH_PER_ROBOT_HOUR
                ),
                "additional_charging_kwh_per_day_avg": fmt_decimal(
                    (overflow * POCKET_PAL_KWH_PER_ROBOT_HOUR) / SEVEN
                ),
                "additional_spares_fab_hours_per_week": fmt_decimal(dc_spares),
                "part_mass_kg": None,
                "part_mass_status": "not_assessed",
                "feasibility_note": (
                    "Single-unit duty stretch (+73.8095% from 3 to 5.214286 h/d) leaves zero "
                    "contingency margin on a microgravity workstation unit; discrete +1 anchored "
                    "unit (+21 h/wk -> 36.5/42 h/wk, 5.5 h/wk spare) is operationally cleaner."
                    if sid == "orbital-station"
                    else (
                        f"Modest fractional duty-cycle stretch (+{fmt_decimal(stretch_pct)}% over "
                        f"baseline) clearing exact overflow with zero operational contingency margin."
                    )
                ),
            }
        )

        # Option B discrete +1 unit wear-part spares at the counterfactual added hours (42/42/21)
        # AND at the site's settlement-002 derated nominal unit hours (33.6/35.7/21).
        opt_b_fab_at_counterfactual_hours = targ_add * spares_rate
        targeted_option_b_spares_rows.append(
            {
                "site_id": sid,
                "counterfactual_added_hours_per_week": fmt_decimal(targ_add),
                "spares_fab_hours_per_robot_hour": fmt_decimal(spares_rate),
                "additional_spares_fab_hours_per_week_at_counterfactual_hours": fmt_decimal(
                    opt_b_fab_at_counterfactual_hours
                ),
                "settlement_002_nominal_unit_hours_per_week": fmt_decimal(prof["hours_per_week"]),
                "additional_spares_fab_hours_per_week_at_nominal_unit_hours": fmt_decimal(
                    prof["spares_fabrication_bay_hours_per_week"]
                ),
                "part_mass_kg": None,
                "part_mass_status": "not_assessed",
            }
        )

    dc_total_cap = base_pt["humanoid_capacity_hours"] + same_overflow_total
    dc_added_kwh = same_overflow_total * POCKET_PAL_KWH_PER_ROBOT_HOUR
    dc_total_cap_kwh = base_pt["pocket_pal_capacity_charging_kwh_per_week"] + dc_added_kwh
    dc_zero_disp_alloc = same_pt["humanoid_allocated_hours"] + same_overflow_total
    dc_zero_disp_alloc_kwh = dc_zero_disp_alloc * POCKET_PAL_KWH_PER_ROBOT_HOUR
    dc_saved_vs_full_h = full_added_h - same_overflow_total
    dc_saved_vs_full_kwh = full_added_kwh - dc_added_kwh
    dc_saved_vs_targ_h = targ_added_h - same_overflow_total
    dc_saved_vs_targ_kwh = targ_added_kwh - dc_added_kwh

    duty_cycle_extension_bound: dict[str, Any] = {
        "scenario_name": "duty_cycle_extension_bound",
        "kind": "analytical_exact_minimum_lower_bound",
        "description": (
            "Analytical tight lower bound adding ONLY the exact same_fleet <= S2 overflow hours "
            "on the 3 saturated sites (moon-subsurface +5.794997, mars-subsurface +2.524996, "
            "orbital-station +15.5 = +23.819993 h/wk / +47.639986 kWh/wk) without discrete whole-unit "
            "headroom or fabrication_bay -> humanoid tie-breaker displacement."
        ),
        "target_site_ids": list(EXPECTED_V5_SAME_FLEET_SATURATED_SITES),
        "added_humanoid_hours_per_week": fmt_decimal(same_overflow_total),
        "added_capacity_charging_kwh_per_week": fmt_decimal(dc_added_kwh),
        "added_capacity_charging_kwh_per_day": fmt_decimal(dc_added_kwh / SEVEN),
        "total_humanoid_capacity_hours": fmt_decimal(dc_total_cap),
        "total_capacity_charging_kwh_per_week": fmt_decimal(dc_total_cap_kwh),
        "total_humanoid_allocated_hours_zero_displacement": fmt_decimal(dc_zero_disp_alloc),
        "total_allocated_charging_kwh_per_week_zero_displacement": fmt_decimal(
            dc_zero_disp_alloc_kwh
        ),
        "remaining_idle_humanoid_hours_on_other_6_sites": fmt_decimal(
            dc_total_cap - dc_zero_disp_alloc
        ),
        "crew_hours": fmt_decimal(portfolio_s3_floor),
        "s3_crew_floor_hours": fmt_decimal(portfolio_s3_floor),
        "residual_s2_overflow_hours": "0",
        "crew_hours_freed_vs_baseline": fmt_decimal(unique_s2_ceiling),
        "automation_fraction": fmt_decimal(targ_pt["automation_fraction"]),
        "automation_percent": fmt_decimal(targ_pt["automation_fraction"] * HUNDRED),
        "additional_spares_fab_hours_per_week_total": fmt_decimal(dc_total_spares_fab_h),
        "capacity_hours_saved_vs_full_relief": fmt_decimal(dc_saved_vs_full_h),
        "capacity_charging_saved_vs_full_relief_kwh_per_week": fmt_decimal(dc_saved_vs_full_kwh),
        "capacity_charging_savings_fraction_vs_full_relief": fmt_decimal(
            dc_saved_vs_full_kwh / full_added_kwh
        ),
        "capacity_hours_saved_vs_targeted_relief": fmt_decimal(dc_saved_vs_targ_h),
        "capacity_charging_saved_vs_targeted_relief_kwh_per_week": fmt_decimal(
            dc_saved_vs_targ_kwh
        ),
        "capacity_charging_savings_fraction_vs_targeted_relief": fmt_decimal(
            dc_saved_vs_targ_kwh / targ_added_kwh
        ),
        "by_site": duty_cycle_site_rows,
        "governance": _r0_scenario_governance(),
    }

    # 7. Orbital-station closure analysis (20 -> 14 repo delta + Ledger 1 thermal + fab load)
    s4_orb_site = next(
        s for s in s4_impact["site_impacts"] if s["site_id"] == "orbital-station"
    )
    s4_orb_spot = s4_impact["saturation_and_overflow_findings"][
        "with_fleet_relief_residual_overflow"
    ]["orbital_station_spotlight"]
    s5_orb_base = by_scenario["baseline_r0"]["orbital-station"]
    s5_orb_same = by_scenario["post_cap_inc_same_fleet"]["orbital-station"]
    s5_orb_targ = by_scenario["post_cap_inc_targeted_fleet_relief"]["orbital-station"]
    s5_orb_ss = site_summary_by_id["orbital-station"]
    s5_orb_et = energy_by_site["orbital-station"]

    removed_total_h = sum((t["demand_hours"] for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS), ZERO)
    removed_humanoid_bound_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            if t["humanoid_bound_in_settlement_004"]
        ),
        ZERO,
    )
    removed_base_humanoid_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            if t["baseline_humanoid_in_settlement_004"]
        ),
        ZERO,
    )
    removed_s3_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            if t["safety_class"] == "S3_crew_judgement_only"
        ),
        ZERO,
    )
    removed_cap_inc_04_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            if t["settlement_004_post_cap_inc_performer"] == "software_agent_via_cap_inc_04"
        ),
        ZERO,
    )
    removed_fab_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            if t["settlement_004_post_cap_inc_performer"] == "fabrication_bay"
        ),
        ZERO,
    )
    removed_sw_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            if t["settlement_004_post_cap_inc_performer"] == "software_agent"
        ),
        ZERO,
    )
    added_total_h = sum((t["demand_hours"] for t in ORBITAL_STATION_ACTIVE_ADDED_TASKS), ZERO)
    added_s3_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_ACTIVE_ADDED_TASKS
            if t["safety_class"] == "S3_crew_judgement_only"
        ),
        ZERO,
    )
    added_sw_h = sum(
        (
            t["demand_hours"]
            for t in ORBITAL_STATION_ACTIVE_ADDED_TASKS
            if t["safety_class"] == "S0_software_only"
        ),
        ZERO,
    )

    s4_orb_dem = Decimal(s4_orb_site["total_demand_hours"])
    s4_orb_s3 = Decimal(s4_orb_spot["s3_crew_floor_hours"])
    s4_orb_overflow = Decimal(s4_orb_spot["residual_s2_and_below_overflow_hours"])
    s4_orb_two_unit_cap = Decimal(s4_orb_spot["post_relief_humanoid_capacity_hours"])
    s4_orb_post_cap_inc_hum_demand = s4_orb_two_unit_cap + s4_orb_overflow

    # Exact reconciliation checks between settlement-004 and settlement-005 on orbital-station!
    if s4_orb_dem - removed_total_h + added_total_h != s5_orb_base["total_demand_hours"]:
        raise TaskContractError("orbital-station 20->14 total demand reconciliation mismatch")
    if s4_orb_s3 - removed_s3_h + added_s3_h != s5_orb_base["s3_crew_hours"]:
        raise TaskContractError("orbital-station 20->14 S3 floor reconciliation mismatch")
    if (
        Decimal(s4_orb_site["baseline_r0"]["humanoid_allocated_hours"]) - removed_base_humanoid_h
        != s5_orb_base["humanoid_allocated_hours"]
    ):
        raise TaskContractError("orbital-station 20->14 baseline humanoid reconciliation mismatch")
    if s4_orb_post_cap_inc_hum_demand - removed_humanoid_bound_h != s5_orb_targ["humanoid_allocated_hours"]:
        raise TaskContractError(
            "orbital-station 20->14 post-CAP-INC humanoid demand closure mismatch"
        )
    if removed_humanoid_bound_h - s4_orb_overflow != s5_orb_targ["humanoid_remaining_hours"]:
        raise TaskContractError(
            "orbital-station spare margin reconciliation (15.8125 - 10.3125 == 5.5) mismatch"
        )

    # Second anchored orbital unit charging, Ledger 1 radiator thermal area delta, and wear-part fab delta.
    orb_pinched = next(
        p for p in fleet_relief["pinched_sites"] if p["site_id"] == "orbital-station"
    )
    orb_opt_b = orb_pinched["relief_options"]["option_b_add_one_pocket_pal_unit"]
    orb_unit_added_h = Decimal(orb_opt_b["added_robot_hours_per_week"])
    orb_unit_kwh_wk = Decimal(orb_opt_b["additional_electrical_charging_kwh_per_week"])
    orb_unit_kwh_d = Decimal(orb_opt_b["additional_electrical_charging_kwh_per_day"])
    orb_unit_avg_kw = orb_unit_kwh_d / TWENTY_FOUR
    orb_unit_avg_w = orb_unit_avg_kw * THOUSAND
    orb_alloc_delta_kwh_wk = (
        s5_orb_targ["pocket_pal_allocated_charging_kwh_per_week"]
        - s5_orb_same["pocket_pal_allocated_charging_kwh_per_week"]
    )
    orb_alloc_delta_kwh_d = orb_alloc_delta_kwh_wk / SEVEN
    orb_alloc_delta_avg_kw = orb_alloc_delta_kwh_d / TWENTY_FOUR
    orb_alloc_delta_avg_w = orb_alloc_delta_avg_kw * THOUSAND
    orb_unit_spares_fab_h = Decimal(
        orb_opt_b["additional_spares_fabrication_bay_hours_per_week"]
    )

    radiator_delta_rows: list[dict[str, Any]] = []
    for case_id, t_sink in LEDGER_1_SINK_CASES:
        net_flux_w_m2 = LEDGER_1_RADIATOR_EMISSIVITY * STEFAN_BOLTZMANN_SIGMA * (
            LEDGER_1_RADIATOR_TEMP_K**4 - t_sink**4
        )
        area_250w_m2 = orb_unit_avg_w / net_flux_w_m2
        area_alloc_delta_m2 = orb_alloc_delta_avg_w / net_flux_w_m2
        radiator_delta_rows.append(
            {
                "case_id": case_id,
                "sink_temperature_k": fmt_decimal(t_sink),
                "net_radiative_flux_w_per_m2": fmt_decimal(net_flux_w_m2),
                "capacity_250w_radiator_area_delta_m2": fmt_decimal(area_250w_m2),
                "allocated_delta_radiator_area_delta_m2": fmt_decimal(area_alloc_delta_m2),
            }
        )

    roadmap_by_site = {
        row["site_id"]: row for row in roadmap["fab_bay_coupling_summary"]["by_site"]
    }
    orb_oce_fab_cap = Decimal(
        roadmap_by_site["orbital-station"]["oce_fabrication_bay_weekly_capacity_hours"]
    )
    orb_s5_fab_alloc = s5_orb_ss["fabrication_bay_hours"]
    orb_post_2nd_unit_fab_alloc = orb_s5_fab_alloc + orb_unit_spares_fab_h
    orb_rem_fab_after_2nd = orb_oce_fab_cap - orb_post_2nd_unit_fab_alloc
    orb_rem_wo_rob_001_after_2nd = OCE_WO_ROB_001_WEEKLY_HOURS - (orb_unit_spares_fab_h * Decimal("2"))

    orb_gov = _r0_scenario_governance()
    orb_gov["physical_flight_ready"] = False
    orb_gov["habitability_assessed"] = False

    orbital_station_closure_analysis: dict[str, Any] = {
        "site_id": "orbital-station",
        "tier": s5_orb_ss["tier"],
        "headline": (
            "Pruning the 6 retired settlement-004 repos removes 15.8125 h/wk of humanoid-bound "
            "wet-lab demand on orbital-station (31.8825 h/wk total removed vs. 4.5 h/wk non-humanoid "
            "added), completely closing settlement-004's 10.3125 h/wk overflow under 2 anchored units "
            "(42 h/wk) with 5.5 h/wk spare (36.5/42 h/wk, 0 overflow, exact 21 h/wk S3 floor) — "
            "NO 3rd orbital unit needed."
        ),
        "settlement_004_20_repo": {
            "task_unit_count": s4_orb_site["task_unit_count"],
            "total_demand_hours": s4_orb_site["total_demand_hours"],
            "baseline_crew_hours": s4_orb_site["baseline_r0"]["crew_hours"],
            "s3_crew_floor_hours": s4_orb_spot["s3_crew_floor_hours"],
            "baseline_s2_ceiling_hours": s4_orb_site["baseline_s2_and_below_crew_hours"],
            "baseline_humanoid_allocated_hours": s4_orb_site["baseline_r0"][
                "humanoid_allocated_hours"
            ],
            "baseline_humanoid_capacity_hours": s4_orb_spot["baseline_humanoid_capacity_hours"],
            "post_cap_inc_total_humanoid_demand_hours": fmt_decimal(
                s4_orb_post_cap_inc_hum_demand
            ),
            "two_anchored_units_capacity_hours": s4_orb_spot[
                "post_relief_humanoid_capacity_hours"
            ],
            "two_anchored_units_allocated_hours": s4_orb_spot[
                "post_relief_humanoid_allocated_hours"
            ],
            "two_anchored_units_saturated": True,
            "two_anchored_units_residual_s2_overflow_hours": s4_orb_spot[
                "residual_s2_and_below_overflow_hours"
            ],
            "two_anchored_units_residual_longevity_overflow_hours": s4_orb_spot[
                "residual_s2_longevity_overflow_hours"
            ],
            "two_anchored_units_residual_non_longevity_overflow_hours": s4_orb_spot[
                "residual_s2_non_longevity_overflow_hours"
            ],
            "third_orbital_unit_needed": True,
        },
        "portfolio_20_to_14_delta": {
            "task_unit_count_delta": s5_orb_ss["task_unit_count"] - s4_orb_site["task_unit_count"],
            "retired_removed_task_count": len(ORBITAL_STATION_RETIRED_REMOVED_TASKS),
            "retired_removed_total_hours": fmt_decimal(removed_total_h),
            "retired_removed_humanoid_bound_hours": fmt_decimal(removed_humanoid_bound_h),
            "retired_removed_baseline_humanoid_hours": fmt_decimal(removed_base_humanoid_h),
            "retired_removed_cap_inc_04_software_triage_hours": fmt_decimal(removed_cap_inc_04_h),
            "retired_removed_fabrication_bay_hours": fmt_decimal(removed_fab_h),
            "retired_removed_s0_software_hours": fmt_decimal(removed_sw_h),
            "retired_removed_s3_crew_hours": fmt_decimal(removed_s3_h),
            "active_added_task_count": len(ORBITAL_STATION_ACTIVE_ADDED_TASKS),
            "active_added_total_hours": fmt_decimal(added_total_h),
            "active_added_humanoid_bound_hours": "0",
            "active_added_s0_software_hours": fmt_decimal(added_sw_h),
            "active_added_s3_crew_hours": fmt_decimal(added_s3_h),
            "net_total_demand_delta_hours": fmt_decimal(
                s5_orb_base["total_demand_hours"] - s4_orb_dem
            ),
            "net_s3_floor_delta_hours": fmt_decimal(s5_orb_base["s3_crew_hours"] - s4_orb_s3),
            "net_post_cap_inc_humanoid_demand_delta_hours": fmt_decimal(
                -removed_humanoid_bound_h
            ),
            "closure_algebra_check": (
                "52.3125 h/wk (s004 post-CAP-INC humanoid demand) - 15.8125 h/wk (retired "
                "humanoid-bound bio-lab tasks removed) = 36.5 h/wk <= 42 h/wk (2 anchored units), "
                "turning -10.3125 h/wk deficit into +5.5 h/wk spare (15.8125 - 10.3125 = 5.5)."
            ),
            "retired_removed_tasks": [
                {
                    "task_id": t["task_id"],
                    "repo": t["repo"],
                    "safety_class": t["safety_class"],
                    "demand_hours": fmt_decimal(t["demand_hours"]),
                    "settlement_004_post_cap_inc_performer": t[
                        "settlement_004_post_cap_inc_performer"
                    ],
                    "humanoid_bound_in_settlement_004": t["humanoid_bound_in_settlement_004"],
                }
                for t in ORBITAL_STATION_RETIRED_REMOVED_TASKS
            ],
            "active_added_tasks": [
                {
                    "task_id": t["task_id"],
                    "repo": t["repo"],
                    "safety_class": t["safety_class"],
                    "demand_hours": fmt_decimal(t["demand_hours"]),
                    "performer_class": t["performer_class"],
                }
                for t in ORBITAL_STATION_ACTIVE_ADDED_TASKS
            ],
        },
        "settlement_005_14_repo": {
            "task_unit_count": s5_orb_ss["task_unit_count"],
            "total_demand_hours": fmt_decimal(s5_orb_base["total_demand_hours"]),
            "baseline_crew_hours": fmt_decimal(s5_orb_base["crew_hours"]),
            "s3_crew_floor_hours": fmt_decimal(s5_orb_base["s3_crew_hours"]),
            "baseline_s2_ceiling_hours": fmt_decimal(
                s5_orb_base["s2_or_lower_crew_and_unallocated_hours"]
            ),
            "baseline_humanoid_allocated_hours": fmt_decimal(
                s5_orb_base["humanoid_allocated_hours"]
            ),
            "baseline_humanoid_capacity_hours": fmt_decimal(
                s5_orb_base["humanoid_capacity_hours"]
            ),
            "same_fleet_one_anchored_unit": {
                "anchored_unit_count": 1,
                "humanoid_capacity_hours": fmt_decimal(s5_orb_same["humanoid_capacity_hours"]),
                "humanoid_allocated_hours": fmt_decimal(s5_orb_same["humanoid_allocated_hours"]),
                "humanoid_saturated": bool(s5_orb_same["humanoid_saturated"]),
                "crew_hours": fmt_decimal(s5_orb_same["crew_hours"]),
                "residual_s2_overflow_hours": fmt_decimal(
                    s5_orb_same["s2_or_lower_crew_and_unallocated_hours"]
                ),
                "crew_hours_freed_vs_baseline": fmt_decimal(
                    s5_orb_same["crew_hours_freed_vs_baseline"]
                ),
            },
            "targeted_fleet_relief_two_anchored_units": {
                "anchored_unit_count": 2,
                "humanoid_capacity_hours": fmt_decimal(s5_orb_targ["humanoid_capacity_hours"]),
                "humanoid_allocated_hours": fmt_decimal(s5_orb_targ["humanoid_allocated_hours"]),
                "humanoid_remaining_spare_hours": fmt_decimal(
                    s5_orb_targ["humanoid_remaining_hours"]
                ),
                "humanoid_utilization_fraction": fmt_decimal(
                    s5_orb_targ["humanoid_allocated_hours"]
                    / s5_orb_targ["humanoid_capacity_hours"]
                ),
                "humanoid_saturated": bool(s5_orb_targ["humanoid_saturated"]),
                "crew_hours": fmt_decimal(s5_orb_targ["crew_hours"]),
                "s3_crew_floor_hours": fmt_decimal(s5_orb_targ["s3_crew_hours"]),
                "reaches_exact_s3_floor": s5_orb_targ["crew_hours"] == s5_orb_targ["s3_crew_hours"],
                "residual_s2_overflow_hours": fmt_decimal(
                    s5_orb_targ["s2_or_lower_crew_and_unallocated_hours"]
                ),
                "crew_hours_freed_vs_baseline": fmt_decimal(
                    s5_orb_targ["crew_hours_freed_vs_baseline"]
                ),
                "third_orbital_unit_needed": False,
            },
        },
        "second_unit_charging_thermal_and_fab_delta": {
            "added_humanoid_hours_per_week": fmt_decimal(orb_unit_added_h),
            "added_humanoid_hours_per_day": fmt_decimal(orb_unit_added_h / SEVEN),
            "added_capacity_charging_kwh_per_week": fmt_decimal(orb_unit_kwh_wk),
            "added_capacity_charging_kwh_per_day": fmt_decimal(orb_unit_kwh_d),
            "added_capacity_daily_avg_power_kw": fmt_decimal(orb_unit_avg_kw),
            "added_capacity_daily_avg_power_w": fmt_decimal(orb_unit_avg_w),
            "allocated_charging_delta_same_to_targeted_kwh_per_week": fmt_decimal(
                orb_alloc_delta_kwh_wk
            ),
            "allocated_charging_delta_same_to_targeted_kwh_per_day": fmt_decimal(
                orb_alloc_delta_kwh_d
            ),
            "allocated_charging_delta_daily_avg_power_kw": fmt_decimal(orb_alloc_delta_avg_kw),
            "ledger_1_radiator_parameters": {
                "emissivity": fmt_decimal(LEDGER_1_RADIATOR_EMISSIVITY),
                "radiator_temperature_k": fmt_decimal(LEDGER_1_RADIATOR_TEMP_K),
                "stefan_boltzmann_sigma_w_m2_k4": str(STEFAN_BOLTZMANN_SIGMA),
                "formula": "delta_A = delta_Q_w / (emissivity * sigma * (T_rad^4 - T_sink^4))",
                "source_ref": "examples/settlement-004/deep-space-ship-ledgers-v2.json",
                "source_sha256": PINNED_DEEP_SPACE_LEDGERS_SHA256,
            },
            "radiator_area_delta_by_sink_temperature": radiator_delta_rows,
            "shared_electrical_bus_context": {
                "settlement_002_supply_kwh_per_day": fmt_decimal(
                    s5_orb_et["settlement_002_elec_supply_kwh_d"]
                ),
                "settlement_002_frozen_demand_kwh_per_day": fmt_decimal(
                    s5_orb_et["settlement_002_elec_demand_kwh_d"]
                ),
                "pruned_retired_electrical_demand_kwh_per_day": fmt_decimal(
                    s5_orb_et["pruned_retired_elec_demand_kwh_d"]
                ),
                "adjusted_14_repo_demand_kwh_per_day": fmt_decimal(
                    s5_orb_et["adjusted_14_repo_elec_demand_kwh_d"]
                ),
                "adjusted_14_repo_net_kwh_per_day": fmt_decimal(
                    s5_orb_et["adjusted_14_repo_elec_net_kwh_d"]
                ),
                "note": (
                    "Pruning retired organoid-oxygen-lab and organoid-phenotyping reduces "
                    "orbital-station's electrical reference by 6.98875 kWh/d (318.036569 -> "
                    "311.047819 kWh/d), slightly larger than the 2nd anchored unit's +6 kWh/d "
                    "capacity charging; however, orbital-station remains in a -207.047819 kWh/d "
                    "shared-bus deficit requiring station solar-array expansion."
                ),
            },
            "wear_part_spares_fab_delta": {
                "additional_spares_fabrication_bay_hours_per_week": fmt_decimal(
                    orb_unit_spares_fab_h
                ),
                "additional_expected_parts_per_week": orb_opt_b[
                    "additional_spares_expected_parts_per_week"
                ],
                "settlement_005_baseline_fab_allocated_hours_per_week": fmt_decimal(
                    orb_s5_fab_alloc
                ),
                "oce_fab_weekly_capacity_hours": fmt_decimal(orb_oce_fab_cap),
                "post_second_unit_fab_allocated_hours_per_week": fmt_decimal(
                    orb_post_2nd_unit_fab_alloc
                ),
                "remaining_weekly_fab_headroom_after_second_unit": fmt_decimal(
                    orb_rem_fab_after_2nd
                ),
                "remaining_wo_rob_001_headroom_after_second_unit": fmt_decimal(
                    orb_rem_wo_rob_001_after_2nd
                ),
                "fits_within_site_fab_and_wo_rob_001_headroom": (
                    orb_rem_fab_after_2nd >= ZERO and orb_rem_wo_rob_001_after_2nd >= ZERO
                ),
                "part_mass_kg": None,
                "part_mass_status": "not_assessed",
                "source_ref": DEFAULT_FLEET_RELIEF_RELPATH,
            },
        },
        "governance": orb_gov,
    }

    # 8. Cross-class displacement & least-displacement check
    disp_same_to_targ_by_site = {
        sid: fmt_decimal(
            by_scenario["post_cap_inc_same_fleet"][sid]["fabrication_bay_allocated_hours"]
            - by_scenario["post_cap_inc_targeted_fleet_relief"][sid][
                "fabrication_bay_allocated_hours"
            ]
        )
        for sid in declared_sites
        if by_scenario["post_cap_inc_same_fleet"][sid]["fabrication_bay_allocated_hours"]
        != by_scenario["post_cap_inc_targeted_fleet_relief"][sid]["fabrication_bay_allocated_hours"]
    }
    disp_targ_to_full_by_site = {
        sid: fmt_decimal(
            by_scenario["post_cap_inc_targeted_fleet_relief"][sid][
                "fabrication_bay_allocated_hours"
            ]
            - by_scenario["post_cap_inc_full_fleet_relief"][sid]["fabrication_bay_allocated_hours"]
        )
        for sid in declared_sites
        if by_scenario["post_cap_inc_targeted_fleet_relief"][sid]["fabrication_bay_allocated_hours"]
        != by_scenario["post_cap_inc_full_fleet_relief"][sid]["fabrication_bay_allocated_hours"]
    }

    same_to_targ_fab_disp = (
        same_pt["fabrication_bay_allocated_hours"] - targ_pt["fabrication_bay_allocated_hours"]
    )
    targ_to_full_fab_disp = (
        targ_pt["fabrication_bay_allocated_hours"] - full_pt["fabrication_bay_allocated_hours"]
    )
    base_to_full_fab_disp = (
        base_pt["fabrication_bay_allocated_hours"] - full_pt["fabrication_bay_allocated_hours"]
    )
    same_to_full_fab_disp = (
        same_pt["fabrication_bay_allocated_hours"] - full_pt["fabrication_bay_allocated_hours"]
    )

    def _build_sensitivity_rows(
        pinned_map: dict[str, dict[str, Decimal]],
    ) -> list[dict[str, Any]]:
        out_rows: list[dict[str, Any]] = []
        for sc_name in COUNTERFACTUAL_V5_SCENARIO_ORDER:
            pt = by_scenario[sc_name]["PORTFOLIO_TOTAL"]
            pin = pinned_map[sc_name]
            std_hum = pt["humanoid_allocated_hours"]
            std_fab = pt["fabrication_bay_allocated_hours"]
            sens_hum = pin["humanoid_allocated_hours"]
            sens_fab = pin["fabrication_bay_allocated_hours"]
            # Conservation check: humanoid + fab_bay sum must stay invariant!
            if sens_hum + sens_fab != std_hum + std_fab:
                raise TaskContractError(
                    f"least-displacement sensitivity conservation mismatch on {sc_name}: "
                    f"{sens_hum} + {sens_fab} != {std_hum} + {std_fab}"
                )
            charging_saved = (std_hum - sens_hum) * POCKET_PAL_KWH_PER_ROBOT_HOUR
            out_rows.append(
                {
                    "scenario_name": sc_name,
                    "crew_hours": fmt_decimal(pt["crew_hours"]),
                    "crew_hours_freed_vs_baseline": fmt_decimal(
                        pt["crew_hours_freed_vs_baseline"]
                    ),
                    "portfolio_crew_hours_freed_matches_standard": True,
                    "per_site_crew_hours_matches_standard": True,
                    "baseline_non_humanoid_to_humanoid_displaced_hours": fmt_decimal(
                        pin["baseline_non_humanoid_to_humanoid_displaced_hours"]
                    ),
                    "sensitivity_humanoid_allocated_hours": fmt_decimal(sens_hum),
                    "standard_humanoid_allocated_hours": fmt_decimal(std_hum),
                    "sensitivity_fabrication_bay_allocated_hours": fmt_decimal(sens_fab),
                    "standard_fabrication_bay_allocated_hours": fmt_decimal(std_fab),
                    "humanoid_charging_saved_vs_standard_kwh_per_week": fmt_decimal(charging_saved),
                }
            )
        return out_rows

    cross_class_displacement: dict[str, Any] = {
        "source_allocation_sha256": PINNED_HUB_ALLOCATION_V5_JSON_SHA256,
        "tie_breaker_mechanism": (
            "Under the deterministic (-remaining_capacity, capability_id) allocator tie-breaker, "
            "adding humanoid capacity onto unsaturated sites causes humanoid units to absorb "
            "dual-eligible machine_maintenance tasks previously assigned to fabrication_bay, "
            "freeing 0 extra crew hours while incurring +2 kWh/robot-h Pocket Pal charging."
        ),
        "same_fleet_to_targeted_relief": {
            "fabrication_bay_to_humanoid_hours": fmt_decimal(same_to_targ_fab_disp),
            "additional_crew_hours_freed_by_displacement": "0",
            "wasted_charging_kwh_per_week": fmt_decimal(
                same_to_targ_fab_disp * POCKET_PAL_KWH_PER_ROBOT_HOUR
            ),
            "by_site_hours": disp_same_to_targ_by_site,
            "note": (
                "Solely 3 h/wk on mars-subsurface (humanoid-robotics:actuator-seal-maintenance), "
                "adding +6 kWh/wk charging at 0 extra crew hours freed."
            ),
        },
        "targeted_relief_to_full_relief": {
            "fabrication_bay_to_humanoid_hours": fmt_decimal(targ_to_full_fab_disp),
            "additional_crew_hours_freed_by_displacement": "0",
            "wasted_charging_kwh_per_week": fmt_decimal(
                targ_to_full_fab_disp * POCKET_PAL_KWH_PER_ROBOT_HOUR
            ),
            "wasted_charging_kwh_per_day": fmt_decimal(
                (targ_to_full_fab_disp * POCKET_PAL_KWH_PER_ROBOT_HOUR) / SEVEN
            ),
            "shifted_task_unit_count": 15,
            "by_site_hours": disp_targ_to_full_by_site,
            "note": (
                "Full 8-site relief shifts 48 h/wk across 5 already-unsaturated sites "
                "(earth-subsurface 17.25, earth-surface-rural-florida 17.25, earth-underwater 3, "
                "sky-island 6, deep-space-ship 4.5) from fabrication_bay to humanoid, wasting "
                "+96 kWh/wk (+13.714286 kWh/d) charging for 0 additional crew hours freed."
            ),
        },
        "baseline_to_full_relief": {
            "fabrication_bay_to_humanoid_hours": fmt_decimal(base_to_full_fab_disp),
            "additional_crew_hours_freed_by_displacement": "0",
            "wasted_charging_kwh_per_week": fmt_decimal(
                base_to_full_fab_disp * POCKET_PAL_KWH_PER_ROBOT_HOUR
            ),
            "shifted_task_unit_count": 6,
        },
        "same_fleet_to_full_relief": {
            "fabrication_bay_to_humanoid_hours": fmt_decimal(same_to_full_fab_disp),
            "additional_crew_hours_freed_by_displacement": "0",
            "wasted_charging_kwh_per_week": fmt_decimal(
                same_to_full_fab_disp * POCKET_PAL_KWH_PER_ROBOT_HOUR
            ),
            "shifted_task_unit_count": 16,
        },
        "least_displacement_sensitivity_retain_baseline_non_humanoid": {
            "read_only_sensitivity_check": True,
            "identical_portfolio_crew_hours_freed_all_scenarios": True,
            "identical_per_site_crew_hours_all_scenarios": True,
            "scenarios": _build_sensitivity_rows(PINNED_LEAST_DISPLACEMENT_RETAIN_BASELINE),
        },
        "least_displacement_sensitivity_prefer_non_humanoid_stationary_first": {
            "read_only_sensitivity_check": True,
            "identical_portfolio_crew_hours_freed_all_scenarios": True,
            "identical_per_site_crew_hours_all_scenarios": True,
            "scenarios": _build_sensitivity_rows(PINNED_LEAST_DISPLACEMENT_STATIONARY_FIRST),
        },
    }

    # 9. Active 4-increment CAP-INC evolution, 301 h / 346 h payback & non-authorizing OCE fab handoff
    roadmap_by_skill = {
        inc["target_skills"][0]: inc for inc in roadmap["capability_increments"]
    }
    s4_gap_by_skill = {
        row["skill_id"]: row
        for row in s4_impact["gap_evolution_and_cap_inc_mapping"]["ranked_increments"]
    }

    active_ranked_increments: list[dict[str, Any]] = []
    active_7_site_build_h = ZERO
    deep_space_kit_h = ZERO
    deep_space_inc_ids: list[str] = []
    by_proc_4_inc: dict[str, Decimal] = {}
    by_slot_4_inc: dict[str, Decimal] = {}

    for row in gap_rows:
        skill_id = row["skill_id"]
        inc = roadmap_by_skill[skill_id]
        s4_row = s4_gap_by_skill[skill_id]
        s4_gap_h = Decimal(s4_row["settlement_004_gap_hours_per_week"])
        s5_gap_h = row["crew_and_unallocated_hours_per_week"]
        fab_per_site = Decimal(inc["fabrication_bay_hours_per_site"])
        fab_7_sites = Decimal(inc["total_fabrication_bay_hours"])
        active_7_site_build_h += fab_7_sites
        if "deep-space-ship" in row["sites"]:
            deep_space_kit_h += fab_per_site
            deep_space_inc_ids.append(inc["increment_id"])
        for part in inc["required_fabricated_parts"]:
            ph = Decimal(part["total_fabrication_bay_hours_across_sites"])
            proc = part["process"]
            slot = part["oce_fab_schedule_slot_category"]
            by_proc_4_inc[proc] = by_proc_4_inc.get(proc, ZERO) + ph
            by_slot_4_inc[slot] = by_slot_4_inc.get(slot, ZERO) + ph

        active_ranked_increments.append(
            {
                "rank": row["rank"],
                "increment_id": inc["increment_id"],
                "skill_id": skill_id,
                "title": inc["title"],
                "settlement_004_gap_hours_per_week": fmt_decimal(s4_gap_h),
                "settlement_005_gap_hours_per_week": fmt_decimal(s5_gap_h),
                "delta_hours_20_to_14_repos": fmt_decimal(s5_gap_h - s4_gap_h),
                "site_count": row["site_count"],
                "sites": row["sites"],
                "task_count": row["task_count"],
                "task_ids": row["task_ids"],
                "longevity_linked_task_count": row["longevity_linked_task_count"],
                "longevity_linked_task_ids": row["longevity_linked_task_ids"],
                "roadmap_fab_hours_per_site": fmt_decimal(fab_per_site),
                "active_7_roadmap_sites_fab_hours": fmt_decimal(fab_7_sites),
                "deep_space_ship_applicable": "deep-space-ship" in row["sites"],
                "readiness": HUMANOID_READINESS,
                "simulation_only": True,
                "physical_operation_authorized": False,
                "sterile_fluid_path": False,
                "manufacturing_release": False,
                "fabrication_release": False,
                "eligible_for_fabrication": False,
            }
        )

    retired_excluded_increments: list[dict[str, Any]] = []
    retired_fab_h_removed = ZERO
    for skill_id in RETIRED_V5_CAP_INC_SKILLS:
        inc = roadmap_by_skill[skill_id]
        fab_7 = Decimal(inc["total_fabrication_bay_hours"])
        retired_fab_h_removed += fab_7
        retired_excluded_increments.append(
            {
                "increment_id": inc["increment_id"],
                "skill_id": skill_id,
                "title": inc["title"],
                "settlement_004_gap_hours_per_week": s4_gap_by_skill[skill_id][
                    "settlement_004_gap_hours_per_week"
                ],
                "settlement_005_gap_hours_per_week": "0",
                "settlement_003_7_site_fab_hours_removed": fmt_decimal(fab_7),
                "exclusion_reason": (
                    "Sole task source (organoid-phenotyping) retired between settlement-004 and "
                    "settlement-005; excluded from active 4-increment CAP-INC replay and build hours."
                ),
            }
        )

    if active_7_site_build_h != PORTFOLIO_V5_ACTIVE_4_INC_7_SITE_FAB_HOURS:
        raise TaskContractError(
            f"active 4-increment 7-site fab hours ({active_7_site_build_h}) != "
            f"expected {PORTFOLIO_V5_ACTIVE_4_INC_7_SITE_FAB_HOURS}"
        )
    if deep_space_kit_h != PORTFOLIO_V5_DEEP_SPACE_KIT_FAB_HOURS:
        raise TaskContractError(
            f"deep-space-ship kit fab hours ({deep_space_kit_h}) != "
            f"expected {PORTFOLIO_V5_DEEP_SPACE_KIT_FAB_HOURS}"
        )
    extended_8_site_build_h = active_7_site_build_h + deep_space_kit_h
    if extended_8_site_build_h != PORTFOLIO_V5_EXTENDED_8_SITE_FAB_HOURS:
        raise TaskContractError(
            f"extended 8-site fab hours ({extended_8_site_build_h}) != "
            f"expected {PORTFOLIO_V5_EXTENDED_8_SITE_FAB_HOURS}"
        )

    s003_total_build_h = Decimal(
        roadmap["fab_bay_coupling_summary"]["totals"][
            "total_roadmap_fabrication_bay_hours_across_sites"
        ]
    )
    if s003_total_build_h - retired_fab_h_removed != active_7_site_build_h:
        raise TaskContractError("373 - 72 == 301 h active 4-increment build reconciliation failed")

    # Per-site impacts, per-site 4-increment payback, and settlement-005 OCE fab headroom
    active_inc_objs = [roadmap_by_skill[sk] for sk in ACTIVE_V5_CAP_INC_SKILLS]
    site_impacts: list[dict[str, Any]] = []
    per_site_payback: list[dict[str, Any]] = []
    phase3_fab_by_site: list[dict[str, Any]] = []

    for sid in declared_sites:
        b = by_scenario["baseline_r0"][sid]
        s = by_scenario["post_cap_inc_same_fleet"][sid]
        t = by_scenario["post_cap_inc_targeted_fleet_relief"][sid]
        f = by_scenario["post_cap_inc_full_fleet_relief"][sid]
        ss = site_summary_by_id[sid]
        et = energy_by_site[sid]
        rm_site = roadmap_by_site[sid]

        s3_floor = b["s3_crew_hours"]
        same_sat = bool(s["humanoid_saturated"])
        same_overflow = s["s2_or_lower_crew_and_unallocated_hours"]
        targ_added = t["humanoid_added_capacity_hours_vs_baseline"]
        full_added = f["humanoid_added_capacity_hours_vs_baseline"]
        full_displaced_fab = t["fabrication_bay_allocated_hours"] - f["fabrication_bay_allocated_hours"]

        active_site_build_h = sum(
            (
                Decimal(inc["fabrication_bay_hours_per_site"])
                for inc in active_inc_objs
                if sid in inc["sites"]
            ),
            ZERO,
        )
        kit_h = deep_space_kit_h if sid == "deep-space-ship" else active_site_build_h

        if b["automation_fraction"] == Decimal("1"):
            sat_transition = "fully_automated_baseline"
        elif same_sat:
            sat_transition = "unsaturated -> saturated -> cleared_by_targeted_relief_to_s3_floor"
        else:
            sat_transition = "unsaturated -> unsaturated_at_s3_floor -> no_relief_needed"

        freed_same = s["crew_hours_freed_vs_baseline"]
        freed_targ = t["crew_hours_freed_vs_baseline"]

        site_impacts.append(
            {
                "site_id": sid,
                "tier": ss["tier"],
                "task_unit_count": ss["task_unit_count"],
                "total_demand_hours": fmt_decimal(b["total_demand_hours"]),
                "settlement_002_frozen_crosscheck_status": ss[
                    "settlement_002_frozen_crosscheck_status"
                ],
                "settlement_002_adjusted_14_repo_status": ss[
                    "settlement_002_adjusted_14_repo_status"
                ],
                "s3_crew_floor_hours": fmt_decimal(s3_floor),
                "baseline_s2_and_below_crew_hours": fmt_decimal(
                    b["s2_or_lower_crew_and_unallocated_hours"]
                ),
                "targeted_relief_added_humanoid_hours_per_week": fmt_decimal(targ_added),
                "full_relief_added_humanoid_hours_per_week": fmt_decimal(full_added),
                "duty_cycle_extension_minimum_added_hours_per_week": fmt_decimal(same_overflow),
                "active_4_inc_one_time_fab_hours": fmt_decimal(active_site_build_h),
                "baseline_r0": _scenario_site_snapshot_v5(b, baseline_row=b),
                "post_cap_inc_same_fleet": _scenario_site_snapshot_v5(
                    s, baseline_row=b, prior_freed=ZERO
                ),
                "post_cap_inc_targeted_fleet_relief": _scenario_site_snapshot_v5(
                    t, baseline_row=b, prior_freed=freed_same
                ),
                "post_cap_inc_full_fleet_relief": _scenario_site_snapshot_v5(
                    f, baseline_row=b, prior_freed=freed_targ
                ),
                "targeted_vs_full_capacity_charging_savings_kwh_per_week": fmt_decimal(
                    et["pocket_pal_targeted_vs_full_cap_savings_kwh_wk"]
                ),
                "targeted_vs_full_allocated_charging_savings_kwh_per_week": fmt_decimal(
                    et["pocket_pal_targeted_vs_full_alloc_savings_kwh_wk"]
                ),
                "saturation_transition": sat_transition,
                "notes": _site_impact_note_v5(
                    sid,
                    same_sat=same_sat,
                    same_overflow=same_overflow,
                    targ_added=targ_added,
                    targ_spare=t["humanoid_remaining_hours"],
                    full_displaced_fab=full_displaced_fab,
                    s3_floor=s3_floor,
                    freed_targ=freed_targ,
                ),
            }
        )

        per_site_payback.append(
            {
                "site_id": sid,
                "tier": ss["tier"],
                "one_time_fab_hours_basis": (
                    "optional_deep_space_kit_reference"
                    if sid == "deep-space-ship"
                    else (
                        "active_4_increment_roadmap"
                        if active_site_build_h > ZERO
                        else "none_excluded"
                    )
                ),
                "one_time_fab_hours": fmt_decimal(kit_h),
                "crew_hours_freed_same_fleet": fmt_decimal(freed_same),
                "crew_hours_freed_targeted_fleet_relief": fmt_decimal(freed_targ),
                "payback_weeks_equivalent_same_fleet": (
                    fmt_decimal(kit_h / freed_same) if (kit_h > ZERO and freed_same > ZERO) else None
                ),
                "payback_weeks_equivalent_targeted_fleet_relief": (
                    fmt_decimal(kit_h / freed_targ) if (kit_h > ZERO and freed_targ > ZERO) else None
                ),
            }
        )

        oce_cap = (
            DEEP_SPACE_OCE_FAB_CAPACITY_HOURS_PER_WEEK
            if sid == "deep-space-ship"
            else Decimal(rm_site["oce_fabrication_bay_weekly_capacity_hours"])
        )
        s005_fab = ss["fabrication_bay_hours"]
        rem_fab = oce_cap - s005_fab
        if rem_fab < ZERO:
            raise TaskContractError(
                f"site {sid!r} settlement-005 fab_bay_hours ({s005_fab}) exceeds OCE cap ({oce_cap})"
            )
        phase3_fab_by_site.append(
            {
                "site_id": sid,
                "oce_fab_weekly_capacity_hours": fmt_decimal(oce_cap),
                "settlement_005_phase3_allocated_fab_hours_per_week": fmt_decimal(s005_fab),
                "remaining_weekly_fab_headroom_hours": fmt_decimal(rem_fab),
                "one_time_active_4_inc_build_hours": fmt_decimal(active_site_build_h),
                "weeks_to_build_at_full_site_headroom": (
                    fmt_decimal(active_site_build_h / rem_fab)
                    if (active_site_build_h > ZERO and rem_fab > ZERO)
                    else None
                ),
            }
        )

    freed_same_pt = same_pt["crew_hours_freed_vs_baseline"]
    freed_targ_pt = targ_pt["crew_hours_freed_vs_baseline"]
    freed_full_pt = full_pt["crew_hours_freed_vs_baseline"]
    s005_total_fab_allocated = sum(
        (site_summary_by_id[sid]["fabrication_bay_hours"] for sid in declared_sites), ZERO
    )

    # 10. Dual settlement-002 robot surplus clearance (7/7 baseline sites clear adjusted surplus!)
    pinched_v4_by_site = {p["site_id"]: p for p in fleet_relief["pinched_sites"]}
    dual_sites: list[dict[str, Any]] = []
    frozen_exceeds_ids: list[str] = []
    adjusted_within_ids: list[str] = []
    adjusted_exceeds_ids: list[str] = []

    for sid in declared_sites:
        ss = site_summary_by_id[sid]
        alloc_hum = ss["humanoid_hours"]
        alloc_crew = ss["crew_hours"]
        frozen_status = ss["settlement_002_frozen_crosscheck_status"]
        adj_status = ss["settlement_002_adjusted_14_repo_status"]

        if sid not in PINNED_S002_DUAL_ROBOT_SURPLUS_BY_SITE:
            if frozen_status != "no_baseline" or adj_status != "no_baseline":
                raise TaskContractError(
                    f"non-s002 site {sid!r} expected no_baseline status, got {frozen_status!r}/{adj_status!r}"
                )
            dual_sites.append(
                {
                    "site_id": sid,
                    "tier": ss["tier"],
                    "allocated_humanoid_hours_per_week": fmt_decimal(alloc_hum),
                    "allocated_crew_hours_per_week": fmt_decimal(alloc_crew),
                    "frozen_robot_surplus_hours_per_week": None,
                    "frozen_crosscheck_status": frozen_status,
                    "pruned_s002_robot_demand_hours_per_week": None,
                    "pruned_s002_robot_repos": [],
                    "adjusted_14_repo_robot_surplus_hours_per_week": None,
                    "adjusted_14_repo_robot_margin_hours_per_week": None,
                    "adjusted_14_repo_status": adj_status,
                    "frozen_crew_surplus_hours_per_week": None,
                    "adjusted_14_repo_crew_surplus_hours_per_week": None,
                }
            )
            continue

        pin = PINNED_S002_DUAL_ROBOT_SURPLUS_BY_SITE[sid]
        frozen_rob = pin["frozen_robot_surplus_hours_per_week"]
        pruned_rob = pin["pruned_s002_robot_demand_hours_per_week"]
        adj_rob = frozen_rob + pruned_rob
        frozen_crew = pin["frozen_crew_surplus_hours_per_week"]
        adj_crew = frozen_crew + pin["pruned_s002_crew_demand_hours_per_week"]

        # Cross-verify earth-subsurface & orbital-station against frozen fleet-relief-analysis.json!
        if sid in pinched_v4_by_site:
            p4 = pinched_v4_by_site[sid]
            if Decimal(p4["settlement_002_net_robot_surplus_hours_per_week"]) != frozen_rob:
                raise TaskContractError(f"frozen robot surplus mismatch for {sid!r} vs fleet-relief-analysis.json")
            if Decimal(p4["settlement_002_other_repo_demand_breakdown_hours_per_week"]["organoid-phenotyping"]) != pruned_rob:
                raise TaskContractError(f"pruned organoid-phenotyping robot demand mismatch for {sid!r}")

        expected_frozen_exceeds = alloc_hum > frozen_rob
        expected_frozen_status = (
            "exceeds_settlement_002_surplus"
            if expected_frozen_exceeds
            else "within_settlement_002_surplus"
        )
        if frozen_status != expected_frozen_status:
            raise TaskContractError(
                f"site {sid!r} frozen status mismatch: CSV {frozen_status!r} vs computed {expected_frozen_status!r}"
            )
        expected_adj_exceeds = alloc_hum > adj_rob
        expected_adj_status = (
            "exceeds_active_14_repo_adjusted_surplus"
            if expected_adj_exceeds
            else "within_active_14_repo_adjusted_surplus"
        )
        if adj_status != expected_adj_status:
            raise TaskContractError(
                f"site {sid!r} adjusted 14-repo status mismatch: CSV {adj_status!r} vs computed {expected_adj_status!r}"
            )

        if expected_frozen_exceeds:
            frozen_exceeds_ids.append(sid)
        if expected_adj_exceeds:
            adjusted_exceeds_ids.append(sid)
        else:
            adjusted_within_ids.append(sid)

        dual_sites.append(
            {
                "site_id": sid,
                "tier": ss["tier"],
                "allocated_humanoid_hours_per_week": fmt_decimal(alloc_hum),
                "allocated_crew_hours_per_week": fmt_decimal(alloc_crew),
                "frozen_robot_surplus_hours_per_week": fmt_decimal(frozen_rob),
                "frozen_robot_margin_hours_per_week": fmt_decimal(frozen_rob - alloc_hum),
                "frozen_crosscheck_status": frozen_status,
                "pruned_s002_robot_demand_hours_per_week": fmt_decimal(pruned_rob),
                "pruned_s002_robot_repos": list(pin["pruned_s002_robot_repos"]),
                "adjusted_14_repo_robot_surplus_hours_per_week": fmt_decimal(adj_rob),
                "adjusted_14_repo_robot_margin_hours_per_week": fmt_decimal(adj_rob - alloc_hum),
                "adjusted_14_repo_status": adj_status,
                "frozen_crew_surplus_hours_per_week": fmt_decimal(frozen_crew),
                "adjusted_14_repo_crew_surplus_hours_per_week": fmt_decimal(adj_crew),
            }
        )

    dual_by_site = {row["site_id"]: row for row in dual_sites}
    dual_settlement_002_clearance: dict[str, Any] = {
        "baseline_site_count": len(PINNED_S002_DUAL_ROBOT_SURPLUS_BY_SITE),
        "no_baseline_site_count": len(declared_sites) - len(PINNED_S002_DUAL_ROBOT_SURPLUS_BY_SITE),
        "frozen_exceeds_count": len(frozen_exceeds_ids),
        "frozen_exceeds_site_ids": frozen_exceeds_ids,
        "adjusted_14_repo_within_count": len(adjusted_within_ids),
        "adjusted_14_repo_exceeds_count": len(adjusted_exceeds_ids),
        "all_7_baseline_sites_clear_adjusted_surplus": (
            len(adjusted_within_ids) == 7 and len(adjusted_exceeds_ids) == 0
        ),
        "formerly_pinched_sites_spotlight": [
            {
                "site_id": sid,
                "allocated_humanoid_hours_per_week": dual_by_site[sid][
                    "allocated_humanoid_hours_per_week"
                ],
                "frozen_robot_surplus_hours_per_week": dual_by_site[sid][
                    "frozen_robot_surplus_hours_per_week"
                ],
                "frozen_crosscheck_status": dual_by_site[sid]["frozen_crosscheck_status"],
                "pruned_organoid_phenotyping_robot_demand_hours_per_week": dual_by_site[sid][
                    "pruned_s002_robot_demand_hours_per_week"
                ],
                "adjusted_14_repo_robot_surplus_hours_per_week": dual_by_site[sid][
                    "adjusted_14_repo_robot_surplus_hours_per_week"
                ],
                "adjusted_14_repo_robot_margin_hours_per_week": dual_by_site[sid][
                    "adjusted_14_repo_robot_margin_hours_per_week"
                ],
                "adjusted_14_repo_status": dual_by_site[sid]["adjusted_14_repo_status"],
            }
            for sid in ("earth-subsurface", "orbital-station")
        ],
        "by_site": dual_sites,
        "note": (
            "Adding back frozen settlement-002 robot demand from pruned organoid-phenotyping "
            "(9.625 h/wk on earth-subsurface; 4.8125 h/wk on moon/mars/underwater/orbital/sky-island) "
            "without mutating examples/settlement-002/* clears both informational pinch points: "
            "earth-subsurface (24.75 vs 34.206718 h/wk, +9.456718 margin) and orbital-station "
            "(14 vs 18.031972 h/wk, +4.031972 margin), bringing 7/7 baseline sites within "
            "active_14_repo_adjusted_surplus."
        ),
    }

    document: dict[str, Any] = {
        "schema": TARGETED_FLEET_RELIEF_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "platform_id": profile["id"],
        "platform_stage": profile["stage"],
        "generated_by": DEFAULT_GENERATED_BY_TARGETED_RELIEF,
        "disclaimer": (
            "AI-assisted personal hobby and learning Phase 4.2 targeted fleet-relief, "
            "orbital-station closure, cross-class displacement, and 4-increment CAP-INC "
            "payback analysis for settlement-005 (humanoid-robotics). Quantifies the frozen "
            "Phase 3 14-active-repo allocation from habitat-resource-sandbox "
            "(commit 77cce813e8e77cc1556fadc1c169bbdbab8464cf, allocation.json SHA-256 "
            "9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178) against frozen "
            "settlement-002..004 artifacts. ALL scenarios, fleet-relief options, duty-cycle "
            "bounds, radiator thermal deltas, and simulated payback ratios (301 / 219.5 = "
            "1.371298 weeks equivalent once fabricated and verified) are strictly synthetic R0 "
            "bookkeeping excluding unmodeled R1-R5 qualification, bench/contact testing, "
            "hardware/feedstock masses, shared-bus electrical generation expansion, and "
            "bio-containment certification. readiness=R0, simulation_only=true, "
            "counterfactual_simulation_only=true, physical_operation_authorized=false, "
            "sterile_fluid_path=false, manufacturing_release=false, fabrication_release=false, "
            "eligible_for_fabrication=false, physical_flight_ready=false, "
            "habitability_assessed=false, sustainability=not_assessed, and BG-001..015 "
            "remain UNRESOLVED."
        ),
        "boundaries": {
            "bg_gates_status": "UNRESOLVED",
            "checked_poses": 0,
            "consumable_mass_kg_imputed": False,
            "counterfactual_simulation_only": True,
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
            "sterile_fluid_path_verified": False,
            "sustainability": "not_assessed",
            "synthetic": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
        },
        "source_inputs": {
            "hub_repo": HUB_REPO,
            "hub_allocation_commit": HUB_ALLOCATION_V5_COMMIT,
            "hub_allocation_commit_short": HUB_ALLOCATION_V5_COMMIT_SHORT,
            "hub_allocation_json_pin": {
                "path": "examples/settlement-005/allocation/allocation.json",
                "bytes": PINNED_HUB_ALLOCATION_V5_JSON_BYTES,
                "sha256": PINNED_HUB_ALLOCATION_V5_JSON_SHA256,
                "vendored_locally": False,
                "note": (
                    "Pinned upstream Phase 3 allocation; compact CSV exports are vendored "
                    "byte-exact under examples/settlement-005/allocation/ for 100% offline "
                    "deterministic verification inside humanoid-robotics."
                ),
            },
            "counterfactual_cap_inc_csv": {
                "path": DEFAULT_COUNTERFACTUAL_V5_CSV_RELPATH,
                "bytes": len(cf_raw),
                "sha256": cf_sha,
            },
            "energy_thermal_overlay_csv": {
                "path": DEFAULT_ENERGY_THERMAL_V5_CSV_RELPATH,
                "bytes": len(et_raw),
                "sha256": et_sha,
            },
            "site_summary_csv": {
                "path": DEFAULT_SITE_SUMMARY_V5_CSV_RELPATH,
                "bytes": len(summary_raw),
                "sha256": summary_sha,
            },
            "humanoid_skill_gaps_csv": {
                "path": DEFAULT_HUMANOID_SKILL_GAPS_V5_CSV_RELPATH,
                "bytes": len(gaps_raw),
                "sha256": gaps_sha,
            },
            "scenario_json": {
                "path": DEFAULT_SCENARIO_V5_RELPATH,
                "bytes": scenario_bytes,
                "sha256": scenario_sha,
            },
            "operations_contribution_json": {
                "path": DEFAULT_OPERATIONS_CONTRIBUTION_V5_RELPATH,
                "bytes": contrib_bytes,
                "sha256": contrib_sha,
            },
            "settlement_004_cap_inc_impact_json": {
                "path": DEFAULT_CAP_INC_IMPACT_RELPATH,
                "bytes": s4_impact_bytes,
                "sha256": s4_impact_sha,
            },
            "settlement_004_fleet_relief_analysis_json": {
                "path": DEFAULT_FLEET_RELIEF_RELPATH,
                "bytes": relief_bytes,
                "sha256": relief_sha,
            },
            "settlement_003_capability_roadmap_json": {
                "path": DEFAULT_CAPABILITY_ROADMAP_RELPATH,
                "bytes": roadmap_bytes,
                "sha256": roadmap_sha,
            },
            "settlement_002_spares_requests_json": {
                "path": DEFAULT_SPARES_LEDGER_RELPATH,
                "bytes": spares_bytes,
                "sha256": spares_sha,
            },
            "deep_space_ship_ledgers_v2_pin": {
                "hub_repo": HUB_REPO,
                "path": "examples/settlement-004/deep-space-ship-ledgers-v2.json",
                "sha256": PINNED_DEEP_SPACE_LEDGERS_SHA256,
            },
        },
        "portfolio_relief_comparison": {
            "portfolio_scenarios": portfolio_scenarios,
            "same_fleet_saturated_sites_summary": {
                "saturated_site_count": len(same_sat_sites),
                "saturated_site_ids": list(same_sat_sites),
                "unsaturated_site_ids": [
                    sid for sid in declared_sites if sid not in same_sat_sites
                ],
                "total_residual_s2_overflow_hours": fmt_decimal(same_overflow_total),
                "settlement_004_saturated_site_count_comparison": 6,
                "settlement_004_same_fleet_overflow_hours_comparison": "111.30749",
                "by_site": same_saturated_site_rows,
            },
            "targeted_vs_full_relief_comparison": {
                "targeted_relief_sites": list(EXPECTED_V5_SAME_FLEET_SATURATED_SITES),
                "targeted_added_capacity_hours_per_week": fmt_decimal(targ_added_h),
                "targeted_added_capacity_charging_kwh_per_week": fmt_decimal(targ_added_kwh),
                "targeted_allocated_charging_kwh_per_week": fmt_decimal(
                    targ_pt["pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "targeted_saturated_site_count": 0,
                "targeted_residual_s2_overflow_hours": "0",
                "targeted_reaches_exact_s3_floor": True,
                "targeted_crew_hours": fmt_decimal(targ_pt["crew_hours"]),
                "targeted_crew_hours_freed": fmt_decimal(freed_targ_pt),
                "full_added_capacity_hours_per_week": fmt_decimal(full_added_h),
                "full_added_capacity_charging_kwh_per_week": fmt_decimal(full_added_kwh),
                "full_allocated_charging_kwh_per_week": fmt_decimal(
                    full_pt["pocket_pal_allocated_charging_kwh_per_week"]
                ),
                "full_saturated_site_count": 0,
                "full_residual_s2_overflow_hours": "0",
                "full_crew_hours_freed": fmt_decimal(freed_full_pt),
                "additional_crew_hours_freed_by_full_over_targeted": fmt_decimal(
                    freed_full_pt - freed_targ_pt
                ),
                "capacity_hours_saved_per_week": fmt_decimal(cap_hours_saved),
                "capacity_charging_savings_kwh_per_week": fmt_decimal(cap_kwh_saved),
                "capacity_charging_savings_kwh_per_day": fmt_decimal(cap_kwh_saved / SEVEN),
                "capacity_charging_savings_fraction": fmt_decimal(cap_savings_frac),
                "capacity_charging_savings_percent": fmt_decimal(cap_savings_pct),
                "allocated_charging_savings_kwh_per_week": fmt_decimal(alloc_kwh_saved),
                "allocated_charging_savings_kwh_per_day": fmt_decimal(alloc_kwh_saved / SEVEN),
                "targeted_option_b_recurring_spares_fab_by_site": targeted_option_b_spares_rows,
            },
            "duty_cycle_extension_bound": duty_cycle_extension_bound,
        },
        "site_impacts": site_impacts,
        "orbital_station_closure_analysis": orbital_station_closure_analysis,
        "cross_class_displacement_and_least_displacement_check": cross_class_displacement,
        "active_4_increment_cap_inc_and_payback": {
            "status": "synthetic_r0_bookkeeping_only",
            "settlement_004_unique_s2_ceiling_hours": s4_impact[
                "gap_evolution_and_cap_inc_mapping"
            ]["settlement_004_unique_s2_ceiling_hours"],
            "settlement_005_unique_s2_ceiling_hours": fmt_decimal(unique_s2_ceiling),
            "settlement_005_non_disjoint_skill_sum_hours": fmt_decimal(non_disjoint_gap_sum),
            "settlement_005_multi_skill_overlap_hours": fmt_decimal(overlap_total),
            "settlement_005_s3_crew_floor_hours": fmt_decimal(portfolio_s3_floor),
            "overlapping_multi_skill_tasks": [
                {
                    "task_id": entry["task_id"],
                    "missing_skills": list(entry["missing_skills"]),
                    "increment_ids": list(entry["increment_ids"]),
                    "site_count": entry["site_count"],
                    "overlap_hours_per_week": fmt_decimal(entry["overlap_hours_per_week"]),
                    "note": entry["note"],
                }
                for entry in SETTLEMENT_005_OVERLAPPING_MULTI_SKILL_TASKS
            ],
            "active_ranked_increments": active_ranked_increments,
            "retired_or_excluded_increments": retired_excluded_increments,
            "one_time_oce_fab_build_hours_settlement_003_6_inc_reference": fmt_decimal(
                s003_total_build_h
            ),
            "retired_cap_inc_06_fab_hours_removed": fmt_decimal(retired_fab_h_removed),
            "one_time_oce_fab_build_hours_active_4_inc_7_roadmap_sites": fmt_decimal(
                active_7_site_build_h
            ),
            "deep_space_ship_optional_kit_fab_hours_reference": fmt_decimal(deep_space_kit_h),
            "deep_space_ship_applicable_increment_ids": deep_space_inc_ids,
            "extended_8_site_fab_build_hours_with_deep_space_kit": fmt_decimal(
                extended_8_site_build_h
            ),
            "portfolio_crew_hours_freed_per_week_same_fleet": fmt_decimal(freed_same_pt),
            "portfolio_crew_hours_freed_per_week_targeted_fleet_relief": fmt_decimal(freed_targ_pt),
            "portfolio_crew_hours_freed_per_week_full_fleet_relief": fmt_decimal(freed_full_pt),
            "simulated_payback_weeks_equivalent_same_fleet": fmt_decimal(
                active_7_site_build_h / freed_same_pt
            ),
            "simulated_payback_weeks_equivalent_targeted_fleet_relief": fmt_decimal(
                active_7_site_build_h / freed_targ_pt
            ),
            "simulated_payback_weeks_equivalent_full_fleet_relief": fmt_decimal(
                active_7_site_build_h / freed_full_pt
            ),
            "simulated_payback_weeks_equivalent_duty_cycle_bound": fmt_decimal(
                active_7_site_build_h / unique_s2_ceiling
            ),
            "simulated_payback_weeks_equivalent_extended_8_site_targeted": fmt_decimal(
                extended_8_site_build_h / freed_targ_pt
            ),
            "simulated_payback_weeks_equivalent_extended_8_site_same_fleet": fmt_decimal(
                extended_8_site_build_h / freed_same_pt
            ),
            "per_site_single_habitat_payback": per_site_payback,
            "oce_fab_handoff": {
                "target_repo": "open-construction-equipment",
                "handoff_status": "simulation_only_r0_non_authorizing",
                "readiness": HUMANOID_READINESS,
                "simulation_only": True,
                "counterfactual_simulation_only": True,
                "physical_operation_authorized": False,
                "sterile_fluid_path": False,
                "manufacturing_release": False,
                "fabrication_release": False,
                "eligible_for_fabrication": False,
                "part_mass_kg": None,
                "part_mass_status": "not_assessed",
                "consumable_mass_kg": None,
                "consumable_mass_status": "not_assessed",
                "by_process_hours_across_7_roadmap_sites": {
                    k: fmt_decimal(v) for k, v in sorted(by_proc_4_inc.items())
                },
                "by_oce_slot_category_hours_across_7_roadmap_sites": {
                    k: fmt_decimal(v) for k, v in sorted(by_slot_4_inc.items())
                },
                "oce_schedule_slot_reference": {
                    "bay_fab_01_weekly_hours_per_active_site": fmt_decimal(
                        OCE_BAY_FAB_01_WEEKLY_HOURS
                    ),
                    "wo_rob_001_robotics_bay_weekly_hours_per_active_site": fmt_decimal(
                        OCE_WO_ROB_001_WEEKLY_HOURS
                    ),
                    "wo_rob_002_robotics_bay_maint_weekly_hours_per_active_site": fmt_decimal(
                        OCE_WO_ROB_002_WEEKLY_HOURS
                    ),
                },
                "settlement_005_total_phase3_allocated_fab_hours_per_week": fmt_decimal(
                    s005_total_fab_allocated
                ),
                "settlement_005_phase3_fab_headroom_by_site": phase3_fab_by_site,
            },
            "caveats": [
                (
                    "Synthetic R0 bookkeeping only: 301 / 219.5 = 1.371298 weeks equivalent "
                    "(targeted & full relief; 1.538226 wk at same fleet; 1.576310 wk = 346 / 219.5 "
                    "including optional 45 h deep-space-ship kit) measures workshop build hours "
                    "divided by modeled weekly crew hours freed ONLY AFTER end-effectors and "
                    "targeted relief units are fabricated, integrated, and verified."
                ),
                (
                    "Excludes unmodeled R1-R5 qualification, engineering, and testing effort: "
                    "whole-body contact/reach simulation (checked_poses == 0), benchtop force/"
                    "leak/E-stop verification, reliability growth, and human-authority sign-off "
                    "on BG-001..015 (all UNRESOLVED)."
                ),
                (
                    "Excludes unmodeled hardware, feedstock, tooling, and consumable masses "
                    "(part_mass_kg=null, consumable_mass_kg=null, not_assessed) as well as "
                    "shared electrical bus charging expansion (+210 kWh/wk targeted across Moon/"
                    "Mars/Orbital; +47.639986 kWh/wk analytical duty-cycle bound) and recurring "
                    "wear-part spares fabrication for added units."
                ),
                (
                    "CAP-INC-02 (liquid_handling) remains strictly non-sterile "
                    "(sterile_fluid_path=false); retired organoid-phenotyping CAP-INC-04 and "
                    "CAP-INC-06 (72 h sterile_technique) are excluded from the 301 h active build."
                ),
                (
                    "Comparative-site aggregation caveat: the 301 h (7-site) and 346 h (8-site) "
                    "totals aggregate comparative alternative habitats that are not concurrent "
                    "multi-planet deployments; single-habitat equivalents range from 1.139241 wk "
                    "(earth-subsurface: 45 / 39.5) to 2 wk (orbital-station: 45 / 22.5), plus "
                    "3 wk optional kit reference on deep-space-ship (45 / 15)."
                ),
            ],
        },
        "dual_settlement_002_robot_surplus_clearance": dual_settlement_002_clearance,
        "gates": [
            (
                "BG-001..015 remain UNRESOLVED (human authority required; "
                "construction_authorized=false, physical_operation_authorized=false)."
            ),
            (
                "Sustainability remains not_assessed across all 9 settlement-005 sites; "
                "fabricated part masses and workshop consumables remain null (not_assessed)."
            ),
            (
                "All counterfactual scenarios (baseline_r0, post_cap_inc_same_fleet, "
                "post_cap_inc_targeted_fleet_relief, post_cap_inc_full_fleet_relief), "
                "duty_cycle_extension_bound, and active 4-increment CAP-INC kits remain strictly "
                "at readiness=R0, simulation_only=true, counterfactual_simulation_only=true, "
                "physical_operation_authorized=false, sterile_fluid_path=false, "
                "manufacturing_release=false, fabrication_release=false, "
                "eligible_for_fabrication=false, and human_review_required=true."
            ),
            (
                "orbital-station closure under 2 anchored microgravity units (36.5/42 h/wk, "
                "5.5 h/wk spare) and deep-space-ship remain at physical_flight_ready=false "
                "and habitability_assessed=false; Ledger 1 radiator area deltas (+0.734009 m^2 "
                "@ 50 K / +0.947761 m^2 @ 200 K) are read-only synthetic thermal bookkeeping."
            ),
            (
                "OCE fab handoff is strictly simulation-only R0 planning context and grants "
                "zero fabrication release or construction authority."
            ),
            (
                "Owner review and approval of synthetic settlement-005 targeted fleet-relief, "
                "orbital-station closure, displacement, and payback analysis pending "
                "(AI-assisted personal hobby and learning prototype)."
            ),
        ],
    }

    errors = validate_targeted_fleet_relief_and_orbital_closure(document)
    if errors:
        raise TaskContractError(
            "built invalid settlement-005 targeted fleet-relief & orbital closure document: "
            + "; ".join(errors)
        )
    # Smoke-check canonical JSON serialization via vendored settlement_005_contract.canonical_json
    _ = canonical_json(document)
    return document


__all__ = [
    "ACTIVE_V5_CAP_INC_SKILLS",
    "COUNTERFACTUAL_V5_CSV_COLUMNS",
    "COUNTERFACTUAL_V5_SCENARIO_ORDER",
    "DEFAULT_COUNTERFACTUAL_V5_CSV_RELPATH",
    "DEFAULT_ENERGY_THERMAL_V5_CSV_RELPATH",
    "DEFAULT_HUMANOID_SKILL_GAPS_V5_CSV_RELPATH",
    "DEFAULT_SITE_SUMMARY_V5_CSV_RELPATH",
    "DEFAULT_TARGETED_FLEET_RELIEF_RELPATH",
    "ENERGY_THERMAL_V5_CSV_COLUMNS",
    "EXPECTED_V5_SAME_FLEET_SATURATED_SITES",
    "HUB_ALLOCATION_V5_COMMIT",
    "HUB_ALLOCATION_V5_COMMIT_SHORT",
    "LEDGER_1_RADIATOR_EMISSIVITY",
    "LEDGER_1_RADIATOR_TEMP_K",
    "PINNED_COUNTERFACTUAL_V5_CSV_BYTES",
    "PINNED_COUNTERFACTUAL_V5_CSV_SHA256",
    "PINNED_ENERGY_THERMAL_V5_CSV_BYTES",
    "PINNED_ENERGY_THERMAL_V5_CSV_SHA256",
    "PINNED_HUB_ALLOCATION_V5_JSON_BYTES",
    "PINNED_HUB_ALLOCATION_V5_JSON_SHA256",
    "PINNED_HUMANOID_SKILL_GAPS_V5_CSV_BYTES",
    "PINNED_HUMANOID_SKILL_GAPS_V5_CSV_SHA256",
    "PINNED_SITE_SUMMARY_V5_CSV_BYTES",
    "PINNED_SITE_SUMMARY_V5_CSV_SHA256",
    "PORTFOLIO_V5_ACTIVE_4_INC_7_SITE_FAB_HOURS",
    "PORTFOLIO_V5_DEEP_SPACE_KIT_FAB_HOURS",
    "PORTFOLIO_V5_EXTENDED_8_SITE_FAB_HOURS",
    "PORTFOLIO_V5_S3_FLOOR_HOURS_PER_WEEK",
    "PORTFOLIO_V5_UNIQUE_S2_CEILING_HOURS_PER_WEEK",
    "RETIRED_V5_CAP_INC_SKILLS",
    "SITE_SUMMARY_V5_CSV_COLUMNS",
    "STEFAN_BOLTZMANN_SIGMA",
    "TARGETED_FLEET_RELIEF_SCHEMA",
    "build_targeted_fleet_relief_and_orbital_closure",
    "validate_targeted_fleet_relief_and_orbital_closure",
]
