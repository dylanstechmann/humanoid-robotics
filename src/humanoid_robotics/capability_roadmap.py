"""Settlement-003 humanoid capability gap roadmap emitter (`humanoid-capability-roadmap/1`).

AI-assisted personal hobby and learning prototype. Consumes the frozen Phase 3
allocation outputs vendored from ``habitat-resource-sandbox`` (commit
``00508c63``) — ``examples/settlement-003/allocation/humanoid-gaps.csv`` and
``examples/settlement-003/allocation/site-summary.csv`` — together with
``examples/settlement-003/scenario.json``,
``examples/settlement-003/operations-contribution.json``,
``examples/settlement-002/spares-requests.json``, and
``robots/pocket-pal/profile.json``.

Turns all 6 ranked Phase 3 humanoid skill gaps into ordered proposed capability
increments (``CAP-INC-01``..``CAP-INC-06``) coupled to
``open-construction-equipment``'s weekly ``fabrication_bay`` schedule and
``spares-requests.json`` recurring wear-part demand.

All proposed increments stay strictly at ``readiness: "R0"``,
``simulation_only: true``, ``physical_operation_authorized: false``,
``human_review_required: true``, ``manufacturing_release: false``,
``fabrication_release: false``, ``eligible_for_fabrication: false``, and
``sterile_fluid_path: false``. ``BG-001..015`` remain UNRESOLVED,
``sustainability`` remains ``not_assessed``, part/consumable masses remain
``null`` (``not_assessed``), and ``deep-space-ship`` remains
``exploratory_deferred``.
"""

from __future__ import annotations

import csv
from decimal import Decimal
import io
from pathlib import Path
from typing import Any

from .operating_cycles import CANONICAL_GATE_IDS
from .settlement import (
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _load_json_object,
)
from .settlement_003 import (
    DEFAULT_OPERATIONS_CONTRIBUTION_RELPATH,
    DEFAULT_PROFILE_RELPATH,
    DEFAULT_SCENARIO_V3_RELPATH,
    HUMANOID_READINESS,
    _extract_spares_fabrication_hours_per_week,
    _validate_pocket_pal_profile,
)
from .settlement_multisite import DEFAULT_SPARES_LEDGER_RELPATH
from .settlement_operations import (
    OperationsError,
    SCENARIO_ID as EXPECTED_SCENARIO_V3_ID,
    SCENARIO_SCHEMA as SCENARIO_V3_SCHEMA,
    canonical_json,
    fmt_decimal,
    load_scenario,
    parse_nonneg_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .task import TaskContractError

ROADMAP_SCHEMA = "humanoid-capability-roadmap/1"
HUB_REPO = "habitat-resource-sandbox"
HUB_ALLOCATION_COMMIT = "00508c63"

DEFAULT_HUMANOID_GAPS_CSV_RELPATH = "examples/settlement-003/allocation/humanoid-gaps.csv"
DEFAULT_SITE_SUMMARY_CSV_RELPATH = "examples/settlement-003/allocation/site-summary.csv"
DEFAULT_CAPABILITY_ROADMAP_RELPATH = "examples/settlement-003/capability-roadmap.json"

DEFAULT_GENERATED_BY_ROADMAP = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-capability-roadmap "
    "--out examples/settlement-003/capability-roadmap.json"
)

PINNED_HUMANOID_GAPS_CSV_BYTES = 2770
PINNED_HUMANOID_GAPS_CSV_SHA256 = (
    "da9fdaae2195b0ce57226c4e484b043a212aa7acfdc6830b1498e79aae0b6605"
)
PINNED_SITE_SUMMARY_CSV_BYTES = 1371
PINNED_SITE_SUMMARY_CSV_SHA256 = (
    "5d8506448738a1e22b480001dc7b0a85fac595ae87d881731caa9fc5fa060d74"
)
PINNED_OPERATIONS_CONTRIBUTION_BYTES = 14485
PINNED_OPERATIONS_CONTRIBUTION_SHA256 = (
    "6fa4d5221a02deea49f2bac3296798a40f910b4d008e919510c3b81d57607be3"
)

GAPS_CSV_COLUMNS: tuple[str, ...] = (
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
SITE_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "site_id",
    "tier",
    "task_unit_count",
    "total_demand_hours",
    "automated_hours",
    "crew_hours",
    "unallocated_hours",
    "automation_fraction",
    "crew_class_hours",
    "humanoid_hours",
    "drone_hours",
    "construction_equipment_hours",
    "fabrication_bay_hours",
    "software_agent_hours",
    "settlement_002_crosscheck_status",
)

ALLOWED_PART_PROCESSES = frozenset(
    {"additive_fabrication", "machining_welding", "software_only"}
)
ALLOWED_OCE_SLOT_CATEGORIES = frozenset(
    {
        "humanoid_wear_parts_and_brackets",
        "scrubber_and_pump_brackets",
        "hydroponic_and_irrigation_fixtures",
        "drone_airframe_and_mount_spares",
        "none_software_boundary",
    }
)

ZERO = Decimal("0")

# Phase 3 unique <= S2_human_in_loop crew + unallocated workload ceiling across
# all 9 settlement-003 sites (from habitat-resource-sandbox commit 00508c63).
PHASE_3_UNIQUE_S2_AND_BELOW_HOURS_PER_WEEK = Decimal("330.1875")

# Tasks in humanoid-gaps.csv missing MORE than one humanoid skill (each appears
# in two rows of humanoid-gaps.csv, accounting for the exact 45 h/wk difference
# between the 375.1875 h/wk non-disjoint row sum and the 330.1875 h/wk ceiling).
OVERLAPPING_MULTI_SKILL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "organoid-oxygen-lab:perfusion-oxygen-boundary-setup",
        "missing_skills": ("instrument_operation", "liquid_handling"),
        "increment_ids": ("CAP-INC-01", "CAP-INC-02"),
        "site_count": 6,
        "overlap_hours_per_week": Decimal("24"),
        "note": (
            "Requires BOTH CAP-INC-01 (instrument_operation) and CAP-INC-02 "
            "(liquid_handling) before this 24 h/wk (4 h/wk x 6 enclosed sites) "
            "perfusion-boundary task can move off crew; acquiring only one "
            "increment unlocks 0 h/wk of this task."
        ),
    },
    {
        "task_id": "organoid-phenotyping:culture-media-exchange",
        "missing_skills": ("liquid_handling", "sterile_technique"),
        "increment_ids": ("CAP-INC-02", "CAP-INC-06"),
        "site_count": 6,
        "overlap_hours_per_week": Decimal("21"),
        "note": (
            "Requires BOTH CAP-INC-02 (liquid_handling) and CAP-INC-06 "
            "(sterile_technique) before this 21 h/wk (3.5 h/wk x 6 enclosed "
            "sites) media-exchange task can move off crew; CAP-INC-06 alone "
            "unlocks 0 h/wk without CAP-INC-02, and both remain blocked behind "
            "sterile bio-containment governance (sterile_fluid_path=false)."
        ),
    },
)

# Reference weekly fabrication_bay capacity profiles aligned with
# open-construction-equipment examples/settlement-002/fab-schedule.json and
# examples/settlement-003/operations-contribution.json (read-only cross-repo ref).
OCE_BAY_FAB_01_WEEKLY_HOURS = Decimal("17.5")
OCE_WO_ROB_001_WEEKLY_HOURS = Decimal("5.25")
OCE_WO_ROB_002_WEEKLY_HOURS = Decimal("3.5")

OCE_SITE_FAB_PROFILES: dict[str, dict[str, Any]] = {
    "earth-subsurface": {
        "profile_id": "open-construction-equipment:fabrication-bay-earth-terrestrial",
        "weekly_capacity_hours": Decimal("35"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": True,
    },
    "earth-surface-rural-florida": {
        "profile_id": "open-construction-equipment:fabrication-bay-earth-terrestrial",
        "weekly_capacity_hours": Decimal("35"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": False,
    },
    "moon-subsurface": {
        "profile_id": "open-construction-equipment:fabrication-bay-moon-subsurface",
        "weekly_capacity_hours": Decimal("42"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": True,
    },
    "mars-subsurface": {
        "profile_id": "open-construction-equipment:fabrication-bay-mars-subsurface",
        "weekly_capacity_hours": Decimal("40.25"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": True,
    },
    "earth-underwater": {
        "profile_id": "open-construction-equipment:fabrication-bay-compact-indoor",
        "weekly_capacity_hours": Decimal("29.75"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": True,
    },
    "orbital-station": {
        "profile_id": "open-construction-equipment:fabrication-bay-compact-indoor",
        "weekly_capacity_hours": Decimal("29.75"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": True,
    },
    "sky-island": {
        "profile_id": "open-construction-equipment:fabrication-bay-compact-indoor",
        "weekly_capacity_hours": Decimal("29.75"),
        "wo_rob_001_weekly_hours": OCE_WO_ROB_001_WEEKLY_HOURS,
        "has_local_fab_bay": True,
        "local_spares_in_s2_ledger": True,
    },
    "satellite-platform": {
        "profile_id": "none_no_local_fabrication_bay",
        "weekly_capacity_hours": ZERO,
        "wo_rob_001_weekly_hours": ZERO,
        "has_local_fab_bay": False,
        "local_spares_in_s2_ledger": False,
    },
    "deep-space-ship": {
        "profile_id": "none_exploratory_deferred",
        "weekly_capacity_hours": ZERO,
        "wo_rob_001_weekly_hours": ZERO,
        "has_local_fab_bay": False,
        "local_spares_in_s2_ledger": False,
    },
}

# Proposed R0 capability increments keyed by target skill_id.
# Part fabrication-bay hour estimates are synthetic declared assumptions aligned
# with OCE fab-schedule.json slot categories and spares-requests.json baselines.
CAPABILITY_INCREMENT_SPECS: dict[str, dict[str, Any]] = {
    "instrument_operation": {
        "increment_id": "CAP-INC-01",
        "expected_rank": 1,
        "title": "Optical, microscope, and sensor alignment & calibration probe end-effector",
        "summary": (
            "Conceptual quick-change wrist probe and optical registration fixtures "
            "for supervised brightfield organoid/bioprint imaging setup, perfusion "
            "flow/pressure sensor calibration, atmosphere-leak and thermal-loop "
            "diagnostic checks, and drone preflight sensor alignment."
        ),
        "multi_skill_overlap_note": (
            "Overlaps by 24 h/wk with CAP-INC-02 (liquid_handling) on "
            "organoid-oxygen-lab:perfusion-oxygen-boundary-setup (4 h/wk x 6 enclosed "
            "sites). Completing CAP-INC-01 alone unlocks 128.1875 h/wk across the "
            "other 7 single-gap tasks (habitat-resource-sandbox:thermal-loop-servicing "
            "also requires machine_maintenance, which Pocket Pal already maps at R0); "
            "the remaining 24 h/wk unlocks only once CAP-INC-02 is also delivered. "
            "Do not sum 152.1875 h/wk naively with CAP-INC-02."
        ),
        "parts": (
            {
                "part_id": "CAP01-PART-01",
                "description": (
                    "Quick-change wrist kinematic mount and datum-alignment collar "
                    "for diagnostic and calibration probes"
                ),
                "process": "machining_welding",
                "oce_fab_schedule_slot_category": "humanoid_wear_parts_and_brackets",
                "fabrication_bay_hours_per_unit": Decimal("3"),
                "units_per_site": 2,
            },
            {
                "part_id": "CAP01-PART-02",
                "description": (
                    "Optical microscope stage-indexing cradle and brightfield "
                    "cassette registration jig"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "humanoid_wear_parts_and_brackets",
                "fabrication_bay_hours_per_unit": Decimal("2.5"),
                "units_per_site": 2,
            },
            {
                "part_id": "CAP01-PART-03",
                "description": (
                    "Atmosphere leak-detector wand, thermal probe, and preflight "
                    "airframe sensor calibration dock shroud"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "drone_airframe_and_mount_spares",
                "fabrication_bay_hours_per_unit": Decimal("1.5"),
                "units_per_site": 2,
            },
        ),
        "governance_and_safety_notes": (
            "Remains strictly R0 / digital_concept; no diagnostic calibration authority, "
            "microscope qualification, or airframe flight-readiness sign-off is claimed.",
            "5 of 8 tasks are longevity-linked (bioprinting-workbench, open-perfusion-rig, "
            "organoid-oxygen-lab, organoid-phenotyping); all imaging and calibration steps "
            "remain simulation-only and human-in-the-loop (<= S2_human_in_loop).",
            "Part masses remain null (not_assessed); fabrication_release=false and "
            "eligible_for_fabrication=false pending Stage 1-4 qualification and BG-001..015.",
        ),
        "stage_prerequisites": (
            "Stage 1: whole-body contact/reach simulation in machine-cad-agent (checked_poses > 0)",
            "Stage 2: calibrated wrist force/torque & optical-alignment bench evidence",
            "Stage 3: versioned BOM, measured mass/stopping/fault-response, fabrication release",
            "Stage 4: human-authority sign-off on BG-001..015 and site-specific S2 supervision",
        ),
    },
    "liquid_handling": {
        "increment_id": "CAP-INC-02",
        "expected_rank": 2,
        "title": "Closed inert-pipette dosing manifold & peristaltic coupler end-effector",
        "summary": (
            "Conceptual closed-loop metered fluid-transfer manifold and dripless "
            "peristaltic quick-disconnect coupler supporting habitat water-loop "
            "servicing, perfusion oxygen-boundary priming, and supervised media "
            "transfer actuation (with sterile_fluid_path=false until independently verified)."
        ),
        "multi_skill_overlap_note": (
            "High multi-skill overlap (45 of 81 h/wk): only 36 h/wk "
            "(habitat-resource-sandbox:water-loop-maintenance, 6 h/wk x 6 sites, where "
            "Pocket Pal already maps machine_maintenance at R0) unlocks standalone. "
            "The other 45 h/wk overlaps with CAP-INC-01 (24 h/wk on "
            "organoid-oxygen-lab:perfusion-oxygen-boundary-setup) and CAP-INC-06 "
            "(21 h/wk on organoid-phenotyping:culture-media-exchange). Delivering "
            "CAP-INC-02 after CAP-INC-01 adds 60 h/wk net unique hours (36 + 24); "
            "the remaining 21 h/wk requires CAP-INC-06 as well."
        ),
        "parts": (
            {
                "part_id": "CAP02-PART-01",
                "description": (
                    "Machined peristaltic pump-head coupler block and dripless "
                    "quick-disconnect manifold receiver"
                ),
                "process": "machining_welding",
                "oce_fab_schedule_slot_category": "scrubber_and_pump_brackets",
                "fabrication_bay_hours_per_unit": Decimal("3.5"),
                "units_per_site": 2,
            },
            {
                "part_id": "CAP02-PART-02",
                "description": (
                    "Closed inert-fluid dosing manifold carriage and motorized "
                    "pipette/syringe actuator housing"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "humanoid_wear_parts_and_brackets",
                "fabrication_bay_hours_per_unit": Decimal("2.5"),
                "units_per_site": 2,
            },
            {
                "part_id": "CAP02-PART-03",
                "description": (
                    "Spill-containment drip tray, tubing strain-relief clips, and "
                    "calibration-beaker bench nest"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "humanoid_wear_parts_and_brackets",
                "fabrication_bay_hours_per_unit": Decimal("1"),
                "units_per_site": 2,
            },
        ),
        "governance_and_safety_notes": (
            "sterile_fluid_path=false: conceptual mechanical coupler covers inert "
            "metered fluid actuation only and makes no biological, wet-lab protocol, "
            "potable-water certification, or clinical dosing claim.",
            "2 of 3 tasks are longevity-linked (organoid-oxygen-lab, organoid-phenotyping); "
            "culture-media-exchange additionally remains blocked behind CAP-INC-06 "
            "bio-containment governance.",
            "Part masses and fluid consumables remain null (not_assessed); "
            "fabrication_release=false and BG-001..015 remain UNRESOLVED.",
        ),
        "stage_prerequisites": (
            "Stage 1: whole-body spill-envelope and bench-reach simulation (checked_poses > 0)",
            "Stage 2: inert water/dye metering accuracy, leak-containment, and E-stop bench tests",
            "Stage 3: material-compatibility review, versioned BOM, and fabrication release",
            "Stage 4: human-authority sign-off on BG-001..015 (plus CAP-INC-06 for sterile media)",
        ),
    },
    "planting_harvesting": {
        "increment_id": "CAP-INC-03",
        "expected_rank": 3,
        "title": "Compliant soft-grip crop harvesting & CEA tray-tending end-effector",
        "summary": (
            "Conceptual compliant elastomer soft-gripper and lightweight shear/tray-guide "
            "carrier targeting controlled-environment agriculture (CEA full, compact-half, "
            "compact-quarter) seeding/harvesting and terrestrial rural-Florida parcel "
            "harvesting support across 7 active sites."
        ),
        "multi_skill_overlap_note": (
            "Zero multi-skill overlap across the 6 ranked humanoid skill gaps. All 4 "
            "farm tasks (58 h/wk across 7 sites) require only planting_harvesting and "
            "would unlock standalone (58 h/wk) once R0-to-R4 hardware, safety, and "
            "human-authority gates are met."
        ),
        "parts": (
            {
                "part_id": "CAP03-PART-01",
                "description": (
                    "Compliant soft-jaw elastomer finger molds and replaceable "
                    "crop-harvesting gripper contact pads"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "humanoid_wear_parts_and_brackets",
                "fabrication_bay_hours_per_unit": Decimal("1.5"),
                "units_per_site": 4,
            },
            {
                "part_id": "CAP03-PART-02",
                "description": (
                    "Lightweight shear-blade wrist carrier and CEA grow-tray "
                    "indexing rail guide"
                ),
                "process": "machining_welding",
                "oce_fab_schedule_slot_category": "hydroponic_and_irrigation_fixtures",
                "fabrication_bay_hours_per_unit": Decimal("2"),
                "units_per_site": 2,
            },
        ),
        "governance_and_safety_notes": (
            "Remains strictly R0 / simulation_only; agronomic_claim_allowed remains false "
            "and no live-crop yield, food-safety, or autonomous harvesting authority is claimed.",
            "0 longevity-linked tasks; serves rural-florida-agriculture CEA tiers across "
            "6 enclosed sites plus parcel harvesting on earth-surface-rural-florida.",
            "Part masses remain null (not_assessed); fabrication_release=false and "
            "BG-001..015 remain UNRESOLVED.",
        ),
        "stage_prerequisites": (
            "Stage 1: whole-body tray-reach and compliant-grasp simulation (checked_poses > 0)",
            "Stage 2: pinch-force limiting, food-contact elastomer review, and E-stop bench tests",
            "Stage 3: versioned BOM, measured reach/payload/stopping evidence, fabrication release",
            "Stage 4: Earth terrestrial parcel trial prior to any enclosed-habitat CEA rehearsal",
        ),
    },
    "data_review_evidence": {
        "increment_id": "CAP-INC-04",
        "expected_rank": 4,
        "title": "S2-to-S0 software-assisted mask-QC telemetry pre-screening boundary increment",
        "summary": (
            "Software and governance handoff boundary rather than mechanical humanoid "
            "hardware: separates deterministic automated mask-QC metric checks and "
            "SHA-256 provenance packaging (S0_software_only pre-screening) from "
            "irreducible human evidence curation and gate sign-off (0 fabrication-bay hours)."
        ),
        "multi_skill_overlap_note": (
            "Zero multi-skill overlap across the 6 ranked humanoid skill gaps. Both "
            "organoid-phenotyping mask-QC tasks (35 h/wk across 6 enclosed sites) require "
            "only data_review_evidence; however, because this gap is software/governance "
            "rather than hardware manipulation, crew hours only decline if a reviewed "
            "S2-to-S0 triage boundary is approved for software_agent pre-screening while "
            "preserving human sign-off on anomalies and evidence acceptance."
        ),
        "parts": (
            {
                "part_id": "CAP04-PART-01",
                "description": (
                    "No workshop hardware fabricated: deterministic software-assisted "
                    "mask-QC and SHA-256 provenance pre-screening boundary (S2-to-S0 "
                    "triage with mandatory human evidence sign-off)"
                ),
                "process": "software_only",
                "oce_fab_schedule_slot_category": "none_software_boundary",
                "fabrication_bay_hours_per_unit": ZERO,
                "units_per_site": 0,
            },
        ),
        "governance_and_safety_notes": (
            "Honest hardware boundary: 0 fabrication-bay hours required because "
            "data_review_evidence is a software-agent and human-governance handoff "
            "boundary, not a physical humanoid manipulator attachment.",
            "Both tasks (2/2) are longevity-linked (organoid-phenotyping mask-QC and "
            "provenance audits); software pre-screening may never auto-approve evidence "
            "claims, clinical assertions, or human gates (human_review_required=true).",
            "Stays strictly at readiness=R0 / simulation_only=true until upstream "
            "organoid-phenotyping QC thresholds and human review sign-off protocols are approved.",
        ),
        "stage_prerequisites": (
            "Stage 1: deterministic offline replay of mask-QC telemetry and SHA-256 receipts",
            "Stage 2: false-negative / anomaly-escalation audit against human-reviewed gold sets",
            "Stage 3: formal S2-to-S0 triage scope split documented with mandatory human sign-off",
            "Stage 4: owner and bio-lab reviewer approval (no hardware fabrication required)",
        ),
    },
    "irrigation_maintenance": {
        "increment_id": "CAP-INC-05",
        "expected_rank": 5,
        "title": "Quick-disconnect emitter, valve, & irrigation-tubing servicing tool head",
        "summary": (
            "Conceptual quick-disconnect emitter wrench, valve-collar actuator, and "
            "line-flushing coupler adapter targeting CEA full/compact-half/compact-quarter "
            "and rural-Florida parcel irrigation maintenance across 7 active sites."
        ),
        "multi_skill_overlap_note": (
            "Zero multi-skill overlap across the 6 ranked humanoid skill gaps. All 4 "
            "irrigation maintenance tasks (28 h/wk across 7 sites) require only "
            "irrigation_maintenance and would unlock standalone (28 h/wk) once hardware "
            "and safety gates are satisfied."
        ),
        "parts": (
            {
                "part_id": "CAP05-PART-01",
                "description": (
                    "Quick-disconnect drip-emitter wrench and irrigation valve-collar "
                    "actuation tool head"
                ),
                "process": "machining_welding",
                "oce_fab_schedule_slot_category": "hydroponic_and_irrigation_fixtures",
                "fabrication_bay_hours_per_unit": Decimal("2"),
                "units_per_site": 2,
            },
            {
                "part_id": "CAP05-PART-02",
                "description": (
                    "Irrigation tubing flush-coupler adapter and manifold "
                    "line-retention clip kit"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "hydroponic_and_irrigation_fixtures",
                "fabrication_bay_hours_per_unit": Decimal("1"),
                "units_per_site": 3,
            },
        ),
        "governance_and_safety_notes": (
            "Remains strictly R0 / simulation_only; no water-pressure vessel certification, "
            "agronomic yield claim, or unsupervised wet-line servicing is authorized.",
            "0 longevity-linked tasks; aligns directly with OCE's WO-FRM-001 "
            "(hydroponic_and_irrigation_fixtures) fabrication-bay slot family.",
            "Part masses remain null (not_assessed); fabrication_release=false and "
            "BG-001..015 remain UNRESOLVED.",
        ),
        "stage_prerequisites": (
            "Stage 1: whole-body reach and tubing-clearance simulation (checked_poses > 0)",
            "Stage 2: torque-limited valve actuation and wet-environment electrical isolation tests",
            "Stage 3: versioned BOM, measured stopping/sealing evidence, fabrication release",
            "Stage 4: Earth parcel trial and BG-001..015 human-authority sign-off",
        ),
    },
    "sterile_technique": {
        "increment_id": "CAP-INC-06",
        "expected_rank": 6,
        "title": "Positive-pressure sterile-glovebox docking cuff & sealed-sleeve interface",
        "summary": (
            "Conceptual positive-pressure glovebox docking flange and sealed-sleeve "
            "wrist retention cuff separating robot joints from aseptic enclosures for "
            "organoid culture-media exchange. Carries the highest bio-containment "
            "governance barrier and keeps sterile_fluid_path=false until verified."
        ),
        "multi_skill_overlap_note": (
            "Complete 100% overlap (21 of 21 h/wk) with CAP-INC-02 (liquid_handling): "
            "its sole task (organoid-phenotyping:culture-media-exchange, 3.5 h/wk x 6 "
            "enclosed sites) requires BOTH liquid_handling and sterile_technique. "
            "Completing CAP-INC-06 without CAP-INC-02 unlocks 0 h/wk standalone; "
            "21 h/wk unlocks only once CAP-INC-02 and CAP-INC-06 are both delivered "
            "and cleared through independent sterile bio-containment governance."
        ),
        "parts": (
            {
                "part_id": "CAP06-PART-01",
                "description": (
                    "Machined positive-pressure sterile-glovebox port docking ring "
                    "and sealed flange clamp"
                ),
                "process": "machining_welding",
                "oce_fab_schedule_slot_category": "scrubber_and_pump_brackets",
                "fabrication_bay_hours_per_unit": Decimal("4"),
                "units_per_site": 2,
            },
            {
                "part_id": "CAP06-PART-02",
                "description": (
                    "Sealed-sleeve wrist retention cuff and sterilization-indicator "
                    "fixture collar"
                ),
                "process": "additive_fabrication",
                "oce_fab_schedule_slot_category": "humanoid_wear_parts_and_brackets",
                "fabrication_bay_hours_per_unit": Decimal("2"),
                "units_per_site": 2,
            },
        ),
        "governance_and_safety_notes": (
            "HIGH BIO-CONTAINMENT GOVERNANCE BARRIER: sterile_fluid_path=false until "
            "independent aseptic barrier testing, autoclave/VHP sterilization validation, "
            "particulate-shedding qualification, and bio-safety authority sign-off are completed.",
            "1 of 1 task is longevity-linked (organoid-phenotyping:culture-media-exchange); "
            "no wet-lab protocol, aseptic readiness, or clinical/biological intervention "
            "capability is claimed at R0.",
            "Part masses remain null (not_assessed); fabrication_release=false, "
            "eligible_for_fabrication=false, and BG-001..015 remain UNRESOLVED.",
        ),
        "stage_prerequisites": (
            "Stage 1: whole-body glovebox-port kinematics & sleeve-collision simulation",
            "Stage 2: positive-pressure leak-integrity, glove-tear detection, and sterile-barrier bench qualification",
            "Stage 3: biocompatible/sterilizable material certification, BOM, and fabrication release",
            "Stage 4: independent biosafety authority sign-off, CAP-INC-02 co-delivery, and BG-001..015 clearance",
        ),
    },
}


def _read_utf8_bytes(path: Path, label: str) -> tuple[str, bytes, str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read {label} {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"{label} {path} is not valid UTF-8: {exc}") from exc
    return text, raw, sha256_bytes(raw)


def _split_semicolon_list(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        return []
    items = [item.strip() for item in stripped.split(";")]
    if any(not item for item in items):
        raise TaskContractError(f"empty item in semicolon-delimited list: {raw!r}")
    return items


def _parse_int(raw: str, field: str, *, min_value: int = 0) -> int:
    stripped = raw.strip()
    if not stripped or not stripped.isdigit():
        raise TaskContractError(f"{field} must be a non-negative integer, got {raw!r}")
    value = int(stripped)
    if value < min_value:
        raise TaskContractError(f"{field} must be >= {min_value}, got {value}")
    return value


def _parse_nonneg_decimal(raw: str, field: str) -> Decimal:
    try:
        return parse_nonneg_decimal_str(raw.strip())
    except ValueError as exc:
        raise TaskContractError(f"{field}: {exc}") from exc


def _load_humanoid_gaps_csv(
    path: Path,
    declared_sites: set[str],
    declared_skills: set[str],
) -> tuple[list[dict[str, Any]], int, str]:
    """Strictly parse and validate examples/settlement-003/allocation/humanoid-gaps.csv."""
    text, raw, digest = _read_utf8_bytes(path, "humanoid-gaps CSV")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != GAPS_CSV_COLUMNS:
        raise TaskContractError(
            f"humanoid-gaps CSV columns mismatch: expected {list(GAPS_CSV_COLUMNS)}, "
            f"got {reader.fieldnames}"
        )

    rows: list[dict[str, Any]] = []
    seen_skills: set[str] = set()
    for idx, row in enumerate(reader, start=1):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(f"malformed CSV row {idx} in {path}")
        rank = _parse_int(row["rank"], f"humanoid-gaps[{idx}].rank", min_value=1)
        if rank != idx:
            raise TaskContractError(
                f"humanoid-gaps[{idx}].rank must be sequential ({idx}), got {rank}"
            )
        skill_id = row["skill_id"].strip()
        if not skill_id:
            raise TaskContractError(f"humanoid-gaps[{idx}].skill_id is empty")
        if skill_id in seen_skills:
            raise TaskContractError(f"duplicate skill_id in humanoid-gaps CSV: {skill_id!r}")
        if skill_id not in declared_skills:
            raise TaskContractError(
                f"humanoid-gaps[{idx}].skill_id {skill_id!r} not declared in scenario"
            )
        seen_skills.add(skill_id)

        hours = _parse_nonneg_decimal(
            row["crew_and_unallocated_hours_per_week"],
            f"humanoid-gaps[{idx}].crew_and_unallocated_hours_per_week",
        )
        if hours <= ZERO:
            raise TaskContractError(
                f"humanoid-gaps[{idx}].crew_and_unallocated_hours_per_week must be > 0"
            )

        site_count = _parse_int(row["site_count"], f"humanoid-gaps[{idx}].site_count", min_value=1)
        sites = _split_semicolon_list(row["sites"])
        if len(sites) != site_count or len(set(sites)) != site_count:
            raise TaskContractError(
                f"humanoid-gaps[{idx}] site_count ({site_count}) does not match unique sites ({len(sites)})"
            )
        if sites != sorted(sites):
            raise TaskContractError(f"humanoid-gaps[{idx}].sites must be sorted")
        unknown_sites = sorted(set(sites) - declared_sites)
        if unknown_sites:
            raise TaskContractError(
                f"humanoid-gaps[{idx}].sites contains undeclared site(s): {', '.join(unknown_sites)}"
            )

        task_count = _parse_int(row["task_count"], f"humanoid-gaps[{idx}].task_count", min_value=1)
        task_ids = _split_semicolon_list(row["task_ids"])
        if len(task_ids) != task_count or len(set(task_ids)) != task_count:
            raise TaskContractError(
                f"humanoid-gaps[{idx}] task_count ({task_count}) does not match unique task_ids ({len(task_ids)})"
            )
        if task_ids != sorted(task_ids):
            raise TaskContractError(f"humanoid-gaps[{idx}].task_ids must be sorted")

        longevity_count = _parse_int(
            row["longevity_linked_task_count"],
            f"humanoid-gaps[{idx}].longevity_linked_task_count",
            min_value=0,
        )
        longevity_task_ids = _split_semicolon_list(row["longevity_linked_task_ids"])
        if len(longevity_task_ids) != longevity_count or len(set(longevity_task_ids)) != longevity_count:
            raise TaskContractError(
                f"humanoid-gaps[{idx}] longevity_linked_task_count ({longevity_count}) "
                f"does not match unique longevity_linked_task_ids ({len(longevity_task_ids)})"
            )
        if longevity_task_ids != sorted(longevity_task_ids):
            raise TaskContractError(
                f"humanoid-gaps[{idx}].longevity_linked_task_ids must be sorted"
            )
        if not set(longevity_task_ids).issubset(set(task_ids)):
            raise TaskContractError(
                f"humanoid-gaps[{idx}].longevity_linked_task_ids must be a subset of task_ids"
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
                "longevity_linked_task_ids": longevity_task_ids,
            }
        )

    if not rows:
        raise TaskContractError(f"humanoid-gaps CSV {path} contains no rows")

    # Verify descending hours ordering (tie-break by skill_id).
    expected_order = sorted(
        rows,
        key=lambda r: (-r["crew_and_unallocated_hours_per_week"], r["skill_id"]),
    )
    if [r["skill_id"] for r in rows] != [r["skill_id"] for r in expected_order]:
        raise TaskContractError(
            "humanoid-gaps CSV rows are not sorted by descending crew_and_unallocated_hours_per_week"
        )

    return rows, len(raw), digest


def _load_site_summary_csv(
    path: Path,
    declared_sites_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int, str]:
    """Strictly parse and validate examples/settlement-003/allocation/site-summary.csv."""
    text, raw, digest = _read_utf8_bytes(path, "site-summary CSV")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != SITE_SUMMARY_CSV_COLUMNS:
        raise TaskContractError(
            f"site-summary CSV columns mismatch: expected {list(SITE_SUMMARY_CSV_COLUMNS)}, "
            f"got {reader.fieldnames}"
        )

    by_site: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(reader, start=1):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(f"malformed CSV row {idx} in {path}")
        site_id = row["site_id"].strip()
        if site_id not in declared_sites_by_id:
            raise TaskContractError(
                f"site-summary[{idx}].site_id {site_id!r} not declared in scenario"
            )
        if site_id in by_site:
            raise TaskContractError(f"duplicate site_id in site-summary CSV: {site_id!r}")
        tier = row["tier"].strip()
        expected_tier = declared_sites_by_id[site_id]["tier"]
        if tier != expected_tier:
            raise TaskContractError(
                f"site-summary[{idx}].tier mismatch for {site_id!r}: expected {expected_tier!r}, got {tier!r}"
            )
        by_site[site_id] = {
            "site_id": site_id,
            "tier": tier,
            "task_unit_count": _parse_int(row["task_unit_count"], f"site-summary[{idx}].task_unit_count"),
            "total_demand_hours": _parse_nonneg_decimal(
                row["total_demand_hours"], f"site-summary[{idx}].total_demand_hours"
            ),
            "automated_hours": _parse_nonneg_decimal(
                row["automated_hours"], f"site-summary[{idx}].automated_hours"
            ),
            "crew_hours": _parse_nonneg_decimal(
                row["crew_hours"], f"site-summary[{idx}].crew_hours"
            ),
            "unallocated_hours": _parse_nonneg_decimal(
                row["unallocated_hours"], f"site-summary[{idx}].unallocated_hours"
            ),
            "humanoid_hours": _parse_nonneg_decimal(
                row["humanoid_hours"], f"site-summary[{idx}].humanoid_hours"
            ),
            "fabrication_bay_hours": _parse_nonneg_decimal(
                row["fabrication_bay_hours"], f"site-summary[{idx}].fabrication_bay_hours"
            ),
            "settlement_002_crosscheck_status": row["settlement_002_crosscheck_status"].strip(),
        }

    missing = sorted(set(declared_sites_by_id.keys()) - set(by_site.keys()))
    if missing:
        raise TaskContractError(
            "site-summary CSV missing declared site(s): " + ", ".join(missing)
        )
    return by_site, len(raw), digest


def _reconcile_multi_skill_overlaps(
    gap_rows: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], Decimal]:
    """Detect tasks appearing in multiple humanoid-gaps rows and verify declared overlaps."""
    task_to_skills: dict[str, list[str]] = {}
    for row in gap_rows:
        for tid in row["task_ids"]:
            task_to_skills.setdefault(tid, []).append(row["skill_id"])

    detected_multi = {
        tid: tuple(sorted(skills))
        for tid, skills in task_to_skills.items()
        if len(skills) > 1
    }
    declared_multi = {
        entry["task_id"]: tuple(sorted(entry["missing_skills"]))
        for entry in OVERLAPPING_MULTI_SKILL_TASKS
    }
    if detected_multi != declared_multi:
        raise TaskContractError(
            f"multi-skill overlap tasks in humanoid-gaps CSV ({detected_multi}) "
            f"do not match declared overlap table ({declared_multi})"
        )

    overlaps_by_skill: dict[str, list[dict[str, Any]]] = {r["skill_id"]: [] for r in gap_rows}
    total_overlap_hours = ZERO
    for entry in OVERLAPPING_MULTI_SKILL_TASKS:
        # Each task appearing in k rows is overcounted (k - 1) times in the naive sum.
        multiplicity = len(entry["missing_skills"]) - 1
        total_overlap_hours += entry["overlap_hours_per_week"] * Decimal(multiplicity)
        for skill in entry["missing_skills"]:
            overlaps_by_skill[skill].append(entry)

    return overlaps_by_skill, total_overlap_hours


def _build_site_note(
    site_id: str,
    profile: dict[str, Any],
    summary_row: dict[str, Any],
    local_spares: Decimal,
    cargo_spares: Decimal,
    build_hours: Decimal,
) -> str:
    if site_id == "deep-space-ship":
        return (
            "Integrated deep-space-ship remains exploratory_deferred (0 h/wk "
            "fabrication-bay capacity and 0 roadmap build hours)."
        )
    if site_id == "satellite-platform":
        return (
            f"Uncrewed satellite-platform hosts no local fabrication bay (0 h/wk local "
            f"capacity, 0 roadmap build hours); {fmt_decimal(cargo_spares)} h/wk recurring "
            "spares in settlement-002/spares-requests.json remain cargo-resupplied."
        )
    parts: list[str] = []
    if site_id == "earth-surface-rural-florida":
        parts.append(
            "Terrestrial field site participates in 3 of 6 increments "
            "(CAP-INC-01, CAP-INC-03, CAP-INC-05 = 31 h one-time fab); uses local road "
            "and regional supply rather than the 7-site settlement-002 spares ledger."
        )
    elif site_id == "moon-subsurface":
        parts.append(
            f"Peak recurring robotics-bay spares demand ({fmt_decimal(local_spares)} h/wk "
            "driven by lunar regolith dust seals) leaves the tightest dedicated WO-ROB-001 "
            "surplus while total 42 h/wk fab-bay capacity provides the largest site headroom."
        )
    elif site_id == "mars-subsurface":
        parts.append(
            f"Elevated dust-seal recurring spares ({fmt_decimal(local_spares)} h/wk) "
            f"within 40.25 h/wk fab-bay capacity; {fmt_decimal(build_hours)} h one-time "
            "initial outfit across all 6 increments."
        )
    else:
        parts.append(
            f"Enclosed habitat with {fmt_decimal(profile['weekly_capacity_hours'])} h/wk "
            f"OCE fabrication-bay capacity and {fmt_decimal(local_spares)} h/wk recurring "
            f"humanoid spares; {fmt_decimal(build_hours)} h one-time initial outfit across "
            "all 6 increments."
        )
    if summary_row["settlement_002_crosscheck_status"] == "exceeds_settlement_002_surplus":
        parts.append(
            "Phase 3 settlement-002 crosscheck already flags exceeds_settlement_002_surplus "
            "for humanoid hours, so absorbing newly unlocked tasks also requires expanded "
            "fleet and shared-bus energy headroom."
        )
    return " ".join(parts)


def validate_capability_roadmap(roadmap: dict[str, Any]) -> list[str]:
    """Verify internal arithmetic conservation, overlap reconciliation, and R0 gates."""
    errors: list[str] = []
    if roadmap.get("schema") != ROADMAP_SCHEMA:
        errors.append(f"schema must be {ROADMAP_SCHEMA!r}")
    if roadmap.get("scenario_id") != EXPECTED_SCENARIO_V3_ID:
        errors.append(f"scenario_id must be {EXPECTED_SCENARIO_V3_ID!r}")

    boundaries = roadmap.get("boundaries", {})
    for flag in ("simulation_only", "human_review_required", "gates_unresolved", "synthetic"):
        if boundaries.get(flag) is not True:
            errors.append(f"boundaries.{flag} must be true")
    for flag in (
        "physical_operation_authorized",
        "manufacturing_release",
        "fabrication_release",
        "eligible_for_fabrication",
        "hardware_readiness_claimed",
        "consumable_mass_kg_imputed",
        "sterile_fluid_path_verified",
    ):
        if boundaries.get(flag) is not False:
            errors.append(f"boundaries.{flag} must be false")
    if boundaries.get("readiness") != HUMANOID_READINESS:
        errors.append(f"boundaries.readiness must be {HUMANOID_READINESS!r}")
    if boundaries.get("bg_gates_status") != "UNRESOLVED":
        errors.append("boundaries.bg_gates_status must be 'UNRESOLVED'")
    if tuple(boundaries.get("unresolved_gate_ids", ())) != CANONICAL_GATE_IDS:
        errors.append("boundaries.unresolved_gate_ids must match BG-001..015")

    increments = roadmap.get("capability_increments", [])
    if len(increments) != 6:
        errors.append(f"expected 6 capability_increments, got {len(increments)}")

    inc_fab_sum = ZERO
    naive_crew_sum = ZERO
    process_totals: dict[str, Decimal] = {p: ZERO for p in sorted(ALLOWED_PART_PROCESSES)}
    slot_totals: dict[str, Decimal] = {c: ZERO for c in sorted(ALLOWED_OCE_SLOT_CATEGORIES)}
    site_fab_from_increments: dict[str, Decimal] = {}

    for idx, inc in enumerate(increments, start=1):
        if inc.get("rank") != idx:
            errors.append(f"increment[{idx}] rank must be {idx}, got {inc.get('rank')}")
        if inc.get("readiness") != "R0":
            errors.append(f"{inc.get('increment_id')}: readiness must be 'R0'")
        for true_flag in ("simulation_only", "human_review_required"):
            if inc.get(true_flag) is not True:
                errors.append(f"{inc.get('increment_id')}.{true_flag} must be true")
        for false_flag in (
            "physical_operation_authorized",
            "manufacturing_release",
            "fabrication_release",
            "eligible_for_fabrication",
            "sterile_fluid_path",
        ):
            if inc.get(false_flag) is not False:
                errors.append(f"{inc.get('increment_id')}.{false_flag} must be false")

        site_count = inc["site_count"]
        naive_crew_sum += Decimal(inc["crew_hours_freed_per_week"])

        parts_per_site = ZERO
        parts_across = ZERO
        for part in inc["required_fabricated_parts"]:
            proc = part["process"]
            slot = part["oce_fab_schedule_slot_category"]
            if proc not in ALLOWED_PART_PROCESSES:
                errors.append(f"{part['part_id']}: unsupported process {proc!r}")
            if slot not in ALLOWED_OCE_SLOT_CATEGORIES:
                errors.append(f"{part['part_id']}: unsupported slot category {slot!r}")
            per_unit = Decimal(part["fabrication_bay_hours_per_unit"])
            units = part["units_per_site"]
            expected_per_site = per_unit * Decimal(units)
            expected_across = expected_per_site * Decimal(site_count)
            if Decimal(part["fabrication_bay_hours_per_site"]) != expected_per_site:
                errors.append(f"{part['part_id']}: fabrication_bay_hours_per_site mismatch")
            if Decimal(part["total_fabrication_bay_hours_across_sites"]) != expected_across:
                errors.append(
                    f"{part['part_id']}: total_fabrication_bay_hours_across_sites mismatch"
                )
            if part["part_mass_kg"] is not None or part["part_mass_status"] != "not_assessed":
                errors.append(f"{part['part_id']}: part_mass must stay null/not_assessed")
            parts_per_site += expected_per_site
            parts_across += expected_across
            if proc in process_totals:
                process_totals[proc] += expected_across
            if slot in slot_totals:
                slot_totals[slot] += expected_across

        if Decimal(inc["fabrication_bay_hours_per_site"]) != parts_per_site:
            errors.append(f"{inc['increment_id']}: fabrication_bay_hours_per_site mismatch")
        if Decimal(inc["total_fabrication_bay_hours"]) != parts_across:
            errors.append(f"{inc['increment_id']}: total_fabrication_bay_hours mismatch")
        inc_fab_sum += parts_across
        for sid in inc["sites"]:
            site_fab_from_increments[sid] = site_fab_from_increments.get(sid, ZERO) + parts_per_site

    gap_summary = roadmap.get("portfolio_gap_summary", {})
    if Decimal(gap_summary["non_disjoint_skill_row_sum_hours_per_week"]) != naive_crew_sum:
        errors.append("portfolio_gap_summary non_disjoint_skill_row_sum mismatch")
    expected_unique = (
        Decimal(gap_summary["non_disjoint_skill_row_sum_hours_per_week"])
        - Decimal(gap_summary["multi_skill_overlap_hours_per_week"])
    )
    if Decimal(gap_summary["unique_s2_and_below_crew_hours_ceiling_per_week"]) != expected_unique:
        errors.append("portfolio_gap_summary overlap conservation mismatch")
    if increments and Decimal(increments[-1]["cumulative_unique_crew_hours_freed_in_rank_order"]) != expected_unique:
        errors.append("cumulative_unique_crew_hours_freed_in_rank_order does not close to unique ceiling")

    coupling = roadmap.get("fab_bay_coupling_summary", {})
    totals = coupling.get("totals", {})
    if Decimal(totals["total_roadmap_fabrication_bay_hours_across_sites"]) != inc_fab_sum:
        errors.append("fab_bay_coupling_summary total_roadmap_fabrication_bay_hours_across_sites mismatch")

    site_sum = ZERO
    for site_row in coupling.get("by_site", []):
        sid = site_row["site_id"]
        site_build = Decimal(site_row["roadmap_one_time_fabrication_bay_hours"])
        if site_build != site_fab_from_increments.get(sid, ZERO):
            errors.append(f"fab_bay_coupling_summary by_site mismatch for {sid}")
        site_sum += site_build
    if site_sum != inc_fab_sum:
        errors.append("fab_bay_coupling_summary by_site sum does not conserve total fab hours")

    for proc, total in process_totals.items():
        if Decimal(totals["by_process_hours_across_sites"][proc]) != total:
            errors.append(f"fab_bay_coupling_summary by_process mismatch for {proc}")
    for slot, total in slot_totals.items():
        if Decimal(totals["by_oce_slot_category_hours_across_sites"][slot]) != total:
            errors.append(f"fab_bay_coupling_summary by_oce_slot_category mismatch for {slot}")

    return errors


def build_capability_roadmap(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    gaps_csv_path: Path | None = None,
    site_summary_csv_path: Path | None = None,
    scenario_path: Path | None = None,
    contribution_path: Path | None = None,
    spares_requests_path: Path | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Build and self-validate humanoid-robotics' canonical settlement-003 capability roadmap."""
    root = Path(repo_root).resolve()
    gaps_path = (
        Path(gaps_csv_path) if gaps_csv_path is not None else root / DEFAULT_HUMANOID_GAPS_CSV_RELPATH
    )
    summary_path = (
        Path(site_summary_csv_path)
        if site_summary_csv_path is not None
        else root / DEFAULT_SITE_SUMMARY_CSV_RELPATH
    )
    scen_path = Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_V3_RELPATH
    contrib_path = (
        Path(contribution_path)
        if contribution_path is not None
        else root / DEFAULT_OPERATIONS_CONTRIBUTION_RELPATH
    )
    spares_path = (
        Path(spares_requests_path)
        if spares_requests_path is not None
        else root / DEFAULT_SPARES_LEDGER_RELPATH
    )
    prof_path = Path(profile_path) if profile_path is not None else root / DEFAULT_PROFILE_RELPATH

    # 1. Load & validate scenario.json
    try:
        scenario, scenario_sha = load_scenario(scen_path)
    except (OSError, OperationsError) as exc:
        raise TaskContractError(f"invalid settlement-003 scenario {scen_path}: {exc}") from exc
    if scenario.get("schema") != SCENARIO_V3_SCHEMA or scenario.get("scenario_id") != EXPECTED_SCENARIO_V3_ID:
        raise TaskContractError(
            f"expected {SCENARIO_V3_SCHEMA} / {EXPECTED_SCENARIO_V3_ID} at {scen_path}"
        )
    scenario_bytes = len(scen_path.read_bytes())
    declared_sites_by_id = {site["site_id"]: site for site in scenario["sites"]}
    declared_sites = set(declared_sites_by_id.keys())
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}

    # 2. Validate Pocket Pal profile (must stay digital_concept / manufacturing_release missing)
    profile, _ = _load_json_object(prof_path, "Pocket Pal robot profile")
    _validate_pocket_pal_profile(profile)

    # 3. Validate frozen Phase 2 operations-contribution.json
    contrib_raw = contrib_path.read_bytes()
    contrib_sha = sha256_bytes(contrib_raw)
    contribution, _ = _load_json_object(contrib_path, "settlement-003 operations contribution")
    contrib_errors = validate_contribution(contribution, scenario, scenario_sha, repo_root=root)
    if contrib_errors:
        raise TaskContractError(
            "invalid settlement-003 operations contribution: " + "; ".join(contrib_errors)
        )
    claimed_humanoid_skills: set[str] = set()
    humanoid_capacity_by_site: dict[str, Decimal] = {}
    for cap in contribution["capabilities"]:
        if cap["performer_class"] == "humanoid":
            claimed_humanoid_skills.update(cap["skills"])
            for sid in cap["site_ids"]:
                humanoid_capacity_by_site[sid] = (
                    humanoid_capacity_by_site.get(sid, ZERO) + Decimal(cap["hours_per_week"])
                )

    # 4. Validate settlement-002 spares-requests.json
    spares_raw = spares_path.read_bytes()
    spares_sha = sha256_bytes(spares_raw)
    spares_ledger, _ = _load_json_object(spares_path, "settlement-002 spares ledger")
    spares_fab_hours_by_site = _extract_spares_fabrication_hours_per_week(spares_ledger)

    # 5. Strictly parse vendored Phase 3 CSVs
    gap_rows, gaps_bytes, gaps_sha = _load_humanoid_gaps_csv(
        gaps_path, declared_sites, declared_skills
    )
    site_summary_by_id, summary_bytes, summary_sha = _load_site_summary_csv(
        summary_path, declared_sites_by_id
    )

    # Verify every gap skill is genuinely unmapped in operations-contribution.json
    # and covered by CAPABILITY_INCREMENT_SPECS.
    for row in gap_rows:
        skill = row["skill_id"]
        if skill in claimed_humanoid_skills:
            raise TaskContractError(
                f"gap skill {skill!r} is already claimed by humanoid capabilities in {contrib_path}"
            )
        if skill not in CAPABILITY_INCREMENT_SPECS:
            raise TaskContractError(
                f"no capability increment specification defined for gap skill {skill!r}"
            )
        expected_rank = CAPABILITY_INCREMENT_SPECS[skill]["expected_rank"]
        if row["rank"] != expected_rank:
            raise TaskContractError(
                f"unexpected rank for {skill!r}: expected {expected_rank}, got {row['rank']}"
            )

    if len(gap_rows) != len(CAPABILITY_INCREMENT_SPECS):
        raise TaskContractError(
            f"expected {len(CAPABILITY_INCREMENT_SPECS)} ranked gaps, got {len(gap_rows)}"
        )

    overlaps_by_skill, total_overlap_hours = _reconcile_multi_skill_overlaps(gap_rows)

    # 6. Build the 6 ordered R0 capability increments & cumulative waterfall
    increments: list[dict[str, Any]] = []
    acquired_skills: set[str] = set()
    cumulative_unique_hours = ZERO
    naive_crew_sum = ZERO
    total_roadmap_fab_hours = ZERO
    by_process_totals: dict[str, Decimal] = {p: ZERO for p in sorted(ALLOWED_PART_PROCESSES)}
    by_slot_totals: dict[str, Decimal] = {c: ZERO for c in sorted(ALLOWED_OCE_SLOT_CATEGORIES)}
    site_increments: dict[str, list[str]] = {sid: [] for sid in sorted(declared_sites)}
    site_build_hours: dict[str, Decimal] = {sid: ZERO for sid in sorted(declared_sites)}

    # Track which multi-skill overlap tasks have already been unlocked during rank-order rollout
    unlocked_overlap_tasks: set[str] = set()

    for row in gap_rows:
        skill = row["skill_id"]
        spec = CAPABILITY_INCREMENT_SPECS[skill]
        row_hours = row["crew_and_unallocated_hours_per_week"]
        naive_crew_sum += row_hours

        skill_overlaps = overlaps_by_skill[skill]
        overlap_task_ids = sorted(e["task_id"] for e in skill_overlaps)
        overlap_hours = sum((e["overlap_hours_per_week"] for e in skill_overlaps), ZERO)
        standalone_hours = row_hours - overlap_hours
        if standalone_hours < ZERO:
            raise TaskContractError(
                f"overlap hours ({overlap_hours}) exceed row hours ({row_hours}) for {skill!r}"
            )

        # Rank-order cumulative waterfall: standalone tasks unlock immediately, and
        # any multi-skill overlap task unlocks once ALL of its missing skills are acquired.
        acquired_skills.add(skill)
        cumulative_unique_hours += standalone_hours
        for entry in OVERLAPPING_MULTI_SKILL_TASKS:
            tid = entry["task_id"]
            if tid not in unlocked_overlap_tasks and set(entry["missing_skills"]).issubset(
                acquired_skills
            ):
                cumulative_unique_hours += entry["overlap_hours_per_week"]
                unlocked_overlap_tasks.add(tid)

        parts_out: list[dict[str, Any]] = []
        inc_per_site_hours = ZERO
        inc_across_sites_hours = ZERO
        site_count_dec = Decimal(row["site_count"])

        for part_spec in spec["parts"]:
            per_unit = part_spec["fabrication_bay_hours_per_unit"]
            units_per_site = part_spec["units_per_site"]
            per_site = per_unit * Decimal(units_per_site)
            across_sites = per_site * site_count_dec
            inc_per_site_hours += per_site
            inc_across_sites_hours += across_sites
            by_process_totals[part_spec["process"]] += across_sites
            by_slot_totals[part_spec["oce_fab_schedule_slot_category"]] += across_sites

            parts_out.append(
                {
                    "part_id": part_spec["part_id"],
                    "description": part_spec["description"],
                    "process": part_spec["process"],
                    "oce_fab_schedule_slot_category": part_spec["oce_fab_schedule_slot_category"],
                    "fabrication_bay_hours_per_unit": fmt_decimal(per_unit),
                    "units_per_site": units_per_site,
                    "fabrication_bay_hours_per_site": fmt_decimal(per_site),
                    "total_fabrication_bay_hours_across_sites": fmt_decimal(across_sites),
                    "part_mass_kg": None,
                    "part_mass_status": "not_assessed",
                }
            )

        total_roadmap_fab_hours += inc_across_sites_hours
        for sid in row["sites"]:
            site_increments[sid].append(spec["increment_id"])
            site_build_hours[sid] += inc_per_site_hours

        increments.append(
            {
                "increment_id": spec["increment_id"],
                "rank": row["rank"],
                "title": spec["title"],
                "summary": spec["summary"],
                "target_skills": [skill],
                "gap_metrics_status": "derived",
                "fabrication_estimate_status": "declared_assumption",
                "crew_hours_freed_per_week": fmt_decimal(row_hours),
                "standalone_crew_hours_freed_per_week": fmt_decimal(standalone_hours),
                "cumulative_unique_crew_hours_freed_in_rank_order": fmt_decimal(
                    cumulative_unique_hours
                ),
                "site_count": row["site_count"],
                "sites": row["sites"],
                "task_count": row["task_count"],
                "task_ids": row["task_ids"],
                "longevity_linked_task_count": row["longevity_linked_task_count"],
                "longevity_linked_task_ids": row["longevity_linked_task_ids"],
                "multi_skill_overlap_task_ids": overlap_task_ids,
                "multi_skill_overlap_hours_per_week": fmt_decimal(overlap_hours),
                "multi_skill_overlap_note": spec["multi_skill_overlap_note"],
                "required_fabricated_parts": parts_out,
                "fabrication_bay_hours_per_site": fmt_decimal(inc_per_site_hours),
                "total_fabrication_bay_hours": fmt_decimal(inc_across_sites_hours),
                "readiness": HUMANOID_READINESS,
                "simulation_only": True,
                "physical_operation_authorized": False,
                "human_review_required": True,
                "manufacturing_release": False,
                "fabrication_release": False,
                "eligible_for_fabrication": False,
                "sterile_fluid_path": False,
                "bg_gates_status": "UNRESOLVED",
                "governance_and_safety_notes": list(spec["governance_and_safety_notes"]),
                "stage_prerequisites": list(spec["stage_prerequisites"]),
            }
        )

    unique_ceiling = naive_crew_sum - total_overlap_hours
    if unique_ceiling != PHASE_3_UNIQUE_S2_AND_BELOW_HOURS_PER_WEEK:
        raise TaskContractError(
            f"reconciled unique ceiling ({unique_ceiling}) does not match Phase 3 "
            f"unique <= S2_human_in_loop workload ({PHASE_3_UNIQUE_S2_AND_BELOW_HOURS_PER_WEEK})"
        )

    total_site_crew_hours = sum((r["crew_hours"] for r in site_summary_by_id.values()), ZERO)
    total_site_unalloc_hours = sum(
        (r["unallocated_hours"] for r in site_summary_by_id.values()), ZERO
    )
    s3_excluded_hours = total_site_crew_hours + total_site_unalloc_hours - unique_ceiling

    # 7. Build fab_bay_coupling_summary across all 9 sites
    total_phase3_fab_hours = ZERO
    total_local_spares_hours = ZERO
    satellite_cargo_spares_hours = spares_fab_hours_by_site.get("satellite-platform", ZERO)
    by_site_coupling: list[dict[str, Any]] = []

    for sid in sorted(declared_sites):
        profile_cfg = OCE_SITE_FAB_PROFILES[sid]
        summary_row = site_summary_by_id[sid]
        weekly_cap = profile_cfg["weekly_capacity_hours"]
        wo_rob_001_cap = profile_cfg["wo_rob_001_weekly_hours"]
        phase3_fab = summary_row["fabrication_bay_hours"]
        total_phase3_fab_hours += phase3_fab

        if profile_cfg["local_spares_in_s2_ledger"]:
            local_spares = spares_fab_hours_by_site[sid]
        else:
            local_spares = ZERO
        total_local_spares_hours += local_spares
        cargo_spares = satellite_cargo_spares_hours if sid == "satellite-platform" else ZERO

        remaining_site_headroom = weekly_cap - phase3_fab
        remaining_wo_rob_headroom = wo_rob_001_cap - local_spares
        if remaining_site_headroom < ZERO:
            raise TaskContractError(
                f"site {sid!r} phase3 fabrication_bay_hours ({phase3_fab}) exceeds OCE capacity ({weekly_cap})"
            )
        if remaining_wo_rob_headroom < ZERO:
            raise TaskContractError(
                f"site {sid!r} local humanoid spares ({local_spares}) exceeds WO-ROB-001 slot ({wo_rob_001_cap})"
            )

        build_hours = site_build_hours[sid]
        if profile_cfg["has_local_fab_bay"] and remaining_site_headroom > ZERO:
            weeks_full_headroom: str | None = fmt_decimal(build_hours / remaining_site_headroom)
        else:
            weeks_full_headroom = None
        if profile_cfg["has_local_fab_bay"] and remaining_wo_rob_headroom > ZERO:
            weeks_wo_rob_headroom: str | None = fmt_decimal(build_hours / remaining_wo_rob_headroom)
        else:
            weeks_wo_rob_headroom = None

        by_site_coupling.append(
            {
                "site_id": sid,
                "tier": summary_row["tier"],
                "oce_fab_capability_profile": profile_cfg["profile_id"],
                "oce_fabrication_bay_weekly_capacity_hours": fmt_decimal(weekly_cap),
                "oce_wo_rob_001_weekly_slot_hours": fmt_decimal(wo_rob_001_cap),
                "phase3_allocated_fabrication_bay_hours_per_week": fmt_decimal(phase3_fab),
                "humanoid_recurring_spares_hours_per_week": fmt_decimal(local_spares),
                "cargo_resupplied_spares_hours_per_week": fmt_decimal(cargo_spares),
                "remaining_weekly_fab_bay_headroom_hours": fmt_decimal(remaining_site_headroom),
                "remaining_wo_rob_001_weekly_headroom_hours": fmt_decimal(
                    remaining_wo_rob_headroom
                ),
                "applicable_increment_ids": site_increments[sid],
                "roadmap_one_time_fabrication_bay_hours": fmt_decimal(build_hours),
                "weeks_to_fabricate_at_full_site_headroom": weeks_full_headroom,
                "weeks_to_fabricate_within_wo_rob_001_headroom": weeks_wo_rob_headroom,
                "humanoid_current_capability_hours_per_week": fmt_decimal(
                    humanoid_capacity_by_site.get(sid, ZERO)
                ),
                "phase3_humanoid_allocated_hours_per_week": fmt_decimal(
                    summary_row["humanoid_hours"]
                ),
                "phase3_crew_hours_per_week": fmt_decimal(summary_row["crew_hours"]),
                "settlement_002_crosscheck_status": summary_row["settlement_002_crosscheck_status"],
                "notes": _build_site_note(
                    sid, profile_cfg, summary_row, local_spares, cargo_spares, build_hours
                ),
            }
        )

    roadmap: dict[str, Any] = {
        "schema": ROADMAP_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "platform_id": profile["id"],
        "platform_stage": profile["stage"],
        "generated_by": DEFAULT_GENERATED_BY_ROADMAP,
        "disclaimer": (
            "AI-assisted personal hobby and learning humanoid capability gap roadmap "
            "for settlement-003 (humanoid-robotics). Translates the 6 ranked Phase 3 "
            "humanoid skill gaps from habitat-resource-sandbox (commit 00508c63) into "
            "synthetic, illustrative R0 proposed capability increments coupled to "
            "open-construction-equipment's fabrication_bay schedule and settlement-002 "
            "spares-requests.json. ALL increments remain strictly at readiness=R0, "
            "simulation_only=true, physical_operation_authorized=false, "
            "human_review_required=true, manufacturing_release=false, "
            "fabrication_release=false, eligible_for_fabrication=false, and "
            "sterile_fluid_path=false. BG-001..015 remain UNRESOLVED, sustainability "
            "remains not_assessed, part/consumable masses are never imputed, and "
            "deep-space-ship remains exploratory_deferred. No physical robot, "
            "fabrication, clinical, wet-lab, sterile, agronomic, habitation, or "
            "construction readiness is claimed."
        ),
        "boundaries": {
            "bg_gates_status": "UNRESOLVED",
            "checked_poses": 0,
            "consumable_mass_kg_imputed": False,
            "deep_space_ship_status": "exploratory_deferred",
            "eligible_for_fabrication": False,
            "fabrication_release": False,
            "gates_unresolved": True,
            "hardware_readiness_claimed": False,
            "human_review_required": True,
            "manufacturing_release": False,
            "physical_operation_authorized": False,
            "readiness": HUMANOID_READINESS,
            "scope": "simulation_only",
            "simulation_only": True,
            "sterile_fluid_path_verified": False,
            "sustainability": "not_assessed",
            "synthetic": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
        },
        "source_inputs": {
            "hub_repo": HUB_REPO,
            "hub_allocation_commit": HUB_ALLOCATION_COMMIT,
            "humanoid_gaps_csv": {
                "path": DEFAULT_HUMANOID_GAPS_CSV_RELPATH,
                "bytes": gaps_bytes,
                "sha256": gaps_sha,
            },
            "site_summary_csv": {
                "path": DEFAULT_SITE_SUMMARY_CSV_RELPATH,
                "bytes": summary_bytes,
                "sha256": summary_sha,
            },
            "scenario_json": {
                "path": DEFAULT_SCENARIO_V3_RELPATH,
                "bytes": scenario_bytes,
                "sha256": scenario_sha,
            },
            "operations_contribution_json": {
                "path": DEFAULT_OPERATIONS_CONTRIBUTION_RELPATH,
                "bytes": len(contrib_raw),
                "sha256": contrib_sha,
            },
            "spares_requests_json": {
                "path": DEFAULT_SPARES_LEDGER_RELPATH,
                "bytes": len(spares_raw),
                "sha256": spares_sha,
            },
            "oce_fab_schedule_reference": {
                "repo": "open-construction-equipment",
                "fab_schedule_ref": "examples/settlement-002/fab-schedule.json",
                "operations_contribution_ref": "examples/settlement-003/operations-contribution.json",
                "note": (
                    "Read-only cross-repo schedule capacity and slot-category alignment "
                    "(35 h/wk Earth, 42 h/wk Moon, 40.25 h/wk Mars, 29.75 h/wk compact indoor; "
                    "BAY-FAB-01 17.5 h/wk; WO-ROB-001 5.25 h/wk); OCE files remain untouched."
                ),
            },
        },
        "portfolio_gap_summary": {
            "ranked_gap_count": len(increments),
            "total_crew_hours_across_sites_per_week": fmt_decimal(total_site_crew_hours),
            "total_unallocated_hours_across_sites_per_week": fmt_decimal(total_site_unalloc_hours),
            "s3_crew_judgement_only_excluded_hours_per_week": fmt_decimal(s3_excluded_hours),
            "unique_s2_and_below_crew_hours_ceiling_per_week": fmt_decimal(unique_ceiling),
            "non_disjoint_skill_row_sum_hours_per_week": fmt_decimal(naive_crew_sum),
            "multi_skill_overlap_hours_per_week": fmt_decimal(total_overlap_hours),
            "non_additivity_note": (
                "The 6 ranked skill rows sum to 375.1875 h/wk because 2 multi-skill "
                "bio-lab tasks appear under two missing prerequisite skills each "
                "(24 + 21 = 45 h/wk overlap). The true portfolio ceiling for all "
                "<= S2_human_in_loop crew + unallocated workload is 330.1875 h/wk "
                "(with 117.5 h/wk remaining in S3_crew_judgement_only tasks that are "
                "never automatable, out of 447.6875 h/wk total crew workload)."
            ),
            "overlapping_multi_skill_tasks": [
                {
                    "task_id": entry["task_id"],
                    "missing_skills": list(entry["missing_skills"]),
                    "increment_ids": list(entry["increment_ids"]),
                    "site_count": entry["site_count"],
                    "overlap_hours_per_week": fmt_decimal(entry["overlap_hours_per_week"]),
                    "note": entry["note"],
                }
                for entry in OVERLAPPING_MULTI_SKILL_TASKS
            ],
            "fleet_capacity_headroom_note": (
                "Closing skill gaps (CAP-INC-01..06) is necessary but not sufficient to "
                "transfer all 330.1875 h/wk off crew: Phase 3 site-summary.csv already "
                "flags earth-subsurface (27.25 h/wk humanoid) and orbital-station "
                "(15.5 h/wk humanoid) as exceeds_settlement_002_surplus, and current "
                "R0 humanoid capability hours remain smaller than total crew demand at "
                "every enclosed site. Absorbing newly unlocked workload requires future "
                "fleet-sizing and shared-bus energy expansion alongside R0-to-R4 qualification."
            ),
        },
        "capability_increments": increments,
        "fab_bay_coupling_summary": {
            "comparison_basis": (
                "Comparative alternative sites are evaluated individually per site and "
                "are not summed as concurrent multi-planet deployments (matching "
                "examples/settlement-002/spares-requests.json); the 7-site study sum "
                "(373 h) is reported strictly for cross-increment conservation."
            ),
            "schedule_basis_note": (
                "Capability-increment fabricated parts represent one-time initial end-effector "
                "and fixture build batches (declared assumptions at R0, fabrication_release=false), "
                "contrasted with recurring weekly wear-part spares in "
                "examples/settlement-002/spares-requests.json and Phase 3 allocated "
                "fabrication_bay_hours in examples/settlement-003/allocation/site-summary.csv. "
                "CAP-INC-04 (data_review_evidence) requires 0 fabrication-bay hours (software_only)."
            ),
            "consumable_mass_kg": None,
            "consumable_mass_status": "not_assessed",
            "oce_weekly_schedule_reference": {
                "earth_terrestrial_hours_per_week": "35",
                "moon_subsurface_hours_per_week": "42",
                "mars_subsurface_hours_per_week": "40.25",
                "compact_indoor_hours_per_week": "29.75",
                "bay_fab_01_weekly_hours_per_active_site": fmt_decimal(
                    OCE_BAY_FAB_01_WEEKLY_HOURS
                ),
                "wo_rob_001_robotics_bay_weekly_hours_per_active_site": fmt_decimal(
                    OCE_WO_ROB_001_WEEKLY_HOURS
                ),
                "wo_rob_002_robotics_bay_maint_weekly_hours_per_active_site": fmt_decimal(
                    OCE_WO_ROB_002_WEEKLY_HOURS
                ),
                "source_refs": [
                    "open-construction-equipment:examples/settlement-002/fab-schedule.json",
                    "open-construction-equipment:examples/settlement-003/operations-contribution.json",
                ],
            },
            "totals": {
                "total_roadmap_fabrication_bay_hours_across_sites": fmt_decimal(
                    total_roadmap_fab_hours
                ),
                "enclosed_site_one_time_build_hours": fmt_decimal(
                    site_build_hours["earth-subsurface"]
                ),
                "rural_florida_one_time_build_hours": fmt_decimal(
                    site_build_hours["earth-surface-rural-florida"]
                ),
                "by_process_hours_across_sites": {
                    proc: fmt_decimal(val) for proc, val in sorted(by_process_totals.items())
                },
                "by_oce_slot_category_hours_across_sites": {
                    slot: fmt_decimal(val) for slot, val in sorted(by_slot_totals.items())
                },
                "total_phase3_allocated_fabrication_bay_hours_per_week": fmt_decimal(
                    total_phase3_fab_hours
                ),
                "total_humanoid_local_spares_hours_per_week": fmt_decimal(
                    total_local_spares_hours
                ),
                "satellite_platform_cargo_resupplied_spares_hours_per_week": fmt_decimal(
                    satellite_cargo_spares_hours
                ),
            },
            "by_site": by_site_coupling,
        },
        "gates": [
            (
                "BG-001..015 remain UNRESOLVED (human authority required; "
                "construction_authorized=false, physical_operation_authorized=false)."
            ),
            (
                "Sustainability remains not_assessed across all 9 settlement-003 sites; "
                "fabricated part masses and workshop consumables remain null (not_assessed)."
            ),
            (
                "All 6 proposed capability increments (CAP-INC-01..06) remain strictly at "
                "readiness=R0 / Pocket Pal digital_concept with checked_poses == 0, "
                "simulation_only=true, physical_operation_authorized=false, "
                "human_review_required=true, manufacturing_release=false, "
                "fabrication_release=false, eligible_for_fabrication=false, and all "
                "Stage 1-4 qualification gates blocked."
            ),
            (
                "CAP-INC-04 (data_review_evidence) is a software/governance S2-to-S0 "
                "pre-screening boundary (0 fabrication-bay hours); human reviewers retain "
                "final evidence curation and gate approvals."
            ),
            (
                "CAP-INC-06 (sterile_technique) carries a high bio-containment governance "
                "barrier (sterile_fluid_path=false until independent sterilization, "
                "contamination-control, and wet-lab authority gates are verified); "
                "CAP-INC-02 (liquid_handling) likewise keeps sterile_fluid_path=false."
            ),
            (
                "Integrated deep-space-ship remains exploratory_deferred (0 h/wk "
                "capability, 0 roadmap fabrication hours) pending the five physical "
                "ledgers referenced in examples/multisite-rehearsal-matrix.json."
            ),
            (
                "Owner review and approval of synthetic settlement-003 humanoid "
                "capability roadmap pending (AI-assisted personal hobby and learning prototype)."
            ),
        ],
    }

    errors = validate_capability_roadmap(roadmap)
    if errors:
        raise TaskContractError(
            "built invalid settlement-003 capability roadmap: " + "; ".join(errors)
        )
    # Smoke-check canonical JSON serialization via vendored settlement_operations.canonical_json
    _ = canonical_json(roadmap)
    return roadmap
