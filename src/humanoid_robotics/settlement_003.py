"""Settlement-003 operations-contribution/1 emitter for humanoid-robotics.

AI-assisted personal hobby and learning prototype. Maps the 14 simulation-only
operations in ``examples/robot-operations-registry.json`` honestly onto the
22-skill ``settlement-003`` vocabulary as ``humanoid`` capabilities at
``readiness: "R0"`` and ``max_safety_class: "S2_human_in_loop"`` (one
capability per site to prevent double-counting), derives weekly humanoid hours
for the 7 ``settlement-002`` sites as exact ``7x`` multiples of
``robot_hours_per_day`` from ``examples/settlement-002/contribution.json``, and
derives recurring wear-part spares fabrication requests from
``examples/settlement-002/spares-requests.json``.

Pocket Pal remains at ``digital_concept`` / ``R0`` with
``simulation_only=true``, ``physical_operation_authorized=false``,
``human_review_required=true``, ``manufacturing_release=false``,
``fabrication_release=false``, and ``eligible_for_fabrication=false``.
``BG-001..015`` remain UNRESOLVED, ``sustainability`` remains ``not_assessed``,
and ``deep-space-ship`` remains ``exploratory_deferred`` (``0`` h/wk).
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from .robot_operations import (
    REQUIRED_FALSE_FLAGS,
    REQUIRED_TRUE_FLAGS,
    SCHEMA as REGISTRY_SCHEMA,
)
from .settlement import (
    DEFAULT_REGISTRY_RELPATH,
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _check_no_forbidden_flags,
    _dec,
    _load_json_object,
)
from .settlement_multisite import (
    CONTRIBUTION_V2_SCHEMA,
    DEFAULT_CONTRIBUTION_V2_RELPATH,
    DEFAULT_SPARES_LEDGER_RELPATH,
    ORBITAL_STATION_POCKET_PAL_OPS,
    SATELLITE_PLATFORM_POCKET_PAL_OPS,
    SEVEN,
    SPARES_LEDGER_SCHEMA,
)
from .settlement_operations import (
    CONTRIBUTION_SCHEMA as OPERATIONS_CONTRIBUTION_SCHEMA,
    OperationsError,
    SCENARIO_ID as EXPECTED_SCENARIO_V3_ID,
    SCENARIO_SCHEMA as SCENARIO_V3_SCHEMA,
    canonicalize_contribution,
    fmt_decimal,
    load_scenario,
    validate_contribution,
)
from .task import TaskContractError, _list, _object, _text

PINNED_SCENARIO_V3_SHA256 = (
    "c5ec0463af9f6ed752ff8cb39713ca837bd8c80b98f7d0114fa46f3c4c8219c6"
)
PINNED_SCENARIO_V3_BYTES = 11221
PINNED_VALIDATOR_SHA256 = (
    "fb45a5010c0db2917913efa9fc7dfab8d63b81b9a0612ff7718751b9122ec402"
)
PINNED_VALIDATOR_BYTES = 43666

DEFAULT_SCENARIO_V3_RELPATH = "examples/settlement-003/scenario.json"
DEFAULT_OPERATIONS_CONTRIBUTION_RELPATH = (
    "examples/settlement-003/operations-contribution.json"
)
DEFAULT_PROFILE_RELPATH = "robots/pocket-pal/profile.json"
DEFAULT_MULTISITE_MATRIX_RELPATH = "examples/multisite-rehearsal-matrix.json"

DEFAULT_GENERATED_BY_V3 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-003 "
    "--out examples/settlement-003/operations-contribution.json"
)

HUMANOID_PERFORMER_CLASS = "humanoid"
HUMANOID_READINESS = "R0"
HUMANOID_MAX_SAFETY_CLASS = "S2_human_in_loop"

SETTLEMENT_002_SITES: tuple[str, ...] = (
    "earth-subsurface",
    "earth-underwater",
    "mars-subsurface",
    "moon-subsurface",
    "orbital-station",
    "satellite-platform",
    "sky-island",
)
FABRICATION_BAY_SITES: tuple[str, ...] = (
    "earth-subsurface",
    "earth-underwater",
    "mars-subsurface",
    "moon-subsurface",
    "orbital-station",
    "sky-island",
)
CREWED_ACTIVE_SITES: tuple[str, ...] = (
    "earth-subsurface",
    "earth-surface-rural-florida",
    "earth-underwater",
    "mars-subsurface",
    "moon-subsurface",
    "orbital-station",
    "sky-island",
)
MICROGRAVITY_SITES = frozenset({"orbital-station", "satellite-platform", "deep-space-ship"})

# Declared-assumption synthetic weekly rehearsal hours for the terrestrial field
# site (4.0 h/day * 7 days/week = 28 h/wk dry-yard/workshop/bench rehearsals).
RURAL_FLORIDA_HOURS_PER_WEEK = Decimal("28")
CREWED_SELF_MAINTENANCE_HOURS_PER_WEEK = Decimal("3")
SATELLITE_SELF_MAINTENANCE_HOURS_PER_WEEK = Decimal("1")

# Honest 1-to-1 mapping of all 14 operations in examples/robot-operations-registry.json
# onto the 22-skill settlement-003 controlled vocabulary.
#
# Deliberately omits liquid_handling, sterile_technique, instrument_operation,
# planting_harvesting, irrigation_maintenance, crop_scouting, additive_fabrication,
# machining_welding, earthmoving_bulk, grading, trenching, lifting_heavy,
# aerial_survey, aerial_spot_inspection, data_review_evidence, scheduling_planning,
# and teaching_training so Phase 3 (humanoid_skill_gaps) and Phase 4
# (capability-roadmap) see real, evidence-backed R0 skill gaps.
OPERATION_SKILL_MAPPING: dict[str, dict[str, Any]] = {
    "oce-ri015-confined-space-valve-and-tool-handoff": {
        "domain": "construction",
        "platform_id": "pocket-pal",
        "base_skills": ("machine_maintenance", "manipulation_general", "material_transport"),
        "microgravity_skills": ("eva_microgravity_servicing",),
        "rationale": (
            "Confined-space valve actuation, panel access, and tool handoff "
            "(RI-015 / BW-015; anchored microgravity servicing on orbital-station); "
            "specialist construction and inspection stay human-led."
        ),
    },
    "oce-ri019-inspection-carry-and-tool-handoff": {
        "domain": "construction",
        "platform_id": "pocket-pal",
        "base_skills": ("manipulation_general", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Inspection carry and tool handoff (RI-019 / BW-019); no "
            "instrument_operation claimed because qualified specialists run diagnostics."
        ),
    },
    "oce-ri020-inspection-carry-and-sensor-placement": {
        "domain": "construction",
        "platform_id": "pocket-pal",
        "base_skills": ("manipulation_general", "material_transport"),
        "microgravity_skills": ("eva_microgravity_servicing",),
        "rationale": (
            "Inspection carry and inert sensor placement (RI-020 / BW-020; "
            "tethered microgravity servicing on satellite-platform); commissioning "
            "authorities operate diagnostic instruments."
        ),
    },
    "farm-pocket-pal-inert-tote-handoff": {
        "domain": "farm",
        "platform_id": "pocket-pal",
        "base_skills": ("manipulation_general", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Inert tagged tote handoff rehearsal in farm dry-yard-zone-C only; "
            "no planting_harvesting, crop_scouting, or irrigation_maintenance claimed."
        ),
    },
    "farm-bf001-dry-yard-loader-staging": {
        "domain": "farm",
        "platform_id": "bf-001",
        "base_skills": ("material_transport",),
        "microgravity_skills": (),
        "rationale": (
            "BF-001 tracked farm-yard staging concept during midday solar surplus; "
            "earthmoving_bulk, grading, trenching, and lifting_heavy remain in "
            "open-construction-equipment."
        ),
    },
    "farm-bf001-storm-standby-contrast": {
        "domain": "farm",
        "platform_id": "bf-001",
        "base_skills": ("material_transport",),
        "microgravity_skills": (),
        "rationale": (
            "BF-001 storm-outage standby contrast window (zero active work when "
            "curtailed solar is 0 kWh); does not claim autonomous scheduling_planning."
        ),
    },
    "habitat-scrubber-spares-restock": {
        "domain": "habitat_maintenance",
        "platform_id": "pocket-pal",
        "base_skills": ("machine_maintenance", "manipulation_general", "material_transport"),
        "microgravity_skills": ("eva_microgravity_servicing",),
        "rationale": (
            "CO2 scrubber canister/spares restock and mechanical swap labor; "
            "leak-detector and analyzer diagnostics remain instrument_operation gaps."
        ),
    },
    "habitat-treatment-spares-restock": {
        "domain": "habitat_maintenance",
        "platform_id": "pocket-pal",
        "base_skills": ("machine_maintenance", "manipulation_general", "material_transport"),
        "microgravity_skills": ("eva_microgravity_servicing",),
        "rationale": (
            "Water-treatment subsystem mechanical spares restock and repair labor; "
            "no liquid_handling (metered fluid/reagent transfer) or farm "
            "irrigation_maintenance claimed."
        ),
    },
    "habitat-rejection-spares-restock": {
        "domain": "habitat_maintenance",
        "platform_id": "pocket-pal",
        "base_skills": ("machine_maintenance", "manipulation_general", "material_transport"),
        "microgravity_skills": ("eva_microgravity_servicing",),
        "rationale": (
            "Thermal-rejection subsystem spares restock and mechanical servicing "
            "(including anchored/tethered microgravity servicing on orbital-station "
            "and satellite-platform)."
        ),
    },
    "lab-bioprinting-inert-custody-receipt": {
        "domain": "lab_bench_receipt",
        "platform_id": "pocket-pal",
        "base_skills": ("fine_manipulation_bench", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Inert bioprinting custody-receipt cassette handoff only; no "
            "liquid_handling, sterile_technique, instrument_operation, or "
            "additive_fabrication claimed."
        ),
    },
    "lab-artificial-womb-facilities-custody-chain": {
        "domain": "lab_bench_receipt",
        "platform_id": "pocket-pal",
        "base_skills": ("fine_manipulation_bench", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Simulated facilities support inert custody-chain bench handoff only; "
            "no wet-lab liquid_handling, sterile_technique, or clinical claim."
        ),
    },
    "lab-organoid-size-interval-handoff": {
        "domain": "lab_bench_receipt",
        "platform_id": "pocket-pal",
        "base_skills": ("fine_manipulation_bench", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Development-only inert organoid size-interval handoff receipt only; "
            "no liquid_handling, sterile_technique, or microscope instrument_operation claimed."
        ),
    },
    "lab-baseevidence-desk-receipt": {
        "domain": "lab_bench_receipt",
        "platform_id": "pocket-pal",
        "base_skills": ("fine_manipulation_bench", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Inert evidence-inventory desk receipt handoff only; "
            "data_review_evidence remains human and software-agent led."
        ),
    },
    "lab-iris-desk-receipt": {
        "domain": "lab_bench_receipt",
        "platform_id": "pocket-pal",
        "base_skills": ("fine_manipulation_bench", "material_transport"),
        "microgravity_skills": (),
        "rationale": (
            "Inert barcode logistics desk receipt handoff only; no "
            "data_review_evidence or optical instrument_operation claimed."
        ),
    },
}

EXPLICIT_NON_CLAIMED_SKILLS: tuple[str, ...] = (
    "additive_fabrication",
    "aerial_spot_inspection",
    "aerial_survey",
    "crop_scouting",
    "data_review_evidence",
    "earthmoving_bulk",
    "grading",
    "instrument_operation",
    "irrigation_maintenance",
    "lifting_heavy",
    "liquid_handling",
    "machining_welding",
    "planting_harvesting",
    "scheduling_planning",
    "sterile_technique",
    "teaching_training",
    "trenching",
)


def _validate_registry_and_mapping(
    registry: dict[str, Any],
    declared_skills: set[str],
) -> dict[str, dict[str, Any]]:
    """Validate examples/robot-operations-registry.json and check 14-op mapping coverage."""
    if registry.get("schema") != REGISTRY_SCHEMA:
        raise TaskContractError(f"registry schema must be {REGISTRY_SCHEMA}")
    if registry.get("scope") != "simulation_only":
        raise TaskContractError("registry scope must be simulation_only")
    _check_no_forbidden_flags(registry, "robot-operations registry")

    operations = _list(registry.get("operations"), "registry.operations")
    by_id: dict[str, dict[str, Any]] = {}
    for index, raw_op in enumerate(operations):
        field = f"registry.operations[{index}]"
        op = _object(raw_op, field)
        op_id = _text(op.get("operation_id"), f"{field}.operation_id")
        if op_id in by_id:
            raise TaskContractError(f"duplicate registry operation_id: {op_id}")
        for flag in REQUIRED_TRUE_FLAGS:
            if op.get(flag) is not True:
                raise TaskContractError(f"{field}.{flag} must be true")
        for flag in REQUIRED_FALSE_FLAGS:
            if op.get(flag) is not False:
                raise TaskContractError(f"{field}.{flag} must be false")
        by_id[op_id] = op

    expected_ids = set(OPERATION_SKILL_MAPPING.keys())
    actual_ids = set(by_id.keys())
    if missing := sorted(expected_ids - actual_ids):
        raise TaskContractError(
            "robot-operations registry missing mapped operations: " + ", ".join(missing)
        )
    if unmapped := sorted(actual_ids - expected_ids):
        raise TaskContractError(
            "robot-operations registry contains unmapped operations: " + ", ".join(unmapped)
        )

    for op_id, mapping in OPERATION_SKILL_MAPPING.items():
        op = by_id[op_id]
        if op.get("domain") != mapping["domain"]:
            raise TaskContractError(
                f"registry operation {op_id!r} domain mismatch: "
                f"expected {mapping['domain']!r}, got {op.get('domain')!r}"
            )
        if op.get("platform_id") != mapping["platform_id"]:
            raise TaskContractError(
                f"registry operation {op_id!r} platform_id mismatch: "
                f"expected {mapping['platform_id']!r}, got {op.get('platform_id')!r}"
            )
        for skill in (*mapping["base_skills"], *mapping["microgravity_skills"]):
            if skill not in declared_skills:
                raise TaskContractError(
                    f"mapped skill {skill!r} for operation {op_id!r} is not declared in scenario"
                )

    return by_id


def _validate_pocket_pal_profile(profile: dict[str, Any]) -> None:
    """Confirm Pocket Pal remains at digital_concept with missing hardware/release evidence."""
    if profile.get("schema") != "humanoid-robotics/robot-profile/1":
        raise TaskContractError("robot profile schema must be humanoid-robotics/robot-profile/1")
    if profile.get("id") != "pocket-pal":
        raise TaskContractError("robot profile id must be pocket-pal")
    if profile.get("stage") != "digital_concept":
        raise TaskContractError("Pocket Pal stage must remain digital_concept (R0)")
    evidence = _object(profile.get("evidence"), "robot profile evidence")
    if evidence.get("manufacturing_release") != "missing":
        raise TaskContractError("Pocket Pal manufacturing_release evidence must remain missing")


def _extract_s2_robot_hours_per_day(contribution_v2: dict[str, Any]) -> dict[str, Decimal]:
    """Extract exact robot_hours_per_day supply values from settlement-002 contribution."""
    if contribution_v2.get("schema") != CONTRIBUTION_V2_SCHEMA:
        raise TaskContractError(
            f"settlement-002 contribution schema must be {CONTRIBUTION_V2_SCHEMA}"
        )
    if contribution_v2.get("scenario_id") != "settlement-002":
        raise TaskContractError("settlement-002 contribution scenario_id must be settlement-002")
    if contribution_v2.get("repo") != REPO_NAME or contribution_v2.get("zone_id") != ZONE_ID:
        raise TaskContractError("settlement-002 contribution must belong to humanoid-robotics/robotics-bay")
    if contribution_v2.get("synthetic") is not True:
        raise TaskContractError("settlement-002 contribution synthetic flag must be true")

    profiles = _list(contribution_v2.get("site_profiles"), "settlement-002 site_profiles")
    robot_hours: dict[str, Decimal] = {}
    for index, raw_profile in enumerate(profiles):
        field = f"settlement-002 site_profiles[{index}]"
        profile = _object(raw_profile, field)
        site_id = _text(profile.get("site_id"), f"{field}.site_id")
        if site_id in robot_hours:
            raise TaskContractError(f"duplicate site_id in settlement-002 contribution: {site_id}")
        resources = _list(profile.get("resources"), f"{field}.resources")
        matches = [
            _object(entry, f"{field}.resources[{r_idx}]")
            for r_idx, entry in enumerate(resources)
            if isinstance(entry, dict)
            and entry.get("resource") == "robot_hours_per_day"
            and entry.get("direction") == "supply"
        ]
        if len(matches) != 1:
            raise TaskContractError(
                f"expected exactly 1 robot_hours_per_day supply entry for site {site_id!r}, "
                f"found {len(matches)}"
            )
        robot_hours[site_id] = _dec(
            matches[0].get("value"),
            f"{field}.robot_hours_per_day",
            allow_zero=True,
        )

    missing = sorted(set(SETTLEMENT_002_SITES) - set(robot_hours.keys()))
    if missing:
        raise TaskContractError(
            "settlement-002 contribution missing sites: " + ", ".join(missing)
        )
    return robot_hours


def _extract_spares_fabrication_hours_per_week(
    spares_ledger: dict[str, Any],
) -> dict[str, Decimal]:
    """Validate spares-requests.json boundaries and extract fabrication_bay_hours_per_week."""
    if spares_ledger.get("schema") != SPARES_LEDGER_SCHEMA:
        raise TaskContractError(f"spares ledger schema must be {SPARES_LEDGER_SCHEMA}")
    if spares_ledger.get("repo") != REPO_NAME or spares_ledger.get("scenario_id") != "settlement-002":
        raise TaskContractError("spares ledger must belong to humanoid-robotics settlement-002")

    boundaries = _object(spares_ledger.get("boundaries"), "spares_ledger.boundaries")
    for true_flag in ("simulation_only", "human_review_required", "gates_unresolved", "synthetic"):
        if boundaries.get(true_flag) is not True:
            raise TaskContractError(f"spares_ledger.boundaries.{true_flag} must be true")
    for false_flag in (
        "physical_operation_authorized",
        "fabrication_release",
        "eligible_for_fabrication",
        "manufacturing_release",
        "hardware_readiness_claimed",
    ):
        if boundaries.get(false_flag) is not False:
            raise TaskContractError(f"spares_ledger.boundaries.{false_flag} must be false")

    summary = _object(spares_ledger.get("cross_site_summary"), "spares_ledger.cross_site_summary")
    summary_rows = _list(summary.get("by_site"), "spares_ledger.cross_site_summary.by_site")
    by_summary: dict[str, Decimal] = {}
    for index, raw_row in enumerate(summary_rows):
        field = f"spares_ledger.cross_site_summary.by_site[{index}]"
        row = _object(raw_row, field)
        site_id = _text(row.get("site_id"), f"{field}.site_id")
        if site_id in by_summary:
            raise TaskContractError(f"duplicate site_id in spares summary: {site_id}")
        by_summary[site_id] = _dec(
            row.get("fabrication_bay_hours_per_week"),
            f"{field}.fabrication_bay_hours_per_week",
            allow_zero=True,
        )

    ledgers = _list(spares_ledger.get("site_ledgers"), "spares_ledger.site_ledgers")
    for index, raw_ledger in enumerate(ledgers):
        field = f"spares_ledger.site_ledgers[{index}]"
        ledger = _object(raw_ledger, field)
        site_id = _text(ledger.get("site_id"), f"{field}.site_id")
        totals = _object(ledger.get("site_spares_totals"), f"{field}.site_spares_totals")
        ledger_hours = _dec(
            totals.get("fabrication_bay_hours_per_week"),
            f"{field}.site_spares_totals.fabrication_bay_hours_per_week",
            allow_zero=True,
        )
        if site_id in by_summary and by_summary[site_id] != ledger_hours:
            raise TaskContractError(
                f"spares ledger mismatch for {site_id!r}: summary={by_summary[site_id]}, "
                f"site_spares_totals={ledger_hours}"
            )

    missing = sorted(set(FABRICATION_BAY_SITES) - set(by_summary.keys()))
    if missing:
        raise TaskContractError(
            "spares ledger missing fabrication-bay sites: " + ", ".join(missing)
        )
    return by_summary


def _active_operations_for_site(
    site_id: str,
    registry_ops: dict[str, dict[str, Any]],
) -> tuple[str, ...]:
    """Return the active registry operation IDs for a settlement-003 site."""
    if site_id in ("earth-subsurface", "mars-subsurface", "moon-subsurface", "earth-surface-rural-florida"):
        return tuple(sorted(registry_ops.keys()))
    if site_id in ("earth-underwater", "sky-island"):
        return tuple(
            sorted(
                op_id
                for op_id, op in registry_ops.items()
                if op["platform_id"] == "pocket-pal"
            )
        )
    if site_id in ("orbital-station", "deep-space-ship"):
        return ORBITAL_STATION_POCKET_PAL_OPS
    if site_id == "satellite-platform":
        return SATELLITE_PLATFORM_POCKET_PAL_OPS
    raise TaskContractError(f"unsupported settlement-003 site_id: {site_id!r}")


def derive_site_skills(
    site_id: str,
    registry_ops: dict[str, dict[str, Any]],
) -> list[str]:
    """Derive the sorted settlement-003 skill list for ``site_id`` from mapped ops."""
    skills: set[str] = set()
    include_microgravity = site_id in MICROGRAVITY_SITES
    for op_id in _active_operations_for_site(site_id, registry_ops):
        mapping = OPERATION_SKILL_MAPPING[op_id]
        skills.update(mapping["base_skills"])
        if include_microgravity:
            skills.update(mapping["microgravity_skills"])
    return sorted(skills)


def build_settlement_operations_contribution(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    profile_path: Path | None = None,
    contribution_v2_path: Path | None = None,
    spares_requests_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate humanoid-robotics' canonical operations-contribution/1 object."""
    root = Path(repo_root).resolve()
    scen_path = Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_V3_RELPATH
    reg_path = Path(registry_path) if registry_path is not None else root / DEFAULT_REGISTRY_RELPATH
    prof_path = Path(profile_path) if profile_path is not None else root / DEFAULT_PROFILE_RELPATH
    s2_path = (
        Path(contribution_v2_path)
        if contribution_v2_path is not None
        else root / DEFAULT_CONTRIBUTION_V2_RELPATH
    )
    spares_path = (
        Path(spares_requests_path)
        if spares_requests_path is not None
        else root / DEFAULT_SPARES_LEDGER_RELPATH
    )

    try:
        scenario, scenario_sha = load_scenario(scen_path)
    except (OSError, OperationsError) as exc:
        raise TaskContractError(f"invalid settlement-003 scenario {scen_path}: {exc}") from exc

    if scenario.get("schema") != SCENARIO_V3_SCHEMA or scenario.get("scenario_id") != EXPECTED_SCENARIO_V3_ID:
        raise TaskContractError(
            f"expected {SCENARIO_V3_SCHEMA} / {EXPECTED_SCENARIO_V3_ID} at {scen_path}"
        )

    declared_sites = [site["site_id"] for site in scenario["sites"]]
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}

    registry, _ = _load_json_object(reg_path, "robot-operations registry")
    registry_ops = _validate_registry_and_mapping(registry, declared_skills)

    profile, _ = _load_json_object(prof_path, "Pocket Pal robot profile")
    _validate_pocket_pal_profile(profile)

    contribution_v2, _ = _load_json_object(s2_path, "settlement-002 contribution")
    s2_robot_hours_per_day = _extract_s2_robot_hours_per_day(contribution_v2)

    spares_ledger, _ = _load_json_object(spares_path, "settlement-002 spares ledger")
    spares_fab_hours_per_week = _extract_spares_fabrication_hours_per_week(spares_ledger)

    # ONE humanoid capability per site (prevents double-counting humanoid hours).
    capabilities: list[dict[str, Any]] = []
    for site_id in declared_sites:
        skills = derive_site_skills(site_id, registry_ops)
        if site_id in s2_robot_hours_per_day:
            hours_per_week = fmt_decimal(s2_robot_hours_per_day[site_id] * SEVEN)
            status = "derived"
            source_ref = DEFAULT_CONTRIBUTION_V2_RELPATH
        elif site_id == "earth-surface-rural-florida":
            hours_per_week = fmt_decimal(RURAL_FLORIDA_HOURS_PER_WEEK)
            status = "declared_assumption"
            source_ref = DEFAULT_REGISTRY_RELPATH
        elif site_id == "deep-space-ship":
            hours_per_week = "0"
            status = "declared_assumption"
            source_ref = DEFAULT_MULTISITE_MATRIX_RELPATH
        else:
            raise TaskContractError(f"unhandled settlement-003 site_id: {site_id!r}")

        capabilities.append(
            {
                "capability_id": f"{REPO_NAME}:humanoid-{site_id}",
                "performer_class": HUMANOID_PERFORMER_CLASS,
                "skills": skills,
                "site_ids": [site_id],
                "max_safety_class": HUMANOID_MAX_SAFETY_CLASS,
                "hours_per_week": hours_per_week,
                "readiness": HUMANOID_READINESS,
                "status": status,
                "source_ref": source_ref,
            }
        )

    # Robotics-bay tasks: humanoid self-maintenance plus derived wear-part spares fabrication.
    tasks: list[dict[str, Any]] = [
        {
            "task_id": f"{REPO_NAME}:actuator-seal-maintenance",
            "title": "Humanoid actuator, harness, gripper-pad, and dust-seal inspection and self-maintenance",
            "zone_id": ZONE_ID,
            "site_ids": list(CREWED_ACTIVE_SITES),
            "required_skills": ["machine_maintenance"],
            "safety_class": "S2_human_in_loop",
            "hours_per_week": fmt_decimal(CREWED_SELF_MAINTENANCE_HOURS_PER_WEEK),
            "status": "declared_assumption",
            "source_ref": DEFAULT_SPARES_LEDGER_RELPATH,
            "longevity_hallmarks": [],
        },
        {
            "task_id": f"{REPO_NAME}:satellite-actuator-seal-inspection",
            "title": "Tethered microgravity actuator and gripper-pad self-inspection (teleoperated)",
            "zone_id": ZONE_ID,
            "site_ids": ["satellite-platform"],
            "required_skills": ["machine_maintenance"],
            "safety_class": "S2_human_in_loop",
            "hours_per_week": fmt_decimal(SATELLITE_SELF_MAINTENANCE_HOURS_PER_WEEK),
            "status": "declared_assumption",
            "source_ref": DEFAULT_SPARES_LEDGER_RELPATH,
            "longevity_hallmarks": [],
        },
    ]

    for site_id in FABRICATION_BAY_SITES:
        tasks.append(
            {
                "task_id": f"{REPO_NAME}:wear-part-spares-fabrication-{site_id}",
                "title": f"Wear-part spares fabrication request for robotics bay ({site_id})",
                "zone_id": ZONE_ID,
                "site_ids": [site_id],
                "required_skills": ["additive_fabrication"],
                "safety_class": "S1_supervised_low_risk",
                "hours_per_week": fmt_decimal(spares_fab_hours_per_week[site_id]),
                "status": "derived",
                "source_ref": DEFAULT_SPARES_LEDGER_RELPATH,
                "longevity_hallmarks": [],
            }
        )

    contribution = canonicalize_contribution(
        {
            "schema": OPERATIONS_CONTRIBUTION_SCHEMA,
            "scenario_id": scenario["scenario_id"],
            "scenario_sha256": scenario_sha,
            "repo": REPO_NAME,
            "zone_id": ZONE_ID,
            "generated_by": DEFAULT_GENERATED_BY_V3,
            "disclaimer": (
                "AI-assisted personal hobby and learning operations contribution for "
                "humanoid-robotics (settlement-003). All humanoid capabilities, skill "
                "mappings from the 14 registry operations, maintenance hours, and "
                "wear-part spares fabrication requests are synthetic and illustrative "
                "(Pocket Pal digital_concept / R0, simulation_only=true, "
                "physical_operation_authorized=false, human_review_required=true, "
                "manufacturing_release=false, fabrication_release=false, "
                "eligible_for_fabrication=false). BG-001..015 remain UNRESOLVED, "
                "sustainability remains not_assessed, and deep-space-ship remains "
                "exploratory_deferred. No physical robot, fabrication, clinical, "
                "wet-lab, habitation, life-support, or construction readiness is claimed."
            ),
            "tasks": tasks,
            "capabilities": capabilities,
            "longevity_links": [],
            "longevity_note": (
                "humanoid-robotics models supervised, simulation-only inert manipulation, "
                "spares restock, and custody-handoff support for habitat, farm, "
                "construction, and bio-lab operations rather than biological aging "
                "hallmarks directly. All 5 lab-bench operations in "
                "examples/robot-operations-registry.json are strictly inert logistics "
                "receipts with no liquid_handling, sterile_technique, "
                "instrument_operation, or clinical/biological intervention claim; "
                "longevity evidence and modeling links are authored in the bio-lab, "
                "gene-editing-evidence, medical-research, neonatal-support-research, "
                "and training-center repositories."
            ),
            "gates": [
                (
                    "BG-001..015 remain UNRESOLVED (human authority required; "
                    "construction_authorized=false, physical_operation_authorized=false)."
                ),
                (
                    "Sustainability remains not_assessed across all 9 settlement-003 "
                    "sites and robotics-bay operations."
                ),
                (
                    "Pocket Pal remains at digital_concept / R0 stage with "
                    "checked_poses == 0, simulation_only=true, "
                    "physical_operation_authorized=false, human_review_required=true, "
                    "manufacturing_release=false, fabrication_release=false, "
                    "eligible_for_fabrication=false, and all Stage 1-4 qualification "
                    "gates blocked."
                ),
                (
                    "All 14 operations in examples/robot-operations-registry.json keep "
                    "simulation_only=true, physical_operation_authorized=false, "
                    "manufacturing_release=false, human_review_required=true, and "
                    "gates_unresolved=true; wet-lab liquid_handling, sterile_technique, "
                    "instrument_operation, and live-crop planting_harvesting, "
                    "irrigation_maintenance, and crop_scouting remain explicit R0 skill gaps."
                ),
                (
                    "Integrated deep-space-ship remains exploratory_deferred (0 h/wk "
                    "capability, no active tasks) pending the five physical ledgers "
                    "referenced in examples/multisite-rehearsal-matrix.json."
                ),
                (
                    "Owner review and approval of synthetic settlement-003 operations "
                    "contribution pending (AI-assisted personal hobby and learning prototype)."
                ),
            ],
            "dependencies": [
                {
                    "on_repo": "base-editing-evidence",
                    "reason": (
                        "Inert evidence-inventory desk receipt schema accepted by "
                        "audit-custody (human reviewers retain evidence curation)."
                    ),
                },
                {
                    "on_repo": "bioprinting-workbench",
                    "reason": (
                        "Inert lab-bench custody receipt and hash-linked custody-chain "
                        "schemas accepted by audit-custody (inert logistics only; no "
                        "wet-lab or sterile protocol claim)."
                    ),
                },
                {
                    "on_repo": "habitat-resource-sandbox",
                    "reason": (
                        "9-site settlement-003 operations contract "
                        "(operations-contribution/1), shared electrical bus power supply, "
                        "habitat maintenance concepts (scrubber/treatment/rejection), and "
                        "crew supervision capacity."
                    ),
                },
                {
                    "on_repo": "iris-color-without-contacts",
                    "reason": (
                        "Inert barcode logistics desk receipt schema accepted by "
                        "audit-custody."
                    ),
                },
                {
                    "on_repo": "machine-cad-agent",
                    "reason": (
                        "Pocket Pal CAD concept geometry, unmeasured hardware reference, "
                        "and symbolic inert-transfer sweep fixtures (CAD ownership stays upstream)."
                    ),
                },
                {
                    "on_repo": "open-construction-equipment",
                    "reason": (
                        "BUNKER-01 robot interface register (RI-015/019/020), work "
                        "breakdown (BW-015/019/020), BG-001..015 gates, BF-001 recurring "
                        "operating cycles, and fabrication_bay additive_fabrication "
                        "capacity for robotics-bay wear-part spares."
                    ),
                },
                {
                    "on_repo": "organoid-phenotyping",
                    "reason": (
                        "Development-only inert size-interval handoff receipt schema "
                        "accepted by audit-custody."
                    ),
                },
                {
                    "on_repo": "rural-florida-agriculture",
                    "reason": (
                        "Terrestrial field-site (earth-surface-rural-florida) dry-yard "
                        "task schedule (yard-schedule-example.json) and midday solar "
                        "surplus charging windows for Pocket Pal and BF-001 rehearsals."
                    ),
                },
                {
                    "on_repo": "uniStemCourseSimulators",
                    "reason": (
                        "Shared-workspace operator supervision training and formative "
                        "scheduling lab (humanoid-workspace.csv; link-only boundary preserved)."
                    ),
                },
            ],
        }
    )

    errors = validate_contribution(contribution, scenario, scenario_sha, repo_root=root)
    if errors:
        raise TaskContractError(
            "built invalid settlement-003 operations contribution: " + "; ".join(errors)
        )
    return contribution
