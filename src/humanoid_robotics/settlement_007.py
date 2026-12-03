"""Settlement-007 operations-contribution/5 emitter and verifier for humanoid-robotics.

AI-assisted personal hobby and learning prototype. Emits and checks the
deterministic 9-site ``operations-contribution/5`` artifact for
``humanoid-robotics`` (zone ``robotics-bay``), validated against the vendored
``src/humanoid_robotics/settlement_007_contract.py`` contract and
``examples/settlement-007/scenario.json`` (14 active repositories across 10
zones, 6 pruned ``settlement-004`` repositories pinned read-only in
``retired_repos``, primary stationary-first tie-break policy
``prefer_non_humanoid_stationary_first`` with ``standard`` retained for legacy
comparison, optional fail-closed ``virtual_cell_tool_hooks`` support strictly
capped at ``in_silico_or_synthetic_only``, and fail-closed
``owner-s3-adjudication-worksheet/1`` verification).

Key Phase 2 properties (Phase 4 Stage-0->Stage-1 parametric GD&T & kinematic
envelope specification is deferred until after Hub Phase 3 allocation):
- Retains all 9 site humanoid pools (``300.38001`` h/wk baseline, ``R0``,
  ``max_safety_class: "S2_human_in_loop"``), including the anchored microgravity
  ``deep-space-ship`` transit unit (``21`` h/wk, zero local ISRU resupply) and
  the exact 8 non-ship site capabilities and honest 5-skill ``R0`` mapping from
  ``settlement-003`` through ``settlement-006``.
- Retains all 10 robotics-bay tasks: crewed and satellite actuator/seal
  self-maintenance, ``deep-space-ship`` anchored-unit self-maintenance (``2.5``
  h/wk) and onboard additive wear-part spares fabrication (``1.2`` h/wk), plus
  the 6 derived site wear-part spares fabrication tasks from
  ``examples/settlement-002/spares-requests.json``.
- Lists ONLY the 7 active ``settlement-007`` contributing-repo dependencies
  (``bioprinting-workbench``, ``follow-me-drone-agent``,
  ``habitat-resource-sandbox``, ``iris-color-without-contacts``,
  ``open-construction-equipment``, ``rural-florida-agriculture``,
  ``uniStemCourseSimulators``), omitting retired ``organoid-phenotyping`` and
  non-contributing external CAD reference ``machine-cad-agent``.
- Preserves honest ``longevity_links: []`` with an explicit ``longevity_note``
  confirming all lab-bench registry operations are strictly inert logistics
  receipts (``sterile_fluid_path=false``).

Pocket Pal remains strictly at ``digital_concept`` / ``R0`` with
``checked_poses=0``, ``simulation_only=true``,
``physical_operation_authorized=false``, ``sterile_fluid_path=false``,
``human_review_required=true``, ``manufacturing_release=false``,
``fabrication_release=false``, ``eligible_for_fabrication=false``,
``physical_flight_ready=false``, ``habitability_assessed=false``,
``sustainability="not_assessed"``, and ``BG-001..015`` UNRESOLVED.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path
import sys
from typing import Any

from .settlement import (
    DEFAULT_REGISTRY_RELPATH,
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _load_json_object,
    check_safe_output_path,
    write_canonical_json,
)
from .settlement_003 import (
    CREWED_ACTIVE_SITES,
    CREWED_SELF_MAINTENANCE_HOURS_PER_WEEK,
    DEFAULT_PROFILE_RELPATH,
    FABRICATION_BAY_SITES,
    HUMANOID_MAX_SAFETY_CLASS,
    HUMANOID_PERFORMER_CLASS,
    HUMANOID_READINESS,
    RURAL_FLORIDA_HOURS_PER_WEEK,
    SATELLITE_SELF_MAINTENANCE_HOURS_PER_WEEK,
    _extract_s2_robot_hours_per_day,
    _extract_spares_fabrication_hours_per_week,
    _validate_pocket_pal_profile,
    _validate_registry_and_mapping,
    derive_site_skills,
)
from .settlement_004 import (
    DEFAULT_FLEET_RELIEF_RELPATH,
    PINNED_SCENARIO_V4_SHA256,
    validate_fleet_relief_analysis,
)
from .settlement_006 import (
    PINNED_DEEP_SPACE_LEDGERS_BYTES,
    PINNED_DEEP_SPACE_LEDGERS_SHA256,
    PINNED_SCENARIO_V6_BYTES,
    PINNED_SCENARIO_V6_SHA256,
)
from .settlement_007_contract import (
    CONTRIBUTION_SCHEMA as OPERATIONS_CONTRIBUTION_V5_SCHEMA,
    ContractError,
    LEGACY_COMPARISON_TIE_BREAK_MODE,
    PRIMARY_TIE_BREAK_MODE,
    SCENARIO_ID as EXPECTED_SCENARIO_V7_ID,
    SCENARIO_SCHEMA as SCENARIO_V7_SCHEMA,
    canonical_json_bytes,
    canonicalize_contribution,
    fmt_decimal,
    load_scenario,
    load_strict_json,
    parse_nonneg_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .settlement_multisite import (
    DEFAULT_CONTRIBUTION_V2_RELPATH,
    DEFAULT_SPARES_LEDGER_RELPATH,
    SEVEN,
)
from .task import TaskContractError, _object

PINNED_SCENARIO_V7_SHA256 = (
    "c116fd948ed6bd31aa4b4f4145330ab20ae06b77cb656273a021050c145ab475"
)
PINNED_SCENARIO_V7_BYTES = 16908
PINNED_CONTRACT_V7_SHA256 = (
    "90c3245a41067833281c309ffb885be0e30c7be7a5256885f92b5f444c2f511e"
)
PINNED_CONTRACT_V7_BYTES = 107744

PINNED_S6_ALLOCATION_SHA256 = (
    "c0ba3a89a0501267e5c3a54ebf138d2a6adfd78c59292f9a857c6e4ace77c7c9"
)
PINNED_S6_ALLOCATION_BYTES = 1592555
PINNED_S6_DEEP_SPACE_CLOSURE_SHA256 = (
    "b1bf34a7712a2a0507f8b34c53a48408ff60173cffa70f97eca0225ade607fa6"
)
PINNED_S6_DEEP_SPACE_CLOSURE_BYTES = 110129
PINNED_S6_BUS_CLOSURE_SHA256 = (
    "56b808f8bb82fdecefa9cb1d95e271379a0da8b214777a9e7b1ae2253742a9a6"
)
PINNED_S6_BUS_CLOSURE_BYTES = 35029

# Pinned Phase-2 canonical operations-contribution/5 snapshot.
PINNED_CONTRIBUTION_V7_BYTES = 17255
PINNED_CONTRIBUTION_V7_SHA256 = (
    "8da209b41f0b838e1df8ca5aef4c2bd12fc552948bba807d27b1d732922f0695"
)

DEFAULT_SCENARIO_V7_RELPATH = "examples/settlement-007/scenario.json"
DEFAULT_CONTRACT_V7_RELPATH = "src/humanoid_robotics/settlement_007_contract.py"
DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH = (
    "examples/settlement-007/operations-contribution.json"
)
DEFAULT_GENERATED_BY_V7 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-007 "
    "--out examples/settlement-007/operations-contribution.json"
)

ZERO = Decimal("0")
EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK = Decimal("300.38001")

# Strict active settlement-007 dependencies ONLY (retired organoid-phenotyping
# and non-contributing external CAD repo machine-cad-agent are excluded).
SETTLEMENT_007_ACTIVE_DEPENDENCIES: tuple[str, ...] = (
    "bioprinting-workbench",
    "follow-me-drone-agent",
    "habitat-resource-sandbox",
    "iris-color-without-contacts",
    "open-construction-equipment",
    "rural-florida-agriculture",
    "uniStemCourseSimulators",
)
DROPPED_RETIRED_DEPENDENCIES: tuple[str, ...] = ("organoid-phenotyping",)

_ACTIVE_DEPENDENCY_REASONS: dict[str, str] = {
    "bioprinting-workbench": (
        "Inert lab-bench custody receipt and hash-linked custody-chain schemas "
        "accepted by audit-custody (inert logistics only; sterile_fluid_path=false; "
        "no wet-lab or sterile protocol claim)."
    ),
    "follow-me-drone-agent": (
        "Aggregate synthetic fleet survey coverage receipts audited read-only by "
        "audit-fleet (examples/fleet-coverage-check.json; aerial scheduling and "
        "flight authority remain owned by drone-ops)."
    ),
    "habitat-resource-sandbox": (
        "9-site settlement-007 operations contract (operations-contribution/5, "
        "primary stationary-first tie-break policy prefer_non_humanoid_stationary_first "
        "with standard retained for legacy comparison), comparative 5/5 "
        "deep-space-ship physical ledgers, shared electrical bus power supply, "
        "habitat maintenance concepts, and crew supervision capacity."
    ),
    "iris-color-without-contacts": (
        "Inert barcode logistics desk receipt schema accepted by audit-custody "
        "(inert logistics only; no biological or clinical intervention claim)."
    ),
    "open-construction-equipment": (
        "BUNKER-01 robot interface register (RI-015/019/020), work breakdown "
        "(BW-015/019/020), BG-001..015 gates, BF-001 recurring operating cycles, "
        "and fabrication_bay additive_fabrication capacity for robotics-bay "
        "wear-part spares (including onboard compact fab-bay context for "
        "deep-space-ship)."
    ),
    "rural-florida-agriculture": (
        "Terrestrial field-site (earth-surface-rural-florida) dry-yard task "
        "schedule (yard-schedule-example.json) and midday solar surplus charging "
        "windows for Pocket Pal and BF-001 rehearsals."
    ),
    "uniStemCourseSimulators": (
        "Shared-workspace operator supervision training and formative scheduling "
        "lab (humanoid-workspace.csv; link-only boundary preserved)."
    ),
}


def verify_vendored_contract_v7(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    contract_path: Path | None = None,
    verify_pin: bool = True,
) -> tuple[int, str]:
    """Verify the vendored settlement_007_contract.py module matches its frozen pin."""
    path = (
        Path(contract_path)
        if contract_path is not None
        else Path(repo_root).resolve() / DEFAULT_CONTRACT_V7_RELPATH
    )
    if not path.is_file():
        raise TaskContractError(f"missing vendored settlement-007 contract: {path}")
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    if verify_pin:
        if len(raw) != PINNED_CONTRACT_V7_BYTES:
            raise TaskContractError(
                f"vendored contract byte-size mismatch: expected "
                f"{PINNED_CONTRACT_V7_BYTES}, got {len(raw)}"
            )
        if digest != PINNED_CONTRACT_V7_SHA256:
            raise TaskContractError(
                f"vendored contract SHA-256 mismatch: expected "
                f"{PINNED_CONTRACT_V7_SHA256}, got {digest}"
            )
    return len(raw), digest


def verify_vendored_scenario_v7(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    verify_pin: bool = True,
) -> tuple[dict[str, Any], int, str]:
    """Load, validate, and optionally verify the pinned settlement-007 scenario."""
    path = (
        Path(scenario_path)
        if scenario_path is not None
        else Path(repo_root).resolve() / DEFAULT_SCENARIO_V7_RELPATH
    )
    try:
        scenario, scenario_sha = load_scenario(path)
        raw = path.read_bytes()
    except (OSError, ContractError) as exc:
        raise TaskContractError(
            f"invalid settlement-007 scenario {path}: {exc}"
        ) from exc

    if verify_pin:
        if len(raw) != PINNED_SCENARIO_V7_BYTES:
            raise TaskContractError(
                f"vendored scenario byte-size mismatch: expected "
                f"{PINNED_SCENARIO_V7_BYTES}, got {len(raw)}"
            )
        if scenario_sha != PINNED_SCENARIO_V7_SHA256:
            raise TaskContractError(
                f"vendored scenario SHA-256 mismatch: expected "
                f"{PINNED_SCENARIO_V7_SHA256}, got {scenario_sha}"
            )
    return scenario, len(raw), scenario_sha


def build_settlement_007_contribution(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    profile_path: Path | None = None,
    contribution_v2_path: Path | None = None,
    spares_requests_path: Path | None = None,
    fleet_relief_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate humanoid-robotics' canonical operations-contribution/5 object."""
    root = Path(repo_root).resolve()
    scen_path = (
        Path(scenario_path)
        if scenario_path is not None
        else root / DEFAULT_SCENARIO_V7_RELPATH
    )
    reg_path = (
        Path(registry_path)
        if registry_path is not None
        else root / DEFAULT_REGISTRY_RELPATH
    )
    prof_path = (
        Path(profile_path)
        if profile_path is not None
        else root / DEFAULT_PROFILE_RELPATH
    )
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
    relief_path = (
        Path(fleet_relief_path)
        if fleet_relief_path is not None
        else root / DEFAULT_FLEET_RELIEF_RELPATH
    )

    try:
        scenario, scenario_sha = load_scenario(scen_path)
    except (OSError, ContractError) as exc:
        raise TaskContractError(
            f"invalid settlement-007 scenario {scen_path}: {exc}"
        ) from exc

    if (
        scenario.get("schema") != SCENARIO_V7_SCHEMA
        or scenario.get("scenario_id") != EXPECTED_SCENARIO_V7_ID
    ):
        raise TaskContractError(
            f"expected {SCENARIO_V7_SCHEMA} / {EXPECTED_SCENARIO_V7_ID} at {scen_path}"
        )

    if scenario.get("primary_tie_break_mode") != PRIMARY_TIE_BREAK_MODE:
        raise TaskContractError(
            f"settlement-007 primary_tie_break_mode must be {PRIMARY_TIE_BREAK_MODE!r}"
        )
    if scenario.get("legacy_comparison_tie_break_mode") != LEGACY_COMPARISON_TIE_BREAK_MODE:
        raise TaskContractError(
            "settlement-007 legacy_comparison_tie_break_mode must be "
            f"{LEGACY_COMPARISON_TIE_BREAK_MODE!r}"
        )

    base_scenario = _object(scenario.get("base_scenario"), "scenario.base_scenario")
    if base_scenario.get("scenario_id") != "settlement-006":
        raise TaskContractError(
            "settlement-007 base_scenario.scenario_id must be 'settlement-006'"
        )
    for key, expected in (
        ("scenario_bytes", PINNED_SCENARIO_V6_BYTES),
        ("sha256", PINNED_SCENARIO_V6_SHA256),
        ("allocation_bytes", PINNED_S6_ALLOCATION_BYTES),
        ("allocation_sha256", PINNED_S6_ALLOCATION_SHA256),
        ("deep_space_closure_bytes", PINNED_S6_DEEP_SPACE_CLOSURE_BYTES),
        ("deep_space_closure_sha256", PINNED_S6_DEEP_SPACE_CLOSURE_SHA256),
        ("bus_closure_bytes", PINNED_S6_BUS_CLOSURE_BYTES),
        ("bus_closure_sha256", PINNED_S6_BUS_CLOSURE_SHA256),
        ("deep_space_ledgers_bytes", PINNED_DEEP_SPACE_LEDGERS_BYTES),
        ("deep_space_ledgers_sha256", PINNED_DEEP_SPACE_LEDGERS_SHA256),
    ):
        if base_scenario.get(key) != expected:
            raise TaskContractError(
                f"settlement-007 base_scenario.{key} mismatch: expected "
                f"{expected!r}, got {base_scenario.get(key)!r}"
            )

    sites_by_id = {site["site_id"]: site for site in scenario["sites"]}
    declared_sites = [site["site_id"] for site in scenario["sites"]]
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}
    active_repos = set(scenario["contributing_repos"])
    retired_repos = {entry["repo"] for entry in scenario["retired_repos"]}

    ship_site = sites_by_id.get("deep-space-ship")
    if not isinstance(ship_site, dict) or ship_site.get("tier") != "comparative_transit_ledger":
        raise TaskContractError(
            "settlement-007 scenario must declare deep-space-ship with tier "
            "'comparative_transit_ledger'"
        )

    for retired_dep in DROPPED_RETIRED_DEPENDENCIES:
        if retired_dep in active_repos:
            raise TaskContractError(
                f"retired dependency {retired_dep!r} must not be active in settlement-007"
            )
        if retired_dep not in retired_repos:
            raise TaskContractError(
                f"retired dependency {retired_dep!r} must be listed in scenario.retired_repos"
            )

    registry, _ = _load_json_object(reg_path, "robot-operations registry")
    registry_ops = _validate_registry_and_mapping(registry, declared_skills)

    profile, _ = _load_json_object(prof_path, "Pocket Pal robot profile")
    _validate_pocket_pal_profile(profile)

    contribution_v2, _ = _load_json_object(s2_path, "settlement-002 contribution")
    s2_robot_hours_per_day = _extract_s2_robot_hours_per_day(contribution_v2)

    spares_ledger, _ = _load_json_object(spares_path, "settlement-002 spares ledger")
    spares_fab_hours_per_week = _extract_spares_fabrication_hours_per_week(spares_ledger)

    fleet_relief, _ = _load_json_object(
        relief_path, "settlement-004 fleet-relief analysis"
    )
    relief_errors = validate_fleet_relief_analysis(fleet_relief)
    if relief_errors:
        raise TaskContractError(
            "invalid settlement-004 fleet-relief analysis: " + "; ".join(relief_errors)
        )
    if fleet_relief.get("scenario_sha256") != PINNED_SCENARIO_V4_SHA256:
        raise TaskContractError(
            "fleet-relief analysis scenario_sha256 mismatch with pinned settlement-004 scenario: "
            f"expected {PINNED_SCENARIO_V4_SHA256}, got {fleet_relief.get('scenario_sha256')!r}"
        )

    ship_unit = fleet_relief["deep_space_ship_unit"]
    ship_weekly_hours = ship_unit["weekly_duty_pool_hours"]
    ship_maint_hours = ship_unit["anchored_self_maintenance_hours_per_week"]
    ship_spares_hours = ship_unit["onboard_additive_spares_hours_per_week"]

    # ONE humanoid capability per site (prevents double-counting humanoid hours).
    # Preserves all 9 site pools (300.38001 h/wk baseline, R0) including anchored
    # deep-space-ship (21 h/wk) and the honest 5-skill R0 mapping.
    capabilities: list[dict[str, Any]] = []
    total_humanoid_hours = ZERO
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
            hours_per_week = ship_weekly_hours
            status = "declared_assumption"
            source_ref = DEFAULT_FLEET_RELIEF_RELPATH
        else:
            raise TaskContractError(f"unhandled settlement-007 site_id: {site_id!r}")

        total_humanoid_hours += parse_nonneg_decimal_str(hours_per_week)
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

    if total_humanoid_hours != EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK:
        raise TaskContractError(
            f"total 9-site humanoid baseline hours expected "
            f"{EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK}, got {total_humanoid_hours}"
        )

    # All 10 robotics-bay tasks: crewed/satellite/deep-space self-maintenance
    # plus derived wear-part spares fabrication across the 6 fab-bay sites and
    # deep-space-ship's onboard compact additive fab bay.
    tasks: list[dict[str, Any]] = [
        {
            "task_id": f"{REPO_NAME}:actuator-seal-maintenance",
            "title": (
                "Humanoid actuator, harness, gripper-pad, and dust-seal "
                "inspection and self-maintenance"
            ),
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
            "title": (
                "Tethered microgravity actuator and gripper-pad "
                "self-inspection (teleoperated)"
            ),
            "zone_id": ZONE_ID,
            "site_ids": ["satellite-platform"],
            "required_skills": ["machine_maintenance"],
            "safety_class": "S2_human_in_loop",
            "hours_per_week": fmt_decimal(SATELLITE_SELF_MAINTENANCE_HOURS_PER_WEEK),
            "status": "declared_assumption",
            "source_ref": DEFAULT_SPARES_LEDGER_RELPATH,
            "longevity_hallmarks": [],
        },
        {
            "task_id": f"{REPO_NAME}:deep-space-anchored-unit-self-maintenance",
            "title": (
                "Anchored microgravity humanoid actuator, tether, harness, and "
                "gripper-pad self-maintenance (deep-space-ship)"
            ),
            "zone_id": ZONE_ID,
            "site_ids": ["deep-space-ship"],
            "required_skills": ["machine_maintenance"],
            "safety_class": "S2_human_in_loop",
            "hours_per_week": ship_maint_hours,
            "status": "declared_assumption",
            "source_ref": DEFAULT_FLEET_RELIEF_RELPATH,
            "longevity_hallmarks": [],
        },
        {
            "task_id": f"{REPO_NAME}:wear-part-spares-fabrication-deep-space-ship",
            "title": (
                "Onboard additive wear-part spares fabrication for anchored "
                "microgravity transit unit (deep-space-ship; zero local ISRU)"
            ),
            "zone_id": ZONE_ID,
            "site_ids": ["deep-space-ship"],
            "required_skills": ["additive_fabrication"],
            "safety_class": "S1_supervised_low_risk",
            "hours_per_week": ship_spares_hours,
            "status": "declared_assumption",
            "source_ref": DEFAULT_FLEET_RELIEF_RELPATH,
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

    dependencies = [
        {"on_repo": dep_repo, "reason": _ACTIVE_DEPENDENCY_REASONS[dep_repo]}
        for dep_repo in SETTLEMENT_007_ACTIVE_DEPENDENCIES
    ]

    contribution = canonicalize_contribution(
        {
            "schema": OPERATIONS_CONTRIBUTION_V5_SCHEMA,
            "scenario_id": scenario["scenario_id"],
            "scenario_sha256": scenario_sha,
            "repo": REPO_NAME,
            "zone_id": ZONE_ID,
            "generated_by": DEFAULT_GENERATED_BY_V7,
            "disclaimer": (
                "AI-assisted personal hobby and learning operations contribution for "
                "humanoid-robotics (settlement-007 Phase-2 pin, 14-repo active "
                "portfolio, primary tie-break policy "
                "prefer_non_humanoid_stationary_first with standard retained for "
                "legacy comparison). Retains all 9 site humanoid pools (300.38001 "
                "h/wk baseline, R0), including the anchored microgravity "
                "deep-space-ship transit unit (21 h/wk = 3 h/day x 7 with zero "
                "local ISRU resupply; spares via tanked manifest + onboard compact "
                "fab bay) and the honest 5-skill R0 mapping, with live dependencies "
                "referencing active settlement-007 contributing_repos exclusively "
                "(retired organoid-phenotyping omitted). Stage-0 to Stage-1 "
                "parametric GD&T and kinematic envelope specifications are deferred "
                "to Phase 4 after Hub Phase 3 allocation. All humanoid capabilities, "
                "tasks, and spares estimates are synthetic and illustrative (Pocket "
                "Pal digital_concept / R0, checked_poses=0, simulation_only=true, "
                "physical_operation_authorized=false, sterile_fluid_path=false, "
                "human_review_required=true, manufacturing_release=false, "
                "fabrication_release=false, eligible_for_fabrication=false, "
                "physical_flight_ready=false, habitability_assessed=false). "
                "BG-001..015 remain UNRESOLVED and sustainability remains "
                "not_assessed. No flight, physical robot, fabrication, clinical, "
                "wet-lab, habitation, life-support, or construction readiness is "
                "claimed."
            ),
            "tasks": tasks,
            "capabilities": capabilities,
            "longevity_links": [],
            "longevity_note": (
                "humanoid-robotics models supervised, simulation-only inert "
                "manipulation, spares restock, custody-handoff support, and "
                "fleet-relief bookkeeping for habitat, farm, construction, "
                "deep-space transit, drone-survey context, and bio-lab logistics "
                "rather than biological aging hallmarks directly. All lab-bench "
                "operations in examples/robot-operations-registry.json are strictly "
                "inert logistics receipts with sterile_fluid_path=false and no "
                "liquid_handling, sterile_technique, instrument_operation, or "
                "clinical/biological intervention claim; longevity links with "
                "evidence_depth grades, owner_review_status annotations, optional "
                "in_silico_or_synthetic_only virtual_cell_tool_hooks, and "
                "owner-s3-adjudication-worksheet/1 packages are authored in the "
                "active bio-lab, gene-editing-evidence, medical-research, "
                "neonatal-support-research, and training-center repositories."
            ),
            "gates": [
                (
                    "BG-001..015 remain UNRESOLVED (human authority required; "
                    "construction_authorized=false, physical_operation_authorized=false)."
                ),
                (
                    "Sustainability remains not_assessed across all 9 settlement-007 "
                    "sites and robotics-bay operations."
                ),
                (
                    "Pocket Pal remains at digital_concept / R0 stage with "
                    "checked_poses=0, simulation_only=true, "
                    "physical_operation_authorized=false, sterile_fluid_path=false, "
                    "human_review_required=true, manufacturing_release=false, "
                    "fabrication_release=false, eligible_for_fabrication=false, and "
                    "all Stage 1-4 qualification gates blocked."
                ),
                (
                    "All 14 operations in examples/robot-operations-registry.json keep "
                    "simulation_only=true, physical_operation_authorized=false, "
                    "sterile_fluid_path=false, manufacturing_release=false, "
                    "human_review_required=true, and gates_unresolved=true; the exact "
                    "5-skill R0 mapping and 300.38001 h/wk 9-site baseline are "
                    "retained for Hub Phase 3 stationary-first allocation "
                    "(prefer_non_humanoid_stationary_first; standard legacy comparison) "
                    "and deferred Phase 4 Stage-0 to Stage-1 parametric GD&T and "
                    "kinematic envelope specification."
                ),
                (
                    "deep-space-ship remains in comparative_transit_ledger operations "
                    "bookkeeping at 21 h/wk (3 h/day x 7 anchored microgravity R0 "
                    "unit, zero local ISRU resupply, spares via tanked manifest + "
                    "onboard compact fab bay documented in "
                    "examples/settlement-004/fleet-relief-analysis.json), with "
                    "physical_flight_ready=false and habitability_assessed=false."
                ),
                (
                    "Retired settlement-004 repo organoid-phenotyping remains excluded "
                    "from live dependencies (recorded read-only in scenario.retired_repos); "
                    "live dependencies are restricted strictly to active "
                    "settlement-007 contributing_repos, while Pocket Pal CAD geometry "
                    "ownership remains an external reference in machine-cad-agent."
                ),
                (
                    "Owner review and approval of synthetic settlement-007 operations "
                    "contribution pending (AI-assisted personal hobby and learning "
                    "prototype)."
                ),
            ],
            "dependencies": dependencies,
        }
    )

    errors = validate_contribution(
        contribution, scenario, scenario_sha, repo_root=root, raise_on_error=False
    )
    if errors:
        raise TaskContractError(
            "built invalid settlement-007 operations contribution: " + "; ".join(errors)
        )
    return contribution


def _display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _cmd_emit(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    scenario_path = Path(args.scenario) if args.scenario is not None else None
    out_path = Path(args.out) if args.out is not None else None
    try:
        contribution = build_settlement_007_contribution(
            repo_root=root,
            scenario_path=scenario_path,
        )
        payload = canonical_json_bytes(contribution)
        if args.check:
            target = (
                out_path
                if out_path is not None
                else root / DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH
            )
            if not target.is_file():
                print(
                    f"ERROR: missing contribution file: {_display_path(target, root)}",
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
        written, digest = write_canonical_json(contribution, out_path, force=args.force)
    except (OSError, TaskContractError, ContractError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"Wrote {_display_path(out_path, root)} ({len(written)} bytes, sha256={digest})"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    scenario_path = (
        Path(args.scenario)
        if args.scenario is not None
        else root / DEFAULT_SCENARIO_V7_RELPATH
    )
    contrib_path = (
        Path(args.contribution)
        if args.contribution is not None
        else root / DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH
    )
    verify_pin = not args.no_pin
    try:
        _, contract_sha = verify_vendored_contract_v7(
            repo_root=root, verify_pin=verify_pin
        )
        scenario, _, scenario_sha = verify_vendored_scenario_v7(
            repo_root=root, scenario_path=scenario_path, verify_pin=verify_pin
        )
        if not contrib_path.is_file():
            print(
                f"ERROR: missing contribution file: {_display_path(contrib_path, root)}",
                file=sys.stderr,
            )
            return 2

        committed_obj, committed_raw = load_strict_json(contrib_path)
        errors = validate_contribution(
            committed_obj,
            scenario,
            scenario_sha,
            repo_root=root,
            raise_on_error=False,
        )
        if errors:
            print(
                f"ERROR: contribution failed contract validation: {'; '.join(errors)}",
                file=sys.stderr,
            )
            return 2

        rebuilt_1 = canonical_json_bytes(
            build_settlement_007_contribution(
                repo_root=root, scenario_path=scenario_path
            )
        )
        rebuilt_2 = canonical_json_bytes(
            build_settlement_007_contribution(
                repo_root=root, scenario_path=scenario_path
            )
        )
        if rebuilt_1 != rebuilt_2:
            print(
                "ERROR: settlement-007 operations contribution emission is non-deterministic",
                file=sys.stderr,
            )
            return 2
        if committed_raw != rebuilt_1:
            print(
                f"DRIFT: {_display_path(contrib_path, root)} differs from re-emitted "
                f"canonical bytes (committed={sha256_bytes(committed_raw)}, "
                f"rebuilt={sha256_bytes(rebuilt_1)})",
                file=sys.stderr,
            )
            return 2

        committed_sha = sha256_bytes(committed_raw)
        if verify_pin and (
            committed_sha != PINNED_CONTRIBUTION_V7_SHA256
            or len(committed_raw) != PINNED_CONTRIBUTION_V7_BYTES
        ):
            print(
                f"ERROR: contribution pin mismatch for {_display_path(contrib_path, root)} "
                f"(got {len(committed_raw)} bytes / {committed_sha}, expected "
                f"{PINNED_CONTRIBUTION_V7_BYTES} bytes / {PINNED_CONTRIBUTION_V7_SHA256})",
                file=sys.stderr,
            )
            return 2
    except (OSError, TaskContractError, ContractError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"OK: {_display_path(contrib_path, root)} valid ({len(committed_raw)} bytes, "
        f"sha256={committed_sha}); scenario={scenario_sha[:12]} "
        f"({len(scenario['sites'])} sites, {len(scenario['contributing_repos'])} repos, "
        f"{len(scenario['retired_repos'])} retired, "
        f"tie_break={scenario['primary_tie_break_mode']}); "
        f"contract={contract_sha[:12]}; "
        f"tasks={len(committed_obj['tasks'])}, "
        f"capabilities={len(committed_obj['capabilities'])}, "
        f"longevity_links={len(committed_obj['longevity_links'])}, "
        f"dependencies={len(committed_obj['dependencies'])}"
    )
    return 0


def _add_emit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--scenario", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for operations-contribution/5 JSON (defaults to stdout unless --check).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail non-zero if --out does not match freshly emitted canonical bytes.",
    )
    parser.set_defaults(func=_cmd_emit)


def build_parser() -> argparse.ArgumentParser:
    """Build the settlement-007 module CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Emit and verify humanoid-robotics' settlement-007 "
            "operations-contribution/5 JSON artifact."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_emit_s7 = sub.add_parser(
        "emit-settlement-007",
        help="Emit canonical settlement-007 operations-contribution/5 JSON.",
    )
    _add_emit_args(p_emit_s7)

    p_emit = sub.add_parser(
        "emit",
        help="Alias for emit-settlement-007.",
    )
    _add_emit_args(p_emit)

    p_check = sub.add_parser(
        "check",
        help=(
            "Verify vendored contract/scenario pins, contract schema & source_ref "
            "validity, and byte-exact contribution determinism."
        ),
    )
    p_check.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    p_check.add_argument("--scenario", type=Path, default=None)
    p_check.add_argument("--contribution", type=Path, default=None)
    p_check.add_argument(
        "--no-pin",
        action="store_true",
        help="Skip pinned SHA-256 verification.",
    )
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python3 -m humanoid_robotics.settlement_007``."""
    args = build_parser().parse_args(argv)
    return args.func(args)


__all__ = [
    "DEFAULT_CONTRACT_V7_RELPATH",
    "DEFAULT_GENERATED_BY_V7",
    "DEFAULT_OPERATIONS_CONTRIBUTION_V7_RELPATH",
    "DEFAULT_SCENARIO_V7_RELPATH",
    "DROPPED_RETIRED_DEPENDENCIES",
    "EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK",
    "PINNED_CONTRACT_V7_BYTES",
    "PINNED_CONTRACT_V7_SHA256",
    "PINNED_CONTRIBUTION_V7_BYTES",
    "PINNED_CONTRIBUTION_V7_SHA256",
    "PINNED_DEEP_SPACE_LEDGERS_BYTES",
    "PINNED_DEEP_SPACE_LEDGERS_SHA256",
    "PINNED_S6_ALLOCATION_BYTES",
    "PINNED_S6_ALLOCATION_SHA256",
    "PINNED_S6_BUS_CLOSURE_BYTES",
    "PINNED_S6_BUS_CLOSURE_SHA256",
    "PINNED_S6_DEEP_SPACE_CLOSURE_BYTES",
    "PINNED_S6_DEEP_SPACE_CLOSURE_SHA256",
    "PINNED_SCENARIO_V7_BYTES",
    "PINNED_SCENARIO_V7_SHA256",
    "SETTLEMENT_007_ACTIVE_DEPENDENCIES",
    "build_settlement_007_contribution",
    "build_parser",
    "main",
    "verify_vendored_contract_v7",
    "verify_vendored_scenario_v7",
]

if __name__ == "__main__":
    raise SystemExit(main())
