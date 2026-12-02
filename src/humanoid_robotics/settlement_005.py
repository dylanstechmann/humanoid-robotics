"""Settlement-005 operations-contribution/3 emitter for humanoid-robotics.

AI-assisted personal hobby and learning prototype. Emits the deterministic
9-site ``operations-contribution/3`` artifact for ``humanoid-robotics`` (zone
``robotics-bay``), validated against the vendored
``src/humanoid_robotics/settlement_005_contract.py`` contract and
``examples/settlement-005/scenario.json`` (14 active repositories across 10
zones, 6 pruned ``settlement-004`` repositories pinned read-only in
``retired_repos``).

Key Phase 2 properties:
- Retains all 9 site humanoid pools (``300.38001`` h/wk baseline, ``R0``,
  ``max_safety_class: "S2_human_in_loop"``), including the anchored microgravity
  ``deep-space-ship`` transit unit (``21`` h/wk, zero local ISRU resupply) and
  the exact 8 non-ship site capabilities and honest 5-skill ``R0`` mapping from
  ``settlement-003`` / ``settlement-004``.
- Retains all 10 robotics-bay tasks: crewed and satellite actuator/seal
  self-maintenance, ``deep-space-ship`` anchored-unit self-maintenance (``2.5``
  h/wk) and onboard additive wear-part spares fabrication (``1.2`` h/wk), plus
  the 6 derived site wear-part spares fabrication tasks from
  ``examples/settlement-002/spares-requests.json``.
- Drops retired ``organoid-phenotyping`` (and non-contributing external CAD
  reference ``machine-cad-agent``) from ``dependencies``, listing ONLY the 7
  active ``settlement-005`` contributing-repo dependencies
  (``bioprinting-workbench``, ``follow-me-drone-agent``,
  ``habitat-resource-sandbox``, ``iris-color-without-contacts``,
  ``open-construction-equipment``, ``rural-florida-agriculture``,
  ``uniStemCourseSimulators``).
- Preserves honest ``longevity_links: []`` with an explicit ``longevity_note``
  confirming all lab-bench registry operations are strictly inert logistics
  receipts (``sterile_fluid_path=false``).

Pocket Pal remains strictly at ``digital_concept`` / ``R0`` with
``checked_poses == 0``, ``simulation_only=true``,
``physical_operation_authorized=false``, ``sterile_fluid_path=false``,
``human_review_required=true``, ``manufacturing_release=false``,
``fabrication_release=false``, ``eligible_for_fabrication=false``,
``physical_flight_ready=false``, ``habitability_assessed=false``,
``sustainability="not_assessed"``, and ``BG-001..015`` UNRESOLVED.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from .settlement import (
    DEFAULT_REGISTRY_RELPATH,
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _load_json_object,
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
from .settlement_005_contract import (
    CONTRIBUTION_SCHEMA as OPERATIONS_CONTRIBUTION_V3_SCHEMA,
    ContractError,
    SCENARIO_ID as EXPECTED_SCENARIO_V5_ID,
    SCENARIO_SCHEMA as SCENARIO_V5_SCHEMA,
    canonicalize_contribution,
    fmt_decimal,
    load_scenario,
    parse_nonneg_decimal_str,
    validate_contribution,
)
from .settlement_multisite import (
    DEFAULT_CONTRIBUTION_V2_RELPATH,
    DEFAULT_SPARES_LEDGER_RELPATH,
    SEVEN,
)
from .task import TaskContractError, _object

PINNED_SCENARIO_V5_SHA256 = (
    "0be359efe13d7fd471f9e825d8a384507638dda0080895e984ff94ad61611217"
)
PINNED_SCENARIO_V5_BYTES = 15581
PINNED_CONTRACT_V5_SHA256 = (
    "e7835fac2ac0c7d4af753f0c92c229546ca0ee2c5e6a015a1b4ac8db3dfd5607"
)
PINNED_CONTRACT_V5_BYTES = 66976
PINNED_S4_ALLOCATION_SHA256 = (
    "2ac77b6595e4fc3edaa0bf9a10736ccd14cf9977479bf31e48377c2fe329f90f"
)
PINNED_DEEP_SPACE_LEDGERS_SHA256 = (
    "a454387f3a9640b0a123eab80d4943db8b4a233a339245838b4953b2645945d9"
)

DEFAULT_SCENARIO_V5_RELPATH = "examples/settlement-005/scenario.json"
DEFAULT_OPERATIONS_CONTRIBUTION_V5_RELPATH = (
    "examples/settlement-005/operations-contribution.json"
)
DEFAULT_GENERATED_BY_V5 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-005 "
    "--out examples/settlement-005/operations-contribution.json"
)

ZERO = Decimal("0")
EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK = Decimal("300.38001")

# Strict active settlement-005 dependencies ONLY (retired organoid-phenotyping
# and non-contributing external CAD repo machine-cad-agent are excluded).
SETTLEMENT_005_ACTIVE_DEPENDENCIES: tuple[str, ...] = (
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
        "9-site settlement-005 operations contract (operations-contribution/3), "
        "comparative 5/5 deep-space-ship physical ledgers, shared electrical bus "
        "power supply, habitat maintenance concepts, and crew supervision capacity."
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


def build_settlement_005_contribution(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    profile_path: Path | None = None,
    contribution_v2_path: Path | None = None,
    spares_requests_path: Path | None = None,
    fleet_relief_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate humanoid-robotics' canonical operations-contribution/3 object."""
    root = Path(repo_root).resolve()
    scen_path = (
        Path(scenario_path)
        if scenario_path is not None
        else root / DEFAULT_SCENARIO_V5_RELPATH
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
            f"invalid settlement-005 scenario {scen_path}: {exc}"
        ) from exc

    if (
        scenario.get("schema") != SCENARIO_V5_SCHEMA
        or scenario.get("scenario_id") != EXPECTED_SCENARIO_V5_ID
    ):
        raise TaskContractError(
            f"expected {SCENARIO_V5_SCHEMA} / {EXPECTED_SCENARIO_V5_ID} at {scen_path}"
        )

    base_scenario = _object(scenario.get("base_scenario"), "scenario.base_scenario")
    if base_scenario.get("scenario_id") != "settlement-004":
        raise TaskContractError(
            "settlement-005 base_scenario.scenario_id must be 'settlement-004'"
        )
    if base_scenario.get("sha256") != PINNED_SCENARIO_V4_SHA256:
        raise TaskContractError(
            f"settlement-005 base_scenario.sha256 mismatch: expected "
            f"{PINNED_SCENARIO_V4_SHA256}, got {base_scenario.get('sha256')!r}"
        )
    if base_scenario.get("allocation_sha256") != PINNED_S4_ALLOCATION_SHA256:
        raise TaskContractError(
            f"settlement-005 base_scenario.allocation_sha256 mismatch: expected "
            f"{PINNED_S4_ALLOCATION_SHA256}, got {base_scenario.get('allocation_sha256')!r}"
        )
    if base_scenario.get("deep_space_ledgers_sha256") != PINNED_DEEP_SPACE_LEDGERS_SHA256:
        raise TaskContractError(
            "settlement-005 base_scenario.deep_space_ledgers_sha256 mismatch: "
            f"expected {PINNED_DEEP_SPACE_LEDGERS_SHA256}, "
            f"got {base_scenario.get('deep_space_ledgers_sha256')!r}"
        )

    sites_by_id = {site["site_id"]: site for site in scenario["sites"]}
    declared_sites = [site["site_id"] for site in scenario["sites"]]
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}
    active_repos = set(scenario["contributing_repos"])
    retired_repos = {entry["repo"] for entry in scenario["retired_repos"]}

    ship_site = sites_by_id.get("deep-space-ship")
    if not isinstance(ship_site, dict) or ship_site.get("tier") != "comparative_transit_ledger":
        raise TaskContractError(
            "settlement-005 scenario must declare deep-space-ship with tier "
            "'comparative_transit_ledger'"
        )

    for retired_dep in DROPPED_RETIRED_DEPENDENCIES:
        if retired_dep in active_repos:
            raise TaskContractError(
                f"retired dependency {retired_dep!r} must not be active in settlement-005"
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
    if fleet_relief.get("scenario_sha256") != base_scenario["sha256"]:
        raise TaskContractError(
            "fleet-relief analysis scenario_sha256 mismatch with base_scenario.sha256: "
            f"expected {base_scenario['sha256']}, got {fleet_relief.get('scenario_sha256')!r}"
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
            raise TaskContractError(f"unhandled settlement-005 site_id: {site_id!r}")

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
        for dep_repo in SETTLEMENT_005_ACTIVE_DEPENDENCIES
    ]

    contribution = canonicalize_contribution(
        {
            "schema": OPERATIONS_CONTRIBUTION_V3_SCHEMA,
            "scenario_id": scenario["scenario_id"],
            "scenario_sha256": scenario_sha,
            "repo": REPO_NAME,
            "zone_id": ZONE_ID,
            "generated_by": DEFAULT_GENERATED_BY_V5,
            "disclaimer": (
                "AI-assisted personal hobby and learning operations contribution for "
                "humanoid-robotics (settlement-005, 14-repo active portfolio). "
                "Retains all 9 site humanoid pools (300.38001 h/wk baseline, R0), "
                "including the anchored microgravity deep-space-ship transit unit "
                "(21 h/wk = 3 h/day x 7 with zero local ISRU resupply; spares via "
                "tanked manifest + onboard compact fab bay) and the honest 5-skill "
                "R0 mapping, while dropping retired organoid-phenotyping from live "
                "dependencies so dependencies reference active settlement-005 "
                "contributing_repos exclusively. All humanoid capabilities, tasks, "
                "and spares estimates are synthetic and illustrative (Pocket Pal "
                "digital_concept / R0, checked_poses == 0, simulation_only=true, "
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
                "evidence_depth grades and owner_review_status annotations are "
                "authored in the active bio-lab, gene-editing-evidence, "
                "medical-research, neonatal-support-research, and training-center "
                "repositories."
            ),
            "gates": [
                (
                    "BG-001..015 remain UNRESOLVED (human authority required; "
                    "construction_authorized=false, physical_operation_authorized=false)."
                ),
                (
                    "Sustainability remains not_assessed across all 9 settlement-005 "
                    "sites and robotics-bay operations."
                ),
                (
                    "Pocket Pal remains at digital_concept / R0 stage with "
                    "checked_poses == 0, simulation_only=true, "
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
                    "retained for Phase 3 allocation and Phase 4 targeted fleet-relief "
                    "evaluation."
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
                    "Retired settlement-004 repo organoid-phenotyping is dropped from "
                    "live dependencies (recorded read-only in scenario.retired_repos); "
                    "live dependencies are restricted strictly to active "
                    "settlement-005 contributing_repos, while Pocket Pal CAD geometry "
                    "ownership remains an external reference in machine-cad-agent."
                ),
                (
                    "Owner review and approval of synthetic settlement-005 operations "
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
            "built invalid settlement-005 operations contribution: " + "; ".join(errors)
        )
    return contribution


__all__ = [
    "DEFAULT_GENERATED_BY_V5",
    "DEFAULT_OPERATIONS_CONTRIBUTION_V5_RELPATH",
    "DEFAULT_SCENARIO_V5_RELPATH",
    "DROPPED_RETIRED_DEPENDENCIES",
    "EXPECTED_TOTAL_BASELINE_HUMANOID_HOURS_PER_WEEK",
    "PINNED_CONTRACT_V5_BYTES",
    "PINNED_CONTRACT_V5_SHA256",
    "PINNED_DEEP_SPACE_LEDGERS_SHA256",
    "PINNED_S4_ALLOCATION_SHA256",
    "PINNED_SCENARIO_V5_BYTES",
    "PINNED_SCENARIO_V5_SHA256",
    "SETTLEMENT_005_ACTIVE_DEPENDENCIES",
    "build_settlement_005_contribution",
]
