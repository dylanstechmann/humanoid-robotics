"""Settlement-004 fleet-relief analysis and operations-contribution/2 emitter.

AI-assisted personal hobby and learning prototype. Implements two deterministic
``settlement-004`` emitters for ``humanoid-robotics`` (zone ``robotics-bay``):

1. ``build_fleet_relief_analysis`` (``emit-fleet-relief``, schema
   ``humanoid-fleet-relief-analysis/1``):
   - Reads the two ``settlement-003`` informational humanoid pinch points
     directly from ``examples/settlement-003/allocation/site-summary.csv`` and
     ``examples/settlement-003/capability-roadmap.json`` (``earth-subsurface``:
     ``27.25 > 24.581718`` h/wk = ``+2.668282`` h/wk over net surplus;
     ``orbital-station``: ``15.5 > 13.219472`` h/wk = ``+2.280528`` h/wk over
     net surplus).
   - Models two transparent ``R0`` simulation-only relief options on each
     pinched site: (a) schedule/duty-cycle shift vs. (b) adding ``+1`` Pocket
     Pal unit (``+42`` h/wk terrestrial / ``+21`` h/wk orbital duty pool, with
     explicit electrical charging kWh/wk and recurring wear-part spares
     fabrication-bay h/wk penalties derived from
     ``examples/settlement-002/spares-requests.json``), proving both clear the
     ``settlement-002`` surplus threshold in simulation.
   - Documents the unlocked ``deep-space-ship`` anchored microgravity humanoid
     transit unit (``21`` h/wk = ``3 h/day x 7``, mirroring ``orbital-station``,
     zero local ISRU resupply, wear-part spares carried in tanked manifest and
     supplemented by an onboard compact additive fabrication bay).

2. ``build_settlement_004_contribution`` (``emit-settlement-004``, schema
   ``operations-contribution/2``):
   - Preserves the exact 8 non-ship site capabilities and honest 5-skill ``R0``
     mapping from ``settlement-003`` so Phase 3 can measure baseline vs.
     counterfactual ``CAP-INC-01..06`` cleanly.
   - Unlocks ``deep-space-ship`` to ``21`` h/wk (``declared_assumption``,
     ``readiness: "R0"``, ``max_safety_class: "S2_human_in_loop"``,
     ``source_ref: "examples/settlement-004/fleet-relief-analysis.json"``).
   - Preserves the 8 ``settlement-003`` robotics-bay tasks and adds 2
     ``deep-space-ship`` tasks: anchored-unit self-maintenance (``2.5`` h/wk,
     ``machine_maintenance``, ``S2_human_in_loop``) and onboard additive
     wear-part spares fabrication (``1.2`` h/wk, ``additive_fabrication``,
     ``S1_supervised_low_risk``).

Pocket Pal remains strictly at ``digital_concept`` / ``R0`` with
``simulation_only=true``, ``physical_operation_authorized=false``,
``human_review_required=true``, ``manufacturing_release=false``,
``fabrication_release=false``, ``eligible_for_fabrication=false``,
``physical_flight_ready=false``, ``habitability_assessed=false``,
``sustainability="not_assessed"``, and ``BG-001..015`` UNRESOLVED.
"""

from __future__ import annotations

import csv
from decimal import Decimal
import io
from pathlib import Path
from typing import Any

from .capability_roadmap import (
    DEFAULT_CAPABILITY_ROADMAP_RELPATH,
    DEFAULT_SITE_SUMMARY_CSV_RELPATH,
    HUB_ALLOCATION_COMMIT,
    HUB_REPO,
    SITE_SUMMARY_CSV_COLUMNS,
    validate_capability_roadmap,
)
from .operating_cycles import CANONICAL_GATE_IDS
from .settlement import (
    DEFAULT_REGISTRY_RELPATH,
    DEFAULT_REPO_ROOT,
    REPO_NAME,
    ZONE_ID,
    _dec,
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
from .settlement_004_contract import (
    CONTRIBUTION_SCHEMA as OPERATIONS_CONTRIBUTION_V2_SCHEMA,
    OperationsError,
    SCENARIO_ID as EXPECTED_SCENARIO_V4_ID,
    SCENARIO_SCHEMA as SCENARIO_V4_SCHEMA,
    canonicalize_contribution,
    fmt_decimal,
    load_scenario,
    parse_nonneg_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .settlement_multisite import (
    DEFAULT_CONTRIBUTION_V2_RELPATH,
    DEFAULT_SPARES_LEDGER_RELPATH,
    ORBITAL_STATION_POCKET_PAL_OPS,
    SEVEN,
)
from .task import TaskContractError, _list, _object, _text

FLEET_RELIEF_SCHEMA = "humanoid-fleet-relief-analysis/1"

PINNED_SCENARIO_V4_SHA256 = (
    "a6294aebab8d506ac3039c3cfb3256060952581cf8ce54d9908264246b12846b"
)
PINNED_SCENARIO_V4_BYTES = 12094
PINNED_CONTRACT_V4_SHA256 = (
    "79caca0e4e5c874382bf08ba822a8ce6b73cd934e2cd99ef1244705afa416a47"
)
PINNED_CONTRACT_V4_BYTES = 47100
PINNED_S3_ALLOCATION_SHA256 = (
    "03122bf6e83c49f1d98fe61b181196f859a70617f59e6a5668a1f9b4c1a41fac"
)

DEFAULT_SCENARIO_V4_RELPATH = "examples/settlement-004/scenario.json"
DEFAULT_FLEET_RELIEF_RELPATH = "examples/settlement-004/fleet-relief-analysis.json"
DEFAULT_OPERATIONS_CONTRIBUTION_V4_RELPATH = (
    "examples/settlement-004/operations-contribution.json"
)

DEFAULT_GENERATED_BY_FLEET_RELIEF = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-fleet-relief "
    "--out examples/settlement-004/fleet-relief-analysis.json"
)
DEFAULT_GENERATED_BY_V4 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-004 "
    "--out examples/settlement-004/operations-contribution.json"
)

ZERO = Decimal("0")
HUNDRED = Decimal("100")
POCKET_PAL_CYCLE_HOURS = Decimal("0.5")
POCKET_PAL_KWH_PER_ROBOT_HOUR = Decimal("2")

# Deep-space transit anchored microgravity humanoid unit parameters (declared assumptions,
# mirroring orbital-station's 3 h/day x 7 = 21 h/wk anchored microgravity benchmark).
DEEP_SPACE_HOURS_PER_DAY = Decimal("3")
DEEP_SPACE_HOURS_PER_WEEK = Decimal("21")
DEEP_SPACE_KWH_PER_DAY = Decimal("6")
DEEP_SPACE_KWH_PER_WEEK = Decimal("42")
DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK = Decimal("2.5")
DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK = Decimal("1.2")

EXPECTED_PINCHED_SITES: tuple[str, ...] = ("earth-subsurface", "orbital-station")

# Pinned settlement-002 baseline net robot surpluses from the frozen settlement-003
# hub allocation (habitat-resource-sandbox examples/settlement-003/allocation/allocation.json,
# pinned via examples/settlement-004/scenario.json base_scenario.allocation_sha256)
# and settlement-002 multisite-balance.json.
PINCHED_SITE_SURPLUS_BASELINES: dict[str, dict[str, Any]] = {
    "earth-subsurface": {
        "settlement_002_net_robot_surplus_hours_per_day": Decimal("3.511674"),
        "settlement_002_net_robot_surplus_hours_per_week": Decimal("24.581718"),
        "settlement_002_other_repo_demand_hours_per_week": Decimal("29.118285"),
        "settlement_002_other_repo_demand_breakdown_hours_per_week": {
            "bioprinting-workbench": Decimal("8.993285"),
            "open-construction-equipment": Decimal("7"),
            "organoid-phenotyping": Decimal("9.625"),
            "rural-florida-agriculture": Decimal("3.5"),
        },
        "expected_plus_one_unit_hours_per_week": Decimal("42"),
        "unit_profile_label": "terrestrial_full_registry_pocket_pal",
        "discrete_shift_cycles_per_week": 6,
        "shared_bus_context": (
            "earth-subsurface already runs a settlement-002 shared electrical bus deficit "
            "(144 kWh/day supply vs. 988.650014 kWh/day demand); adding +84 kWh/wk "
            "(+12 kWh/day) for a second terrestrial Pocket Pal unit requires matching "
            "shared-bus generation headroom, whereas Option A duty-cycle extension "
            "(+5.336564 kWh/wk) or zero-energy cross-zone schedule reallocation avoids "
            "major bus expansion while leaving minimal spare capacity for CAP-INC-01..06."
        ),
    },
    "orbital-station": {
        "settlement_002_net_robot_surplus_hours_per_day": Decimal("1.888496"),
        "settlement_002_net_robot_surplus_hours_per_week": Decimal("13.219472"),
        "settlement_002_other_repo_demand_hours_per_week": Decimal("7.780528"),
        "settlement_002_other_repo_demand_breakdown_hours_per_week": {
            "bioprinting-workbench": Decimal("2.093028"),
            "organoid-phenotyping": Decimal("4.8125"),
            "rural-florida-agriculture": Decimal("0.875"),
        },
        "expected_plus_one_unit_hours_per_week": Decimal("21"),
        "unit_profile_label": "anchored_microgravity_pocket_pal",
        "discrete_shift_cycles_per_week": 5,
        "shared_bus_context": (
            "orbital-station already runs a settlement-002 shared electrical bus deficit "
            "(104 kWh/day supply vs. 318.036569 kWh/day demand); adding +42 kWh/wk "
            "(+6 kWh/day) for a second anchored microgravity Pocket Pal unit requires "
            "station solar-array / bus capacity expansion and rack mass/volume clearance, "
            "whereas Option A duty-cycle extension (+4.561056 kWh/wk) or zero-energy "
            "cross-zone schedule reallocation minimizes station power pressure."
        ),
    },
}

REQUIRED_TRUE_GOVERNANCE_FLAGS: tuple[str, ...] = (
    "simulation_only",
    "human_review_required",
    "gates_unresolved",
)
REQUIRED_FALSE_GOVERNANCE_FLAGS: tuple[str, ...] = (
    "physical_operation_authorized",
    "manufacturing_release",
    "fabrication_release",
    "eligible_for_fabrication",
)


def _r0_option_governance() -> dict[str, Any]:
    """Return canonical R0 simulation-only governance flags for a relief option."""
    return {
        "bg_gates_status": "UNRESOLVED",
        "eligible_for_fabrication": False,
        "fabrication_release": False,
        "gates_unresolved": True,
        "human_review_required": True,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "readiness": HUMANOID_READINESS,
        "simulation_only": True,
    }


def _parse_site_summary_csv(
    path: Path,
    declared_sites: list[str],
) -> tuple[dict[str, dict[str, Any]], bytes]:
    """Read and strictly validate examples/settlement-003/allocation/site-summary.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read site-summary CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"site-summary CSV {path} is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != SITE_SUMMARY_CSV_COLUMNS:
        raise TaskContractError(
            f"site-summary CSV header mismatch at {path}: expected "
            f"{list(SITE_SUMMARY_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    rows_by_site: dict[str, dict[str, Any]] = {}
    for row_num, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(f"site-summary CSV row {row_num} has malformed column count")
        site_id = _text(row["site_id"], f"site-summary row {row_num}.site_id")
        if site_id in rows_by_site:
            raise TaskContractError(f"duplicate site_id in site-summary CSV: {site_id!r}")
        try:
            humanoid_hours = parse_nonneg_decimal_str(row["humanoid_hours"])
            crew_hours = parse_nonneg_decimal_str(row["crew_hours"])
            fab_hours = parse_nonneg_decimal_str(row["fabrication_bay_hours"])
            total_demand = parse_nonneg_decimal_str(row["total_demand_hours"])
            automated_hours = parse_nonneg_decimal_str(row["automated_hours"])
        except ValueError as exc:
            raise TaskContractError(
                f"site-summary CSV row {row_num} ({site_id}) invalid decimal: {exc}"
            ) from exc
        rows_by_site[site_id] = {
            "site_id": site_id,
            "tier": _text(row["tier"], f"site-summary row {row_num}.tier"),
            "total_demand_hours": total_demand,
            "automated_hours": automated_hours,
            "crew_hours": crew_hours,
            "humanoid_hours": humanoid_hours,
            "fabrication_bay_hours": fab_hours,
            "settlement_002_crosscheck_status": _text(
                row["settlement_002_crosscheck_status"],
                f"site-summary row {row_num}.settlement_002_crosscheck_status",
            ),
        }

    if missing := sorted(set(declared_sites) - set(rows_by_site.keys())):
        raise TaskContractError(
            "site-summary CSV missing declared sites: " + ", ".join(missing)
        )
    if extra := sorted(set(rows_by_site.keys()) - set(declared_sites)):
        raise TaskContractError(
            "site-summary CSV contains undeclared sites: " + ", ".join(extra)
        )
    return rows_by_site, raw


def _extract_pocket_pal_unit_profile(
    spares_ledger: dict[str, Any],
    site_id: str,
) -> dict[str, Any]:
    """Derive +1 Pocket Pal unit duty pool, charging kWh/wk, and spares fab-bay h/wk."""
    ledgers = _list(spares_ledger.get("site_ledgers"), "spares_ledger.site_ledgers")
    matches = [
        _object(item, f"spares_ledger.site_ledgers[{idx}]")
        for idx, item in enumerate(ledgers)
        if isinstance(item, dict) and item.get("site_id") == site_id
    ]
    if len(matches) != 1:
        raise TaskContractError(
            f"expected exactly 1 site_ledger entry for {site_id!r} in spares ledger, "
            f"found {len(matches)}"
        )
    ledger = matches[0]
    fleet_ops = _object(ledger.get("fleet_operations"), f"{site_id}.fleet_operations")
    zone_alloc = _object(fleet_ops.get("zone_allocation"), f"{site_id}.zone_allocation")
    by_platform = _object(zone_alloc.get("by_platform"), f"{site_id}.by_platform")
    pp = _object(by_platform.get("pocket-pal"), f"{site_id}.by_platform.pocket-pal")

    pp_hours_day = _dec(
        pp.get("available_hours_per_day"),
        f"{site_id}.pocket-pal.available_hours_per_day",
    )
    pp_kwh_day = _dec(
        pp.get("electricity_kwh_per_day"),
        f"{site_id}.pocket-pal.electricity_kwh_per_day",
    )
    pp_hours_week = pp_hours_day * SEVEN
    pp_kwh_week = pp_kwh_day * SEVEN
    if pp_hours_week <= ZERO:
        raise TaskContractError(f"{site_id} Pocket Pal weekly hours must be positive")
    kwh_per_robot_hour = pp_kwh_week / pp_hours_week
    if kwh_per_robot_hour != POCKET_PAL_KWH_PER_ROBOT_HOUR:
        raise TaskContractError(
            f"{site_id} Pocket Pal charging rate expected {POCKET_PAL_KWH_PER_ROBOT_HOUR} "
            f"kWh/robot-h, got {kwh_per_robot_hour}"
        )

    spares_requests = _list(ledger.get("spares_requests"), f"{site_id}.spares_requests")
    breakdown: list[dict[str, Any]] = []
    total_parts_per_week = ZERO
    total_fab_hours_per_week = ZERO
    for idx, raw_sr in enumerate(spares_requests):
        sr = _object(raw_sr, f"{site_id}.spares_requests[{idx}]")
        platforms = _list(sr.get("applicable_platforms"), f"{site_id}.spares_requests[{idx}].applicable_platforms")
        if "pocket-pal" not in platforms:
            continue
        category = _text(sr.get("part_category"), f"{site_id}.spares_requests[{idx}].part_category")
        base_rate = _dec(
            sr.get("base_rate_per_100_robot_hours"),
            f"{site_id}.{category}.base_rate_per_100_robot_hours",
        )
        wear_mult = _dec(
            sr.get("site_wear_multiplier"),
            f"{site_id}.{category}.site_wear_multiplier",
        )
        fab_per_part = _dec(
            sr.get("fabrication_bay_hours_per_part"),
            f"{site_id}.{category}.fabrication_bay_hours_per_part",
        )
        parts_week = (pp_hours_week / HUNDRED) * base_rate * wear_mult
        fab_week = parts_week * fab_per_part
        total_parts_per_week += parts_week
        total_fab_hours_per_week += fab_week
        breakdown.append(
            {
                "part_category": category,
                "base_rate_per_100_robot_hours": fmt_decimal(base_rate),
                "site_wear_multiplier": fmt_decimal(wear_mult),
                "fabrication_bay_hours_per_part": fmt_decimal(fab_per_part),
                "expected_parts_per_week": fmt_decimal(parts_week),
                "additional_fabrication_bay_hours_per_week": fmt_decimal(fab_week),
                "part_mass_kg": None,
                "part_mass_status": "not_assessed",
            }
        )

    if not breakdown:
        raise TaskContractError(f"no Pocket Pal wear-part spares entries found for {site_id!r}")

    breakdown.sort(key=lambda item: item["part_category"])
    return {
        "active_operation_count": int(pp.get("active_operation_count", 0)),
        "mode": _text(pp.get("mode"), f"{site_id}.pocket-pal.mode"),
        "hours_per_day": pp_hours_day,
        "hours_per_week": pp_hours_week,
        "electricity_kwh_per_day": pp_kwh_day,
        "electricity_kwh_per_week": pp_kwh_week,
        "kwh_per_robot_hour": kwh_per_robot_hour,
        "expected_parts_per_week": total_parts_per_week,
        "spares_fabrication_bay_hours_per_week": total_fab_hours_per_week,
        "spares_fab_hours_per_robot_hour": total_fab_hours_per_week / pp_hours_week,
        "spares_breakdown_by_category": breakdown,
    }


def _check_governance_dict(
    gov: Any,
    prefix: str,
    errors: list[str],
    *,
    require_flight_flags: bool = False,
) -> None:
    if not isinstance(gov, dict):
        errors.append(f"{prefix} must be an object")
        return
    if gov.get("readiness") != HUMANOID_READINESS:
        errors.append(f"{prefix}.readiness must be {HUMANOID_READINESS!r}")
    if gov.get("bg_gates_status") != "UNRESOLVED":
        errors.append(f"{prefix}.bg_gates_status must be 'UNRESOLVED'")
    for flag in REQUIRED_TRUE_GOVERNANCE_FLAGS:
        if gov.get(flag) is not True:
            errors.append(f"{prefix}.{flag} must be true")
    for flag in REQUIRED_FALSE_GOVERNANCE_FLAGS:
        if gov.get(flag) is not False:
            errors.append(f"{prefix}.{flag} must be false")
    if require_flight_flags:
        if gov.get("physical_flight_ready") is not False:
            errors.append(f"{prefix}.physical_flight_ready must be false")
        if gov.get("habitability_assessed") is not False:
            errors.append(f"{prefix}.habitability_assessed must be false")
        if gov.get("sustainability") != "not_assessed":
            errors.append(f"{prefix}.sustainability must be 'not_assessed'")


def validate_fleet_relief_analysis(obj: Any) -> list[str]:
    """Validate a humanoid-fleet-relief-analysis/1 document and return error strings."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["fleet-relief-analysis root must be a JSON object"]

    if obj.get("schema") != FLEET_RELIEF_SCHEMA:
        errors.append(f"schema must be {FLEET_RELIEF_SCHEMA!r}")
    if obj.get("scenario_id") != EXPECTED_SCENARIO_V4_ID:
        errors.append(f"scenario_id must be {EXPECTED_SCENARIO_V4_ID!r}")
    if obj.get("repo") != REPO_NAME:
        errors.append(f"repo must be {REPO_NAME!r}")
    if obj.get("zone_id") != ZONE_ID:
        errors.append(f"zone_id must be {ZONE_ID!r}")
    if obj.get("platform_id") != "pocket-pal":
        errors.append("platform_id must be 'pocket-pal'")
    if obj.get("platform_stage") != "digital_concept":
        errors.append("platform_stage must be 'digital_concept'")

    boundaries = obj.get("boundaries")
    _check_governance_dict(boundaries, "boundaries", errors, require_flight_flags=True)
    if isinstance(boundaries, dict):
        if boundaries.get("scope") != "simulation_only":
            errors.append("boundaries.scope must be 'simulation_only'")
        if boundaries.get("synthetic") is not True:
            errors.append("boundaries.synthetic must be true")
        if boundaries.get("checked_poses") != 0:
            errors.append("boundaries.checked_poses must be 0")
        if boundaries.get("consumable_mass_kg_imputed") is not False:
            errors.append("boundaries.consumable_mass_kg_imputed must be false")
        if boundaries.get("unresolved_gate_ids") != list(CANONICAL_GATE_IDS):
            errors.append("boundaries.unresolved_gate_ids must list BG-001..BG-015")

    pinched = obj.get("pinched_sites")
    if not isinstance(pinched, list) or len(pinched) != len(EXPECTED_PINCHED_SITES):
        errors.append(
            f"pinched_sites must be a list of length {len(EXPECTED_PINCHED_SITES)}"
        )
    else:
        found_ids = tuple(
            entry.get("site_id") for entry in pinched if isinstance(entry, dict)
        )
        if found_ids != EXPECTED_PINCHED_SITES:
            errors.append(
                f"pinched_sites must match {list(EXPECTED_PINCHED_SITES)!r}, got {list(found_ids)!r}"
            )
        for idx, entry in enumerate(pinched):
            prefix = f"pinched_sites[{idx}]"
            if not isinstance(entry, dict):
                errors.append(f"{prefix} must be an object")
                continue
            sid = entry.get("site_id")
            if entry.get("settlement_002_crosscheck_status") != "exceeds_settlement_002_surplus":
                errors.append(
                    f"{prefix}.settlement_002_crosscheck_status must be 'exceeds_settlement_002_surplus'"
                )
            try:
                gross = parse_nonneg_decimal_str(entry.get("humanoid_gross_capability_hours_per_week"))
                other = parse_nonneg_decimal_str(entry.get("settlement_002_other_repo_demand_hours_per_week"))
                surplus = parse_nonneg_decimal_str(entry.get("settlement_002_net_robot_surplus_hours_per_week"))
                alloc = parse_nonneg_decimal_str(entry.get("phase3_allocated_humanoid_hours_per_week"))
                exceed = parse_nonneg_decimal_str(entry.get("surplus_exceedance_hours_per_week"))
                fab_alloc = parse_nonneg_decimal_str(entry.get("phase3_allocated_fabrication_bay_hours_per_week"))
                fab_cap = parse_nonneg_decimal_str(entry.get("oce_fabrication_bay_weekly_capacity_hours"))
                fab_head = parse_nonneg_decimal_str(entry.get("remaining_weekly_fab_bay_headroom_hours"))
                wo_head = parse_nonneg_decimal_str(entry.get("remaining_wo_rob_001_weekly_headroom_hours"))
            except ValueError as exc:
                errors.append(f"{prefix} decimal validation failed: {exc}")
                continue

            if gross - other != surplus:
                errors.append(
                    f"{prefix} gross ({gross}) - other_repo_demand ({other}) != surplus ({surplus})"
                )
            if alloc <= surplus:
                errors.append(f"{prefix} allocated ({alloc}) must exceed surplus ({surplus})")
            if alloc - surplus != exceed:
                errors.append(
                    f"{prefix} allocated ({alloc}) - surplus ({surplus}) != exceedance ({exceed})"
                )
            if fab_cap - fab_alloc != fab_head:
                errors.append(f"{prefix} fab_cap - fab_alloc != remaining_weekly_fab_bay_headroom_hours")

            options = entry.get("relief_options")
            if not isinstance(options, dict):
                errors.append(f"{prefix}.relief_options must be an object")
                continue

            for opt_key in ("option_a_schedule_duty_cycle_shift", "option_b_add_one_pocket_pal_unit"):
                opt = options.get(opt_key)
                op = f"{prefix}.relief_options.{opt_key}"
                if not isinstance(opt, dict):
                    errors.append(f"{op} must be an object")
                    continue
                _check_governance_dict(opt.get("governance"), f"{op}.governance", errors)
                if opt.get("clears_surplus_threshold") is not True:
                    errors.append(f"{op}.clears_surplus_threshold must be true")
                if opt.get("post_relief_crosscheck_status") != "within_settlement_002_surplus":
                    errors.append(
                        f"{op}.post_relief_crosscheck_status must be 'within_settlement_002_surplus'"
                    )
                try:
                    added = parse_nonneg_decimal_str(opt.get("added_robot_hours_per_week"))
                    post_surplus = parse_nonneg_decimal_str(opt.get("post_relief_net_surplus_hours_per_week"))
                    post_margin = parse_nonneg_decimal_str(opt.get("post_relief_margin_hours_per_week"))
                except ValueError as exc:
                    errors.append(f"{op} invalid decimal: {exc}")
                    continue
                if surplus + added != post_surplus:
                    errors.append(f"{op} surplus + added != post_relief_net_surplus_hours_per_week")
                if post_surplus < alloc:
                    errors.append(f"{op} post_relief_net_surplus ({post_surplus}) < allocated ({alloc})")
                if post_surplus - alloc != post_margin:
                    errors.append(f"{op} post_surplus - allocated != post_relief_margin_hours_per_week")

                if opt_key == "option_a_schedule_duty_cycle_shift":
                    if added != exceed:
                        errors.append(f"{op} added_robot_hours_per_week ({added}) must equal exceedance ({exceed})")
                else:
                    expected_unit_h = PINCHED_SITE_SURPLUS_BASELINES.get(sid, {}).get(
                        "expected_plus_one_unit_hours_per_week"
                    )
                    if expected_unit_h is not None and added != expected_unit_h:
                        errors.append(
                            f"{op} added_robot_hours_per_week must be {expected_unit_h}, got {added}"
                        )
                    try:
                        add_kwh = parse_nonneg_decimal_str(opt.get("additional_electrical_charging_kwh_per_week"))
                        add_fab = parse_nonneg_decimal_str(opt.get("additional_spares_fabrication_bay_hours_per_week"))
                        post_fab = parse_nonneg_decimal_str(opt.get("post_relief_fab_bay_allocated_hours_per_week"))
                        post_fab_head = parse_nonneg_decimal_str(opt.get("remaining_weekly_fab_bay_headroom_after_relief"))
                        post_wo_head = parse_nonneg_decimal_str(opt.get("remaining_wo_rob_001_weekly_headroom_after_relief"))
                    except ValueError as exc:
                        errors.append(f"{op} option B penalty decimal invalid: {exc}")
                        continue
                    if add_kwh <= ZERO:
                        errors.append(f"{op}.additional_electrical_charging_kwh_per_week must be > 0")
                    if add_fab <= ZERO:
                        errors.append(f"{op}.additional_spares_fabrication_bay_hours_per_week must be > 0")
                    if fab_alloc + add_fab != post_fab:
                        errors.append(f"{op} fab_alloc + add_fab != post_relief_fab_bay_allocated_hours_per_week")
                    if fab_head - add_fab != post_fab_head:
                        errors.append(f"{op} fab_head - add_fab != remaining_weekly_fab_bay_headroom_after_relief")
                    if wo_head - add_fab != post_wo_head:
                        errors.append(f"{op} wo_head - add_fab != remaining_wo_rob_001_weekly_headroom_after_relief")
                    if opt.get("part_mass_kg") is not None or opt.get("part_mass_status") != "not_assessed":
                        errors.append(f"{op} part_mass_kg must be null and part_mass_status 'not_assessed'")
                    breakdown = opt.get("spares_breakdown_by_category")
                    if not isinstance(breakdown, list) or not breakdown:
                        errors.append(f"{op}.spares_breakdown_by_category must be a non-empty list")
                    else:
                        cat_sum = ZERO
                        for b_idx, row in enumerate(breakdown):
                            if not isinstance(row, dict):
                                errors.append(f"{op}.spares_breakdown_by_category[{b_idx}] must be an object")
                                continue
                            if row.get("part_mass_kg") is not None or row.get("part_mass_status") != "not_assessed":
                                errors.append(f"{op}.spares_breakdown_by_category[{b_idx}] mass must be not_assessed")
                            try:
                                cat_sum += parse_nonneg_decimal_str(row.get("additional_fabrication_bay_hours_per_week"))
                            except ValueError as exc:
                                errors.append(f"{op}.spares_breakdown_by_category[{b_idx}] invalid fab hours: {exc}")
                        if fmt_decimal(cat_sum) != fmt_decimal(add_fab):
                            errors.append(
                                f"{op} spares category sum ({cat_sum}) != additional_spares_fabrication_bay_hours_per_week ({add_fab})"
                            )

    ship = obj.get("deep_space_ship_unit")
    if not isinstance(ship, dict):
        errors.append("deep_space_ship_unit must be an object")
    else:
        _check_governance_dict(
            ship.get("governance"), "deep_space_ship_unit.governance", errors, require_flight_flags=True
        )
        if ship.get("site_id") != "deep-space-ship":
            errors.append("deep_space_ship_unit.site_id must be 'deep-space-ship'")
        if ship.get("tier") != "comparative_transit_ledger":
            errors.append("deep_space_ship_unit.tier must be 'comparative_transit_ledger'")
        if ship.get("zero_local_isru_resupply") is not True:
            errors.append("deep_space_ship_unit.zero_local_isru_resupply must be true")
        if ship.get("part_mass_kg") is not None or ship.get("part_mass_status") != "not_assessed":
            errors.append("deep_space_ship_unit part_mass_kg must be null and part_mass_status 'not_assessed'")
        try:
            h_day = parse_nonneg_decimal_str(ship.get("hours_per_day"))
            h_wk = parse_nonneg_decimal_str(ship.get("weekly_duty_pool_hours"))
            kwh_day = parse_nonneg_decimal_str(ship.get("electrical_charging_kwh_per_day"))
            kwh_wk = parse_nonneg_decimal_str(ship.get("electrical_charging_kwh_per_week"))
            maint_wk = parse_nonneg_decimal_str(ship.get("anchored_self_maintenance_hours_per_week"))
            orb_spares = parse_nonneg_decimal_str(ship.get("orbital_benchmark_spares_hours_per_week"))
            cont_spares = parse_nonneg_decimal_str(ship.get("transit_zero_isru_contingency_spares_hours_per_week"))
            onboard_spares = parse_nonneg_decimal_str(ship.get("onboard_additive_spares_hours_per_week"))
        except ValueError as exc:
            errors.append(f"deep_space_ship_unit decimal invalid: {exc}")
        else:
            if h_day * SEVEN != h_wk or h_wk != DEEP_SPACE_HOURS_PER_WEEK:
                errors.append("deep_space_ship_unit weekly_duty_pool_hours must equal 3 * 7 = 21")
            if kwh_day * SEVEN != kwh_wk or kwh_wk != DEEP_SPACE_KWH_PER_WEEK:
                errors.append("deep_space_ship_unit electrical_charging_kwh_per_week must equal 6 * 7 = 42")
            if maint_wk != DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK:
                errors.append("deep_space_ship_unit anchored_self_maintenance_hours_per_week must be 2.5")
            if orb_spares + cont_spares != onboard_spares or onboard_spares != DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK:
                errors.append("deep_space_ship_unit onboard_additive_spares_hours_per_week must equal orbital + contingency = 1.2")

    return errors


def build_fleet_relief_analysis(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    site_summary_csv_path: Path | None = None,
    capability_roadmap_path: Path | None = None,
    registry_path: Path | None = None,
    profile_path: Path | None = None,
    contribution_v2_path: Path | None = None,
    spares_requests_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate humanoid-robotics' settlement-004 fleet-relief analysis."""
    root = Path(repo_root).resolve()
    scen_path = Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_V4_RELPATH
    summary_path = (
        Path(site_summary_csv_path)
        if site_summary_csv_path is not None
        else root / DEFAULT_SITE_SUMMARY_CSV_RELPATH
    )
    roadmap_path = (
        Path(capability_roadmap_path)
        if capability_roadmap_path is not None
        else root / DEFAULT_CAPABILITY_ROADMAP_RELPATH
    )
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
        raise TaskContractError(f"invalid settlement-004 scenario {scen_path}: {exc}") from exc

    if scenario.get("schema") != SCENARIO_V4_SCHEMA or scenario.get("scenario_id") != EXPECTED_SCENARIO_V4_ID:
        raise TaskContractError(
            f"expected {SCENARIO_V4_SCHEMA} / {EXPECTED_SCENARIO_V4_ID} at {scen_path}"
        )
    scenario_raw = scen_path.read_bytes()

    base_scenario = _object(scenario.get("base_scenario"), "scenario.base_scenario")
    if base_scenario.get("scenario_id") != "settlement-003":
        raise TaskContractError("settlement-004 base_scenario.scenario_id must be 'settlement-003'")
    if base_scenario.get("allocation_sha256") != PINNED_S3_ALLOCATION_SHA256:
        raise TaskContractError(
            f"settlement-004 base_scenario.allocation_sha256 mismatch: expected "
            f"{PINNED_S3_ALLOCATION_SHA256}, got {base_scenario.get('allocation_sha256')!r}"
        )

    sites_by_id = {site["site_id"]: site for site in scenario["sites"]}
    declared_sites = [site["site_id"] for site in scenario["sites"]]
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}

    ship_site = sites_by_id.get("deep-space-ship")
    if not isinstance(ship_site, dict) or ship_site.get("tier") != "comparative_transit_ledger":
        raise TaskContractError(
            "settlement-004 scenario must declare deep-space-ship with tier 'comparative_transit_ledger'"
        )

    site_summary_rows, summary_raw = _parse_site_summary_csv(summary_path, declared_sites)

    roadmap, roadmap_sha = _load_json_object(roadmap_path, "settlement-003 capability roadmap")
    roadmap_errors = validate_capability_roadmap(roadmap)
    if roadmap_errors:
        raise TaskContractError(
            "invalid settlement-003 capability roadmap: " + "; ".join(roadmap_errors)
        )
    roadmap_by_site = {
        row["site_id"]: row
        for row in _list(
            _object(roadmap.get("fab_bay_coupling_summary"), "roadmap.fab_bay_coupling_summary").get("by_site"),
            "roadmap.fab_bay_coupling_summary.by_site",
        )
    }

    registry, _ = _load_json_object(reg_path, "robot-operations registry")
    registry_ops = _validate_registry_and_mapping(registry, declared_skills)

    profile, _ = _load_json_object(prof_path, "Pocket Pal robot profile")
    _validate_pocket_pal_profile(profile)

    contribution_v2, s2_sha = _load_json_object(s2_path, "settlement-002 contribution")
    s2_robot_hours_per_day = _extract_s2_robot_hours_per_day(contribution_v2)

    spares_ledger, spares_sha = _load_json_object(spares_path, "settlement-002 spares ledger")
    spares_fab_by_site = _extract_spares_fabrication_hours_per_week(spares_ledger)

    # Identify pinched sites strictly from BOTH site-summary.csv AND capability-roadmap.json.
    csv_pinched = tuple(
        sorted(
            sid
            for sid, row in site_summary_rows.items()
            if row["settlement_002_crosscheck_status"] == "exceeds_settlement_002_surplus"
        )
    )
    roadmap_pinched = tuple(
        sorted(
            sid
            for sid, row in roadmap_by_site.items()
            if row["settlement_002_crosscheck_status"] == "exceeds_settlement_002_surplus"
        )
    )
    if csv_pinched != roadmap_pinched:
        raise TaskContractError(
            f"pinched-site mismatch between site-summary.csv ({csv_pinched}) and "
            f"capability-roadmap.json ({roadmap_pinched})"
        )
    if csv_pinched != EXPECTED_PINCHED_SITES:
        raise TaskContractError(
            f"expected pinched sites {EXPECTED_PINCHED_SITES}, found {csv_pinched}"
        )

    pinched_entries: list[dict[str, Any]] = []
    for site_id in EXPECTED_PINCHED_SITES:
        csv_row = site_summary_rows[site_id]
        rm_row = roadmap_by_site[site_id]
        baseline = PINCHED_SITE_SURPLUS_BASELINES[site_id]

        # Cross-check site-summary.csv vs capability-roadmap.json vs settlement-002 contribution.
        alloc_hum = csv_row["humanoid_hours"]
        rm_alloc_hum = parse_nonneg_decimal_str(rm_row["phase3_humanoid_allocated_hours_per_week"])
        if alloc_hum != rm_alloc_hum:
            raise TaskContractError(
                f"{site_id} humanoid_hours mismatch: site-summary.csv={alloc_hum}, "
                f"capability-roadmap.json={rm_alloc_hum}"
            )
        alloc_fab = csv_row["fabrication_bay_hours"]
        rm_alloc_fab = parse_nonneg_decimal_str(
            rm_row["phase3_allocated_fabrication_bay_hours_per_week"]
        )
        if alloc_fab != rm_alloc_fab:
            raise TaskContractError(
                f"{site_id} fabrication_bay_hours mismatch: site-summary.csv={alloc_fab}, "
                f"capability-roadmap.json={rm_alloc_fab}"
            )

        gross_hum = parse_nonneg_decimal_str(rm_row["humanoid_current_capability_hours_per_week"])
        s2_gross = s2_robot_hours_per_day[site_id] * SEVEN
        if gross_hum != s2_gross:
            raise TaskContractError(
                f"{site_id} gross humanoid hours mismatch: roadmap={gross_hum}, "
                f"settlement-002 7x={s2_gross}"
            )

        net_surplus = baseline["settlement_002_net_robot_surplus_hours_per_week"]
        other_demand = baseline["settlement_002_other_repo_demand_hours_per_week"]
        if gross_hum - other_demand != net_surplus:
            raise TaskContractError(
                f"{site_id} baseline surplus conservation failed: "
                f"{gross_hum} - {other_demand} != {net_surplus}"
            )
        if baseline["settlement_002_net_robot_surplus_hours_per_day"] * SEVEN != net_surplus:
            raise TaskContractError(f"{site_id} daily-to-weekly surplus conversion mismatch")
        if sum(baseline["settlement_002_other_repo_demand_breakdown_hours_per_week"].values(), ZERO) != other_demand:
            raise TaskContractError(f"{site_id} other-repo demand breakdown sum mismatch")

        exceedance = alloc_hum - net_surplus
        if exceedance <= ZERO:
            raise TaskContractError(f"{site_id} is not over surplus: {alloc_hum} <= {net_surplus}")

        fab_cap = parse_nonneg_decimal_str(rm_row["oce_fabrication_bay_weekly_capacity_hours"])
        wo_slot = parse_nonneg_decimal_str(rm_row["oce_wo_rob_001_weekly_slot_hours"])
        recurring_spares = parse_nonneg_decimal_str(rm_row["humanoid_recurring_spares_hours_per_week"])
        fab_headroom = parse_nonneg_decimal_str(rm_row["remaining_weekly_fab_bay_headroom_hours"])
        wo_headroom = parse_nonneg_decimal_str(rm_row["remaining_wo_rob_001_weekly_headroom_hours"])

        pp_unit = _extract_pocket_pal_unit_profile(spares_ledger, site_id)
        if pp_unit["hours_per_week"] != baseline["expected_plus_one_unit_hours_per_week"]:
            raise TaskContractError(
                f"{site_id} Pocket Pal unit weekly hours expected "
                f"{baseline['expected_plus_one_unit_hours_per_week']}, got {pp_unit['hours_per_week']}"
            )

        # Option A: Schedule / duty-cycle shift (exact break-even reallocation + discrete cycle equivalent)
        opt_a_post_surplus = net_surplus + exceedance
        opt_a_post_margin = opt_a_post_surplus - alloc_hum
        opt_a_duty_ext_kwh = exceedance * pp_unit["kwh_per_robot_hour"]
        opt_a_duty_ext_fab = Decimal(
            fmt_decimal(exceedance * pp_unit["spares_fab_hours_per_robot_hour"])
        )
        opt_a_post_fab_ext = alloc_fab + opt_a_duty_ext_fab
        opt_a_rem_fab_ext = fab_headroom - opt_a_duty_ext_fab
        opt_a_rem_wo_ext = wo_headroom - opt_a_duty_ext_fab

        discrete_cycles = baseline["discrete_shift_cycles_per_week"]
        discrete_hours = Decimal(discrete_cycles) * POCKET_PAL_CYCLE_HOURS
        discrete_post_surplus = net_surplus + discrete_hours
        discrete_post_margin = discrete_post_surplus - alloc_hum
        discrete_kwh = discrete_hours * pp_unit["kwh_per_robot_hour"]
        discrete_fab = Decimal(
            fmt_decimal(discrete_hours * pp_unit["spares_fab_hours_per_robot_hour"])
        )

        option_a = {
            "option_id": f"{site_id}:option-a-schedule-duty-cycle-shift",
            "title": "Schedule / duty-cycle shift (existing unit reallocation)",
            "mechanism": (
                "Reallocate or extend off-peak scheduled Pocket Pal windows by the exact "
                f"surplus exceedance ({fmt_decimal(exceedance)} h/wk; ~{exceedance:.2f} h/wk) "
                "without deploying additional robot hardware."
            ),
            "added_robot_hours_per_week": fmt_decimal(exceedance),
            "added_robot_hours_per_day_avg": fmt_decimal(exceedance / SEVEN),
            "post_relief_net_surplus_hours_per_week": fmt_decimal(opt_a_post_surplus),
            "post_relief_margin_hours_per_week": fmt_decimal(opt_a_post_margin),
            "clears_surplus_threshold": opt_a_post_surplus >= alloc_hum,
            "post_relief_crosscheck_status": (
                "within_settlement_002_surplus"
                if opt_a_post_surplus >= alloc_hum
                else "exceeds_settlement_002_surplus"
            ),
            "duty_cycle_extension_penalties": {
                "additional_electrical_charging_kwh_per_week": fmt_decimal(opt_a_duty_ext_kwh),
                "additional_electrical_charging_kwh_per_day_avg": fmt_decimal(opt_a_duty_ext_kwh / SEVEN),
                "additional_spares_fabrication_bay_hours_per_week": fmt_decimal(opt_a_duty_ext_fab),
                "post_relief_fab_bay_allocated_hours_per_week": fmt_decimal(opt_a_post_fab_ext),
                "remaining_weekly_fab_bay_headroom_after_relief": fmt_decimal(opt_a_rem_fab_ext),
                "remaining_wo_rob_001_weekly_headroom_after_relief": fmt_decimal(opt_a_rem_wo_ext),
                "fits_within_site_fab_bay_headroom": opt_a_rem_fab_ext >= ZERO,
                "fits_within_wo_rob_001_headroom": opt_a_rem_wo_ext >= ZERO,
                "post_relief_gross_capability_hours_per_week": fmt_decimal(gross_hum + exceedance),
            },
            "cross_zone_reallocation_alternative": {
                "displaced_settlement_002_rehearsal_hours_per_week": fmt_decimal(exceedance),
                "additional_electrical_charging_kwh_per_week": "0",
                "additional_spares_fabrication_bay_hours_per_week": "0",
                "note": (
                    "Alternatively, shifting the exact deficit out of settlement-002 baseline "
                    "inert rehearsal allocations keeps total fleet hours, charging kWh/wk, and "
                    "spares fab-bay h/wk unchanged at zero energy penalty, at the cost of "
                    "deferring that volume of settlement-002 baseline rehearsals."
                ),
            },
            "discrete_30min_cycle_equivalent": {
                "additional_cycles_per_week": discrete_cycles,
                "hours_per_cycle": fmt_decimal(POCKET_PAL_CYCLE_HOURS),
                "added_robot_hours_per_week": fmt_decimal(discrete_hours),
                "post_relief_net_surplus_hours_per_week": fmt_decimal(discrete_post_surplus),
                "post_relief_margin_hours_per_week": fmt_decimal(discrete_post_margin),
                "additional_electrical_charging_kwh_per_week": fmt_decimal(discrete_kwh),
                "additional_spares_fabrication_bay_hours_per_week": fmt_decimal(discrete_fab),
            },
            "part_mass_kg": None,
            "part_mass_status": "not_assessed",
            "status": "declared_assumption",
            "governance": _r0_option_governance(),
            "trade_study_note": (
                "Clears the informational settlement-002 surplus threshold with minimal power "
                "and workshop overhead and no extra hardware unit, but leaves zero (or tiny "
                "discrete-cycle) humanoid surplus margin for future CAP-INC-01..06 roadmap "
                "workloads."
            ),
        }

        # Option B: Add +1 Pocket Pal unit (exact duty pool, electrical kWh/wk, and spares fab-bay h/wk)
        unit_h_wk = pp_unit["hours_per_week"]
        unit_kwh_wk = pp_unit["electricity_kwh_per_week"]
        unit_fab_wk = Decimal(fmt_decimal(pp_unit["spares_fabrication_bay_hours_per_week"]))
        opt_b_post_gross = gross_hum + unit_h_wk
        opt_b_post_surplus = net_surplus + unit_h_wk
        opt_b_post_margin = opt_b_post_surplus - alloc_hum
        opt_b_post_fab = alloc_fab + unit_fab_wk
        opt_b_post_recurring = recurring_spares + unit_fab_wk
        opt_b_rem_fab = fab_headroom - unit_fab_wk
        opt_b_rem_wo = wo_headroom - unit_fab_wk

        option_b = {
            "option_id": f"{site_id}:option-b-add-one-pocket-pal-unit",
            "title": "Add +1 Pocket Pal unit (R0 fleet expansion)",
            "unit_profile": baseline["unit_profile_label"],
            "pocket_pal_mode": pp_unit["mode"],
            "active_operation_count_per_unit": pp_unit["active_operation_count"],
            "added_units": 1,
            "added_robot_hours_per_day": fmt_decimal(pp_unit["hours_per_day"]),
            "added_robot_hours_per_week": fmt_decimal(unit_h_wk),
            "post_relief_gross_capability_hours_per_week": fmt_decimal(opt_b_post_gross),
            "post_relief_net_surplus_hours_per_week": fmt_decimal(opt_b_post_surplus),
            "post_relief_margin_hours_per_week": fmt_decimal(opt_b_post_margin),
            "clears_surplus_threshold": opt_b_post_surplus >= alloc_hum,
            "post_relief_crosscheck_status": (
                "within_settlement_002_surplus"
                if opt_b_post_surplus >= alloc_hum
                else "exceeds_settlement_002_surplus"
            ),
            "additional_electrical_charging_kwh_per_day": fmt_decimal(pp_unit["electricity_kwh_per_day"]),
            "additional_electrical_charging_kwh_per_week": fmt_decimal(unit_kwh_wk),
            "charging_rate_kwh_per_robot_hour": fmt_decimal(pp_unit["kwh_per_robot_hour"]),
            "additional_spares_expected_parts_per_week": fmt_decimal(pp_unit["expected_parts_per_week"]),
            "additional_spares_fabrication_bay_hours_per_week": fmt_decimal(unit_fab_wk),
            "spares_breakdown_by_category": pp_unit["spares_breakdown_by_category"],
            "post_relief_humanoid_recurring_spares_hours_per_week": fmt_decimal(opt_b_post_recurring),
            "post_relief_fab_bay_allocated_hours_per_week": fmt_decimal(opt_b_post_fab),
            "remaining_weekly_fab_bay_headroom_after_relief": fmt_decimal(opt_b_rem_fab),
            "remaining_wo_rob_001_weekly_headroom_after_relief": fmt_decimal(opt_b_rem_wo),
            "fits_within_site_fab_bay_headroom": opt_b_rem_fab >= ZERO,
            "fits_within_wo_rob_001_headroom": opt_b_rem_wo >= ZERO,
            "additional_crew_supervision_hours_per_week_at_full_unit_utilization": fmt_decimal(unit_h_wk),
            "part_mass_kg": None,
            "part_mass_status": "not_assessed",
            "status": "derived",
            "source_ref": DEFAULT_SPARES_LEDGER_RELPATH,
            "governance": _r0_option_governance(),
            "trade_study_note": (
                f"Clears the surplus threshold with +{fmt_decimal(opt_b_post_margin)} h/wk "
                "headroom for future CAP-INC-01..06 roadmap workloads, and its "
                f"+{fmt_decimal(unit_fab_wk)} h/wk recurring wear-part spares penalty fits "
                f"within both full site fab-bay headroom ({fmt_decimal(fab_headroom)} h/wk) "
                f"and the dedicated WO-ROB-001 slot surplus ({fmt_decimal(wo_headroom)} h/wk). "
                "However, the additional "
                f"+{fmt_decimal(unit_kwh_wk)} kWh/wk charging load and hardware qualification "
                "require shared-bus power expansion and Stage 1-4 / BG-001..015 clearance."
            ),
        }

        pinched_entries.append(
            {
                "site_id": site_id,
                "tier": csv_row["tier"],
                "settlement_002_crosscheck_status": csv_row["settlement_002_crosscheck_status"],
                "humanoid_gross_capability_hours_per_week": fmt_decimal(gross_hum),
                "settlement_002_other_repo_demand_hours_per_week": fmt_decimal(other_demand),
                "settlement_002_other_repo_demand_breakdown_hours_per_week": {
                    repo_name: fmt_decimal(val)
                    for repo_name, val in sorted(
                        baseline["settlement_002_other_repo_demand_breakdown_hours_per_week"].items()
                    )
                },
                "settlement_002_net_robot_surplus_hours_per_day": fmt_decimal(
                    baseline["settlement_002_net_robot_surplus_hours_per_day"]
                ),
                "settlement_002_net_robot_surplus_hours_per_week": fmt_decimal(net_surplus),
                "phase3_allocated_humanoid_hours_per_week": fmt_decimal(alloc_hum),
                "surplus_exceedance_hours_per_week": fmt_decimal(exceedance),
                "gross_capability_headroom_hours_per_week": fmt_decimal(gross_hum - alloc_hum),
                "phase3_crew_hours_per_week": fmt_decimal(csv_row["crew_hours"]),
                "oce_fabrication_bay_weekly_capacity_hours": fmt_decimal(fab_cap),
                "oce_wo_rob_001_weekly_slot_hours": fmt_decimal(wo_slot),
                "phase3_allocated_fabrication_bay_hours_per_week": fmt_decimal(alloc_fab),
                "humanoid_recurring_spares_hours_per_week": fmt_decimal(recurring_spares),
                "remaining_weekly_fab_bay_headroom_hours": fmt_decimal(fab_headroom),
                "remaining_wo_rob_001_weekly_headroom_hours": fmt_decimal(wo_headroom),
                "shared_bus_context": baseline["shared_bus_context"],
                "relief_options": {
                    "option_a_schedule_duty_cycle_shift": option_a,
                    "option_b_add_one_pocket_pal_unit": option_b,
                },
            }
        )

    # Deep-space-ship anchored microgravity transit unit (unlocked in settlement-004)
    orbital_spares_baseline = spares_fab_by_site["orbital-station"]
    transit_contingency = DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK - orbital_spares_baseline
    if transit_contingency < ZERO:
        raise TaskContractError("deep-space-ship onboard additive spares below orbital baseline")

    ship_skills = derive_site_skills("deep-space-ship", registry_ops)
    deep_space_ship_unit = {
        "site_id": "deep-space-ship",
        "title": ship_site["title"],
        "tier": ship_site["tier"],
        "gravity_g": ship_site["gravity_g"],
        "atmosphere_mode": ship_site["atmosphere_mode"],
        "resupply_mode": ship_site["resupply_mode"],
        "boundary_ref": ship_site["boundary_ref"],
        "hub_ledgers_ref": ship_site["source_fixture"],
        "benchmark_reference_site": "orbital-station",
        "platform_id": "pocket-pal",
        "platform_stage": "digital_concept",
        "operating_mode": "anchored_microgravity_workstation_subset",
        "active_operation_count": len(ORBITAL_STATION_POCKET_PAL_OPS),
        "active_operation_ids": list(ORBITAL_STATION_POCKET_PAL_OPS),
        "hours_per_day": fmt_decimal(DEEP_SPACE_HOURS_PER_DAY),
        "weekly_duty_pool_hours": fmt_decimal(DEEP_SPACE_HOURS_PER_WEEK),
        "electrical_charging_kwh_per_day": fmt_decimal(DEEP_SPACE_KWH_PER_DAY),
        "electrical_charging_kwh_per_week": fmt_decimal(DEEP_SPACE_KWH_PER_WEEK),
        "charging_rate_kwh_per_robot_hour": fmt_decimal(POCKET_PAL_KWH_PER_ROBOT_HOUR),
        "mandatory_crew_supervision_hours_per_week": fmt_decimal(DEEP_SPACE_HOURS_PER_WEEK),
        "skills": ship_skills,
        "max_safety_class": HUMANOID_MAX_SAFETY_CLASS,
        "readiness": HUMANOID_READINESS,
        "status": "declared_assumption",
        "zero_local_isru_resupply": True,
        "spares_supply_strategy": "tanked_manifest_plus_onboard_compact_fab_bay",
        "anchored_self_maintenance_hours_per_week": fmt_decimal(
            DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK
        ),
        "orbital_benchmark_spares_hours_per_week": fmt_decimal(orbital_spares_baseline),
        "transit_zero_isru_contingency_spares_hours_per_week": fmt_decimal(transit_contingency),
        "onboard_additive_spares_hours_per_week": fmt_decimal(
            DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK
        ),
        "part_mass_kg": None,
        "part_mass_status": "not_assessed",
        "governance": {
            **_r0_option_governance(),
            "habitability_assessed": False,
            "physical_flight_ready": False,
            "sustainability": "not_assessed",
        },
        "notes": (
            "Unlocks deep-space-ship for comparative 5/5 transit ledger bookkeeping in "
            "settlement-004 (21 h/wk = 3 h/day x 7 anchored microgravity manipulation, "
            "mirroring orbital-station). Because deep-space-ship has zero local ISRU "
            "resupply (resupply_mode=tanked_zero_isru_discrete_docking), recurring "
            "wear-part spares are carried in the pre-loaded tanked spares manifest and "
            "supplemented by an onboard compact additive fabrication bay (1.2 h/wk = "
            "0.814275 h/wk orbital baseline + 0.385725 h/wk zero-ISRU transit spares "
            "contingency between discrete 90-180 day docking intervals), alongside "
            "2.5 h/wk anchored-unit self-maintenance (no bipedal gait or planetary dust "
            "wear). Part masses remain null (not_assessed); physical_flight_ready=false, "
            "habitability_assessed=false, simulation_only=true, BG-001..015 UNRESOLVED."
        ),
    }

    doc: dict[str, Any] = {
        "schema": FLEET_RELIEF_SCHEMA,
        "scenario_id": EXPECTED_SCENARIO_V4_ID,
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "platform_id": "pocket-pal",
        "platform_stage": "digital_concept",
        "generated_by": DEFAULT_GENERATED_BY_FLEET_RELIEF,
        "disclaimer": (
            "AI-assisted personal hobby and learning fleet-relief and deep-space transit "
            "unit analysis for settlement-004 (humanoid-robotics). Evaluates two "
            "transparent R0 relief options on each of the two settlement-003 informational "
            "humanoid pinch points (earth-subsurface and orbital-station) and documents "
            "the unlocked comparative_transit_ledger deep-space-ship anchored microgravity "
            "humanoid unit (21 h/wk). ALL scenarios, capabilities, and units remain "
            "strictly at readiness=R0, simulation_only=true, "
            "physical_operation_authorized=false, human_review_required=true, "
            "manufacturing_release=false, fabrication_release=false, "
            "eligible_for_fabrication=false, physical_flight_ready=false, "
            "habitability_assessed=false, sustainability=not_assessed, and BG-001..015 "
            "UNRESOLVED. No physical robot, flight, fabrication, clinical, wet-lab, "
            "habitation, life-support, or construction readiness is claimed."
        ),
        "boundaries": {
            "bg_gates_status": "UNRESOLVED",
            "checked_poses": 0,
            "consumable_mass_kg_imputed": False,
            "eligible_for_fabrication": False,
            "fabrication_release": False,
            "gates_unresolved": True,
            "habitability_assessed": False,
            "hardware_readiness_claimed": False,
            "human_review_required": True,
            "manufacturing_release": False,
            "physical_flight_ready": False,
            "physical_operation_authorized": False,
            "readiness": HUMANOID_READINESS,
            "scope": "simulation_only",
            "simulation_only": True,
            "sustainability": "not_assessed",
            "synthetic": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
        },
        "source_inputs": {
            "hub_repo": HUB_REPO,
            "settlement_003_allocation_commit": HUB_ALLOCATION_COMMIT,
            "settlement_003_allocation_sha256": PINNED_S3_ALLOCATION_SHA256,
            "settlement_004_scenario_json": {
                "path": DEFAULT_SCENARIO_V4_RELPATH,
                "bytes": len(scenario_raw),
                "sha256": scenario_sha,
            },
            "settlement_003_site_summary_csv": {
                "path": DEFAULT_SITE_SUMMARY_CSV_RELPATH,
                "bytes": len(summary_raw),
                "sha256": sha256_bytes(summary_raw),
            },
            "settlement_003_capability_roadmap_json": {
                "path": DEFAULT_CAPABILITY_ROADMAP_RELPATH,
                "bytes": roadmap_path.stat().st_size,
                "sha256": roadmap_sha,
            },
            "settlement_002_contribution_json": {
                "path": DEFAULT_CONTRIBUTION_V2_RELPATH,
                "bytes": s2_path.stat().st_size,
                "sha256": s2_sha,
            },
            "settlement_002_spares_requests_json": {
                "path": DEFAULT_SPARES_LEDGER_RELPATH,
                "bytes": spares_path.stat().st_size,
                "sha256": spares_sha,
            },
        },
        "pinched_sites": pinched_entries,
        "deep_space_ship_unit": deep_space_ship_unit,
        "summary": {
            "pinched_site_count": len(pinched_entries),
            "pinched_site_ids": list(EXPECTED_PINCHED_SITES),
            "options_modeled_per_site": 2,
            "all_options_clear_surplus_threshold_in_simulation": all(
                entry["relief_options"]["option_a_schedule_duty_cycle_shift"]["clears_surplus_threshold"]
                and entry["relief_options"]["option_b_add_one_pocket_pal_unit"]["clears_surplus_threshold"]
                for entry in pinched_entries
            ),
            "total_surplus_exceedance_hours_per_week": fmt_decimal(
                sum(
                    (Decimal(e["surplus_exceedance_hours_per_week"]) for e in pinched_entries),
                    ZERO,
                )
            ),
            "baseline_operations_contribution_mutated_for_pinched_sites": False,
            "counterfactual_baseline_preservation_note": (
                "Both relief options are documented as transparent R0 trade studies in this "
                "artifact rather than pre-applied to the 8 non-ship site capabilities in "
                "examples/settlement-004/operations-contribution.json so Phase 3 can compare "
                "the unchanged 8-site R0 baseline cleanly against counterfactual fleet-relief "
                "and CAP-INC-01..06 roadmap scenarios."
            ),
            "deep_space_ship_weekly_duty_pool_hours": fmt_decimal(DEEP_SPACE_HOURS_PER_WEEK),
            "deep_space_ship_anchored_self_maintenance_hours_per_week": fmt_decimal(
                DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK
            ),
            "deep_space_ship_onboard_additive_spares_hours_per_week": fmt_decimal(
                DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK
            ),
            "settlement_003_roadmap_unique_s2_ceiling_hours_per_week": roadmap[
                "portfolio_gap_summary"
            ]["unique_s2_and_below_crew_hours_ceiling_per_week"],
        },
        "gates": [
            (
                "BG-001..015 remain UNRESOLVED (human authority required; "
                "construction_authorized=false, physical_operation_authorized=false)."
            ),
            (
                "Sustainability remains not_assessed across all 9 settlement-004 sites; "
                "wear-part masses remain null (not_assessed) and are never imputed."
            ),
            (
                "All fleet-relief options (Option A schedule/duty-cycle shift and Option B "
                "+1 Pocket Pal unit) and the deep-space-ship anchored transit unit stay "
                "strictly at readiness=R0 / digital_concept with checked_poses == 0, "
                "simulation_only=true, physical_operation_authorized=false, "
                "human_review_required=true, manufacturing_release=false, "
                "fabrication_release=false, and eligible_for_fabrication=false."
            ),
            (
                "deep-space-ship enters comparative_transit_ledger bookkeeping at 21 h/wk "
                "(3 h/day x 7) with zero local ISRU resupply (spares via tanked manifest + "
                "onboard compact fab bay), physical_flight_ready=false, and "
                "habitability_assessed=false."
            ),
            (
                "Owner review and approval of synthetic settlement-004 fleet-relief analysis "
                "pending (AI-assisted personal hobby and learning prototype)."
            ),
        ],
    }

    errors = validate_fleet_relief_analysis(doc)
    if errors:
        raise TaskContractError(
            "built invalid settlement-004 fleet-relief analysis: " + "; ".join(errors)
        )
    return doc


def build_settlement_004_contribution(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    profile_path: Path | None = None,
    contribution_v2_path: Path | None = None,
    spares_requests_path: Path | None = None,
    fleet_relief_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate humanoid-robotics' canonical operations-contribution/2 object."""
    root = Path(repo_root).resolve()
    scen_path = Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_V4_RELPATH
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
    relief_path = (
        Path(fleet_relief_path)
        if fleet_relief_path is not None
        else root / DEFAULT_FLEET_RELIEF_RELPATH
    )

    try:
        scenario, scenario_sha = load_scenario(scen_path)
    except (OSError, OperationsError) as exc:
        raise TaskContractError(f"invalid settlement-004 scenario {scen_path}: {exc}") from exc

    if scenario.get("schema") != SCENARIO_V4_SCHEMA or scenario.get("scenario_id") != EXPECTED_SCENARIO_V4_ID:
        raise TaskContractError(
            f"expected {SCENARIO_V4_SCHEMA} / {EXPECTED_SCENARIO_V4_ID} at {scen_path}"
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

    fleet_relief, _ = _load_json_object(relief_path, "settlement-004 fleet-relief analysis")
    relief_errors = validate_fleet_relief_analysis(fleet_relief)
    if relief_errors:
        raise TaskContractError(
            "invalid settlement-004 fleet-relief analysis: " + "; ".join(relief_errors)
        )
    if fleet_relief.get("scenario_sha256") != scenario_sha:
        raise TaskContractError(
            f"fleet-relief analysis scenario_sha256 mismatch: expected {scenario_sha}, "
            f"got {fleet_relief.get('scenario_sha256')!r}"
        )

    ship_unit = fleet_relief["deep_space_ship_unit"]
    ship_weekly_hours = ship_unit["weekly_duty_pool_hours"]
    ship_maint_hours = ship_unit["anchored_self_maintenance_hours_per_week"]
    ship_spares_hours = ship_unit["onboard_additive_spares_hours_per_week"]

    # ONE humanoid capability per site (prevents double-counting humanoid hours).
    # Exact same 8 non-ship capabilities as settlement-003, PLUS deep-space-ship unlocked to 21 h/wk.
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
            hours_per_week = ship_weekly_hours
            status = "declared_assumption"
            source_ref = DEFAULT_FLEET_RELIEF_RELPATH
        else:
            raise TaskContractError(f"unhandled settlement-004 site_id: {site_id!r}")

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

    # Same 8 tasks as settlement-003 PLUS 2 deep-space-ship tasks.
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
        {
            "task_id": f"{REPO_NAME}:deep-space-anchored-unit-self-maintenance",
            "title": (
                "Anchored microgravity humanoid actuator, tether, harness, and gripper-pad "
                "self-maintenance (deep-space-ship)"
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
                "Onboard additive wear-part spares fabrication for anchored microgravity "
                "transit unit (deep-space-ship; zero local ISRU)"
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

    contribution = canonicalize_contribution(
        {
            "schema": OPERATIONS_CONTRIBUTION_V2_SCHEMA,
            "scenario_id": scenario["scenario_id"],
            "scenario_sha256": scenario_sha,
            "repo": REPO_NAME,
            "zone_id": ZONE_ID,
            "generated_by": DEFAULT_GENERATED_BY_V4,
            "disclaimer": (
                "AI-assisted personal hobby and learning operations contribution for "
                "humanoid-robotics (settlement-004). Preserves the exact 8 non-ship "
                "site capabilities and honest 5-skill R0 mapping from settlement-003 "
                "so Phase 3 can evaluate baseline vs. counterfactual CAP-INC-01..06 "
                "and fleet-relief options cleanly, while unlocking deep-space-ship to "
                "21 h/wk (3 h/day x 7 anchored microgravity R0 transit unit with "
                "zero local ISRU resupply; spares via tanked manifest + onboard compact "
                "fab bay). All humanoid capabilities, tasks, and fleet-relief scenarios "
                "are synthetic and illustrative (Pocket Pal digital_concept / R0, "
                "simulation_only=true, physical_operation_authorized=false, "
                "human_review_required=true, manufacturing_release=false, "
                "fabrication_release=false, eligible_for_fabrication=false, "
                "physical_flight_ready=false, habitability_assessed=false). "
                "BG-001..015 remain UNRESOLVED and sustainability remains not_assessed. "
                "No flight, physical robot, fabrication, clinical, wet-lab, habitation, "
                "life-support, or construction readiness is claimed."
            ),
            "tasks": tasks,
            "capabilities": capabilities,
            "longevity_links": [],
            "longevity_note": (
                "humanoid-robotics models supervised, simulation-only inert manipulation, "
                "spares restock, custody-handoff support, and fleet-relief trade studies "
                "for habitat, farm, construction, deep-space transit, and bio-lab "
                "operations rather than biological aging hallmarks directly. All 5 "
                "lab-bench operations in examples/robot-operations-registry.json are "
                "strictly inert logistics receipts with no liquid_handling, "
                "sterile_technique, instrument_operation, or clinical/biological "
                "intervention claim; longevity links with evidence_depth grades are "
                "authored in the bio-lab, gene-editing-evidence, medical-research, "
                "neonatal-support-research, and training-center repositories."
            ),
            "gates": [
                (
                    "BG-001..015 remain UNRESOLVED (human authority required; "
                    "construction_authorized=false, physical_operation_authorized=false)."
                ),
                (
                    "Sustainability remains not_assessed across all 9 settlement-004 "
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
                    "gates_unresolved=true; the exact 5-skill R0 mapping is retained so "
                    "Phase 3 measures baseline vs. counterfactual CAP-INC-01..06 cleanly."
                ),
                (
                    "deep-space-ship enters comparative_transit_ledger operations "
                    "bookkeeping at 21 h/wk (3 h/day x 7 anchored microgravity R0 unit, "
                    "zero local ISRU resupply, spares via tanked manifest + onboard compact "
                    "fab bay documented in examples/settlement-004/fleet-relief-analysis.json), "
                    "with physical_flight_ready=false and habitability_assessed=false."
                ),
                (
                    "Fleet-relief options in examples/settlement-004/fleet-relief-analysis.json "
                    "for the two settlement-003 informational pinch points (earth-subsurface "
                    "and orbital-station) remain simulation-only R0 trade studies."
                ),
                (
                    "Owner review and approval of synthetic settlement-004 operations "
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
                        "9-site settlement-004 operations contract "
                        "(operations-contribution/2), comparative 5/5 deep-space-ship "
                        "physical ledgers, shared electrical bus power supply, habitat "
                        "maintenance concepts, and crew supervision capacity."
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
                        "capacity for robotics-bay wear-part spares (including onboard "
                        "compact fab-bay context for deep-space-ship)."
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
            "built invalid settlement-004 operations contribution: " + "; ".join(errors)
        )
    return contribution


__all__ = [
    "DEEP_SPACE_HOURS_PER_DAY",
    "DEEP_SPACE_HOURS_PER_WEEK",
    "DEEP_SPACE_KWH_PER_DAY",
    "DEEP_SPACE_KWH_PER_WEEK",
    "DEEP_SPACE_ONBOARD_ADDITIVE_SPARES_HOURS_PER_WEEK",
    "DEEP_SPACE_SELF_MAINTENANCE_HOURS_PER_WEEK",
    "DEFAULT_FLEET_RELIEF_RELPATH",
    "DEFAULT_OPERATIONS_CONTRIBUTION_V4_RELPATH",
    "DEFAULT_SCENARIO_V4_RELPATH",
    "EXPECTED_PINCHED_SITES",
    "FLEET_RELIEF_SCHEMA",
    "PINCHED_SITE_SURPLUS_BASELINES",
    "PINNED_CONTRACT_V4_BYTES",
    "PINNED_CONTRACT_V4_SHA256",
    "PINNED_S3_ALLOCATION_SHA256",
    "PINNED_SCENARIO_V4_BYTES",
    "PINNED_SCENARIO_V4_SHA256",
    "build_fleet_relief_analysis",
    "build_settlement_004_contribution",
    "validate_fleet_relief_analysis",
]
